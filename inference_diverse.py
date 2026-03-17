import argparse
import logging
import os
from pycg import exp
import cv2
import copy
import json
import torch
import time
import math
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import torch.distributed as dist
from torch.utils.data import WeightedRandomSampler
import accelerate
from accelerate import DistributedDataParallelKwargs, DeepSpeedPlugin
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from earthcrafter.utils.image_utils import watermark_mask
from diffusers.training_utils import EMAModel

from earthcrafter.utils.image_utils import COLORS

from earthcrafter.modules import sparse as sp
from earthcrafter.models.overall_generation_pipe import OverallGenerationPipe
# from earthcrafter.dataloaders.sp_loader3 import TexFlowDataset as GSVAEDataset
from earthcrafter.dataloaders.struct_refine_flow_loader import StructRefineFlowDataset as GSVAEDataset
from earthcrafter.lr_schedule.lr_utils import WarmupIterLRScheduler
from earthcrafter.renderers.voxel_render import get_conditions, get_empty_conditions
from earthcrafter.modules.utils import sp_to_vdb, vdb_to_sp
from earthcrafter.renderers.trajectory_utils import generate_spiral_c2ws, generate_circular_c2ws

from torch.utils.tensorboard import SummaryWriter
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

from diffusers.utils import export_to_video
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.training_utils import compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3

from earthcrafter.utils.image_utils import draw_semantics, resize_height_to_360
from earthcrafter.renderers.voxel_render import get_struct_conditions, get_semantic_feats, get_empty_struct_conditions, \
    visual_struct
from earthcrafter.utils.general_utils import compute_params


def save_yaml(config, file_path):
    OmegaConf.save(config, file_path)


def get_rank():
    if not dist.is_available():
        return 0
    if not dist.is_initialized():
        return 0
    return dist.get_rank()


def is_main_process():
    return get_rank() == 0


def gather_results(l1_loss, lipip, ssim, psnr, total_samples):
    t = torch.tensor([l1_loss, lipip, ssim, psnr, total_samples], dtype=torch.float64).cuda()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    l1_loss, lipip, ssim, psnr = t[0] / t[-1], t[1] / t[-1], t[2] / t[-1], t[3] / t[-1]
    # print('total_samples:{}  GatherSamples:{}'.format(total_samples, t[-1]))
    return l1_loss.item(), lipip.item(), ssim.item(), psnr.item()


def unique(x, dim=-1):
    unique, inverse = torch.unique(x, return_inverse=True, dim=dim)
    perm = torch.arange(inverse.size(dim), dtype=inverse.dtype, device=inverse.device)
    inverse, perm = inverse.flip([dim]), perm.flip([dim])
    return unique, inverse.new_empty(unique.size(dim)).scatter_(dim, inverse, perm)


def get_sigmas(noise_scheduler_copy, timesteps, n_dim=4, dtype=torch.float32, device='cuda'):
    sigmas = noise_scheduler_copy.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = noise_scheduler_copy.timesteps.to(device)
    timesteps = timesteps.to(device)
    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def get_erode_idxs(input_ijks, kernel_size=5, min_valid_count=None):
    if min_valid_count is None:
        min_valid_count = kernel_size * kernel_size // 2  # all are planar surface

    down_ijk = input_ijks // kernel_size

    unique_values, inverse_indices, down_counts = torch.unique(down_ijk, dim=0, return_inverse=True, return_counts=True)

    mask_vec = torch.ones_like(down_counts)
    mask_vec[down_counts < min_valid_count] = 0

    keep_mask = mask_vec[inverse_indices] > 0
    valid_ijk = input_ijks[keep_mask]
    return valid_ijk, keep_mask


def prepare_gt_latent(input_sp_latents, input_jagged_idx_list):
    value_list = []
    coord_list = []
    for cur_bidx in range(input_sp_latents.shape[0]):  # for each item
        cur_latent_slice = input_sp_latents.layout[cur_bidx]
        cur_latent_feats = input_sp_latents.feats[cur_latent_slice, :]
        cur_latent_coords = input_sp_latents.coords[cur_latent_slice, :]

        cur_jagged_idxs = input_jagged_idx_list[cur_bidx]
        if cur_jagged_idxs is not None:
            cur_batch_idx = torch.zeros((cur_jagged_idxs.shape[0], 1), dtype=cur_latent_coords.dtype).to(
                cur_latent_coords) + cur_bidx
            cur_jagged_coords = torch.cat([cur_batch_idx, cur_jagged_idxs], dim=-1).to(torch.int32)
            cur_jagged_feats = torch.zeros((cur_jagged_idxs.shape[0], cur_latent_feats.shape[1]),
                                           dtype=cur_latent_feats.dtype).to(cur_latent_feats)

            cur_latent_coords = torch.cat([cur_latent_coords, cur_jagged_coords], dim=0)
            cur_latent_feats = torch.cat([cur_latent_feats, cur_jagged_feats], dim=0)

        coord_list.append(cur_latent_coords)
        value_list.append(cur_latent_feats)

    latents = torch.cat(value_list, dim=0)
    coords = torch.cat(coord_list, dim=0)
    sp_tensor = sp.SparseTensor(feats=latents, coords=coords)

    # print('SparseRate:{}'.format(100 * input_latents.coords.shape[0] / (input_latent_resolution * input_latent_resolution * input_latent_resolution * batch_size)))
    return sp_tensor


def gather_results(global_metrics, latent_metrics, total_num):
    total_num = torch.tensor([total_num], dtype=torch.float64).cuda()
    dist.all_reduce(total_num, op=dist.ReduceOp.SUM)
    dist.all_reduce(global_metrics, op=dist.ReduceOp.SUM)
    dist.all_reduce(latent_metrics, op=dist.ReduceOp.SUM)
    global_metrics = global_metrics / total_num * 100
    latent_metrics = latent_metrics / total_num * 100
    return global_metrics.squeeze(), latent_metrics.squeeze()


def compute_struct_acc(input_pred_sptensor, input_gt_sptensor):
    assert input_pred_sptensor.shape[0] == input_gt_sptensor.shape[0]

    gt_grid = sp_to_vdb(input_gt_sptensor, voxel_len=1, only_grid=True)

    precision_list = []
    recall_list = []
    miou_list = []
    for cur_bidx in range(gt_grid.grid_count):
        cur_pred_slice = input_pred_sptensor.layout[cur_bidx]
        cur_pred_coords = input_pred_sptensor.coords[cur_pred_slice, 1:]
        cur_pred_mask = gt_grid[cur_bidx].ijk_to_index(cur_pred_coords).jdata

        cur_tp_num = torch.sum(cur_pred_mask > -1)
        cur_fp_num = cur_pred_mask.shape[0] - cur_tp_num + 1e-6
        cur_fn_num = gt_grid[cur_bidx].ijk.jdata.shape[0] - cur_tp_num + 1e-6

        cur_precision = cur_tp_num / (cur_tp_num + cur_fp_num)
        cur_recall = cur_tp_num / (cur_tp_num + cur_fn_num)
        cur_iou = cur_tp_num / (cur_tp_num + cur_fn_num + cur_fp_num)

        precision_list.append(cur_precision.unsqueeze(0))
        recall_list.append(cur_recall.unsqueeze(0))
        miou_list.append(cur_iou.unsqueeze(0))

    precision = torch.mean(torch.cat(precision_list)).unsqueeze(0)
    recall = torch.mean(torch.cat(recall_list)).unsqueeze(0)
    miou = torch.mean(torch.cat(miou_list)).unsqueeze(0)

    return torch.cat([precision, recall, miou]).reshape(1, 3)


def validation_structrefine(args,
                            structflow_pipe,
                            val_data,
                            render_down_scale,
                            render_shape,
                            global_step,
                            accelerator):
    device = accelerator.device
    torch.cuda.empty_cache()
    val_image_num = 10
    print('Rank-{} Evaluating {} items....'.format(accelerator.process_index, len(val_data)))

    if accelerator.is_main_process:
        writer = SummaryWriter('./scene/pipe_debug')

    with torch.no_grad():
        iter_idx = 0
        cur_ridx = 0  # batch_size only support 1
        voxel_len = 1.0 / args.scene_resolution
        euler_scheduler = FlowMatchEulerDiscreteScheduler(shift=args.flow_param.scheduler_shift)

        height_stride = 255 // val_image_num
        val_image_dict = dict()
        latent_image_dict = dict()

        semantic_num = args.flow_param.semantic_num
        train_resolution = args.train_resolution

        total_num = 0.0
        latent_metrics = None
        global_metrics = None

        structflow_pipe.structrefine_flowmodel.eval()
        for batch in val_data:

            with accelerator.accumulate(structflow_pipe):

                # target = batch["pixel_values"].to(device, dtype=weight_dtype)
                sp_tensor_list = batch["sp_tensors"]  # list nx1
                semantic_list = batch['semantics']  # list nx1
                sp_extrinsics_w2c = batch["ref_w2cs"][0].to(device, torch.float32)  # nxkx4x4
                sp_intrinsics = batch["intrinsics"][0].to(device, torch.float32)  # nxkx3x3
                jagged_latent_idxs_list = batch["jagged_latent_idxs"]
                jagged_latent_idxs_list = [None]

                condition_images_idxs = [0, ] if args.use_condition_branch else [0]
                for cur_pose_idx in condition_images_idxs:
                    cur_latents = structflow_pipe.struct_vae_encoder_forward(sp_tensor_list[cur_ridx],
                                                                             sample_posterior=args.flow_param.use_sample,
                                                                             return_raw=False)['z']
                    cur_sp_latents = prepare_gt_latent(cur_latents, jagged_latent_idxs_list)
                    # print('cur_sp_latents:', cur_sp_latents.feats.shape, 'cur_latents:', cur_latents.feats.shape)

                    device = cur_latents.device
                    if args.use_condition_branch:

                        # uncond
                        cur_uncond_grids = get_empty_struct_conditions(train_resolution, device=device)
                        cur_uncond_semantics = torch.zeros((cur_uncond_grids.shape[0], 1), dtype=torch.long).to(
                            cur_uncond_grids)
                        cur_uncond_semantic_feats = get_semantic_feats(cur_uncond_semantics,
                                                                       semantic_num)  # semantic_label==0 is ignored
                        cur_uncond_sp_tensor = sp.SparseTensor(feats=cur_uncond_semantic_feats,
                                                               coords=cur_uncond_grids,
                                                               shape=torch.Size(
                                                                   (1, cur_uncond_semantic_feats.shape[1])),
                                                               layout=[slice(0, cur_uncond_grids.shape[0])])

                        # image cond
                        cur_image_cond_grids, cur_image_cond_semantic, cur_image_cond_type = get_struct_conditions(args,
                                                                                                                   sp_tensor_list[
                                                                                                                       0],
                                                                                                                   extrinsics_w2c=sp_extrinsics_w2c[
                                                                                                                                  cur_pose_idx:cur_pose_idx + 1],
                                                                                                                   sp_intrinsics=sp_intrinsics[
                                                                                                                                 cur_pose_idx:cur_pose_idx + 1],
                                                                                                                   render_down_scale=render_down_scale,
                                                                                                                   input_voxel_len=voxel_len,
                                                                                                                   render_shape=render_shape,
                                                                                                                   input_step=global_step,
                                                                                                                   accelerator=accelerator,
                                                                                                                   input_semantics=
                                                                                                                   semantic_list[
                                                                                                                       cur_ridx],
                                                                                                                   is_inference=True,
                                                                                                                   inference_cond_key='image',
                                                                                                                   watermark_mask_fn=watermark_mask)
                        cur_image_cond_semantic = get_semantic_feats(cur_image_cond_semantic, semantic_num)
                        cur_image_cond_sp_tensor = sp.SparseTensor(feats=cur_image_cond_semantic,
                                                                   coords=cur_image_cond_grids,
                                                                   shape=torch.Size(
                                                                       (1, cur_image_cond_semantic.shape[1])),
                                                                   layout=[slice(0, cur_image_cond_grids.shape[0])])

                        cur_image_cond_wo_sem_sp_tensor = sp.SparseTensor(feats=cur_image_cond_semantic * 0,
                                                                          coords=cur_image_cond_grids,
                                                                          shape=torch.Size(
                                                                              (1, cur_image_cond_semantic.shape[1])),
                                                                          layout=[
                                                                              slice(0, cur_image_cond_grids.shape[0])])

                        # downview cond
                        cur_downview_cond_grids, cur_downview_cond_semantic, cur_downview_cond_type = get_struct_conditions(
                            args, sp_tensor_list[0],
                            extrinsics_w2c=sp_extrinsics_w2c[cur_pose_idx:cur_pose_idx + 1],
                            sp_intrinsics=sp_intrinsics[cur_pose_idx:cur_pose_idx + 1],
                            render_down_scale=render_down_scale,
                            input_voxel_len=voxel_len,
                            render_shape=render_shape,
                            input_step=global_step,
                            accelerator=accelerator,
                            input_semantics=semantic_list[cur_ridx],
                            is_inference=True,
                            inference_cond_key='semantic',
                            watermark_mask_fn=watermark_mask)
                        cur_downview_cond_semantic = get_semantic_feats(cur_downview_cond_semantic, semantic_num)
                        cur_downview_cond_sp_tensor = sp.SparseTensor(feats=cur_downview_cond_semantic,
                                                                      coords=cur_downview_cond_grids,
                                                                      shape=torch.Size(
                                                                          (1, cur_downview_cond_semantic.shape[1])),
                                                                      layout=[
                                                                          slice(0, cur_downview_cond_grids.shape[0])])

                    else:
                        # uncond
                        cur_uncond_grids = get_empty_struct_conditions(train_resolution, device=device)
                        cur_uncond_semantics = torch.zeros((cur_uncond_grids.shape[0], 1), dtype=torch.long).to(
                            cur_uncond_grids)
                        cur_uncond_semantic_feats = get_semantic_feats(cur_uncond_semantics,
                                                                       semantic_num)  # semantic_label==0 is ignored
                        cur_uncond_sp_tensor = sp.SparseTensor(feats=cur_uncond_semantic_feats,
                                                               coords=cur_uncond_grids,
                                                               shape=torch.Size(
                                                                   (1, cur_uncond_semantic_feats.shape[1])),
                                                               layout=[slice(0, cur_uncond_grids.shape[0])])

                    # use all views to render
                    cur_cond_dict = {'cond': None, 'neg_cond': cur_uncond_sp_tensor, 'cond_type': 'un-cond'}
                    cur_image_cond_results = structflow_pipe.structrefine_inference(cur_sp_latents, cur_cond_dict,
                                                                                    euler_scheduler,
                                                                                    num_inference_steps=10,
                                                                                    cfg_strentgh=3.0)

                    # cur_cond_dict = {'cond': cur_image_cond_sp_tensor, 'neg_cond': cur_uncond_sp_tensor,
                    #                  'cond_type': 'image-cond'}
                    #
                    # cur_image_cond_results = structflow_pipe.structrefine_inference(cur_sp_latents, cur_cond_dict,
                    #                                                                 euler_scheduler, num_inference_steps=10,
                    #                                                                 cfg_strentgh=3.0)

                cur_max_height = torch.max(sp_tensor_list[cur_ridx].coords[:, -1]).item()
                cur_height_key = cur_max_height // height_stride
                if cur_height_key not in latent_image_dict and accelerator.is_main_process:
                    if cur_image_cond_results[1] is not None:
                        cur_gt_struct_image = visual_struct(sp_tensor_list[cur_ridx], radius=2.5)  # nhwc
                        cur_uncond_struct_image = visual_struct(cur_image_cond_results[1])
                        if args.use_condition_branch:
                            cur_image_cond_struct_image = visual_struct(cur_image_cond_results[1])
                            cur_image = torch.cat(
                                [cur_gt_struct_image, cur_image_cond_struct_image, cur_uncond_struct_image], dim=2)
                        else:
                            cur_image = torch.cat([cur_gt_struct_image, cur_uncond_struct_image], dim=2)

                        val_image_dict[cur_height_key] = torch.clip(cur_image, 0, 1).permute(0, 3, 1, 2)

                    cur_gt_latent_image = visual_struct(cur_latents, normal_scale=32, image_size=256)  # nhwc
                    cur_uncond_latent_image = visual_struct(cur_image_cond_results[0], normal_scale=32, image_size=256)
                    if args.use_condition_branch:
                        cur_image_cond_latent_image = visual_struct(cur_image_cond_results[0], normal_scale=32,
                                                                    image_size=256)
                        cur_image = torch.cat(
                            [cur_gt_latent_image, cur_image_cond_latent_image, cur_uncond_latent_image], dim=2)
                    else:
                        cur_image = torch.cat([cur_gt_latent_image, cur_uncond_latent_image], dim=2)

                    latent_image_dict[cur_height_key] = torch.clip(cur_image, 0, 1).permute(0, 3, 1, 2)

            cur_latent_metrics = compute_struct_acc(cur_image_cond_results[0], cur_latents)
            if latent_metrics is None:
                latent_metrics = cur_latent_metrics
            else:
                latent_metrics += cur_latent_metrics

            if cur_image_cond_results[1] is not None:
                cur_global_metrics = compute_struct_acc(cur_image_cond_results[1], sp_tensor_list[cur_ridx])
                if global_metrics is None:
                    global_metrics = cur_global_metrics
                else:
                    global_metrics += cur_global_metrics
            total_num += 1

            # print(render_image.shape, render_invalid_mask.shape, sp_gt_image.shape)
            iter_idx += 1
            if global_step <= 1 and iter_idx > 5:
                break
            # print(tensor_img.size())

        if global_metrics is None:
            gather_global_metrics, gather_latent_metrics = gather_results(latent_metrics.clone(), latent_metrics,
                                                                          total_num)
        else:
            gather_global_metrics, gather_latent_metrics = gather_results(global_metrics, latent_metrics, total_num)

        if accelerator.is_main_process:
            for cur_key in latent_image_dict:
                writer.add_images("alatent_image{}".format(cur_key), latent_image_dict[cur_key], global_step)
                if global_metrics is not None:
                    writer.add_images("val_image{}".format(cur_key), val_image_dict[cur_key], global_step)

        if accelerator.is_main_process:
            print('Gather Validation Metrics: latent_metrics:{0}'.format(gather_latent_metrics.cpu().numpy()))
            if global_metrics is None:
                print(
                    'Gather Validation Metrics: gather_global_metrics:{0}'.format(gather_global_metrics.cpu().numpy()))
        exit(0)


def save_flow_results_to_videos(flow_results, save_dir, save_key):
    os.makedirs(save_dir, exist_ok=True)
    image_list = []
    if not isinstance(flow_results, list):
        flow_results = torch.chunk(flow_results, flow_results.shape[0], dim=0)
    for cur_images in flow_results:
        cur_images = torch.clip(cur_images, 0, 1.0)
        cur_images = torch.chunk(cur_images, cur_images.shape[0], dim=0)
        for cur_image in cur_images:
            cur_image = cur_image[0, :, :, :3].cpu().numpy()
            image_list.append(cur_image)
    cur_video_save_path = os.path.join(save_dir, '{}_video.mp4'.format(save_key))
    export_to_video(image_list, cur_video_save_path, fps=30)
    print('Export Video to: {}'.format(cur_video_save_path))


def render_and_save(args, input_flow_pipe, euler_scheduler, cur_latents, input_cond,
                    trajectories_w2cs, trajectories_intrinsics,
                    latent_mean, latent_std, save_key):
    _, cur_flow_result = input_flow_pipe.inference_pipe_self(cur_latents, input_cond, euler_scheduler,
                                                             trajectories_w2cs,
                                                             trajectories_intrinsics,
                                                             latent_mean, latent_std,
                                                             num_inference_steps=args.flow_param.inference_steps,
                                                             cfg_strentgh=args.flow_param.cfg_strength)


def get_struct_conds(args, sp_tensor_list, semantic_list,
                     sp_extrinsics_w2c, sp_intrinsics,
                     train_resolution, semantic_num,
                     input_step, scene_voxel_len,
                     render_down_scale, render_shape, accelerator):
    device = accelerator.device
    cur_uncond_grids = get_empty_struct_conditions(train_resolution, device=device)
    cur_uncond_semantics = torch.zeros((cur_uncond_grids.shape[0], 1), dtype=torch.long).to(cur_uncond_grids)
    cur_uncond_semantic_feats = get_semantic_feats(cur_uncond_semantics, semantic_num)  # semantic_label==0 is ignored
    cur_uncond_sp_tensor = sp.SparseTensor(feats=cur_uncond_semantic_feats,
                                           coords=cur_uncond_grids,
                                           shape=torch.Size((1, cur_uncond_semantic_feats.shape[1])),
                                           layout=[slice(0, cur_uncond_grids.shape[0])])

    # image cond
    cur_image_cond_grids, cur_image_cond_semantic, cur_image_cond_type = get_struct_conditions(args,
                                                                                               sp_tensor_list[0].to(
                                                                                                   device),
                                                                                               extrinsics_w2c=sp_extrinsics_w2c[
                                                                                                              :, 0],
                                                                                               sp_intrinsics=sp_intrinsics[
                                                                                                             :, 0],
                                                                                               render_down_scale=render_down_scale,
                                                                                               input_voxel_len=scene_voxel_len,
                                                                                               render_shape=render_shape,
                                                                                               input_step=input_step,
                                                                                               accelerator=accelerator,
                                                                                               input_semantics=
                                                                                               semantic_list[0].to(
                                                                                                   device),
                                                                                               is_inference=True,
                                                                                               inference_cond_key='image',
                                                                                               watermark_mask_fn=watermark_mask)

    cur_image_cond_grids, cur_erode_mask = get_erode_idxs(cur_image_cond_grids, kernel_size=8, min_valid_count=50)
    cur_image_cond_semantic = cur_image_cond_semantic[cur_erode_mask]

    cur_image_cond_semantic = get_semantic_feats(cur_image_cond_semantic, semantic_num)
    cur_image_cond_sp_tensor = sp.SparseTensor(feats=cur_image_cond_semantic,
                                               coords=cur_image_cond_grids,
                                               shape=torch.Size((1, cur_image_cond_semantic.shape[1])),
                                               layout=[slice(0, cur_image_cond_grids.shape[0])])

    cur_image_cond_wo_sem_sp_tensor = sp.SparseTensor(feats=cur_image_cond_semantic * 0,
                                                      coords=cur_image_cond_grids,
                                                      shape=torch.Size((1, cur_image_cond_semantic.shape[1])),
                                                      layout=[slice(0, cur_image_cond_grids.shape[0])])

    # downview cond
    cur_downview_cond_grids, cur_downview_cond_semantic, cur_downview_cond_type = get_struct_conditions(
        args, sp_tensor_list[0].to(device),
        extrinsics_w2c=sp_extrinsics_w2c[:, 0],
        sp_intrinsics=sp_intrinsics[:, 0],
        render_down_scale=render_down_scale,
        input_voxel_len=scene_voxel_len,
        render_shape=render_shape,
        input_step=input_step,
        accelerator=accelerator,
        input_semantics=semantic_list[0].to(device),
        is_inference=True,
        inference_cond_key='semantic',
        watermark_mask_fn=watermark_mask)

    downview_semantic_map = cur_downview_cond_semantic.reshape(args.train_resolution, args.train_resolution)  # 256x256
    cur_downview_cond_semantic = get_semantic_feats(cur_downview_cond_semantic, semantic_num)
    cur_downview_cond_sp_tensor = sp.SparseTensor(feats=cur_downview_cond_semantic,
                                                  coords=cur_downview_cond_grids,
                                                  shape=torch.Size((1, cur_downview_cond_semantic.shape[1])),
                                                  layout=[slice(0, cur_downview_cond_grids.shape[0])])

    return cur_uncond_sp_tensor, cur_image_cond_wo_sem_sp_tensor, cur_image_cond_sp_tensor, cur_downview_cond_sp_tensor, downview_semantic_map


def get_tex_conds(args, cond_type, model_pipe, sp_tensor, downview_map, sp_gt_images,
                  sp_extrinsics_w2c, sp_intrinsics, semantic_colors,
                  scene_voxel_len, render_down_scale, render_shape, accelerator):
    cur_uncond_grids, cur_uncond_fluxfeat, cur_uncond_voxel_idxs = get_empty_conditions(
        sp_tensor,
        args.texflow_network.cond_in_channels,
        args.flow_param.uncond_fetch_num,
        uncond_value=args.flow_param.uncond_value,
        is_inference=True)
    cur_image_uncond_feats = sp.SparseTensor(feats=cur_uncond_fluxfeat,
                                             coords=cur_uncond_grids,
                                             shape=torch.Size((1, cur_uncond_fluxfeat.shape[1])),
                                             layout=[slice(0, cur_uncond_grids.shape[0])])

    if cond_type == 'image-cond':
        cur_valid_coords, cur_valid_fluxfeat, cur_valid_voxel_idxs, _ = get_conditions(args, model_pipe,
                                                                                       sp_tensor,
                                                                                       input_gt_image=sp_gt_images[0:1,
                                                                                                      0],
                                                                                       extrinsics_w2c=sp_extrinsics_w2c[
                                                                                                      0:1, 0],
                                                                                       sp_intrinsics=sp_intrinsics[0:1,
                                                                                                     0],
                                                                                       render_down_scale=render_down_scale,
                                                                                       input_voxel_len=scene_voxel_len,
                                                                                       render_shape=render_shape,
                                                                                       input_step=0,
                                                                                       semantic_colors=semantic_colors,
                                                                                       accelerator=accelerator,
                                                                                       is_inference=True,
                                                                                       inference_cond_key='image',
                                                                                       watermark_mask_fn=watermark_mask)
        # cond part
        cur_image_cond_feats = sp.SparseTensor(feats=cur_valid_fluxfeat,
                                               coords=cur_valid_coords,
                                               shape=torch.Size((1, cur_valid_fluxfeat.shape[1])),
                                               layout=[slice(0, cur_valid_coords.shape[0])])

        cur_cond_dict = {'cond': cur_image_cond_feats, 'neg_cond': cur_image_uncond_feats}
    elif cond_type == 'semantic-cond':
        cur_valid_coords, cur_valid_fluxfeat, cur_valid_voxel_idxs, _ = get_conditions(args, model_pipe,
                                                                                       sp_tensor,
                                                                                       input_gt_image=sp_gt_images[0:1,
                                                                                                      0],
                                                                                       extrinsics_w2c=sp_extrinsics_w2c[
                                                                                                      0:1, 0],
                                                                                       sp_intrinsics=sp_intrinsics[0:1,
                                                                                                     0],
                                                                                       render_down_scale=render_down_scale,
                                                                                       input_voxel_len=scene_voxel_len,
                                                                                       render_shape=render_shape,
                                                                                       input_step=0,
                                                                                       semantic_colors=semantic_colors,
                                                                                       accelerator=accelerator,
                                                                                       is_inference=True,
                                                                                       input_downview_map=downview_map,
                                                                                       inference_cond_key='semantic',
                                                                                       watermark_mask_fn=watermark_mask)

        # cond part
        cur_semantic_cond_feats = sp.SparseTensor(feats=cur_valid_fluxfeat,
                                                  coords=cur_valid_coords,
                                                  shape=torch.Size((1, cur_valid_fluxfeat.shape[1])),
                                                  layout=[slice(0, cur_valid_coords.shape[0])])

        cur_cond_dict = {'cond': cur_semantic_cond_feats, 'neg_cond': cur_image_uncond_feats}
    else:
        cur_cond_dict = {'cond': None, 'neg_cond': cur_image_uncond_feats}
    return cur_cond_dict


def texture_diverse(args, overall_pipe, dense_noise, struct_cond_dict,
                    euler_scheduler, inference_steps, cfg_strength,
                    sp_tensor_list, sp_gt_images, semantic_list,
                    sp_extrinsics_w2c, sp_intrinsics, semantic_colors,
                    scene_voxel_len, render_down_scale, render_shape, accelerator,
                    radius, height_range, num_circles, n_frames, save_dir, data_id, coarse_gt=None, save_key=None):
    cond_type = struct_cond_dict['cond_type']

    cur_struct_coords = sp_tensor_list[0]
    if cond_type == 'semantic-cond':
        downview_map = struct_cond_dict['downview_map']
    else:
        downview_map = None

    cur_cond_dict = get_tex_conds(args, cond_type, overall_pipe, cur_struct_coords,
                                  downview_map=downview_map,
                                  sp_gt_images=sp_gt_images,
                                  sp_extrinsics_w2c=sp_extrinsics_w2c,
                                  sp_intrinsics=sp_intrinsics,
                                  semantic_colors=semantic_colors,
                                  scene_voxel_len=scene_voxel_len,
                                  render_down_scale=render_down_scale,
                                  render_shape=render_shape,
                                  accelerator=accelerator)

    cur_trajectories_c2ws = generate_spiral_c2ws(cur_struct_coords.coords[:, 1:], voxel_len=scene_voxel_len,
                                                 radius=radius, height_range=height_range, num_circles=num_circles,
                                                 n_frames=n_frames)
    cur_trajectories_w2cs = torch.inverse(cur_trajectories_c2ws)

    cur_trajectories_intrinsics = sp_intrinsics[0, 0:1].repeat(cur_trajectories_c2ws.shape[0], 1, 1)

    cur_trajectories_c2ws = torch.cat([sp_extrinsics_w2c[0:1, 0], cur_trajectories_w2cs], dim=0)
    cur_trajectories_intrinsics = torch.cat([sp_intrinsics[0:1, 0], cur_trajectories_intrinsics], dim=0)

    cur_image_cond_result = overall_pipe.texgs_inference(cur_struct_coords, cur_cond_dict, euler_scheduler,
                                                         cur_trajectories_c2ws, cur_trajectories_intrinsics,
                                                         num_inference_steps=inference_steps,
                                                         cfg_strength=cfg_strength)

    if isinstance(cur_image_cond_result['render'], list):
        cur_image_flow_image = cur_image_cond_result['render'][0][0:1].clone()  # KHW3
        cur_image_cond_result['render'][0] = cur_image_cond_result['render'][0][1:]
    else:
        cur_image_flow_image = cur_image_cond_result['render'][0:1].clone()  # KHW3
        cur_image_cond_result['render'][0] = cur_image_flow_image

    cur_max_height = (torch.max(cur_struct_coords.coords[:, -1]) - torch.min(
        cur_struct_coords.coords[:, -1])).item() // 10

    l0_radius = 1.0
    cur_struct_gt = visual_struct(sp_tensor_list[0], image_size=512, radius=l0_radius)  # nhwc
    if struct_cond_dict['cond'] is None:
        cur_struct_cond = cur_struct_gt * 0
    else:
        if struct_cond_dict['cond_type'] == 'image-cond':
            cur_struct_cond = visual_struct(struct_cond_dict['cond'], image_size=512, radius=l0_radius)
        else:
            src_shape = downview_map.shape
            src_device = downview_map.device
            downview_map = downview_map.cpu().numpy().astype(np.uint8).squeeze()
            kernel = np.ones((3, 3), np.uint8)
            downview_map = cv2.dilate(downview_map, kernel, iterations=1)
            downview_map = torch.from_numpy(downview_map).to(src_device, torch.int32).view(src_shape)
            cur_struct_cond = semantic_colors[downview_map.long(), :]
            cur_struct_cond = resize_height_to_360(cur_struct_cond, target_height=512).permute(0, 2, 3, 1)[..., [2, 1, 0]]

    cur_struct_final = visual_struct(cur_struct_coords, image_size=512, radius=l0_radius)
    cur_image_flow_image = resize_height_to_360(cur_image_flow_image.squeeze(0), target_height=512).permute(0, 2, 3, 1)[
        ..., [2, 1, 0]]
    cur_gt_image = resize_height_to_360(sp_gt_images[0][0], target_height=512).permute(0, 2, 3, 1)[..., [2, 1, 0]]

    cur_struct_image = torch.cat([cur_struct_final, cur_image_flow_image, cur_struct_gt, cur_gt_image, cur_struct_cond], dim=2)
    cur_struct_image = torch.clip(cur_struct_image[0] * 255, 0, 255).cpu().numpy().astype(np.uint8)

    save_key = '{}_g{}_{}_h{}'.format(data_id, save_key, accelerator.process_index, cur_max_height)
    cur_save_path = os.path.join(save_dir, '{}.png'.format(save_key))
    cv2.imwrite(cur_save_path, cur_struct_image)
    print('[Struct] Save to: {}'.format(cur_save_path))

    save_flow_results_to_videos(cur_image_cond_result['render'], save_dir, save_key)


def overall_forward(args, overall_pipe, dense_noise, struct_cond_dict,
                    euler_scheduler, inference_steps, cfg_strength,
                    sp_tensor_list, sp_gt_images, semantic_list,
                    sp_extrinsics_w2c, sp_intrinsics, semantic_colors,
                    scene_voxel_len, render_down_scale, render_shape, accelerator,
                    radius, height_range, num_circles, n_frames, save_dir, data_id, coarse_gt=None, save_key=None):
    cond_type = struct_cond_dict['cond_type']
    cur_struct_cond_stime = time.time()

    if args.struct_type == 'dense':
        struct_result = overall_pipe.structdense_inference(dense_noise, struct_cond_dict, euler_scheduler,
                                                           num_inference_steps=inference_steps,
                                                           cfg_strength=cfg_strength)
        cur_coarse_sp_tensors, cur_struct_coords = struct_result['coarse_latent'], struct_result['level0_voxel']
        cur_refined_sp_latents = cur_coarse_sp_tensors
    else:
        struct_result = overall_pipe.struct_inference(dense_noise, struct_cond_dict, euler_scheduler,
                                                      num_inference_steps=inference_steps, cfg_strength=cfg_strength,
                                                      coarse_gt=coarse_gt)
        cur_coarse_sp_tensors, cur_struct_coords = struct_result['coarse_latent'], struct_result['level0_voxel']
        cur_refined_sp_latents = struct_result['refine_latent']

    if coarse_gt is not None:
        eval_metrics = compute_struct_acc(cur_coarse_sp_tensors, coarse_gt)
        # print(cur_coarse_sp_tensors.coords.shape, coarse_gt.coords.shape)
        coarse_pred_z = torch.mean(cur_coarse_sp_tensors.coords[:, -1].to(torch.float32))
        coarse_gt_z = torch.mean(coarse_gt.coords[:, -1].to(torch.float32))
        print(coarse_pred_z, coarse_gt_z)
    # cur_struct_coords = sp_tensor_list[0]
    # cond_type = 'image-cond'
    if cond_type == 'semantic-cond':
        downview_map = struct_cond_dict['downview_map']
    else:
        downview_map = None

    cur_cond_dict = get_tex_conds(args, cond_type, overall_pipe, cur_struct_coords,
                                  downview_map=downview_map,
                                  sp_gt_images=sp_gt_images,
                                  sp_extrinsics_w2c=sp_extrinsics_w2c,
                                  sp_intrinsics=sp_intrinsics,
                                  semantic_colors=semantic_colors,
                                  scene_voxel_len=scene_voxel_len,
                                  render_down_scale=render_down_scale,
                                  render_shape=render_shape,
                                  accelerator=accelerator)

    cur_trajectories_c2ws = generate_spiral_c2ws(cur_struct_coords.coords[:, 1:], voxel_len=scene_voxel_len,
                                                 radius=radius, height_range=height_range, num_circles=num_circles,
                                                 n_frames=n_frames)
    cur_trajectories_w2cs = torch.inverse(cur_trajectories_c2ws)

    cur_trajectories_intrinsics = sp_intrinsics[0, 0:1].repeat(cur_trajectories_c2ws.shape[0], 1, 1)

    cur_trajectories_c2ws = torch.cat([sp_extrinsics_w2c[0:1, 0], cur_trajectories_w2cs], dim=0)
    cur_trajectories_intrinsics = torch.cat([sp_intrinsics[0:1, 0], cur_trajectories_intrinsics], dim=0)
    # cur_trajectories_c2ws = sp_extrinsics_w2c[0:1, 0]
    # cur_trajectories_intrinsics = sp_intrinsics[0:1, 0]

    cur_image_cond_result = overall_pipe.texgs_inference(cur_struct_coords, cur_cond_dict, euler_scheduler,
                                                         cur_trajectories_c2ws, cur_trajectories_intrinsics,
                                                         num_inference_steps=inference_steps,
                                                         cfg_strength=cfg_strength)

    if isinstance(cur_image_cond_result['render'], list):
        cur_image_flow_image = cur_image_cond_result['render'][0][0:1].clone()  # KHW3
        cur_image_cond_result['render'][0] = cur_image_cond_result['render'][0][1:]
    else:
        cur_image_flow_image = cur_image_cond_result['render'][0:1].clone()  # KHW3
        cur_image_cond_result['render'][0] = cur_image_flow_image

    cur_max_height = (torch.max(cur_struct_coords.coords[:, -1]) - torch.min(
        cur_struct_coords.coords[:, -1])).item() // 10

    l0_radius = 1.0
    cur_struct_gt = visual_struct(sp_tensor_list[0], image_size=256, radius=l0_radius)  # nhwc
    if struct_cond_dict['cond'] is None:
        cur_struct_cond = cur_struct_gt * 0
    else:
        if struct_cond_dict['cond_type'] == 'image-cond':
            cur_struct_cond = visual_struct(struct_cond_dict['cond'], image_size=256, radius=l0_radius)
        else:
            src_shape = downview_map.shape
            src_device = downview_map.device
            downview_map = downview_map.cpu().numpy().astype(np.uint8).squeeze()
            kernel = np.ones((3, 3), np.uint8)
            downview_map = cv2.dilate(downview_map, kernel, iterations=1)
            downview_map = torch.from_numpy(downview_map).to(src_device, torch.int32).view(src_shape)
            cur_struct_cond = semantic_colors[downview_map.long(), :]
            cur_struct_cond = resize_height_to_360(cur_struct_cond, target_height=256).permute(0, 2, 3, 1)[..., [2, 1, 0]]

    cur_class_pred_image = visual_struct(cur_coarse_sp_tensors, normal_scale=32, image_size=256)
    if coarse_gt is not None:
        cur_coarse_gt_image = visual_struct(coarse_gt, normal_scale=32, image_size=256)
        cur_class_pred_image = torch.cat([cur_class_pred_image, cur_coarse_gt_image], dim=2)

    cur_latent_refine_image = visual_struct(cur_refined_sp_latents, normal_scale=32, image_size=256)
    cur_struct_final = visual_struct(cur_struct_coords, image_size=256, radius=l0_radius)
    cur_image_flow_image = resize_height_to_360(cur_image_flow_image.squeeze(0), target_height=256).permute(0, 2, 3, 1)[
        ..., [2, 1, 0]]
    cur_gt_image = resize_height_to_360(sp_gt_images[0][0], target_height=256).permute(0, 2, 3, 1)[..., [2, 1, 0]]

    cur_struct_image = torch.cat(
        [cur_class_pred_image, cur_latent_refine_image, cur_struct_final, cur_image_flow_image, cur_struct_gt,
         cur_gt_image, cur_struct_cond], dim=2)
    cur_struct_image = torch.clip(cur_struct_image[0] * 255, 0, 255).cpu().numpy().astype(np.uint8)

    save_key = '{}_g{}_{}_h{}'.format(data_id, save_key, accelerator.process_index, cur_max_height)
    cur_save_path = os.path.join(save_dir, '{}.png'.format(save_key))
    cv2.imwrite(cur_save_path, cur_struct_image)
    print('[Struct] Save to: {}'.format(cur_save_path))

    save_flow_results_to_videos(cur_image_cond_result['render'], save_dir, save_key)


def parse_args(input_args=None):
    parser = argparse.ArgumentParser(description="VAE training script.")
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        required=False,
        help=(
            "Revision of pretrained model identifier from huggingface.co/models. Trainable model components should be"
            " float32 precision."
        ),
    )
    parser.add_argument(
        "--seed", type=int, default=None, help="A seed for reproducible training."
    )
    parser.add_argument(
        "--adam_weight_decay", type=float, default=1e-2, help="Weight decay to use."
    )
    parser.add_argument(
        "--logging_dir",
        type=str,
        default="logs",
        help=(
            "[TensorBoard](https://www.tensorflow.org/tensorboard) log directory. Will default to"
            " *output_dir/runs/**CURRENT_DATETIME_HOSTNAME***."
        ),
    )
    parser.add_argument(
        "--mixed_precision",
        type=str,
        default=None,
        choices=["fp32", "fp16", "bf16"],
        help=(
            "Whether to use mixed precision. Choose between fp16 and bf16 (bfloat16). Bf16 requires PyTorch >="
            " 1.10.and an Nvidia Ampere GPU. "
        ),
    )
    parser.add_argument(
        "--set_grads_to_none",
        action="store_true",
        help=(
            "Save more memory by using setting grads to None instead of zero. Be aware, that this changes certain"
            " behaviors, so disable this argument if it causes any problems. More info:"
            " https://pytorch.org/docs/stable/generated/torch.optim.Optimizer.zero_grad.html"
        ),
    )
    parser.add_argument(
        "--variant",
        type=str,
        default=None,
        help="Variant of the model files of the pretrained model identifier from huggingface.co/models, 'e.g.' fp16",
    )
    parser.add_argument(
        "--dlc_flag",
        action="store_true",
    )
    parser.add_argument(
        "--data_type",
        type=str,
        default="imagenet",
    )
    parser.add_argument(
        "--res_warm_up_steps",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--use_ema",
        type=bool,
        default=True,
    )
    program_args, other_args = parser.parse_known_args()
    return program_args, other_args


def collate_fn(examples):
    ref_images = torch.stack([example["ref_images"] for example in examples])
    ref_images = ref_images.to(memory_format=torch.contiguous_format).float()

    ref_w2cs = torch.stack([example["ref_w2cs"] for example in examples])
    ref_w2cs = ref_w2cs.to(memory_format=torch.contiguous_format).float()

    intrinsic = torch.stack([example["intrinsic"] for example in examples])
    intrinsic = intrinsic.to(memory_format=torch.contiguous_format).float()

    # grid_idxs = torch.stack([example["grid_idxs"] for example in examples])
    # grid_idxs = grid_idxs.to(memory_format=torch.contiguous_format).long()
    sp_tensors = [example["sp_tensor"] for example in examples]

    jagged_latent_idxs = [example["jagged_latent_idxs"] for example in examples]

    # sp_tensor = sp_tensor.to(memory_format=torch.contiguous_format)
    data_ids = torch.stack([example["data_id"] for example in examples])

    semantics = [example["semantics"].to(torch.uint8).to(memory_format=torch.contiguous_format) for example in examples]

    sp_idxs = []
    sp_feats = []
    for cur_idx, cur_sp_data in enumerate(sp_tensors):
        cur_bidx = cur_sp_data.coords.clone()
        cur_bidx[:, 0] += cur_idx
        sp_idxs.append(cur_bidx)
        sp_feats.append(cur_sp_data.feats)

    bsp_tensor = sp.SparseTensor(feats=torch.cat(sp_feats, dim=0), coords=torch.cat(sp_idxs, dim=0))

    return {
        "ref_images": ref_images,
        "ref_w2cs": ref_w2cs,
        "intrinsics": intrinsic,
        "sp_tensors": sp_tensors,
        "batch_sp": bsp_tensor,
        "data_ids": data_ids,
        'semantics': semantics,
        'jagged_latent_idxs': jagged_latent_idxs,
    }


def main(args):
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir,
                                                      logging_dir=os.path.join(args.output_dir, "logs"))
    # deepspeed_plugin = DeepSpeedPlugin(hf_ds_config='deepspeedconfig_fp16.json', zero3_init_flag=False)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.train_params.gradient_accumulation_steps,
        mixed_precision=args.train_params.mixed_precision,
        # deepspeed_plugin=deepspeed_plugin,
        # log_with=args.report_to,
        project_config=accelerator_project_config,
    )

    # Make one log on every process with the configuration for debugging.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO,
    )
    logger.info(accelerator.state)

    # Handle the repository creation
    if accelerator.is_main_process:
        if args.output_dir is not None:
            os.makedirs(args.output_dir, exist_ok=True)

        tmp_log_dir = os.path.join(args.output_dir, "logs")
        os.makedirs(tmp_log_dir, exist_ok=True)

        writer = SummaryWriter(tmp_log_dir)
        yaml_save_path = os.path.join(args.output_dir, 'config.yaml')
        save_yaml(args, yaml_save_path)
    else:
        writer = None

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float16

    # slat_enc_swin8_B_64l8_fp16.json
    overall_pipe = OverallGenerationPipe(args)
    for param in overall_pipe.parameters():
        param.data = param.data.contiguous()
        param.data.requires_grad = False

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        return model

    overall_pipe = overall_pipe.to(weight_dtype).cuda()

    train_dataset = GSVAEDataset(**args.train_data_params)
    train_dataloader = torch.utils.data.DataLoader(
        train_dataset,
        shuffle=True,
        collate_fn=collate_fn,
        batch_size=args.train_params.train_batch_size,
        num_workers=args.train_val_num_workers,
    )

    val_dataset = GSVAEDataset(**args.val_data_params)
    val_dataloader = torch.utils.data.DataLoader(
        val_dataset,
        shuffle=False,
        collate_fn=collate_fn,
        batch_size=1,
        num_workers=args.train_val_num_workers,
    )

    # 定义 CosineAnnealingLR 调度器
    overall_pipe, train_dataloader, val_dataloader = accelerator.prepare(overall_pipe, train_dataloader, val_dataloader)

    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        accelerator.init_trackers(args.train_params.visual_key, config=tracker_config)

    semantic_colors = torch.tensor(COLORS, dtype=weight_dtype, device=accelerator.device).reshape(-1, 3) / 255
    semantic_colors = semantic_colors.to(weight_dtype)

    euler_scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
    device = overall_pipe.device

    train_resolution = args.train_resolution
    scene_resolution = args.scene_resolution
    latent_resolution = args.latent_resolution
    scene_voxel_len = 1.0 / args.scene_resolution
    latent_voxel_len = 1.0 / args.latent_resolution
    semantic_num = args.flow_param.semantic_num

    inference_steps = args.flow_param.inference_steps
    cfg_strength = args.flow_param.cfg_strength

    render_down_scale = args.render.render_down_scale
    render_shape = (int(args.render.render_height / 2 + 0.5), int(args.render.render_width / render_down_scale + 0.5))
    render_size = (render_shape[1], render_shape[0])
    height_range = [0.4, 1.0]
    n_frames = 450
    num_circles = 2
    radius = args.scene_resolution / 2 * scene_voxel_len * 1.5

    # validation_structrefine(args, overall_pipe, val_dataloader, global_step=0,
    #                              render_down_scale=render_down_scale, render_shape=render_shape,
    #                              accelerator=accelerator)
    height_stride = 5
    val_height_dict = {}
    cur_ridx = 0
    iter_times = 4
    save_dir = './visuals/results_pipe_video_cross_dilate2_diverse/'
    os.makedirs(save_dir, exist_ok=True)
    time_list = []
    for step, batch in enumerate(val_dataloader):
        # if step % 20 > 0:
        #     continue

        # Run the forward pass with autocast
        with torch.no_grad():
            # Convert images to latent space
            # target = batch["pixel_values"].to(device, dtype=weight_dtype)
            sp_tensor_list = batch["sp_tensors"]  # list nx1
            bsp_tensors = batch['batch_sp'].to(device, weight_dtype)
            sp_gt_images = batch["ref_images"].to(device)  # nxkxHxWxc
            sp_extrinsics_w2c = batch["ref_w2cs"].to(device)  # nxkx4x4
            sp_intrinsics = batch["intrinsics"].to(device)  # nxkx3x3
            cur_data_id = batch['data_ids'][0].item()
            semantic_list = batch['semantics']  # list nx1
            batch_size = sp_intrinsics.shape[0]
            jagged_latent_idxs_list = batch["jagged_latent_idxs"]
            assert batch_size == 1, 'Only support batch_size is 1 when inferencing'
            sp_tensor_list[0] = sp_tensor_list[0].to(device, weight_dtype)
            semantic_list[0] = semantic_list[0].to(device)


            cur_struct_sp_uncond, cur_struct_image_struct_sp_cond, \
                cur_struct_image_sem_sp_cond, cur_struct_downview_sp_cond, cur_downview_semantic_map = \
                get_struct_conds(args, sp_tensor_list, semantic_list, sp_extrinsics_w2c, sp_intrinsics,
                                 train_resolution=train_resolution, semantic_num=semantic_num,
                                 input_step=step, scene_voxel_len=scene_voxel_len,
                                 render_down_scale=render_down_scale, render_shape=render_shape,
                                 accelerator=accelerator)

            cur_struct_semanitc_cond_dict = {'cond': cur_struct_downview_sp_cond, 'neg_cond': cur_struct_sp_uncond,
                                             'cond_type': 'semantic-cond', 'downview_map': cur_downview_semantic_map}

            for cur_iter in range(iter_times):
                if args.struct_type == 'dense':
                    cur_dense_noise = torch.randn((batch_size, 32, latent_resolution, latent_resolution, latent_resolution),
                                                  device=device, dtype=weight_dtype)
                else:
                    cur_dense_noise = torch.randn((batch_size, 1, latent_resolution, latent_resolution, latent_resolution),
                                                  device=device, dtype=weight_dtype)
                cur_latents = None
                cur_save_key = 'overall_{}_{}'.format(cur_struct_semanitc_cond_dict['cond_type'], cur_iter)
                overall_forward(args, overall_pipe, cur_dense_noise, cur_struct_semanitc_cond_dict,
                                euler_scheduler, inference_steps, cfg_strength,
                                sp_tensor_list=sp_tensor_list, sp_gt_images=sp_gt_images, semantic_list=semantic_list,
                                sp_extrinsics_w2c=sp_extrinsics_w2c, sp_intrinsics=sp_intrinsics,
                                semantic_colors=semantic_colors,
                                scene_voxel_len=scene_voxel_len, render_down_scale=render_down_scale,
                                render_shape=render_shape, accelerator=accelerator,
                                radius=radius, height_range=height_range, num_circles=num_circles,
                                n_frames=n_frames, save_dir=save_dir, data_id=cur_data_id,
                                coarse_gt=cur_latents, save_key=cur_save_key)

            for cur_iter in range(iter_times):
                if args.struct_type == 'dense':
                    cur_dense_noise = torch.randn((batch_size, 32, latent_resolution, latent_resolution, latent_resolution),
                                                  device=device, dtype=weight_dtype)
                else:
                    cur_dense_noise = torch.randn((batch_size, 1, latent_resolution, latent_resolution, latent_resolution),
                                                  device=device, dtype=weight_dtype)
                cur_latents = None
                cur_save_key = 'tex_{}_{}'.format(cur_struct_semanitc_cond_dict['cond_type'], cur_iter)
                overall_forward(args, overall_pipe, cur_dense_noise, cur_struct_semanitc_cond_dict,
                                euler_scheduler, inference_steps, cfg_strength,
                                sp_tensor_list=sp_tensor_list, sp_gt_images=sp_gt_images, semantic_list=semantic_list,
                                sp_extrinsics_w2c=sp_extrinsics_w2c, sp_intrinsics=sp_intrinsics,
                                semantic_colors=semantic_colors,
                                scene_voxel_len=scene_voxel_len, render_down_scale=render_down_scale,
                                render_shape=render_shape, accelerator=accelerator,
                                radius=radius, height_range=height_range, num_circles=num_circles,
                                n_frames=n_frames, save_dir=save_dir, data_id=cur_data_id,
                                coarse_gt=cur_latents, save_key=cur_save_key)

            for cur_iter in range(iter_times):
                if args.struct_type == 'dense':
                    cur_dense_noise = torch.randn((batch_size, 32, latent_resolution, latent_resolution, latent_resolution),
                                                  device=device, dtype=weight_dtype)
                else:
                    cur_dense_noise = torch.randn((batch_size, 1, latent_resolution, latent_resolution, latent_resolution),
                                                  device=device, dtype=weight_dtype)
                cur_latents = None
                cur_save_key = 'tex_{}_{}'.format(cur_struct_semanitc_cond_dict['cond_type'], cur_iter)
                texture_diverse(args, overall_pipe, cur_dense_noise, cur_struct_semanitc_cond_dict,
                                euler_scheduler, inference_steps, cfg_strength,
                                sp_tensor_list=sp_tensor_list, sp_gt_images=sp_gt_images, semantic_list=semantic_list,
                                sp_extrinsics_w2c=sp_extrinsics_w2c, sp_intrinsics=sp_intrinsics,
                                semantic_colors=semantic_colors,
                                scene_voxel_len=scene_voxel_len, render_down_scale=render_down_scale,
                                render_shape=render_shape, accelerator=accelerator,
                                radius=radius, height_range=height_range, num_circles=num_circles,
                                n_frames=n_frames, save_dir=save_dir, data_id=cur_data_id,
                                coarse_gt=cur_latents, save_key=cur_save_key)

            cur_struct_semanitc_cond_dict['cond_type'] = 'random'
            cur_struct_semanitc_cond_dict['cond'] = None
            for cur_iter in range(iter_times):
                if args.struct_type == 'dense':
                    cur_dense_noise = torch.randn((batch_size, 32, latent_resolution, latent_resolution, latent_resolution),
                                                  device=device, dtype=weight_dtype)
                else:
                    cur_dense_noise = torch.randn((batch_size, 1, latent_resolution, latent_resolution, latent_resolution),
                                                  device=device, dtype=weight_dtype)
                cur_latents = None
                cur_save_key = 'tex_{}_{}'.format(cur_struct_semanitc_cond_dict['cond_type'], cur_iter)
                texture_diverse(args, overall_pipe, cur_dense_noise, cur_struct_semanitc_cond_dict,
                                euler_scheduler, inference_steps, cfg_strength,
                                sp_tensor_list=sp_tensor_list, sp_gt_images=sp_gt_images, semantic_list=semantic_list,
                                sp_extrinsics_w2c=sp_extrinsics_w2c, sp_intrinsics=sp_intrinsics,
                                semantic_colors=semantic_colors,
                                scene_voxel_len=scene_voxel_len, render_down_scale=render_down_scale,
                                render_shape=render_shape, accelerator=accelerator,
                                radius=radius, height_range=height_range, num_circles=num_circles,
                                n_frames=n_frames, save_dir=save_dir, data_id=cur_data_id,
                                coarse_gt=cur_latents, save_key=cur_save_key)


if __name__ == "__main__":
    program_args, other_args = parse_args()
    model_parser = exp.ArgumentParserX(base_config_path='configs/default.yaml')
    model_args = model_parser.parse_args(other_args)
    main(model_args)

