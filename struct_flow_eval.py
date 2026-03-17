import argparse
import logging
import os
from pycg import exp
import cv2
import copy
import json
import torch
import math
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
import torch.distributed as dist
from torch.utils.data import WeightedRandomSampler

from accelerate import DistributedDataParallelKwargs, DeepSpeedPlugin
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from earthcrafter.utils.image_utils import watermark_mask
from diffusers.training_utils import EMAModel
from accelerate import DistributedDataParallelKwargs

from tqdm.auto import tqdm
from datetime import timedelta

from earthcrafter.utils.image_utils import COLORS
from earthcrafter.modules.utils import sp_to_vdb
from earthcrafter.modules import sparse as sp
from earthcrafter.models.struct_flow_pipe import StructFlowPipe
from earthcrafter.models.struct_refine_flow_pipe import StructRefineFlowPipe
from earthcrafter.loss.sp_vae_loss import SpVaeLoss
from earthcrafter.dataloaders.sp_struct_flow_loader import StructFlowDataset as GSVAEDataset
from earthcrafter.lr_schedule.lr_utils import WarmupIterLRScheduler
from earthcrafter.utils.image_utils import draw_semantics, resize_height_to_360
from earthcrafter.renderers.voxel_render import get_struct_conditions, get_semantic_feats, get_empty_struct_conditions, \
    visual_struct

from torch.utils.tensorboard import SummaryWriter
from omegaconf import OmegaConf

logger = logging.getLogger(__name__)

from diffusers.schedulers import FlowMatchEulerDiscreteScheduler
from diffusers.training_utils import compute_density_for_timestep_sampling, compute_loss_weighting_for_sd3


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


def gather_results(global_metrics, latent_metrics, total_num):
    total_num = torch.tensor([total_num], dtype=torch.float64).cuda()
    dist.all_reduce(total_num, op=dist.ReduceOp.SUM)
    dist.all_reduce(global_metrics, op=dist.ReduceOp.SUM)
    dist.all_reduce(latent_metrics, op=dist.ReduceOp.SUM)
    global_metrics = global_metrics / total_num * 100
    latent_metrics = latent_metrics / total_num * 100
    return global_metrics.squeeze(), latent_metrics.squeeze()


def gather_fid(fid_score):
    t = torch.tensor([fid_score, 1], dtype=torch.float64).cuda()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    fid_score = t[0] / t[-1]
    # print('total_samples:{}  GatherSamples:{}'.format(total_samples, t[-1]))
    return fid_score.item()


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


def split_cat(input_images):
    if input_images.shape[3] == 1280:  # nhwc
        image_splits = torch.split(input_images, 2, dim=3)
        merge_image = torch.cat(image_splits, dim=0)
    else:
        merge_image = input_images

    return merge_image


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


def validation(args,
               structflow_pipe,
               val_data,
               latent_mean,
               latent_std,
               loss_metric,
               tb_writer,
               render_down_scale,
               render_shape,
               weight_dtype,
               global_step,
               accelerator):
    device = accelerator.device
    torch.cuda.empty_cache()
    val_image_num = 5
    print('Rank-{} Evaluating {} items....'.format(accelerator.process_index, len(val_data)))
    with torch.no_grad():
        val_images = []
        iter_idx = 0
        cur_ridx = 0  # batch_size only support 1
        voxel_len = 1.0 / args.resolution
        euler_scheduler = FlowMatchEulerDiscreteScheduler(shift=args.flow_param.scheduler_shift)

        height_stride = 255 // val_image_num
        val_image_dict = dict()
        latent_image_dict = dict()

        semantic_num = args.flow_param.semantic_num
        src_resolution = args.resolution
        latent_resolution = args.latent_resolution

        total_num = 0.0
        latent_metrics = None
        global_metrics = None

        structflow_pipe.struct_flowmodel.eval()
        for batch in val_data:

            with accelerator.accumulate(structflow_pipe):

                # target = batch["pixel_values"].to(device, dtype=weight_dtype)
                sp_tensor_list = batch["sp_tensors"]  # list nx1
                semantic_list = batch['semantics']  # list nx1
                sp_extrinsics_w2c = batch["ref_w2cs"][0].to(device, torch.float32)  # nxkx4x4
                sp_intrinsics = batch["intrinsics"][0].to(device, torch.float32)  # nxkx3x3
                cur_data_id = batch['data_ids'][0].item()

                condition_images_idxs = [0, ] if args.use_condition_branch else [0]
                for cur_pose_idx in condition_images_idxs:
                    cur_latents = structflow_pipe.encoder_forward(sp_tensor_list[cur_ridx],
                                                                  sample_posterior=args.flow_param.use_sample,
                                                                  return_raw=False)['z']
                    cur_latents = cur_latents.replace((cur_latents.feats - latent_mean) / latent_std)
                    if 'refine' in args.struct_flow_type:
                        cur_dense_latents = prepare_refine_gt_latent(args, cur_latents, latent_resolution)
                    else:
                        cur_dense_latents = prepare_gt_latent(args, cur_latents, latent_resolution)
                    # print('bsp_tensors:', bsp_tensors.feats.shape, 'cur_latents:', cur_latents.feats.shape)
                    device = cur_dense_latents.device
                    if args.use_condition_branch:

                        # uncond
                        cur_uncond_grids = get_empty_struct_conditions(src_resolution, device=device)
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
                        cur_uncond_grids = get_empty_struct_conditions(src_resolution, device=device)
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
                    cur_uncond_results = structflow_pipe.inference_pipe_eval(cur_dense_latents, cur_cond_dict,
                                                                             latent_mean, latent_std,
                                                                             euler_scheduler,
                                                                             num_inference_steps=args.flow_param.inference_steps,
                                                                             cfg_strentgh=args.flow_param.cfg_strength)

                    cur_cond_dict = {'cond': cur_image_cond_sp_tensor, 'neg_cond': cur_uncond_sp_tensor,
                                     'cond_type': 'image-cond'}
                    cur_image_cond_results = structflow_pipe.inference_pipe_eval(cur_dense_latents, cur_cond_dict,
                                                                                 latent_mean, latent_std,
                                                                                 euler_scheduler,
                                                                                 num_inference_steps=args.flow_param.inference_steps,
                                                                                 cfg_strentgh=args.flow_param.cfg_strength)

                    # cur_cond_dict = {'cond': cur_image_cond_wo_sem_sp_tensor, 'neg_cond': cur_uncond_sp_tensor, 'cond_type': 'image-cond'}
                    # cur_image_wosem_cond_results = structflow_pipe.inference_pipe_eval(cur_dense_latents, cur_cond_dict,
                    #                                                         latent_mean, latent_std,
                    #                                                         euler_scheduler,
                    #                                                         num_inference_steps=args.flow_param.inference_steps,
                    #                                                         cfg_strentgh=args.flow_param.cfg_strength)
                    #
                    # cur_cond_dict = {'cond': cur_downview_cond_sp_tensor, 'neg_cond': cur_uncond_sp_tensor, 'cond_type': 'semantic-cond'}
                    # cur_downview_cond_results = structflow_pipe.inference_pipe_eval(cur_dense_latents, cur_cond_dict,
                    #                                                         latent_mean, latent_std,
                    #                                                         euler_scheduler,
                    #                                                         num_inference_steps=args.flow_param.inference_steps,
                    #                                                         cfg_strentgh=args.flow_param.cfg_strength)

                cur_max_height = torch.max(sp_tensor_list[cur_ridx].coords[:, -1]).item()
                cur_height_key = cur_max_height // height_stride

                if not args.structflow_network.only_struct and cur_uncond_results[1] is not None:
                    cur_gt_struct_image = visual_struct(sp_tensor_list[cur_ridx])  # nhwc
                    cur_uncond_struct_image = visual_struct(cur_uncond_results[1])
                    if args.use_condition_branch:
                        cur_image_cond_struct_image = visual_struct(cur_image_cond_results[1])
                        cur_image = torch.cat(
                            [cur_gt_struct_image, cur_image_cond_struct_image, cur_uncond_struct_image], dim=2)
                    else:
                        cur_image = torch.cat([cur_gt_struct_image, cur_uncond_struct_image], dim=2)

                    val_image_dict[cur_height_key] = torch.clip(cur_image, 0, 1).permute(0, 3, 1, 2)

                cur_gt_latent_image = visual_struct(cur_latents, normal_scale=32, image_size=256)  # nhwc
                cur_uncond_latent_image = visual_struct(cur_uncond_results[0], normal_scale=32, image_size=256)
                if args.use_condition_branch:
                    cur_image_cond_latent_image = visual_struct(cur_image_cond_results[0], normal_scale=32,
                                                                image_size=256)
                    cur_image = torch.cat([cur_gt_latent_image, cur_image_cond_latent_image, cur_uncond_latent_image],
                                          dim=2)
                else:
                    cur_image = torch.cat([cur_gt_latent_image, cur_uncond_latent_image], dim=2)

                if iter_idx % 10 == 0 and accelerator.is_main_process:
                    latent_image_dict[cur_height_key] = torch.clip(cur_image, 0, 1).permute(0, 3, 1, 2)
                    cur_image = torch.clip(cur_image[0] * 255, 0, 255).cpu().numpy().astype(np.uint8)
                    save_dir = './visual_structflow/'
                    os.makedirs(save_dir, exist_ok=True)
                    cur_save_path = '{}/struct_latent_data-{}.jpg'.format(save_dir, cur_data_id)
                    cv2.imwrite(cur_save_path, cur_image)
                    print(cur_save_path)

            cur_latent_metrics = compute_struct_acc(cur_image_cond_results[0], cur_latents)
            if latent_metrics is None:
                latent_metrics = cur_latent_metrics
            else:
                latent_metrics += cur_latent_metrics

            if not args.structflow_network.only_struct and cur_image_cond_results[1] is not None:
                cur_global_metrics = compute_struct_acc(cur_image_cond_results[1], sp_tensor_list[cur_ridx])
                if global_metrics is None:
                    global_metrics = cur_global_metrics
                else:
                    global_metrics += cur_global_metrics
            total_num += 1

            # print(render_image.shape, render_invalid_mask.shape, sp_gt_image.shape)
            iter_idx += 1
            # if global_step <= 1 and iter_idx > 5:
            #     break
            if iter_idx % 10 == 0 and accelerator.is_main_process:
                print('Total:{}  CurIdx:{}'.format(len(val_data), iter_idx))
            # print(tensor_img.size())
        if accelerator.is_main_process:
            for cur_key in latent_image_dict:
                tb_writer.add_images("alatent_image{}".format(cur_key), latent_image_dict[cur_key], global_step)
                if not args.structflow_network.only_struct and global_metrics is not None:
                    tb_writer.add_images("val_image{}".format(cur_key), val_image_dict[cur_key], global_step)

        print('Rank:{0} Validation Metrics: latent_metrics:{1}'.format(accelerator.process_index,
                                                                       (
                                                                                   latent_metrics / total_num * 100).cpu().numpy()))
        if not args.structflow_network.only_struct and global_metrics is not None:
            print('Rank:{0} Validation Metrics: global_metrics:{1}'.format(accelerator.process_index, (
                    global_metrics / total_num * 100).cpu().numpy()))

        if global_metrics is None:
            gather_global_metrics, gather_latent_metrics = gather_results(latent_metrics.clone(), latent_metrics,
                                                                          total_num)
        else:
            gather_global_metrics, gather_latent_metrics = gather_results(global_metrics, latent_metrics, total_num)

        structflow_pipe.struct_flowmodel.train()
        if accelerator.is_main_process:
            if global_metrics is not None:
                tb_writer.add_scalar('val/global_precision', gather_global_metrics[0].item(), global_step)
                tb_writer.add_scalar('val/global_recall', gather_global_metrics[1].item(), global_step)
                tb_writer.add_scalar('val/global_miou', gather_global_metrics[2].item(), global_step)
                print('[global_metrics]:Precision:{0:.2f}  Recall:{1:.2f}   mIoU:{2:.2f}'.format(
                    gather_global_metrics[0].item(),
                    gather_global_metrics[1].item(),
                    gather_global_metrics[2].item()))

            tb_writer.add_scalar('val/latent_precision', gather_latent_metrics[0].item(), global_step)
            tb_writer.add_scalar('val/latent_recall', gather_latent_metrics[1].item(), global_step)
            tb_writer.add_scalar('val/latent_miou', gather_latent_metrics[2].item(), global_step)

            print('[latent_metrics]:Precision:{0:.2f}  Recall:{1:.2f}   mIoU:{2:.2f}'.format(
                gather_latent_metrics[0].item(),
                gather_latent_metrics[1].item(),
                gather_latent_metrics[2].item()))

            print('gt_value:{0:.2f} activate_value_threshold:{1:.2f} activate_count_threshold:{2:.0f}'.format(
                structflow_pipe.struct_flowmodel.gt_value,
                structflow_pipe.activate_value_threshold,
                structflow_pipe.activate_count_threshold))

def prepare_refine_gt_latent(args, input_latents, input_latent_resolution):
    batch_size = input_latents.shape[0]

    coords = input_latents.coords
    if args.structflow_network.struct_type == 'append':
        channel = input_latents.feats.shape[1] + 1
        feats = input_latents.feats
        dense_latents = torch.zeros((batch_size, channel, input_latent_resolution, input_latent_resolution,
                                     input_latent_resolution), dtype=input_latents.feats.dtype).to(input_latents.feats.device)
        dense_latents[coords[:, 0], :feats.shape[1], coords[:, 1], coords[:, 2], coords[:, 3]] = feats
        dense_latents[:, feats.shape[1], ...] = -args.structflow_network.gt_value
        dense_latents[coords[:, 0], feats.shape[1], coords[:, 1], coords[:, 2], coords[:, 3]] = args.structflow_network.gt_value

    else:
        channel = input_latents.feats.shape[1]
        feats = input_latents.feats
        dense_latents = torch.zeros((batch_size, channel, input_latent_resolution, input_latent_resolution,
                                     input_latent_resolution), dtype=input_latents.feats.dtype).to(input_latents.feats.device)
        dense_latents[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]] = feats

    return dense_latents

def prepare_gt_latent(args, input_latents, input_latent_resolution):
    batch_size = input_latents.shape[0]
    if args.structflow_network.only_struct:
        channel = 1
        feats = args.structflow_network.gt_value
    else:
        channel = input_latents.feats.shape[1]
        feats = input_latents.feats
    dense_latents = torch.zeros((batch_size, channel, input_latent_resolution, input_latent_resolution,
                                 input_latent_resolution), dtype=input_latents.feats.dtype).to(
        input_latents.feats.device)

    # print('SparseRate:{}'.format(100 * input_latents.coords.shape[0] / (input_latent_resolution * input_latent_resolution * input_latent_resolution * batch_size)))

    coords = input_latents.coords
    dense_latents[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]] = feats
    return dense_latents


def prepare_foreground_mask(input_dense_target, input_latents, input_sparse_pred):
    latent_coords = input_latents.coords
    pred_coords = input_sparse_pred.coords

    n, c, h, w, t = input_dense_target.shape

    mask = torch.zeros((n, h, w, t), dtype=torch.float16).to(input_dense_target.device) > 0.5

    mask[latent_coords[:, 0], latent_coords[:, 1], latent_coords[:, 2], latent_coords[:, 3]] = True
    mask[pred_coords[:, 0], pred_coords[:, 1], pred_coords[:, 2], pred_coords[:, 3]] = True
    return mask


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
    }


def main(args):
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir,
                                                      logging_dir=os.path.join(args.output_dir, "logs"))
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    deepspeed_plugin = DeepSpeedPlugin(hf_ds_config='deepspeedconfig_{}.json'.format(args.train_params.mixed_precision),
                                       zero3_init_flag=False)
    accelerator = Accelerator(
        gradient_accumulation_steps=args.train_params.gradient_accumulation_steps,
        mixed_precision=args.train_params.mixed_precision,
        deepspeed_plugin=deepspeed_plugin,
        # log_with=args.report_to,
        project_config=accelerator_project_config,
        kwargs_handlers=[kwargs],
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

        tmp_log_dir = os.path.join(args.output_dir, "eval_logs")
        os.makedirs(tmp_log_dir, exist_ok=True)

        writer = SummaryWriter(tmp_log_dir)
        yaml_save_path = os.path.join(args.output_dir, 'config.yaml')
        save_yaml(args, yaml_save_path)
    else:
        writer = None

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    if args.train_params.mixed_precision == "fp16":
        weight_dtype = torch.float16
    elif args.train_params.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16

    if hasattr(args, 'seed'):
        set_seed(args.seed)
        print('RanK:{} Seed:{}'.format(accelerator.process_index, args.seed))

    # slat_enc_swin8_B_64l8_fp16.json
    if args.struct_flow_type == 'refine':
        structflow_pipe = StructRefineFlowPipe(args)
    else:
        structflow_pipe = StructFlowPipe(args)

    for param in structflow_pipe.parameters():
        param.data = param.data.contiguous()

    sp_loss = SpVaeLoss(args.loss)

    if args.use_ema:
        ema_model = copy.deepcopy(structflow_pipe.struct_flowmodel)
        ema_model = EMAModel(
            ema_model.parameters(),
            foreach=True,
            decay=args.ema_decay,
            ema_decay_step=args.ema_decay_step,
        )
    else:
        ema_model = None

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        return model

    params_to_optimize = []
    for name, param in structflow_pipe.struct_flowmodel.named_parameters():
        if param.requires_grad:
            params_to_optimize.append(param)

    optimizer_class = torch.optim.AdamW
    optimizer = optimizer_class(
        params_to_optimize,
        lr=args.learning_rate.init,
        betas=(args.learning_rate.adam_beta1, args.learning_rate.adam_beta2),
        weight_decay=args.learning_rate.adam_weight_decay,
        eps=args.learning_rate.adam_epsilon,
    )

    struct_vae_weights = torch.load(args.struct_vae_network.pretrained_path, map_location="cpu")
    structflow_pipe.struct_vae.load_state_dict(struct_vae_weights['module'], strict=True)
    print("[Load struct_vae_weights] from path:{}".format(args.struct_vae_network.pretrained_path))

    if os.path.isfile(args.pretrained_path):
        if args.use_ema:
            print("[Load Pretrained] Model:to model and ema_model, path:{}".format(args.pretrained_path))
            weights = torch.load(args.pretrained_path, map_location="cpu")
            # here the weights are different from ema_model (maybe some new weights are in ema_model/unet)
            structflow_pipe.struct_flowmodel.load_state_dict(weights['module'], strict=True)  # unet load first
            ema_model.load_state_dict \
                ({"shadow_params": [p.clone().detach() for p in list(structflow_pipe.struct_flowmodel.parameters())]})
        else:
            print("[Load Pretrained] Model to model, path:{}".format(args.pretrained_path))
            weights = torch.load(args.pretrained_path, map_location="cpu")
            structflow_pipe.struct_flowmodel.load_state_dict(weights['module'], strict=True)

    train_dataset = GSVAEDataset(**args.train_data_params)
    if args.train_data_params.use_height_sampling:
        sample_weights = torch.from_numpy(train_dataset.heights)
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=sample_weights.shape[0],
            replacement=True
        )
        print('[train_dataloader]using height sampling')
        # Create DataLoader with sampler
        train_dataloader = torch.utils.data.DataLoader(
            train_dataset,
            sampler=sampler,  # Add the sampler here
            shuffle=False,  # Must be False when using a sampler
            collate_fn=collate_fn,
            batch_size=args.train_params.train_batch_size,
            num_workers=args.train_val_num_workers,
        )

    else:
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
    lr_scheduler = WarmupIterLRScheduler(optimizer, total_iters=args.train_params.max_train_steps, **args.learning_rate)

    structflow_pipe, optimizer, train_dataloader, val_dataloader = accelerator.prepare(structflow_pipe, optimizer,
                                                                                       train_dataloader, val_dataloader)

    sp_loss.to(structflow_pipe.device)
    # erode_layer = ErodeConvLayer().eval()
    # erode_layer.to(sp_vae.device)

    if args.use_ema:
        ema_model.to(accelerator.device, dtype=weight_dtype)

    # Scheduler and math around the number of training steps.
    overrode_max_train_steps = False
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.train_params.gradient_accumulation_steps)
    if args.train_params.max_train_steps is None:
        args.train_params.max_train_steps = args.train_params.num_train_epochs * num_update_steps_per_epoch
        overrode_max_train_steps = True

    # We need to recalculate our total training steps as the size of the training dataloader may have changed.
    num_update_steps_per_epoch = math.ceil(len(train_dataloader) / args.train_params.gradient_accumulation_steps)

    if overrode_max_train_steps:
        args.train_params.max_train_steps = args.train_params.num_train_epochs * num_update_steps_per_epoch
    # Afterwards we recalculate our number of training epochs
    args.train_params.num_train_epochs = math.ceil(args.train_params.max_train_steps / num_update_steps_per_epoch)

    # Train!
    total_batch_size = (
            args.train_params.train_batch_size * accelerator.num_processes * args.train_params.gradient_accumulation_steps)
    if accelerator.is_main_process:
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {len(train_dataset)}")
        logger.info(f"  Num batches each epoch = {len(train_dataloader)}")
        logger.info(f"  Num Epochs = {args.train_params.num_train_epochs}")
        logger.info(f"  Instantaneous batch size per device = {args.train_params.train_batch_size}")
        logger.info(f"  Total train batch size (w. parallel, distributed & accumulation) = {total_batch_size}")
        logger.info(f"  Gradient Accumulation steps = {args.train_params.gradient_accumulation_steps}")
        logger.info(f"  Total optimization steps = {args.train_params.max_train_steps}")

    initial_global_step = 0
    global_step = 0
    first_epoch = 0
    visual_num = 25
    visual_stride = len(train_dataloader) // visual_num
    visual_stride = max(visual_stride, 30)

    noise_scheduler = FlowMatchEulerDiscreteScheduler(shift=args.flow_param.scheduler_shift)
    noise_scheduler_copy = copy.deepcopy(noise_scheduler)

    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        accelerator.init_trackers(args.train_params.visual_key, config=tracker_config)

    # Some configurations require autocast to be disabled.
    enable_autocast = True
    if torch.backends.mps.is_available() or \
            (accelerator.mixed_precision == "fp16" or accelerator.mixed_precision == "bf16"):
        enable_autocast = False

    progress_bar = tqdm(range(0, args.train_params.max_train_steps), initial=initial_global_step, desc="Steps",
                        disable=not accelerator.is_main_process, )

    device = structflow_pipe.device
    iter_count = 0
    voxel_len = 1.0 / args.resolution
    watermask_rect = None
    render_down_scale = args.render.render_down_scale
    render_shape = (int(args.render.render_height / 2 + 0.5), int(args.render.render_width / render_down_scale + 0.5))
    render_size = (render_shape[1], render_shape[0])

    mean_std_path = 'scene/global_struct_data3/conv_large_kl1e5_fullattn_fixvdb/latent_stastics_online_False.pkl'
    mean_std = torch.load(mean_std_path, map_location="cpu")
    latent_mean = mean_std['mean'].reshape(1, args.latent_channels).to(accelerator.device).type(weight_dtype)
    latent_std = mean_std['std'].reshape(1, args.latent_channels).to(accelerator.device).type(weight_dtype)

    validation(args, structflow_pipe, val_dataloader, latent_mean, latent_std, sp_loss, writer,
               render_down_scale,
               render_shape=render_shape, weight_dtype=weight_dtype, global_step=global_step,
               accelerator=accelerator)

    accelerator.end_training()


if __name__ == "__main__":
    program_args, other_args = parse_args()
    model_parser = exp.ArgumentParserX(base_config_path='configs/default.yaml')
    model_args = model_parser.parse_args(other_args)
    main(model_args)

