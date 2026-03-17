import argparse
import logging
import os
import random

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
from earthcrafter.models.overall_large_generation_pipe import OverallGenerationPipe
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
    visual_struct, get_aligned_struct_downview_semantics
from earthcrafter.utils.general_utils import compute_params


def get_filename(input_path, with_suffix=False):
    base_name = os.path.basename(input_path)

    if with_suffix:
        return base_name
    result = base_name.rfind('.')
    if result < 0:
        return base_name
    else:
        return base_name[0:result]


def write_list(input_path, input_list):
    line_count = 0
    with open(input_path, 'w') as f:
        for cur_line_data in input_list:
            f.write(cur_line_data + '\n')
            line_count += 1


def collect_dir_path_recurisive_to_list(input_dir, output_list, suffixs=None, dst_dir=None):
    cur_file_names = os.listdir(input_dir)
    count = 0
    for cur_file_name in cur_file_names:
        cur_file = os.path.join(input_dir, cur_file_name)
        if os.path.isdir(cur_file):
            if dst_dir is not None:
                cur_dst_dir = cur_file.replace(input_dir, dst_dir)
                os.makedirs(cur_dst_dir, exist_ok=True)
            collect_dir_path_recurisive_to_list(cur_file, output_list, suffixs)
        else:
            if suffixs is not None:
                if cur_file_name.split('.')[-1] in suffixs:
                    output_list.append(cur_file)
                    count += 1
            else:
                output_list.append(cur_file)
                count += 1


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


def overall_forward(args, overall_pipe, dense_noise, struct_cond_dict,
                    euler_scheduler, inference_steps, cfg_strength,
                    sp_tensor_list, sp_gt_images, semantic_list,
                    sp_extrinsics_w2c, sp_intrinsics, semantic_colors,
                    scene_voxel_len, render_down_scale, render_shape, accelerator,
                    radius, height_range, num_circles, n_frames, save_dir, data_id, coarse_gt=None):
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

    cur_struct_gt = visual_struct(sp_tensor_list[0], image_size=256)  # nhwc
    if struct_cond_dict['cond'] is None:
        cur_struct_cond = cur_struct_gt * 0
    else:
        if struct_cond_dict['cond_type'] == 'image-cond':
            cur_struct_cond = visual_struct(struct_cond_dict['cond'], image_size=256)
        else:
            print(downview_map.shape, semantic_colors.shape)
            cur_struct_cond = semantic_colors[downview_map.long(), :]
            cur_struct_cond = resize_height_to_360(cur_struct_cond, target_height=256).permute(0, 2, 3, 1)[
                ..., [2, 1, 0]]

    cur_class_pred_image = visual_struct(cur_coarse_sp_tensors, normal_scale=32, image_size=256)
    if coarse_gt is not None:
        cur_coarse_gt_image = visual_struct(coarse_gt, normal_scale=32, image_size=256)
        cur_class_pred_image = torch.cat([cur_class_pred_image, cur_coarse_gt_image], dim=2)

    cur_latent_refine_image = visual_struct(cur_refined_sp_latents, normal_scale=32, image_size=256)
    cur_struct_final = visual_struct(cur_struct_coords, image_size=256)
    cur_image_flow_image = resize_height_to_360(cur_image_flow_image.squeeze(0), target_height=256).permute(0, 2, 3, 1)[
        ..., [2, 1, 0]]
    cur_gt_image = resize_height_to_360(sp_gt_images[0][0], target_height=256).permute(0, 2, 3, 1)[..., [2, 1, 0]]

    cur_struct_image = torch.cat(
        [cur_class_pred_image, cur_latent_refine_image, cur_struct_final, cur_image_flow_image, cur_struct_gt,
         cur_gt_image, cur_struct_cond], dim=2)
    cur_struct_image = torch.clip(cur_struct_image[0] * 255, 0, 255).cpu().numpy().astype(np.uint8)

    save_key = 'overall_{}_{}_h{}'.format(cond_type, data_id, cur_max_height)
    cur_save_path = os.path.join(save_dir, '{}.jpg'.format(save_key))
    cv2.imwrite(cur_save_path, cur_struct_image)
    print('[Struct] Save to: {}'.format(cur_save_path))

    save_key = 'overall_{}_{}_h{}'.format(cond_type, data_id, cur_max_height)
    save_flow_results_to_videos(cur_image_cond_result['render'], save_dir, save_key)


def extend_to_square(input_semantics):
    H, W = input_semantics.shape[:2]

    new_image = torch.zeros((2 * H, 2 * W), dtype=input_semantics.dtype, device=input_semantics.device)
    new_image[:H, :W] = input_semantics
    new_image[:H, W:] = torch.flip(input_semantics, (1,))
    new_image[H:, :W] = torch.flip(input_semantics, (0,))
    new_image[H:, W:] = torch.flip(input_semantics, (0, 1))
    return new_image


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

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float16
    overall_pipe = OverallGenerationPipe(args)
    for param in overall_pipe.parameters():
        param.data = param.data.contiguous()
        param.data.requires_grad = False

    overall_pipe = overall_pipe.to(weight_dtype).cuda()

    overall_pipe = accelerator.prepare(overall_pipe)

    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        accelerator.init_trackers(args.train_params.visual_key, config=tracker_config)

    semantic_colors = torch.tensor(COLORS, dtype=weight_dtype, device=accelerator.device).reshape(-1, 3) / 255
    semantic_colors = semantic_colors.to(weight_dtype)

    euler_scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
    scene_voxel_len = 1.0 / args.scene_resolution

    inference_steps = args.flow_param.inference_steps
    cfg_strength = args.flow_param.cfg_strength

    height_range = [0.8, 2.2]
    n_frames = 640
    num_circles = 2.5
    radius = args.scene_resolution / 2 * scene_voxel_len * 1.5
    max_range = 768

    intrinsic = np.eye(3)
    intrinsic[0, 0] = 2041.66146
    intrinsic[1, 1] = 2041.66146
    intrinsic[0, 2] = 1280 / 2.0
    intrinsic[1, 2] = 720 / 2.0
    intrinsic = torch.from_numpy(intrinsic).to(torch.float32).cuda()
    intrinsic = intrinsic.unsqueeze(0).unsqueeze(0)

    render_dict = {}
    render_dict['scene_voxel_len'] = scene_voxel_len
    render_dict['radius'] = radius
    render_dict['height_range'] = height_range
    render_dict['num_circles'] = num_circles
    render_dict['n_frames'] = n_frames

    semantic_dir = 'earthcrafter_assets/test/infinite_semantic/'
    semanitc_list = []
    collect_dir_path_recurisive_to_list(semantic_dir, semanitc_list, suffixs=['png'])

    save_dir = args.output_dir
    os.makedirs(save_dir, exist_ok=True)

    sign_dir = os.path.join(save_dir, 'sign_dir')
    os.makedirs(sign_dir, exist_ok=True)

    cond_type = 'semantic-cond'
    for cur_idx, cur_semantic_path in enumerate(semanitc_list):

        cur_file_name = get_filename(cur_semantic_path)
        cur_data_id = cur_file_name
        cur_rand_id = 0
        save_key = 'overall_video_{}_{}_h{}'.format(cond_type, cur_data_id, cur_rand_id)
        cur_video_save_path = os.path.join(save_dir, '{}_video.mp4'.format(save_key))
        if os.path.isfile(cur_video_save_path):
            continue

        # Run the forward pass with autocast
        with torch.no_grad():
            # Convert images to latent space
            valid_semantics = cv2.imread(cur_semantic_path, -1)[:max_range, :max_range]

            H, W = valid_semantics.shape

            valid_semantics = torch.from_numpy(valid_semantics).cuda().squeeze().to(torch.int32)

            cur_result_dict = overall_pipe.large_generation(
                args, valid_semantics, euler_scheduler,
                semantic_colors=semantic_colors,
                sp_intrinsics=intrinsic,
                num_inference_steps=inference_steps,
                render_dict=render_dict,
                cfg_strength=cfg_strength,
                data_dtype=torch.float16)

            global_l3_dense_coarse = cur_result_dict['global_l3_dense_coarse']
            global_l3_refine_latents = cur_result_dict['global_l3_refine_latents']
            cur_coarse_process_visual = cur_result_dict['visual_image']
            cur_refine_process_visual = cur_result_dict['visual_refine_image']
            cur_global_l0_coords = cur_result_dict['global_l0_coords']
            cur_visual_tex_image = cur_result_dict['visual_tex_image']
            cur_render_images = cur_result_dict['render_images']

            global_l3_dense_coarse_mask = global_l3_dense_coarse > 0
            l3_coarse_coords = torch.argwhere(global_l3_dense_coarse_mask)

            global_l3_dense_refine_mask = torch.sum(torch.abs(global_l3_refine_latents), dim=-1) > 0
            l3_refine_coords = torch.argwhere(global_l3_dense_refine_mask)

            normal_scale = max(global_l3_dense_coarse.shape)
            l3_coarse_coords[:, 1] = global_l3_dense_coarse.shape[1] - l3_coarse_coords[:, 1]
            cur_l3_coarse_image = visual_struct(l3_coarse_coords, normal_scale=normal_scale, image_size=512)
            cur_l3_coarse_z_visual = overall_pipe.draw_dense_from_vertical_view(global_l3_dense_coarse)
            cur_l3_coarse_z_visual = \
            resize_height_to_360(cur_l3_coarse_z_visual, target_height=512).permute(0, 2, 3, 1)[..., [2, 1, 0]].to(
                semantic_colors)

            cur_semantics_visual = semantic_colors[valid_semantics.long(), :]
            cur_semantics_visual = resize_height_to_360(cur_semantics_visual, target_height=512).permute(0, 2, 3, 1)[
                ..., [2, 1, 0]]
            cur_coarse_visual = torch.cat([cur_l3_coarse_image, cur_l3_coarse_z_visual, cur_semantics_visual], dim=2)
            cur_coarse_visual = torch.clip(cur_coarse_visual[0] * 255, 0, 255).cpu().numpy().astype(np.uint8)

            l3_refine_coords[:, 1] = global_l3_refine_latents.shape[1] - l3_refine_coords[:, 1]
            cur_l3_refine_image = visual_struct(l3_refine_coords, normal_scale=normal_scale, image_size=512)
            cur_l3_refine_z_visual = overall_pipe.draw_dense_from_vertical_view(
                global_l3_dense_refine_mask.to(torch.float16))
            cur_l3_refine_z_visual = \
            resize_height_to_360(cur_l3_refine_z_visual, target_height=512).permute(0, 2, 3, 1)[..., [2, 1, 0]].to(
                semantic_colors)
            cur_refine_visual = torch.cat([cur_l3_refine_image, cur_l3_refine_z_visual, cur_semantics_visual], dim=2)
            cur_refine_visual = torch.clip(cur_refine_visual[0] * 255, 0, 255).cpu().numpy().astype(np.uint8)
            #
            cur_coarse_process_visual = torch.clip(cur_coarse_process_visual * 255, 0, 255).cpu().numpy().astype(
                np.uint8)

            cur_global_l0_coords[:, 1] = W - cur_global_l0_coords[:, 1]
            norma_scale = torch.max(cur_global_l0_coords[:, :2]).cpu().item()
            cur_l0_struct_image = visual_struct(cur_global_l0_coords, normal_scale=norma_scale, image_size=512)
            cur_l0_struct_image = torch.clip(cur_l0_struct_image[0] * 255, 0, 255).cpu().numpy().astype(np.uint8)

            cur_rand_id = 0  # np.random.randint(0, 1e5, 1)[0]
            # cur_max_height = (torch.max(l3_coarse_coords[:, -1]) - torch.min(l3_coarse_coords[:, -1])).item() // 10
            save_key = 'overall_coarse_process_{}_{}_rand{}'.format(cond_type, cur_data_id, cur_rand_id)
            cur_save_path = os.path.join(save_dir, '{}.jpg'.format(save_key))
            cv2.imwrite(cur_save_path, cur_coarse_process_visual)
            print('[Struct] Save to: {}'.format(cur_save_path))

            save_key = 'overall_coarse_global_{}_{}_rand{}'.format(cond_type, cur_data_id, cur_rand_id)
            cur_save_path = os.path.join(save_dir, '{}.jpg'.format(save_key))
            cv2.imwrite(cur_save_path, cur_coarse_visual)
            print('[Struct] Save to: {}'.format(cur_save_path))

            cur_refine_process_visual = torch.clip(cur_refine_process_visual * 255, 0, 255).cpu().numpy().astype(
                np.uint8)
            save_key = 'overall_refine_process_{}_{}_rand{}'.format(cond_type, cur_data_id, cur_rand_id)
            cur_save_path = os.path.join(save_dir, '{}.jpg'.format(save_key))
            cv2.imwrite(cur_save_path, cur_refine_process_visual)
            print('[Struct] Save to: {}'.format(cur_save_path))

            save_key = 'overall_refine_global_{}_{}_rand{}'.format(cond_type, cur_data_id, cur_rand_id)
            cur_save_path = os.path.join(save_dir, '{}.jpg'.format(save_key))
            cv2.imwrite(cur_save_path, cur_refine_visual)
            print('[Struct] Save to: {}'.format(cur_save_path))

            save_key = 'overall_l0_global_{}_{}_rand{}'.format(cond_type, cur_data_id, cur_rand_id)
            cur_save_path = os.path.join(save_dir, '{}.jpg'.format(save_key))
            cv2.imwrite(cur_save_path, cur_l0_struct_image)
            print('[Struct] Save to: {}'.format(cur_save_path))

            cur_visual_tex_image = torch.clip(cur_visual_tex_image * 255, 0, 255).cpu().numpy().astype(np.uint8)
            save_key = 'overall_tex_process_{}_{}_rand{}'.format(cond_type, cur_data_id, cur_rand_id)
            cur_save_path = os.path.join(save_dir, '{}.jpg'.format(save_key))
            cv2.imwrite(cur_save_path, cur_visual_tex_image)
            print('[Struct] Save to: {}'.format(cur_save_path))

            save_key = 'overall_video_{}_{}_h{}'.format(cond_type, cur_data_id, cur_rand_id)
            save_flow_results_to_videos(cur_render_images, save_dir, save_key)


if __name__ == "__main__":
    program_args, other_args = parse_args()
    model_parser = exp.ArgumentParserX(base_config_path='configs/default.yaml')
    model_args = model_parser.parse_args(other_args)
    main(model_args)

