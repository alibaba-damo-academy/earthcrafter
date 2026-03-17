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

from earthcrafter.utils.image_utils import draw_semantics, COLORS

from earthcrafter.modules import sparse as sp
from earthcrafter.models.overall_generation_pipe import OverallGenerationPipe
# from earthcrafter.dataloaders.sp_loader3 import TexFlowDataset as GSVAEDataset
from earthcrafter.dataloaders.struct_refine_flow_loader import StructRefineFlowDataset as GSVAEDataset
from earthcrafter.lr_schedule.lr_utils import WarmupIterLRScheduler
from earthcrafter.renderers.voxel_render import get_conditions, get_empty_conditions, get_aligned_downview_semantics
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

    return cur_uncond_sp_tensor, cur_downview_cond_sp_tensor, downview_semantic_map


def get_tex_conds(args, model_pipe, sp_tensor, cond_type, downview_map, semantic_colors):
    cur_uncond_grids, cur_uncond_fluxfeat, cur_uncond_voxel_idxs = get_empty_conditions(sp_tensor,
                                                                                        args.texflow_network.cond_in_channels,
                                                                                        args.flow_param.uncond_fetch_num,
                                                                                        uncond_value=args.flow_param.uncond_value,
                                                                                        is_inference=True)
    cur_uncond_spfeats = sp.SparseTensor(feats=cur_uncond_fluxfeat,
                                         coords=cur_uncond_grids,
                                         shape=torch.Size((1, cur_uncond_fluxfeat.shape[1])),
                                         layout=[slice(0, cur_uncond_grids.shape[0])])

    if cond_type == 'empty':
        cur_cond_dict = {'cond': None, 'neg_cond': cur_uncond_spfeats}

    else:
        cur_tex_valid_grids, cur_tex_valid_sem_feats, cur_tex_valid_voxel_idxs, cur_tex_cond_image = \
            get_aligned_downview_semantics(model_pipe, sp_tensor,
                                           input_semantics=downview_map,
                                           voxel_len=None,
                                           sp_intrinsics=None,
                                           downview_map=downview_map,
                                           semantic_num=25,
                                           semantic_colors=semantic_colors,
                                           device=downview_map.device)

        cur_semantic_cond_feats = sp.SparseTensor(feats=cur_tex_valid_sem_feats,
                                                  coords=cur_tex_valid_grids,
                                                  shape=torch.Size((1, cur_tex_valid_sem_feats.shape[1])),
                                                  layout=[slice(0, cur_tex_valid_grids.shape[0])])
        cur_cond_dict = {'cond': cur_semantic_cond_feats, 'neg_cond': cur_uncond_spfeats}
    return cur_cond_dict


def semantic_forward(args, overall_pipe, dense_noise, struct_cond_dict,
                     euler_scheduler, inference_steps, cfg_strength,
                     sp_intrinsics, semantic_colors,
                     scene_voxel_len, accelerator,
                     radius, height_range, num_circles, n_frames, save_dir, data_id, coarse_gt=None):
    cond_type = struct_cond_dict['cond_type']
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

    if cond_type == 'semantic-cond':
        downview_map = struct_cond_dict['downview_map']
    else:
        downview_map = None

    cur_cond_dict = get_tex_conds(args, overall_pipe, cur_struct_coords, cond_type,
                                  downview_map=downview_map,
                                  semantic_colors=semantic_colors)

    cur_trajectories_c2ws = generate_spiral_c2ws(cur_struct_coords.coords[:, 1:], voxel_len=scene_voxel_len,
                                                 radius=radius, height_range=height_range, num_circles=num_circles,
                                                 n_frames=n_frames)
    cur_trajectories_w2cs = torch.inverse(cur_trajectories_c2ws)
    cur_trajectories_intrinsics = sp_intrinsics[0, 0:1].repeat(cur_trajectories_c2ws.shape[0], 1, 1)

    # cur_trajectories_c2ws = torch.cat([sp_extrinsics_w2c[0:1, 0], cur_trajectories_w2cs], dim=0)
    # cur_trajectories_intrinsics = torch.cat([sp_intrinsics[0:1, 0], cur_trajectories_intrinsics], dim=0)
    # cur_trajectories_c2ws = sp_extrinsics_w2c[0:1, 0]
    # cur_trajectories_intrinsics = sp_intrinsics[0:1, 0]

    cur_image_cond_result = overall_pipe.texgs_inference(cur_struct_coords, cur_cond_dict, euler_scheduler,
                                                         cur_trajectories_w2cs, cur_trajectories_intrinsics,
                                                         num_inference_steps=inference_steps,
                                                         cfg_strength=cfg_strength)

    cur_max_height = (torch.max(cur_struct_coords.coords[:, -1]) - torch.min(
        cur_struct_coords.coords[:, -1])).item() // 10

    if isinstance(cur_image_cond_result['render'], list):
        cur_image_flow_image = cur_image_cond_result['render'][0][0:1].clone()  # KHW3
    else:
        cur_image_flow_image = cur_image_cond_result['render'][0:1].clone()  # KHW3

    cur_image_flow_image = resize_height_to_360(cur_image_flow_image.squeeze(0), target_height=256).permute(0, 2, 3, 1)[
        ..., [2, 1, 0]]

    l0_radius = 1.0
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

    cur_struct_image = torch.cat(
        [cur_class_pred_image, cur_latent_refine_image, cur_struct_final, cur_image_flow_image, cur_struct_cond], dim=2)
    cur_struct_image = torch.clip(cur_struct_image[0] * 255, 0, 255).cpu().numpy().astype(np.uint8)

    save_key = 'infer_sem_{}_h{}'.format(data_id, cur_max_height)
    cur_save_path = os.path.join(save_dir, '{}.jpg'.format(save_key))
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
    parser.add_argument(
        "--infer_output",
        type=str,
        default="./infer_output/semantic",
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

    logging.basicConfig(
        format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
        level=logging.INFO)
    logger.info(accelerator.state)

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float16

    # slat_enc_swin8_B_64l8_fp16.json
    overall_pipe = OverallGenerationPipe(args)
    for param in overall_pipe.parameters():
        param.data = param.data.contiguous()
        param.data.requires_grad = False

    overall_pipe = overall_pipe.to(weight_dtype).cuda()

    # 定义 CosineAnnealingLR 调度器
    overall_pipe = accelerator.prepare(overall_pipe)

    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        accelerator.init_trackers(args.train_params.visual_key, config=tracker_config)

    semantic_colors = torch.tensor(COLORS, dtype=weight_dtype, device=accelerator.device).reshape(-1, 3) / 255
    semantic_colors = semantic_colors.to(weight_dtype)

    euler_scheduler = FlowMatchEulerDiscreteScheduler(shift=3.0)
    device = overall_pipe.device

    train_resolution = args.train_resolution  # 256
    latent_resolution = args.latent_resolution  # 32
    scene_voxel_len = 1.0 / args.scene_resolution  # 1.0 / 360, 1.0 equals 200 meters
    semantic_num = args.flow_param.semantic_num  # 25 classes

    inference_steps = args.flow_param.inference_steps
    cfg_strength = args.flow_param.cfg_strength
    ood_semantic = args.ood_semantic
    if ood_semantic:
        # Because our model shows slight overfitting, adding a sparse mask to align training semantic patches can improve OOD performance.
        sparse_mask = cv2.imread('earthcrafter_assets/test/semantic/voxel_semantic_vertical_render_id61.png', -1)
        sparse_mask = sparse_mask == 0
        sparse_mask = torch.from_numpy(sparse_mask).to(device)
        print('[InferenceSemantic] Running semantic maps from OOD(out of domain).')

    render_down_scale = args.render.render_down_scale
    render_shape = (int(args.render.render_height / 2 + 0.5), int(args.render.render_width / render_down_scale + 0.5))

    # final camera pose params for exporting rendering video
    height_range = [0.4, 1.0]
    n_frames = 450
    num_circles = 2
    radius = args.scene_resolution / 2 * scene_voxel_len * 1.5

    intrinsic = np.eye(3)
    intrinsic[0, 0] = 2041.66146
    intrinsic[1, 1] = 2041.66146
    intrinsic[0, 2] = 1280 / 2.0
    intrinsic[1, 2] = 720 / 2.0
    intrinsic = torch.from_numpy(intrinsic).to(torch.float32).cuda()
    intrinsic = intrinsic.unsqueeze(0).unsqueeze(0)

    save_dir = args.output_dir
    os.makedirs(save_dir, exist_ok=True)

    semantic_list = []
    semanitc_dir = 'earthcrafter_assets/test/semantic/'
    collect_dir_path_recurisive_to_list(semanitc_dir, semantic_list, suffixs=['png'])
    print('[InferenceSemantic] Semantic Num: {}'.format(len(semantic_list)))

    uncond_grids = get_empty_struct_conditions(train_resolution, device=device)
    uncond_semantics = torch.zeros((uncond_grids.shape[0], 1), dtype=torch.long).to(uncond_grids)
    uncond_semantic_feats = get_semantic_feats(uncond_semantics, 25)  # semantic_label==0 is ignored
    uncond_sp_tensor = sp.SparseTensor(feats=uncond_semantic_feats, coords=uncond_grids,
                                       shape=torch.Size((1, uncond_semantic_feats.shape[1])),
                                       layout=[slice(0, uncond_grids.shape[0])])

    for cur_idx, cur_sem_path in enumerate(semantic_list):
        cur_sem_id_map = cv2.imread(cur_sem_path, -1)
        cur_sem_id_map = torch.from_numpy(cur_sem_id_map).to(device)

        if ood_semantic:
            assert cur_sem_id_map.shape == sparse_mask.shape, \
                'Running in OOD semantic mode: Input Shape:{} should be equal to Sparse Mask shape:{}'.format(
                cur_sem_id_map.shape, sparse_mask.shape)
            cur_sem_id_map[sparse_mask > 0] = 0

        cur_filename = os.path.basename(cur_sem_path)[:-4]
        # Run the forward pass with autocast
        with torch.no_grad():

            if args.struct_type == 'dense':
                cur_dense_noise = torch.randn((1, 32, latent_resolution, latent_resolution, latent_resolution),
                                              device=device, dtype=weight_dtype)
            else:
                cur_dense_noise = torch.randn((1, 1, latent_resolution, latent_resolution, latent_resolution),
                                              device=device, dtype=weight_dtype)

            cur_cond_semantics_feats = get_semantic_feats(cur_sem_id_map, 25).flatten(0, 1)
            cur_cond_semantics_coords = get_empty_struct_conditions(train_resolution, cur_sem_id_map.device)

            cur_cond_semantics_sptensor = sp.SparseTensor(feats=cur_cond_semantics_feats,
                                                          coords=cur_cond_semantics_coords,
                                                          shape=torch.Size((1, cur_cond_semantics_feats.shape[1])),
                                                          layout=[slice(0, cur_cond_semantics_coords.shape[0])])

            cur_latents = None
            cur_struct_semanitc_cond_dict = {'cond': cur_cond_semantics_sptensor, 'neg_cond': uncond_sp_tensor,
                                             'cond_type': 'semantic-cond', 'downview_map': cur_sem_id_map}

            semantic_forward(args, overall_pipe, cur_dense_noise, cur_struct_semanitc_cond_dict,
                            euler_scheduler, inference_steps, cfg_strength,
                            sp_intrinsics=intrinsic,
                            semantic_colors=semantic_colors,
                            scene_voxel_len=scene_voxel_len, accelerator=accelerator,
                            radius=radius, height_range=height_range, num_circles=num_circles,
                            n_frames=n_frames, save_dir=save_dir, data_id=cur_filename, coarse_gt=cur_latents)


if __name__ == "__main__":
    program_args, other_args = parse_args()
    model_parser = exp.ArgumentParserX(base_config_path='configs/default.yaml')
    model_args = model_parser.parse_args(other_args)
    main(model_args)

