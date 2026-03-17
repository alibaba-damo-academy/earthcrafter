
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
from earthcrafter.modules import sparse as sp
from earthcrafter.models.texture_flow_pipe import TexFlowPipe
from earthcrafter.loss.sp_vae_loss import SpVaeLoss
from earthcrafter.dataloaders.sp_loader3 import TexFlowDataset as GSVAEDataset
from earthcrafter.lr_schedule.lr_utils import WarmupIterLRScheduler
from earthcrafter.utils.image_utils import draw_semantics, resize_height_to_360
from earthcrafter.renderers.voxel_render import get_conditions, visual_condition_merge, get_empty_conditions
from earthcrafter.utils.general_utils import load_mean_std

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


def gather_results(l1_loss, lipip, ssim, psnr, total_samples):
    t = torch.tensor([l1_loss, lipip, ssim, psnr, total_samples], dtype=torch.float64).cuda()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    l1_loss, lipip, ssim, psnr = t[0] / t[-1], t[1] / t[-1], t[2] / t[-1], t[3] / t[-1]
    # print('total_samples:{}  GatherSamples:{}'.format(total_samples, t[-1]))
    return l1_loss.item(), lipip.item(), ssim.item(), psnr.item()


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
    if input_images.shape[3] == 1280:#nhwc
        image_splits = torch.split(input_images, 2, dim=3)
        merge_image = torch.cat(image_splits, dim=0)
    else:
        merge_image = input_images

    return merge_image



def validation(args,
               texflow_pipe,
               val_data,
               latent_mean,
               latent_std,
               loss_metric,
               tb_writer,
               render_down_scale,
               semantic_colors,
               render_shape,
               weight_dtype,
               global_step,
               accelerator):

    device = accelerator.device
    torch.cuda.empty_cache()
    val_image_num = 5
    stride_image = len(val_data) // val_image_num
    print('Rank-{} Evaluating {} items....'.format(accelerator.process_index, len(val_data)))
    with torch.no_grad():
        val_images = []
        iter_idx = 0
        cur_ridx = 0  # batch_size only support 1
        voxel_len = 1.0 / args.resolution
        euler_scheduler = FlowMatchEulerDiscreteScheduler(shift=args.flow_param.scheduler_shift)
        image_cond_psnr = loss_metric.psnr
        semantic_fid = copy.deepcopy(loss_metric.fid)

        texflow_pipe.tex_flowmodel.eval()
        for batch in val_data:

            with accelerator.accumulate(texflow_pipe):

                # target = batch["pixel_values"].to(device, dtype=weight_dtype)
                sp_tensor_list = batch["sp_tensors"] # list nx1
                semantic_list = batch['semantics'] #list nx1
                bsp_tensors = batch['batch_sp'].to(device, weight_dtype)
                sp_gt_images = batch["ref_images"][0].to(device)  # nxkxHxWxc
                sp_extrinsics_w2c = batch["ref_w2cs"][0].to(device, torch.float32)  # nxkx4x4
                sp_intrinsics = batch["intrinsics"][0].to(device, torch.float32)  # nxkx3x3
                ref_size = sp_intrinsics.shape[0]

                condition_images_idxs = [0,] if args.use_condition_branch else [0]
                for cur_pose_idx in condition_images_idxs:
                    cur_latents = texflow_pipe.module.extract_latents(sp_tensor_list[cur_ridx], sample_posterior=args.flow_param.use_sample, return_raw=False)
                    # print('bsp_tensors:', bsp_tensors.feats.shape, 'cur_latents:', cur_latents.feats.shape)
                    # TODO: latents scale and normalize

                    if args.use_condition_branch:

                        cur_valid_coords, cur_valid_fluxfeat, cur_valid_voxel_idxs, _ = get_conditions(args, texflow_pipe, sp_tensor_list[0],
                                                                                                    # batch_size is 1, ref_size larger than 1
                                                                                                    input_gt_image=sp_gt_images[cur_pose_idx:cur_pose_idx + 1],
                                                                                                    extrinsics_w2c=sp_extrinsics_w2c[cur_pose_idx:cur_pose_idx + 1],
                                                                                                    sp_intrinsics=sp_intrinsics[cur_pose_idx:cur_pose_idx + 1],
                                                                                                    render_down_scale=render_down_scale,
                                                                                                    input_voxel_len=voxel_len,
                                                                                                    render_shape=render_shape,
                                                                                                    input_step=global_step,
                                                                                                    semantic_colors=semantic_colors,
                                                                                                    accelerator=accelerator,
                                                                                                    is_inference=True,
                                                                                                    inference_cond_key='image',
                                                                                                    watermark_mask_fn=watermark_mask)

                        cur_cond_image = sp_gt_images[cur_pose_idx] #1hwc

                        # cond part
                        cur_image_cond_feats = sp.SparseTensor(feats=cur_valid_fluxfeat,
                                                               coords=cur_valid_coords,
                                                               shape=torch.Size((1, cur_valid_fluxfeat.shape[1])),
                                                               layout=[slice(0, cur_valid_coords.shape[0])])

                        cur_uncond_grids, cur_uncond_fluxfeat, cur_uncond_voxel_idxs = get_empty_conditions(cur_image_cond_feats,
                                                                                                            args.flow_network.cond_in_channels,
                                                                                                            args.flow_param.uncond_fetch_num,
                                                                                                            uncond_value=args.flow_param.uncond_value,
                                                                                                            is_inference=True)
                        cur_image_uncond_feats = sp.SparseTensor(feats=cur_uncond_fluxfeat,
                                                                 coords=cur_uncond_grids,
                                                                 shape=torch.Size((1, cur_uncond_fluxfeat.shape[1])),
                                                                 layout=[slice(0, cur_uncond_grids.shape[0])])

                        cur_valid_coords, cur_valid_semfeat, cur_valid_voxel_idxs, cur_semantics = get_conditions(args, texflow_pipe, sp_tensor_list[0],
                                                                                                    # batch_size is 1, ref_size larger than 1
                                                                                                    input_gt_image=sp_gt_images[cur_pose_idx:cur_pose_idx + 1],
                                                                                                    extrinsics_w2c=sp_extrinsics_w2c[cur_pose_idx:cur_pose_idx + 1],
                                                                                                    sp_intrinsics=sp_intrinsics[cur_pose_idx:cur_pose_idx + 1],
                                                                                                    input_semantics=semantic_list[0],
                                                                                                    semantic_colors=semantic_colors,
                                                                                                    render_down_scale=render_down_scale,
                                                                                                    input_voxel_len=voxel_len,
                                                                                                    render_shape=render_shape,
                                                                                                    input_step=global_step,
                                                                                                    accelerator=accelerator,
                                                                                                    is_inference=True,
                                                                                                    inference_cond_key='semantic',
                                                                                                    watermark_mask_fn=watermark_mask)

                        cur_cond_semantics = cur_semantics #draw_semantics(cur_semantics.squeeze(0)).to(cur_valid_fluxfeat) / 255 #1hwc

                        # cond part
                        cur_semantic_cond_feats = sp.SparseTensor(feats=cur_valid_semfeat,
                                                                  coords=cur_valid_coords,
                                                                  shape=torch.Size((1, cur_valid_fluxfeat.shape[1])),
                                                                  layout=[slice(0, cur_valid_coords.shape[0])])

                        cur_uncond_grids, cur_uncond_semfeat, cur_uncond_voxel_idxs = get_empty_conditions(cur_semantic_cond_feats,
                                                                                                            args.flow_network.cond_in_channels,
                                                                                                            args.flow_param.uncond_fetch_num,
                                                                                                            uncond_value=args.flow_param.uncond_value,
                                                                                                            is_inference=True)
                        cur_semantic_uncond_feats = sp.SparseTensor(feats=cur_uncond_semfeat,
                                                                    coords=cur_uncond_grids,
                                                                    shape=torch.Size((1, cur_uncond_semfeat.shape[1])),
                                                                    layout=[slice(0, cur_uncond_grids.shape[0])])

                        cur_uncond_feats = None

                        cur_cond_dict = {'cond': cur_image_cond_feats, 'neg_cond': cur_image_uncond_feats}
                        cur_image_cond_result = texflow_pipe.inference_pipe_eval(cur_latents, cur_cond_dict,
                                                                                 latent_mean, latent_std,
                                                                                 sp_extrinsics_w2c, sp_intrinsics,
                                                                                 euler_scheduler,
                                                                                 num_inference_steps=args.flow_param.inference_steps,
                                                                                 cfg_strentgh=args.flow_param.cfg_strength)
                        cur_image_cond_flow_image = cur_image_cond_result['render'][..., :3]  # KHW3

                        cur_cond_dict = {'cond': cur_semantic_cond_feats, 'neg_cond': cur_semantic_uncond_feats}
                        cur_semantic_cond_result = texflow_pipe.inference_pipe_eval(cur_latents, cur_cond_dict,
                                                                                    latent_mean, latent_std,
                                                                                    sp_extrinsics_w2c, sp_intrinsics,
                                                                                    euler_scheduler,
                                                                                    num_inference_steps=args.flow_param.inference_steps,
                                                                                    cfg_strentgh=args.flow_param.cfg_strength)
                        cur_semantic_cond_flow_image = cur_semantic_cond_result['render'][..., :3]  # KHW3

                    else:
                        cur_uncond_feats = None

                    # use all views to render
                    cur_cond_dict = {'cond': cur_uncond_feats, 'neg_cond': cur_uncond_feats}
                    cur_uncond_result = texflow_pipe.inference_pipe_eval(cur_latents, cur_cond_dict,
                                                                       latent_mean, latent_std,
                                                                       sp_extrinsics_w2c, sp_intrinsics,
                                                                       euler_scheduler,
                                                                       num_inference_steps=args.flow_param.inference_steps,
                                                                       cfg_strentgh=args.flow_param.cfg_strength)
                    cur_uncond_flow_image = cur_uncond_result['render'][..., :3]  # KHW3

                    # cur_flow_image = cur_flow_result['render'][..., :3]  # KHW3
                    cur_render_mask = cur_uncond_result['alphas'][..., 0] > 0.1
                    cur_invalid_mask = ~cur_render_mask
                    if iter_idx % stride_image == 0 and accelerator.is_main_process:
                        cur_decoder_image = texflow_pipe.decoder_forward(cur_latents, sp_extrinsics_w2c, sp_intrinsics)['render'][..., :3]
                        cur_decoder_image = resize_height_to_360(cur_decoder_image[0])
                        if args.use_condition_branch:
                            cur_cond_image = resize_height_to_360(cur_cond_image)
                            cur_cond_semantics = resize_height_to_360(cur_cond_semantics[0])
                            cur_uncond_visual = resize_height_to_360(cur_uncond_flow_image[0])
                            cur_image_cond_visual = resize_height_to_360(cur_image_cond_flow_image[0])
                            cur_semantic_cond_visual = resize_height_to_360(cur_semantic_cond_flow_image[0]) #nchw
                            cur_image = torch.cat([cur_uncond_visual, cur_image_cond_visual, cur_semantic_cond_visual, cur_decoder_image, cur_cond_image, cur_cond_semantics], dim=-1)
                        else:
                            cur_uncond_visual = resize_height_to_360(cur_uncond_flow_image[0])
                            cur_image = torch.cat([cur_uncond_visual, cur_decoder_image], dim=-1)

                        cur_image = np.clip(cur_image.detach().cpu().numpy(), 0, 1.0)
                        val_images.append(cur_image)

                    sp_gt_images[cur_invalid_mask] = 0
                    cur_uncond_flow_image[cur_invalid_mask] = 0

                    if args.use_condition_branch:
                        cur_image_cond_flow_image[cur_invalid_mask] = 0
                        cur_semantic_cond_flow_image[cur_invalid_mask] = 0

                        sp_gt_images = sp_gt_images.permute(0, 3, 1, 2) #nchw
                        image_cond_psnr.update(cur_image_cond_flow_image.permute(0, 3, 1, 2), sp_gt_images)

                        #split
                        sp_gt_images = split_cat(sp_gt_images) #1280-to-640
                        cur_uncond_flow_image = split_cat(cur_uncond_flow_image.permute(0, 3, 1, 2))
                        cur_uncond_flow_image = torch.clip(cur_uncond_flow_image * 255, 0, 255).to(torch.uint8)

                        sp_gt_images = torch.clip(sp_gt_images * 255, 0, 255).to(torch.uint8)
                        loss_metric.fid.update(cur_uncond_flow_image, real=False)
                        loss_metric.fid.update(sp_gt_images, real=True)

                        cur_semantic_cond_flow_image = split_cat(cur_semantic_cond_flow_image.permute(0, 3, 1, 2))
                        cur_semantic_cond_flow_image = torch.clip(cur_semantic_cond_flow_image * 255, 0, 255).to(torch.uint8)
                        semantic_fid.update(cur_semantic_cond_flow_image, real=False)
                        semantic_fid.update(sp_gt_images, real=True)
                    else:
                        # split
                        sp_gt_images = sp_gt_images.permute(0, 3, 1, 2) #nchw # 1280-to-640
                        cur_uncond_flow_image = split_cat(cur_uncond_flow_image.permute(0, 3, 1, 2))
                        cur_uncond_flow_image = torch.clip(cur_uncond_flow_image * 255, 0, 255).to(torch.uint8)

                        sp_gt_images = torch.clip(sp_gt_images * 255, 0, 255).to(torch.uint8)
                        loss_metric.fid.update(cur_uncond_flow_image, real=False)
                        loss_metric.fid.update(sp_gt_images, real=True)
            # print(render_image.shape, render_invalid_mask.shape, sp_gt_image.shape)
            iter_idx += 1
            if global_step <= 2 and iter_idx > 2:
                break
            # print(tensor_img.size())
        if accelerator.is_main_process:
            for i in range(len(val_images)):
                cur_val_images = val_images[i]
                tb_writer.add_images("val_image{}".format(i), cur_val_images, global_step)

        fid_score = loss_metric.fid.compute()
        loss_metric.fid.reset()

        if args.use_condition_branch:
            image_psnr = image_cond_psnr.compute()
            semantic_fid_score = semantic_fid.compute()
            image_cond_psnr.reset()
            semantic_fid.reset()
        texflow_pipe.tex_flowmodel.train()
        if accelerator.is_main_process:
            tb_writer.add_scalar('val/fid_score', fid_score, global_step)
            if args.use_condition_branch:
                print('Randk:{} Validation Metrics: fid_score:{}  semantic_fid:{}   image_psnr:{}'.format(accelerator.process_index, fid_score, semantic_fid_score, image_psnr))
                tb_writer.add_scalar('val/image_psnr', image_psnr, global_step)
                tb_writer.add_scalar('val/semantic_fid', semantic_fid_score, global_step)
            else:
                print('Randk:{} Validation Metrics: fid_score:{}'.format(accelerator.process_index, fid_score))


def flow_forward(args, flow_model, input_latents, input_cond_feats, input_noise_scheduler,
                 input_cond_vidxs, accelerator):
    # Sample a random timestep for each image
    # for weighting schemes where we sample timesteps non-uniformly

    batch_size = input_latents.shape[0]
    cur_u = compute_density_for_timestep_sampling(
        weighting_scheme=args.flow_param.weighting_scheme,
        batch_size=batch_size,
        logit_mean=args.flow_param.logit_mean,
        logit_std=args.flow_param.logit_std,
        mode_scale=args.flow_param.mode_scale,
    )

    cur_t_indices = (cur_u * input_noise_scheduler.config.num_train_timesteps).long()
    cur_timesteps = input_noise_scheduler.timesteps[cur_t_indices].to(device=accelerator.device)
    # Add noise according to flow matching.
    # zt = (1 - texp) * x + texp * z1
    # conditon part
    cur_sigmas = get_sigmas(input_noise_scheduler, timesteps=cur_timesteps,
                            n_dim=input_latents.feats.ndim, dtype=input_latents.dtype, device=accelerator.device)

    feat_len = input_latents.feats.shape[0]

    cur_noise = torch.randn_like(input_latents.feats)
    cur_sigmas_vector = torch.zeros((feat_len, 1), dtype=cur_noise.dtype).to(cur_noise)

    cur_weighting = compute_loss_weighting_for_sd3(weighting_scheme=args.flow_param.weighting_scheme, sigmas=cur_sigmas)
    cur_weighting_vector = cur_sigmas_vector.clone()
    for cur_idx in range(batch_size):
        cur_slice = input_latents.layout[cur_idx]
        cur_weighting_vector[cur_slice] = cur_weighting[cur_idx]
        cur_sigmas_vector[cur_slice] = cur_sigmas[cur_idx]

    cur_noisy_latents = (1.0 - cur_sigmas_vector) * input_latents.feats + cur_sigmas_vector * cur_noise
    cur_sp_noisy_latents = sp.SparseTensor(feats=cur_noisy_latents, coords=input_latents.coords)

    cur_sp_model_pred = flow_model(cur_sp_noisy_latents, cur_timesteps, input_cond_feats, cond_voxel_idxs=input_cond_vidxs)
    cur_model_pred = cur_sp_model_pred.feats

    if args.flow_param.precondition_outputs:
        cur_model_pred = cur_model_pred * (-cur_sigmas_vector) + cur_noisy_latents

    # flow matching loss
    if args.flow_param.precondition_outputs:
        target = input_latents.feats
    else:
        target = cur_noise - input_latents.feats

    # Compute regular loss.
    mse_error = (cur_model_pred.float() - target.float()) ** 2  # mx8
    mse_error = mse_error.mean(dim=-1, keepdim=True) * cur_weighting_vector
    loss = mse_error.mean()

    return loss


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
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir, logging_dir=os.path.join(args.output_dir, "logs"))
    kwargs = DistributedDataParallelKwargs(find_unused_parameters=True)
    deepspeed_plugin = DeepSpeedPlugin(hf_ds_config='deepspeedconfig_fp16.json', zero3_init_flag=False)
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

        tmp_log_dir = os.path.join(args.output_dir, "logs")
        os.makedirs(tmp_log_dir, exist_ok=True)

        writer = SummaryWriter(tmp_log_dir)
        yaml_save_path = os.path.join(args.output_dir, 'config.yaml')
        save_yaml(args, yaml_save_path)
    else:
        writer = None

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float32
    scaler = None
    if args.train_params.mixed_precision == "fp16":
        weight_dtype = torch.float16
        scaler = torch.cuda.amp.GradScaler()
        # scaler = None
    elif args.train_params.mixed_precision == "bf16":
        weight_dtype = torch.bfloat16
        scaler = None

    if hasattr(args, 'seed'):
        set_seed(args.seed)
        print('RanK:{} Seed:{}'.format(accelerator.process_index, args.seed))

    # slat_enc_swin8_B_64l8_fp16.json
    texflow_pipe = TexFlowPipe(args)
    for param in texflow_pipe.parameters():
        param.data = param.data.contiguous()

    sp_loss = SpVaeLoss(args.loss)

    if args.use_ema:
        ema_model = copy.deepcopy(texflow_pipe.tex_flowmodel)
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
    for name, param in texflow_pipe.tex_flowmodel.named_parameters():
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

    text_vae_weights = torch.load(args.gs_vae_network.pretrained_path, map_location="cpu")
    texflow_pipe.tex_vae.load_state_dict(text_vae_weights['module'], strict=True)
    print("[Load text_vae_weights] from path:{}".format(args.gs_vae_network.pretrained_path))

    if os.path.isfile(args.pretrained_path):
        if args.use_ema:
            print("[Load Pretrained] Model:to model and ema_model, path:{}".format(args.pretrained_path))
            weights = torch.load(args.pretrained_path, map_location="cpu")
            # here the weights are different from ema_model (maybe some new weights are in ema_model/unet)
            texflow_pipe.tex_flowmodel.load_state_dict(weights['module'], strict=True)  # unet load first
            ema_model.load_state_dict \
                ({"shadow_params": [p.clone().detach() for p in list(texflow_pipe.tex_flowmodel.parameters())]})
        else:
            print("[Load Pretrained] Model to model, path:{}".format(args.pretrained_path))
            weights = torch.load(args.pretrained_path, map_location="cpu")
            texflow_pipe.tex_flowmodel.load_state_dict(weights['module'], strict=True)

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
    T_max = args.train_params.max_train_steps  # 总周期
    eta_min = 1e-7  # 最小学习率
    lr_scheduler = WarmupIterLRScheduler(optimizer, total_iters=args.train_params.max_train_steps, **args.learning_rate)

    texflow_pipe, optimizer, train_dataloader, val_dataloader = accelerator.prepare(texflow_pipe, optimizer, train_dataloader, val_dataloader)

    sp_loss.to(texflow_pipe.device)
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

    device = texflow_pipe.device
    iter_count = 0
    voxel_len = 1.0 / args.resolution
    watermask_rect = None
    render_down_scale = args.render.render_down_scale
    render_shape = (int(args.render.render_height / 2 + 0.5), int(args.render.render_width / render_down_scale + 0.5))
    render_size = (render_shape[1], render_shape[0])

    latent_mean, latent_std = load_mean_std(args, accelerator.device, weight_dtype)
    semantic_colors = torch.tensor(COLORS, dtype=weight_dtype, device=accelerator.device).reshape(-1, 3) / 255
    semantic_colors = semantic_colors.to(weight_dtype)

    cur_latents = None
    for epoch in range(first_epoch, args.train_params.num_train_epochs):
        sub_iter = 0
        for step, batch in enumerate(train_dataloader):
            # Run the forward pass with autocast
            with accelerator.accumulate(texflow_pipe):
                # Convert images to latent space
                # target = batch["pixel_values"].to(device, dtype=weight_dtype)
                sp_tensor_list = batch["sp_tensors"] # list nx1
                semantic_list = batch['semantics']
                bsp_tensors = batch['batch_sp'].to(device, weight_dtype)
                sp_gt_images = batch["ref_images"].to(device)  # nxkxHxWxc
                sp_extrinsics_w2c = batch["ref_w2cs"]  # nxkx4x4
                sp_intrinsics = batch["intrinsics"]  # nxkx3x3
                batch_size = sp_intrinsics.shape[0]

                cur_latents = texflow_pipe.module.extract_latents(bsp_tensors, sample_posterior=False, return_raw=False)

                if global_step <= 1:
                    cur_decoder_image = texflow_pipe.decoder_forward(cur_latents, sp_extrinsics_w2c[0], sp_intrinsics[0])['render'][..., :3]
                    cur_decoder_image = resize_height_to_360(cur_decoder_image[0])
                    cur_decoder_image = cur_decoder_image[0].permute(1, 2, 0)
                    cur_decoder_image = torch.clip(cur_decoder_image*255, 0, 255).cpu().numpy().astype(np.uint8)[..., ::-1]
                    cur_visual_dir = 'visuals/trains/texflow_temp'
                    os.makedirs(cur_visual_dir, exist_ok=True)
                    cur_save_path = '{}/texvae_decoder_{}_{}.jpg'.format(cur_visual_dir, step, accelerator.process_index)
                    cv2.imwrite(cur_save_path, cur_decoder_image)
                    print('Save to: {}'.format(cur_save_path))

                cur_latents = cur_latents.replace((cur_latents.feats - latent_mean) / latent_std)

                if args.use_condition_branch:
                    cur_cond_bidx_list = []
                    cur_cond_feat_list = []
                    cur_cond_voxel_idx_list = []
                    cur_layout = []
                    cur_cond_total_count = 0
                    for cur_ridx in range(batch_size):
                        cur_valid_coords, cur_valid_fluxfeat, cur_valid_voxel_idxs, _ = \
                            get_conditions(args, texflow_pipe, sp_tensor_list[cur_ridx],
                                           input_gt_image=sp_gt_images[cur_ridx],
                                           input_semantics=semantic_list[cur_ridx],
                                           extrinsics_w2c=sp_extrinsics_w2c[cur_ridx],
                                           sp_intrinsics=sp_intrinsics[cur_ridx],
                                           render_down_scale=render_down_scale,
                                           input_voxel_len=voxel_len, render_shape=render_shape,
                                           input_step=step, accelerator=accelerator,
                                           semantic_colors=semantic_colors,
                                           is_inference=False, watermark_mask_fn=watermark_mask)
                        cur_valid_coords[:, 0] += cur_ridx
                        cur_cond_bidx_list.append(cur_valid_coords)
                        cur_cond_feat_list.append(cur_valid_fluxfeat.to(weight_dtype))
                        cur_cond_voxel_idx_list.append(cur_valid_voxel_idxs)
                        cur_cond_total_count += cur_valid_coords.shape[0]
                        cur_layout.append(slice(cur_cond_total_count - cur_valid_coords.shape[0], cur_cond_total_count))

                    # cond part
                    cur_cond_feats = sp.SparseTensor(feats=torch.cat(cur_cond_feat_list, dim=0),
                                                     coords=torch.cat(cur_cond_bidx_list, dim=0),
                                                     shape=torch.Size((batch_size, cur_cond_feat_list[0].shape[1])),
                                                     layout=cur_layout)

                    # visual_condition_merge(sp_tensor_list, cur_cond_feats, voxel_len, global_step, sp_gt_images,
                    #                        sp_extrinsics_w2c, sp_intrinsics, render_down_scale, render_shape,
                    #                        cur_cond_voxel_idx_list, accelerator)
                else:
                    cur_cond_feats = None
                    cur_cond_voxel_idx_list = []

                cur_loss = flow_forward(args, texflow_pipe.module.tex_flowmodel, cur_latents, cur_cond_feats,
                                        noise_scheduler_copy, cur_cond_voxel_idx_list, accelerator)

            # Compute regular loss.
            cur_loss = cur_loss * args.loss.flow_weight
            cur_loss = cur_loss / args.train_params.gradient_accumulation_steps  # normalize loss to account for batch accumulation

            # do backward
            accelerator.backward(cur_loss)

            # do update
            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(params_to_optimize, args.learning_rate.max_grad_norm)
                if args.use_ema:
                    ema_model.step(texflow_pipe.module.tex_flowmodel.parameters())

            optimizer.step()
            lr_scheduler.step()
            optimizer.zero_grad()

            progress_bar.update(1)

            if global_step % args.train_params.validation_steps == 0 or (
                    global_step + 1) == args.train_params.max_train_steps:
                if args.use_ema:
                    # Store the UNet parameters temporarily and load the EMA parameters to perform inference.
                    ema_model.store(texflow_pipe.module.tex_flowmodel.parameters())
                    ema_model.copy_to(texflow_pipe.module.tex_flowmodel.parameters())
                validation(args, texflow_pipe, val_dataloader, latent_mean, latent_std, sp_loss, writer,
                           render_down_scale, semantic_colors,
                           render_shape=render_shape, weight_dtype=weight_dtype, global_step=global_step,
                           accelerator=accelerator)
                if args.use_ema:
                    # Switch back to the original UNet parameters.
                    ema_model.restore(texflow_pipe.module.tex_flowmodel.parameters())

            global_step += 1
            if accelerator.is_main_process and \
                    (global_step % args.train_params.checkpointing_steps == 0 or
                     (global_step + 1) == args.train_params.max_train_steps):
                if args.use_ema:
                    # Store the UNet parameters temporarily and load the EMA parameters to perform inference.
                    ema_model.store(texflow_pipe.module.tex_flowmodel.parameters())
                    ema_model.copy_to(texflow_pipe.module.tex_flowmodel.parameters())
                    save_path = f"texflow_ema_{global_step}.pt"
                else:
                    save_path = f"texflow_{global_step}.pt"
                torch.save(
                        {
                            "module": unwrap_model(texflow_pipe.module.tex_flowmodel).state_dict(),
                            "optimizer_state_dict": unwrap_model(optimizer).state_dict(),
                            "scheduler_state_dict": unwrap_model(lr_scheduler).state_dict(),
                        },
                        os.path.join(args.output_dir, save_path),
                    )
                if args.use_ema:
                    # Switch back to the original UNet parameters.
                    ema_model.restore(texflow_pipe.module.tex_flowmodel.parameters())

            logs = {
                "total_loss": cur_loss.detach().item(),
                "lr": lr_scheduler.get_last_lr()[0],
            }

            if args.use_ema:
                logs['ema_decay'] = ema_model.cur_decay_value

            if global_step % 20 == 0 and accelerator.is_main_process:
                for cur_key in logs:
                    writer.add_scalar('train/{}'.format(cur_key), logs[cur_key], global_step)

            progress_bar.set_postfix(**logs)

            if global_step % args.train_params.cuda_cache_stride == 0:
                torch.cuda.empty_cache()

            if global_step >= args.train_params.max_train_steps:
                break

    accelerator.end_training()


if __name__ == "__main__":
    program_args, other_args = parse_args()
    model_parser = exp.ArgumentParserX(base_config_path='configs/default.yaml')
    model_args = model_parser.parse_args(other_args)
    main(model_args)

