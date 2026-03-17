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
import accelerate
from accelerate import Accelerator
from accelerate.logging import get_logger
from accelerate.utils import ProjectConfiguration, set_seed
from earthcrafter.utils.image_utils import watermark_mask

from earthcrafter.utils.image_utils import COLORS

from earthcrafter.modules import sparse as sp
from earthcrafter.models.overall_generation_pipe import OverallGenerationPipe
from earthcrafter.lr_schedule.lr_utils import WarmupIterLRScheduler
from earthcrafter.renderers.voxel_render import get_conditions, get_empty_conditions
from earthcrafter.modules.utils import sp_to_vdb, vdb_to_sp
from earthcrafter.renderers.trajectory_utils import generate_spiral_c2ws, generate_circular_c2ws

from torch.utils.tensorboard import SummaryWriter
from omegaconf import OmegaConf

import sys
import open3d as o3d

sys.path.append('/mnt/3d_shuyao/dl/vggt')
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map
from vggt.utils.pose_enc import pose_encoding_to_extri_intri
from datagen.vggt_visual import vggt_pred, get_colibration_matrix

from PIL import Image
from torchvision import transforms as TF

logger = logging.getLogger(__name__)

from diffusers.utils import export_to_video
from diffusers.schedulers import FlowMatchEulerDiscreteScheduler

from earthcrafter.utils.image_utils import draw_semantics, resize_height_to_360
from earthcrafter.renderers.voxel_render import get_struct_conditions, get_semantic_feats, get_empty_struct_conditions, \
    visual_struct


def get_filename(input_path, with_suffix=False):
    base_name = os.path.basename(input_path)

    if with_suffix:
        return base_name
    result = base_name.rfind('.')
    if result < 0:
        return base_name
    else:
        return base_name[0:result]


def to_tensor(input_data, device=None):
    if isinstance(input_data, np.ndarray):
        tensor_data = torch.from_numpy(input_data)
        if device is not None:
            tensor_data = tensor_data.to(device)
        return tensor_data
    if device is not None:
        return input_data.to(device)
    return input_data


def load_and_preprocess_images_self(image_path_list, mode="crop"):
    """
    A quick start function to load and preprocess images for model input.
    This assumes the images should have the same shape for easier batching, but our model can also work well with different shapes.

    Args:
        image_path_list (list): List of paths to image files
        mode (str, optional): Preprocessing mode, either "crop" or "pad".
                             - "crop" (default): Sets width to 518px and center crops height if needed.
                             - "pad": Preserves all pixels by making the largest dimension 518px
                               and padding the smaller dimension to reach a square shape.

    Returns:
        torch.Tensor: Batched tensor of preprocessed images with shape (N, 3, H, W)

    Raises:
        ValueError: If the input list is empty or if mode is invalid

    Notes:
        - Images with different dimensions will be padded with white (value=1.0)
        - A warning is printed when images have different shapes
        - When mode="crop": The function ensures width=518px while maintaining aspect ratio
          and height is center-cropped if larger than 518px
        - When mode="pad": The function ensures the largest dimension is 518px while maintaining aspect ratio
          and the smaller dimension is padded to reach a square shape (518x518)
        - Dimensions are adjusted to be divisible by 14 for compatibility with model requirements
    """
    # Check for empty list
    if len(image_path_list) == 0:
        raise ValueError("At least 1 image is required")

    # Validate mode
    if mode not in ["crop", "pad"]:
        raise ValueError("Mode must be either 'crop' or 'pad'")

    images = []
    shapes = set()
    to_tensor = TF.ToTensor()
    target_size = 518

    # First process all images and collect their shapes
    scale = 1.0
    for image_path in image_path_list:

        # Open image
        img = Image.open(image_path)

        # If there's an alpha channel, blend onto white background:
        if img.mode == "RGBA":
            # Create white background
            background = Image.new("RGBA", img.size, (255, 255, 255, 255))
            # Alpha composite onto the white background
            img = Image.alpha_composite(background, img)

        # Now convert to "RGB" (this step assigns white for transparent areas)
        img = img.convert("RGB")

        width, height = img.size

        if mode == "pad":
            # Make the largest dimension 518px while maintaining aspect ratio
            if width >= height:
                new_width = target_size
                new_height = round(height * (new_width / width) / 14) * 14  # Make divisible by 14
            else:
                new_height = target_size
                scale = target_size * 1.0 / height
                new_width = round(width * (new_height / height) / 14) * 14  # Make divisible by 14
        else:  # mode == "crop"
            # Original behavior: set width to 518px
            new_height = target_size
            # Calculate height maintaining aspect ratio, divisible by 14
            new_width = round(width * (new_height / height) / 14) * 14

        # Resize with new dimensions (width, height)
        img = img.resize((new_width, new_height), Image.Resampling.BICUBIC)
        img = to_tensor(img)  # Convert to tensor (0, 1)

        # Center crop height if it's larger than 518 (only in crop mode)
        if mode == "crop" and new_height > target_size:
            start_y = (new_height - target_size) // 2
            img = img[:, start_y: start_y + target_size, :]

        # For pad mode, pad to make a square of target_size x target_size
        if mode == "pad":
            h_padding = target_size - img.shape[1]
            w_padding = target_size - img.shape[2]

            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left

                # Pad with white (value=1.0)
                img = torch.nn.functional.pad(
                    img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
                )

        shapes.add((img.shape[1], img.shape[2]))
        images.append(img)

    # Check if we have different shapes
    # In theory our model can also work well with different shapes
    if len(shapes) > 1:
        print(f"Warning: Found images with different shapes: {shapes}")
        # Find maximum dimensions
        max_height = max(shape[0] for shape in shapes)
        max_width = max(shape[1] for shape in shapes)

        # Pad images if necessary
        padded_images = []
        for img in images:
            h_padding = max_height - img.shape[1]
            w_padding = max_width - img.shape[2]

            if h_padding > 0 or w_padding > 0:
                pad_top = h_padding // 2
                pad_bottom = h_padding - pad_top
                pad_left = w_padding // 2
                pad_right = w_padding - pad_left

                img = torch.nn.functional.pad(
                    img, (pad_left, pad_right, pad_top, pad_bottom), mode="constant", value=1.0
                )
            padded_images.append(img)
        images = padded_images

    images = torch.stack(images)  # concatenate images

    # Ensure correct shape when single image
    if len(image_path_list) == 1:
        # Verify shape is (1, C, H, W)
        if images.dim() == 3:
            images = images.unsqueeze(0)

    return images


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


def to_numpy(input_data):
    if isinstance(input_data, torch.Tensor):
        return input_data.detach().cpu().numpy()
    return input_data


def get_rank():
    if not dist.is_available():
        return 0
    if not dist.is_initialized():
        return 0
    return dist.get_rank()

def save_points_to_obj(points, colors, filename):
    """
    Saves the given points and their colors to an OBJ file using Open3D.

    Parameters:
    - points (np.ndarray): A (N, 3) array of 3D points.
    - colors (np.ndarray): A (N, 3) array of RGB colors, values between 0 and 1.
    - filename (str): The output OBJ filename.
    """
    if not isinstance(points, np.ndarray) or not isinstance(colors, np.ndarray):
        points = to_numpy(points)
        colors = to_numpy(colors)

    if points.shape[1] != 3 or colors.shape[1] != 3:
        raise ValueError("Points and colors must have shape (N, 3).")

    if points.shape[0] != colors.shape[0]:
        raise ValueError("Points and colors must have the same number of elements.")

    # Create an Open3D PointCloud object
    pcd = o3d.geometry.PointCloud()

    # Assign points
    pcd.points = o3d.utility.Vector3dVector(points)

    # Assign colors
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Save to OBJ
    success = o3d.io.write_point_cloud(filename, pcd)

    if not success:
        raise IOError(f"Failed to write point cloud to {filename}")
    else:
        print(f"Successfully saved point cloud to {filename}")

def is_main_process():
    return get_rank() == 0


def gather_results(l1_loss, lipip, ssim, psnr, total_samples):
    t = torch.tensor([l1_loss, lipip, ssim, psnr, total_samples], dtype=torch.float64).cuda()
    dist.all_reduce(t, op=dist.ReduceOp.SUM)
    l1_loss, lipip, ssim, psnr = t[0] / t[-1], t[1] / t[-1], t[2] / t[-1], t[3] / t[-1]
    # print('total_samples:{}  GatherSamples:{}'.format(total_samples, t[-1]))
    return l1_loss.item(), lipip.item(), ssim.item(), psnr.item()


def unique_torch(x, dim=-1):
    unique, inverse = torch.unique(x, return_inverse=True, dim=dim)
    perm = torch.arange(inverse.size(dim), dtype=inverse.dtype, device=inverse.device)
    inverse, perm = inverse.flip([dim]), perm.flip([dim])
    return unique, inverse.new_empty(unique.size(dim)).scatter_(dim, inverse, perm)


def unique_numpy(input_coords):
    coords = to_numpy(input_coords).astype(np.int32)
    unique_coords, unique_indices = np.unique(coords, axis=0, return_index=True)
    return to_tensor(unique_coords), to_tensor(unique_indices)


def get_sigmas(noise_scheduler_copy, timesteps, n_dim=4, dtype=torch.float32, device='cuda'):
    sigmas = noise_scheduler_copy.sigmas.to(device=device, dtype=dtype)
    schedule_timesteps = noise_scheduler_copy.timesteps.to(device)
    timesteps = timesteps.to(device)
    step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

    sigma = sigmas[step_indices].flatten()
    while len(sigma.shape) < n_dim:
        sigma = sigma.unsqueeze(-1)
    return sigma


def bin_count(input_points, num_bins=10):
    for cur_idx in range(input_points.shape[1]):
        cur_values = input_points[:, cur_idx]
        # Define the range for bins
        cur_min_value = cur_values.min().item()
        cur_max_value = cur_values.max().item()
        bin_counts = torch.histc(cur_values, bins=num_bins, min=cur_min_value, max=cur_max_value)
        print('[bin_count]Idx:{}  MinValue:{}   MaxValue:{}'.format(cur_idx, cur_min_value, cur_max_value))

        step_value = (cur_max_value - cur_min_value) / num_bins
        value_log = ''
        count_log = ''
        for cur_idx in range(num_bins):
            cur_value = cur_min_value + cur_idx * step_value
            value_log += ' {0:.6f}'.format(cur_value)
            count_log += ' {}'.format(bin_counts[cur_idx].item())

        print(value_log)
        print(count_log)
        return cur_min_value


def get_fixlen_cut_position(input_left, input_right, max_resolution):
    length = input_right - input_left
    new_len = max_resolution

    if new_len >= length:
        return input_left, input_right

    cut_idx = int((length - new_len) // 2)
    left_cut = input_left + cut_idx
    right_cut = left_cut + new_len
    return left_cut, right_cut


def cut_voxel_volume(input_grid_idxs, max_resolution, input_feats=None):
    min_idxs, max_idxs = torch.min(input_grid_idxs[:, :3], dim=0)[0], torch.max(input_grid_idxs[:, :3], dim=0)[0]
    max_idxs += 1
    i_left, i_right = get_fixlen_cut_position(min_idxs[0], max_idxs[0], max_resolution)
    j_left, j_right = get_fixlen_cut_position(min_idxs[1], max_idxs[1], max_resolution)
    k_left, k_right = min_idxs[2], max_idxs[2]  # self.get_fixlen_cut_position(min_idxs[2], max_idxs[2])
    k_left += 0
    k_right = k_left + max_resolution
    cut_mask_i = torch.logical_and(input_grid_idxs[:, 0] >= i_left, input_grid_idxs[:, 0] < i_right)
    cut_mask_j = torch.logical_and(input_grid_idxs[:, 1] >= j_left, input_grid_idxs[:, 1] < j_right)
    cut_mask_k = torch.logical_and(input_grid_idxs[:, 2] >= k_left, input_grid_idxs[:, 2] < k_right)

    cut_mask = torch.logical_and(cut_mask_i, cut_mask_j)
    cut_mask = torch.logical_and(cut_mask, cut_mask_k)
    sample_idxs = input_grid_idxs[cut_mask, :]
    if input_feats is not None:
        sample_feats = input_feats[cut_mask, :]
    else:
        sample_feats = None

    print('[cut_voxel_volume] SrcNum:{}  SampleNum:{}   min_idxs, max_idxs:{}, {}'.format(
        input_grid_idxs.shape[0], sample_idxs.shape[0], min_idxs, max_idxs))
    # if sample_idxs.shape[0] < 1000:
    #     print('[cut_voxel_volume] SrcNum:{}  SampleNum:{}   min_idxs, max_idxs:{}, {}'.format(
    #         input_grid_idxs.shape[0], sample_idxs.shape[0], min_idxs, max_idxs))
    #     print('data_id:', data_id)
    return sample_idxs, sample_feats, cut_mask


def mesh_unit_norm(verts):
    verts = to_tensor(verts)
    max_values = verts.max(0)[0]
    min_values = verts.min(0)[0]
    offset = min_values
    verts = verts - offset
    print(max_values, min_values)

    norm_scale = (max_values - min_values).max()
    verts = verts / norm_scale
    return verts, offset, norm_scale


def center_align(input_grid_idxs, train_resolution):
    min_idxs, max_idxs = torch.min(input_grid_idxs, dim=0)[0], torch.max(input_grid_idxs, dim=0)[0]
    center_idxs = (min_idxs + max_idxs) // 2
    center_anchor = train_resolution // 2 - 1
    return center_idxs - center_anchor


def pose_alignment(input_poses, input_local_offset, input_local_scale):
    # print('global_offset:{}   global_scale:{}'.format(global_offset, global_scale))
    local_offset = to_numpy(input_local_offset)
    local_scale = to_numpy(input_local_scale)

    pose_t = input_poses[:, :3, 3]
    local_pose_t = (pose_t - local_offset) / local_scale  # convert to local range [0, 1.0]
    # print('pose_t:{}'.format(pose_t))
    new_poses = input_poses.copy()
    new_poses[:, :3, 3] = local_pose_t

    new_poses[:, :3, 1:3] *= -1

    # if input_swap_yz:
    #     for cur_idx in range(new_poses.shape[0]):
    #         new_poses[cur_idx] = self.swap_yz_axis(new_poses[cur_idx])

    new_poses = np.linalg.inv(new_poses)
    return new_poses


def depth_to_pointcloud(depth_map, image_map, c2w, focal):
    """
    Generate a point cloud from depth map and image map.

    Args:
        depth_map (torch.Tensor): Depth map of shape (H, W).
        image_map (torch.Tensor): Image map of shape (H, W, C).
        focal (float): Focal length of the camera.
        cx (float): Camera center x-coordinate (usually width / 2).
        cy (float): Camera center y-coordinate (usually height / 2).

    Returns:
        point_cloud (torch.Tensor): Point cloud of shape (N, 3) where N is the number of valid points.
    """

    # Check if depth_map and image_map are on the same device
    if depth_map.device != image_map.device:
        raise ValueError("depth_map and image_map must be on the same device.")

    # Get the size of the depth map / image
    H, W = depth_map.shape
    cx, cy = W / 2.0, H / 2.0
    # Create a grid of (x, y) coordinates

    x_grid, y_grid = torch.meshgrid(torch.arange(W, device=depth_map.device), torch.arange(H, device=depth_map.device))
    x_grid = x_grid.t()  # Transpose to have shape (H, W)
    y_grid = y_grid.t()  # Transpose to have shape (H, W)

    # Calculate 3D coordinates
    Z = depth_map
    X = (x_grid - cx) * Z / focal
    Y = (y_grid - cy) * Z / focal

    # Stack to create point cloud
    points_camera = torch.stack((X, Y, Z), dim=-1)  # Shape (H, W, 3)

    # Flatten point cloud and filter out points with zero depth
    points_camera = points_camera.view(-1, 3)

    points_camera = torch.cat([points_camera, torch.ones(points_camera.shape[0], 1, device=points_camera.device)],
                              dim=-1)  # Shape (N, 4)
    points_world = (c2w @ points_camera.t()).t()[:, :3]  # Shape (N, 3)

    valid_points_mask = (Z.view(-1) > 0)

    return points_world, image_map.view(-1, 3), valid_points_mask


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


def get_pointcloud_and_pose_by_vggt(input_image_path, input_vggt_model, render_size=None, strict_conf=50, loose_conf=10,
                                    device='cpu'):
    images = load_and_preprocess_images_self([input_image_path]).to(device)

    if render_size is None:
        src_image = cv2.imread(input_image_path)
        render_shape = src_image.shape[:2]
        render_size = (render_shape[1], render_shape[0])

    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

    with torch.no_grad():
        with torch.cuda.amp.autocast(dtype=dtype):
            predictions = input_vggt_model(images)

    extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
    predictions["extrinsic"] = extrinsic
    predictions["intrinsic"] = intrinsic

    print("Processing model outputs...")
    for key in predictions.keys():
        if isinstance(predictions[key], torch.Tensor):
            predictions[key] = predictions[key].cpu().numpy().squeeze(
                0)  # remove batch dimension and convert to numpy

    points_centered, colors_flat, conf_flat, cam_to_world, intrinsics_cam = vggt_pred(predictions)

    cur_colibration_R = get_colibration_matrix(points_centered, colors_flat, conf_flat,
                                               input_conf_threshold=strict_conf)
    # Align the original point cloud (not the downsampled one)

    cur_colibration_R = to_tensor(cur_colibration_R, device).to(torch.float32)
    cur_cam_to_world = to_tensor(cam_to_world, device).to(torch.float32)[0]
    cur_intrinsics_cam = to_tensor(intrinsics_cam, device).to(torch.float32)[0]

    cur_init_threshold_val = np.percentile(conf_flat, loose_conf)
    cur_init_conf_mask = (conf_flat >= cur_init_threshold_val) & (conf_flat > 0.1)
    cur_points_centered = points_centered[cur_init_conf_mask]
    cur_colors_flat = colors_flat[cur_init_conf_mask]

    cur_colors_flat = to_tensor(cur_colors_flat, device).to(torch.float32)
    cur_points_centered = to_tensor(cur_points_centered, device).to(torch.float32)

    cur_colibrated_points = cur_points_centered @ cur_colibration_R.T
    cur_cam_to_world[:3, 3:4] = cur_colibration_R @ cur_cam_to_world[:3, 3:4]  # 1x3 @ 3x3
    cur_cam_to_world[:3, :3] = cur_colibration_R @ cur_cam_to_world[:3, :3]  # 1x3 @ 3x3

    # flip Z to align the direction of city mesh
    cur_colibrated_points[:, 2] = -cur_colibrated_points[:, 2]
    cur_cam_to_world[2, :] = -cur_cam_to_world[2, :]

    cur_cam_to_world[:3, 1] *= -1
    cur_cam_to_world[:3, 2] *= -1

    cur_gs_param_temp = cur_cam_to_world.clone()
    cur_gs_param_temp[:3, 1:3] *= -1  # to gs coord system

    cur_gs_param = torch.eye(4, device=device, dtype=torch.float32)
    cur_gs_param[:3, :] = cur_gs_param_temp

    # min_xyz = torch.min(cur_colibrated_points, dim=0)[0]
    # cur_colibrated_points = cur_colibrated_points - min_xyz
    # cur_gs_param_temp[:3, 3] -= min_xyz

    cur_focal = cur_intrinsics_cam[0, 0] * (render_size[1] / 518.0)
    return cur_colibrated_points, cur_colors_flat, cur_gs_param, cur_focal


def statistics_bottom_len(input_points):
    z_axis = input_points[:, 2]
    max_z = torch.max(z_axis)
    min_z = torch.min(z_axis)

    bottom_threshod = min_z + (max_z - min_z) / 10.0
    bottom_mask = z_axis <= bottom_threshod
    bootom_points = input_points[bottom_mask, :]

    if bootom_points.shape[0] > 20000:
        stride = bootom_points.shape[0] // 20000
        bootom_points = bootom_points[::stride]

    distances = torch.cdist(bootom_points, bootom_points, p=2)  # Euclidean distance
    mask = torch.triu(torch.ones_like(distances, dtype=torch.bool), diagonal=1)
    unique_distances = distances[mask]
    min_dist = np.percentile(to_numpy(unique_distances.flatten()), 2)

    bin_count(unique_distances.reshape(-1, 1), 10)
    return min_dist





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
    
    if cur_struct_coords.coords.shape[0] < 40000:
        return None

    if coarse_gt is not None:
        eval_metrics = compute_struct_acc(cur_coarse_sp_tensors, coarse_gt)
        print(cur_coarse_sp_tensors.coords.shape, coarse_gt.coords.shape, eval_metrics)

    if cond_type == 'semantic-cond':
        downview_map = struct_cond_dict['downview_map']
    else:
        downview_map = None

    # cond_type = 'un-cond'
    cur_cond_dict = get_tex_conds(args, cond_type, overall_pipe, sp_tensor_list[0],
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

    render_intrinsics = sp_intrinsics[0, 0:1].clone() #1x3x3
    render_intrinsics[:, 0, 0] = 2041.66146
    render_intrinsics[:, 1, 1] = 2041.66146

    cur_trajectories_intrinsics = render_intrinsics.repeat(cur_trajectories_c2ws.shape[0], 1, 1)

    cur_trajectories_c2ws = torch.cat([sp_extrinsics_w2c[0:1, 0], cur_trajectories_w2cs], dim=0)
    cur_trajectories_intrinsics = torch.cat([sp_intrinsics[0:1, 0], cur_trajectories_intrinsics], dim=0)
    # cur_trajectories_c2ws = cur_trajectories_c2ws[0:1]
    # cur_trajectories_intrinsics = cur_trajectories_intrinsics[0:1]

    cur_image_cond_result = overall_pipe.texgs_inference(cur_struct_coords, cur_cond_dict, euler_scheduler,
                                                         cur_trajectories_c2ws, cur_trajectories_intrinsics,
                                                         num_inference_steps=inference_steps,
                                                         cfg_strength=cfg_strength)

    if isinstance(cur_image_cond_result['render'], list):
        cur_image_flow_image = cur_image_cond_result['render'][0][0:1].clone()  # KHW3
        cur_image_cond_result['render'][0] = cur_image_cond_result['render'][0][1:]
    else:
        cur_image_flow_image = cur_image_cond_result['render'][0:1].clone()

    cur_max_height = (torch.max(cur_struct_coords.coords[:, -1]) - torch.min(
        cur_struct_coords.coords[:, -1])).item() // 10

    l0_radius = 1.0
    cur_struct_gt = visual_struct(sp_tensor_list[0], image_size=256, radius=l0_radius)  # nhwc
    if struct_cond_dict['cond'] is None:
        cur_struct_cond = cur_struct_gt * 0
    else:
        if struct_cond_dict['cond_type'] == 'image-cond':
            cur_struct_cond = visual_struct(struct_cond_dict['cond'], image_size=256)
        else:
            cur_struct_cond = semantic_colors[downview_map.long(), :]
            cur_struct_cond = resize_height_to_360(cur_struct_cond, target_height=256).permute(0, 2, 3, 1)[
                ..., [2, 1, 0]]

    cur_latent_refine_image = visual_struct(cur_refined_sp_latents, normal_scale=32, image_size=256)
    cur_class_pred_image = visual_struct(cur_coarse_sp_tensors, normal_scale=32, image_size=256)
    if coarse_gt is not None:
        cur_coarse_gt_image = visual_struct(coarse_gt, normal_scale=32, image_size=256)
        cur_class_pred_image = torch.cat([cur_class_pred_image, cur_coarse_gt_image], dim=2)

    cur_struct_final = visual_struct(cur_struct_coords, image_size=256, radius=l0_radius)
    cur_image_flow_image = resize_height_to_360(cur_image_flow_image.squeeze(0), target_height=256).permute(0, 2, 3, 1)[
        ..., [2, 1, 0]]
    cur_gt_image = resize_height_to_360(sp_gt_images[0][0], target_height=256).permute(0, 2, 3, 1)[..., [2, 1, 0]]
    # cur_gt_image = cur_image_flow_image * 0.5 + cur_gt_image * 0.5

    cur_struct_image = torch.cat(
        [cur_class_pred_image, cur_latent_refine_image, cur_struct_final, cur_image_flow_image, cur_struct_gt,
         cur_gt_image, cur_struct_cond], dim=2)
    cur_struct_image = torch.clip(cur_struct_image[0] * 255, 0, 255).cpu().numpy().astype(np.uint8)

    save_key = 'overall_{}_{}_h{}'.format(cond_type, data_id, cur_max_height)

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


def main(args):
    accelerator_project_config = ProjectConfiguration(project_dir=args.output_dir,
                                                      logging_dir=os.path.join(args.output_dir, "logs"))
    accelerator = Accelerator(
        gradient_accumulation_steps=args.train_params.gradient_accumulation_steps,
        mixed_precision=args.train_params.mixed_precision,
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
        # yaml_save_path = os.path.join(args.output_dir, 'config.yaml')
        # save_yaml(args, yaml_save_path)
    else:
        writer = None

    # For mixed precision training we cast the text_encoder and vae weights to half-precision
    # as these models are only used for inference, keeping weights in full precision is not required.
    weight_dtype = torch.float16
    save_dir = './visuals/single_inference_vggt_last_visual'
    os.makedirs(save_dir, exist_ok=True)
    scale_search_list = [3.5, 4.0, 4.5]

    # slat_enc_swin8_B_64l8_fp16.json
    overall_pipe = OverallGenerationPipe(args)
    for param in overall_pipe.parameters():
        param.data = param.data.contiguous()
        param.data.requires_grad = False

    def unwrap_model(model):
        model = accelerator.unwrap_model(model)
        return model

    overall_pipe = overall_pipe.to(weight_dtype).cuda()

    # 定义 CosineAnnealingLR 调度器
    overall_pipe = accelerator.prepare(overall_pipe)

    if accelerator.is_main_process:
        tracker_config = dict(vars(args))
        accelerator.init_trackers(args.train_params.visual_key, config=tracker_config)

    semantic_colors = torch.tensor(COLORS, dtype=weight_dtype, device=accelerator.device).reshape(-1, 3) / 255
    semantic_colors = semantic_colors.to(weight_dtype)

    euler_scheduler = FlowMatchEulerDiscreteScheduler()
    device = overall_pipe.device

    train_resolution = args.train_resolution
    scene_resolution = args.scene_resolution
    latent_resolution = args.latent_resolution
    latent_channels = args.latent_channels
    scene_voxel_len = 1.0 / args.scene_resolution
    latent_voxel_len = 1.0 / args.latent_resolution
    semantic_num = args.flow_param.semantic_num

    inference_steps = args.flow_param.inference_steps
    cfg_strength = args.flow_param.cfg_strength

    render_down_scale = args.render.render_down_scale
    render_shape = (
        int(args.render.render_height / render_down_scale + 0.5),
        int(args.render.render_width / render_down_scale + 0.5))
    render_size = (render_shape[1], render_shape[0])
    height_range = [0.4, 1.0]
    n_frames = 450
    num_circles = 2
    radius = args.scene_resolution / 2 * scene_voxel_len * 1.5

    val_path = 'your_dataset_base_dir/eval_data_stride20/eval_info.txt'

    val_list = open(val_path, 'r').readlines()[-20:]

    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    vggt_model = VGGT.from_pretrained("facebook/VGGT-1B").to(device)

    intrinsic = np.eye(3)
    # intrinsic[0, 0] = self.fl_x / down_scale
    # intrinsic[1, 1] = self.fl_y / down_scale
    intrinsic[0, 2] = 1280 / 2.0  # / down_scale
    intrinsic[1, 2] = 720 / 2.0  # / down_scale
    intrinsic = torch.from_numpy(intrinsic).to(torch.float32)

    base_size = 0.0006  # 300 is scale norm
    max_resolution = 256
    scene_resolution = 360
    target_voxel = 1.0 / scene_resolution
    # vox_size = 1.0 / voxel_resolution

    erode_kernel = 8
    erode_min_valid_count = 50


    for cur_idx, cur_pose_path in enumerate(val_list):
        cur_pose_path = cur_pose_path.strip()
        cur_filename = get_filename(cur_pose_path)

        cur_pose_data = torch.load(cur_pose_path, weights_only=False, map_location='cpu')['c2w']
        cur_height = cur_pose_data[2, 3]
        cur_height = int(cur_height * 300)
        cur_filename = cur_filename + '_h{}'.format(cur_height)

        cur_image_path = cur_pose_path.replace('pose.pkl', 'rgb.jpg')
        cur_image = cv2.imread(cur_image_path) / 255.0
        cur_image = cur_image[:, :, ::-1].copy()
        cur_image = to_tensor(cur_image).to(dtype=torch.float32, device=device)

        cur_h, cur_w, cur_c = cur_image.shape

        cur_world_points, cur_colors, cur_gs_param, cur_focal = get_pointcloud_and_pose_by_vggt(cur_image_path,
                                                                                                vggt_model,
                                                                                                render_size=render_size,
                                                                                                strict_conf=50,
                                                                                                loose_conf=50,
                                                                                                device=device)

        # save_key = 'overall_{}_{}'.format(cur_filename, cur_idx)
        # cur_pcd_save_path = os.path.join(save_dir, '{}.ply'.format(save_key))
        # save_points_to_obj(cur_world_points, cur_colors, cur_pcd_save_path)

        cur_gs_src_param = to_tensor(cur_gs_param).to(dtype=torch.float32, device=device)[None]

        # cur_min_distance = statistics_bottom_len(cur_world_points)
        # print('min_distance:{}'.format(cur_min_distance))

        for cur_scale in scale_search_list:
            cur_scale_filename = cur_filename + '_s{}'.format(int(cur_scale*10))
            cur_voxel_size = base_size * cur_scale
            cur_voxel_coords = cur_world_points / cur_voxel_size

            cur_voxel_coords = cur_voxel_coords.to(torch.int32)
            cur_voxel_rgb = cur_colors.clone()
            cur_voxel_coords = cur_voxel_coords.clone()

            cur_voxel_coords, cur_indices = unique_numpy(cur_voxel_coords)
            cur_voxel_rgb = cur_voxel_rgb[cur_indices, :].to(device)

            cur_voxel_coords, cur_voxel_rgb, cur_cut_mask = cut_voxel_volume(cur_voxel_coords, max_resolution,
                                                                             cur_voxel_rgb)

            cur_voxel_coords = to_tensor(cur_voxel_coords)
            cur_center_offset = -center_align(cur_voxel_coords, train_resolution)
            cur_voxel_coords = cur_voxel_coords + cur_center_offset
            cur_world_offset = cur_center_offset.cpu().numpy().reshape(1, 3) * cur_voxel_size
            cur_gs_param = to_numpy(cur_gs_src_param)
            cur_gs_param[:, :3, 3] = cur_gs_param[:, :3, 3] + cur_world_offset

            cur_voxel_scale = target_voxel / cur_voxel_size
            cur_voxel_size = cur_voxel_size * cur_voxel_scale
            cur_gs_param[:, :3, 3] = cur_gs_param[:, :3, 3] * cur_voxel_scale

            cur_gs_param = to_tensor(cur_gs_param).to(device)

            cur_intrinsic = intrinsic.to(device)
            cur_intrinsic[0, 0] = cur_focal
            cur_intrinsic[1, 1] = cur_focal

            cur_voxel_coords, cur_erode_mask = get_erode_idxs(cur_voxel_coords, kernel_size=erode_kernel,
                                                              min_valid_count=erode_min_valid_count)
            cur_voxel_rgb = cur_voxel_rgb[cur_erode_mask]

            cur_batch_idx = torch.zeros((cur_voxel_coords.shape[0], 1), dtype=cur_voxel_coords.dtype).to(cur_voxel_coords)
            cur_voxel_coords = torch.cat([cur_batch_idx, cur_voxel_coords], dim=-1).to(torch.int32).to(device)
            cur_sp_tensor = sp.SparseTensor(feats=cur_voxel_rgb.to(dtype=weight_dtype, device=device),
                                            coords=cur_voxel_coords)

            cur_semantic = torch.zeros((cur_sp_tensor.coords.shape[0], 1), device=device, dtype=torch.long)

            cur_gs_c2w = cur_gs_param.clone()

            cur_gs_w2c = torch.inverse(cur_gs_c2w)
            # Run the forward pass with autocast
            with torch.no_grad():
                # Convert images to latent space
                # target = batch["pixel_values"].to(device, dtype=weight_dtype)
                sp_tensor_list = [cur_sp_tensor]  # list nx1
                sp_gt_images = [cur_image.view(1, 1, cur_h, cur_w, cur_c)]  # nxkxHxWxc
                sp_extrinsics_w2c = cur_gs_w2c.to(device).view(1, 1, 4, 4)  # nxkx4x4
                sp_intrinsics = cur_intrinsic.to(device).view(1, 1, 3, 3)  # nxkx3x3
                semantic_list = [cur_semantic]
                batch_size = sp_intrinsics.shape[0]
                # jagged_latent_idxs_list = batch["jagged_latent_idxs"]
                assert batch_size == 1, 'Only support batch_size is 1 when inferencing'
                sp_tensor_list[0] = sp_tensor_list[0].to(device, weight_dtype)

                latent_channels = 32 if args.struct_type == 'dense' else 1
                cur_dense_noise = torch.randn(
                    (batch_size, latent_channels, latent_resolution, latent_resolution, latent_resolution),
                    device=device, dtype=weight_dtype)

                device = accelerator.device
                cur_uncond_grids = get_empty_struct_conditions(train_resolution, device=device)
                cur_uncond_semantics = torch.zeros((cur_uncond_grids.shape[0], 1), dtype=torch.long).to(cur_uncond_grids)
                cur_uncond_semantic_feats = get_semantic_feats(cur_uncond_semantics, semantic_num)  # semantic_label==0 is ignored
                cur_uncond_sp_tensor = sp.SparseTensor(feats=cur_uncond_semantic_feats,
                                                       coords=cur_uncond_grids,
                                                       shape=torch.Size((1, cur_uncond_semantic_feats.shape[1])),
                                                       layout=[slice(0, cur_uncond_grids.shape[0])])

                cur_image_cond_grids = cur_sp_tensor.coords
                cur_image_cond_semantic = torch.zeros((cur_image_cond_grids.shape[0], 1), device=device).to(torch.int32)
                cur_image_cond_semantic = get_semantic_feats(cur_image_cond_semantic, semantic_num)
                cur_image_cond_wo_sem_sp_tensor = sp.SparseTensor(feats=cur_image_cond_semantic * 0,
                                                                  coords=cur_image_cond_grids,
                                                                  shape=torch.Size((1, cur_image_cond_semantic.shape[1])),
                                                                  layout=[slice(0, cur_image_cond_grids.shape[0])])

                # image-cond
                cur_struct_image_cond_dict = {'cond': cur_image_cond_wo_sem_sp_tensor, 'neg_cond': cur_uncond_sp_tensor,
                                              'cond_type': 'image-cond'}

                overall_forward(args, overall_pipe, cur_dense_noise, cur_struct_image_cond_dict,
                                euler_scheduler, inference_steps, cfg_strength,
                                sp_tensor_list=sp_tensor_list, sp_gt_images=sp_gt_images[0], semantic_list=semantic_list,
                                sp_extrinsics_w2c=sp_extrinsics_w2c, sp_intrinsics=sp_intrinsics,
                                semantic_colors=semantic_colors,
                                scene_voxel_len=cur_voxel_size, render_down_scale=render_down_scale,
                                render_shape=render_shape, accelerator=accelerator,
                                radius=radius, height_range=height_range, num_circles=num_circles,
                                n_frames=n_frames, save_dir=save_dir, data_id=cur_scale_filename)


if __name__ == "__main__":
    program_args, other_args = parse_args()
    model_parser = exp.ArgumentParserX(base_config_path='configs/default.yaml')
    model_args = model_parser.parse_args(other_args)
    main(model_args)


