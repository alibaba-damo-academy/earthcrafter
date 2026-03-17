import json
import math
import os
import time
from typing import Optional, Tuple, Union

import imageio.v2 as imageio
import matplotlib.pyplot as plt
import numpy as np
import polyscope as ps
import torch
import tqdm
import cv2

import fvdb
from fvdb import JaggedTensor
from fvdb.nn import VDBTensor
from fvdb import GridBatch


def to_numpy(input_vertices):
    if isinstance(input_vertices, torch.Tensor):
        vertices = input_vertices.cpu().numpy()
    else:
        vertices = input_vertices
    return vertices


def to_tensor(input_data):
    if isinstance(input_data, np.ndarray):
        data = torch.from_numpy(input_data)
    else:
        data = input_data

    return data



def random_load_images(ref_dir, ref_poses, img_list, ref_scores, load_num, ref_score=30):
    # Use a set to keep track of the tried paths
    ref_scores = np.array(ref_scores)

    valid_mask = ref_scores > ref_score
    valid_idxs = np.nonzero(valid_mask)[0].tolist()

    ref_poses = [ref_poses[cur_idx] for cur_idx in valid_idxs]
    img_list = [img_list[cur_idx] for cur_idx in valid_idxs]

    img_list_length = len(img_list)
    # print('[random_load_images]ref_poses:{} img_list:{}'.format(len(ref_poses), img_list[0]))

    sampled_indices = np.arange(0, img_list_length)

    pose_list = []
    data_list = []
    for cur_idx in sampled_indices:
        # Get the path from the img_list
        random_path = img_list[cur_idx]

        random_path = os.path.join(ref_dir, random_path)
        try:
            image_data = cv2.imread(random_path)
            # if self.train_height != image_data.shape[0]:
            #     image_data = cv2.resize(image_data, (self.train_width, self.train_height))

            # cur_invalid_rate = self.empty_image_check(image_data)
            # if cur_invalid_rate > self.empty_rate:
            #     print('Warning: Empty Image: {}'.format(random_path))
            #     continue

            data_list.append(image_data[:, :, ::-1])
            pose_list.append(ref_poses[cur_idx])
        except:
            print('Pkl load image condition failed.  Path:{} '.format(random_path))

        if len(data_list) >= load_num:
            break

    return data_list, pose_list


def load_ref_image(input_dict, load_ref_num=4):
    ref_names = input_dict['ref_path']
    ref_poses = input_dict['ref_pose']
    ref_scores = input_dict['ref_score']

    ref_dir = input_dict['ref_dir']

    ref_images, ref_poses = random_load_images(ref_dir, ref_poses, ref_names, ref_scores, load_ref_num)
    return ref_images, ref_poses


def pose_alignment(input_poses,
                   input_local_offset, input_local_scale,
                   input_local_shape_scale, input_swap_yz=False):

    # print('global_offset:{}   global_scale:{}'.format(global_offset, global_scale))
    local_offset = np.array(input_local_offset)
    local_scale = np.array(input_local_scale)

    pose_t = input_poses[:, :3, 3]
    local_pose_t = (pose_t - local_offset) / local_scale  # convert to local range [-0.5, 0.5]
    # print(global_pose_t)
    local_pose_t = local_pose_t * input_local_shape_scale  # convert to local range [-0.95, 0.95]
    # print(global_pose_t)
    # print('pose_t:{}'.format(pose_t))
    new_poses = input_poses.copy()
    new_poses[:, :3, 3] = local_pose_t

    new_poses[:, :3, 1:3] *= -1

    if input_swap_yz:
        for cur_idx in range(new_poses.shape[0]):
            new_poses[cur_idx] = self.swap_yz_axis(new_poses[cur_idx])

    # new_poses = np.linalg.inv(new_poses) #w2c
    return new_poses

def get_rays(pose: torch.Tensor, intrinsic: torch.Tensor, H: int, W: int):
    fx, fy, cx, cy = intrinsic

    i, j = torch.meshgrid(torch.linspace(0, W-1, W, device='cpu'), torch.linspace(0, H-1, H, device='cpu'), indexing='ij')
    i = i.t().reshape([1, H*W]).expand([1, H*W]) + 0.5
    j = j.t().reshape([1, H*W]).expand([1, H*W]) + 0.5
    zs = torch.ones_like(i)
    xs = (i - cx) / fx * zs
    ys = (j - cy) / fy * zs
    directions = torch.cat((xs.reshape(-1, 1), ys.reshape(-1, 1), zs.reshape(-1, 1)), dim=-1)

    directions = directions / torch.norm(directions, dim=-1, keepdim=True)
    rays_d = (pose[:3, :3] @ directions.transpose(0, 1)).transpose(0, 1)

    rays_o = pose[:3, 3]  # [3]
    rays_o = rays_o[None, :].expand_as(rays_d)  # [N, 3]

    return rays_o.squeeze(), rays_d.squeeze()


if __name__ == '__main__':
    save_dir = './'
    data_lines = [
        'your_dataset_base_dir/trellis/train/grid_fluxhier_5color_9crop/tex_len200_vox360/gaxis_task9/landmark__lon-119_lat37_0001_idx7841_-122.62273176841252_38.26146564186402_-122.61701859229643_38.2659700865926/scene_r1.pkl,47',
        'your_dataset_base_dir/trellis/train/grid_fluxhier_5color_9crop/tex_len200_vox360/gaxis_task9/landmark__lon-95_lat37_0001_idx2221_-95.98357345211424_36.01496665115973_-95.97802677631105_36.01947280710748/scene_r2.pkl,58',
        'your_dataset_base_dir/trellis/train/grid_fluxhier_5color_9crop/tex_len200_vox360/gaxis_task9/landmark__lon-119_lat37_0001_idx2340_-117.72333689932957_34.09333536930981_-117.71791867614954_34.09784295546578/scene_r0.pkl,61']
    device = torch.device("cuda")
    dtype = torch.float32
    voxel_len = 1.0 / 360
    vox_origin = [0.0, 0.0, 0.0]

    focal = 2041.66146
    intrinsic = [focal, focal, 0, 0]
    intrinsic = to_tensor(np.array(intrinsic))

    nrays = 1024  # 100 x 100 rays
    plot_every = 512  # only plot every n rays
    max_voxels = 1  # maximum number of voxels to intersect along ray
    ray_step_size = math.sqrt(3) / 512

    for cur_idx, cur_line in enumerate(data_lines):
        cur_pkl_path, cur_height = cur_line.strip().split(',')
        cur_data = torch.load(cur_pkl_path, weights_only=False, map_location='cpu')

        cur_ref_images, cur_ref_poses = load_ref_image(cur_data, load_ref_num=4)

        cur_ref_poses = np.array(cur_ref_poses)
        cur_ref_poses = pose_alignment(cur_ref_poses,
                                       input_local_offset=cur_data['offset'],
                                       input_local_scale=cur_data['scale'],
                                       input_local_shape_scale=cur_data['shape_scale'],
                                       input_swap_yz=cur_data['swap_yz'])

        cur_grid_idxs = cur_data['grid_idxs'].astype(np.int32)
        cur_latents = cur_data['latents']

        cur_rgb = cur_latents[:, 3:6]
        cur_rgb = to_tensor(cur_rgb)

        cur_grid_idxs = to_tensor(cur_grid_idxs)
        coords_idxs = JaggedTensor([cur_grid_idxs])
        fvdb_voxel_sizes = [[voxel_len] * 3, ]
        fvdb_voxel_origins = [[0.0] * 3, ]
        cur_grid = fvdb.gridbatch_from_ijk(coords_idxs, voxel_sizes=fvdb_voxel_sizes, origins=fvdb_voxel_origins)

        for cur_pose_idx, cur_pose in enumerate(cur_ref_poses):
            cur_image = cur_ref_images[cur_pose_idx]
            cur_h, cur_w = cur_image.shape[0:2]
            intrinsic[2] = cur_w / 2
            intrinsic[3] = cur_h / 2
            
            cur_start = time.time()
            cur_pose = to_tensor(cur_pose).to(torch.float32)
            cur_rays_o, cur_rays_d = get_rays(cur_pose, intrinsic, cur_h // 2, cur_w // 2)
            print(cur_rays_o.shape)
            
            cur_render_vox, cur_render_times = cur_grid.voxels_along_rays(cur_rays_o, cur_rays_d, max_voxels, 0.0)
            cur_end = time.time()
            print(cur_end - cur_start)
            print(cur_render_vox.jdata.shape)
            # print(cur_render_times.jdata.shape)
            # cur_voxel_idxs = cur_grid.ijk_to_index(cur_render_vox.jdata).jdata

            # cur_render_rgb = cur_rgb[cur_voxel_idxs, :]

            # cur_render_rgb = cur_render_rgb.reshape(cur_h, cur_w, -1)

            # cur_save_path = os.path.join(save_dir, 'vdb_render_{}_{}.jpg'.format(cur_idx, cur_pose_idx))
            # # cur_image = (sp_gt_image[cur_sub_idx] * 0.3 + 0.7 * render_image[cur_sub_idx]) #.detach().cpu().numpy()
            # cur_image = cur_render_rgb.detach().cpu().numpy()
            # cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)[..., ::-1]
            # cv2.imwrite(cur_save_path, cur_image)
            # print('render image: {}'.format(cur_save_path))


            # tmin = torch.zeros(cur_rays_o.shape[0]).to(cur_rays_o)
            # tmax = torch.full_like(tmin, 1e10)
            # ray_idx, ray_intervals = \
            #     cur_grid.uniform_ray_samples(cur_rays_o, cur_rays_d, tmin, tmax, ray_step_size)
            # print(ray_idx.jdata.shape)


