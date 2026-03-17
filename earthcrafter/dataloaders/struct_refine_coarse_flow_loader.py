# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# NVIDIA CORPORATION & AFFILIATES and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION & AFFILIATES is strictly prohibited.
import copy
import os
import torch
import random
import cv2
import numpy as np
from torch.utils.data import Dataset
from earthcrafter.modules import sparse as sp


class StructRefineCoarseFlowDataset(Dataset):
    def __init__(self, data_path, split, train_iter=-1, load_ref_num=4, ref_score=40, dilation_len=3, nearest_len=3,
                 train_width=1280, train_height=720, src_width=1280, src_height=720, focal=2041.66146,
                 custom_name="sp_vae", empty_rate=0.15, sampling_sharp_degree=1.0, extend_rate=0.1,
                 resolution=256, scene_resolution=360, max_voxel_dim=256, aug_offset_limit=50, aug_perturbe_limit=3,
                 only_flux=False, aug_flip=True, min_valid_voxel_count=10000,
                 duplicate_num=1, jagged_group_num=6, data_sampling_degree=3.0, aug_jagged=True, latent_down_scale=8,
                 **kwargs):

        self.custom_name = custom_name
        self.ref_score = ref_score
        self.load_ref_num = load_ref_num
        self.split = split

        self.resolution = resolution
        self.latent_resolution = resolution // 8
        self.scene_resolution = scene_resolution
        self.voxel_size = 1.0 / scene_resolution
        self.aug_offset_limit = aug_offset_limit
        self.aug_perturbe_limit = aug_perturbe_limit
        self.aug_flip = aug_flip
        self.aug_jagged = aug_jagged
        self.latent_down_scale = latent_down_scale

        self.extend_rate = extend_rate
        self.jagged_group_num = jagged_group_num
        self.min_valid_voxel_count = min_valid_voxel_count

        self.dilation_len = dilation_len
        self.nearest_len = nearest_len

        print('[StructRefineCoarseFlowDataset]aug_offset_limit:{}  aug_perturbe_limit:{}  aug_flip:{} aug_jagged:{}, dilation_len:{} nearest_len:{}'.format(
            self.aug_offset_limit,
            self.aug_perturbe_limit,
            self.aug_flip, self.aug_jagged, self.dilation_len, self.nearest_len))
        self.train_iter = train_iter
        self.iter = 0
        self.empty_rate = empty_rate
        self.only_flux = only_flux

        self.train_width = train_width
        self.train_height = train_height
        self.src_width = src_width
        self.src_height = src_height
        self.sampling_sharp_degree = sampling_sharp_degree
        self.data_sampling_degree = data_sampling_degree

        self.fl_x = focal
        self.fl_y = focal

        # setup path
        self.data_path = data_path
        assert os.path.isfile(self.data_path), 'Train Path not exist ! : {}'.format(self.data_path)
        # assert os.path.isfile(self.val_path), 'Val Path not exist ! : {}'.format(self.val_path)

        self.invalid_set = set()

        self.datas, self.heights = self.load_items(self.data_path)

        self.datas, self.heights = self.load_items(self.data_path)  # height z voxel idxs range [9, 359]
        if len(self.heights) > 0:
            self.src_heights = np.clip(self.heights, 0, 200)  # 360 voxels-200m, 200 voxels corresponding 111m
            self.heights = np.array(self.src_heights).astype(np.float64) / 10
            self.heights = np.power(self.heights, self.data_sampling_degree)
            height_sum = np.sum(self.heights)
            self.heights = self.heights / height_sum
        else:
            self.heights = None

        self._length = len(self.datas)
        self.num_instance_images = self._length

        self.dilate_range = np.arange(0, self.dilation_len) - self.dilation_len // 2
        self.dilation_offsets = self.get_dilation_offsets()

        self.nearest_range = np.arange(self.nearest_len)
        self.nearest_offsets = self.get_nearest_offsets()
        # random.shuffle(self.datas)

        # setup text condition
        # if DS.TEXT_EMBEDDING in self.spec:
        #     self.text_emb_path = text_emb_path
        #     self.null_text_emb = torch.load(null_embed_path)
        #     self.max_text_len = max_text_len
        #     self.text_embed_drop_prob = text_embed_drop_prob

        self.duplicate_num = duplicate_num

    def get_dilation_offsets(self):

        offsets = []

        for i in self.dilate_range:
            for j in self.dilate_range:
                for k in self.dilate_range:
                    cur_ijk = [i, j, k]
                    offsets.append(cur_ijk)

        return np.array(offsets)


    def get_nearest_offsets(self):

        offsets = []
        for i in self.nearest_range:
            for j in self.nearest_range:
                for k in self.nearest_range:
                    cur_ijk = [i, j, k]
                    offsets.append(cur_ijk)

        return np.array(offsets)

    def load_items(self, data_path):
        with open(data_path, 'r') as f:
            data_list = []
            height_list = []
            for cur_line in f.readlines():
                cur_line = cur_line.strip()
                cur_split = cur_line.split(',')
                if len(cur_split) == 3:
                    cur_model_path, cur_text_path, cur_category = cur_split
                    cur_dict = {'category': cur_category, 'model_path': cur_model_path, 'text_path': cur_text_path}
                elif len(cur_split) == 2:
                    cur_dict = {'category': 'scene', 'model_path': cur_split[0], 'text_path': ''}
                    height_list.append(int(cur_split[1]))
                else:
                    cur_dict = {'category': 'scene', 'model_path': cur_line, 'text_path': ''}

                data_list.append(cur_dict)
        print('[SpVaeLoader]Load {} items height num:{}   from: {}'.format(len(data_list), len(height_list), data_path))
        return data_list, height_list

    def __len__(self):
        return self._length

    def get_name(self):
        return f"{self.custom_name}-{self.split}"

    def get_short_name(self):
        return self.custom_name

    def get_null_text_emb(self):
        null_text_emb = self.null_text_emb['text_embed_sd_model.last_hidden_state']  # 2, 1024
        return self.padding_text_emb(null_text_emb)

    def padding_text_emb(self, text_emb):
        padded_text_emb = torch.zeros(self.max_text_len, text_emb.shape[1])
        padded_text_emb[:text_emb.shape[0]] = text_emb
        mask = torch.zeros(self.max_text_len)
        mask[:text_emb.shape[0]] = 1
        return padded_text_emb, mask.bool()

    def empty_image_check(self, input_image):
        image_shape = input_image.shape[0:2]

        new_size = (image_shape[1] // 4, image_shape[0] // 4)
        image_data = cv2.resize(input_image, new_size, interpolation=cv2.INTER_NEAREST)
        sum = np.sum(image_data, axis=1)
        invalid_mask = sum < 8
        invalid_rate = np.sum(invalid_mask) / (new_size[0] * new_size[1])
        return invalid_rate

    def weighted_random_sample(self, ref_pose_c2w):
        # Extract height values for weights
        n = len(ref_pose_c2w)

        sampled_indices = list(range(n))
        random.shuffle(sampled_indices)
        return sampled_indices

    def random_load_images(self, ref_dir, ref_poses, img_list, ref_scores, load_num):
        # Use a set to keep track of the tried paths
        ref_scores = np.array(ref_scores)

        valid_mask = ref_scores > self.ref_score
        valid_idxs = np.nonzero(valid_mask)[0].tolist()

        ref_poses = [ref_poses[cur_idx] for cur_idx in valid_idxs]
        img_list = [img_list[cur_idx] for cur_idx in valid_idxs]

        img_list_length = len(img_list)
        # print('[random_load_images]ref_poses:{} img_list:{}'.format(len(ref_poses), img_list[0]))

        if self.split == 'train':
            sampled_indices = list(range(len(ref_poses)))
            random.shuffle(sampled_indices)
        else:
            sampled_indices = np.arange(0, img_list_length)

        pose_list = []
        data_list = []
        for cur_idx in sampled_indices:
            # Get the path from the img_list
            random_path = img_list[cur_idx]

            random_path = os.path.join(ref_dir, random_path)
            try:
                image_data = cv2.imread(random_path)
                if self.train_height != image_data.shape[0]:
                    image_data = cv2.resize(image_data, (self.train_width, self.train_height))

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

    def load_ref_image(self, input_dict):
        ref_names = input_dict['ref_path']
        ref_poses = input_dict['ref_pose']
        ref_scores = input_dict['ref_score']

        ref_dir = input_dict['ref_dir']

        ref_images, ref_poses = self.random_load_images(ref_dir, ref_poses, ref_names, ref_scores, self.load_ref_num)
        return ref_images, ref_poses

    def load_data(self, input_id):
        data_id = copy.deepcopy((input_id))
        while data_id in self.invalid_set:
            data_id += 1

        cur_model_dict = self.datas[data_id % len(self.datas)]
        category = cur_model_dict['category']
        model_path = cur_model_dict['model_path']

        try:
            input_data = torch.load(model_path, weights_only=False, map_location='cpu')
            ref_images, ref_poses = self.load_ref_image(input_data)
            if len(ref_images) == 0:
                return None, None

            # print(np.max(input_data['grid_idxs'][:, 2]))
            # if np.max(input_data['grid_idxs'][:, 2]) < 30:
            #     return None, None

            input_data['ref_images'] = ref_images
            input_data['ref_poses'] = ref_poses
            # return input_data, category, model_path
            return input_data, model_path
        except Exception as e:
            print(e)
            print('[SpVaeLoader]Pkl load failed.  Path:{} '.format(model_path))
            print('[SpVaeLoader]invalid_set num:{} '.format(len(self.invalid_set)))
            self.invalid_set.add(data_id)
            return None, None

    def swap_yz_axis(self, c2w):
        # Split the c2w into rotation and translation components
        R = c2w[:3, :3]
        t = c2w[:3, 3]

        # Swap y and z in the rotation matrix
        R_swapped = R[[0, 2, 1], :]

        # Swap y and z in the translation vector
        t_swapped = t[[0, 2, 1]]

        # Combine the rotation and translation back into a 4x4 matrix
        c2w_swapped = np.eye(4)
        c2w_swapped[:3, :3] = R_swapped
        c2w_swapped[:3, 3] = t_swapped
        # print(c2w_swapped)
        return c2w_swapped

    def get_fixlen_cut_position(self, input_left, input_right):

        length = input_right - input_left
        new_len = self.resolution

        if new_len >= length:
            return input_left, input_right

        if self.split == 'train':
            cut_idx = np.random.randint(0, length - new_len, 1)[0]
        else:
            cut_idx = int((length - new_len) // 2)

        left_cut = input_left + cut_idx
        right_cut = left_cut + new_len
        return left_cut, right_cut

    def cut_voxel_volume(self, input_grid_idxs, input_feats, data_id):

        min_idxs, max_idxs = torch.min(input_grid_idxs[:, :3], dim=0)[0], torch.max(input_grid_idxs[:, :3], dim=0)[0]
        max_idxs += 1
        i_left, i_right = self.get_fixlen_cut_position(min_idxs[0], max_idxs[0])
        j_left, j_right = self.get_fixlen_cut_position(min_idxs[1], max_idxs[1])
        k_left, k_right = min_idxs[2], max_idxs[2]  # self.get_fixlen_cut_position(min_idxs[2], max_idxs[2])
        k_left += 0
        k_right = k_left + self.resolution
        cut_mask_i = torch.logical_and(input_grid_idxs[:, 0] >= i_left, input_grid_idxs[:, 0] < i_right)
        cut_mask_j = torch.logical_and(input_grid_idxs[:, 1] >= j_left, input_grid_idxs[:, 1] < j_right)
        cut_mask_k = torch.logical_and(input_grid_idxs[:, 2] >= k_left, input_grid_idxs[:, 2] < k_right)

        cut_mask = torch.logical_and(cut_mask_i, cut_mask_j)
        cut_mask = torch.logical_and(cut_mask, cut_mask_k)
        sample_idxs = input_grid_idxs[cut_mask, :]
        sample_feats = input_feats[cut_mask, :]

        if sample_idxs.shape[0] < 10000:
            print('[cut_voxel_volume] SrcNum:{}  SampleNum:{}   min_idxs, max_idxs:{}, {}'.format(
                input_grid_idxs.shape[0], sample_idxs.shape[0], min_idxs, max_idxs))
            print('data_id:', data_id)
        return sample_idxs, sample_feats

    def pose_alignment(self, input_poses,
                       input_local_offset, input_local_scale,
                       input_local_shape_scale, input_swap_yz):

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

        new_poses = np.linalg.inv(new_poses)
        return new_poses

    def to_tensor(self, input_data):
        if isinstance(input_data, np.ndarray):
            return torch.from_numpy(input_data)
        return input_data

    def to_numpy(self, input_data):
        if isinstance(input_data, torch.Tensor):
            return input_data.detach().cpu().numpy()
        return input_data

    def aug_random_offset(self, idx_data, min_idx, max_idx, max_offset):
        # Initialize the random seed for reproducibility, remove or replace as desired
        # np.random.seed(0)
        idx_data = self.to_numpy(idx_data)
        # Get random offsets within the specified range
        random_offsets = np.random.randint(-max_offset, max_offset + 1, idx_data.shape)
        # Add random offsets to the original indices
        perturbed_idx_data = idx_data + random_offsets

        # Clip to ensure indices remain within valid range
        perturbed_idx_data = np.clip(perturbed_idx_data, min_idx, max_idx)
        # Remove duplicates and retain unique rows and their indices
        unique_perturbed_idx_data, unique_indices = np.unique(perturbed_idx_data, axis=0, return_index=True)

        new_idx = self.to_tensor(unique_perturbed_idx_data)
        unique_indices = self.to_tensor(unique_indices).to(torch.long)
        # print('SrcLen:{}  PerturbLen:{}'.format(idx_data.shape[0], new_idx.shape[0]))
        return new_idx

    def extend_random_jagged_idxs(self, idx_data, min_idx, max_idx, max_offset=3):
        idx_data = self.to_numpy(idx_data)
        idx_data = idx_data // self.latent_down_scale
        unique_down_idxs, unique_indices = np.unique(idx_data, axis=0, return_index=True)

        random_offsets = np.random.randint(-max_offset, max_offset + 1, unique_down_idxs.shape)

        max_value = np.max(np.abs(random_offsets), axis=1)
        random_offsets[max_value <= self.dilation_len // 2, :] = 0
        weights = np.abs(random_offsets).sum(axis=1)

        valid_mask = weights > 0
        random_offsets = random_offsets[valid_mask, :]
        weights = weights[valid_mask]

        weights = max_offset * 3 - weights
        weights = weights / np.sum(weights)

        valid_num = weights.shape[0]
        sample_num = int(np.random.rand() * self.extend_rate * valid_num)
        sample_num = max(sample_num, 1)
        sample_num = min(sample_num, valid_num)
        sampled_indices = np.random.choice(weights.shape[0], size=sample_num, p=weights, replace=False)
        sample_offsets = random_offsets[sampled_indices, :]
        sample_anchor_idxs = unique_down_idxs[sampled_indices, :]

        purtube_idxs = sample_anchor_idxs + sample_offsets

        purtube_idxs = np.clip(purtube_idxs, min_idx, max_idx - 1)

        purtube_idxs, _ = np.unique(purtube_idxs, axis=0, return_index=True)
        return purtube_idxs

    def get_random_offsets(self, sample_num, range_value):

        sample_list = []
        while len(sample_list) < sample_num:
            cur_random_offsets = np.random.randint(-range_value, range_value + 1, (1, 3))
            if np.sum(np.abs(cur_random_offsets)) == 0:
                continue
            sample_list.append(cur_random_offsets)
        return sample_list

    def aug_random_group_jagged_offset(self, idx_data, min_idx, max_idx):
        idx_data = self.to_numpy(idx_data)
        down8_idx_data = idx_data // self.latent_down_scale  # 8 is the encoder downscale, group range is 10
        unique_down8_idxs, _ = np.unique(down8_idx_data, axis=0, return_index=True)

        sample_group_num = np.random.randint(max(self.jagged_group_num // 2, 1), self.jagged_group_num + 1, 1)

        down40_idx_data = down8_idx_data // 5
        unique_down40_idx_data, _ = np.unique(down40_idx_data, axis=0, return_index=True)

        down_num = down40_idx_data.shape[0]
        if down_num < self.jagged_group_num * 3:
            return None

        sampled_indices = np.random.choice(unique_down40_idx_data.shape[0], size=sample_group_num, replace=False)
        sample_anchor_idxs = unique_down40_idx_data[sampled_indices, :]

        all_jagged_idxs = []
        for cur_row_idx in range(sample_anchor_idxs.shape[0]):
            cur_anchor_idx = sample_anchor_idxs[cur_row_idx:cur_row_idx + 1, :]  # 1x3
            cur_mask = np.all(down40_idx_data == cur_anchor_idx, axis=1)
            cur_down8_idxs = down8_idx_data[cur_mask, :]

            cur_random_offsets = self.get_random_offsets(2, 2)
            for cur_random_offset in cur_random_offsets:
                cur_jagged_idxs = cur_down8_idxs + cur_random_offset
                all_jagged_idxs.append(cur_jagged_idxs)

        jagged_idxs = np.concatenate(all_jagged_idxs, axis=0)
        jagged_idxs = np.clip(jagged_idxs, min_idx, max_idx - 1)
        jagged_idxs, _ = np.unique(jagged_idxs, axis=0, return_index=True)
        return jagged_idxs

    def aug_uniform_offset(self, idx_data, min_idx, max_idx, max_offset=20):
        """
        Apply a uniform random offset to all voxelized coordinates within a specified index range.

        Args:
        idx_data (torch.Tensor): Input tensor of shape (n, 3) containing voxelized i, j, k coordinates.
        min_idx (int): Minimum allowed index value (inclusive).
        max_idx (int): Maximum allowed index value (inclusive).
        max_offset (int): Maximum absolute value of the random offset (default: 5).

        Returns:
        torch.Tensor: Offset idx_data with the same shape as input, constrained within [min_idx, max_idx].
        """
        # Generate a single uniform random offset for all points
        offset = torch.randint(-max_offset, max_offset + 1, size=(1, 3), device=idx_data.device)

        # Calculate the maximum possible offset that keeps all points within range
        max_positive_offset = max_idx - idx_data.max(dim=0)[0]
        max_negative_offset = idx_data.min(dim=0)[0] - min_idx

        # Constrain the offset to keep all points within range
        offset = torch.min(offset, max_positive_offset)
        offset = torch.max(offset, -max_negative_offset)

        # Apply the constrained offset
        offset_idx = idx_data + offset
        return offset_idx.to(torch.int32), offset

    def aug_xy_flip(self, idx_data, latent_data, c2w):

        idx_offset = self.scene_resolution - 1
        t_offset = idx_offset * self.voxel_size

        # Create copy of points and c2w
        flipped_idx = idx_data.cpu().numpy().copy()
        flipped_c2w = c2w.copy()

        if np.random.random() > 0.5:
            # Flip x coordinates around center
            flipped_idx[:, 0] = -idx_data[:, 0] + idx_offset
            # Flip rotation (negate first column of rotation matrix)
            flipped_c2w[:, 0, :3] = -c2w[:, 0, :3]

            # offset
            flipped_c2w[:, 0, 3] = -c2w[:, 0, 3] + t_offset
            latent_data[:, 0] = -latent_data[:, 0]

        if np.random.random() > 0.5:
            # Flip y coordinates around center
            flipped_idx[:, 1] = - idx_data[:, 1] + idx_offset
            # Flip rotation (negate first column of rotation matrix)
            flipped_c2w[:, 1, :3] = -c2w[:, 1, :3]
            # offset
            flipped_c2w[:, 1, 3] = -c2w[:, 1, 3] + t_offset
            latent_data[:, 1] = -latent_data[:, 1]

        return flipped_idx, latent_data, flipped_c2w

    def center_align(self, input_grid_idxs):
        min_idxs, max_idxs = torch.min(input_grid_idxs, dim=0)[0], torch.max(input_grid_idxs, dim=0)[0]
        center_idxs = (min_idxs + max_idxs) // 2
        center_anchor = self.resolution // 2 - 1
        return center_idxs - center_anchor

    def build_ijk_index_mapping(self, input_idxs):

        cur_xyz = input_idxs  # Remove batch dimension
        cur_xyz_min = torch.min(cur_xyz, dim=0, keepdim=True)[0]
        cur_xyz_max = torch.max(cur_xyz, dim=0, keepdim=True)[0]
        cur_xyz_range = cur_xyz_max - cur_xyz_min + 1

        cur_yz_len = cur_xyz_range[0, 1] * cur_xyz_range[0, 2]
        cur_z_len = cur_xyz_range[0, 2]

        cur_mapping_len = cur_xyz_range[0, 0] * cur_xyz_range[0, 1] * cur_xyz_range[0, 2]
        cur_mapping_vec = torch.zeros((int(cur_mapping_len.item()),), dtype=torch.int32).to(cur_xyz.device) - 1

        cur_xyz_offset = cur_xyz - cur_xyz_min

        # Calculate linear indices
        cur_idxs = (cur_xyz_offset[:, 0] * cur_yz_len +
                    cur_xyz_offset[:, 1] * cur_z_len +
                    cur_xyz_offset[:, 2]).long()

        # Map voxel positions to their indices in the original array
        cur_mapping_vec[cur_idxs] = torch.arange(cur_xyz.shape[0],
                                                 dtype=torch.int32,
                                                 device=cur_xyz.device)

        cur_dict = {}
        cur_dict['offset'] = cur_xyz_min
        cur_dict['mapping_vec'] = cur_mapping_vec
        cur_dict['yz_len'] = cur_yz_len
        cur_dict['z_len'] = cur_z_len
        cur_dict['min'] = cur_xyz_min
        cur_dict['max'] = cur_xyz_max

        return cur_dict

    def ijk_to_index(self, input_mapping_dict, input_ijk):
        min_limit = input_mapping_dict['min']
        max_limit = input_mapping_dict['max']
        yz_len = input_mapping_dict['yz_len']
        z_len = input_mapping_dict['z_len']

        offset = input_mapping_dict['offset']
        mapping_vec = input_mapping_dict['mapping_vec']

        invalid_maskx = torch.logical_or(input_ijk[:, 0] < min_limit[0, 0], input_ijk[:, 0] > max_limit[0, 0])
        invalid_masky = torch.logical_or(input_ijk[:, 1] < min_limit[0, 1], input_ijk[:, 1] > max_limit[0, 1])
        invalid_maskz = torch.logical_or(input_ijk[:, 2] < min_limit[0, 2], input_ijk[:, 2] > max_limit[0, 2])
        invalid_mask = torch.logical_or(invalid_maskx, invalid_masky)
        valid_mask = ~torch.logical_or(invalid_mask, invalid_maskz)

        index_vec = torch.zeros(input_ijk.shape[0], dtype=torch.int32).to(input_ijk.device) - 1

        valid_ijk = input_ijk[valid_mask]

        coords_offset = valid_ijk - offset
        coords_vec_idxs = coords_offset[:, 0] * yz_len + coords_offset[:, 1] * z_len + coords_offset[:, 2]
        src_idxs = mapping_vec[coords_vec_idxs]
        index_vec[valid_mask] = src_idxs
        return index_vec

    def print_shape(self, key, data):
        print('[{}] Shape:{} Dtype:{}'.format(key, data.shape, data.dtype))

    def get_dilation_idxs(self, input_ijks, jagged_latent_idxs=None):
        if jagged_latent_idxs is not None:
            src_ijk = np.concatenate([input_ijks, jagged_latent_idxs], axis=0)
        else:
            src_ijk = input_ijks

        dilate_ijk = np.expand_dims(src_ijk, axis=1) #kx1x3
        dilate_ijk = np.repeat(dilate_ijk, self.dilation_offsets.shape[0], axis=1) #kx8x3

        # if self.split == 'train':
        #     dilation_offsets = self.dilation_offsets[:, 2] + np.random.choice(self.dilate_range)
        # else:
        #     dilation_offsets = self.dilation_offsets

        dilate_ijk = dilate_ijk + self.dilation_offsets
        dilate_ijk = dilate_ijk.reshape((-1, 3))

        max_value = np.max(dilate_ijk, axis=1)
        min_value = np.min(dilate_ijk, axis=1)
        valid_mask = np.logical_and(min_value >= 0, max_value < self.latent_resolution)
        dilate_ijk = dilate_ijk[valid_mask, :]

        dilate_ijk = np.unique(dilate_ijk, axis=0)
        return dilate_ijk

    def get_nearest_idxs(self, input_down_ijks, jagged_latent_idxs=None):
        if jagged_latent_idxs is not None:
            src_down_ijk = np.concatenate([input_down_ijks, jagged_latent_idxs], axis=0)
        else:
            src_down_ijk = input_down_ijks
        down_ijk_data = self.to_numpy(src_down_ijk) // self.nearest_len #mx3
        down_ijk_data, unique_indices = np.unique(down_ijk_data, axis=0, return_index=True)

        up_sample_ijk = down_ijk_data * self.nearest_len #kx3
        up_sample_ijk = np.expand_dims(up_sample_ijk, axis=1) #kx1x3
        up_sample_ijk = np.repeat(up_sample_ijk, self.nearest_offsets.shape[0], axis=1) #kx8x3

        up_sample_ijk = up_sample_ijk + self.nearest_offsets
        up_sample_ijk = up_sample_ijk.reshape((-1, 3))
        max_value = np.max(up_sample_ijk, axis=1)
        valid_mask = max_value < self.latent_resolution
        up_sample_ijk = up_sample_ijk[valid_mask, :]
        return up_sample_ijk

    def __getitem__(self, data_id):
        # data_id = 400866
        data = {}
        grid_idxs = np.zeros((1, 1))
        latents = None
        input_data = None

        while input_data is None:
            input_data, model_path = self.load_data(data_id)
            if input_data is None or input_data['grid_idxs'].shape[0] < self.min_valid_voxel_count:
                self.invalid_set.add(data_id)
                data_id += 1
                input_data = None
                continue

            data_id += 1
            iter_times = 0
            while grid_idxs.shape[0] < self.min_valid_voxel_count * 0.8 and iter_times < 4:
                grid_idxs = input_data['grid_idxs'].astype(np.int32)
                latents = input_data['latents']
                semantics = input_data['semantics']
                semantics = self.to_tensor(semantics).reshape(-1, 1)

                grid_idxs = self.to_tensor(grid_idxs)
                latents = self.to_tensor(latents)

                latents = torch.cat([latents, semantics], dim=1)
                grid_idxs, latents = self.cut_voxel_volume(grid_idxs, latents, data_id)
                iter_times += 1

            if grid_idxs.shape[0] < self.min_valid_voxel_count * 0.8:
                input_data = None

        ref_images = input_data['ref_images']
        ref_poses = input_data['ref_poses']
        ref_images = np.stack(ref_images, axis=0)  # h,w,c * ref_num
        ref_poses = np.stack(ref_poses, axis=0)  # ref_num * 4 * 4

        ref_w2cs = self.pose_alignment(ref_poses,
                                       input_local_offset=input_data['offset'],
                                       input_local_scale=input_data['scale'],
                                       input_local_shape_scale=input_data['shape_scale'],
                                       input_swap_yz=input_data['swap_yz'])

        down_scale = self.src_width * 1.0 / self.train_width

        intrinsic = np.eye(3)
        intrinsic[0, 0] = self.fl_x / down_scale
        intrinsic[1, 1] = self.fl_y / down_scale
        intrinsic[0, 2] = self.src_width / 2.0 / down_scale
        intrinsic[1, 2] = self.src_height / 2.0 / down_scale
        intrinsic = torch.from_numpy(intrinsic).to(torch.float32)
        # print()
        intrinsic = intrinsic.unsqueeze(0).repeat(ref_w2cs.shape[0], 1, 1)

        # self.print_shape('intrinsic', intrinsic)
        # self.print_shape('ref_poses', ref_poses)
        # self.print_shape('ref_images', ref_images)
        # self.print_shape('grid_idxs', grid_idxs)
        # self.print_shape('latents', latents)
        if self.split == 'train':

            grid_idxs = self.to_tensor(grid_idxs)
            if self.aug_flip:
                c2w = np.linalg.inv(ref_w2cs)
                grid_idxs, latents, c2w = self.aug_xy_flip(grid_idxs, latents, c2w)
                ref_w2cs = np.linalg.inv(c2w)

        # center alignment
        grid_idxs = self.to_tensor(grid_idxs)
        center_offset = -self.center_align(grid_idxs)
        grid_idxs = grid_idxs + center_offset
        world_offset = center_offset.cpu().numpy().reshape(1, 3) * self.voxel_size

        c2w = np.linalg.inv(ref_w2cs)
        c2w[:, :3, 3] = c2w[:, :3, 3] + world_offset
        ref_w2cs = np.linalg.inv(c2w)

        if self.split == 'train':
            grid_idxs = self.to_tensor(grid_idxs)
            if self.aug_offset_limit > 0:
                grid_idxs, offset = self.aug_uniform_offset(grid_idxs, 0, self.resolution - 1, self.aug_offset_limit)
                world_offset = offset.cpu().numpy().reshape(1, 3) * self.voxel_size
                c2w = np.linalg.inv(ref_w2cs)
                c2w[:, :3, 3] = c2w[:, :3, 3] + world_offset
                ref_w2cs = np.linalg.inv(c2w)

        # both  train and test, need to do jagged
        jagged_latent_idxs = None
        if self.aug_jagged:
            grid_idxs = self.to_tensor(grid_idxs)
            if self.aug_perturbe_limit > 0 and np.random.rand() > 0.4:
                jagged_latent_idxs = self.extend_random_jagged_idxs(grid_idxs, 0,
                                                                    self.latent_resolution,
                                                                    max_offset=self.aug_perturbe_limit)
                jagged_latent_idxs, _ = np.unique(jagged_latent_idxs, axis=0, return_index=True)

        down_idx_data = self.to_numpy(grid_idxs) // self.latent_down_scale
        unique_down_idxs, unique_indices = np.unique(down_idx_data, axis=0, return_index=True)

        coarse_ijks = self.get_dilation_idxs(unique_down_idxs, jagged_latent_idxs)
        coarse_ijks = self.get_nearest_idxs(coarse_ijks)

        unique_down_idxs = self.to_tensor(unique_down_idxs)
        coarse_ijks = self.to_tensor(coarse_ijks)

        map_dict = self.build_ijk_index_mapping(unique_down_idxs)
        mapping_idx = self.ijk_to_index(map_dict, coarse_ijks)
        coarse_ijks = coarse_ijks[mapping_idx < 0]
            # self.print_shape('un-match:', jagged_latent_idxs)

        semantics = latents[:, -1]
        latents = latents[:, :3]

        batch_idx = torch.zeros((grid_idxs.shape[0], 1), dtype=grid_idxs.dtype).to(grid_idxs)
        grid_idxs = torch.cat([batch_idx, grid_idxs], dim=-1).to(torch.int32)
        sp_tensor = sp.SparseTensor(feats=latents, coords=grid_idxs)

        data['ref_images'] = torch.from_numpy(ref_images / 255.0).to(torch.float32)
        data['ref_w2cs'] = torch.from_numpy(ref_w2cs).to(torch.float32)
        data['intrinsic'] = intrinsic
        data['sp_tensor'] = sp_tensor
        data['data_id'] = torch.Tensor([data_id]).to(torch.int32)
        data['semantics'] = semantics.reshape(-1, 1)

        data['jagged_latent_idxs'] = self.to_tensor(coarse_ijks)
        self.iter += 1
        return data
