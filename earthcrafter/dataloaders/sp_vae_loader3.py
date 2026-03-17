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
import fvdb
import time
import numpy as np
from torch.utils.data import Dataset
from earthcrafter.modules import sparse as sp


def downview_render(input_voxels_idxs, input_semantics,  semantic_num=18, key=''):

    min_voxel = torch.min(input_voxels_idxs, dim=0)[0]
    max_voxel = torch.max(input_voxels_idxs, dim=0)[0]

    volume_range = max_voxel - min_voxel + 1 #x,y,z

    downview_render_shape = (volume_range[1], volume_range[0]) #h,w

    onehot_feats = torch.nn.functional.one_hot(input_semantics.to(torch.long), num_classes=semantic_num).to(torch.float32)
    weights = torch.pow(input_voxels_idxs[:, -1] / max_voxel[-1] * 3, 3).to(torch.float32)

    x_idx = input_voxels_idxs[:, 0] - min_voxel[0]
    y_idx = input_voxels_idxs[:, 1] - min_voxel[1]
    image_idxs = y_idx * downview_render_shape[1] + x_idx #nx1

    image_tensors_sum = torch.zeros((downview_render_shape[0] * downview_render_shape[1], semantic_num), dtype=torch.float32)
    weights_sum = torch.zeros((downview_render_shape[0] * downview_render_shape[1], 1), dtype=torch.float32)

    onehot_feats = onehot_feats * weights

    image_tensors_sum.index_add_(0, image_idxs, onehot_feats)
    weights_sum.index_add_(0, image_idxs, weights)
    image_tensors_sum = image_tensors_sum / (weights + 1e-6)
    image_semanitcs = torch.argmax(image_tensors_sum, dim=-1)

    image_sem = image_semanitcs.reshape(downview_render_shape) * 15
    image_sem = torch.clip(image_sem, 0, 255).cpu().numpy().astype(np.uint8)
    image_sem_g = 255 - image_sem
    image_sem = np.stack([image_sem, image_sem, image_sem_g], axis=-1)
    save_dir = './downview_renders/'
    os.makedirs(save_dir, exist_ok=True)
    cur_save_path = os.path.join(save_dir, 'downview_render_{}.jpg'.format(key))
    cv2.imwrite(cur_save_path, image_sem)
    print('downview_render: {}'.format(cur_save_path))

    voxel_semantics = image_semanitcs[image_idxs]
    return voxel_semantics


class GSVAEDataset3(Dataset):
    def __init__(self, data_path, split, train_iter, load_ref_num=4, ref_score=15,
                 train_width=1280, train_height=720, src_width=1280, src_height=720, focal=2041.66146,
                 custom_name="sp_vae", max_voxel_num=250000, empty_rate=0.15, sampling_sharp_degree=1.0, extend_rate=0.08,
                 resolution=360, aug_offset_limit=25, aug_perturbe_limit=0, aug_extend_limit=0, only_flux=False, aug_flip=True,
                 text_emb_path="../data/objaverse/objaverse/text_emb", null_embed_path="./assets/null_text_emb.pkl",
                 text_embed_drop_prob=0.0, max_text_len=77, building_Id=15,
                 duplicate_num=1, data_sampling_degree=3.0, **kwargs):

        self.custom_name = custom_name
        self.ref_score = ref_score
        self.load_ref_num = load_ref_num
        self.split = split

        self.resolution = resolution
        self.voxel_size = 1.0 / resolution
        self.aug_offset_limit = aug_offset_limit
        self.aug_perturbe_limit = aug_perturbe_limit
        self.aug_extend_limit = aug_extend_limit
        self.extend_rate = extend_rate
        self.aug_flip = aug_flip

        print('[GSVAEDataset2]aug_offset_limit:{}  aug_perturbe_limit:{}  aug_flip:{}'.format(self.aug_offset_limit,
                                                                                              self.aug_perturbe_limit,
                                                                                              self.aug_flip))
        self.train_iter = train_iter
        self.iter = 0
        self.empty_rate = empty_rate
        self.only_flux = only_flux

        self.train_width = train_width
        self.train_height = train_height
        self.src_width = src_width
        self.src_height = src_height
        self.max_voxel_num = max_voxel_num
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

        self.datas, self.heights = self.load_items(self.data_path) #height z voxel idxs range [9, 359]
        if len(self.heights) > 0:
            self.src_heights = np.clip(self.heights, 0, 200) #360 voxels-200m, 200 voxels corresponding 111m
            self.heights = np.array(self.src_heights).astype(np.float64) / 10
            self.heights = np.power(self.heights, self.data_sampling_degree)
            height_sum = np.sum(self.heights)
            self.heights = self.heights / height_sum
        else:
            self.heights = None

        self._length = len(self.datas)
        self.num_instance_images = self._length

        # random.shuffle(self.datas)

        # setup text condition
        # if DS.TEXT_EMBEDDING in self.spec:
        #     self.text_emb_path = text_emb_path
        #     self.null_text_emb = torch.load(null_embed_path)
        #     self.max_text_len = max_text_len
        #     self.text_embed_drop_prob = text_embed_drop_prob

        self.duplicate_num = duplicate_num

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

    def weighted_random_sample(self, ref_pose_c2w, m, iter_factor):
        # Extract height values for weights
        n = len(ref_pose_c2w)

        if m >= n:
            sampled_indices = list(range(n))
            random.shuffle(sampled_indices)
            return sampled_indices

        heights = []
        for cur_ref_idx in range(n):
            cur_c2w = ref_pose_c2w[cur_ref_idx]
            heights.append(cur_c2w[2, 3])  # Z is the hieght

        heights = np.array(heights)
        # Calculate the sum of all heights
        total_height = np.sum(heights)

        # Calculate new weights: mix of direct and inverse proportion according to weight_factor
        max_height = np.max(heights)
        max_height = max_height + max_height / 20  # 500m -> 25m

        # max_height = max_height + np.min(heights)
        total_reverse_height = np.sum(max_height - heights)

        weights = []
        for h in heights:
            # cur_weight = (1 - iter_factor) * (h / total_height) + iter_factor * ((max_height - h) / total_reverse_height)
            cur_weight = (max_height - h) / total_reverse_height
            cur_weight = np.power(cur_weight, self.sampling_sharp_degree + iter_factor)
            weights.append(cur_weight)

        weights = np.array(weights)
        weights = weights / np.sum(weights)

        # Get indices for all data objects
        available_indices = list(range(n))

        # Sample indices without replacement
        sampled_indices = set()
        while len(sampled_indices) < m:
            index = random.choices(available_indices, weights=weights, k=1)[0]
            sampled_indices.add(index)
            # To remove the object for further selection if duplicates should be avoided
            weights[index] = 0

        return list(sampled_indices)

    def random_load_images(self, ref_dir, ref_poses, img_list, ref_scores, load_num):
        # Use a set to keep track of the tried paths
        tried_paths = set()

        ref_scores = np.array(ref_scores)

        valid_mask = ref_scores > self.ref_score
        valid_idxs = np.nonzero(valid_mask)[0].tolist()

        ref_poses = [ref_poses[cur_idx] for cur_idx in valid_idxs]
        img_list = [img_list[cur_idx] for cur_idx in valid_idxs]

        img_list_length = len(img_list)
        # print('[random_load_images]ref_poses:{} img_list:{}'.format(len(ref_poses), img_list[0]))

        if self.split == 'train':
            iter_factor = 1.0 * self.iter / self.train_iter
            sampled_indices = self.weighted_random_sample(ref_poses, load_num + 3, iter_factor)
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

    def get_ranodm_cut_position(self, input_left, input_right, input_shrink_rate, offset=4):

        length = input_right - input_left
        new_len = int(input_shrink_rate * length) - offset

        if self.split == 'train':
            cut_idx = np.random.randint(0, length - new_len, 1)
        else:
            cut_idx = int((length - new_len) // 2)

        left_cut = input_left + cut_idx
        right_cut = left_cut + new_len
        return left_cut, right_cut

    def cut_voxel_volume(self, input_grid_idxs, input_feats):

        overflow_rate = 1.0 * self.max_voxel_num / input_grid_idxs.shape[0]
        shrink_rate = np.sqrt(overflow_rate)

        min_idxs, max_idxs = torch.min(input_grid_idxs[:, :2], dim=0)[0], torch.max(input_grid_idxs[:, :2], dim=0)[0]

        i_left, i_right = self.get_ranodm_cut_position(min_idxs[0], max_idxs[0], shrink_rate)
        j_left, j_right = self.get_ranodm_cut_position(min_idxs[1], max_idxs[1], shrink_rate)

        cut_mask_i = torch.logical_and(input_grid_idxs[:, 0] > i_left, input_grid_idxs[:, 0] < i_right)
        cut_mask_j = torch.logical_and(input_grid_idxs[:, 1] > j_left, input_grid_idxs[:, 1] < j_right)
        cut_mask = torch.logical_and(cut_mask_i, cut_mask_j)
        sample_idxs = input_grid_idxs[cut_mask, :]
        sample_feats = input_feats[cut_mask, :]

        # print('[cut_voxel_volume] SrcNum:{}  SampleNum:{}   Overflow Rate:{}'.format(input_grid_idxs.shape[0], sample_idxs.shape[0], overflow_rate))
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

    def aug_perturbe_offset(self, idx_data, min_idx, max_idx, max_offset):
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
        # unique_indices = self.to_tensor(unique_indices).to(torch.long)
        # new_feat = latent_data[unique_indices, :]
        # print('SrcLen:{}  PerturbLen:{}'.format(idx_data.shape[0], new_idx.shape[0]))
        return new_idx

    def aug_extend_perturbe_offset(self, idx_data, min_idx, max_idx, max_offset):
        # Initialize the random seed for reproducibility, remove or replace as desired
        # np.random.seed(0)
        idx_data = self.to_numpy(idx_data)

        perturb_len = idx_data.shape[0]
        extend_len = int(perturb_len * (self.extend_rate + 0.05) + 1)
        random_position = np.random.randint(0, perturb_len - extend_len, 1).item()

        perturb_anchor_idxs = idx_data[random_position:random_position+extend_len, :]
        # Get random offsets within the specified range
        random_offsets = np.random.randint(-max_offset, max_offset + 1, perturb_anchor_idxs.shape)
        # Add random offsets to the original indices
        perturbed_idx_data = perturb_anchor_idxs + random_offsets

        # Clip to ensure indices remain within valid range
        perturbed_idx_data = np.clip(perturbed_idx_data, min_idx, max_idx)

        valid_mask = np.sum(np.abs(random_offsets), axis=1) > 0

        perturbed_idx_data = perturbed_idx_data[valid_mask, :]
        # Remove duplicates and retain unique rows and their indices
        unique_perturbed_idx_data, unique_indices = np.unique(perturbed_idx_data, axis=0, return_index=True)

        # new_idx = self.to_tensor(unique_perturbed_idx_data)
        # unique_indices = self.to_tensor(unique_indices).to(torch.long)
        # perturbed_idxs = unique_perturbed_idx_data[random_position:random_position+extend_len, :]

        # print('SrcLen:{}  PerturbLen:{}'.format(idx_data.shape[0], unique_perturbed_idx_data.shape[0]))
        return unique_perturbed_idx_data

    def get_perturbe_feat(self, src_idxs, src_feat, perturbe_idxs):
        # start_time = time.time()
        perturbe_grid = fvdb.gridbatch_from_ijk(fvdb.JaggedTensor([perturbe_idxs.long()]), voxel_sizes=[[1.0] * 3, ], origins=[[0.0] * 3, ])
        ref_xyz = src_idxs.to(src_feat.dtype)
        perturbe_feat = perturbe_grid.splat_trilinear(fvdb.JaggedTensor(ref_xyz), fvdb.JaggedTensor(src_feat))
        # end_time = time.time()
        # print('[get_perturbe_feat]{}'.format(end_time - start_time))
        return perturbe_feat.jdata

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

        idx_offset = self.resolution - 1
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

            # Adjust translation (flip x component and adjust for center)
            latent_data[:, 0] = -latent_data[:, 0]  # flip normal

        if np.random.random() > 0.5:
            # Flip y coordinates around center
            flipped_idx[:, 1] = - idx_data[:, 1] + idx_offset
            # Flip rotation (negate first column of rotation matrix)
            flipped_c2w[:, 1, :3] = -c2w[:, 1, :3]
            # offset
            flipped_c2w[:, 1, 3] = -c2w[:, 1, 3] + t_offset

            # Adjust translation (flip y component and adjust for center)
            latent_data[:, 1] = -latent_data[:, 1]  # flip normal

        return flipped_idx, latent_data, flipped_c2w

    def print_shape(self, key, data):
        print('[{}] Shape:{} Dtype:{}'.format(key, data.shape, data.dtype))

    def __getitem__(self, data_id):
        # data_id = 0
        data = {}
        input_data, model_path = self.load_data(data_id)
        while input_data is None:
            data_id += 1
            input_data, model_path = self.load_data(data_id)

        grid_idxs = input_data['grid_idxs'].astype(np.int32)
        latents = input_data['latents']

        grid_idxs = self.to_tensor(grid_idxs)
        latents = self.to_tensor(latents)
        if self.only_flux and latents.shape[1] == 66:
            normal = latents[:, :3]
            flux = latents[:, 18:]
            latents = torch.cat([normal, flux], dim=-1)

        while grid_idxs.shape[0] > self.max_voxel_num:
            grid_idxs, latents = self.cut_voxel_volume(grid_idxs, latents)

        ref_images = input_data['ref_images']
        ref_poses = input_data['ref_poses']
        ref_images = np.stack(ref_images, axis=0)  # h,w,c * ref_num
        ref_poses = np.stack(ref_poses, axis=0)  # ref_num * 4 * 4

        ref_w2cs = self.pose_alignment(ref_poses,
                                       input_local_offset=input_data['offset'],
                                       input_local_scale=input_data['scale'],
                                       input_local_shape_scale=input_data['shape_scale'],
                                       input_swap_yz=input_data['swap_yz'],
                                       )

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

            grid_idxs = self.to_tensor(grid_idxs)
            if self.aug_perturbe_limit > 0 and np.random.rand() > 0.5:
                perturbe_idxs = self.aug_perturbe_offset(grid_idxs, 0, self.resolution, max_offset=self.aug_perturbe_limit)
            else:
                perturbe_idxs = None

            if self.aug_extend_limit > 0 and np.random.rand() > 0.5:
                input_idxs = grid_idxs if perturbe_idxs is None else perturbe_idxs
                extend_idxs = self.aug_extend_perturbe_offset(input_idxs, 0, self.resolution, max_offset=self.aug_extend_limit)
                extend_idxs = self.to_tensor(extend_idxs)
            else:
                extend_idxs = None

            new_idxs = None
            if perturbe_idxs is not None:
                new_idxs = perturbe_idxs

            if extend_idxs is not None:
                if new_idxs is not None:
                    new_idxs = torch.cat([new_idxs, extend_idxs], dim=0)
                else:
                    new_idxs = extend_idxs

            if new_idxs is not None:
                perturb_latent = self.get_perturbe_feat(grid_idxs, latents, new_idxs)
                if perturbe_idxs is not None:
                    grid_idxs = new_idxs
                    latents = perturb_latent
                else:
                    if extend_idxs is not None:
                        grid_idxs = torch.cat([grid_idxs, new_idxs], dim=0)
                        latents = torch.cat([latents, perturb_latent], dim=0)

            grid_idxs = self.to_tensor(grid_idxs)
            if self.aug_offset_limit > 0:
                grid_idxs, offset = self.aug_uniform_offset(grid_idxs, 0, self.resolution, self.aug_offset_limit)
                world_offset = offset.cpu().numpy().reshape(1, 3) * self.voxel_size
                c2w = np.linalg.inv(ref_w2cs)
                c2w[:, :3, 3] = c2w[:, :3, 3] + world_offset
                ref_w2cs = np.linalg.inv(c2w)

        # downview_render(grid_idxs, semantics, key=data_id)
        batch_idx = torch.zeros((grid_idxs.shape[0], 1), dtype=grid_idxs.dtype).to(grid_idxs)
        grid_idxs = torch.cat([batch_idx, grid_idxs], dim=-1).to(torch.int32)
        sp_tensor = sp.SparseTensor(feats=latents, coords=grid_idxs)

        data['ref_images'] = torch.from_numpy(ref_images / 255.0).to(torch.float32)
        data['ref_w2cs'] = torch.from_numpy(ref_w2cs).to(torch.float32)
        data['intrinsic'] = intrinsic
        data['sp_tensor'] = sp_tensor
        data['data_id'] = torch.Tensor([data_id]).to(torch.int32)
        # data['latents'] = latents
        self.iter += 1
        return data
