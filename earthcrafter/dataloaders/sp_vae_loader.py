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


class GSVAEDataset(Dataset):
    def __init__(self, data_path, split, load_ref_num=4, ref_score=30,
                 train_width=1280, train_height=720, src_width=1280, src_height=720, focal=2041.66146,
                 custom_name="sp_vae", max_voxel_num=250000,
                 text_emb_path="../data/objaverse/objaverse/text_emb", null_embed_path="./assets/null_text_emb.pkl",
                 text_embed_drop_prob=0.0, max_text_len=77, building_Id=15,
                 duplicate_num=1, split_base_path=None, **kwargs):

        self.custom_name = custom_name
        # self.resolution = resolution
        self.ref_score = ref_score
        self.load_ref_num = load_ref_num
        self.split = split
        # self.voxel_size = 1.0 / resolution

        self.train_width = train_width
        self.train_height = train_height
        self.src_width = src_width
        self.src_height = src_height
        self.max_voxel_num = max_voxel_num

        self.fl_x = focal
        self.fl_y = focal

        # setup path
        self.data_path = data_path
        assert os.path.isfile(self.data_path), 'Train Path not exist ! : {}'.format(self.data_path)
        # assert os.path.isfile(self.val_path), 'Val Path not exist ! : {}'.format(self.val_path)

        self.invalid_set = set()

        self.datas = self.load_items(self.data_path)

        self._length = len(self.datas)
        self.num_instance_images = self._length

        random.shuffle(self.datas)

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
            for cur_line in f.readlines():
                cur_line = cur_line.strip()
                cur_split = cur_line.split(';')
                if len(cur_split) == 3:
                    cur_model_path, cur_text_path, cur_category = cur_split
                    cur_dict = {'category': cur_category, 'model_path': cur_model_path, 'text_path': cur_text_path}
                else:
                    cur_dict = {'category': 'scene', 'model_path': cur_line, 'text_path': ''}

                data_list.append(cur_dict)
        print('[SpVaeLoader]Load {} items from: {}'.format(len(data_list), data_path))
        return data_list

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
            random_indices = np.random.permutation(img_list_length)
        else:
            random_indices = np.arange(0, img_list_length)

        pose_list = []
        data_list = []
        random_index = 0
        while len(tried_paths) < img_list_length:
            # Randomly sample an index
            index = random_indices[random_index]
            random_index += 1

            # Check if this index has already been tried
            if index in tried_paths:
                continue

            # Mark this index as tried
            tried_paths.add(index)

            # Get the path from the img_list
            random_path = img_list[index]

            random_path = os.path.join(ref_dir, random_path)
            try:
                image_data = cv2.imread(random_path)
                if self.train_height != image_data.shape[0]:
                    image_data = cv2.resize(image_data, (self.train_width, self.train_height))

                data_list.append(image_data[:, :, ::-1])
                pose_list.append(ref_poses[index])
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

            input_data['ref_images'] = ref_images
            input_data['ref_poses'] = ref_poses
            # return input_data, category, model_path
            return input_data, model_path
        except:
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
                       input_global_offset, input_global_scale,
                       input_local_offset, input_local_scale,
                       input_local_shape_scale, input_swap_yz):

        global_offset = np.array(input_global_offset)
        global_scale = np.array(input_global_scale)
        # print('global_offset:{}   global_scale:{}'.format(global_offset, global_scale))
        local_offset = np.array(input_local_offset)
        local_scale = np.array(input_local_scale)
        # print('local_offset:{}   local_scale:{}   local_shape_scale:{}'.format(local_offset, local_scale, input_local_shape_scale))

        pose_t = input_poses[:, :3, 3]
        global_pose_t = (pose_t * global_scale) + global_offset  # convert to range 600mx600m
        # print(global_pose_t)
        global_pose_t = (global_pose_t - local_offset) / local_scale  # convert to local range [-0.5, 0.5]
        # print(global_pose_t)
        global_pose_t = global_pose_t * input_local_shape_scale  # convert to local range [-0.95, 0.95]
        # print(global_pose_t)
        # print('pose_t:{}'.format(pose_t))
        new_poses = input_poses.copy()
        new_poses[:, :3, 3] = global_pose_t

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
        while grid_idxs.shape[0] > self.max_voxel_num:
            grid_idxs, latents = self.cut_voxel_volume(grid_idxs, latents)

        ref_images = input_data['ref_images']
        ref_poses = input_data['ref_poses']
        ref_images = np.stack(ref_images, axis=0)  # h,w,c * ref_num
        ref_poses = np.stack(ref_poses, axis=0)  # ref_num * 4 * 4

        ref_w2cs = self.pose_alignment(ref_poses,
                                        input_global_offset=input_data['scene_offset'],
                                        input_global_scale=input_data['scene_scale'],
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

        batch_idx = torch.zeros((grid_idxs.shape[0], 1), dtype=grid_idxs.dtype).to(grid_idxs)
        grid_idxs = torch.cat([batch_idx, grid_idxs], dim=-1)
        sp_tensor = sp.SparseTensor(feats=latents, coords=grid_idxs)

        data['ref_images'] = torch.from_numpy(ref_images / 255.0).to(torch.float32)
        data['ref_w2cs'] = torch.from_numpy(ref_w2cs).to(torch.float32)
        data['intrinsic'] = intrinsic
        data['sp_tensor'] = sp_tensor
        # data['latents'] = latents

        return data
