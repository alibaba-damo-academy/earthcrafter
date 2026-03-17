# Copyright (c) 2024, NVIDIA CORPORATION & AFFILIATES.  All rights reserved.
#
# NVIDIA CORPORATION & AFFILIATES and its licensors retain all intellectual property
# and proprietary rights in and to this software, related documentation
# and any modifications thereto.  Any use, reproduction, disclosure or
# distribution of this software and related documentation without an express
# license agreement from NVIDIA CORPORATION & AFFILIATES is strictly prohibited.

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import fvdb
import fvdb.nn as fvnn
from earthcrafter.modules.fvdb_blocks import vdb_to_sp, sp_to_vdb
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
from torchmetrics.image.fid import FrechetInceptionDistance
from lpips import LPIPS

class SpVaeLoss(nn.Module):
    def __init__(self, hparams):
        super().__init__()
        self.kl_weight = hparams.kl_weight
        self.ssim_weight = hparams.ssim_weight
        self.pixel_weight = hparams.pixel_weight
        self.struct_weights = hparams.struct_weights

        if hasattr(hparams, 'lpips_weight'):
            self.lpips_weight = hparams.lpips_weight
        else:
            self.lpips_weight = -1

        if hasattr(hparams, 'gs_weight'):
            self.gs_weight = hparams.gs_weight

        if hasattr(hparams, 'gs_pixel_weight'):
            self.gs_pixel_weight = hparams.gs_pixel_weight
            self.gs_ssim_weight = hparams.gs_ssim_weight
        else:
            self.gs_pixel_weight = hparams.pixel_weight
            self.gs_ssim_weight = hparams.ssim_weight

        self.ssim = StructuralSimilarityIndexMeasure(data_range=1.0).cuda()
        self.lpips = LPIPS(net='vgg').cuda()
        if hasattr(hparams, 'lpips_alex_weight'):
            self.lpips_alex = LPIPS(net='alex').cuda()
            self.lpips_alex_weight = hparams.lpips_alex_weight
        else:
            self.lpips_alex = None
            self.lpips_alex_weight = -1

        self.psnr = PeakSignalNoiseRatio(data_range=1.0).cuda()

        if hasattr(hparams, 'flow_weight'):
            self.fid = FrechetInceptionDistance(feature=2048).cuda()
        else:
            self.fid = None

    def check_loss(self, loss_tensor):
        has_nan = torch.isnan(loss_tensor).any()
        has_inf = torch.isinf(loss_tensor).any()
        if has_nan or has_inf:
            return torch.tensor(0.0)
        else:
            return loss_tensor

    def get_kl_weight(self, global_step):
        # linear annealing the kl weight
        if global_step > self.hparams.anneal_star_iter:
            if global_step < self.hparams.anneal_end_iter:
                kl_weight = self.hparams.kl_weight_min + \
                            (self.hparams.kl_weight_max - self.hparams.kl_weight_min) * \
                            (global_step - self.hparams.anneal_star_iter) / \
                            (self.hparams.anneal_end_iter - self.hparams.anneal_star_iter)
            else:
                kl_weight = self.hparams.kl_weight_max
        else:
            kl_weight = self.hparams.kl_weight_min

        return kl_weight

    def kl_loss(self, input_mus, input_logvars, eps=1e-6):
        # print(input_mus.shape, input_logvars.shape)
        kld = 0.0
        for mu, logvar in zip(input_mus, input_logvars):
            num_voxel = mu.size(0)
            if num_voxel == 0:
                continue
            
            # print(mu[0])
            # print(torch.max(mu))
            # print(torch.max(logvar))
            
            # print(torch.sum(torch.exp(logvar)))
            kld_temp = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            # kld_total = kld_temp.item()
            # if self.hparams.normalize_kld:
            # print(kld_temp, num_voxel)
            kld_temp /= num_voxel

            kld += kld_temp

        return kld

    def l1_loss(self, input_pred, input_gt, input_valid_mask=None, input_invalid_mask=None):

        valid_gt = input_gt
        valid_pred = input_pred
        if input_valid_mask is not None:
            valid_gt = input_gt[input_valid_mask]
            valid_pred = input_pred[input_valid_mask]

        if input_invalid_mask is not None:
            valid_gt[input_invalid_mask] = valid_pred[input_invalid_mask].detach()

        image_loss = F.l1_loss(valid_gt, valid_pred)
        return image_loss

    def attribute_l1_loss(self, pred, target):
        image_loss = F.l1_loss(pred, target)
        return image_loss

    def ssim_loss(self, input_pred, input_gt, input_invalid_mask=None):
        if input_invalid_mask is not None:
            input_gt[input_invalid_mask] = input_pred[input_invalid_mask].detach()

        ssim_loss = 1 - self.ssim(input_gt.permute(0, 3, 1, 2), input_pred.permute(0, 3, 1, 2))
        return ssim_loss

    def lpips_loss(self, input_pred, input_gt, input_invalid_mask=None):
        if input_invalid_mask is not None:
            input_gt[input_invalid_mask] = input_pred[input_invalid_mask].detach()

        gt = input_gt.permute(0, 3, 1, 2)
        pred = input_pred.permute(0, 3, 1, 2)
        if self.lpips_alex_weight < 0:
            lpips_loss = self.lpips(gt, pred).mean()
        elif self.lpips_alex_weight > 1:
            lpips_loss = self.lpips_alex(gt, pred).mean()
        else:
            lpips_loss = self.lpips(gt, pred).mean()
            lpips_alex_loss = self.lpips_alex(gt, pred).mean()
            lpips_loss = lpips_loss * (1.0 - self.lpips_alex_weight) + lpips_alex_loss * self.lpips_alex_weight

        return lpips_loss

    def psnr_loss(self, input_pred, input_gt, input_invalid_mask=None):
        if input_invalid_mask is not None:
            input_gt[input_invalid_mask] = input_pred[input_invalid_mask].detach()

        return self.psnr(input_gt.permute(0, 3, 1, 2), input_pred.permute(0, 3, 1, 2))

    def struct_acc(self, pd_struct: fvnn.VDBTensor, gt_grid: fvdb.GridBatch):
        assert torch.allclose(pd_struct.grid.origins, gt_grid.origins)
        assert torch.allclose(pd_struct.grid.voxel_sizes, gt_grid.voxel_sizes)
        idx_mask = gt_grid.ijk_to_index(pd_struct.grid.ijk).jdata == -1
        idx_mask = idx_mask.long()
        return torch.mean((pd_struct.data.jdata.argmax(dim=1) == idx_mask).float()) * 100

    def cross_entropy(self, pd_struct: fvnn.VDBTensor, gt_grid: fvdb.GridBatch):
        # print(pd_struct.grid.origins, gt_grid.origins)
        assert torch.allclose(pd_struct.grid.origins, gt_grid.origins)
        assert torch.allclose(pd_struct.grid.voxel_sizes, gt_grid.voxel_sizes)
        idx_mask = gt_grid.ijk_to_index(pd_struct.grid.ijk).jdata == -1
        idx_mask = idx_mask.long()
        # rate = 100.0 * idx_mask.sum() / idx_mask.shape[0]
        # print('[cross_entropy] Num:{}  Foreground:{}'.format(idx_mask.shape[0], rate))
        loss = F.cross_entropy(pd_struct.data.jdata.to(torch.float32), idx_mask)
        return pd_struct.data.jdata[0, 0] * 0 if idx_mask.size(0) == 0 else loss

    def build_gt_grid(self, input_grid, level_num, base_voxel_size):
        hash_tree = {}
        input_xyz = input_grid.grid_to_world(input_grid.ijk.float())

        for depth in range(level_num - 1):

            voxel_size = [base_voxel_size * (2 ** depth)] * 3
            origins = [sv / 2. for sv in voxel_size]

            if depth == 0:
                hash_tree[depth] = input_grid
            else:
                hash_tree[depth] = fvdb.gridbatch_from_nearest_voxels_to_points(input_xyz,
                                                                                  voxel_sizes=voxel_size,
                                                                                  origins=origins)
        return hash_tree

    def statistic_volume_rate(self, input_grid, level_idx):
        idxs = input_grid.ijk.jdata
        min_idx = torch.min(idxs, dim=0)[0]
        max_idx = torch.max(idxs, dim=0)[0]
        edge_len = max_idx - min_idx
        volume_area = edge_len.prod()
        act_data = idxs.shape[0]
        valid_rate = 100.0 * act_data / volume_area
        print('[statistic_volume_rate]level_idx:{0} min_idx:{1}  max_idx:{2}  valid_rate:{3:.2f}'.format(level_idx, min_idx, max_idx, valid_rate))


    def hier_struct_ce_loss(self, input_encoder_dict, input_struct_dict, input_level_num, input_step=-1, smooth_threshold=35000):

        # gt_grid_dict = self.build_gt_grid(base_vdb_tensor.grid, input_level_num, input_voxel_len)

        loss_dict = {}
        for cur_level_idx in range(input_level_num - 1):
            cur_gt_grid = input_encoder_dict['vdb_struct_grid_{}'.format(cur_level_idx)]
            cur_struct_key = 'vdb_struct_{}'.format(cur_level_idx)
            cur_loss = self.cross_entropy(input_struct_dict[cur_struct_key], cur_gt_grid)
            loss_dict['struct_{}'.format(cur_level_idx)] = cur_loss * self.struct_weights[cur_level_idx]

            if input_step > smooth_threshold and cur_level_idx != 0:
                if cur_level_idx == 1 and cur_loss > 1e-2:
                    loss_dict['struct_{}'.format(0)] = 0.01 * loss_dict['struct_{}'.format(0)]
                    print('[Warning] skip level_0 loss from level:{}'.format(cur_level_idx))

                if cur_level_idx == 2 and cur_loss > 1e-3:
                    loss_dict['struct_{}'.format(0)] = 0.01 * loss_dict['struct_{}'.format(0)]
                    print('[Warning] skip level_0 loss from level:{}'.format(cur_level_idx))

            # self.statistic_volume_rate(cur_gt_grid, cur_level_idx)

        return loss_dict

    def hier_struct_acc(self, input_sp_tensor, input_encoder_dict, input_struct_dict, input_voxel_len, input_level_num):

        base_grid = sp_to_vdb(input_sp_tensor, input_voxel_len, only_grid=True)

        loss_dict = {}
        for cur_level_idx in range(input_level_num - 1):
            if cur_level_idx == 0:
                cur_gt_grid = base_grid
            else:
                cur_gt_grid = input_encoder_dict['vdb_struct_grid_{}'.format(cur_level_idx)]

            cur_struct_key = 'vdb_struct_{}'.format(cur_level_idx)
            cur_loss = self.struct_acc(input_struct_dict[cur_struct_key], cur_gt_grid)
            loss_dict['sacc_{}'.format(cur_level_idx)] = cur_loss

        return loss_dict