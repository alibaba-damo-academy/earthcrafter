import sys

sys.path.append('/mnt/3d_shuyao/dl/trellis/')

import copy
import fvdb
import fvdb.nn as fvnn
from fvdb import JaggedTensor
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
from earthcrafter.modules import sparse as sp
from earthcrafter.modules.utils import convert_module_to_f16, sp_to_vdb, vdb_to_sp, build_ijk_index_mapping, get_matching_idxs, batch_vdb_ijk_to_idx
from earthcrafter.modules.sparse.transformer import SparseTransformerBlock, SparseLinear, SparseGELU
from earthcrafter.modules.transformer import AbsolutePositionEmbedder


def upsample_block_attn_config(num_blocks, attn_mode, window_size):
    """
    Return the attention configuration of the model.
    """
    for i in range(num_blocks):
        if attn_mode == "shift_window":
            yield "serialized", window_size, 0, (16 * (i % 2),) * 3, sp.SerializeMode.Z_ORDER
        elif attn_mode == "shift_sequence":
            yield "serialized", window_size, window_size // 2 * (i % 2), (0, 0, 0), sp.SerializeMode.Z_ORDER
        elif attn_mode == "shift_order":
            yield "serialized", window_size, 0, (0, 0, 0), sp.SerializeModes[i % 4]
        elif attn_mode == "full":
            yield "full", None, None, None, None
        elif attn_mode == "swin":
            yield "windowed", window_size, None, window_size // 2 * (i % 2), None


class SparseProjNet(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.mlp = nn.Sequential(
            SparseLinear(in_channels, out_channels),
            SparseGELU(approximate="tanh"),
            SparseLinear(out_channels, out_channels),
        )

    def forward(self, x):
        return self.mlp(x)

class UpConvBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 scale_factor=[2, 2, 2]
                 ):
        super().__init__()

        self.upsample = fvnn.UpsamplingNearest(scale_factor)

        self.conv = fvnn.SparseConv3d(in_channels, in_channels, kernel_size=3, stride=1, bias=False)

    def forward(self, input, struct_decision=None):
        feat = self.upsample(input, struct_decision)
        feat = self.conv(feat)
        return feat


class DownShuffleBlock(nn.Module):
    def __init__(self, in_channels, out_pool_channels, out_shuffle_channels, scale_factor=[2, 2, 2]):
        super().__init__()

        self.proj_pool = fvnn.SparseConv3d(in_channels, out_pool_channels, kernel_size=1, stride=1, bias=False)
        self.pooling_down = fvnn.MaxPool(scale_factor)

        self.shuffle_down = fvnn.SparseConv3d(in_channels, out_shuffle_channels, kernel_size=2, stride=2,
                                             bias=False)  # this is equal to dwon-pixelshuffle + MLP

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.proj_pool.apply(convert_module_to_f16)
        self.shuffle_down.apply(convert_module_to_f16)

    def down_pixelshuffle(self, input_shuffle_vdb_tensor, input_pool_vdb_tensor):

        # shuffle_ijk = input_shuffle_vdb_tensor.grid.ijk.jdata
        # pool_ijk = input_pool_vdb_tensor.grid.ijk.jdata
        # print('Down Diff:{}'.format(torch.sum(torch.abs(shuffle_ijk - pool_ijk))))
        input_pool_vdb_tensor.data.jdata = torch.cat([input_pool_vdb_tensor.data.jdata,
                                                      input_shuffle_vdb_tensor.data.jdata], dim=-1)

    def forward(self, input):
        pool_feat = self.proj_pool(input)
        pool_feat = self.pooling_down(pool_feat)

        # shuffle_feat = self.proj_shuffle(input)
        shuffle_feat = self.shuffle_down(input)

        self.down_pixelshuffle(shuffle_feat, pool_feat)
        return pool_feat


class UpShuffleBlock(nn.Module):
    def __init__(self, in_channels, out_pool_channels=None, out_shuffle_channels=None, scale_factor=[2, 2, 2]):
        super().__init__()

        self.upsample = fvnn.UpsamplingNearest(scale_factor)
        self.up_sample0 = fvnn.UpsamplingNearest(1)

        if out_pool_channels is None:
            out_pool_channels = in_channels // 4
            out_shuffle_channels = in_channels - out_pool_channels

        self.proj_pool = fvnn.SparseConv3d(in_channels, out_pool_channels, kernel_size=1, stride=1, bias=False)

        self.proj_shuffle = fvnn.SparseConv3d(in_channels, out_shuffle_channels*8, kernel_size=1, stride=1, bias=False)

        self.pixelshuffle_offsets = torch.tensor(
            [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
            dtype=torch.long).view(1, 8, 3)

    def up_pixelshuffle(self, input_src_vdb_tensor, input_nearestup_vdb_tensor):
        src_ijk = input_src_vdb_tensor.grid.ijk.jdata
        src_feat = input_src_vdb_tensor.data.jdata
        n, c = src_feat.shape
        n_up = input_nearestup_vdb_tensor.grid.ijk.jdata.shape[0]

        src_ijk = src_ijk.unsqueeze(1).repeat(1, 8, 1)
        up_feat = src_feat.view(n, 8, -1)
        # print('src_ijk:{}'.format(src_ijk))
        if self.pixelshuffle_offsets.device != src_feat.device:
            self.pixelshuffle_offsets = self.pixelshuffle_offsets.to(src_feat.device)

        up_ijk = src_ijk * 2 + self.pixelshuffle_offsets
        up_ijk = up_ijk.view(-1, 3)
        up_feat = up_feat.view(-1, c // 8)

        near_to_up_idx = input_nearestup_vdb_tensor.grid.ijk_to_index(up_ijk).jdata

        up_to_near_map = near_to_up_idx.clone().detach()
        up_to_near_map[near_to_up_idx] = torch.arange(n_up).to(up_to_near_map)

        # up_to_near_idxs = up_ijk[up_to_near_map]
        # nearest_ijk = input_nearestup_vdb_tensor.grid.ijk.jdata
        # print('IJK diff:{}'.format(torch.sum(torch.abs(up_to_near_idxs - nearest_ijk))))

        up_to_near_feat = up_feat[up_to_near_map]

        input_nearestup_vdb_tensor.data.jdata = torch.cat([input_nearestup_vdb_tensor.data.jdata, up_to_near_feat], dim=-1)

    def get_up_pixelshuffle_jdata(self, src_ijk, src_feat, nearestup_grid, nearestup_jdata):

        n, c = src_feat.shape
        n_up = nearestup_grid.ijk.jdata.shape[0]

        src_ijk = src_ijk.unsqueeze(1).repeat(1, 8, 1)
        up_feat = src_feat.view(n, 8, -1)
        # print('src_ijk:{}'.format(src_ijk))
        if self.pixelshuffle_offsets.device != src_feat.device:
            self.pixelshuffle_offsets = self.pixelshuffle_offsets.to(src_feat.device)

        up_ijk = src_ijk * 2 + self.pixelshuffle_offsets
        up_ijk = up_ijk.view(-1, 3)
        up_feat = up_feat.view(-1, c // 8)

        near_to_up_idx = nearestup_grid.ijk_to_index(up_ijk).jdata

        up_to_near_map = near_to_up_idx.clone().detach()
        up_to_near_map[near_to_up_idx] = torch.arange(n_up).to(up_to_near_map)

        # up_to_near_idxs = up_ijk[up_to_near_map]
        # nearest_ijk = input_nearestup_vdb_tensor.grid.ijk.jdata
        # print('IJK diff:{}'.format(torch.sum(torch.abs(up_to_near_idxs - nearest_ijk))))

        up_to_near_feat = up_feat[up_to_near_map]
        new_jdata = torch.cat([nearestup_jdata, up_to_near_feat], dim=-1)
        return new_jdata

    def forward(self, input, up_gt_data=None):
        pool_feat = self.proj_pool(input)
        pool_feat = self.upsample(pool_feat)

        shuffle_feat = self.proj_shuffle(input)
        if pool_feat.grid_count == 1:
            self.up_pixelshuffle(shuffle_feat, pool_feat)
        else:
            new_jdatas = []
            batch_count = pool_feat.grid_count
            for cur_bidx in range(batch_count):
                cur_src_ijk = shuffle_feat.grid.ijk[cur_bidx].jdata
                cur_src_feat = shuffle_feat.data[cur_bidx].jdata

                cur_pool_ijk = pool_feat.grid.ijk[cur_bidx].jdata
                cur_pool_feat = pool_feat.data[cur_bidx].jdata

                cur_voxel_sizes = pool_feat.grid.voxel_sizes[cur_bidx]
                cur_voxel_origins = pool_feat.grid.origins[cur_bidx]
                cur_pool_grid = fvdb.gridbatch_from_ijk(cur_pool_ijk, voxel_sizes=cur_voxel_sizes, origins=cur_voxel_origins)
                cur_nearup_data = self.get_up_pixelshuffle_jdata(cur_src_ijk, cur_src_feat, cur_pool_grid, cur_pool_feat)
                new_jdatas.append(cur_nearup_data)

            pool_feat.data.jdata = torch.cat(new_jdatas, dim=0)

        if up_gt_data is not None:
            assert isinstance(up_gt_data, sp.SparseTensor)
            valid_mask_list = []
            batch_count = up_gt_data.shape[0]
            for cur_bidx in range(batch_count):
                cur_gt_slice = up_gt_data.layout[cur_bidx]
                cur_gt_ijk = up_gt_data.coords[cur_gt_slice, 1:]

                cur_gt_grid = fvdb.gridbatch_from_ijk(JaggedTensor([cur_gt_ijk]),
                                                          voxel_sizes=[[1.0] * 3],
                                                          origins=[[0.0] * 3])

                cur_up_dense_ijk = pool_feat.grid.ijk[cur_bidx].jdata
                cur_jdata_idxs = cur_gt_grid.ijk_to_index(cur_up_dense_ijk).jdata
                cur_valid_mask = cur_jdata_idxs > -1
                valid_mask_list.append(cur_valid_mask)

                # cur_valid_batch_idx = x.grid.ijk[cur_bidx].jdata[cur_valid_mask]
                # cur_valid_dense_ijk = cur_up_dense_ijk[cur_valid_mask]
                # cur_valid_dense_feat = x.data[cur_bidx].jdata[cur_valid_mask]

            valid_mask = torch.cat(valid_mask_list, dim=0)

            # valid_batch_idxs = x.grid.jidx.jata[valid_mask]
            # valid_coords = x.grid.ijk.jata[valid_mask]
            # valid_feats = x.data.jdata[valid_mask]
            pool_feat = self.up_sample0(pool_feat, valid_mask)
        return pool_feat


class SpUpShuffleBlock(nn.Module):
    def __init__(self, in_channels, out_pool_channels=None, out_shuffle_channels=None, scale_factor=[2, 2, 2]):
        super().__init__()

        if out_pool_channels is None:
            out_pool_channels = in_channels // 4
            out_shuffle_channels = in_channels - out_pool_channels

        self.proj_pool = sp.SparseConv3d(in_channels, out_pool_channels, kernel_size=1, stride=1, bias=False)

        self.proj_shuffle = sp.SparseConv3d(in_channels, out_shuffle_channels*8, kernel_size=1, stride=1, bias=False)

        self.pixelshuffle_offsets = torch.tensor(
            [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
            dtype=torch.long).view(1, 8, 3)
        self.pixelshuffle_offsets = torch.cat([torch.zeros_like(self.pixelshuffle_offsets[..., :1]), self.pixelshuffle_offsets], dim=-1)

    def nearest_up_sample(self, input_tensor, shuffle_feat=None):
        if self.pixelshuffle_offsets.device != input_tensor.feats.device:
            self.pixelshuffle_offsets = self.pixelshuffle_offsets.to(input_tensor.feats.device)

        new_coords = input_tensor.coords
        new_coords[:, 1:] *= 2

        new_coords = new_coords.unsqueeze(1) + self.pixelshuffle_offsets #nx1x4 + 1x8x4

        new_feats = input_tensor.feats.unsqueeze(1).expand(input_tensor.feats.shape[0], 8, *input_tensor.feats.shape[1:])
        if shuffle_feat is not None:
            shuffle_feat = shuffle_feat.view(shuffle_feat.shape[0], 8, -1)
            new_feats = torch.cat([new_feats, shuffle_feat], dim=-1)

        out = sp.SparseTensor(coords=new_coords.flatten(0, 1), feats=new_feats.flatten(0, 1), shape=input_tensor.shape)
        return out

    def forward(self, input, up_gt_data=None):
        pool_feat = self.proj_pool(input)
        shuffle_feat = self.proj_shuffle(input)

        pool_feat = self.nearest_up_sample(pool_feat, shuffle_feat)

        if up_gt_data is not None:
            assert isinstance(up_gt_data, sp.SparseTensor)
            gt_mapping_list = build_ijk_index_mapping(up_gt_data)
            match_idxs = get_matching_idxs(gt_mapping_list, pool_feat)
            valid_mask = match_idxs > -1
            new_coords = pool_feat.coords[valid_mask, :]
            new_feats = pool_feat.feats[valid_mask, :]
            pool_feat = sp.SparseTensor(coords=new_coords, feats=new_feats, shape=pool_feat.shape)
        return pool_feat


def get_downsample_layer(module_name='conv', scale_factor=2, kernel_size=2,
                         in_channels=None, out_channels=None,
                         out_pool_channels=None, out_shuffle_channels=None):
    print('[get_downsample_layer] name: {}'.format(module_name))
    match module_name.lower():
        case "conv":
            return fvnn.SparseConv3d(in_channels, out_channels, kernel_size=kernel_size, stride=2,
                                             bias=False)  # this is equal to dwon-pixelshuffle + MLP

        case "sp_conv":
            return sp.SparseConv3d(in_channels, out_channels, kernel_size=kernel_size, stride=2, bias=False)
        case "max":
            if in_channels == out_channels:
                return fvnn.MaxPool(scale_factor)
            else:
                return nn.Sequential(*[fvnn.MaxPool(scale_factor), fvnn.SparseConv3d(in_channels, out_channels, kernel_size=1, stride=1,
                                                 bias=False)])
        case "down_shuffle":
            return DownShuffleBlock(in_channels=in_channels, scale_factor=scale_factor,
                                  out_pool_channels=out_pool_channels,
                                  out_shuffle_channels=out_shuffle_channels)
        case _:
            raise NotImplementedError


def get_upsample_layer(module_name='nearest', scale_factor=2, kernel_size=2,
                       in_channels=None, out_pool_channels=None, out_shuffle_channels=None):
    print('[get_upsample_layer] name: {}'.format(module_name))
    match module_name.lower():
        case "conv":
            stride = scale_factor[0] if isinstance(scale_factor, (tuple, list)) else scale_factor
            return fvnn.SparseConv3d(in_channels, in_channels, kernel_size=kernel_size, stride=stride, transposed=True,
                                     bias=False)
        case "nearest":
            return fvnn.UpsamplingNearest(scale_factor)
        case "nearest_conv":
            return UpConvBlock(in_channels, scale_factor)
        case "up_shuffle":
            return UpShuffleBlock(in_channels=in_channels, scale_factor=scale_factor,
                                  out_pool_channels=out_pool_channels,
                                  out_shuffle_channels=out_shuffle_channels)
        case "sp_up_shuffle":
            return SpUpShuffleBlock(in_channels=in_channels,
                                    out_pool_channels=out_pool_channels,
                                    out_shuffle_channels=out_shuffle_channels)
        case _:
            raise NotImplementedError


class ConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, order: str, num_groups: int, kernel_size=3):
        super().__init__()
        for i, char in enumerate(order):
            if char == 'r':
                self.add_module('ReLU', fvnn.ReLU(inplace=True))
            elif char == 's':
                self.add_module('SiLU', fvnn.SiLU(inplace=True))
            elif char == 'l':
                self.add_module('LeakyReLU', fvnn.LeakyReLU(negative_slope=0.1, inplace=True))
            elif char == 'c':

                self.add_module('Conv', fvnn.SparseConv3d(
                    in_channels, out_channels, kernel_size, stride=1, bias='g' not in order))
            elif char == 'g':
                num_channels = in_channels if i < order.index('c') else out_channels
                if num_channels < num_groups:
                    num_groups = 1

                group_channel = num_channels // num_groups
                group_channel = max(group_channel, 16)
                group_channel = min(group_channel, num_channels)
                num_groups = num_channels // group_channel
                self.add_module('GroupNorm', fvnn.GroupNorm(
                    num_groups=num_groups, num_channels=num_channels, affine=True))
            else:
                raise NotImplementedError

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.GroupNorm.apply(convert_module_to_f16)  # GroupNorm
        self.Conv.apply(convert_module_to_f16)  # sp_conv3x3


class SpConvBlock(nn.Sequential):
    def __init__(self, in_channels: int, out_channels: int, order: str, num_groups: int, kernel_size=3):
        super().__init__()
        for i, char in enumerate(order):
            if char == 'r':
                self.add_module('ReLU', sp.SparseReLU(inplace=True))
            elif char == 's':
                self.add_module('SiLU', sp.SparseSiLU(inplace=True))
            elif char == 'c':
                self.add_module('Conv', sp.SparseConv3d(in_channels, out_channels, kernel_size, stride=1, bias='g' not in order))
            elif char == 'g':
                num_channels = in_channels if i < order.index('c') else out_channels
                if num_channels < num_groups:
                    num_groups = 1

                group_channel = num_channels // num_groups
                group_channel = max(group_channel, 16)
                group_channel = min(group_channel, num_channels)
                num_groups = num_channels // group_channel
                self.add_module('GroupNorm', sp.SparseGroupNorm(num_groups=num_groups, num_channels=num_channels, affine=True))
            else:
                raise NotImplementedError

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.GroupNorm.apply(convert_module_to_f16)  # GroupNorm
        self.Conv.apply(convert_module_to_f16)  # sp_conv3x3


class SparseHead(nn.Sequential):
    def __init__(self, in_channels, out_channels, order, mid_channels=None, num_groups=32,
                 project_num=-1, kernel_size=3,
                 none_linear=None):
        super().__init__()

        if mid_channels is None:
            mid_channels = (in_channels + out_channels) // 2

        self.add_module('conv', ConvBlock(in_channels, mid_channels, order, num_groups, kernel_size=kernel_size))

        # if project_num > 0:
        #     for cur_i in range(project_num):
        #         self.add_module('proj{}'.format(cur_i),
        #                         ConvBlock(mid_channels, mid_channels, order, num_groups))

        self.add_module('Out1x1', fvnn.SparseConv3d(mid_channels, out_channels, 1, bias=True))

        if none_linear is not None:
            if none_linear == 'sigmoid':
                self.add_module('sigmoid', fvnn.Sigmoid())
            elif none_linear == 'tanh':
                self.add_module('tanh', fvnn.Tanh())
            elif none_linear == 'log':
                self.add_module('logRelu', fvnn.ReLU())
                self.add_module('log', fvnn.Log())
            else:
                raise NotImplementedError

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.conv3x3.convert_to_fp16()  # ConvBlock
        self.Out1x1.apply(convert_module_to_f16)  # sp_conv3x3


class SpSparseHead(nn.Sequential):
    def __init__(self, in_channels, out_channels, order, mid_channels=None,
                 num_groups=32, kernel_size=3, none_linear=None):
        super().__init__()

        if mid_channels is None:
            mid_channels = (in_channels + out_channels) // 2

        self.add_module('conv', SpConvBlock(in_channels, mid_channels, order, num_groups, kernel_size=kernel_size))

        # if project_num > 0:
        #     for cur_i in range(project_num):
        #         self.add_module('proj{}'.format(cur_i),
        #                         ConvBlock(mid_channels, mid_channels, order, num_groups))

        self.add_module('Out1x1', sp.SparseConv3d(mid_channels, out_channels, 1, bias=True))

        if none_linear is not None:
            if none_linear == 'sigmoid':
                self.add_module('sigmoid', fvnn.Sigmoid())
            elif none_linear == 'tanh':
                self.add_module('tanh', fvnn.Tanh())
            elif none_linear == 'log':
                self.add_module('logRelu', fvnn.ReLU())
                self.add_module('log', fvnn.Log())
            else:
                raise NotImplementedError

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.conv3x3.convert_to_fp16()  # ConvBlock
        self.Out1x1.apply(convert_module_to_f16)  # sp_conv3x3


class PositionAttention(nn.Module):
    def __init__(self, position_channel, out_channels):
        super().__init__()

        self.pos_embedder = AbsolutePositionEmbedder(position_channel, pe_scale=1.0)
        self.pos_proj = SparseProjNet(position_channel, out_channels)
        self.pos_proj = nn.Sequential(
            nn.Linear(position_channel, out_channels),
            nn.GELU(approximate="tanh"),
            nn.Linear(out_channels, out_channels))
    def forward(self, x):
        pe_feat = self.pos_embedder(x.coords[:, 1:]).to(x.feats.dtype)
        pe_feat = self.pos_proj(pe_feat)
        source_feat = x.feats

        cosine_score = F.cosine_similarity(pe_feat, source_feat, dim=1).unsqueeze(-1)
        source_feat = source_feat + pe_feat * cosine_score
        new_x = sp.SparseTensor(feats=source_feat, coords=x.coords)
        return new_x


class SparseDownResBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 num_groups: int = 32,
                 order: str = 'gcs',  # group_norm -> conv - > SiLU
                 pooling_type: str = 'max',
                 pooling_factor=(2, 2, 2),
                 add_proj: bool = False,
                 weight_type: str = 'bf16'):
        super().__init__()

        print(
            '[SparseDownResBlock] in_channels:{}  out_channels:{} num_groups:{}  order:{} '
            'pooling_type:{} pooling_factor:{} weight_type:{}'.
            format(in_channels, out_channels, num_groups, order, pooling_type, pooling_factor, weight_type))

        # self.conv1 = ConvBlock(in_channels, out_channels, order, num_groups)
        # # print(type(self.conv1.Conv), type(self.conv1.GroupNorm))
        # self.skip_connection = fvnn.SparseConv3d(in_channels, out_channels, 1, 1)

        out_pool_channels = out_channels // 5
        out_shuffle_channels = out_channels - out_pool_channels
        self.pooling_type = pooling_type
        self.down_layer = get_downsample_layer(pooling_type, in_channels=in_channels, out_channels=out_channels,
                                               out_pool_channels=out_pool_channels,
                                               out_shuffle_channels=out_shuffle_channels)

        if weight_type == 'fp16' or weight_type is torch.float16:
            self.convert_to_fp16()

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        # self.conv1.apply(convert_module_to_f16)
        self.skip_connection.apply(convert_module_to_f16)
        self.down_layer.convert_to_fp16()
        if self.pooling_type.lower() == 'conv':
            self.pooling.apply(convert_module_to_f16)
        elif self.pooling_type.lower() == 'down_shuffle':
             self.down_layer.convert_to_fp16()

    def forward(self, input, voxel_len=1.0):

        if self.pooling_type[:2] == "sp":
            sp_tensor = self.down_layer(input)
            return sp_tensor, None, None, None
        else:
            vdb_src_feat = sp_to_vdb(input, voxel_len)
            # vdb_feat = self.conv1(vdb_data)
            # vdb_data = self.skip_connection(vdb_data)
            # vdb_feat = vdb_feat + vdb_data  # residual block
            vdb_feat = self.down_layer(vdb_src_feat)
            sp_tensor = vdb_to_sp(vdb_feat)
            return sp_tensor, vdb_src_feat.grid, vdb_src_feat.voxel_sizes[0], vdb_src_feat.origins[0]


class SparseSimpleUpResBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 upsample_type: str = 'up_shuffle',
                 up_factor=(2, 2, 2),
                 weight_type: str = 'fp16'):
        super().__init__()

        print(
            '[SparseSimpleUpResBlock] in_channels:{}  out_channels:{}'
            'up_factor:{} weight_type:{}'.
            format(in_channels, out_channels, up_factor, weight_type))

        out_pool_channels = out_channels // 5
        out_shuffle_channels = out_channels - out_pool_channels
        self.up_layer = get_upsample_layer(upsample_type, in_channels=out_channels,
                                           out_pool_channels=out_pool_channels,
                                           out_shuffle_channels=out_shuffle_channels)  # fvnn.UpsamplingNearest(up_factor)
        self.up_sample0 = fvnn.UpsamplingNearest(1)

    def forward(self, input, gt_grid):
        vdb_feat = sp_to_vdb(input, 1.0)
        # print('InputVDB:{}, {},  VoxelNum:{}'.format(vdb_data.voxel_sizes, vdb_data.origins, vdb_data.total_voxels))

        vdb_feat = self.up_layer(vdb_feat)
        # print('UpSample2:{}, {},  VoxelNum:{}'.format(vdb_feat.voxel_sizes, vdb_feat.origins, vdb_feat.total_voxels))

        struct_decision = batch_vdb_ijk_to_idx(vdb_feat.grid, gt_grid) > -1
        vdb_feat = self.up_sample0(vdb_feat, struct_decision)
        # print('UpSample1:{}, {},  VoxelNum:{}'.format(vdb_feat.voxel_sizes, vdb_feat.origins, vdb_feat.total_voxels))
        sp_tensor = vdb_to_sp(vdb_feat)
        return sp_tensor, None, None, None


class SparseUpResBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 num_groups: int = 4,
                 order: str = 'gcs',  # group_norm -> conv - > SiLU
                 upsample_type: str = 'nearest',
                 up_factor=(2, 2, 2),
                 add_struct_attn=True,
                 weight_type: str = 'bf16'):
        super().__init__()

        print(
            '[SparseUpResBlock] in_channels:{}  out_channels:{} num_groups:{}  order:{} '
            'up_factor:{} weight_type:{}  add_struct_attn:{}'.
            format(in_channels, out_channels, num_groups, order, up_factor, weight_type, add_struct_attn))

        self.conv1 = ConvBlock(in_channels, out_channels, order, num_groups)
        self.skip_connection = fvnn.SparseConv3d(in_channels, out_channels, 1, 1)

        out_pool_channels = out_channels // 5
        out_shuffle_channels = out_channels - out_pool_channels
        self.up_layer = get_upsample_layer(upsample_type, in_channels=out_channels,
                                           out_pool_channels=out_pool_channels,
                                           out_shuffle_channels=out_shuffle_channels)  # fvnn.UpsamplingNearest(up_factor)
        self.up_sample0 = fvnn.UpsamplingNearest(1)
        self.add_struct_attn = add_struct_attn

        window_size = 6
        attn_mode = 'swin'
        struct_block_num = 2
        struct_channel = 32
        struct_group = 4

        if self.add_struct_attn:
            self.conv_struct_proj = ConvBlock(out_channels, struct_channel, order, struct_group, kernel_size=1)
            self.struct_attn_block = nn.ModuleList()
            for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in upsample_block_attn_config(
                    struct_block_num, attn_mode, window_size):
                cur_block = SparseTransformerBlock(
                    struct_channel,
                    num_heads=4,
                    mlp_ratio=4,
                    attn_mode=attn_mode,
                    window_size=window_size,
                    shift_sequence=shift_sequence,
                    shift_window=shift_window,
                    serialize_mode=serialize_mode,
                    use_checkpoint=False,
                    use_rope=False,
                    qk_rms_norm=False,
                )
                self.struct_attn_block.append(cur_block)
        else:
            self.struct_attn_block = None
            struct_channel = out_channels

        self.struct_head = SparseHead(struct_channel, 2, order=order, num_groups=struct_group)

        self.min_activate_scale = 0.5
        self.max_activate_scale = 1.3
        self.volume_rate_range_dict = {0: [1.0, 9.5], 1: [2.5, 25.0]}
        if weight_type == 'fp16' or weight_type is torch.float16:
            self.convert_to_fp16()

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.conv1.convert_to_fp16()  # ConvBlock
        self.skip_connection.apply(convert_module_to_f16)  # sp_conv
        self.struct_head.convert_to_fp16()  # Head
        if self.conv_struct_proj is not None:
            self.conv_struct_proj.convert_to_fp16()  # ConvBlock

    def struct_to_mask(self, struct_pred: fvnn.VDBTensor):
        # 0 is exist, 1 is non-exist
        # temp_data = torch.randn(struct_pred.data.jdata.shape).to(struct_pred.data.jdata)
        # mask = temp_data[:, 0] > temp_data[:, 1]
        mask = struct_pred.data.jdata[:, 0] > struct_pred.data.jdata[:, 1]
        return struct_pred.grid.jagged_like(mask)

    def forward(self, input, input_level_voxel_len, up_level_idx=None, gt_grid_dict=None):
        vdb_data = sp_to_vdb(input, input_level_voxel_len, dtype=self.conv1.Conv.weight.dtype)
        # print('InputVDB:{}, {},  VoxelNum:{}'.format(vdb_data.voxel_sizes, vdb_data.origins, vdb_data.total_voxels))

        vdb_feat = self.conv1(vdb_data)
        vdb_data = self.skip_connection(vdb_data)
        vdb_feat = vdb_feat + vdb_data  # residual block

        vdb_feat = self.up_layer(vdb_feat)
        # print('UpSample2:{}, {},  VoxelNum:{}'.format(vdb_feat.voxel_sizes, vdb_feat.origins, vdb_feat.total_voxels))

        if self.struct_attn_block is not None:
            vdb_struct_feat = self.conv_struct_proj(vdb_feat)
            sp_struct_feat = vdb_to_sp(vdb_struct_feat)
            for cur_block in self.struct_attn_block:
                sp_struct_feat = cur_block(sp_struct_feat)

            vdb_struct_feat = sp_to_vdb(sp_struct_feat, voxel_len=vdb_struct_feat.grid.voxel_sizes[0][0],
                                        dtype=self.struct_head.Out1x1.weight.dtype)
        else:
            vdb_struct_feat = vdb_feat

        # print(vdb_struct_feat.data.jdata.dtype, self.struct_head.conv3x3.weights.dtype)
        vdb_struct_feat = self.struct_head(vdb_struct_feat)
        struct_decision = self.struct_to_mask(vdb_struct_feat)

        v_num = struct_decision.jdata.shape[0]
        src_act_num = struct_decision.jdata.sum()
        
        if self.training and gt_grid_dict is not None:
            if gt_grid_dict is not None:
                cur_grid_key = 'vdb_struct_grid_{}'.format(up_level_idx)
                gt_num = gt_grid_dict[cur_grid_key].total_voxels
                activate_scale = 1.0 * src_act_num / gt_num
                if activate_scale < self.min_activate_scale or activate_scale > self.max_activate_scale:
                    invalid_mask = gt_grid_dict[cur_grid_key].ijk_to_index(
                        vdb_struct_feat.grid.ijk).jdata == -1  # which pred_idxs are in gt_idxs
                    struct_decision.jdata[:] = True
                    struct_decision.jdata[invalid_mask] = False
                    print(
                        'Warning:up_level_idx:{} input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                            up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(),
                            gt_num))
                if struct_decision.jdata.sum() < 500:
                    sample_num = gt_num
                    score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                    sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                    struct_decision.jdata[:] = False
                    struct_decision.jdata[sort_idxs] = True
                    print(
                        'Warning2:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                            up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(),
                            gt_num))

            else:
                sample_num = int(v_num / 6)
                score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                struct_decision.jdata[:] = False
                struct_decision.jdata[sort_idxs] = True
                gt_num = 0
                print(
                    'Warning3:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                        up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(), gt_num))
        else:
            if src_act_num < 100:
                sample_num = int(v_num / 10)
                score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                struct_decision.jdata[:] = False
                struct_decision.jdata[sort_idxs] = True
                print(
                    'Warning4:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}'.format(
                        up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum()))

        vdb_feat = self.up_sample0(vdb_feat, struct_decision)
        # print('UpSample1:{}, {},  VoxelNum:{}'.format(vdb_feat.voxel_sizes, vdb_feat.origins, vdb_feat.total_voxels))
        sp_tensor = vdb_to_sp(vdb_feat)
        return sp_tensor, vdb_struct_feat, vdb_feat.voxel_sizes[0], vdb_feat.origins[0]


class DenseSparseUpResBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 add_position_channels: int = -1,
                 num_groups: int = 16,
                 order: str = 'gcs',  # group_norm -> conv - > SiLU
                 upsample_type: str = 'nearest',
                 up_factor=(2, 2, 2),
                 struct_channel=64,
                 struct_window_size=6,
                 struct_block_num=2,
                 max_sample_voxel_num=2e6,
                 min_sample_voxel_num=50,
                 weight_type: str = 'bf16'):
        super().__init__()

        print(
            '[DenseSparseUpResBlock] in_channels:{}  out_channels:{} num_groups:{}  order:{} '
            'up_factor:{} weight_type:{}'.
            format(in_channels, out_channels, num_groups, order, up_factor, weight_type))

        self.up_proj = ConvBlock(in_channels, out_channels, order, num_groups, kernel_size=3)
        self.skip_connection = fvnn.SparseConv3d(in_channels, out_channels, 1, 1)

        out_pool_channels = out_channels // 4
        out_shuffle_channels = out_channels - out_pool_channels
        self.up_layer = get_upsample_layer(upsample_type, in_channels=out_channels,
                                           out_pool_channels=out_pool_channels,
                                           out_shuffle_channels=out_shuffle_channels)  # fvnn.UpsamplingNearest(up_factor)
        self.up_sample0 = fvnn.UpsamplingNearest(1)

        self.add_position_channels = add_position_channels
        if self.add_position_channels > 0:
            self.pos_attn = PositionAttention(self.add_position_channels, out_channels)
        else:
            self.pos_attn = None

        attn_mode = 'swin'
        self.conv_struct_proj = SparseProjNet(out_channels, struct_channel)
        self.struct_attn_block = nn.ModuleList()
        for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in upsample_block_attn_config(
                struct_block_num, attn_mode, struct_window_size):
            cur_block = SparseTransformerBlock(
                struct_channel,
                num_heads=4,
                mlp_ratio=4,
                attn_mode=attn_mode,
                window_size=window_size,
                shift_sequence=shift_sequence,
                shift_window=shift_window,
                serialize_mode=serialize_mode,
                use_checkpoint=False,
                use_rope=False,
                qk_rms_norm=False,
            )
            self.struct_attn_block.append(cur_block)

        self.struct_head = SparseHead(struct_channel, 2, order=order, kernel_size=1, num_groups=4)

        self.max_sample_voxel_num = int(max_sample_voxel_num)
        self.min_sample_voxel_num = min_sample_voxel_num
        self.min_activate_scale = 0.5
        self.max_activate_scale = 1.3
        self.volume_rate_range_dict = {0: [1.0, 9.5], 1: [2.5, 25.0]}
        if weight_type == 'fp16' or weight_type is torch.float16:
            self.convert_to_fp16()

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.struct_head.convert_to_fp16()  # Head
        if self.conv_struct_proj is not None:
            self.conv_struct_proj.convert_to_fp16()  # ConvBlock

    def struct_to_mask(self, struct_pred: fvnn.VDBTensor):
        # 0 is exist, 1 is non-exist
        # temp_data = torch.randn(struct_pred.data.jdata.shape).to(struct_pred.data.jdata)
        # mask = temp_data[:, 0] > temp_data[:, 1]
        mask = struct_pred.data.jdata[:, 0] > struct_pred.data.jdata[:, 1]
        return struct_pred.grid.jagged_like(mask)

    def dense_up(self, input, input_level_voxel_len):
        vdb_data = sp_to_vdb(input, input_level_voxel_len, dtype=self.up_proj.Conv.weight.dtype)
        # print('InputVDB:{}, {},  VoxelNum:{} Channels:{}'.format(vdb_data.voxel_sizes, vdb_data.origins, vdb_data.total_voxels, vdb_data.data.jdata.shape))

        vdb_feat = self.up_proj(vdb_data)
        vdb_data = self.skip_connection(vdb_data)
        vdb_data = vdb_feat + vdb_data  # residual block

        # vdb_data = self.up_proj(vdb_data)
        vdb_data = self.up_layer(vdb_data)
        sp_tensor = vdb_to_sp(vdb_data)

        if self.pos_attn is not None:
            sp_tensor = self.pos_attn(sp_tensor)
        return sp_tensor

    def dense_filter(self, input, input_level_voxel_len, up_level_idx=None, gt_grid_dict=None):

        sp_struct_feat = self.conv_struct_proj(input)
        for cur_idx, cur_block in enumerate(self.struct_attn_block):
            sp_struct_feat = cur_block(sp_struct_feat)

        vdb_struct_feat = sp_to_vdb(sp_struct_feat, voxel_len=input_level_voxel_len/2,
                                    dtype=self.struct_head.Out1x1.weight.dtype)

        # print(vdb_struct_feat.data.jdata.dtype, self.struct_head.conv3x3.weights.dtype)
        vdb_struct_feat = self.struct_head(vdb_struct_feat)
        struct_decision = self.struct_to_mask(vdb_struct_feat)

        v_num = struct_decision.jdata.shape[0]
        src_act_num = struct_decision.jdata.sum()

        if self.training and gt_grid_dict is not None:
            if gt_grid_dict is not None:
                cur_grid_key = 'vdb_struct_grid_{}'.format(up_level_idx)
                gt_num = gt_grid_dict[cur_grid_key].total_voxels
                activate_scale = 1.0 * src_act_num / gt_num
                if activate_scale < self.min_activate_scale or activate_scale > self.max_activate_scale:
                    invalid_mask = gt_grid_dict[cur_grid_key].ijk_to_index(
                        vdb_struct_feat.grid.ijk).jdata == -1  # which pred_idxs are in gt_idxs
                    struct_decision.jdata[:] = True
                    struct_decision.jdata[invalid_mask] = False
                    print(
                        'Warning:up_level_idx:{} input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                            up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(),
                            gt_num))
                if struct_decision.jdata.sum() < 500:
                    sample_num = gt_num
                    score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                    sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                    struct_decision.jdata[:] = False
                    struct_decision.jdata[sort_idxs] = True
                    print(
                        'Warning2:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                            up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(),
                            gt_num))

            else:
                sample_num = int(v_num / 6)
                score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                struct_decision.jdata[:] = False
                struct_decision.jdata[sort_idxs] = True
                gt_num = 0
                print(
                    'Warning3:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                        up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(), gt_num))
        else:
            if src_act_num > self.max_sample_voxel_num:
                print('[dense_filter]Warning4: employ max sampling, As Activate num:{}  is larger than max activate num:{}'.format(src_act_num, self.max_sample_voxel_num))
                score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:self.max_sample_voxel_num]
                struct_decision.jdata[:] = False
                struct_decision.jdata[sort_idxs] = True
                print(
                    'Warning4:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}'.format(
                        up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum()))
            if src_act_num < 100:
                print('[dense_filter]Warning5: employ min sampling, As Activate num:{}  is smaller than min activate num:{}'.format(src_act_num, self.min_sample_voxel_num))
                sample_num = max(int(1), int(v_num / 10))
                score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                struct_decision.jdata[:] = False
                struct_decision.jdata[sort_idxs] = True
                print(
                    'Warning5:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}'.format(
                        up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum()))

        vdb_feat = sp_to_vdb(input, input_level_voxel_len, dtype=self.up_proj.Conv.weight.dtype)
        vdb_feat = self.up_sample0(vdb_feat, struct_decision)
        # print('UpSample1:{}, {},  VoxelNum:{}'.format(vdb_feat.voxel_sizes, vdb_feat.origins, vdb_feat.total_voxels))
        sp_tensor = vdb_to_sp(vdb_feat)
        return sp_tensor, vdb_struct_feat, vdb_feat.voxel_sizes[0], vdb_feat.origins[0]

    def forward(self):
        raise NotImplementedError


class SpDenseSparseUpResBlock(nn.Module):
    def __init__(self,
                 in_channels: int,
                 out_channels: int,
                 add_position_channels: int = -1,
                 num_groups: int = 16,
                 order: str = 'gcs',  # group_norm -> conv - > SiLU
                 upsample_type: str = 'sp_up_shuffle',
                 up_factor=(2, 2, 2),
                 struct_channel=64,
                 struct_window_size=6,
                 struct_block_num=2,
                 weight_type: str = 'bf16'):
        super().__init__()

        print(
            '[SpDenseSparseUpResBlock] in_channels:{}  out_channels:{} num_groups:{}  order:{} '
            'up_factor:{} weight_type:{}'.
            format(in_channels, out_channels, num_groups, order, up_factor, weight_type))

        self.up_proj = SpConvBlock(in_channels, out_channels, order, num_groups, kernel_size=3)
        self.skip_connection = sp.SparseConv3d(in_channels, out_channels, 1, 1)

        out_pool_channels = out_channels // 4
        out_shuffle_channels = out_channels - out_pool_channels
        self.up_layer = get_upsample_layer(upsample_type, in_channels=out_channels,
                                           out_pool_channels=out_pool_channels,
                                           out_shuffle_channels=out_shuffle_channels)  # fvnn.UpsamplingNearest(up_factor)

        self.add_position_channels = add_position_channels
        if self.add_position_channels > 0:
            self.pos_attn = PositionAttention(self.add_position_channels, out_channels)
        else:
            self.pos_attn = None

        attn_mode = 'swin'
        self.conv_struct_proj = SparseProjNet(out_channels, struct_channel)
        self.struct_attn_block = nn.ModuleList()
        for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in upsample_block_attn_config(
                struct_block_num, attn_mode, struct_window_size):
            cur_block = SparseTransformerBlock(
                struct_channel,
                num_heads=4,
                mlp_ratio=4,
                attn_mode=attn_mode,
                window_size=window_size,
                shift_sequence=shift_sequence,
                shift_window=shift_window,
                serialize_mode=serialize_mode,
                use_checkpoint=False,
                use_rope=False,
                qk_rms_norm=False,
            )
            self.struct_attn_block.append(cur_block)

        self.struct_head = SpSparseHead(struct_channel, 2, order=order, kernel_size=1, num_groups=4)

        self.min_activate_scale = 0.5
        self.max_activate_scale = 1.3
        self.volume_rate_range_dict = {0: [1.0, 9.5], 1: [2.5, 25.0]}
        if weight_type == 'fp16' or weight_type is torch.float16:
            self.convert_to_fp16()

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.struct_head.convert_to_fp16()  # Head
        if self.conv_struct_proj is not None:
            self.conv_struct_proj.convert_to_fp16()  # ConvBlock

    def struct_to_mask(self, struct_pred: sp.SparseTensor):
        # 0 is exist, 1 is non-exist
        # temp_data = torch.randn(struct_pred.data.jdata.shape).to(struct_pred.data.jdata)
        # mask = temp_data[:, 0] > temp_data[:, 1]
        mask = struct_pred.feats[:, 0] > struct_pred.feats[:, 1]
        return mask

    def dense_up(self, input_sp_tensor, input_level_voxel_len=None):
        # print('InputVDB:{}, {},  VoxelNum:{} Channels:{}'.format(vdb_data.voxel_sizes, vdb_data.origins, vdb_data.total_voxels, vdb_data.data.jdata.shape))

        conv_feat = self.up_proj(input_sp_tensor)
        sp_tensor = self.skip_connection(input_sp_tensor)
        sp_tensor = conv_feat + sp_tensor  # residual block
        sp_tensor = self.up_layer(sp_tensor)
        if self.pos_attn is not None:
            sp_tensor = self.pos_attn(sp_tensor)
        return sp_tensor

    def dense_filter(self, input_sp_tensor, input_level_voxel_len, up_level_idx=None, gt_grid_dict=None):

        sp_struct_feat = self.conv_struct_proj(input_sp_tensor)
        for cur_block in self.struct_attn_block:
            sp_struct_feat = cur_block(sp_struct_feat)

        head_feat = self.struct_head(sp_struct_feat)
        struct_decision_mask = self.struct_to_mask(head_feat)

        v_num = struct_decision_mask.shape[0]
        src_act_num = struct_decision_mask.sum()

        if self.training and gt_grid_dict is not None:
            if gt_grid_dict is not None:
                cur_sptensor_key = 'sptensor_level_{}'.format(up_level_idx)
                gt_num = gt_grid_dict[cur_sptensor_key].coords.shape[0]
                activate_scale = 1.0 * src_act_num / gt_num
                if activate_scale < self.min_activate_scale or activate_scale > self.max_activate_scale:
                    mapping_list = build_ijk_index_mapping(gt_grid_dict[cur_sptensor_key])
                    match_idxs = get_matching_idxs(mapping_list, input_sp_tensor)
                    invalid_mask = match_idxs == -1
                    struct_decision_mask[:] = True
                    struct_decision_mask[invalid_mask] = False
                    print(
                        'Warning:up_level_idx:{} input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                            up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision_mask.sum(),
                            gt_num))
                if struct_decision_mask.sum() < 500:
                    sample_num = gt_num
                    score = torch.softmax(vdb_struct_feat.feats, dim=-1, dtype=torch.float32)[:, 0]
                    sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                    struct_decision_mask[:] = False
                    struct_decision_mask[sort_idxs] = True
                    print(
                        'Warning2:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                            up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision_mask.sum(),
                            gt_num))

            else:
                sample_num = int(v_num / 6)
                score = torch.softmax(head_feat.feats, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                struct_decision_mask[:] = False
                struct_decision_mask[sort_idxs] = True
                gt_num = 0
                print(
                    'Warning3:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                        up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision_mask.sum(), gt_num))
        else:
            if src_act_num < 100:
                sample_num = int(v_num / 10)
                score = torch.softmax(vdb_struct_feat.feats, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                struct_decision_mask[:] = False
                struct_decision_mask[sort_idxs] = True
                print(
                    'Warning4:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}'.format(
                        up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision_mask.sum()))

        new_coords = input_sp_tensor.coords[struct_decision_mask, :]
        new_feats = input_sp_tensor.feats[struct_decision_mask, :]

        sp_tensor = sp.SparseTensor(feats=new_feats, coords=new_coords, shape=input_sp_tensor.shape)
        return sp_tensor, vdb_struct_feat, sp_tensor.shape, vdb_struct_feat.shape

    def forward(self):
        raise NotImplementedError


class SparseDualUpResBlock(nn.Module):
    def __init__(self,
                 in_struct_channels: int,
                 out_struct_channels: int,
                 in_tex_channels: int,
                 out_tex_channels: int,
                 num_struct_groups: int = 4,
                 num_tex_groups: int = 32,
                 order: str = 'gcs',  # group_norm -> conv - > SiLU
                 upsample_type: str = 'nearest',
                 up_factor=(2, 2, 2),
                 add_struct_attn=True,
                 struct_sample_iter=50000,
                 weight_type: str = 'fp16'):
        super().__init__()

        self.up_layer = get_upsample_layer(upsample_type)  # fvnn.UpsamplingNearest(up_factor)
        self.up_sample0 = fvnn.UpsamplingNearest(1)
        self.add_struct_attn = add_struct_attn

        print(
            '[SparseDualUpStructResBlock] in_struct_channels:{}  out_struct_channels:{} num_struct_groups:{}  order:{} '
            'up_factor:{} weight_type:{}  add_struct_attn:{}'.
            format(in_struct_channels, out_struct_channels, num_struct_groups, order, up_factor, weight_type,
                   add_struct_attn))

        print(
            '[SparseDualUpTexResBlock] in_tex_channels:{}  out_tex_channels:{} num_tex_groups:{}'.
            format(in_tex_channels, out_tex_channels, num_tex_groups))

        self.conv1 = ConvBlock(in_struct_channels, out_struct_channels, order, num_struct_groups)
        self.skip_connection = fvnn.SparseConv3d(in_struct_channels, out_struct_channels, 1, 1)

        self.tex_conv1 = ConvBlock(in_tex_channels, out_tex_channels, order, num_tex_groups)
        self.tex_skip_connection = fvnn.SparseConv3d(in_tex_channels, out_tex_channels, 1, 1)

        window_size = 7
        attn_mode = 'swin'
        struct_block_num = 2
        struct_channel = 32
        if self.add_struct_attn:
            self.conv_struct_proj = ConvBlock(out_struct_channels, struct_channel, order, num_struct_groups,
                                              kernel_size=1)
            self.struct_attn_block = nn.ModuleList()
            for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in upsample_block_attn_config(
                    struct_block_num, attn_mode, window_size):
                cur_block = SparseTransformerBlock(
                    struct_channel,
                    num_heads=4,
                    mlp_ratio=4,
                    attn_mode=attn_mode,
                    window_size=window_size,
                    shift_sequence=shift_sequence,
                    shift_window=shift_window,
                    serialize_mode=serialize_mode,
                    use_checkpoint=False,
                    use_rope=False,
                    qk_rms_norm=False,
                )
                self.struct_attn_block.append(cur_block)
        else:
            self.struct_attn_block = None
            struct_channel = out_struct_channels

        self.struct_head = SparseHead(struct_channel, 2, order=order, num_groups=num_struct_groups)
        self.struct_sample_iter = struct_sample_iter
        self.training_iter = 0
        self.min_activate_scale = 0.5
        self.max_activate_scale = 1.3
        self.volume_rate_range_dict = {0: [1.0, 9.5], 1: [2.5, 25.0]}
        if weight_type == 'fp16' or weight_type is torch.float16:
            self.convert_to_fp16()

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.conv1.convert_to_fp16()  # ConvBlock
        self.skip_connection.apply(convert_module_to_f16)  # sp_conv
        self.struct_head.convert_to_fp16()  # Head

        self.tex_conv1.convert_to_fp16()  # ConvBlock
        self.tex_skip_connection.apply(convert_module_to_f16)  # sp_conv
        if self.conv_struct_proj is not None:
            self.conv_struct_proj.convert_to_fp16()  # ConvBlock

    def struct_to_mask(self, struct_pred: fvnn.VDBTensor):
        # 0 is exist, 1 is non-exist
        # temp_data = torch.randn(struct_pred.data.jdata.shape).to(struct_pred.data.jdata)
        # mask = temp_data[:, 0] > temp_data[:, 1]
        mask = struct_pred.data.jdata[:, 0] > struct_pred.data.jdata[:, 1]
        return struct_pred.grid.jagged_like(mask)

    def up_pixelshuffle(self, input_src_vdb_tensor, input_nearestup_vdb_tensor):
        src_ijk = input_src_vdb_tensor.grid.ijk.jdata
        src_feat = input_src_vdb_tensor.data.jdata
        n, c = src_feat.shape
        n_up = input_nearestup_vdb_tensor.grid.ijk.jdata.shape[0]

        src_ijk = src_ijk.unsqueeze(1).repeat(1, 8, 1)
        up_feat = src_feat.view(n, 8, -1)
        # print('src_ijk:{}'.format(src_ijk))
        if self.pixelshuffle_offsets.device != src_feat.device:
            self.pixelshuffle_offsets = self.pixelshuffle_offsets.to(src_feat.device)

        up_ijk = src_ijk * 2 + self.pixelshuffle_offsets
        up_ijk = up_ijk.view(-1, 3)
        up_feat = up_feat.view(-1, c // 8)

        near_to_up_idx = input_nearestup_vdb_tensor.grid.ijk_to_index(up_ijk).jdata

        up_to_near_map = near_to_up_idx.clone().detach()
        up_to_near_map[near_to_up_idx] = torch.arange(n_up).to(up_to_near_map)

        up_to_near_idxs = up_ijk[up_to_near_map]
        nearest_ijk = input_nearestup_vdb_tensor.grid.ijk.jdata
        # print('IJK diff:{}'.format(torch.sum(torch.abs(up_to_near_idxs - nearest_ijk))))

        up_to_near_feat = up_feat[up_to_near_map]
        input_nearestup_vdb_tensor.data.jdata = torch.cat([input_nearestup_vdb_tensor.data.jdata, up_to_near_feat], dim=-1)

    def update_struct_decision(self, struct_decision, vdb_struct_feat, up_level_idx=None, gt_grid_dict=None,
                               input_level_voxel_len=None):
        v_num = struct_decision.jdata.shape[0]
        src_act_num = struct_decision.jdata.sum()
        if self.training and gt_grid_dict is not None:
            if gt_grid_dict is not None:
                cur_grid_key = 'vdb_struct_grid_{}'.format(up_level_idx)
                gt_num = gt_grid_dict[cur_grid_key].total_voxels
                activate_scale = 1.0 * src_act_num / gt_num
                if activate_scale < self.min_activate_scale or activate_scale > self.max_activate_scale:
                    invalid_mask = gt_grid_dict[cur_grid_key].ijk_to_index(
                        vdb_struct_feat.grid.ijk).jdata == -1  # which pred_idxs are in gt_idxs
                    struct_decision.jdata[:] = True
                    struct_decision.jdata[invalid_mask] = False
                    # print('Warning:up_level_idx:{} input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                    # up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(), gt_num))
                if struct_decision.jdata.sum() < 500:
                    sample_num = gt_num
                    score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                    sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                    struct_decision.jdata[:] = False
                    struct_decision.jdata[sort_idxs] = True
                    # print('Warning2:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                    #     up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(), gt_num))

            else:
                sample_num = int(v_num / 6)
                score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                struct_decision.jdata[:] = False
                struct_decision.jdata[sort_idxs] = True
                gt_num = 0
                # print('Warning3:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                #     up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(), gt_num))
        else:
            if src_act_num < 100:
                sample_num = int(v_num / 10)
                score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                struct_decision.jdata[:] = False
                struct_decision.jdata[sort_idxs] = True
                # print('Warning4:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}'.format(
                #     up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum()))
        return struct_decision

    def update_struct_decision2(self, struct_decision, input_vdb_struct_feat, up_level_idx=None, gt_grid_dict=None,
                                input_level_voxel_len=None):
        # both struct_decision and input_vdb_struct_feat are upsampled dense voxels
        # gt_grid_dict is a subset of struct_decision
        v_num = struct_decision.jdata.shape[0]
        src_act_num = struct_decision.jdata.sum()
        if gt_grid_dict is not None:
            cur_grid_key = 'vdb_struct_grid_{}'.format(up_level_idx)
            gt_num = gt_grid_dict[cur_grid_key].total_voxels
            if self.training_iter < self.struct_sample_iter:  # use gt sample
                invalid_mask = gt_grid_dict[cur_grid_key].ijk_to_index(
                    input_vdb_struct_feat.grid.ijk).jdata == -1  # which pred_idxs are in gt_idxs
                struct_decision.jdata[:] = True
                struct_decision.jdata[invalid_mask] = False
                # print(
                #     '[update_struct_decision1]:up_level_idx:{} voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{} input_voxel_len:{}'.format(
                #         up_level_idx, v_num, src_act_num, struct_decision.jdata.sum(), gt_num, input_level_voxel_len))
            if struct_decision.jdata.sum() < 500:
                sample_num = gt_num
                score = torch.softmax(input_vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                struct_decision.jdata[:] = False
                struct_decision.jdata[sort_idxs] = True
                print(
                    '[update_struct_decision2]:up_level_idx:{} voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{} input_voxel_len:{}'.format(
                        up_level_idx, v_num, src_act_num, struct_decision.jdata.sum(), gt_num, input_level_voxel_len))

            self.training_iter += 1
        else:
            sample_num = int(v_num / 6)
            score = torch.softmax(input_vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
            sort_idxs = torch.argsort(score, descending=True)[:sample_num]
            struct_decision.jdata[:] = False
            struct_decision.jdata[sort_idxs] = True
            gt_num = 0
            print(
                '[update_struct_decision3]:up_level_idx:{} voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{} input_voxel_len:{}'.format(
                    up_level_idx, v_num, src_act_num, struct_decision.jdata.sum(), gt_num, input_level_voxel_len))
        return struct_decision

    def forward_struct(self, input, input_level_voxel_len, up_level_idx=None, gt_grid_dict=None):
        vdb_data = sp_to_vdb(input, input_level_voxel_len, dtype=self.conv1.Conv.weight.dtype)
        # print('[forward_struct]InputVDB:{}, {},  VoxelNum:{}'.format(vdb_data.voxel_sizes, vdb_data.origins, vdb_data.total_voxels))

        vdb_feat = self.conv1(vdb_data)
        vdb_data = self.skip_connection(vdb_data)
        vdb_feat = vdb_feat + vdb_data  # residual block

        next_vdb_struct_feat = self.up_layer(vdb_feat)
        # print('[forward_struct]UpSample2:{}, {},  VoxelNum:{}'.format(next_vdb_struct_feat.voxel_sizes, next_vdb_struct_feat.origins, next_vdb_struct_feat.total_voxels))

        vdb_struct_feat = next_vdb_struct_feat
        if self.struct_attn_block is not None:
            vdb_struct_feat = self.conv_struct_proj(vdb_struct_feat)
            sp_struct_feat = vdb_to_sp(vdb_struct_feat)
            for cur_block in self.struct_attn_block:
                sp_struct_feat = cur_block(sp_struct_feat)

            vdb_struct_feat = sp_to_vdb(sp_struct_feat, voxel_len=vdb_struct_feat.grid.voxel_sizes[0][0],
                                        dtype=self.struct_head.Out1x1.weight.dtype)

        # print(vdb_struct_feat.data.jdata.dtype, self.struct_head.conv3x3.weights.dtype)
        vdb_struct_feat = self.struct_head(vdb_struct_feat)
        struct_decision = self.struct_to_mask(vdb_struct_feat)

        struct_decision = self.update_struct_decision(struct_decision, vdb_struct_feat, gt_grid_dict=gt_grid_dict,
                                                      up_level_idx=up_level_idx,
                                                      input_level_voxel_len=input_level_voxel_len)

        next_vdb_struct_feat = self.up_sample0(next_vdb_struct_feat, struct_decision)
        next_struct_feat = vdb_to_sp(next_vdb_struct_feat)
        return next_struct_feat, vdb_struct_feat, struct_decision

    def forward_tex(self, input_tex_feat, input_struct_decision, input_level_voxel_len):
        vdb_tex_feat = sp_to_vdb(input_tex_feat, input_level_voxel_len, dtype=self.tex_conv1.Conv.weight.dtype)

        vdb_feat = self.tex_conv1(vdb_tex_feat)
        vdb_tex_feat = self.tex_skip_connection(vdb_tex_feat)
        vdb_tex_feat = vdb_feat + vdb_tex_feat  # residual block

        next_vdb_tex_feat = self.up_layer(vdb_tex_feat)
        self.up_pixelshuffle(vdb_tex_feat, next_vdb_tex_feat)

        next_vdb_tex_feat = self.up_sample0(next_vdb_tex_feat, input_struct_decision)
        # print('[forward_tex]UpSample1:{}, {},  VoxelNum:{}'.format(vdb_tex_feat.voxel_sizes, vdb_tex_feat.origins, vdb_tex_feat.total_voxels))
        sp_tensor = vdb_to_sp(next_vdb_tex_feat)
        return sp_tensor, next_vdb_tex_feat.voxel_sizes[0], next_vdb_tex_feat.origins[0]

    def forward(self, input, input_level_voxel_len, up_level_idx=None, gt_grid_dict=None):
        vdb_data = sp_to_vdb(input, input_level_voxel_len, dtype=self.conv1.Conv.weight.dtype)
        # print('InputVDB:{}, {},  VoxelNum:{}'.format(vdb_data.voxel_sizes, vdb_data.origins, vdb_data.total_voxels))

        vdb_feat = self.conv1(vdb_data)
        vdb_data = self.skip_connection(vdb_data)
        vdb_feat = vdb_feat + vdb_data  # residual block

        vdb_feat = self.up_layer(vdb_feat)
        # print('UpSample2:{}, {},  VoxelNum:{}'.format(vdb_feat.voxel_sizes, vdb_feat.origins, vdb_feat.total_voxels))

        if self.struct_attn_block is not None:
            vdb_struct_feat = self.conv_struct_proj(vdb_feat)
            sp_struct_feat = vdb_to_sp(vdb_struct_feat)
            for cur_block in self.struct_attn_block:
                sp_struct_feat = cur_block(sp_struct_feat)

            vdb_struct_feat = sp_to_vdb(sp_struct_feat, voxel_len=vdb_struct_feat.grid.voxel_sizes[0][0],
                                        dtype=self.struct_head.Out1x1.weight.dtype)
        else:
            vdb_struct_feat = vdb_feat

        # print(vdb_struct_feat.data.jdata.dtype, self.struct_head.conv3x3.weights.dtype)
        vdb_struct_feat = self.struct_head(vdb_struct_feat)
        struct_decision = self.struct_to_mask(vdb_struct_feat)

        v_num = struct_decision.jdata.shape[0]
        src_act_num = struct_decision.jdata.sum()
        if self.training and gt_grid_dict is not None:
            if gt_grid_dict is not None:
                cur_grid_key = 'vdb_struct_grid_{}'.format(up_level_idx)
                gt_num = gt_grid_dict[cur_grid_key].total_voxels
                activate_scale = 1.0 * src_act_num / gt_num
                if activate_scale < self.min_activate_scale or activate_scale > self.max_activate_scale:
                    invalid_mask = gt_grid_dict[cur_grid_key].ijk_to_index(
                        vdb_struct_feat.grid.ijk).jdata == -1  # which pred_idxs are in gt_idxs
                    struct_decision.jdata[:] = True
                    struct_decision.jdata[invalid_mask] = False
                    print(
                        'Warning:up_level_idx:{} input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                            up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(),
                            gt_num))
                if struct_decision.jdata.sum() < 500:
                    sample_num = gt_num
                    score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                    sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                    struct_decision.jdata[:] = False
                    struct_decision.jdata[sort_idxs] = True
                    print(
                        'Warning2:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                            up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(),
                            gt_num))

            else:
                sample_num = int(v_num / 6)
                score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                struct_decision.jdata[:] = False
                struct_decision.jdata[sort_idxs] = True
                gt_num = 0
                print(
                    'Warning3:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}  gt num:{}'.format(
                        up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum(), gt_num))
        else:
            if src_act_num < 100:
                sample_num = int(v_num / 10)
                score = torch.softmax(vdb_struct_feat.data.jdata, dim=-1, dtype=torch.float32)[:, 0]
                sort_idxs = torch.argsort(score, descending=True)[:sample_num]
                struct_decision.jdata[:] = False
                struct_decision.jdata[sort_idxs] = True
                print(
                    'Warning4:up_level_idx:{}  input_voxel_len:{}   voxel num:{}  src act-num:{}   sample act-num:{}'.format(
                        up_level_idx, input_level_voxel_len, v_num, src_act_num, struct_decision.jdata.sum()))

        vdb_feat = self.up_sample0(vdb_feat, struct_decision)
        # print('UpSample1:{}, {},  VoxelNum:{}'.format(vdb_feat.voxel_sizes, vdb_feat.origins, vdb_feat.total_voxels))
        sp_tensor = vdb_to_sp(vdb_feat)
        return sp_tensor, vdb_struct_feat, vdb_feat.voxel_sizes[0], vdb_feat.origins[0]


if __name__ == '__main__':
    from spconv.pytorch.utils import PointToVoxel, gather_features_by_pc_voxel_id

    in_channels = 16
    voxel_len = 1.0
    device = torch.device("cuda:0")
    data_type = torch.float16

    gen = PointToVoxel(vsize_xyz=[voxel_len, voxel_len, voxel_len],
                       coors_range_xyz=[0, 0, 0, 10, 10, 10],
                       num_point_features=3,
                       max_num_voxels=200000,
                       max_num_points_per_voxel=2,
                       device=device)
    # pc = np.random.randn(2000 * 3) * 20
    pc = np.array([[0.5, 0.5, 0.5], [2.6, 2.6, 2.6], [4.1, 3.1, 2.1], [8.0, 3.8, 6.6]])
    print('Source Coords')
    print(pc)
    pc_th = torch.from_numpy(pc).to(device).to(torch.float32)
    pc_th = pc_th.view(-1, 3)

    voxels_th, indices_th, num_p_in_vx_th, pc_voxel_id = gen.generate_voxel_with_id(pc_th, empty_mean=True)
    indices_th = indices_th[:, [2, 1, 0]]
    print('Voxel Idx')
    print(indices_th)

    voxel_features = torch.zeros((voxels_th.shape[0], in_channels), dtype=data_type, device=device)

    batch_idx = torch.zeros((indices_th.shape[0], 1), dtype=indices_th.dtype).to(indices_th)
    sp_idxs = torch.cat([batch_idx, indices_th], dim=-1)
    sp_tensor = sp.SparseTensor(feats=voxel_features, coords=sp_idxs)
    xyz = (sp_tensor.coords[sp_tensor.layout[0]][:, 1:].float() + 0.5) * voxel_len  # index to points_axis
    print('SP Coords:')
    print(xyz.cpu().numpy())
    print('SP_Idxs:')
    print(sp_tensor.coords[:, 1:].cpu().numpy())

    vdb_tensor = sp_to_vdb(sp_tensor, voxel_len=voxel_len)
    vdb_xyz = vdb_tensor.grid.grid_to_world(vdb_tensor.grid.ijk.float())
    print('vdb_xyz Coords:')
    print(vdb_xyz.jdata.cpu().numpy())

    convert_sp_tensor = vdb_to_sp(vdb_tensor)
    xyz = (convert_sp_tensor.coords[convert_sp_tensor.layout[0]][:,
           1:].float() + 0.5) * voxel_len  # index to points_axis
    print('convert_sp_tensor Coords:')
    print(xyz.cpu().numpy())
    print('convert_sp_tensor:')
    print(sp_tensor.coords[:, 1:].cpu().numpy())

    down_block = SparseDownResBlock(in_channels, in_channels, num_groups=1, weight_type=data_type).cuda()
    up_block = SparseUpResBlock(in_channels, in_channels, num_groups=1, weight_type=data_type).cuda()

    with torch.amp.autocast(dtype=torch.float16, device_type='cuda'):
        sp_down_tensor, sp_down_grid, voxel_sizes, voxel_origns = down_block(sp_tensor, voxel_len)

        sp_up_tensor, vdb_struct_feat, up_voxel_sizes, up_voxel_origns = up_block(sp_down_tensor, voxel_sizes[0])

    xyz = (sp_down_tensor.coords[sp_down_tensor.layout[0]][:, 1:].float() + 0.5) * voxel_sizes[0]  # index to points_axis
    print('sp_down_tensor Coords:')
    print(xyz.cpu().numpy())
    print('sp_down_tensor Idxs:')
    print(sp_down_tensor.coords[:, 1:].cpu().numpy())

    xyz = (sp_up_tensor.coords[sp_up_tensor.layout[0]][:, 1:].float() + 0.5) * up_voxel_sizes[0]  # index to points_axis
    print('sp_up_tensor Coords:')
    print(xyz.cpu().numpy())
    print('sp_up_tensor Idxs:')
    print(sp_up_tensor.coords[:, 1:].cpu().numpy())


    # ********************PixelShuffle Part***************************
    # pixelshuffle_offsets = torch.tensor(
    #     [[0, 0, 0], [0, 0, 1], [0, 1, 0], [0, 1, 1], [1, 0, 0], [1, 0, 1], [1, 1, 0], [1, 1, 1]],
    #     dtype=torch.long).view(1, 8, 3)
    #
    # def up_pixelshuffle(input_src_vdb_tensor, input_nearestup_vdb_tensor, pixelshuffle_offsets):
    #     src_ijk = input_src_vdb_tensor.grid.ijk.jdata
    #     src_feat = input_src_vdb_tensor.data.jdata
    #     n, c = src_feat.shape
    #     src_ijk = src_ijk.unsqueeze(1).repeat(1, 8, 1)
    #     up_feat = src_feat.view(n, 8, -1)
    #     # print('src_ijk:{}'.format(src_ijk))
    #     if pixelshuffle_offsets.device != src_feat.device:
    #         pixelshuffle_offsets = pixelshuffle_offsets.to(src_feat.device)
    #
    #     up_ijk = src_ijk * 2 + pixelshuffle_offsets
    #     up_ijk = up_ijk.view(-1, 3)
    #     up_feat = up_feat.view(-1, c // 8)
    #
    #     # nearest_ijk = input_nearestup_vdb_tensor.grid.ijk.jdata
    #
    #     up_n = up_ijk.shape[0]
    #     nearest_n = input_nearestup_vdb_tensor.data.jdata.shape[0]
    #     assert up_n == nearest_n, 'PixelShuffle up number:{} should equal to Nearest up number:{}'.format(up_n,
    #                                                                                                       nearest_n)
    #     # voxel_sizes = input_nearestup_vdb_tensor.grid.voxel_sizes[0]
    #     # voxel_origins = input_nearestup_vdb_tensor.grid.origins[0]
    #     # up_grid = fvdb.gridbatch_from_ijk(up_ijk, voxel_sizes=voxel_sizes, origins=voxel_origins)
    #     # up_to_near_map = up_grid.ijk_to_index(nearest_ijk).jdata
    #     # up_to_near_idxs = up_grid.ijk.jdata[up_to_near_map]
    #     # up_feat = up_feat[up_to_near_map, :]
    #     # print('IJK diff:{}'.format(torch.sum(torch.abs(up_to_near_idxs - nearest_ijk))))
    #
    #     near_to_up_idx = input_nearestup_vdb_tensor.grid.ijk_to_index(up_ijk).jdata
    #
    #     up_to_near_map = near_to_up_idx.clone().detach()
    #     up_to_near_map[near_to_up_idx] = torch.arange(up_n).to(up_to_near_map)
    #     # up_to_near_idxs = up_ijk[up_to_near_map]
    #     # print('IJK diff:{}'.format(torch.sum(torch.abs(up_to_near_idxs - nearest_ijk))))
    #
    #     # up_to_near_idxs = up_ijk[up_to_near_map]
    #     up_to_near_feat = up_feat[up_to_near_map]
    #     input_nearestup_vdb_tensor.data.jdata = torch.cat([input_nearestup_vdb_tensor.data.jdata, up_to_near_feat], dim=-1)
    #
    #
    # up_layer = fvnn.UpsamplingNearest(2)
    #
    # vdb_tensor = sp_to_vdb(sp_tensor, voxel_len=voxel_len)
    # vdb_xyz = vdb_tensor.grid.grid_to_world(vdb_tensor.grid.ijk.float())
    # print('vdb_xyz Coords:')
    # print(vdb_xyz.jdata.cpu().numpy())
    #
    # nearest_up_vdb = up_layer(vdb_tensor)
    #
    # shuffle_up_vdb = up_pixelshuffle(vdb_tensor, nearest_up_vdb, pixelshuffle_offsets)

