from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ..modules.utils import zero_module, convert_module_to_f16, convert_module_to_f32
from ..modules.transformer import AbsolutePositionEmbedder
from ..modules.norm import LayerNorm32, LayerNormbf16
from ..modules import sparse as sp
from earthcrafter.modules.sparse.transformer.blocks import SparseTransformerBlock
from earthcrafter.modules.sparse.transformer.modulated import ModulatedSparseTransformerBlock
from .sparse_structure_flow import TimestepEmbedder
from earthcrafter.modules.fvdb_blocks import get_downsample_layer, get_upsample_layer
import fvdb
import fvdb.nn as fvnn
from fvdb import JaggedTensor
from earthcrafter.modules.utils import convert_module_to_f16, sp_to_vdb, vdb_to_sp


def texture_block_attn_config(num_blocks, attn_mode, window_size):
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


class SparseVDBResBlock3d(nn.Module):
    def __init__(
            self,
            channels: int,
            emb_channels: Optional[int],
            out_channels: Optional[int] = None,
            sample_type: str = '',
            sample_method: str = 'max',
            use_checkpoint=True,
            use_main_branch_norm=False,
            kernel_size=3,
            sample_only=False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.out_channels = out_channels or channels
        self.sample_type = sample_type
        self.sample_method = sample_method
        self.use_checkpoint = use_checkpoint
        self.sample_only = sample_only

        self.updown = None
        if not self.sample_only:
            self.norm1 = LayerNormbf16(channels, elementwise_affine=True, eps=1e-6)
            self.norm2 = LayerNormbf16(self.out_channels, elementwise_affine=False, eps=1e-6)

            self.conv1 = fvnn.SparseConv3d(channels, self.out_channels, kernel_size, stride=1, bias=True)
            self.conv2 = zero_module(fvnn.SparseConv3d(self.out_channels, self.out_channels, kernel_size, bias=True))

            if self.emb_channels is not None:
                self.adaLN_modulation = nn.Sequential(
                    nn.SiLU(),
                    nn.Linear(emb_channels, 2 * self.out_channels, bias=True),
                )
            else:
                self.adaLN_modulation = None
            self.skip_connection = fvnn.Linear(channels,
                                               self.out_channels) if channels != self.out_channels else nn.Identity()

            if self.sample_type == 'down':
                self.norm1 = LayerNormbf16(self.out_channels, elementwise_affine=True, eps=1e-6)
                self.conv1 = fvnn.SparseConv3d(self.out_channels, self.out_channels, kernel_size, stride=1, bias=True)
                self.skip_connection = nn.Identity()
            elif self.sample_type == 'up':
                self.norm1 = LayerNormbf16(self.channels, elementwise_affine=True, eps=1e-6)
                self.conv1 = fvnn.SparseConv3d(self.channels, self.out_channels, kernel_size, stride=1, bias=True)
        else:
            if self.sample_type == 'up':
                self.up_proj = fvnn.Linear(self.channels, self.out_channels)

        if self.sample_type == 'down':
            self.updown = get_downsample_layer(module_name=self.sample_method, in_channels=self.channels,
                                               out_channels=self.out_channels, scale_factor=2)
        elif self.sample_type == 'up':
            self.updown = get_upsample_layer(module_name=self.sample_method, in_channels=self.channels, scale_factor=2)
            self.up_sample0 = fvnn.UpsamplingNearest(1)

        self.use_main_branch_norm = use_main_branch_norm
        if self.use_main_branch_norm:
            self.main_branch_norm3 = LayerNormbf16(self.out_channels, elementwise_affine=True, eps=1e-6)

    def _updown(self, x: sp.SparseTensor, up_gt_data=None) -> sp.SparseTensor:
        if self.updown is not None:
            x = self.updown(x)
            if self.sample_only and self.sample_type == 'up':
                x = self.up_proj(x)

            if up_gt_data is not None:
                assert isinstance(up_gt_data, sp.SparseTensor)
                valid_mask_list = []
                batch_count = up_gt_data.shape[0]
                for cur_bidx in range(batch_count):
                    cur_gt_slice = up_gt_data.layout[cur_bidx]
                    cur_gt_ijk = up_gt_data.coords[cur_gt_slice, 1:]

                    cur_gt_grid = fvdb.gridbatch_from_ijk(JaggedTensor([cur_gt_ijk]),
                                                              voxel_sizes=[[0.1] * 3],
                                                              origins=[[0.05] * 3])

                    cur_up_dense_ijk = x.grid.ijk[cur_bidx].jdata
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
                x = self.up_sample0(x, valid_mask)

        return x

    def _forward(self, x: sp.SparseTensor, emb=None, gt_grid=None) -> sp.SparseTensor:

        do_convert = False
        if isinstance(x, sp.SparseTensor):
            do_convert = True
            x = sp_to_vdb(x, voxel_len=0.001)

        x = self._updown(x, up_gt_data=gt_grid)

        if not self.sample_only:
            norm_feat = x.data.jdata.clone()
            norm_feat = F.silu(self.norm1(norm_feat))

            res_x = x
            res_x.data.jdata = norm_feat
            res_x = self.conv1(res_x)
            norm_feat = self.norm2(res_x.data.jdata)
            if self.adaLN_modulation is not None:
                emb_out = self.adaLN_modulation(emb)
                scale, shift = torch.chunk(emb_out, 2, dim=1)
                for cur_bidx in range(res_x.grid_count):
                    cur_start_idx = res_x.grid.joffsets[cur_bidx].item()
                    cur_end_idx = res_x.grid.joffsets[cur_bidx+1].item()

                    norm_feat[cur_start_idx:cur_end_idx] = norm_feat[cur_start_idx:cur_end_idx] * (1 + scale[cur_bidx]) + shift[cur_bidx]

            res_x.data.jdata = F.silu(norm_feat)

            res_x = self.conv2(res_x)

            x = res_x + self.skip_connection(x)

        if self.use_main_branch_norm:
            x.data.jdata = self.main_branch_norm3(x.data.jdata)

        if do_convert:
            x = vdb_to_sp(x)

        return x

    def forward(self, x: sp.SparseTensor, emb=None, gt_grid=None) -> sp.SparseTensor:
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, emb, gt_grid, use_reentrant=False)
        else:
            return self._forward(x, emb, gt_grid)


class SparseResBlock3d(nn.Module):
    def __init__(
            self,
            channels: int,
            emb_channels: int,
            out_channels: Optional[int] = None,
            downsample: bool = False,
            upsample: bool = False,
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.out_channels = out_channels or channels
        self.downsample = downsample
        self.upsample = upsample

        assert not (downsample and upsample), "Cannot downsample and upsample at the same time"

        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, self.out_channels, 3)
        self.conv2 = zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3))
        self.emb_layers = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_channels, 2 * self.out_channels, bias=True),
        )
        self.skip_connection = sp.SparseLinear(channels,
                                               self.out_channels) if channels != self.out_channels else nn.Identity()
        self.updown = None
        if self.downsample:
            self.updown = sp.SparseDownsample(2)
        elif self.upsample:
            self.updown = sp.SparseUpsample(2)

    def _updown(self, x: sp.SparseTensor) -> sp.SparseTensor:
        if self.updown is not None:
            x = self.updown(x)
        return x

    def forward(self, x: sp.SparseTensor, emb: torch.Tensor) -> sp.SparseTensor:
        emb_out = self.emb_layers(emb).type(x.dtype)
        scale, shift = torch.chunk(emb_out, 2, dim=1)

        x = self._updown(x)
        h = x.replace(self.norm1(x.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv1(h)
        h = h.replace(self.norm2(h.feats)) * (1 + scale) + shift
        h = h.replace(F.silu(h.feats))
        h = self.conv2(h)
        h = h + self.skip_connection(x)

        return h


class SLatTextureFlowModel(nn.Module):
    def __init__(
            self,
            resolution: int,
            in_channels: int,
            model_channels: int,
            cond_in_channels: int,
            cond_proj_channels: int,
            out_channels: int,
            num_blocks: int = -1,
            num_heads: Optional[int] = None,
            num_head_channels: Optional[int] = 32,
            mlp_ratio: float = 4,
            patch_size: int = 2,
            conv_residual_stride: int = -1,
            num_conv_blocks: List[int] = [2, 0],
            num_trans_blocks: List[int] = [2, 2],
            num_cond_conv_blocks: List[int] = [2, 2],
            num_cond_trans_blocks: List[int] = [2, 2],
            block_channels: List[int] = None,
            down_sample_method: str = 'conv',
            up_sample_method: str = 'up_shuffle',
            pe_mode: Literal["ape", "rope"] = "ape",
            attn_modes: List[str] = ["swin", "full", "full", "full"],
            window_size: Optional[int] = 8,
            use_fp16: bool = False,
            use_checkpoint: bool = False,
            use_skip_connection: bool = True,
            share_mod: bool = False,
            qk_rms_norm: bool = False,
            qk_rms_norm_cross: bool = False,
            use_modulated_tanh: bool = True,
            use_main_branch_norm: bool = False,
            sample_only: bool = False,
            use_cond_branch: bool = False,
            out_init_zero: bool = True,
            sample_kernel_size: int = 3,
    ):
        super().__init__()
        self.resolution = resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.cond_in_channels = cond_in_channels
        self.cond_proj_channels = cond_proj_channels

        self.attn_modes = attn_modes
        self.window_size = window_size
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.patch_size = patch_size
        self.num_conv_blocks = num_conv_blocks
        self.num_trans_blocks = num_trans_blocks
        self.block_channels = block_channels
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.use_skip_connection = use_skip_connection
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.use_modulated_tanh = use_modulated_tanh
        self.use_cond_branch = use_cond_branch
        self.out_init_zero = out_init_zero

        self.use_main_branch_norm = use_main_branch_norm
        self.sample_kernel_size = sample_kernel_size
        self.sample_only = sample_only

        self.dtype = torch.float16 if use_fp16 else torch.float32

        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(model_channels, 6 * model_channels, bias=True)
            )

        if pe_mode == "ape":
            self.pos_embedder = AbsolutePositionEmbedder(self.block_channels[0])

        self.input_layer = sp.SparseLinear(in_channels, self.block_channels[0])
        self.out_layer = sp.SparseLinear(self.block_channels[0], out_channels)

        self.level_num = len(self.block_channels)
        self.build_texture_encoder_net(self.block_channels, num_conv_blocks, num_trans_blocks,
                                       emb_channels=model_channels, num_heads=num_heads,
                                       num_head_channels=num_head_channels, pe_mode=pe_mode,
                                       sample_method=down_sample_method)

        self.build_texture_decoder_net(self.block_channels, num_conv_blocks, num_trans_blocks,
                                       emb_channels=model_channels, num_heads=num_heads,
                                       num_head_channels=num_head_channels, pe_mode=pe_mode,
                                       sample_method=up_sample_method)

        if self.use_cond_branch:
            self.input_cond_layer = sp.SparseLinear(cond_in_channels, self.block_channels[0])
            self.build_condition_net(self.block_channels, num_cond_conv_blocks, num_cond_trans_blocks, num_heads=num_heads,
                                     num_head_channels=num_head_channels, pe_mode=pe_mode)
        else:
            self.input_cond_layer = None
            print('[TextureFlow] doesn\'t not use condition branch')

        self.build_project_net(self.block_channels[0], emb_channels=model_channels)

        base_voxel_size = 1.0 / resolution
        self.voxel_lens = []
        for cur_level_idx in range(self.level_num):
            cur_voxel_len = base_voxel_size * (2 ** cur_level_idx)
            self.voxel_lens.append(cur_voxel_len)

        self.initialize_weights()
        # if use_fp16:
        #     self.convert_to_fp16()

    def build_texture_encoder_net(self, model_channels, conv_block_nums, trans_blocks_nums,
                                  emb_channels, num_heads, num_head_channels, pe_mode, sample_method='conv',
                                  conv_residual_stride=-1):

        self.encoder_conv_block_dict = nn.ModuleDict()
        self.encoder_trans_block_dict = nn.ModuleDict()
        self.encoder_sample_block_dict = nn.ModuleDict()

        for cur_level_idx in range(self.level_num):
            cur_in_channel = model_channels[cur_level_idx]
            cur_num_heads = num_heads or cur_in_channel // num_head_channels

            for i in range(conv_block_nums[cur_level_idx]):
                cur_block = SparseVDBResBlock3d(
                    cur_in_channel,
                    emb_channels,
                    out_channels=cur_in_channel,
                )
                cur_block_key = 'conv{}_block{}'.format(cur_level_idx, i)
                self.encoder_conv_block_dict[cur_block_key] = cur_block

            cur_trans_block_num = trans_blocks_nums[cur_level_idx]
            cur_block_idx = 0
            # "windowed", window_size, None, window_size // 2 * (i % 2), None
            for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in \
                    texture_block_attn_config(cur_trans_block_num, self.attn_modes[cur_level_idx], self.window_size):

                if self.use_main_branch_norm:
                    use_main_branch_norm = True if cur_block_idx == (
                                cur_trans_block_num - 1) else False  # last conv do main norm
                else:
                    use_main_branch_norm = False

                use_conv_residual = False
                if conv_residual_stride > 0 and (cur_block_idx + 1) % conv_residual_stride == 0:
                    use_conv_residual = True
                    print('[HierStructSparseTransformerBase] encoder block_idx:{}  use_conv_residual:{}'.format(
                        cur_block_idx, use_conv_residual))

                cur_block = ModulatedSparseTransformerBlock(
                    cur_in_channel,
                    num_heads=cur_num_heads,
                    emb_channels=emb_channels,
                    mlp_ratio=self.mlp_ratio,
                    attn_mode=attn_mode,
                    window_size=window_size,
                    shift_sequence=shift_sequence,
                    shift_window=shift_window,
                    serialize_mode=serialize_mode,
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode == "rope"),
                    qk_rms_norm=self.qk_rms_norm,
                    share_mod=self.share_mod,
                    use_main_branch_norm=use_main_branch_norm,
                    use_modulated_tanh=self.use_modulated_tanh,
                )
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                self.encoder_trans_block_dict[cur_block_key] = cur_block

                cur_block_idx += 1

            do_sample = False
            if cur_level_idx < self.level_num - 1:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx + 1

                cur_sample_block = SparseVDBResBlock3d(model_channels[cur_start_idx], emb_channels,
                                                       model_channels[cur_end_idx],
                                                       use_checkpoint=self.use_checkpoint,
                                                       sample_only=self.sample_only,
                                                       use_main_branch_norm=self.use_main_branch_norm,
                                                       sample_type='down', sample_method=sample_method,
                                                       kernel_size=self.sample_kernel_size)
                cur_sample_key = 'down_{}to{}'.format(cur_start_idx, cur_end_idx)
                self.encoder_sample_block_dict[cur_sample_key] = cur_sample_block
                do_sample = True

            print(
                '[build_texture_encoder_net]Sample type:{}   LayerIdx:{}   DoSample:{}   InChannels:{}   ConvBlockNum:{}   TransBlockNum:{} attnmode:{}'.format(
                    'down', cur_level_idx, do_sample, cur_in_channel, conv_block_nums[cur_level_idx],
                    cur_trans_block_num, self.attn_modes[cur_level_idx]))

    def build_texture_decoder_net(self, model_channels, conv_block_nums, trans_blocks_nums,
                                  emb_channels, num_heads, num_head_channels, pe_mode,
                                  sample_method='up_shuffle', conv_residual_stride=-1):

        self.decoder_conv_block_dict = nn.ModuleDict()
        self.decoder_trans_block_dict = nn.ModuleDict()
        self.decoder_sample_block_dict = nn.ModuleDict()
        self.decoder_cat_project_dict = nn.ModuleDict()

        for cur_level_idx in range(self.level_num):
            cur_level_idx = self.level_num - 1 - cur_level_idx  # reverse order:3,2,1,0

            cur_in_channel = model_channels[cur_level_idx]
            cur_num_heads = num_heads or cur_in_channel // num_head_channels

            for i in range(conv_block_nums[cur_level_idx]):
                cur_block = SparseVDBResBlock3d(
                    cur_in_channel,
                    emb_channels,
                    use_checkpoint=self.use_checkpoint,
                    out_channels=cur_in_channel,
                )
                cur_block_key = 'conv{}_block{}'.format(cur_level_idx, i)
                self.decoder_conv_block_dict[cur_block_key] = cur_block

            cur_trans_block_num = trans_blocks_nums[cur_level_idx]
            cur_block_idx = 0
            # "windowed", window_size, None, window_size // 2 * (i % 2), None
            for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in \
                    texture_block_attn_config(cur_trans_block_num, self.attn_modes[cur_level_idx], self.window_size):

                use_conv_residual = False
                if conv_residual_stride > 0 and (cur_block_idx + 1) % conv_residual_stride == 0:
                    use_conv_residual = True
                    print('[HierStructSparseTransformerBase] encoder block_idx:{}  use_conv_residual:{}'.format(
                        cur_block_idx, use_conv_residual))

                cur_trans_in_channel = cur_in_channel
                cur_block = ModulatedSparseTransformerBlock(
                    cur_trans_in_channel,
                    num_heads=cur_num_heads,
                    emb_channels=emb_channels,
                    mlp_ratio=self.mlp_ratio,
                    attn_mode=attn_mode,
                    window_size=window_size,
                    shift_sequence=shift_sequence,
                    shift_window=shift_window,
                    serialize_mode=serialize_mode,
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode == "rope"),
                    qk_rms_norm=self.qk_rms_norm,
                    share_mod=self.share_mod,
                    use_modulated_tanh=self.use_modulated_tanh,
                )
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                self.decoder_trans_block_dict[cur_block_key] = cur_block

                cur_block_idx += 1

            # down sample part
            do_sample = False
            if cur_level_idx > 0:  # execute up_sample at upper level
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx - 1

                cur_sample_block = SparseVDBResBlock3d(model_channels[cur_start_idx], emb_channels,
                                                       model_channels[cur_end_idx],
                                                       use_checkpoint=self.use_checkpoint,
                                                       sample_only=self.sample_only,
                                                       use_main_branch_norm=self.use_main_branch_norm,
                                                       sample_type='up', sample_method=sample_method,
                                                       kernel_size=self.sample_kernel_size)

                cur_sample_key = 'up_{}to{}'.format(cur_start_idx, cur_end_idx)
                self.decoder_sample_block_dict[cur_sample_key] = cur_sample_block

                proj_layer = sp.SparseLinear(model_channels[cur_end_idx] * 2, model_channels[cur_end_idx])
                self.decoder_cat_project_dict['proj_l{}'.format(cur_end_idx)] = proj_layer
                do_sample = True

            print(
                '[build_texture_decoder_net]Sample type:{}   LayerIdx:{}   DoSample:{}   InChannels:{}   ConvBlockNum:{}   TransBlockNum:{} attnmode:{}'.format(
                    'Up', cur_level_idx, do_sample, cur_in_channel, conv_block_nums[cur_level_idx], cur_trans_block_num,
                    self.attn_modes[cur_level_idx]))

    def build_condition_net(self, model_channels, conv_block_nums, trans_blocks_nums,
                            num_heads, num_head_channels, pe_mode, conv_residual_stride=-1):
        self.cond_blocks = nn.ModuleList()

        cur_in_channel = model_channels[0]
        cur_num_heads = num_heads or cur_in_channel // num_head_channels
        for i in range(conv_block_nums[0]):
            cur_block = SparseVDBResBlock3d(
                cur_in_channel, None,
                use_checkpoint=self.use_checkpoint,
                out_channels=cur_in_channel)
            self.cond_blocks.append(cur_block)

        if pe_mode == "ape":
            self.cond_pe = AbsolutePositionEmbedder(cur_in_channel)
        else:
            self.cond_pe = None

        cur_trans_block_num = trans_blocks_nums[0]
        cur_block_idx = 0
        # "windowed", window_size, None, window_size // 2 * (i % 2), None
        for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in \
                texture_block_attn_config(cur_trans_block_num, 'swin', self.window_size):

            use_conv_residual = False
            if conv_residual_stride > 0 and (cur_block_idx + 1) % conv_residual_stride == 0:
                use_conv_residual = True
                print(
                    '[HierStructSparseTransformerBase] encoder block_idx:{}  use_conv_residual:{}'.format(cur_block_idx,
                                                                                                          use_conv_residual))

            cur_block = SparseTransformerBlock(
                cur_in_channel,
                num_heads=cur_num_heads,
                mlp_ratio=self.mlp_ratio,
                attn_mode=attn_mode,
                window_size=window_size,
                shift_sequence=shift_sequence,
                shift_window=shift_window,
                serialize_mode=serialize_mode,
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                qk_rms_norm=self.qk_rms_norm,
                use_conv_residual=use_conv_residual,
            )
            self.cond_blocks.append(cur_block)

    def build_project_net(self, model_channel, emb_channels, project_blocks=2):

        self.project_pre_blocks = nn.ModuleList()
        for i in range(project_blocks):
            if self.use_main_branch_norm:
                use_main_branch_norm = True if i == (project_blocks - 1) else False  # last conv do main norm
            else:
                use_main_branch_norm = False

            cur_block = SparseVDBResBlock3d(
                model_channel, emb_channels,
                use_checkpoint=self.use_checkpoint,
                use_main_branch_norm=use_main_branch_norm,
                out_channels=model_channel, kernel_size=1)
            self.project_pre_blocks.append(cur_block)

        self.project_post_blocks = nn.ModuleList()
        for i in range(project_blocks):
            if self.use_main_branch_norm:
                use_main_branch_norm = True if i == (project_blocks - 1) else False  # last conv do main norm
            else:
                use_main_branch_norm = False

            in_channel = model_channel * 2 if self.use_skip_connection else model_channel
            cur_block = SparseVDBResBlock3d(
                in_channel, emb_channels,
                use_checkpoint=self.use_checkpoint,
                use_main_branch_norm=use_main_branch_norm,
                out_channels=model_channel, kernel_size=1)
            self.project_post_blocks.append(cur_block)

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def convert_to_fp16(self) -> None:
        """
        Convert the torso of the model to float16.
        """
        self.input_blocks.apply(convert_module_to_f16)
        self.blocks.apply(convert_module_to_f16)
        self.out_blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        self.input_blocks.apply(convert_module_to_f32)
        self.blocks.apply(convert_module_to_f32)
        self.out_blocks.apply(convert_module_to_f32)

    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Initialize timestep embedding MLP:
        nn.init.normal_(self.t_embedder.mlp[0].weight, std=0.02)
        nn.init.normal_(self.t_embedder.mlp[2].weight, std=0.02)

        # Zero-out adaLN modulation layers in DiT blocks:
        if self.share_mod:
            nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.adaLN_modulation[-1].bias, 0)
        else:
            adaLN_idx = -1
            for cur_key in self.encoder_trans_block_dict:
                block = self.encoder_trans_block_dict[cur_key]
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

            for cur_key in self.encoder_conv_block_dict:
                block = self.encoder_conv_block_dict[cur_key]
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

            for cur_key in self.encoder_sample_block_dict:
                block = self.encoder_sample_block_dict[cur_key]
                if hasattr(block, 'adaLN_modulation'):
                    nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
                    nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

            for cur_key in self.decoder_trans_block_dict:
                block = self.decoder_trans_block_dict[cur_key]
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

            for cur_key in self.decoder_conv_block_dict:
                block = self.decoder_conv_block_dict[cur_key]
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

            for cur_key in self.decoder_sample_block_dict:
                block = self.decoder_sample_block_dict[cur_key]
                if hasattr(block, 'adaLN_modulation'):
                    nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
                    nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

        # Zero-out output layers:
        if self.out_init_zero:
            nn.init.constant_(self.out_layer.weight, 0)
            nn.init.constant_(self.out_layer.bias, 0)

    def add_condition(self, input_cond, input_latent, cond_voxel_idxs=None):

        if cond_voxel_idxs is not None:
            assert input_latent.shape[0] == len(cond_voxel_idxs)

            merge_datas = []
            for cur_bidx in range(len(cond_voxel_idxs)):
                cur_voxel_idxs = cond_voxel_idxs[cur_bidx]
                cur_cond_slice = input_cond.layout[cur_bidx]
                cur_latent_slice = input_latent.layout[cur_bidx]
                cur_merge_feat = input_latent.feats[cur_latent_slice, :].clone()
                cur_cond_feat = input_cond.feats[cur_cond_slice, :]
                assert cur_voxel_idxs.shape[0] == cur_cond_feat.shape[0]

                cur_merge_cond_data = cur_merge_feat[cur_voxel_idxs] + cur_cond_feat
                cur_merge_feat[cur_voxel_idxs] = cur_merge_cond_data
                merge_datas.append(cur_merge_feat)

            temp_feats = torch.cat(merge_datas, dim=0)
            add_tensor = input_latent.replace(feats=temp_feats)
        else:
            voxel_len = 0.1
            merge_feats = []
            for cur_bidx in range(input_latent.shape[0]):
                cur_cond_slice = input_cond.layout[cur_bidx]
                cur_latent_slice = input_latent.layout[cur_bidx]

                cur_cond_ijk = input_cond.coords[cur_cond_slice, 1:]
                cur_latent_ijk = input_latent.coords[cur_latent_slice, 1:]

                cur_latent_grid = fvdb.gridbatch_from_ijk(JaggedTensor([cur_latent_ijk]),
                                                          voxel_sizes=[[voxel_len] * 3],
                                                          origins=[[voxel_len / 2] * 3])

                cur_jdata_idxs = cur_latent_grid.ijk_to_index(cur_cond_ijk).jdata
                cur_valid_mask = cur_jdata_idxs > -1
                cur_valid_idxs = cur_jdata_idxs[cur_valid_mask]

                cur_cond_feats = input_cond.feats[cur_cond_slice, :]
                cur_latent_feats = input_latent.feats[cur_latent_slice, :]

                cur_merge_data = cur_latent_feats[cur_valid_idxs] + cur_cond_feats[cur_valid_mask]
                cur_latent_feats[cur_valid_idxs] = cur_merge_data
                merge_feats.append(cur_latent_feats)

            add_tensor =input_latent.replace(feats=torch.cat(merge_feats, dim=0))
        return add_tensor

    def forward(self, x: sp.SparseTensor, t: torch.Tensor, cond: torch.Tensor, cond_voxel_idxs=None) -> sp.SparseTensor:

        x = self.input_layer(x)

        if cond is not None and self.use_cond_branch:
            cond = self.input_cond_layer(cond)
            if self.cond_pe is not None:
                cond = cond + self.cond_pe(cond.coords[:, 1:]).type(cond.feats.dtype)
            for cur_idx, block in enumerate(self.cond_blocks):
                cond = block(cond)
            x = self.add_condition(cond, x, cond_voxel_idxs=cond_voxel_idxs)
            # print(cond.feats.dtype, t_emb.dtype, self.project_pre_blocks[0].conv1.weight.dtype)

        t = t.to(x.feats.dtype)
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)
        # t_emb = t_emb.type(self.dtype)
        # cond = cond.type(self.dtype)

        skips = []
        x = sp_to_vdb(x, voxel_len=0.1)
        for cur_idx, block in enumerate(self.project_pre_blocks):
            # print(cur_idx, h.feats.dtype, t_emb.dtype, block.conv1.weight.dtype)
            x = block(x, t_emb)
            skips.append(x)

        # encoder
        sp_feat = vdb_to_sp(x)
        sp_feat = sp_feat + self.pos_embedder(sp_feat.coords[:, 1:]).type(sp_feat.feats.dtype)

        level_feats = []
        for cur_level_idx in range(self.level_num):

            for cur_block_idx in range(self.num_conv_blocks[cur_level_idx]):
                cur_block_key = 'conv{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.encoder_conv_block_dict[cur_block_key](sp_feat, t_emb)

            for cur_block_idx in range(self.num_trans_blocks[cur_level_idx]):
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.encoder_trans_block_dict[cur_block_key](sp_feat, t_emb)

            level_feats.append(sp_feat)
            # sample to next level
            if cur_level_idx < self.level_num - 1:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx + 1
                cur_sample_key = 'down_{}to{}'.format(cur_start_idx, cur_end_idx)
                sp_feat = self.encoder_sample_block_dict[cur_sample_key](sp_feat, t_emb)

        # decoder
        for cur_src_idx in range(self.level_num):
            cur_level_idx = self.level_num - 1 - cur_src_idx  # reverse order:3,2,1,0

            for cur_block_idx in range(self.num_trans_blocks[cur_level_idx]):
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.decoder_trans_block_dict[cur_block_key](sp_feat, t_emb)

            for cur_block_idx in range(self.num_conv_blocks[cur_level_idx]):
                cur_block_key = 'conv{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.decoder_conv_block_dict[cur_block_key](sp_feat, t_emb)

            if cur_level_idx > 0:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx - 1
                cur_sample_key = 'up_{}to{}'.format(cur_start_idx, cur_end_idx)
                sp_feat = self.decoder_sample_block_dict[cur_sample_key](sp_feat, t_emb,
                                                                         gt_grid=level_feats[cur_end_idx])
                # do main-branch norm

                sp_feat = sp_feat.replace(torch.cat([sp_feat.feats, level_feats[cur_end_idx].feats], dim=1))
                sp_feat = self.decoder_cat_project_dict['proj_l{}'.format(cur_end_idx)](sp_feat)

        x = sp_to_vdb(sp_feat, voxel_len=0.1)
        for block, skip_vdb in zip(self.project_post_blocks, reversed(skips)):
            if self.use_skip_connection:
                x.data.jdata = torch.cat([x.data.jdata, skip_vdb.data.jdata], dim=1)
            x = block(x, t_emb)

        sp_feat = vdb_to_sp(x)
        sp_feat = sp_feat.replace(F.layer_norm(sp_feat.feats, sp_feat.feats.shape[-1:]))
        sp_feat = self.out_layer(sp_feat.type(x.dtype))
        if str(sp_feat.device) == 'cuda:0':
            print(f"{self.input_layer.weight.mean().item():.8f}, {self.out_layer.weight.mean().item():.8f}, {sp_feat.feats.abs().mean().item():.8f}", sp_feat.feats.dtype)

        return sp_feat
