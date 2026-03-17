from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ..modules.utils import zero_module, convert_module_to_f16, convert_module_to_f32
from ..modules.transformer import AbsolutePositionEmbedder
from ..modules.norm import LayerNorm32, LayerNormbf16
from ..modules import sparse as sp
from .sparse_structure_flow import TimestepEmbedder

import fvdb
import fvdb.nn as fvnn
from fvdb import JaggedTensor
from earthcrafter.modules.sparse.transformer.blocks import SparseTransformerBlock
from earthcrafter.modules.sparse.transformer.modulated import ModulatedSparseTransformerBlock
from earthcrafter.modules.utils import convert_module_to_f16, sp_to_vdb, vdb_to_sp
from earthcrafter.modules.fvdb_blocks import get_downsample_layer, get_upsample_layer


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
            self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
            self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)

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
                self.norm1 = LayerNorm32(self.out_channels, elementwise_affine=True, eps=1e-6)
                self.conv1 = fvnn.SparseConv3d(self.out_channels, self.out_channels, kernel_size, stride=1, bias=True)
                self.skip_connection = nn.Identity()
            elif self.sample_type == 'up':
                self.norm1 = LayerNorm32(self.channels, elementwise_affine=True, eps=1e-6)
                self.conv1 = fvnn.SparseConv3d(self.channels, self.out_channels, kernel_size, stride=1, bias=True)

        if self.sample_type == 'down':
            self.updown = get_downsample_layer(module_name=self.sample_method, in_channels=self.channels,
                                               out_channels=self.out_channels, scale_factor=2)
        elif self.sample_type == 'up':
            self.updown = get_upsample_layer(module_name=self.sample_method, in_channels=self.channels, scale_factor=2)
            self.up_sample0 = fvnn.UpsamplingNearest(1)
            self.up_proj = fvnn.Linear(self.channels, self.out_channels)

        self.use_main_branch_norm = use_main_branch_norm
        if self.use_main_branch_norm:
            self.main_branch_norm3 = LayerNorm32(self.out_channels, elementwise_affine=True, eps=1e-6)

    def _updown(self, x: sp.SparseTensor, gt_grid=None) -> sp.SparseTensor:
        if self.updown is not None:
            x = self.updown(x)
            if self.sample_only and self.sample_type == 'up':
                x = self.up_proj(x)

            if gt_grid is not None:
                if isinstance(gt_grid, sp.SparseTensor):
                    gt_grid = sp_to_vdb(gt_grid, voxel_len=0.1, only_grid=True)
                elif isinstance(gt_grid, torch.Tensor):
                    coords_idxs = JaggedTensor([gt_grid[:, 1:].long()])
                    fvdb_voxel_sizes = [[0.1] * 3, ]
                    fvdb_voxel_origins = [[0.1 / 2] * 3, ]
                    gt_grid = fvdb.gridbatch_from_ijk(coords_idxs,
                                                      voxel_sizes=fvdb_voxel_sizes,
                                                      origins=fvdb_voxel_origins)

                invalid_mask = gt_grid.ijk_to_index(x.grid.ijk).jdata == -1  # -1 is invalid
                x = self.up_sample0(x, ~invalid_mask)

        return x

    def _forward(self, x: sp.SparseTensor, emb=None, gt_grid=None) -> sp.SparseTensor:

        do_convert = False
        if isinstance(x, sp.SparseTensor):
            do_convert = True
            x = sp_to_vdb(x, voxel_len=0.001)

        x = self._updown(x, gt_grid=gt_grid)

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
                norm_feat = norm_feat * (1 + scale) + shift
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


class TexFlowModel2(nn.Module):
    def __init__(
            self,
            resolution: int,
            in_channels: int,
            model_channels: int,
            cond_in_channels: int,
            out_channels: int = -1,
            num_blocks: int = 24,
            num_heads: Optional[int] = None,
            num_head_channels: Optional[int] = 64,
            mlp_ratio: float = 4,
            patch_size: int = 2,
            num_io_res_blocks: int = 2,
            num_cond_trans_blocks: int = 4,
            io_block_channels: List[int] = None,
            pe_mode: Literal["ape", "rope"] = "ape",
            use_fp16: bool = True,
            use_checkpoint: bool = False,
            use_skip_connection: bool = True,
            share_mod: bool = False,
            qk_rms_norm: bool = False,
            qk_rms_norm_cross: bool = False,
    ):
        super().__init__()
        self.resolution = resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.cond_channels = cond_in_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.patch_size = patch_size
        self.num_io_res_blocks = num_io_res_blocks
        self.io_block_channels = io_block_channels
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.use_skip_connection = use_skip_connection
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.num_cond_trans_blocks = num_cond_trans_blocks
        self.dtype = torch.bfloat16 if use_fp16 else torch.float32

        assert int(np.log2(patch_size)) == np.log2(patch_size), "Patch size must be a power of 2"
        assert np.log2(patch_size) == len(io_block_channels), "Number of IO ResBlocks must match the number of stages"

        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(model_channels, 6 * model_channels, bias=True)
            )

        if pe_mode == "ape":
            self.pos_embedder = AbsolutePositionEmbedder(model_channels)

        self.input_layer = sp.SparseLinear(in_channels, io_block_channels[0])

        self.input_blocks = nn.ModuleList([])
        for chs, next_chs in zip(io_block_channels, io_block_channels[1:] + [model_channels]):
            self.input_blocks.extend([
                SparseVDBResBlock3d(
                    chs,
                    model_channels,
                    out_channels=chs,
                )
                for _ in range(num_io_res_blocks - 1)
            ])
            self.input_blocks.append(
                SparseVDBResBlock3d(
                    chs,
                    model_channels,
                    out_channels=next_chs,
                    sample_type='down',
                    sample_method='conv',
                )
            )

        self.blocks = nn.ModuleList([
            ModulatedSparseTransformerBlock(
                model_channels,
                num_heads=self.num_heads,
                emb_channels=model_channels,
                mlp_ratio=self.mlp_ratio,
                attn_mode='full',
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                share_mod=self.share_mod,
                qk_rms_norm=self.qk_rms_norm,
            )
            for _ in range(num_blocks)
        ])

        self.out_blocks = nn.ModuleList([])
        for chs, prev_chs in zip(reversed(io_block_channels), [model_channels] + list(reversed(io_block_channels[1:]))):
            self.out_blocks.append(
                SparseVDBResBlock3d(
                    prev_chs * 2 if self.use_skip_connection else prev_chs,
                    model_channels,
                    out_channels=chs,
                    sample_type='up',
                    sample_method='up_shuffle',
                )
            )
            self.out_blocks.extend([
                SparseVDBResBlock3d(
                    chs * 2 if self.use_skip_connection else chs,
                    model_channels,
                    out_channels=chs,
                )
                for _ in range(num_io_res_blocks - 1)
            ])
        self.out_layer = sp.SparseLinear(io_block_channels[0], out_channels)

        # self.input_cond_layer = sp.SparseLinear(self.cond_channels, io_block_channels[0])
        # self.build_condition_net(self.cond_channels, self.num_cond_trans_blocks, num_heads=num_heads,
        #                          num_head_channels=num_head_channels, pe_mode=pe_mode)

        self.initialize_weights()
        # if use_fp16:
        #     self.convert_to_fp16()

    def build_condition_net(self, cond_channels, trans_blocks_nums,
                            num_heads, num_head_channels, pe_mode, conv_residual_stride=-1):
        self.cond_blocks = nn.ModuleList()

        cur_in_channel = cond_channels
        cur_num_heads = num_heads or cur_in_channel // num_head_channels

        if pe_mode == "ape":
            self.cond_pe = AbsolutePositionEmbedder(cur_in_channel)
        else:
            self.cond_pe = None

        cur_block_idx = 0
        # "windowed", window_size, None, window_size // 2 * (i % 2), None
        for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in \
                texture_block_attn_config(trans_blocks_nums, 'swin', self.window_size):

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

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    # def convert_to_fp16(self) -> None:
    #     """
    #     Convert the torso of the model to float16.
    #     """
    #     self.input_blocks.apply(convert_module_to_f16)
    #     self.blocks.apply(convert_module_to_f16)
    #     self.out_blocks.apply(convert_module_to_f16)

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
            for block in self.blocks:
                nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
                nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def forward(self, x: sp.SparseTensor, t: torch.Tensor, cond: torch.Tensor, cond_voxel_idxs=None) -> sp.SparseTensor:
        h = self.input_layer(x)

        t = t.to(x.feats.dtype)
        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)

        skips = []
        h = sp_to_vdb(h, voxel_len=0.1)
        for cur_idx, block in enumerate(self.input_blocks):
            # print(cur_idx, h.feats.dtype, t_emb.dtype, block.conv1.weight.dtype)
            h = block(h, t_emb)
            skips.append(h)

        h = vdb_to_sp(h)
        if self.pe_mode == "ape":
            h = h + self.pos_embedder(h.coords[:, 1:]).to(x.feats.dtype)
            
        for block in self.blocks:
            h = block(h, t_emb)
        # print(h.feats.shape, x.feats.shape)

        h = sp_to_vdb(h, voxel_len=0.1)
        for block, skip_vdb in zip(self.out_blocks, reversed(skips)):
            if self.use_skip_connection:
                h.data.jdata = torch.cat([h.data.jdata, skip_vdb.data.jdata], dim=1)

            h = block(h, t_emb, gt_grid=x.coords)

        h = vdb_to_sp(h)
        h = h.replace(F.layer_norm(h.feats.float(), h.feats.shape[-1:]))
        h = self.out_layer(h.type(x.dtype))
        # if str(h.device) == 'cuda:0':
        #     print(self.input_layer.weight[0, 0].item(), self.out_layer.weight[0, 0].item())
        return h
