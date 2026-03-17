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

from earthcrafter.modules.norm import AdaLayerNormContinuous
from earthcrafter.modules.sparse.transformer.blocks import SparseTransformerBlock
from earthcrafter.modules.sparse.transformer.modulated import ModulatedSparseTransformerBlock
from earthcrafter.modules.utils import build_ijk_index_mapping, ijk_to_index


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


class SparseResBlock3dWoModulated(nn.Module):
    def __init__(
            self,
            channels: int,
            out_channels: Optional[int] = None,
            downsample: bool = False,
            upsample: bool = False,
            layer_key: str = '',
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels
        self.downsample = downsample
        self.upsample = upsample
        self.layer_key = layer_key

        assert not (downsample and upsample), "Cannot downsample and upsample at the same time"

        self.norm1 = LayerNorm32(channels, elementwise_affine=True, eps=1e-6)
        self.norm2 = LayerNorm32(self.out_channels, elementwise_affine=False, eps=1e-6)
        self.conv1 = sp.SparseConv3d(channels, self.out_channels, 3)
        self.conv2 = zero_module(sp.SparseConv3d(self.out_channels, self.out_channels, 3))
        self.skip_connection = sp.SparseLinear(channels,
                                               self.out_channels) if channels != self.out_channels else nn.Identity()
        self.updown = None
        if self.downsample:
            self.updown = sp.SparseDownsample(2, layer_key=layer_key)
        elif self.upsample:
            self.updown = sp.SparseUpsample(2, layer_key=layer_key)

    def _updown(self, x: sp.SparseTensor) -> sp.SparseTensor:
        if self.updown is not None:
            x = self.updown(x)
        return x

    def forward(self, x: sp.SparseTensor) -> sp.SparseTensor:
        x = self._updown(x)
        h = x.replace(self.norm1(x.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv1(h)
        h = h.replace(self.norm2(h.feats))
        h = h.replace(F.silu(h.feats))
        h = self.conv2(h)
        h = h + self.skip_connection(x)
        return h


class SparseResBlock3d(nn.Module):
    def __init__(
            self,
            channels: int,
            emb_channels: int,
            out_channels: Optional[int] = None,
            downsample: bool = False,
            upsample: bool = False,
            dropout_rate: float = 0,
            layer_key: str = '',
    ):
        super().__init__()
        self.channels = channels
        self.emb_channels = emb_channels
        self.out_channels = out_channels or channels
        self.downsample = downsample
        self.upsample = upsample
        self.layer_key = layer_key
        self.dropout_rate = dropout_rate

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

        if self.dropout_rate > 0:
            self.dropout_layer = nn.Dropout(self.dropout_rate)
        self.updown = None
        if self.downsample:
            self.updown = sp.SparseDownsample(2, layer_key=layer_key)
        elif self.upsample:
            self.updown = sp.SparseUpsample(2, layer_key=layer_key)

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
        if self.dropout_rate > 0:
            h = h.replace(self.dropout_layer(h.feats))

        h = h.replace(self.norm2(h.feats)) * (1 + scale) + shift
        h = h.replace(F.silu(h.feats))
        h = self.conv2(h)
        h = h + self.skip_connection(x)

        return h


def get_dense_attrs(sp_tensor, res: int, cond_types):
    batch_size = sp_tensor.shape[0]
    F = sp_tensor.feats.shape[-1]
    dense_attrs = torch.zeros([batch_size] + [res] * 3 + [F], device=sp_tensor.feats.device,
                              dtype=sp_tensor.feats.dtype)

    coords = sp_tensor.coords
    dense_attrs[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3], :] = sp_tensor.feats

    # base_stride = res // 4
    # extend_zcoords = [base_stride, base_stride * 2, base_stride * 3]  # 32/4*1...
    for cur_bidx, cur_cond_type in enumerate(cond_types):
        if cur_cond_type in ['un-cond', 'semantic-cond']:  # those two conds only contrain z==0, extent to z=[8, 16, 24]
            cur_slice = sp_tensor.layout[cur_bidx]
            cur_coords = sp_tensor.coords[cur_slice, :].clone()
            cur_feat = sp_tensor.feats[cur_slice, :].unsqueeze(1).repeat(1, res, 1)
            dense_attrs[cur_coords[:, 0], cur_coords[:, 1], cur_coords[:, 2], :, :] = cur_feat

    # dense_attrs = dense_attrs.permute(0, 4, 1, 2, 3)
    return dense_attrs


class StructLatentRefineFlowModel(nn.Module):
    def __init__(
            self,
            latent_resolution: int,
            in_channels: int,
            model_channels: int,
            cond_in_channels: int,
            out_channels: int,
            num_blocks: int = -1,
            gt_value: float = 0,
            block_channels: int = 1024,
            num_heads: Optional[int] = None,
            num_head_channels: Optional[int] = 32,
            mlp_ratio: float = 4,
            patch_size: int = 2,
            project_conv_block_num: int = 1,
            project_trans_block_num: int = 2,
            window_size: int = 8,
            num_cond_trans_blocks: List[int] = [2, 2, 2, 2],
            cond_block_channels: List[int] = [128, 256, 512, 1024],
            cond_attn_modes: List[str] = ["swin", "swin", "swin", "full"],
            pe_mode: Literal["ape", "rope"] = "ape",
            use_fp16: bool = False,
            use_checkpoint: bool = False,
            share_mod: bool = False,
            qk_rms_norm: bool = False,
            qk_rms_norm_cross: bool = False,
            use_modulated_tanh: bool = False,
            use_ada_layernorm: bool = False,
            out_init_zero: bool = True,
            pretrained_path: str = '',
    ):
        super().__init__()
        self.latent_resolution = latent_resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.cond_in_channels = cond_in_channels
        self.num_cond_trans_blocks = num_cond_trans_blocks
        self.cond_block_channels = cond_block_channels
        self.cond_attn_modes = cond_attn_modes
        self.cond_level_num = len(self.cond_block_channels)

        self.gt_value = gt_value

        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.block_channels = block_channels

        self.window_size = window_size
        self.project_conv_block_num = project_conv_block_num
        self.project_trans_block_num = project_trans_block_num
        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.patch_size = patch_size

        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.use_modulated_tanh = use_modulated_tanh
        self.out_init_zero = out_init_zero
        self.use_ada_layernorm = use_ada_layernorm

        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(model_channels, 6 * model_channels, bias=True)
            )

        if pe_mode == "ape":
            self.pos_embedder = AbsolutePositionEmbedder(self.block_channels)

        self.input_layer = sp.SparseLinear(in_channels, self.block_channels)

        # *******************pre project block**************************
        self.build_project_layers(self.block_channels, emb_channels=model_channels,
                                  project_conv_block_num=self.project_conv_block_num,
                                  trans_block_num=self.project_trans_block_num,
                                  num_heads=num_heads, num_head_channels=num_head_channels, pe_mode=pe_mode)


        # *******************main block**************************
        block_num_heads = num_heads or model_channels // num_head_channels
        self.blocks = nn.ModuleList([
            ModulatedSparseTransformerBlock(
                model_channels,
                num_heads=block_num_heads,
                emb_channels=model_channels,
                mlp_ratio=self.mlp_ratio,
                attn_mode='full',
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                qk_rms_norm=self.qk_rms_norm,
                share_mod=self.share_mod,
                level_key=str('proj')
            )
            for _ in range(num_blocks)
        ])

        # *******************post conv block**************************
        model_channel, emb_channels = self.block_channels, model_channels
        self.project_post_conv_blocks = nn.ModuleList()
        for i in range(self.project_conv_block_num):
            cur_block = SparseResBlock3d(model_channel, emb_channels, out_channels=model_channel)
            self.project_post_conv_blocks.append(cur_block)

        # *******************cond_branch block**************************
        self.input_cond_layer = sp.SparseLinear(cond_in_channels, self.cond_block_channels[0])
        self.build_hier_condition_net(self.cond_block_channels, num_cond_trans_blocks, emb_channels=model_channels,
                                      num_heads=num_heads, num_head_channels=num_head_channels, pe_mode=pe_mode)


        if self.use_ada_layernorm:
            self.norm_out = AdaLayerNormContinuous(self.block_channels, emb_channels, elementwise_affine=False,
                                                   eps=1e-6)
        else:
            self.norm_out = LayerNorm32(self.block_channels, elementwise_affine=False, eps=1e-6)

        self.out_layer = sp.SparseLinear(self.block_channels, out_channels)

        self.initialize_weights()

    def build_project_layers(self, model_channel, emb_channels, project_conv_block_num, trans_block_num,
                                     num_heads, num_head_channels, pe_mode):

        # = self.block_channels[0], model_channels, self.project_block_num
        self.project_pre_blocks = nn.ModuleList([])
        for i in range(project_conv_block_num):
            cur_block = SparseResBlock3d(
                model_channel, emb_channels,
                out_channels=model_channel)
            self.project_pre_blocks.append(cur_block)

        self.project_pre_trans_blocks = nn.ModuleList()
        for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in \
                texture_block_attn_config(trans_block_num, 'full', self.window_size):
            cur_num_heads = num_heads or model_channel // num_head_channels
            cur_block = ModulatedSparseTransformerBlock(
                model_channel,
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
                level_key=str('proj')
            )
            self.project_pre_trans_blocks.append(cur_block)

    def build_hier_condition_net(self, model_channels, trans_blocks_nums,
                                 emb_channels, num_heads, num_head_channels, pe_mode):

        cur_in_channel = model_channels[0]

        if pe_mode == "ape":
            self.cond_pe = AbsolutePositionEmbedder(cur_in_channel)
        else:
            self.cond_pe = None

        self.cond_projec_conv_block = SparseResBlock3dWoModulated(cur_in_channel, out_channels=cur_in_channel)

        self.cond_encoder_trans_block_dict = nn.ModuleDict()
        self.cond_encoder_sample_block_dict = nn.ModuleDict()

        for cur_level_idx in range(self.cond_level_num):
            cur_in_channel = model_channels[cur_level_idx]
            cur_num_heads = num_heads or cur_in_channel // num_head_channels

            # if self.dropout_rate > 0 and cur_level_idx >= self.dropout_start_level:
            #     cur_dropout_rate = self.dropout_rate
            # else:
            #     cur_dropout_rate = 0.0

            cur_trans_block_num = trans_blocks_nums[cur_level_idx]
            cur_block_idx = 0
            # "windowed", window_size, None, window_size // 2 * (i % 2), None
            for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in \
                    texture_block_attn_config(cur_trans_block_num, self.cond_attn_modes[cur_level_idx], self.window_size):

                cur_block = ModulatedSparseTransformerBlock(
                    cur_in_channel,
                    num_heads=cur_num_heads,
                    emb_channels=emb_channels,
                    mlp_ratio=self.mlp_ratio,
                    attn_mode=attn_mode,
                    window_size=window_size,
                    dropout_rate=0.0,
                    shift_sequence=shift_sequence,
                    shift_window=shift_window,
                    serialize_mode=serialize_mode,
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode == "rope"),
                    qk_rms_norm=self.qk_rms_norm,
                    share_mod=self.share_mod,
                    use_modulated_tanh=self.use_modulated_tanh,
                    level_key='condattn_{}'.format(cur_level_idx)
                )
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                self.cond_encoder_trans_block_dict[cur_block_key] = cur_block

                cur_block_idx += 1

            do_sample = False
            if cur_level_idx < self.cond_level_num - 1:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx + 1
                cur_sample_key = 'down_{}to{}'.format(cur_start_idx, cur_end_idx)

                cur_sample_block = SparseResBlock3d(self.cond_block_channels[cur_start_idx], emb_channels,
                                                    self.cond_block_channels[cur_end_idx], downsample=True,
                                                    layer_key='condattn_{}'.format(cur_level_idx))
                self.cond_encoder_sample_block_dict[cur_sample_key] = cur_sample_block
                do_sample = True
            print(
                '[build_hier_condition_net]Sample type:{}   LayerIdx:{}   DoSample:{}   InChannels:{}  TransBlockNum:{} attnmode:{}'.format(
                    'down', cur_level_idx, do_sample, cur_in_channel, cur_trans_block_num,
                    self.cond_attn_modes[cur_level_idx]))

        if self.use_ada_layernorm:
            cond_norm_out = AdaLayerNormContinuous(self.cond_block_channels[-1], emb_channels,
                                                   elementwise_affine=False, eps=1e-6)
        else:
            cond_norm_out = LayerNorm32(self.cond_block_channels[-1], elementwise_affine=False, eps=1e-6)

        self.cond_norm = cond_norm_out
        self.cond_project = sp.SparseLinear(self.cond_block_channels[-1], self.block_channels)

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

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

            for block in self.project_pre_blocks:
                nn.init.constant_(block.emb_layers[adaLN_idx].weight, 0)
                nn.init.constant_(block.emb_layers[adaLN_idx].bias, 0)

            for block in self.project_post_conv_blocks:
                nn.init.constant_(block.emb_layers[adaLN_idx].weight, 0)
                nn.init.constant_(block.emb_layers[adaLN_idx].bias, 0)

            # for pre project layers
            for block in self.project_pre_trans_blocks:
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

            # for cond branchs
            for cur_key in self.cond_encoder_trans_block_dict:
                block = self.cond_encoder_trans_block_dict[cur_key]
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

            for cur_key in self.cond_encoder_sample_block_dict:
                block = self.cond_encoder_sample_block_dict[cur_key]
                if hasattr(block, 'adaLN_modulation'):
                    nn.init.constant_(block.emb_layers[adaLN_idx].weight, 0)
                    nn.init.constant_(block.emb_layers[adaLN_idx].bias, 0)
        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def build_ijk_index_mapping(self, input_sp_tensor):

        batch_size = input_sp_tensor.shape[0]

        mapping_dict = {}
        for cur_bidx in range(batch_size):
            cur_slice = input_sp_tensor.layout[cur_bidx]
            cur_xyz = input_sp_tensor.coords[cur_slice, 1:]
            cur_xyz_min = torch.min(cur_xyz, dim=0, keepdim=True)[0]
            cur_xyz_max = torch.max(cur_xyz, dim=0, keepdim=True)[0]
            cur_xyz_range = cur_xyz_max - cur_xyz_min + 1

            cur_yz_len = cur_xyz_range[0, 1] * cur_xyz_range[0, 2]
            cur_z_len = cur_xyz_range[0, 2]

            cur_mapping_len = cur_xyz_range[0, 0] * cur_xyz_range[0, 1] * cur_xyz_range[0, 2]
            cur_mapping_vec = torch.zeros((int(cur_mapping_len.item()),), dtype=torch.int32).to(cur_xyz.device) - 1

            cur_xyz_offset = cur_xyz - cur_xyz_min

            # Calculate linear indices
            cur_idxs = (cur_xyz_offset[:, 0] * cur_yz_len + cur_xyz_offset[:, 1] * cur_z_len + cur_xyz_offset[:,
                                                                                               2]).long()

            # Map voxel positions to their indices in the original array
            cur_mapping_vec[cur_idxs] = torch.arange(cur_xyz.shape[0], dtype=torch.int32, device=cur_xyz.device)
            cur_dict = {}
            cur_dict['offset'].append(cur_xyz_min)
            cur_dict['mapping_vec'].append(cur_mapping_vec)
            mapping_dict[cur_bidx] = cur_dict

        return mapping_dict

    def add_condition(self, input_cond, input_latent, cond_types=None):

        dense_cond = get_dense_attrs(input_cond, self.latent_resolution, cond_types=cond_types) # nhwtc, nxyzc

        latent_coords = input_latent.coords
        dense_feats = dense_cond[latent_coords[:, 0], latent_coords[:, 1], latent_coords[:, 2], latent_coords[:, 3], :]

        merge_feats = input_latent.feats + dense_feats

        latents = input_latent.replace(feats=merge_feats)
        return latents

    def cond_forward(self, cond, t_emb):
        cond = self.input_cond_layer(cond)
        cond = self.cond_projec_conv_block(cond)
        if self.cond_pe is not None:
            cond = cond + self.cond_pe(cond.coords[:, 1:]).type(cond.feats.dtype)

        for cur_level_idx in range(self.cond_level_num):

            for cur_block_idx in range(self.num_cond_trans_blocks[cur_level_idx]):
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                cond = self.cond_encoder_trans_block_dict[cur_block_key](cond, t_emb)

            # sample to next level
            if cur_level_idx < self.cond_level_num - 1:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx + 1
                cur_sample_key = 'down_{}to{}'.format(cur_start_idx, cur_end_idx)
                cond = self.cond_encoder_sample_block_dict[cur_sample_key](cond, t_emb)
                # if str(cond.feats.device) == 'cuda:0':
                #     print('CondEncoder.encoder_sample_block_dict:', cur_sample_key)

        if self.use_ada_layernorm:
            cond = self.cond_norm(cond, t_emb)
        else:
            cond_feats = self.cond_norm(cond.feats)
            cond = cond.replace(cond_feats)

        cond = self.cond_project(cond)
        return cond

    def forward(self, x: sp.SparseTensor, t: torch.Tensor, cond: torch.Tensor, cond_types: list[str]) -> sp.SparseTensor:
        h = self.input_layer(x)
        t_emb = self.t_embedder(t.to(h.feats.dtype))
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)

        for idx, block in enumerate(self.project_pre_blocks):
            h = block(h, t_emb)
            # print('self.project_pre_blocks:', idx)

        if self.pe_mode == "ape":
            h = h + self.pos_embedder(h.coords[:, 1:]).type(h.dtype)

        for block in self.project_pre_trans_blocks:
            h = block(h, t_emb)

        cond = self.cond_forward(cond, t_emb)
        sp_feat = self.add_condition(cond, h, cond_types=cond_types)  # cond_voxel_idxs only for level 1

        for block in self.blocks:
            sp_feat = block(sp_feat, t_emb)

        for block in self.project_post_conv_blocks:
            sp_feat = block(sp_feat, t_emb)

        if self.use_ada_layernorm:
            sp_feat = self.norm_out(sp_feat, t_emb)
        else:
            sp_feat = sp_feat.replace(self.norm_out(sp_feat.feats))

        sp_feat = self.out_layer(sp_feat)
        return sp_feat

