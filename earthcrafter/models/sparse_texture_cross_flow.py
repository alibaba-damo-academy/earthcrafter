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
from earthcrafter.modules.sparse.transformer.blocks import SparseTransformerBlock, SparseTransformerConditionCrossBlock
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


class SLatTextureFlowCrossModel(nn.Module):
    def __init__(
            self,
            resolution: int,
            in_channels: int,
            model_channels: int,
            cond_in_channels: int,
            cond_proj_channels: int,
            use_condition_branch: bool,
            out_channels: int,
            cond_pe_layer: int = 0,
            num_blocks: int = -1,
            num_heads: Optional[int] = None,
            num_head_channels: Optional[int] = 32,
            mlp_ratio: float = 4,
            patch_size: int = 2,
            project_block_num: int = 1,
            project_trans_num: int = 4,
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
            cond_window_size: Optional[int] = -1,
            dropout_rate: Optional[float] = 0.0,
            dropout_start_level: Optional[int] = 2,
            use_fp16: bool = False,
            use_checkpoint: bool = False,
            use_skip_connection: bool = True,
            share_mod: bool = False,
            qk_rms_norm: bool = False,
            qk_rms_norm_cross: bool = False,
            use_modulated_tanh: bool = False,
            use_main_branch_norm: bool = False,
            use_ada_layernorm: bool = False,
            sample_only: bool = False,
            out_init_zero: bool = True,
            use_cond_add: bool = False,
            sample_kernel_size: int = 3,
            pretrained_path: str = '',
    ):
        super().__init__()
        self.resolution = resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.cond_in_channels = cond_in_channels
        self.cond_proj_channels = cond_proj_channels
        self.num_cond_trans_blocks = num_cond_trans_blocks

        self.attn_modes = attn_modes
        self.window_size = window_size
        self.cond_window_size = window_size if cond_window_size <= 0 else cond_window_size
        self.out_channels = out_channels
        self.num_blocks = num_blocks
        self.project_block_num = project_block_num
        self.project_trans_num = project_trans_num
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
        self.out_init_zero = out_init_zero
        self.use_ada_layernorm = use_ada_layernorm

        self.use_condition_branch = use_condition_branch
        self.use_main_branch_norm = use_main_branch_norm
        self.sample_kernel_size = sample_kernel_size
        self.sample_only = sample_only
        self.level_num = len(self.block_channels)
        self.cond_pe_layer = cond_pe_layer
        self.use_cond_add = use_cond_add

        self.dropout_rate = dropout_rate
        self.dropout_start_level = dropout_start_level
        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(
                nn.SiLU(),
                nn.Linear(model_channels, 6 * model_channels, bias=True)
            )

        if pe_mode == "ape":
            self.pos_embedder = AbsolutePositionEmbedder(self.block_channels[0])

        self.input_layer = sp.SparseLinear(in_channels, self.block_channels[0])

        # *******************pre conv block**************************
        self.build_texture_project_layers(self.block_channels[0], emb_channels=model_channels,
                                          project_block_num=self.project_block_num,
                                          trans_block_num=self.project_trans_num,
                                          num_heads=num_heads, num_head_channels=num_head_channels, pe_mode=pe_mode)

        # *******************encoder part**************************
        self.build_texture_encoder_net(self.block_channels, num_conv_blocks, num_trans_blocks,
                                       emb_channels=model_channels, num_heads=num_heads,
                                       num_head_channels=num_head_channels, pe_mode=pe_mode)

        # *******************encoder part**************************
        self.build_texture_decoder_net(self.block_channels, num_conv_blocks, num_trans_blocks,
                                       emb_channels=model_channels, num_heads=num_heads,
                                       num_head_channels=num_head_channels, pe_mode=self.pe_mode)

        # *******************post conv block**************************
        model_channel, emb_channels = self.block_channels[0], model_channels
        self.project_post_blocks = nn.ModuleList([])
        for i in range(self.project_block_num):
            in_channel = model_channel
            cur_block = SparseResBlock3d(
                in_channel, emb_channels,
                out_channels=model_channel)
            self.project_post_blocks.append(cur_block)

        # *******************cond_branch block**************************
        if self.use_condition_branch:
            self.input_cond_layer = sp.SparseLinear(cond_in_channels, self.block_channels[0])
            self.build_hier_condition_net(self.block_channels, num_cond_trans_blocks, emb_channels=model_channels,
                                          num_heads=num_heads, num_head_channels=num_head_channels, pe_mode=pe_mode)

            # self.build_condition_net(self.block_channels[0], num_cond_trans_blocks[0], num_heads=num_heads,
            #                          num_head_channels=num_head_channels, pe_mode=pe_mode)
        else:
            self.input_cond_layer = None
            print('[TextureFlow3] doesn\'t not use condition branch')

        if self.use_ada_layernorm:
            self.norm_out = AdaLayerNormContinuous(self.block_channels[0], emb_channels, elementwise_affine=False,
                                                   eps=1e-6)
        else:
            self.norm_out = LayerNorm32(self.block_channels[0], elementwise_affine=False, eps=1e-6)

        self.out_layer = sp.SparseLinear(self.block_channels[0], out_channels)

        self.initialize_weights()

    def build_texture_project_layers(self, model_channel, emb_channels, project_block_num, trans_block_num,
                                     num_heads, num_head_channels, pe_mode):

        # = self.block_channels[0], model_channels, self.project_block_num
        self.project_pre_blocks = nn.ModuleList([])
        for i in range(project_block_num):
            cur_block = SparseResBlock3d(
                model_channel, emb_channels,
                out_channels=model_channel)
            self.project_pre_blocks.append(cur_block)

        self.project_pre_trans_blocks = nn.ModuleList()
        for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in \
                texture_block_attn_config(trans_block_num, 'swin', self.window_size):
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
                use_modulated_tanh=self.use_modulated_tanh,
                level_key=str('proj')
            )
            self.project_pre_trans_blocks.append(cur_block)

    def build_texture_encoder_net(self, model_channels, conv_block_nums, trans_blocks_nums,
                                  emb_channels, num_heads, num_head_channels, pe_mode):

        self.encoder_conv_block_dict = nn.ModuleDict()
        self.encoder_trans_block_dict = nn.ModuleDict()
        self.encoder_sample_block_dict = nn.ModuleDict()
        self.encoder_norm_layer_dict = nn.ModuleDict()

        for cur_level_idx in range(self.level_num):
            cur_in_channel = model_channels[cur_level_idx]
            cur_num_heads = num_heads or cur_in_channel // num_head_channels

            for i in range(conv_block_nums[cur_level_idx]):
                cur_block = SparseResBlock3d(
                    cur_in_channel,
                    emb_channels,
                    out_channels=cur_in_channel,
                )
                cur_block_key = 'conv{}_block{}'.format(cur_level_idx, i)
                self.encoder_conv_block_dict[cur_block_key] = cur_block

            if self.dropout_rate > 0 and cur_level_idx >= self.dropout_start_level:
                cur_dropout_rate = self.dropout_rate
            else:
                cur_dropout_rate = 0.0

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
                    dropout_rate=cur_dropout_rate,
                    use_main_branch_norm=use_main_branch_norm,
                    use_modulated_tanh=self.use_modulated_tanh,
                    level_key=str(cur_level_idx)
                )
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                self.encoder_trans_block_dict[cur_block_key] = cur_block

                cur_block_idx += 1

            do_sample = False
            if cur_level_idx < self.level_num - 1:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx + 1
                cur_sample_key = 'down_{}to{}'.format(cur_start_idx, cur_end_idx)

                cur_sample_block = SparseResBlock3d(self.block_channels[cur_start_idx], emb_channels,
                                                    self.block_channels[cur_end_idx], downsample=True,
                                                    dropout_rate=cur_dropout_rate,
                                                    layer_key='{}'.format(cur_level_idx))
                self.encoder_sample_block_dict[cur_sample_key] = cur_sample_block
                do_sample = True

            if self.use_cond_add:
                cur_cond_main_norm_key = 'main_norm_l{}'.format(cur_level_idx)
                cur_main_norm = LayerNorm32(model_channels[cur_level_idx], elementwise_affine=True, eps=1e-6)
                self.encoder_norm_layer_dict[cur_cond_main_norm_key] = cur_main_norm

            print(
                '[build_texture_encoder_net]Sample type:{}   LayerIdx:{}   DoSample:{}   InChannels:{}   ConvBlockNum:{}   TransBlockNum:{} attnmode:{}'.format(
                    'down', cur_level_idx, do_sample, cur_in_channel, conv_block_nums[cur_level_idx],
                    cur_trans_block_num, self.attn_modes[cur_level_idx]))

    def build_texture_decoder_net(self, model_channels, conv_block_nums, trans_blocks_nums,
                                  emb_channels, num_heads, num_head_channels, pe_mode):

        self.decoder_conv_block_dict = nn.ModuleDict()
        self.decoder_trans_block_dict = nn.ModuleDict()
        self.decoder_sample_block_dict = nn.ModuleDict()
        # self.decoder_cat_project_dict = nn.ModuleDict()

        for cur_level_idx in range(self.level_num):
            cur_level_idx = self.level_num - 1 - cur_level_idx  # reverse order:3,2,1,0

            cur_in_channel = model_channels[cur_level_idx]
            cur_num_heads = num_heads or cur_in_channel // num_head_channels

            if self.dropout_rate > 0 and cur_level_idx >= self.dropout_start_level:
                cur_dropout_rate = self.dropout_rate
            else:
                cur_dropout_rate = 0.0

            for i in range(conv_block_nums[cur_level_idx]):
                cur_block = SparseResBlock3d(
                    cur_in_channel,
                    emb_channels,
                    dropout_rate=cur_dropout_rate)
                cur_block_key = 'conv{}_block{}'.format(cur_level_idx, i)
                self.decoder_conv_block_dict[cur_block_key] = cur_block

            cur_trans_block_num = trans_blocks_nums[cur_level_idx]
            cur_block_idx = 0
            # "windowed", window_size, None, window_size // 2 * (i % 2), None
            for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in \
                    texture_block_attn_config(cur_trans_block_num, self.attn_modes[cur_level_idx], self.window_size):
                cur_trans_in_channel = cur_in_channel
                cur_block = ModulatedSparseTransformerBlock(
                    cur_trans_in_channel,
                    num_heads=cur_num_heads,
                    emb_channels=emb_channels,
                    mlp_ratio=self.mlp_ratio,
                    attn_mode=attn_mode,
                    window_size=window_size,
                    dropout_rate=cur_dropout_rate,
                    shift_sequence=shift_sequence,
                    shift_window=shift_window,
                    serialize_mode=serialize_mode,
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode == "rope"),
                    qk_rms_norm=self.qk_rms_norm,
                    share_mod=self.share_mod,
                    use_modulated_tanh=self.use_modulated_tanh,
                    level_key=str(cur_level_idx)
                )
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                self.decoder_trans_block_dict[cur_block_key] = cur_block

                cur_block_idx += 1

            # down sample part
            do_sample = False
            if cur_level_idx > 0:  # execute up_sample at upper level
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx - 1

                cur_sample_block = SparseResBlock3d(model_channels[cur_start_idx], emb_channels,
                                                    model_channels[cur_end_idx],
                                                    dropout_rate=cur_dropout_rate,
                                                    upsample=True, layer_key='{}'.format(cur_end_idx))

                cur_sample_key = 'up_{}to{}'.format(cur_start_idx, cur_end_idx)
                self.decoder_sample_block_dict[cur_sample_key] = cur_sample_block

                # proj_layer = sp.SparseLinear(model_channels[cur_end_idx] * 2, model_channels[cur_end_idx])
                # self.decoder_cat_project_dict['proj_l{}'.format(cur_end_idx)] = proj_layer
                do_sample = True

            print(
                '[build_texture_decoder_net]Sample type:{}   LayerIdx:{}   DoSample:{}   InChannels:{}   ConvBlockNum:{}   TransBlockNum:{} attnmode:{}'.format(
                    'Up', cur_level_idx, do_sample, cur_in_channel, conv_block_nums[cur_level_idx], cur_trans_block_num,
                    self.attn_modes[cur_level_idx]))

    def build_hier_condition_net(self, model_channels, trans_blocks_nums,
                                 emb_channels, num_heads, num_head_channels, pe_mode):

        cur_in_channel = model_channels[0]

        if pe_mode == "ape":
            self.cond_pe = AbsolutePositionEmbedder(model_channels[self.cond_pe_layer])
        else:
            self.cond_pe = None

        self.cond_projec_conv_block = SparseResBlock3dWoModulated(cur_in_channel, out_channels=cur_in_channel)

        self.cond_encoder_trans_block_dict = nn.ModuleDict()
        self.cond_encoder_sample_block_dict = nn.ModuleDict()
        self.cond_encoder_project_dict = nn.ModuleDict()
        self.cond_pre_cross_dict = nn.ModuleDict()
        self.cond_post_cross_dict = nn.ModuleDict()

        for cur_level_idx in range(self.level_num):
            cur_in_channel = model_channels[cur_level_idx]
            cur_num_heads = num_heads or cur_in_channel // num_head_channels

            if self.dropout_rate > 0 and cur_level_idx >= self.dropout_start_level:
                cur_dropout_rate = self.dropout_rate
            else:
                cur_dropout_rate = 0.0

            cur_trans_block_num = trans_blocks_nums[cur_level_idx]
            cur_block_idx = 0
            # "windowed", window_size, None, window_size // 2 * (i % 2), None
            for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in \
                    texture_block_attn_config(cur_trans_block_num, self.attn_modes[cur_level_idx], self.cond_window_size):

                if self.use_main_branch_norm:
                    use_main_branch_norm = True if cur_block_idx == (cur_trans_block_num - 1) else False  # last conv do main norm
                else:
                    use_main_branch_norm = False

                cur_block = ModulatedSparseTransformerBlock(
                    cur_in_channel,
                    num_heads=cur_num_heads,
                    emb_channels=emb_channels,
                    mlp_ratio=self.mlp_ratio,
                    attn_mode=attn_mode,
                    window_size=window_size,
                    dropout_rate=cur_dropout_rate,
                    shift_sequence=shift_sequence,
                    shift_window=shift_window,
                    serialize_mode=serialize_mode,
                    use_checkpoint=self.use_checkpoint,
                    use_rope=(pe_mode == "rope"),
                    qk_rms_norm=self.qk_rms_norm,
                    share_mod=self.share_mod,
                    use_main_branch_norm=use_main_branch_norm,
                    use_modulated_tanh=self.use_modulated_tanh,
                    level_key='condattn_{}'.format(cur_level_idx)
                )
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                self.cond_encoder_trans_block_dict[cur_block_key] = cur_block

                cur_block_idx += 1

            if cur_level_idx >= self.level_num - 2:  #
                if self.use_ada_layernorm:
                    cond_norm_out = AdaLayerNormContinuous(self.block_channels[cur_level_idx],
                                                           emb_channels,
                                                           elementwise_affine=False, eps=1e-6)
                else:
                    cond_norm_out = LayerNorm32(self.block_channels[cur_level_idx], elementwise_affine=False, eps=1e-6)

                cond_out_layer = sp.SparseLinear(self.block_channels[cur_level_idx], self.block_channels[cur_level_idx])
                cur_norm_key = 'cond_norm_l{}'.format(cur_level_idx)
                cur_out_key = 'cond_out_l{}'.format(cur_level_idx)
                self.cond_encoder_project_dict[cur_norm_key] = cond_norm_out
                self.cond_encoder_project_dict[cur_out_key] = cond_out_layer

                cur_pre_cross = SparseTransformerConditionCrossBlock(self.block_channels[cur_level_idx],
                                                                     self.block_channels[cur_level_idx],
                                                                     num_heads=self.num_heads)
                cur_pre_cross_key = 'pre_cross_l{}'.format(cur_level_idx)
                self.cond_pre_cross_dict[cur_pre_cross_key] = cur_pre_cross

                if not self.use_cond_add:
                    cur_pe_proj_key = 'cond_pe_proj_l{}'.format(cur_level_idx)
                    self.cond_encoder_project_dict[cur_pe_proj_key] = nn.Linear(self.block_channels[0],
                                                                                self.block_channels[cur_level_idx])

                    cur_main_pe_proj_key = 'main_pe_proj_l{}'.format(cur_level_idx)
                    self.cond_pre_cross_dict[cur_main_pe_proj_key] = nn.Linear(self.block_channels[0], self.block_channels[cur_level_idx])

                if cur_level_idx > self.level_num - 2:  #
                    cur_post_cross = SparseTransformerConditionCrossBlock(self.block_channels[cur_level_idx],
                                                                          self.block_channels[cur_level_idx],
                                                                          num_heads=self.num_heads)
                    cur_post_cross_key = 'post_cross_l{}'.format(cur_level_idx)

                    self.cond_post_cross_dict[cur_post_cross_key] = cur_post_cross

            do_sample = False
            if cur_level_idx < self.level_num - 1:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx + 1
                cur_sample_key = 'down_{}to{}'.format(cur_start_idx, cur_end_idx)

                cur_sample_block = SparseResBlock3d(self.block_channels[cur_start_idx], emb_channels,
                                                    self.block_channels[cur_end_idx], downsample=True,
                                                    dropout_rate=cur_dropout_rate,
                                                    layer_key='condattn_{}'.format(cur_level_idx))
                self.cond_encoder_sample_block_dict[cur_sample_key] = cur_sample_block
                do_sample = True
            print(
                '[build_hier_condition_net]Sample type:{}   LayerIdx:{}   DoSample:{}   InChannels:{}  TransBlockNum:{} attnmode:{}'.format(
                    'down', cur_level_idx, do_sample, cur_in_channel, cur_trans_block_num,
                    self.attn_modes[cur_level_idx]))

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
                    '[build_condition_net] encoder block_idx:{}  use_conv_residual:{}'.format(cur_block_idx,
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
                level_key='cond_l0',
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
            adaLN_idx = -1

            for block in self.project_pre_blocks:
                nn.init.constant_(block.emb_layers[adaLN_idx].weight, 0)
                nn.init.constant_(block.emb_layers[adaLN_idx].bias, 0)

            # for pre project layers
            for block in self.project_pre_trans_blocks:
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

            for block in self.project_post_blocks:
                nn.init.constant_(block.emb_layers[adaLN_idx].weight, 0)
                nn.init.constant_(block.emb_layers[adaLN_idx].bias, 0)

            for cur_key in self.encoder_trans_block_dict:
                block = self.encoder_trans_block_dict[cur_key]
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

            for cur_key in self.encoder_conv_block_dict:
                block = self.encoder_conv_block_dict[cur_key]
                nn.init.constant_(block.emb_layers[adaLN_idx].weight, 0)
                nn.init.constant_(block.emb_layers[adaLN_idx].bias, 0)

            for cur_key in self.encoder_sample_block_dict:
                block = self.encoder_sample_block_dict[cur_key]
                if hasattr(block, 'adaLN_modulation'):
                    nn.init.constant_(block.emb_layers[adaLN_idx].weight, 0)
                    nn.init.constant_(block.emb_layers[adaLN_idx].bias, 0)

            for cur_key in self.decoder_trans_block_dict:
                block = self.decoder_trans_block_dict[cur_key]
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
                nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

            for cur_key in self.decoder_conv_block_dict:
                block = self.decoder_conv_block_dict[cur_key]
                nn.init.constant_(block.emb_layers[adaLN_idx].weight, 0)
                nn.init.constant_(block.emb_layers[adaLN_idx].bias, 0)

            for cur_key in self.decoder_sample_block_dict:
                block = self.decoder_sample_block_dict[cur_key]
                if hasattr(block, 'adaLN_modulation'):
                    nn.init.constant_(block.emb_layers[adaLN_idx].weight, 0)
                    nn.init.constant_(block.emb_layers[adaLN_idx].bias, 0)

            if self.use_condition_branch:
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

    def add_condition(self, input_cond, input_latent, cond_voxel_idxs=None):

        assert input_cond.shape[0] == input_latent.shape[0]

        if cond_voxel_idxs is not None:
            assert input_latent.shape[0] == len(cond_voxel_idxs)
            mapping_list = None
            merge_datas = []
            for cur_bidx in range(len(cond_voxel_idxs)):
                cur_voxel_idxs = cond_voxel_idxs[cur_bidx]
                cur_cond_slice = input_cond.layout[cur_bidx]
                cur_latent_slice = input_latent.layout[cur_bidx]
                cur_merge_feat = input_latent.feats[cur_latent_slice, :]
                cur_slice_num = cur_cond_slice.stop - cur_cond_slice.start
                if cur_slice_num < 1:
                    merge_datas.append(cur_merge_feat)
                    continue

                cur_cond_feat = input_cond.feats[cur_cond_slice, :]
                assert cur_voxel_idxs.shape[0] == cur_cond_feat.shape[0]
                if cur_slice_num == 1:
                    cur_cond_feat = cur_cond_feat * 0
                cur_merge_cond_data = cur_merge_feat[cur_voxel_idxs] + cur_cond_feat
                cur_merge_feat[cur_voxel_idxs] = cur_merge_cond_data
                merge_datas.append(cur_merge_feat)
        else:
            mapping_list = build_ijk_index_mapping(input_latent)  # for each level
            merge_datas = []
            for cur_bidx in range(len(mapping_list)):  # for each item
                cur_cond_slice = input_cond.layout[cur_bidx]
                cur_latent_slice = input_latent.layout[cur_bidx]
                cur_latent_feats = input_latent.feats[cur_latent_slice]

                cur_slice_num = cur_cond_slice.stop - cur_cond_slice.start
                if cur_slice_num < 1:
                    merge_datas.append(cur_latent_feats)
                    continue

                cur_cond_ijk = input_cond.coords[cur_cond_slice, 1:]
                cur_cond_feats = input_cond.feats[cur_cond_slice]

                cur_mapping_idxs = ijk_to_index(mapping_list[cur_bidx], cur_cond_ijk)
                cur_valid_mask = cur_mapping_idxs > -1

                cur_valid_idxs = cur_mapping_idxs[cur_valid_mask]
                cur_valid_feats = cur_cond_feats[cur_valid_mask]

                if cur_slice_num == 1:
                    cur_valid_feats = cur_valid_feats * 0

                cur_latent_feats[cur_valid_idxs] = cur_latent_feats[cur_valid_idxs] + cur_valid_feats
                merge_datas.append(cur_latent_feats)

        add_tensor = input_latent.replace(feats=torch.cat(merge_datas, dim=0))
        return add_tensor, mapping_list

    def forward(self, x: sp.SparseTensor, t: torch.Tensor, cond: torch.Tensor, cond_voxel_idxs=None) -> sp.SparseTensor:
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

        cond_level_feats = []
        if cond is not None and self.use_condition_branch:
            cond = self.input_cond_layer(cond)
            cond = self.cond_projec_conv_block(cond)

            for cur_level_idx in range(self.level_num):

                if self.cond_pe_layer == cur_level_idx:
                    cond = cond + self.cond_pe(cond.coords[:, 1:]).type(cond.feats.dtype)

                for cur_block_idx in range(self.num_cond_trans_blocks[cur_level_idx]):
                    cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                    cond = self.cond_encoder_trans_block_dict[cur_block_key](cond, t_emb)
                    # if str(cond.feats.device) == 'cuda:0':
                    #     print('CondEncoder.num_trans_blocks:', cur_block_key)

                cond_out = None
                if cur_level_idx >= self.level_num - 2:
                    cur_norm_key = 'cond_norm_l{}'.format(cur_level_idx)
                    cur_out_key = 'cond_out_l{}'.format(cur_level_idx)
                    if self.use_ada_layernorm:
                        cond_out = self.cond_encoder_project_dict[cur_norm_key](cond, t_emb)
                    else:
                        cond_feats = self.cond_encoder_project_dict[cur_norm_key](cond.feats)
                        cond_out = cond.replace(cond_feats)

                    cond_out = self.cond_encoder_project_dict[cur_out_key](cond_out)
                    
                    if not self.use_cond_add:
                        cur_pe_proj_key = 'cond_pe_proj_l{}'.format(cur_level_idx)
                        cond_pe = self.cond_encoder_project_dict[cur_pe_proj_key](self.pos_embedder(cond_out.coords[:, 1:]).type(cond.feats.dtype))
                        cond_out = cond_out + cond_pe

                cond_level_feats.append(cond_out)
                # sample to next level
                if cur_level_idx < self.level_num - 1:
                    cur_start_idx = cur_level_idx
                    cur_end_idx = cur_level_idx + 1
                    cur_sample_key = 'down_{}to{}'.format(cur_start_idx, cur_end_idx)
                    cond = self.cond_encoder_sample_block_dict[cur_sample_key](cond, t_emb)
                    # if str(cond.feats.device) == 'cuda:0':
                    #     print('CondEncoder.encoder_sample_block_dict:', cur_sample_key)

            # # for cur_idx, block in enumerate(self.cond_blocks):
            # #     cond = block(cond)
            # h, _ = self.add_condition(cond_level_feats[0], h,
            #                           cond_voxel_idxs=cond_voxel_idxs)  # cond_voxel_idxs only for level 1

        sp_feat = h
        level_feats = []
        for cur_level_idx in range(self.level_num):

            if self.use_cond_add:
                if cur_level_idx >= self.level_num - 2:
                    cur_cond = cond_level_feats[cur_level_idx]
                    sp_feat, _ = self.add_condition(cur_cond, sp_feat, cond_voxel_idxs=None)

                    cur_cond_main_norm_key = 'main_norm_l{}'.format(cur_level_idx)
                    sp_feat = sp_feat.replace(feats=self.encoder_norm_layer_dict[cur_cond_main_norm_key](sp_feat.feats))

                    cur_pre_cross_key = 'pre_cross_l{}'.format(cur_level_idx)
                    sp_feat = self.cond_pre_cross_dict[cur_pre_cross_key](sp_feat, cur_cond)
                else:
                    cur_cond_main_norm_key = 'main_norm_l{}'.format(cur_level_idx)
                    sp_feat = sp_feat.replace(feats=self.encoder_norm_layer_dict[cur_cond_main_norm_key](sp_feat.feats))
            else:
                if cur_level_idx >= self.level_num - 2:
                    cur_cond = cond_level_feats[cur_level_idx]
                    cur_pre_cross_key = 'pre_cross_l{}'.format(cur_level_idx)

                    cur_pe_proj_key = 'main_pe_proj_l{}'.format(cur_level_idx)
                    sp_feat_pe = self.cond_pre_cross_dict[cur_pe_proj_key](self.pos_embedder(sp_feat.coords[:, 1:]).type(cur_cond.feats.dtype))
                    sp_feat = sp_feat + sp_feat_pe

                    sp_feat = self.cond_pre_cross_dict[cur_pre_cross_key](sp_feat, cur_cond)

            for cur_block_idx in range(self.num_conv_blocks[cur_level_idx]):
                cur_block_key = 'conv{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.encoder_conv_block_dict[cur_block_key](sp_feat, t_emb)
                # if str(sp_feat.feats.device) == 'cuda:0':
                #     print('Encoder.num_conv_blocks:', cur_block_key)

            for cur_block_idx in range(self.num_trans_blocks[cur_level_idx]):
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.encoder_trans_block_dict[cur_block_key](sp_feat, t_emb)
                # if str(sp_feat.feats.device) == 'cuda:0':
                #     print('Encoder.num_trans_blocks:', cur_block_key)

            level_feats.append(sp_feat)
            # sample to next level
            if cur_level_idx < self.level_num - 1:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx + 1
                cur_sample_key = 'down_{}to{}'.format(cur_start_idx, cur_end_idx)
                # cur_scale = 2**cur_start_idx
                # sp_feat = sp.SparseTensor(feats=sp_feat.feats, coords=sp_feat.coords, shape=sp_feat.shape,
                # layout=sp_feat.layout, scale=(cur_scale, cur_scale, cur_scale))
                sp_feat = self.encoder_sample_block_dict[cur_sample_key](sp_feat, t_emb)  # do down sample

                # if len(cond_level_feats) > 0:
                #     sp_feat, _ = self.add_condition(cond_level_feats[cur_level_idx + 1], sp_feat, cond_voxel_idxs=None)

                # if str(sp_feat.feats.device) == 'cuda:0':
                #     print('Encoder.encoder_sample_block_dict:', cur_sample_key)

        # decoder
        for cur_src_idx in range(self.level_num):
            cur_level_idx = self.level_num - 1 - cur_src_idx  # reverse order:3,2,1,0

            if cur_level_idx > self.level_num - 2:
                cur_cond = cond_level_feats[cur_level_idx]
                cur_post_cross_key = 'post_cross_l{}'.format(cur_level_idx)
                sp_feat = self.cond_post_cross_dict[cur_post_cross_key](sp_feat, cur_cond)

            for cur_block_idx in range(self.num_trans_blocks[cur_level_idx]):
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.decoder_trans_block_dict[cur_block_key](sp_feat, t_emb)

            for cur_block_idx in range(self.num_conv_blocks[cur_level_idx]):
                cur_block_key = 'conv{}_block{}'.format(cur_level_idx, cur_block_idx)
                sp_feat = self.decoder_conv_block_dict[cur_block_key](sp_feat, t_emb)
                # print('Decoder.decoder_conv_block_dict:', cur_block_key)

            if cur_level_idx > 0:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx - 1
                cur_sample_key = 'up_{}to{}'.format(cur_start_idx, cur_end_idx)
                sp_feat = self.decoder_sample_block_dict[cur_sample_key](sp_feat, t_emb)
                # print('Decoder.decoder_sample_block_dict:', cur_sample_key)

                sp_feat = sp_feat + level_feats[cur_end_idx]
                # sp_feat = sp_feat.clone()
                # sp_feat = sp_feat.replace(torch.cat([sp_feat.feats, level_feats[cur_end_idx].feats], dim=1))
                # sp_feat = self.decoder_cat_project_dict['proj_l{}'.format(cur_end_idx)](sp_feat)

        for block in self.project_post_blocks:
            # if self.use_skip_connection:
            #     x.data.jdata = torch.cat([x.data.jdata, skip_vdb.data.jdata], dim=1)
            sp_feat = block(sp_feat, t_emb)

        if self.use_ada_layernorm:
            sp_feat = self.norm_out(sp_feat, t_emb)
        else:
            sp_feat = sp_feat.replace(self.norm_out(sp_feat.feats))

        sp_feat = self.out_layer(sp_feat)
        return sp_feat

