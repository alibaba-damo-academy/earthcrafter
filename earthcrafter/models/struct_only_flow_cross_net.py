from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from ..modules import sparse as sp
from ..modules.utils import zero_module
from ..modules.norm import LayerNorm32, GroupNorm32, ChannelLayerNorm32
from ..modules.utils import convert_module_to_f16, convert_module_to_f32
from ..modules.transformer import AbsolutePositionEmbedder, ModulatedTransformerBlock
from ..modules.spatial import patchify, unpatchify
from earthcrafter.modules.norm import AdaLayerNormContinuous

from earthcrafter.modules.sparse.transformer.modulated import ModulatedSparseTransformerBlock
from earthcrafter.modules.sparse.transformer.blocks import SparseTransformerConditionCrossBlock


def struct_block_attn_config(num_blocks, attn_mode, window_size):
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


def norm_layer(norm_type: str, *args, **kwargs) -> nn.Module:
    """
    Return a normalization layer.
    """
    if norm_type == "group":
        return GroupNorm32(32, *args, **kwargs)
    elif norm_type == "layer":
        return ChannelLayerNorm32(*args, **kwargs)
    else:
        raise ValueError(f"Invalid norm type {norm_type}")


def get_dense_attrs(sp_tensor, res: int, cond_types):
    batch_size = sp_tensor.shape[0]
    F = sp_tensor.feats.shape[-1]
    dense_attrs = torch.zeros([batch_size] + [res] * 3 + [F], device=sp_tensor.feats.device,
                              dtype=sp_tensor.feats.dtype)
    # base_stride = res // 4
    # extend_zcoords = [base_stride, base_stride * 2, base_stride * 3]  # 32/4*1...
    for cur_bidx, cur_cond_type in enumerate(cond_types):
        cur_slice = sp_tensor.layout[cur_bidx]
        cur_coords = sp_tensor.coords[cur_slice, :].clone()
        cur_feat = sp_tensor.feats[cur_slice, :]

        if cur_cond_type in ['un-cond', 'semantic-cond']:  # those two conds only contrain z==0, extent to z=[8, 16, 24]
            cur_feat = cur_feat.unsqueeze(1).repeat(1, res, 1)
            dense_attrs[cur_coords[:, 0], cur_coords[:, 1], cur_coords[:, 2], :, :] = cur_feat
        else:
            dense_attrs[cur_coords[:, 0], cur_coords[:, 1], cur_coords[:, 2], cur_coords[:, 3], :] = cur_feat

    dense_attrs = dense_attrs.permute(0, 4, 1, 2, 3)
    return dense_attrs

class ResBlock3d(nn.Module):
    def __init__(
            self,
            channels: int,
            out_channels: Optional[int] = None,
            norm_type: Literal["group", "layer"] = "layer",
    ):
        super().__init__()
        self.channels = channels
        self.out_channels = out_channels or channels

        self.norm1 = norm_layer(norm_type, channels)
        self.norm2 = norm_layer(norm_type, self.out_channels)
        self.conv1 = nn.Conv3d(channels, self.out_channels, 3, padding=1)
        self.conv2 = zero_module(nn.Conv3d(self.out_channels, self.out_channels, 3, padding=1))
        self.skip_connection = nn.Conv3d(channels, self.out_channels,
                                         1) if channels != self.out_channels else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm1(x)
        h = F.silu(h)
        h = self.conv1(h)
        h = self.norm2(h)
        h = F.silu(h)
        h = self.conv2(h)
        h = h + self.skip_connection(x)
        return h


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


class TimestepEmbedder(nn.Module):
    """
    Embeds scalar timesteps into vector representations.
    """

    def __init__(self, hidden_size, frequency_embedding_size=256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_embedding_size, hidden_size, bias=True),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size, bias=True),
        )
        self.frequency_embedding_size = frequency_embedding_size

    @staticmethod
    def timestep_embedding(t, dim, max_period=10000):
        """
        Create sinusoidal timestep embeddings.

        Args:
            t: a 1-D Tensor of N indices, one per batch element.
                These may be fractional.
            dim: the dimension of the output.
            max_period: controls the minimum frequency of the embeddings.

        Returns:
            an (N, D) Tensor of positional embeddings.
        """
        # https://github.com/openai/glide-text2im/blob/main/glide_text2im/nn.py
        half = dim // 2
        freqs = torch.exp(
            -np.log(max_period) * torch.arange(start=0, end=half, dtype=torch.float32) / half
        ).to(device=t.device)
        args = t[:, None].float() * freqs[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t):
        t_freq = self.timestep_embedding(t, self.frequency_embedding_size).to(t.dtype)
        t_emb = self.mlp(t_freq)
        return t_emb


class DenseStructNet(nn.Module):
    def __init__(
            self,
            latent_resolution: int,
            num_blocks: int,
            model_channels: int,
            in_channels: int = 1,
            out_channels: int = 1,
            pre_num_blocks: int = 2,
            cross_stride: int = 10,
            num_pre_conv_blocks: int = 1,
            pe_mode: Literal["ape", "rope"] = "ape",
            num_heads: Optional[int] = None,
            num_head_channels: Optional[int] = 64,
            mlp_ratio: float = 4,
            patch_size: int = 2,
            use_fp16: bool = False,
            use_checkpoint: bool = False,
            share_mod: bool = False,
            qk_rms_norm: bool = True,
            qk_rms_norm_cross: bool = False,
            use_ada_layernorm: bool = False,
            use_cond_add: bool = False,
            device=None
    ):
        super().__init__()

        self.latent_resolution = latent_resolution
        self.in_channels = in_channels
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_blocks = num_blocks

        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.patch_size = patch_size
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.use_ada_layernorm = use_ada_layernorm

        self.min_valid_rate = 1.0 / self.latent_resolution
        self.cross_stride = cross_stride
        self.use_cond_add = use_cond_add
        if self.use_cond_add:
            self.add_layer_norm = nn.LayerNorm(normalized_shape=model_channels, eps=1e-5, elementwise_affine=True)

        pre_channels = model_channels // (patch_size**3)
        self.input_layer = nn.Conv3d(self.in_channels, pre_channels, 1, padding=0)

        if pe_mode == "ape":
            pos_embedder = AbsolutePositionEmbedder(pre_channels, 3)
            coords = torch.meshgrid(
                *[torch.arange(res, device=self.device) for res in [latent_resolution] * 3],
                indexing='ij')
            coords = torch.stack(coords, dim=-1).reshape(-1, 3)
            pos_emb = pos_embedder(coords).reshape(1, latent_resolution, latent_resolution, latent_resolution, pre_channels)
            pos_emb = pos_emb.permute(0, 4, 1, 2, 3).contiguous()
            self.register_buffer("pos_emb", pos_emb) #dense*pre_channel

            pos_emb = patchify(pos_emb, self.patch_size)
            pos_emb = pos_emb.view(*pos_emb.shape[:2], -1).permute(0, 2, 1).contiguous()
            self.register_buffer("cond_pos_emb", pos_emb) #dense*pre_channel

            cond_latent_resolution = latent_resolution // 2
            coords = torch.meshgrid(*[torch.arange(res, device=self.device) for res in [cond_latent_resolution] * 3], indexing='ij')
            coords = torch.stack(coords, dim=-1).reshape(-1, 3)
            spares_coords = torch.zeros((coords.shape[0], 1), dtype=torch.int32).to(coords)
            spares_coords = torch.cat([spares_coords, coords], dim=-1).to(torch.int32)
            self.register_buffer("spares_coords", spares_coords) #dense*pre_channel, nhwtc

        self.pre_conv_blocks = nn.ModuleList([ResBlock3d(pre_channels) for _ in range(num_pre_conv_blocks)])

        self.pre_blocks = nn.ModuleList([
            ModulatedTransformerBlock(
                model_channels,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                attn_mode='full',
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                share_mod=share_mod,
                qk_rms_norm=self.qk_rms_norm,
            )
            for _ in range(pre_num_blocks)
        ])

        self.blocks = nn.ModuleList()
        self.cond_cross_blocks = nn.ModuleList()
        for cur_idx in range(num_blocks):
            cur_block = ModulatedTransformerBlock(
                model_channels,
                num_heads=self.num_heads,
                mlp_ratio=self.mlp_ratio,
                attn_mode='full',
                use_checkpoint=self.use_checkpoint,
                use_rope=(pe_mode == "rope"),
                share_mod=share_mod,
                qk_rms_norm=self.qk_rms_norm,
            )
            self.blocks.append(cur_block)

            if cur_idx % self.cross_stride == 0 and cur_idx < (num_blocks - 1 - self.cross_stride):
                cur_cond_cross = SparseTransformerConditionCrossBlock(model_channels, model_channels, num_heads=self.num_heads)
                self.cond_cross_blocks.append(cur_cond_cross)

        self.cond_pe_project = nn.Linear(pre_channels, model_channels)

        self.cond_block = ModulatedTransformerBlock(
            model_channels,
            num_heads=self.num_heads,
            mlp_ratio=self.mlp_ratio,
            attn_mode='full',
            use_checkpoint=self.use_checkpoint,
            use_rope=(pe_mode == "rope"),
            share_mod=share_mod,
            qk_rms_norm=self.qk_rms_norm,
        )

        # if self.use_ada_layernorm:
        #     self.norm_out = AdaLayerNormContinuous(model_channels, model_channels, elementwise_affine=False, eps=1e-6)
        # else:
        #     self.norm_out = LayerNorm32(model_channels, elementwise_affine=False, eps=1e-6)

        patch_cube_num = patch_size ** 3
        self.dense_out_layer = nn.Linear(model_channels, self.out_channels * patch_cube_num)

    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # Zero-out adaLN modulation layers in DiT blocks:
        if self.share_mod:
            nn.init.constant_(self.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(self.adaLN_modulation[-1].bias, 0)

        for block in self.blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        for block in self.pre_blocks:
            nn.init.constant_(block.adaLN_modulation[-1].weight, 0)
            nn.init.constant_(block.adaLN_modulation[-1].bias, 0)

        # Zero-out output layers:
        nn.init.constant_(self.dense_out_layer.weight, 0)
        nn.init.constant_(self.dense_out_layer.bias, 0)

    def to_sparse_tensor(self, dense_feats):
        coords = []
        for cur_idx in range(dense_feats.shape[0]):
            cur_coords = self.spares_coords.clone()
            if cur_idx > 0:
                cur_coords[:, 0] += 1

            coords.append(cur_coords)

        batch_coords = torch.cat(coords, dim=0)
        sp_tensor = sp.SparseTensor(coords=batch_coords, feats=dense_feats.view(-1, dense_feats.shape[-1]))
        return sp_tensor

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor, dense_cond: torch.Tensor):
        assert [*x.shape] == [x.shape[0], self.in_channels, *[self.latent_resolution] * 3], \
            f"Input shape mismatch, got {x.shape}, expected {[x.shape[0], self.in_channels, *[self.latent_resolution] * 3]}"

        h = self.input_layer(x)
        for conv_block in self.pre_conv_blocks:  # dense_l0 * pre_channel, 128
            h = conv_block(h)
        h = h + self.pos_emb  # dense_l0 * pre_channel, 128

        h = patchify(h, self.patch_size)  # n, pre_channel * 8, (dim/2)^3
        h = h.view(*h.shape[:2], -1).permute(0, 2, 1).contiguous()  # n, (dim/2)^3, pre_channel * 8

        for block in self.pre_blocks:
            h = block(h, t_emb)

        # Add cond
        if self.use_cond_add:  # n, (dim/2)^3, pre_channel * 8
            h = h + dense_cond
            h = self.add_layer_norm(h)

        src_h_shape = h.shape
        dense_cond = self.cond_block(dense_cond, t_emb)
        sp_cond = self.to_sparse_tensor(dense_cond)

        sp_h = None
        for cur_idx, block in enumerate(self.blocks):   # dense_l1 * model_channel, model_channel * 8

            if cur_idx % self.cross_stride == 0 and cur_idx < (len(self.blocks) - 1 - self.cross_stride):
                cur_cond_idx = cur_idx // self.cross_stride
                h = h + self.cond_pos_emb
                if sp_h is None:
                    sp_h = self.to_sparse_tensor(h)
                else:
                    sp_h = sp_h.replace(feats=h.view(-1, h.shape[-1]))
                
                sp_h = self.cond_cross_blocks[cur_cond_idx](sp_h, sp_cond)
                h = sp_h.feats.reshape(src_h_shape)

            h = block(h, t_emb)

        # if self.use_ada_layernorm:
        #     h = self.norm_out(h, t_emb)
        # else:
        #     h = self.norm_out(h)
        dense_h = self.dense_out_layer(h)  # dense_l1 * out_channelx8, 1x8
        dense_h = dense_h.permute(0, 2, 1).view(dense_h.shape[0], dense_h.shape[2], *[self.latent_resolution // self.patch_size] * 3)
        dense_h = unpatchify(dense_h, self.patch_size).contiguous()
        return dense_h


class SparseConditionNet(nn.Module):
    def __init__(
            self,
            cond_in_channels: int,
            model_channels: int,

            cond_window_size: int = 8,
            cond_trans_blocks_num: List[int] = [2, 2, 2, 2],
            cond_trans_blocks_channel: List[int] = [128, 256, 512, 1024],
            cond_attn_modes: List[str] = ["swin", "swin", "full", "full"],
            cond_pe_channel: int = 32,
            semantic_num: int = 25,

            pe_mode: Literal["ape", "rope"] = "ape",
            num_heads: Optional[int] = None,
            num_head_channels: Optional[int] = 64,
            mlp_ratio: float = 4,
            patch_size: int = 2,
            use_fp16: bool = False,
            use_checkpoint: bool = False,
            share_mod: bool = False,
            qk_rms_norm: bool = True,
            qk_rms_norm_cross: bool = False,
            use_ada_layernorm: bool = False,
    ):
        super().__init__()

        self.model_channels = model_channels

        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.patch_size = patch_size
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.use_ada_layernorm = use_ada_layernorm

        if pe_mode == "ape":
            self.cond_pe = AbsolutePositionEmbedder(cond_pe_channel)
        else:
            self.cond_pe = None

        self.cond_in_channels = cond_in_channels
        self.num_cond_trans_blocks = cond_trans_blocks_num
        self.cond_block_channels = cond_trans_blocks_channel
        self.cond_attn_modes = cond_attn_modes
        self.cond_window_size = cond_window_size
        self.cond_level_num = len(cond_trans_blocks_num)

        self.cond_pe_channel = cond_pe_channel
        self.semantic_num = semantic_num

        self.cond_level_num = len(self.cond_block_channels)
        self.input_cond_layer = sp.SparseLinear(32 + self.semantic_num, self.cond_block_channels[0])
        self.build_hier_condition_net(self.cond_block_channels, self.num_cond_trans_blocks,
                                      emb_channels=model_channels,
                                      num_heads=num_heads, num_head_channels=num_head_channels, pe_mode=pe_mode)

        if self.use_ada_layernorm:
            cond_norm_out = AdaLayerNormContinuous(self.cond_block_channels[-1],
                                                   self.cond_block_channels[-1],
                                                   elementwise_affine=False, eps=1e-6)
        else:
            cond_norm_out = LayerNorm32(self.cond_block_channels[-1], elementwise_affine=False, eps=1e-6)

        self.cond_norm_out = cond_norm_out
        self.output_cond_layer = sp.SparseLinear(self.cond_block_channels[-1], model_channels // (patch_size**3))
        #
        # self.output_proj_layer = sp.SparseLinear(self.cond_block_channels[-1], self.cond_block_channels[-1] * (patch_size**3))


    @property
    def device(self) -> torch.device:
        """
        Return the device of the model.
        """
        return next(self.parameters()).device

    def build_hier_condition_net(self, model_channels, trans_blocks_nums,
                                 emb_channels, num_heads, num_head_channels, pe_mode):

        cur_in_channel = model_channels[0]
        self.cond_encoder_trans_block_dict = nn.ModuleDict()
        self.cond_encoder_sample_block_dict = nn.ModuleDict()

        for cur_level_idx in range(self.cond_level_num):
            cur_in_channel = model_channels[cur_level_idx]
            cur_num_heads = num_heads or cur_in_channel // num_head_channels

            cur_trans_block_num = trans_blocks_nums[cur_level_idx]
            cur_block_idx = 0
            # "windowed", window_size, None, window_size // 2 * (i % 2), None
            for attn_mode, window_size, shift_sequence, shift_window, serialize_mode in \
                    struct_block_attn_config(cur_trans_block_num, self.cond_attn_modes[cur_level_idx],
                                             self.cond_window_size):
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
                    level_key='structcondattn_{}'.format(cur_level_idx)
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
                                                    layer_key='structcondattn_{}'.format(cur_level_idx))
                self.cond_encoder_sample_block_dict[cur_sample_key] = cur_sample_block
                do_sample = True
            print(
                '[build_struct_hier_condition_net]Sample type:{}   LayerIdx:{}   DoSample:{}   InChannels:{}  TransBlockNum:{} attnmode:{}'.format(
                    'down', cur_level_idx, do_sample, cur_in_channel, cur_trans_block_num,
                    self.cond_attn_modes[cur_level_idx]))

    def initialize_weights(self) -> None:
        # Initialize transformer layers:
        def _basic_init(module):
            if isinstance(module, nn.Linear):
                torch.nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)

        self.apply(_basic_init)

        # for cond branchs
        adaLN_idx = -1
        for cur_key in self.cond_encoder_trans_block_dict:
            block = self.cond_encoder_trans_block_dict[cur_key]
            nn.init.constant_(block.adaLN_modulation[adaLN_idx].weight, 0)
            nn.init.constant_(block.adaLN_modulation[adaLN_idx].bias, 0)

        for cur_key in self.cond_encoder_sample_block_dict:
            block = self.cond_encoder_sample_block_dict[cur_key]
            if hasattr(block, 'adaLN_modulation'):
                nn.init.constant_(block.emb_layers[adaLN_idx].weight, 0)
                nn.init.constant_(block.emb_layers[adaLN_idx].bias, 0)

    def forward(self, cond: sp.SparseTensor, t_emb: torch.Tensor):

        semantic_feats = cond.feats
        pe_feats = self.cond_pe(cond.coords[:, 1:]).to(semantic_feats.dtype)
        pe_feats = torch.cat([pe_feats, semantic_feats], dim=-1)
        cond = cond.replace(feats=pe_feats)
        cond = self.input_cond_layer(cond)

        for cur_level_idx in range(self.cond_level_num):

            for cur_block_idx in range(self.num_cond_trans_blocks[cur_level_idx]):
                cur_block_key = 'trans{}_block{}'.format(cur_level_idx, cur_block_idx)
                cond = self.cond_encoder_trans_block_dict[cur_block_key](cond, t_emb)
                # if str(cond.feats.device) == 'cuda:0':
                #     print('CondEncoder.num_trans_blocks:', cur_block_key)

            # sample to next level
            if cur_level_idx < self.cond_level_num - 1:
                cur_start_idx = cur_level_idx
                cur_end_idx = cur_level_idx + 1
                cur_sample_key = 'down_{}to{}'.format(cur_start_idx, cur_end_idx)
                cond = self.cond_encoder_sample_block_dict[cur_sample_key](cond, t_emb)
                # if str(cond.feats.device) == 'cuda:0':
                #     print('CondEncoder.encoder_sample_block_dict:', cur_sample_key)
        if self.use_ada_layernorm:
            cond_feats = self.cond_norm_out(cond.feats, t_emb)
        else:
            cond_feats = self.cond_norm_out(cond.feats)

        cond = cond.replace(cond_feats)
        cond = self.output_cond_layer(cond)
        return cond


class StructOnlyCrossFlowModel(nn.Module):
    def __init__(
            self,
            latent_resolution: int,
            model_channels: int,
            num_blocks: int,
            cond_in_channels: int,
            num_pre_blocks: int = 4,
            num_pre_conv_blocks: int = 0,
            cross_stride: int = 8,
            latent_channels: int = 1,
            cond_window_size: int = 8,
            cond_trans_blocks_num: List[int] = [2, 2, 2, 2],
            cond_trans_blocks_channel: List[int] = [128, 256, 512, 1024],
            cond_attn_modes: List[str] = ["swin", "swin", "full", "full"],
            cond_pe_channel: int = 32,

            semantic_num: int = 25,
            coarse_num_threshold: int = 20,
            num_heads: Optional[int] = None,
            num_head_channels: Optional[int] = 64,
            mlp_ratio: float = 4,
            patch_size: int = 2,
            pe_mode: Literal["ape", "rope"] = "ape",
            use_fp16: bool = False,
            use_checkpoint: bool = False,
            share_mod: bool = False,
            qk_rms_norm: bool = False,
            qk_rms_norm_cross: bool = False,
            use_ada_layernorm: bool = False,
            struct_activate_threshold: float = 0.0,
            only_struct: bool = False,
            struct_type: str = 'latent',
            use_struct_decoder: bool = False,
            use_cond_add: bool = False,
            gt_value: float = 1,
            pretrained_path: str = '',
    ):
        super().__init__()
        self.latent_resolution = latent_resolution
        self.latent_channels = latent_channels
        self.model_channels = model_channels
        self.num_blocks = num_blocks
        self.num_pre_blocks = num_pre_blocks

        self.num_heads = num_heads or model_channels // num_head_channels
        self.mlp_ratio = mlp_ratio
        self.patch_size = patch_size
        self.pe_mode = pe_mode
        self.use_fp16 = use_fp16
        self.use_checkpoint = use_checkpoint
        self.share_mod = share_mod
        self.qk_rms_norm = qk_rms_norm
        self.qk_rms_norm_cross = qk_rms_norm_cross
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.use_ada_layernorm = use_ada_layernorm

        self.cond_in_channels = cond_in_channels
        self.num_cond_trans_blocks = cond_trans_blocks_num
        self.cond_block_channels = cond_trans_blocks_channel
        self.cond_attn_modes = cond_attn_modes
        self.cond_window_size = cond_window_size
        self.cond_level_num = len(cond_trans_blocks_num)

        self.cond_pe_channel = cond_pe_channel
        self.semantic_num = semantic_num

        self.coarse_num_threshold = coarse_num_threshold
        self.gt_value = gt_value
        self.only_struct = only_struct
        self.struct_type = struct_type
        self.struct_activate_threshold = struct_activate_threshold
        self.min_valid_rate = 1.0 / self.latent_resolution

        self.use_struct_decoder = use_struct_decoder

        #dense_part
        self.StructNet = DenseStructNet(latent_resolution=latent_resolution, num_blocks=num_blocks,
                                        model_channels=model_channels, cross_stride=cross_stride,
                                        num_pre_conv_blocks=num_pre_conv_blocks, pe_mode=pe_mode,
                                        num_heads=num_heads, num_head_channels=num_head_channels,
                                        use_checkpoint=use_checkpoint, use_cond_add=use_cond_add,
                                        qk_rms_norm=qk_rms_norm, use_ada_layernorm=use_ada_layernorm)

        #cond_part
        self.CondNet = SparseConditionNet(cond_in_channels=cond_in_channels, model_channels=model_channels,
                                          cond_window_size=cond_window_size,
                                          cond_trans_blocks_num=cond_trans_blocks_num,
                                          cond_trans_blocks_channel=cond_trans_blocks_channel,
                                          cond_attn_modes=cond_attn_modes, cond_pe_channel=cond_pe_channel,
                                          semantic_num=semantic_num, pe_mode=pe_mode, num_heads=num_heads,
                                          num_head_channels=num_head_channels, use_checkpoint=use_checkpoint,
                                          share_mod=share_mod, qk_rms_norm=qk_rms_norm,
                                          use_ada_layernorm=use_ada_layernorm)

        pre_channels = model_channels // (patch_size**3)
        pos_embedder = AbsolutePositionEmbedder(pre_channels, pe_scale=1.0)
        coords = torch.meshgrid(*[torch.arange(res, device=self.CondNet.device) for res in [latent_resolution] * 3], indexing='ij')
        coords = torch.stack(coords, dim=-1).reshape(-1, 3)
        cond_pos_emb = pos_embedder(coords).reshape(1, latent_resolution, latent_resolution, latent_resolution, pre_channels)
        cond_pos_emb = cond_pos_emb.permute(0, 4, 1, 2, 3).contiguous()
        self.register_buffer("cond_pos_emb", cond_pos_emb) #dense*pre_channel

        self.pe_project = nn.Conv3d(pre_channels, pre_channels, 1, padding=0)

        self.t_embedder = TimestepEmbedder(model_channels)
        if share_mod:
            self.adaLN_modulation = nn.Sequential(nn.SiLU(),
                                                  nn.Linear(model_channels, 6 * model_channels, bias=True))

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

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
        self.blocks.apply(convert_module_to_f16)

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        self.blocks.apply(convert_module_to_f32)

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
            self.StructNet.initialize_weights()
            self.CondNet.initialize_weights()

    def get_sparse_top_percent(self, src_dense_feats, dense_tensor, percent=0.15):
        n, h, w, m = dense_tensor.shape
        total_elements = h * w * m
        k = int(total_elements * percent / n)  # Calculate 15% of total elements

        value_list = []
        coord_list = []
        for cur_bidx in range(n):
            cur_dense_tensor = dense_tensor[cur_bidx:cur_bidx+1]

            # Flatten the tensor
            cur_flat_tensor = cur_dense_tensor.reshape(-1)

            # Find threshold value (k-th largest value)
            cur_threshold = torch.sort(cur_flat_tensor, descending=True)[0][k]

            # Get mask for values above threshold
            cur_mask = cur_dense_tensor >= cur_threshold

            # Get values and indices
            cur_indices = torch.nonzero(cur_mask)
            cur_indices[:, 0] += cur_bidx
            cur_values = src_dense_feats[cur_indices[:, 0], :, cur_indices[:, 1], cur_indices[:, 2], cur_indices[:, 3]]

            value_list.append(cur_values)
            coord_list.append(cur_indices)

        values = torch.cat(value_list, dim=0)
        indices = torch.cat(coord_list)
        return indices, values

    def noise_to_latent(self, input_dense_pred, input_noise_latent, input_sigmas):
        with torch.no_grad():
            dense_latent = input_dense_pred * (-input_sigmas) + input_noise_latent
        return dense_latent

    def extract_sparse(self, input_dense_output, input_dense_feat):
        if self.struct_type == 'append':
            latent_sum = input_dense_output[:, -1, ...]
            mask = latent_sum > self.struct_activate_threshold
            valid_rate = torch.sum(mask) / mask.numel()
            if valid_rate > 0.15:
                coords, feats = self.get_sparse_top_percent(input_dense_feat, latent_sum)
            elif valid_rate < self.min_valid_rate:
                coords, feats = self.get_sparse_top_percent(input_dense_feat, latent_sum, percent=self.min_valid_rate)
            else:
                coords = torch.argwhere(mask)
                feats = input_dense_feat.permute(0, 2, 3, 4, 1)[mask, :]
            if str(feats.device) == 'cuda:0':
                print('[extract_sparse]DenseNum:{}  SparseNum:{}  Rate:{} NumThreshold:{}'.format(mask.numel(),
                                                                                                  feats.shape[0],
                                                                                                  valid_rate.item(),
                                                                                                  self.struct_activate_threshold))
        else:
            if self.sparse_percent < 0:
                latent_sum = torch.abs(input_dense_output + self.gt_value) < 0.3
                latent_sum = torch.sum(latent_sum, dim=1)
                mask = latent_sum < self.coarse_num_threshold  # 16 is the max value of gt_latent, average is 5, so small 17 maybe the

                valid_rate = torch.sum(mask) / mask.numel()
                if valid_rate < self.min_valid_rate:
                    coords, feats = self.get_sparse_top_percent(input_dense_feat, latent_sum, percent=self.min_valid_rate)
                else:
                    dense_data = input_dense_feat.permute(0, 2, 3, 4, 1)  # ncthw ->nthwc
                    coords = torch.argwhere(mask)  # nxk
                    feats = dense_data[mask, :]  # nxc
                # if str(feats.device) == 'cuda:0':
                #     print('[extract_sparse]DenseNum:{}  SparseNum:{}  Rate:{} NumThreshold:{}'.format(mask.numel(),
                #                                                                                       feats.shape[0],
                #                                                                                       valid_rate.item(),
                #                                                                                       self.coarse_num_threshold))
            else:
                latent_sum = torch.sum(torch.tanh(input_dense_output*2), dim=1)
                # latent_sum = torch.sum(latent_sum, dim=1)
                coords, feats = self.get_sparse_top_percent(input_dense_feat, latent_sum, percent=self.sparse_percent)
                # print('[extract_sparse]Percent:{}  SparseNum:{}'.format(self.sparse_percent, coords.shape[0]))

        sp_data = sp.SparseTensor(coords=coords.to(torch.int32), feats=feats, shape=(input_dense_feat.shape[0], feats.shape[1]))
        return sp_data

    def forward_cond(self, t_emb: torch.Tensor, cond: torch.Tensor, cond_types: list[str]):
        sparse_cond = self.CondNet(cond, t_emb)  # K*model_channel, 1024

        l3_dense_cond = get_dense_attrs(sparse_cond, self.latent_resolution, cond_types)

        pe_feat = self.cond_pos_emb
        pe_feat = self.pe_project(pe_feat)
        l3_dense_cond = l3_dense_cond + pe_feat
        l3_dense_cond = patchify(l3_dense_cond, self.patch_size)
        l3_dense_cond = l3_dense_cond.view(*l3_dense_cond.shape[:2], -1).permute(0, 2, 1).contiguous()
        return l3_dense_cond

    def forward_dense(self, x: torch.Tensor, t_emb: torch.Tensor, dense_cond: torch.Tensor):
        dense_h = self.StructNet(x, t_emb, dense_cond)
        return dense_h

    def forward_sparse(self, sparse_feats, t_emb, sparse_cond):

        self.SparseNet(sparse_feats, sparse_cond, t_emb)

    def forward(self, x: torch.Tensor, t: torch.Tensor, cond: torch.Tensor, cond_types: list[str]):
        assert [*x.shape] == [x.shape[0], 1, *[self.latent_resolution] * 3], \
            f"Input shape mismatch, got {x.shape}, expected {[x.shape[0], 1, *[self.latent_resolution] * 3]}"

        t_emb = self.t_embedder(t)
        if self.share_mod:
            t_emb = self.adaLN_modulation(t_emb)

        l4_dense_cond = self.forward_cond(t_emb, cond, cond_types)#K*model_channel, l0_dense_cond=1024//8

        dense_h = self.forward_dense(x, t_emb, l4_dense_cond)

        return dense_h
