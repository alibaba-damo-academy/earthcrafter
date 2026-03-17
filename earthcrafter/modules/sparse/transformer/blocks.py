from typing import *
import torch
import torch.nn as nn
import fvdb
import fvdb.nn as fvnn
from ..basic import SparseTensor
from ..linear import SparseLinear
from ..nonlinearity import SparseGELU
from ..attention import SparseMultiHeadAttention, SerializeMode, SparseMultiHeadCrossLevelCrossAttention, SparseMultiHeadConditionCrossAttention
from ...norm import LayerNorm32
from earthcrafter.modules.utils import vdb_to_sp, sp_to_vdb, zero_module

class SparseFeedForwardNet(nn.Module):
    def __init__(self, channels: int, mlp_ratio: float = 4.0, out_channel=None):
        super().__init__()
        if out_channel is None:
            out_channel = channels
        self.mlp = nn.Sequential(
            SparseLinear(channels, int(channels * mlp_ratio)),
            SparseGELU(approximate="tanh"),
            SparseLinear(int(channels * mlp_ratio), out_channel),
        )

    def forward(self, x: SparseTensor) -> SparseTensor:
        return self.mlp(x)


class ConvResidualBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, ln_affine=False):
        super().__init__()
        self.norm1 = LayerNorm32(in_channels, elementwise_affine=ln_affine, eps=1e-6)
        self.conv3x3 = zero_module(nn.Sequential(*[fvnn.SparseConv3d(in_channels, out_channels, 3, stride=1, bias=False)]))
        self.silu = fvnn.SiLU(inplace=True)
        self.skip_connection = fvnn.SparseConv3d(in_channels, out_channels, 1, 1)

    def forward(self, x: SparseTensor) -> SparseTensor:
        x = sp_to_vdb(x, voxel_len=0.1)
        norm_feat = self.norm1(x.data.jdata)
        res_x = x.clone()
        res_x.data.jdata = norm_feat
        res_x = self.conv3x3(res_x)
        res_x = self.silu(res_x)

        x = self.skip_connection(x)

        x = x + res_x
        x = vdb_to_sp(x)
        return x

class SparseTransformerBlock(nn.Module):
    """
    Sparse Transformer block (MSA + FFN).
    """
    def __init__(
        self,
        channels: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "full",
        window_size: Optional[int] = None,
        shift_sequence: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        serialize_mode: Optional[SerializeMode] = None,
        use_checkpoint: bool = False,
        use_rope: bool = False,
        qk_rms_norm: bool = False,
        qkv_bias: bool = True,
        ln_affine: bool = False,
        use_conv_residual: bool = False,
        level_key: str = '',
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.norm1 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.attn = SparseMultiHeadAttention(
            channels,
            num_heads=num_heads,
            attn_mode=attn_mode,
            window_size=window_size,
            shift_sequence=shift_sequence,
            shift_window=shift_window,
            serialize_mode=serialize_mode,
            qkv_bias=qkv_bias,
            use_rope=use_rope,
            qk_rms_norm=qk_rms_norm,
            level_key=level_key,
        )
        self.mlp = SparseFeedForwardNet(
            channels,
            mlp_ratio=mlp_ratio,
        )

        self.use_conv_residual = use_conv_residual
        if self.use_conv_residual:
            self.conv_block = ConvResidualBlock(channels, channels)

    def _forward(self, x: SparseTensor) -> SparseTensor:
        h = x.replace(self.norm1(x.feats))
        h = self.attn(h)
        x = x + h
        h = x.replace(self.norm2(x.feats))
        h = self.mlp(h)
        x = x + h

        if self.use_conv_residual:
            x = self.conv_block(x)
        return x

    def forward(self, x: SparseTensor) -> SparseTensor:
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, use_reentrant=False)
        else:
            return self._forward(x)


class SparseTransformerCrossBlock(nn.Module):
    """
    Sparse Transformer cross-attention block (MSA + MCA + FFN).
    """
    def __init__(
        self,
        channels: int,
        ctx_channels: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "full",
        window_size: Optional[int] = None,
        shift_sequence: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        serialize_mode: Optional[SerializeMode] = None,
        use_checkpoint: bool = False,
        use_rope: bool = False,
        qk_rms_norm: bool = False,
        qk_rms_norm_cross: bool = False,
        qkv_bias: bool = True,
        ln_affine: bool = False,
        level_key: str = '',
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.norm1 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm3 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.self_attn = SparseMultiHeadAttention(
            channels,
            num_heads=num_heads,
            type="self",
            attn_mode=attn_mode,
            window_size=window_size,
            shift_sequence=shift_sequence,
            shift_window=shift_window,
            serialize_mode=serialize_mode,
            qkv_bias=qkv_bias,
            use_rope=use_rope,
            qk_rms_norm=qk_rms_norm,
            level_key=level_key,
        )
        self.cross_attn = SparseMultiHeadAttention(
            channels,
            ctx_channels=ctx_channels,
            num_heads=num_heads,
            type="cross",
            attn_mode="full",
            qkv_bias=qkv_bias,
            qk_rms_norm=qk_rms_norm_cross,
            level_key=level_key,
        )
        self.mlp = SparseFeedForwardNet(
            channels,
            mlp_ratio=mlp_ratio,
        )

    def _forward(self, x: SparseTensor, mod: torch.Tensor, context: torch.Tensor):
        h = x.replace(self.norm1(x.feats))
        h = self.self_attn(h)
        x = x + h
        h = x.replace(self.norm2(x.feats))
        h = self.cross_attn(h, context)
        x = x + h
        h = x.replace(self.norm3(x.feats))
        h = self.mlp(h)
        x = x + h
        return x

    def forward(self, x: SparseTensor, context: torch.Tensor):
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x, context, use_reentrant=False)
        else:
            return self._forward(x, context)


class SparseTransformerCrossLevelBlock(nn.Module):
    """
    Sparse Transformer block (MSA + FFN).
    """
    def __init__(
        self,
        down_channels,
        high_channels,
        channels: int,
        num_heads: int,
        cross_direction: str,
        mlp_ratio: float = 4.0,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "full",
        window_size: Optional[int] = None,
        shift_sequence: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        serialize_mode: Optional[SerializeMode] = None,
        use_checkpoint: bool = False,
        use_rope: bool = False,
        qk_rms_norm: bool = False,
        qkv_bias: bool = True,
        ln_affine: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint
        self.cross_direction = cross_direction

        self.proj_down = SparseLinear(down_channels, channels)
        self.proj_high = SparseLinear(high_channels, channels)
        out_channels = down_channels if self.cross_direction == 'down' else high_channels
        self.proj_out = SparseLinear(channels, out_channels)

        self.norm1 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm1_2 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.cross_attn = SparseMultiHeadCrossLevelCrossAttention(
            channels,
            cross_direction=cross_direction,
            num_heads=num_heads,
            attn_mode=attn_mode,
            window_size=window_size,
            shift_sequence=shift_sequence,
            shift_window=shift_window,
            serialize_mode=serialize_mode,
            qkv_bias=qkv_bias,
            use_rope=use_rope,
            qk_rms_norm=qk_rms_norm,
        )

        self.mlp = SparseFeedForwardNet(channels, mlp_ratio=mlp_ratio)

        # self.norm3 = LayerNorm32(down_channels, elementwise_affine=ln_affine, eps=1e-6)
        # self.mlp3 = SparseFeedForwardNet(down_channels, mlp_ratio=1,)

    def _forward(self, x_down: Union[SparseTensor, torch.Tensor],
                 x_high: Optional[Union[SparseTensor, torch.Tensor]], down_voxel_size, high_voxel_size) -> SparseTensor:

        if self.cross_direction == 'down':
            src_data = x_down
            x_down = self.proj_down(x_down)
            x_high = self.proj_high(x_high)

            h = x_down.replace(self.norm1(x_down.feats))
            x_high = x_high.replace(self.norm1_2(x_high.feats))
            h = self.cross_attn(h, x_high, down_voxel_size, high_voxel_size)#q,kv

            # ijk_diff = torch.sum(torch.abs(h.coords - x_down.coords))
            # print('[Cross_Attn]ijk_diff:{}'.format(ijk_diff))
            x_down = x_down + h
            h = x_down.replace(self.norm2(x_down.feats))
            h = self.mlp(h)
            h = src_data + h
        else: #up
            src_data = x_high

            x_down = self.proj_down(x_down)
            x_high = self.proj_high(x_high)

            h = x_high.replace(self.norm1(x_high.feats))
            x_down = x_down.replace(self.norm1_2(x_down.feats))
            h = self.cross_attn(h, x_down, down_voxel_size, high_voxel_size)#q, kv

            x_high = x_high + h
            h = h.replace(self.norm2(x_high.feats))
            h = self.mlp(h)
            h = src_data + h

        h = self.proj_out(h)
        src_data = (src_data + h) / 2
        return src_data

    def forward(self, x_down: Union[SparseTensor, torch.Tensor],
                x_high: Optional[Union[SparseTensor, torch.Tensor]], down_voxel_size, high_voxel_size) -> SparseTensor:
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x_down, x_high, down_voxel_size, high_voxel_size, use_reentrant=False)
        else:
            return self._forward(x_down, x_high, down_voxel_size, high_voxel_size)


class SparseTransformerConditionCrossBlock(nn.Module):
    """
    Sparse Transformer block (MSA + FFN).
    """
    def __init__(
        self,
        channels: int,
        cond_channels: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "full",
        window_size: Optional[int] = None,
        shift_sequence: Optional[int] = None,
        shift_window: Optional[Tuple[int, int, int]] = None,
        serialize_mode: Optional[SerializeMode] = None,
        use_checkpoint: bool = False,
        use_rope: bool = False,
        qk_rms_norm: bool = False,
        qkv_bias: bool = True,
        ln_affine: bool = False,
    ):
        super().__init__()
        self.use_checkpoint = use_checkpoint

        self.proj_cond = SparseLinear(cond_channels, channels)
        out_channels = channels
        self.proj_out = SparseLinear(channels, out_channels)

        self.norm1 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm1_2 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.norm2 = LayerNorm32(channels, elementwise_affine=ln_affine, eps=1e-6)
        self.cross_attn = SparseMultiHeadConditionCrossAttention(
            channels,
            cond_channels=cond_channels,
            num_heads=num_heads,
            attn_mode=attn_mode,
            window_size=window_size,
            shift_sequence=shift_sequence,
            shift_window=shift_window,
            serialize_mode=serialize_mode,
            qkv_bias=qkv_bias,
            use_rope=use_rope,
            qk_rms_norm=qk_rms_norm,
        )

        self.mlp = SparseFeedForwardNet(channels, mlp_ratio=mlp_ratio)

    def _forward(self, x_main: Union[SparseTensor, torch.Tensor],
                 x_cond: Optional[Union[SparseTensor, torch.Tensor]]) -> SparseTensor:

        h = x_main.replace(self.norm1(x_main.feats))

        x_cond = self.proj_cond(x_cond)
        x_cond = x_cond.replace(self.norm1_2(x_cond.feats))
        h = self.cross_attn(h, x_cond)  # q,kv
        x_main = x_main + h

        h = x_main.replace(self.norm2(x_main.feats))
        h = self.mlp(h)
        x_main = x_main + h
        return x_main

    def forward(self, x_main: Union[SparseTensor, torch.Tensor],
                x_cond: Optional[Union[SparseTensor, torch.Tensor]]) -> SparseTensor:
        if self.use_checkpoint:
            return torch.utils.checkpoint.checkpoint(self._forward, x_main, x_cond, use_reentrant=False)
        else:
            return self._forward(x_main, x_cond)
