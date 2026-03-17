import sys
sys.path.append('/mnt/3d_shuyao/dl/earthcrafter')
from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from earthcrafter.modules import sparse as sp
from earthcrafter.models.structured_latent_vae.hierachical_cross_base import HierSparseCrossTransformerBase


class HierCrossSLatEncoder(HierSparseCrossTransformerBase):
    def __init__(
            self,
            resolution: int,
            in_channels: int,
            latent_channels: int,
            cross_channels: int = 256,
            num_blocks: list = [2, 4, 6],
            model_channels: list = [384, 512, 1024],
            num_heads: Optional[int] = None,
            num_head_channels: Optional[int] = 64,
            num_struct_group: Optional[int] = 32,
            mlp_ratio: float = 4,
            attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "swin",
            window_size: int = 8,
            pe_mode: Literal["ape", "rope"] = "ape",
            pooling_type: Literal["max", "conv"] = "max",
            use_fp16: bool = False,
            use_checkpoint: bool = False,
            qk_rms_norm: bool = False,
    ):
        super().__init__(
            in_channels=in_channels,
            cross_channels=cross_channels,
            sample_type='down',
            model_channels=model_channels,
            num_blocks=num_blocks,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            num_struct_group=num_struct_group,
            mlp_ratio=mlp_ratio,
            attn_mode=attn_mode,
            window_size=window_size,
            pe_mode=pe_mode,
            pooling_type=pooling_type,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
        )
        self.resolution = resolution
        self.out_layer = sp.SparseLinear(model_channels[-1], 2 * latent_channels)

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self) -> None:
        super().initialize_weights()
        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def forward(self, x: sp.SparseTensor, voxel_lens, sample_posterior=True, return_raw=False):
        result_dict = super().forward(x, voxel_lens=voxel_lens)
        h = result_dict['feat']
        h = h.type(x.dtype)
        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        if h.dtype != self.out_layer.weight.dtype:
            h = h.to(self.out_layer.weight.dtype)
        h = self.out_layer(h)

        # Sample from the posterior distribution
        mean, logvar = h.feats.chunk(2, dim=-1)
        if sample_posterior:
            std = torch.exp(0.5 * logvar)
            z = mean + std * torch.randn_like(std)
        else:
            z = mean
        z = h.replace(z)

        result_dict['z'] = z
        if return_raw:
            result_dict['mean'] = mean
            result_dict['logvar'] = logvar

        return result_dict


if __name__ == '__main__':
    import numpy as np
    import torch
    from spconv.pytorch.utils import PointToVoxel, gather_features_by_pc_voxel_id

    parms = {
        "resolution": 64,
        "in_channels": 32,
        "model_channels": [256, 512],
        "latent_channels": 8,
        "num_blocks": [2, 2],
        "num_heads": 8,
        "mlp_ratio": 4,
        "attn_mode": "swin",
        "window_size": 8,
        "use_fp16": True
    }
    res = parms['resolution']
    voxel_len = 1.0 / res
    coords_limit = res // 2 + 1
    device = torch.device("cuda:0")
    hier_voxel_lens = [voxel_len, voxel_len * (2**1), voxel_len * (2**2)]
    encoder = HierSLatEncoder(**parms).to(device)

    gen = PointToVoxel(vsize_xyz=[voxel_len, voxel_len, voxel_len],
                       coors_range_xyz=[-coords_limit, -coords_limit, -coords_limit, coords_limit, coords_limit,
                                        coords_limit],
                       num_point_features=3,
                       max_num_voxels=200000,
                       max_num_points_per_voxel=1,
                       device=device)

    pc = np.random.uniform(-0.5, 0.5, size=[5000, 3]).astype(np.float32)
    pc_th = torch.from_numpy(pc).to(device)

    voxels_th, indices_th, num_p_in_vx_th, pc_voxel_id = gen.generate_voxel_with_id(pc_th, empty_mean=True)

    voxel_features = torch.zeros((voxels_th.shape[0], parms['in_channels']), dtype=encoder.dtype, device=device)

    batch_idx = torch.zeros((indices_th.shape[0], 1), dtype=indices_th.dtype).to(indices_th)
    indices_th = torch.cat([batch_idx, indices_th], dim=-1)
    sp_tensor = sp.SparseTensor(feats=voxel_features, coords=indices_th)
    print(sp_tensor.coords.shape)

    results = encoder(sp_tensor, voxel_lens=hier_voxel_lens, sample_posterior=True, return_raw=True)
    print(results[0].data._features.shape, results[1].shape, results[2].shape)

