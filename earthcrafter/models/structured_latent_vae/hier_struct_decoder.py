import sys

sys.path.append('/mnt/3d_shuyao/dl/earthcrafter')

from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from earthcrafter.modules import sparse as sp
from earthcrafter.representations import Gaussian
from earthcrafter.utils.random_utils import hammersley_sequence
from earthcrafter.models.structured_latent_vae.hier_struct_base import HierStructSparseTransformerBase


class HierStructSLatDecoder(HierStructSparseTransformerBase):
    def __init__(
            self,
            resolution: int,
            latent_channels: int,
            cross_channels: int = -1,
            num_blocks: list = [4, 4, 4],
            num_dense_blocks: list = [2, 2, 2],
            num_sparse_blocks: list = [2, 2, 2],
            model_channels: list = [64, 256, 512],
            num_heads: Optional[int] = None,
            num_head_channels: Optional[int] = 16,
            num_group: Optional[int] = 32,
            positional_channel: Optional[int] = 64,
            add_position_channels: Optional[int] = -1,
            conv_down_residual_stride: int = -1,
            conv_up_residual_stride: int = -1,
            mlp_ratio: float = 4,
            attn_modes: List[str] = ["swin", "swin", "swin", "swin"],
            window_size: int = 8,
            pe_mode: Literal["ape", "rope"] = "ape",
            upsample_type: Literal["nearest", "conv"] = "nearest",
            use_fp16: bool = False,
            use_checkpoint: bool = False,
            qk_rms_norm: bool = False,
            inference: bool = False,
    ):
        super().__init__(
            in_channels=latent_channels,
            cross_channels=cross_channels,
            sample_type='up',
            model_channels=model_channels[::-1],
            num_blocks=num_blocks[::-1],
            num_dense_blocks=num_dense_blocks[::-1],
            num_sparse_blocks=num_sparse_blocks[::-1],
            attn_modes=attn_modes[::-1],
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            num_group=num_group,
            positional_channel=positional_channel,
            add_position_channels=add_position_channels,
            mlp_ratio=mlp_ratio,
            window_size=window_size,
            pe_mode=pe_mode,
            upsample_type=upsample_type,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
            conv_up_residual_stride=conv_up_residual_stride,
            conv_down_residual_stride=conv_down_residual_stride,
            inference=inference,
        )
        self.resolution = resolution
        self.inference = inference

        self.initialize_weights()
        # if use_fp16:
        #     self.convert_to_fp16()

    def initialize_weights(self) -> None:
        super().initialize_weights()

    def forward(self, x: sp.SparseTensor, voxel_lens: list, gt_grid_dict=None) -> dict:
        result_dict = super().forward(x, voxel_lens=voxel_lens, gt_grid_dict=gt_grid_dict)
        if self.inference:
            return result_dict['feat']
        return result_dict


if __name__ == '__main__':
    import numpy as np
    import torch
    from spconv.pytorch.utils import PointToVoxel, gather_features_by_pc_voxel_id

    representation_config = {
        "lr": {
            "_xyz": 1.0,
            "_features_dc": 1.0,
            "_opacity": 1.0,
            "_scaling": 1.0,
            "_rotation": 0.1
        },
        "resolution": 1,
        "perturb_offset": True,
        "gs_type": '2dgs',
        "sh_degree": 1,
        "voxel_size": 1.5,
        "num_gaussians": 32,
        "2d_filter_kernel_size": 0.1,
        "3d_filter_kernel_size": 9e-4,
        "scaling_bias": 4e-3,
        "opacity_bias": 0.1,
        "limit_count": 5.0,
        "offset_count": 3.0,
        "scaling_activation": "sigmoid"}

    params = {
        "resolution": 1,
        "model_channels": [256, 512, 1024][::-1],
        "latent_channels": 8,
        "num_struct_group": 32,
        "num_blocks": [2, 3, 2],
        "num_heads": 8,
        "mlp_ratio": 4,
        "attn_mode": "swin",
        "window_size": 8,
        "use_fp16": True,
        "representation_config": representation_config,
    }

    res = params['resolution']
    voxel_len = 1.0 / res
    coords_limit = res // 2 + 1
    device = torch.device("cuda:0")
    hier_voxel_lens = [voxel_len, voxel_len * (2 ** 1), voxel_len * (2 ** 2)][::-1]
    decoder_gs = HierSLatGaussianDecoder(**params).to(device)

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

    voxel_features = torch.zeros((voxels_th.shape[0], params['latent_channels']), dtype=decoder_gs.dtype, device=device)

    batch_idx = torch.zeros((indices_th.shape[0], 1), dtype=indices_th.dtype).to(indices_th)
    indices_th = torch.cat([batch_idx, indices_th], dim=-1)
    sp_tensor = sp.SparseTensor(feats=voxel_features, coords=indices_th)
    print(sp_tensor.coords.shape)

    results = decoder_gs(sp_tensor, voxel_lens=hier_voxel_lens)
    # keys:gs, vdb_struct_feat_i
    level_num = len(params['model_channels'])
    for cur_level_idx in range(level_num):
        if cur_level_idx < level_num - 1:
            cur_vdb_key = 'vdb_struct_{}'.format(cur_level_idx)
            # vdb_feat.voxel_sizes[0], vdb_feat.origins[0]
            print(
                'Level End Idx:{}  VoxelSize:{}   Origins:{}'.format(cur_level_idx, results[cur_vdb_key].voxel_sizes[0],
                                                                     results[cur_vdb_key].origins[0]))




