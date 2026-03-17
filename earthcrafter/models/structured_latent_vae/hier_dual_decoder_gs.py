import sys

sys.path.append('/mnt/3d_shuyao/dl/earthcrafter')

from typing import *
import torch
import torch.nn as nn
import torch.nn.functional as F
from earthcrafter.modules import sparse as sp
from earthcrafter.representations import Gaussian
from earthcrafter.utils.random_utils import hammersley_sequence
from earthcrafter.models.structured_latent_vae.hier_dual_base import HierDualDecoderSparseTransformerBase


class HierDualSLatGaussianDecoder(HierDualDecoderSparseTransformerBase):
    def __init__(
            self,
            resolution: int,
            latent_channels: int,
            share_num_block: int = 2,
            share_channel: int = 1024,
            struct_num_blocks: list = [2, 2],
            struct_model_channels: list = [64, 48],
            tex_num_blocks: list = [2, 3, 4],
            tex_model_channels: list = [1024, 512, 384],

            num_heads: Optional[int] = None,
            num_head_channels: Optional[int] = 64,
            num_struct_group: Optional[int] = 4,
            mlp_ratio: float = 4,
            attn_mode: Literal["full", "shift_window", "shift_sequence", "shift_order", "swin"] = "swin",
            window_size: int = 8,
            pe_mode: Literal["ape", "rope"] = "ape",
            upsample_type: Literal["nearest", "conv"] = "nearest",
            use_fp16: bool = False,
            use_checkpoint: bool = False,
            qk_rms_norm: bool = False,
            representation_config: dict = None,
    ):
        super().__init__(
            in_channels=latent_channels,
            share_num_block=share_num_block,
            share_channel=share_channel,
            struct_num_blocks=struct_num_blocks,
            struct_model_channels=struct_model_channels,
            tex_num_blocks=tex_num_blocks,
            tex_model_channels=tex_model_channels,
            num_heads=num_heads,
            num_head_channels=num_head_channels,
            num_struct_group=num_struct_group,
            mlp_ratio=mlp_ratio,
            attn_mode=attn_mode,
            window_size=window_size,
            pe_mode=pe_mode,
            upsample_type=upsample_type,
            use_fp16=use_fp16,
            use_checkpoint=use_checkpoint,
            qk_rms_norm=qk_rms_norm,
        )
        self.resolution = resolution
        self.rep_config = representation_config
        self._calc_layout()
        self.out_layer = sp.SparseLinear(tex_model_channels[-1],
                                         self.out_channels)  # the order of model_channels should be inverse, thus the first of encoder is the last of decoder
        self._build_perturbation()

        self.initialize_weights()
        if use_fp16:
            self.convert_to_fp16()

    def initialize_weights(self) -> None:
        super().initialize_weights()
        # Zero-out output layers:
        nn.init.constant_(self.out_layer.weight, 0)
        nn.init.constant_(self.out_layer.bias, 0)

    def _build_perturbation(self) -> None:
        perturbation = [hammersley_sequence(3, i, self.rep_config['num_gaussians']) for i in
                        range(self.rep_config['num_gaussians'])]
        perturbation = torch.tensor(perturbation).float() * 2 - 1
        perturbation = perturbation / self.rep_config['voxel_size']
        perturbation = torch.atanh(perturbation).to(self.device)
        self.register_buffer('offset_perturbation', perturbation)

    def _calc_layout(self) -> None:
        if self.rep_config['gs_type'] == '2dgs':
            sh_degree = self.rep_config['sh_degree']
            color_channels = (sh_degree + 1) ** 2
            self.layout = {
                '_xyz': {'shape': (self.rep_config['num_gaussians'], 3), 'size': self.rep_config['num_gaussians'] * 3},
                '_features_dc': {'shape': (self.rep_config['num_gaussians'], color_channels, 3),
                                 'size': self.rep_config['num_gaussians'] * color_channels * 3},
                '_scaling': {'shape': (self.rep_config['num_gaussians'], 3),
                             'size': self.rep_config['num_gaussians'] * 3},
                '_rotation': {'shape': (self.rep_config['num_gaussians'], 4),
                              'size': self.rep_config['num_gaussians'] * 4},
                '_opacity': {'shape': (self.rep_config['num_gaussians'], 1), 'size': self.rep_config['num_gaussians']},
            }
        else:
            self.layout = {
                '_xyz': {'shape': (self.rep_config['num_gaussians'], 3), 'size': self.rep_config['num_gaussians'] * 3},
                '_features_dc': {'shape': (self.rep_config['num_gaussians'], 1, 3),
                                 'size': self.rep_config['num_gaussians'] * 3},
                '_scaling': {'shape': (self.rep_config['num_gaussians'], 3),
                             'size': self.rep_config['num_gaussians'] * 3},
                '_rotation': {'shape': (self.rep_config['num_gaussians'], 4),
                              'size': self.rep_config['num_gaussians'] * 4},
                '_opacity': {'shape': (self.rep_config['num_gaussians'], 1), 'size': self.rep_config['num_gaussians']},
            }
        start = 0
        for k, v in self.layout.items():
            v['range'] = (start, start + v['size'])
            start += v['size']
        self.out_channels = start

    def to_representation(self, x: sp.SparseTensor) -> List[Gaussian]:
        """
        Convert a batch of network outputs to 3D representations.

        Args:
            x: The [N x * x C] sparse tensor output by the network.

        Returns:
            list of representations
        """

        # {
        #     "name": "SLatGaussianDecoder",
        #     "args": {
        #         "resolution": 64,
        #         "model_channels": 768,
        #         "latent_channels": 8,
        #         "num_blocks": 12,
        #         "num_heads": 12,
        #         "mlp_ratio": 4,
        #         "attn_mode": "swin",
        #         "window_size": 8,
        #         "use_fp16": true,
        #         "representation_config": {
        #             "lr": {
        #                 "_xyz": 1.0,
        #                 "_features_dc": 1.0,
        #                 "_opacity": 1.0,
        #                 "_scaling": 1.0,
        #                 "_rotation": 0.1
        #             },
        #             "perturb_offset": true,
        #             "voxel_size": 1.5,
        #             "num_gaussians": 32,
        #             "2d_filter_kernel_size": 0.1,
        #             "3d_filter_kernel_size": 9e-4,
        #             "scaling_bias": 4e-3,
        #             "opacity_bias": 0.1,
        #             "scaling_activation": "softplus"
        #         }
        #     }
        # }

        ret = []
        for i in range(x.shape[0]):
            representation = Gaussian(
                sh_degree=self.rep_config['sh_degree'],
                aabb=[-0.0, -0.0, -0.0, 1.0, 1.0, 1.0],
                mininum_kernel_size=self.rep_config['3d_filter_kernel_size'],
                scaling_bias=self.rep_config['scaling_bias'],
                opacity_bias=self.rep_config['opacity_bias'],
                scaling_activation=self.rep_config['scaling_activation'],
                resolution=self.rep_config['resolution'],
                limit_count=self.rep_config['limit_count'],
            )
            xyz = (x.coords[x.layout[i]][:, 1:].float() + 0.5) / self.resolution  # index to points_axis
            setattr(representation, 'src_xyz', xyz.to(torch.float32))

            for k, v in self.layout.items():
                if k == '_xyz':
                    offset = x.feats[x.layout[i]][:, v['range'][0]:v['range'][1]].reshape(-1, *v['shape'])
                    offset = offset * self.rep_config['lr'][k]
                    if self.rep_config['perturb_offset']:
                        offset = offset + self.offset_perturbation

                    offset_range = 1.0 / self.resolution * 0.5
                    if self.rep_config['offset_count'] > 0:
                        offset_range = offset_range * self.rep_config['offset_count']
                    offset = torch.tanh(offset) * offset_range  # * self.rep_config['voxel_size']

                    _xyz = xyz.unsqueeze(1) + offset
                    # print(torch.min(_xyz), torch.max(_xyz))

                    setattr(representation, k, _xyz.flatten(0, 1))
                else:
                    feats = x.feats[x.layout[i]][:, v['range'][0]:v['range'][1]].reshape(-1, *v['shape']).flatten(0, 1)
                    feats = feats * self.rep_config['lr'][k]
                    setattr(representation, k, feats)
            ret.append(representation)
        return ret

    def forward(self, x: sp.SparseTensor, voxel_lens: list, gt_grid_dict=None) -> dict:
        result_dict = super().forward(x, voxel_lens=voxel_lens, gt_grid_dict=gt_grid_dict)
        h = result_dict['feat']
        if h.dtype != self.out_layer.weight.dtype:
            h = h.to(self.out_layer.weight.dtype)

        h = h.replace(F.layer_norm(h.feats, h.feats.shape[-1:]))
        h = self.out_layer(h)
        gs_result = self.to_representation(h)
        result_dict['gs'] = gs_result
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




