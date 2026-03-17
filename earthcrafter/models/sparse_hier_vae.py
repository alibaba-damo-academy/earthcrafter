from typing import *
import torch
import json
import torch.nn as nn
import torch.nn.functional as F
from earthcrafter.modules import sparse as sp
from earthcrafter.representations import Gaussian

from .structured_latent_vae import HierSLatEncoder, HierCrossSLatEncoder
from .structured_latent_vae import HierSLatGaussianDecoder
from .structured_latent_vae import HierDualSLatGaussianDecoder
from earthcrafter.renderers.gaussian_render import GaussianRenderer
from earthcrafter.renderers.gaussian_2dgs_render import Gaussian2DgsRenderer

class SparseHierVAE(nn.Module):
    """
    Encoder for Sparse Structure (\mathcal{E}_S in the paper Sec. 3.3).

    Args:
        in_channels (int): Channels of the input.
        latent_channels (int): Channels of the latent representation.
        num_res_blocks (int): Number of residual blocks at each resolution.
        channels (List[int]): Channels of the encoder blocks.
        num_res_blocks_middle (int): Number of residual blocks in the middle.
        norm_type (Literal["group", "layer"]): Type of normalization layer.
        use_fp16 (bool): Whether to use FP16.
    """

    def __init__(
            self,
            hparams,
    ):
        super().__init__()

        base_voxel_size = 1.0 / hparams.resolution
        self.level_num = len(hparams.network.sp_encoder.num_blocks)

        self.voxel_lens = []
        for cur_level_idx in range(self.level_num):
            cur_voxel_len = base_voxel_size * (2 ** cur_level_idx)
            self.voxel_lens.append(cur_voxel_len)

        if hparams.network.encoder_type == 'cross':
            self.encoder = HierCrossSLatEncoder(**hparams.network.sp_encoder)
        else:
            self.encoder = HierSLatEncoder(**hparams.network.sp_encoder)

        if hparams.network.decoder_type == 'dual':
            self.gs_decoder = HierDualSLatGaussianDecoder(**hparams.network.sp_gsdecoder)
        else:
            self.gs_decoder = HierSLatGaussianDecoder(**hparams.network.sp_gsdecoder)

        if hparams.network.sp_gsdecoder.representation_config.gs_type.lower() == '2dgs':
            self.gs_render = Gaussian2DgsRenderer(rendering_options=hparams.network.gsrender)
        else:
            self.gs_render = GaussianRenderer(rendering_options=hparams.network.gsrender)

        if hparams.use_fp16:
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
        self.use_fp16 = True
        self.dtype = torch.float16
        self.encoder.convert_to_fp16()
        self.gs_decoder.convert_to_fp16()

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        self.use_fp16 = False
        self.dtype = torch.float32
        self.encoder.convert_to_fp32()
        self.gs_decoder.convert_to_fp32()

    def encoder_forward(self, sparse_data, sample_posterior=True, return_raw=False):
        encoder_results = self.encoder(sparse_data, self.voxel_lens, sample_posterior=sample_posterior, return_raw=return_raw)
        return encoder_results

    def decoder_forward(self, input_z, gt_grid_dict=None):
        # print(self.voxel_lens)
        encoder_results = self.gs_decoder(input_z, self.voxel_lens, gt_grid_dict=gt_grid_dict)
        return encoder_results

    def render_forward(self, input_gs, input_extrinsics, input_intrinsic):
        render_dict = self.gs_render.render(input_gs, input_extrinsics, input_intrinsic)
        return render_dict

    def render_mask(self, input_gs, input_extrinsics, input_intrinsic, down_scale=1, voxel_normal=None):
        render_dict = self.gs_render.render(input_gs, input_extrinsics, input_intrinsic,
                                            is_mask=True, down_scale=down_scale, voxel_normal=voxel_normal)
        return render_dict

    def forward(self, x: sp.SparseTensor, sample_posterior=True, return_raw=False) -> List[Gaussian]:

        encoder_results = self.encoder(x, sample_posterior=sample_posterior, return_raw=return_raw)

        if return_raw:
            z, mean, logvar = encoder_results
        else:
            z = encoder_results

        decoder_result = self.gs_decoder(z)

        render_image = self.gs_render(decoder_result['gs'][0])
        return render_image
