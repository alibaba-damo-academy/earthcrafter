from typing import *
import torch
import json
import torch.nn as nn
import torch.nn.functional as F
from ..modules import sparse as sp
from ..utils.random_utils import hammersley_sequence
from ..representations import Gaussian
from .structured_latent_vae import SLatEncoder
from .structured_latent_vae import SLatGaussianDecoder
from earthcrafter.renderers.gaussian_render import GaussianRenderer
from earthcrafter.renderers.gaussian_2dgs_render import Gaussian2DgsRenderer
class SparseFluxVAE(nn.Module):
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

        self.encoder = SLatEncoder(**hparams.network.sp_encoder)
        self.gs_decoder = SLatGaussianDecoder(**hparams.network.sp_gsdecoder)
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
        encoder_results = self.encoder(sparse_data, sample_posterior=sample_posterior, return_raw=return_raw)
        return encoder_results

    def decoder_forward(self, input_z):
        decoder_result = self.gs_decoder(input_z)
        return decoder_result

    def render_forward(self, input_gs, input_extrinsics, input_intrinsic):
        render_dict = self.gs_render.render(input_gs, input_extrinsics, input_intrinsic)
        return render_dict

    def render_mask(self, input_gs, input_extrinsics, input_intrinsic, down_scale=1, voxel_normal=None):
        render_dict = self.gs_render.render(input_gs, input_extrinsics, input_intrinsic, is_mask=True, down_scale=down_scale, voxel_normal=voxel_normal)
        return render_dict

    def forward(self, x: sp.SparseTensor, sample_posterior=True, return_raw=False) -> List[Gaussian]:

        encoder_results = self.encoder(x, sample_posterior=sample_posterior, return_raw=return_raw)

        if return_raw:
            z, mean, logvar = encoder_results
        else:
            z = encoder_results

        decoder_result = self.gs_decoder(z)

        render_image = self.gs_render(decoder_result)
        return render_image
