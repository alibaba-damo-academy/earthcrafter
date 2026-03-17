from typing import *
import torch
import json
import inspect
import torch.nn as nn
import torch.nn.functional as F
from earthcrafter.modules import sparse as sp
from earthcrafter.representations import Gaussian

from .sparse_vae import SparseFluxVAE
from .sparse_texture_flow import SLatTextureFlowModel
from .sparse_texture_flow2 import TexFlowModel2
from .sparse_texture_flow3 import SLatTextureFlowModel3
from .sparse_texture_cross_flow import SLatTextureFlowCrossModel
from diffusers import AutoencoderKL
from diffusers.models.attention_processor import AttnProcessor2_0
from earthcrafter.pipelines.samplers.flow_euler import FlowEulerCfgSampler, FlowEulerGuidanceIntervalSampler
FLUX_MODEL_DIR = '/mnt/3d_shuyao/models/FLUX.1-dev/'


def retrieve_timesteps(
    scheduler,
    num_inference_steps: Optional[int] = None,
    device: Optional[Union[str, torch.device]] = None,
    timesteps: Optional[List[int]] = None,
    sigmas: Optional[List[float]] = None,
    **kwargs,
):
    r"""
    Calls the scheduler's `set_timesteps` method and retrieves timesteps from the scheduler after the call. Handles
    custom timesteps. Any kwargs will be supplied to `scheduler.set_timesteps`.

    Args:
        scheduler (`SchedulerMixin`):
            The scheduler to get timesteps from.
        num_inference_steps (`int`):
            The number of diffusion steps used when generating samples with a pre-trained model. If used, `timesteps`
            must be `None`.
        device (`str` or `torch.device`, *optional*):
            The device to which the timesteps should be moved to. If `None`, the timesteps are not moved.
        timesteps (`List[int]`, *optional*):
            Custom timesteps used to override the timestep spacing strategy of the scheduler. If `timesteps` is passed,
            `num_inference_steps` and `sigmas` must be `None`.
        sigmas (`List[float]`, *optional*):
            Custom sigmas used to override the timestep spacing strategy of the scheduler. If `sigmas` is passed,
            `num_inference_steps` and `timesteps` must be `None`.

    Returns:
        `Tuple[torch.Tensor, int]`: A tuple where the first element is the timestep schedule from the scheduler and the
        second element is the number of inference steps.
    """
    if timesteps is not None and sigmas is not None:
        raise ValueError("Only one of `timesteps` or `sigmas` can be passed. Please choose one to set custom values")
    if timesteps is not None:
        accepts_timesteps = "timesteps" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accepts_timesteps:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" timestep schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(timesteps=timesteps, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    elif sigmas is not None:
        accept_sigmas = "sigmas" in set(inspect.signature(scheduler.set_timesteps).parameters.keys())
        if not accept_sigmas:
            raise ValueError(
                f"The current scheduler class {scheduler.__class__}'s `set_timesteps` does not support custom"
                f" sigmas schedules. Please check whether you are using the correct scheduler."
            )
        scheduler.set_timesteps(sigmas=sigmas, device=device, **kwargs)
        timesteps = scheduler.timesteps
        num_inference_steps = len(timesteps)
    else:
        scheduler.set_timesteps(num_inference_steps, device=device, **kwargs)
        timesteps = scheduler.timesteps
    return timesteps, num_inference_steps


class TexFlowPipe(nn.Module):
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

        self.tex_vae = SparseFluxVAE(hparams.gs_vae_network)
        self.tex_vae.eval()

        flux_vae = AutoencoderKL.from_pretrained(FLUX_MODEL_DIR, subfolder="vae")
        flux_vae = flux_vae
        flux_vae.set_attn_processor(AttnProcessor2_0())
        flux_vae.eval()
        self.flux_model = flux_vae

        if hasattr(hparams, 'flow_type'):
            if hparams.flow_type.lower() == 'texflow1':
                self.tex_flowmodel = SLatTextureFlowModel(**hparams.flow_network)
                self.level_num = len(hparams.flow_network.block_channels)
            elif hparams.flow_type.lower() == 'texflow2':
                self.tex_flowmodel = TexFlowModel2(**hparams.flow_network)
                self.level_num = 2
            elif hparams.flow_type.lower() == 'texflow3':
                self.tex_flowmodel = SLatTextureFlowModel3(**hparams.flow_network)
                self.level_num = len(hparams.flow_network.block_channels)
            elif hparams.flow_type.lower() == 'texcrossflow':
                self.tex_flowmodel = SLatTextureFlowCrossModel(**hparams.flow_network)
                self.level_num = len(hparams.flow_network.block_channels)
        else:
            self.tex_flowmodel = SLatTextureFlowModel(**hparams.flow_network)
            self.level_num = len(hparams.flow_network.block_channels)

        sigma_min = getattr(hparams.flow_param, 'sigma_min', 0)
        self.sampler = FlowEulerGuidanceIntervalSampler(sigma_min)

        self.voxel_lens = []
        for cur_level_idx in range(self.level_num):
            cur_voxel_len = base_voxel_size * (2 ** cur_level_idx)
            self.voxel_lens.append(cur_voxel_len)

        self.update_param_grad()

    def update_param_grad(self):
        for cur_name, cur_param in self.tex_vae.named_parameters():
            cur_param.requires_grad = False

        for cur_name, cur_param in self.flux_model.named_parameters():
            cur_param.requires_grad = False

        for cur_name, cur_param in self.tex_flowmodel.named_parameters():
            cur_param.requires_grad = True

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
        self.decoder.convert_to_fp16()

    def convert_to_fp32(self) -> None:
        """
        Convert the torso of the model to float32.
        """
        self.use_fp16 = False
        self.dtype = torch.float32
        self.encoder.convert_to_fp32()
        self.decoder.convert_to_fp32()

    def extract_latents(self, sparse_data, sample_posterior=True, return_raw=False):
        with torch.no_grad():
            encoder_results = self.tex_vae.encoder(sparse_data, sample_posterior=sample_posterior, return_raw=return_raw)
        return encoder_results

    def decoder_forward(self, input_z,sp_extrinsics, sp_intrinsics):
        with torch.no_grad():
            encoder_results = self.tex_vae.decoder_forward(input_z)[0]
            render_result = self.tex_vae.render_forward(encoder_results, sp_extrinsics, sp_intrinsics)
        return render_result

    def get_flux_latents(self, input_image, render_shape):
        image_tensor = (input_image - 0.5) * 2
        image_tensor = image_tensor.to(self.flux_model.dtype).permute(0, 3, 1, 2)
        with torch.no_grad():
            latent_tensor = self.flux_model.encode(
                image_tensor).latent_dist.sample() * self.flux_model.config.scaling_factor

        latent_tensor = torch.nn.functional.interpolate(latent_tensor, render_shape, mode='bilinear')
        return latent_tensor.permute(0, 2, 3, 1)

    def forward(self, x: sp.SparseTensor, sample_posterior=True, return_raw=False):

        encoder_results = self.encoder(x, sample_posterior=sample_posterior, return_raw=return_raw)

        if return_raw:
            z, mean, logvar = encoder_results
        else:
            z = encoder_results

        decoder_result = self.decoder(z)

        return decoder_result

    def inference_flow(self, input_sp_gt_latent, cond_dict, inference_steps=10, rescale_t=1.0, cfg_strength=3.0):

        noise = torch.randn_like(input_sp_gt_latent.feats)
        noise = input_sp_gt_latent.replace(feats=noise)
        results = self.sampler.sample(self.tex_flowmodel, noise, cond_dict['cond'], neg_cond=cond_dict['neg_cond'],
                                      steps=inference_steps, rescale_t=rescale_t, cfg_strength=cfg_strength)
        return results

    def inference_pipe(self, input_sp_gt_latent, condition_dict, sp_extrinsics, sp_intrinsics):
        vae_result = self.decoder_forward(input_sp_gt_latent, sp_extrinsics, sp_intrinsics)
        flow_latents = self.inference_flow(input_sp_gt_latent, condition_dict).samples
        print(flow_latents.feats[0, :], input_sp_gt_latent.feats[0, :])
        flow_result = self.decoder_forward(flow_latents, sp_extrinsics, sp_intrinsics)
        return vae_result, flow_result


    def inference_pipe_eval(self, input_sp_gt_latent, condition_dict, latent_mean, latent_std,
                            sp_extrinsics, sp_intrinsics, euler_scheduler, num_inference_steps=50, cfg_strentgh=-1):

        device = input_sp_gt_latent.device
        latents = torch.randn_like(input_sp_gt_latent.feats)
        latents = input_sp_gt_latent.replace(feats=latents)

        timesteps, num_inference_steps = retrieve_timesteps(euler_scheduler, num_inference_steps, device, sigmas=None)
        for i, t in enumerate(timesteps):

            timestep = t.unsqueeze(-1)
            if cfg_strentgh > 0 and condition_dict['cond'] is not None:
                noise_uncond_pred = self.tex_flowmodel(latents, timestep, condition_dict['neg_cond'])
                noise_cond_pred = self.tex_flowmodel(latents, timestep, condition_dict['cond'])
                noise_pred = noise_uncond_pred + cfg_strentgh * (noise_cond_pred - noise_uncond_pred)
            else:
                noise_pred = self.tex_flowmodel(latents, timestep, condition_dict['neg_cond'])

            # compute the previous noisy sample x_t -> x_t-1
            latents = euler_scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        latents = latents.replace(feats=(latents.feats * latent_std + latent_mean))

        flow_result = self.decoder_forward(latents, sp_extrinsics, sp_intrinsics)
        return flow_result

    def inference_pipe_self(self, input_sp_gt_latent, condition_dict, euler_scheduler,
                            sp_extrinsics, sp_intrinsics,
                            latent_mean, latent_std,
                            num_inference_steps=50, cfg_strentgh=3.0, render_gt=True):

        device = input_sp_gt_latent.device
        latents = torch.randn_like(input_sp_gt_latent.feats)
        latents = input_sp_gt_latent.replace(feats=latents)

        timesteps, num_inference_steps = retrieve_timesteps(euler_scheduler, num_inference_steps, device, sigmas=None)
        for i, t in enumerate(timesteps):

            timestep = t.unsqueeze(-1)
            if cfg_strentgh > 0 and condition_dict['cond'] is not None:
                noise_uncond_pred = self.tex_flowmodel(latents, timestep, condition_dict['neg_cond'])
                noise_cond_pred = self.tex_flowmodel(latents, timestep, condition_dict['cond'])
                noise_pred = noise_uncond_pred + cfg_strentgh * (noise_cond_pred - noise_uncond_pred)
            else:
                noise_pred = self.tex_flowmodel(latents, timestep, condition_dict['neg_cond'])

            # compute the previous noisy sample x_t -> x_t-1
            latents = euler_scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        latents = latents.replace(feats=(latents.feats * latent_std + latent_mean))

        if render_gt:
            vae_result = self.decoder_forward(input_sp_gt_latent, sp_extrinsics, sp_intrinsics)
        else:
            vae_result = None
        flow_result = self.decoder_forward(latents, sp_extrinsics, sp_intrinsics)

        return vae_result, flow_result

    def inference_mnist(self, input_sp_gt_latent, euler_scheduler, num_inference_steps=50, cfg_strentgh=-1):

        device = input_sp_gt_latent.device
        latents = torch.randn_like(input_sp_gt_latent.feats)
        latents = input_sp_gt_latent.replace(feats=latents)

        timesteps, num_inference_steps = retrieve_timesteps(euler_scheduler, num_inference_steps, device, sigmas=None)
        for i, t in enumerate(timesteps):
            timestep = t.unsqueeze(-1)
            noise_pred = self.tex_flowmodel(latents, timestep, cond=None)

            # compute the previous noisy sample x_t -> x_t-1
            latents = euler_scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        feats = (latents.feats + 1.0) / 2
        feats = torch.clip(feats, 0, 1)
        return feats