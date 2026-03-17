import copy
import copyreg
from typing import *
import torch
import json
import inspect
import torch.nn as nn
import torch.nn.functional as F
from earthcrafter.modules import sparse as sp

from earthcrafter.models.sparse_struct_vae import SparseHierStructVAE
from .struct_flow_net import StructFlowModel
from .struct_refine_flow_net import StructRefineFlowModel
from earthcrafter.pipelines.samplers.flow_euler import FlowEulerCfgSampler, FlowEulerGuidanceIntervalSampler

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


class StructRefineFlowPipe(nn.Module):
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

    def __init__(self, hparams,):
        super().__init__()

        self.struct_vae = SparseHierStructVAE(hparams.struct_vae_network)
        self.struct_vae.eval()

        self.struct_flowmodel = StructRefineFlowModel(**hparams.structflow_network)

        sigma_min = getattr(hparams.flow_param, 'sigma_min', 0)
        self.sampler = FlowEulerGuidanceIntervalSampler(sigma_min)

        self.update_param_grad()

        self.flow_params = copy.deepcopy(hparams.flow_param)

        self.latent_resolution = hparams.structflow_network.latent_resolution
        self.min_valid_rate = 1.0 / self.latent_resolution
        self.activate_count_threshold = getattr(self.flow_params, 'activate_count_threshold', 17)
        self.activate_value_threshold = getattr(self.flow_params, 'activate_value_threshold', 0.3)
        self.inference_vae_decoder = getattr(self.flow_params, 'inference_vae_decoder', False)

        print('[StructRefineFlowPipe]activate_count_threshold:{}, activate_value_threshold:{}'.format(self.activate_count_threshold, self.activate_value_threshold))

    def update_param_grad(self):
        for cur_name, cur_param in self.struct_vae.named_parameters():
            cur_param.requires_grad = False

        for cur_name, cur_param in self.struct_flowmodel.named_parameters():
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

    def get_sparse_top_percent(self, src_dense_feats, dense_tensor, percent=0.15):
        n, h, w, m = dense_tensor.shape
        total_elements = h * w * m
        k = int(total_elements * percent)  # Calculate 15% of total elements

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

    def extract_sparse_latents(self, input_dense_latents):
        if self.struct_flowmodel.struct_type == 'append':
            latent_sum = input_dense_latents[:, -1, ...]
            mask = latent_sum > self.activate_value_threshold
            valid_rate = torch.sum(mask) / mask.numel()

            coords = torch.argwhere(mask)
            feats = input_dense_latents.permute(0, 2, 3, 4, 1)[mask, :]
            # print('Rate:{0:.4f}'.format(valid_rate))
            # if valid_rate > 0.15:
            #     coords, feats = self.get_sparse_top_percent(input_dense_latents, latent_sum)
            if valid_rate < self.min_valid_rate:
                coords, feats = self.get_sparse_top_percent(input_dense_latents, latent_sum, percent=self.min_valid_rate)
            # else:
            #     coords = torch.argwhere(mask)
            #     feats = input_dense_latents.permute(0, 2, 3, 4, 1)[mask, :]
        else:
            latent_sum = torch.abs(input_dense_latents + self.struct_flowmodel.gt_value) < self.activate_value_threshold
            latent_sum = torch.sum(latent_sum, dim=1)
            mask = latent_sum < self.activate_count_threshold  # 16 is the max value of gt_latent, average is 5, so small 17 maybe the

            valid_rate = torch.sum(mask) / mask.numel()
            if valid_rate > 0.15:
                coords, feats = self.get_sparse_top_percent(input_dense_latents, latent_sum)
            else:
                if valid_rate < self.min_valid_rate:
                    coords, feats = self.get_sparse_top_percent(input_dense_latents, latent_sum, percent=self.min_valid_rate)
                else:
                    coords = torch.argwhere(mask)
                    feats = input_dense_latents.permute(0, 2, 3, 4, 1)[mask, :]

        return coords, feats

    def assign_sparse_to_dense(self, input_dense_data, input_sp_data):
        n, c, h, w, t = input_dense_data.shape
        dense_data = input_dense_data.permute(0, 2, 3, 4, 1) #ncthw->nthwc
        coords = input_sp_data.coords

        struct_feat = None
        if self.struct_flowmodel.struct_type == 'append':
            struct_dense_feat = dense_data[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3], -1]
            struct_sparse_feat = input_sp_data.feats[:, -1]
            struct_feat = struct_dense_feat * self.struct_flowmodel.struct_merge_dense_weight + struct_sparse_feat * (1 - self.struct_flowmodel.struct_merge_dense_weight)

        dense_data[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3], :] = input_sp_data.feats

        if struct_feat is not None:
            dense_data[coords[:, 0], coords[:, 1], coords[:, 2], coords[:, 3], -1] = struct_feat

        return dense_data.permute(0, 4, 1, 2, 3) #nthwc->ncthw

    def encoder_forward(self,  x: sp.SparseTensor, sample_posterior=True, return_raw=False):
        with torch.no_grad():
            encoder_results = self.struct_vae.encoder_forward(x, sample_posterior=sample_posterior, return_raw=return_raw)
        return encoder_results #dict

    def decoder_forward(self, input_z):
        with torch.no_grad():
            if self.inference_vae_decoder:
                encoder_results = self.struct_vae.decoder(input_z)
            else:
                encoder_results = None
        return encoder_results #sp_feats

    def forward(self, x: sp.SparseTensor, sample_posterior=True, return_raw=False):

        encoder_results = self.struct_vae.encoder_forward(x, sample_posterior=sample_posterior, return_raw=return_raw)

        if return_raw:
            z, mean, logvar = encoder_results['z'], encoder_results['mean'], encoder_results['logvar']
        else:
            z = encoder_results

        if self.inference_vae_decoder:
            decoder_result = self.struct_vae.decoder(z)
        else:
            decoder_result = None

        return decoder_result

    def get_sigmas(self, noise_scheduler, timesteps, n_dim=4, dtype=torch.float32, device='cuda'):
        sigmas = noise_scheduler.sigmas.to(device=device, dtype=dtype)
        schedule_timesteps = noise_scheduler.timesteps.to(device)
        timesteps = timesteps.to(device)
        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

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

    def inference_pipe_eval(self, input_dense_latent, condition_dict, latent_mean, latent_std,
                            euler_scheduler, num_inference_steps=50, cfg_strentgh=-1):

        device = input_dense_latent.device
        latents = torch.randn_like(input_dense_latent)
        batch_size = latents.shape[0]

        timesteps, num_inference_steps = retrieve_timesteps(euler_scheduler, num_inference_steps, device, sigmas=None)
        for i, t in enumerate(timesteps):
            timestep = t.unsqueeze(-1)
            cur_sigmas = self.get_sigmas(euler_scheduler, timesteps=timestep, n_dim=latents.ndim, dtype=latents.dtype, device=device)
            cur_sigmas = cur_sigmas.reshape(batch_size, 1, 1, 1, 1)

            timestep = timestep.to(latents.dtype)
            if cfg_strentgh > 0 and condition_dict['cond'] is not None:
                noise_uncond_dense_h, noise_uncond_sparse_h = self.struct_flowmodel(latents, timestep, condition_dict['neg_cond'], cond_types=['un-cond'], sigmas=cur_sigmas)
                noise_uncond_pred = self.assign_sparse_to_dense(noise_uncond_dense_h, noise_uncond_sparse_h)
                noise_cond_dense_h, noise_cond_sparse_h = self.struct_flowmodel(latents, timestep, condition_dict['cond'], cond_types=[condition_dict['cond_type']], sigmas=cur_sigmas)
                noise_cond_pred = self.assign_sparse_to_dense(noise_cond_dense_h, noise_cond_sparse_h)
                noise_pred = noise_uncond_pred + cfg_strentgh * (noise_cond_pred - noise_uncond_pred)
            else:
                noise_uncond_dense_h, noise_uncond_sparse_h = self.struct_flowmodel(latents, timestep, condition_dict['neg_cond'], cond_types=['un-cond'], sigmas=cur_sigmas)
                noise_pred = self.assign_sparse_to_dense(noise_uncond_dense_h, noise_uncond_sparse_h)
            # compute the previous noisy sample x_t -> x_t-1
            latents = euler_scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        sparse_coords, sparse_feats = self.extract_sparse_latents(latents)
        sparse_feats[:, :latent_std.shape[1]] = sparse_feats[:, :latent_std.shape[1]] * latent_std + latent_mean
        sp_latents = sp.SparseTensor(coords=sparse_coords.to(torch.int32), feats=sparse_feats)
        if self.struct_flowmodel.use_struct_decoder:
            flow_result = self.decoder_forward(sp_latents)
        else:
            flow_result = None
        return sp_latents, flow_result
