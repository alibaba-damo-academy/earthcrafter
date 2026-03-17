from typing import *
import torch
import json
import copy
import inspect
import torch.nn as nn
from earthcrafter.modules import sparse as sp
from .struct_only_flow_net import StructOnlyFlowModel
from earthcrafter.models.sparse_struct_vae import SparseHierStructVAE
from .struct_latent_refine_net import StructLatentRefineFlowModel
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


class StructLatentRefinePipe2(nn.Module):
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
        struct_vae_weights = torch.load(hparams.struct_vae_network.pretrained_path, map_location="cpu")
        self.struct_vae.load_state_dict(struct_vae_weights['module'], strict=True)
        print("[Load struct_vae_weight] from path:{}".format(hparams.struct_vae_network.pretrained_path))
        del struct_vae_weights
        self.struct_vae.eval()
        print('[StructLatentRefinePipe2] struct_vae init done')

        self.structonly_flowmodel = StructOnlyFlowModel(**hparams.structonly_flow_network)
        structonly_weights = torch.load(hparams.structonly_flow_network.pretrained_path, map_location="cpu")
        self.structonly_flowmodel.load_state_dict(structonly_weights['module'], strict=True)
        print("[Load structonlyflow_weight] from path:{}".format(hparams.structonly_flow_network.pretrained_path))
        del structonly_weights
        self.structonly_flowmodel.eval()
        print('[StructLatentRefinePipe2] structonly_flowmodel init done')

        self.struct_flowmodel = StructLatentRefineFlowModel(**hparams.structflow_network)

        sigma_min = getattr(hparams.flow_param, 'sigma_min', 0)
        self.sampler = FlowEulerGuidanceIntervalSampler(sigma_min)

        self.update_param_grad()

        self.flow_params = copy.deepcopy(hparams.flow_param)
        self.latent_resolution = hparams.structflow_network.latent_resolution
        self.min_valid_rate = 1.0 / self.latent_resolution

        self.dense_gt_value = getattr(self.flow_params, 'dense_gt_value', 1.0)
        self.structonly_inference_steps = getattr(self.flow_params, 'structonly_inference_steps', 5)
        self.structonly_cfg_strength = getattr(self.flow_params, 'structonly_cfg_strength', 4.0)
        self.inference_vae_decoder = getattr(self.flow_params, 'inference_vae_decoder', False)
        self.activate_count_threshold = getattr(self.flow_params, 'activate_count_threshold', 17)
        self.activate_value_threshold = getattr(self.flow_params, 'activate_value_threshold', 0.3)
        print('[StructLatentRefinePipe]activate_count_threshold:{}, activate_value_threshold:{}'.format(self.activate_count_threshold, self.activate_value_threshold))

    def update_param_grad(self):
        for cur_name, cur_param in self.struct_vae.named_parameters():
            cur_param.requires_grad = False

        for cur_name, cur_param in self.structonly_flowmodel.named_parameters():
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

    def get_sparse_top_percent(self, src_sp_feats, activate_values, percent=0.15):

        value_list = []
        coord_list = []
        for cur_bidx in range(src_sp_feats.shape[0]):  # for each item
            cur_latent_slice = src_sp_feats.layout[cur_bidx]
            cur_latent_feats = src_sp_feats.feats[cur_latent_slice, :]
            cur_latent_coords = src_sp_feats.coords[cur_latent_slice, :]
            cur_activate_values = activate_values[cur_latent_slice]

            cur_mask = cur_activate_values < self.activate_count_threshold  # 16 is the max value of gt_latent, average is 5, so small 17 maybe the

            cur_valid_rate = torch.sum(cur_mask) / cur_mask.numel()
            if cur_valid_rate > self.min_valid_rate:
                cur_coords = cur_latent_coords[cur_mask, :]
                cur_feats = cur_latent_feats[cur_mask, :]
            else:
                cur_k = int(cur_activate_values.shape[0] * percent)  # Calculate 15% of total elements
                cur_threshold = torch.sort(cur_activate_values.reshape(-1), descending=True)[0][cur_k]
                cur_mask = cur_activate_values >= cur_threshold

                cur_coords = cur_latent_coords[cur_mask, :]
                cur_feats = cur_latent_feats[cur_mask, :]
            value_list.append(cur_feats)
            coord_list.append(cur_coords)

        values = torch.cat(value_list, dim=0)
        indices = torch.cat(coord_list)
        return indices, values

    def extract_sparse_latents(self, input_sp_latents):  # input shape is nchwt

        latent_sum = torch.abs(input_sp_latents.feats + self.struct_flowmodel.gt_value) < self.activate_value_threshold
        latent_sum = torch.sum(latent_sum, dim=1) #n,
        mask = latent_sum < self.activate_count_threshold  # 16 is the max value of gt_latent, average is 5, so small 17 maybe the

        valid_rate = torch.sum(mask) / mask.numel()
        if valid_rate < self.min_valid_rate:
            coords, feats = self.get_sparse_top_percent(input_sp_latents, latent_sum, percent=self.min_valid_rate)
        else:
            coords = input_sp_latents.coords[mask, :]
            feats = input_sp_latents.feats[mask, :]

        return coords, feats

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

    def prepare_dense_gt_latent(self, input_latents):
        batch_size = input_latents.shape[0]

        coords = input_latents.coords
        dense_latents = torch.zeros((batch_size, 1, self.latent_resolution, self.latent_resolution,
                                     self.latent_resolution), dtype=input_latents.feats.dtype).to(
            input_latents.feats.device, dtype=input_latents.feats.dtype) - self.dense_gt_value
        dense_latents[coords[:, 0], :, coords[:, 1], coords[:, 2], coords[:, 3]] = self.dense_gt_value

        # print('SparseRate:{}'.format(100 * input_latents.coords.shape[0] / (input_latent_resolution * input_latent_resolution * input_latent_resolution * batch_size)))
        return dense_latents

    def get_dense_top_percent(self, dense_tensor, percent=0.15):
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
            if cur_indices.shape[0] > k:
                cur_indices = cur_indices[:k, :]

            cur_indices[:, 0] += cur_bidx
            # cur_values = src_dense_feats[cur_indices[:, 0], :, cur_indices[:, 1], cur_indices[:, 2], cur_indices[:, 3]]

            # value_list.append(cur_values)
            coord_list.append(cur_indices)

        # values = torch.cat(value_list, dim=0)
        indices = torch.cat(coord_list)
        return indices

    def extract_structonly_sparse_latents(self, input_dense_latents):  # input shape is nchwt
        # if input_dense_latents.ndim == 5:
        latent_sum = input_dense_latents[:, 0, ...]
        struct_activate_value = torch.rand(1) * 0.8 - 0.5 #[-0.5, 0.3]
        mask = latent_sum > struct_activate_value.to(latent_sum)

        coords = torch.argwhere(mask)
        valid_rate = torch.sum(mask) / mask.numel()
        if valid_rate > 0.18:
            coords = self.get_dense_top_percent(latent_sum, percent=0.18)

        if valid_rate < self.min_valid_rate:
            coords = self.get_dense_top_percent(latent_sum, percent=self.min_valid_rate*5.0)

        return coords

    def structonly_inference(self, input_dense_noise, image_condition_dict, euler_scheduler):

        device = input_dense_noise.device
        latents = input_dense_noise

        cfg_strength = torch.rand(1).to(device) * self.structonly_cfg_strength + 1.0
        inference_steps = torch.randint(self.structonly_inference_steps // 2, self.structonly_inference_steps, (1,)).item()
        # dense_gt = self.prepare_dense_gt_latent(input_gt_latent)

        timesteps, num_inference_steps = retrieve_timesteps(euler_scheduler, inference_steps, device, sigmas=None)
        for i, t in enumerate(timesteps):

            timestep = t.unsqueeze(-1).to(latents.dtype)
            noise_uncond_pred = self.structonly_flowmodel(latents, timestep, image_condition_dict['neg_cond'], cond_types=['un-cond'])
            noise_cond_pred = self.structonly_flowmodel(latents, timestep, image_condition_dict['cond'], cond_types=[image_condition_dict['cond_type']])
            noise_pred = noise_uncond_pred + cfg_strength.to(latents.dtype) * (noise_cond_pred - noise_uncond_pred)

            # compute the previous noisy sample x_t -> x_t-1
            latents = euler_scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        #latents is nchwt
        sparse_coords = self.extract_structonly_sparse_latents(latents)
        sp_latents = sp.SparseTensor(coords=sparse_coords.to(torch.int32), feats=sparse_coords.to(latents.dtype))
        return sp_latents

    def inference_pipe_eval(self, input_sp_gt_latent, condition_dict, latent_mean, latent_std,
                            euler_scheduler, num_inference_steps=25, cfg_strentgh=-1):

        device = input_sp_gt_latent.device
        latents = torch.randn_like(input_sp_gt_latent.feats)
        latents = input_sp_gt_latent.replace(feats=latents)

        timesteps, num_inference_steps = retrieve_timesteps(euler_scheduler, num_inference_steps, device, sigmas=None)
        for i, t in enumerate(timesteps):

            timestep = t.unsqueeze(-1)
            if cfg_strentgh > 0 and condition_dict['cond'] is not None:
                noise_uncond_pred = self.struct_flowmodel(latents, timestep, condition_dict['neg_cond'], cond_types=['un-cond'])
                noise_cond_pred = self.struct_flowmodel(latents, timestep, condition_dict['cond'],  cond_types=[condition_dict['cond_type']])
                noise_pred = noise_uncond_pred + cfg_strentgh * (noise_cond_pred - noise_uncond_pred)
            else:
                noise_pred = self.struct_flowmodel(latents, timestep, condition_dict['neg_cond'],  cond_types=['un-cond'])

            # compute the previous noisy sample x_t -> x_t-1
            latents = euler_scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        sparse_coords, sparse_feats = self.extract_sparse_latents(latents)
        sparse_feats = sparse_feats * latent_std + latent_mean
        sp_latents = sp.SparseTensor(coords=sparse_coords.to(torch.int32), feats=sparse_feats)

        if not self.inference_vae_decoder:
            flow_result = None
        else:
            flow_result = self.decoder_forward(sp_latents)
        return sp_latents, flow_result
