from typing import *
import torch
import json
import copy
import inspect
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from earthcrafter.modules import sparse as sp
from earthcrafter.modules.utils import sp_to_vdb, vdb_to_sp
from earthcrafter.utils.general_utils import load_mean_std
from earthcrafter.models.sparse_struct_vae import SparseHierStructVAE
from .struct_only_flow_net import StructOnlyFlowModel
from .struct_only_flow_cross_add_net import StructOnlyCrossAddFlowModel
from .struct_only_flow_cross_net import StructOnlyCrossFlowModel
from .struct_latent_refine_net import StructLatentRefineFlowModel
from .sparse_texture_flow3 import SLatTextureFlowModel3
from .sparse_texture_cross_flow import SLatTextureFlowCrossModel
from .struct_flow_net import StructDenseFlowModel
from .struct_latent_refine_hiernet import StructLatentRefineHierFlowModel
from .struct_latent_refine_condcross_hiernet import StructLatentRefineCrossHierFlowModel
from .sparse_vae import SparseFluxVAE
from .sparse_struct_vae import SparseHierStructVAE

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


class OverallGenerationPipe(nn.Module):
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

    def __init__(self, hparams, ):
        super().__init__()

        self.tex_vae = SparseFluxVAE(hparams.gs_vae_network)
        tex_vae_weights = torch.load(hparams.gs_vae_network.pretrained_path, map_location="cpu")
        self.tex_vae.load_state_dict(tex_vae_weights['module'], strict=True)
        print("[Load text_vae_weights] from path:{}".format(hparams.gs_vae_network.pretrained_path))
        del tex_vae_weights
        self.tex_vae.eval()

        weight_dtype = self.tex_vae.encoder.out_layer.weight.dtype
        self.tex_vae_mean, self.tex_vae_std = load_mean_std(hparams, weight_dtype=weight_dtype,
                                                            device=self.tex_vae.device, load_type='gs')
        print('[OverallGenerationPipe] tex_vae init done')

        self.struct_vae = SparseHierStructVAE(hparams.struct_vae_network)
        struct_vae_weights = torch.load(hparams.struct_vae_network.pretrained_path, map_location="cpu")
        self.struct_vae.load_state_dict(struct_vae_weights['module'], strict=True)
        print("[Load struct_vae_weight] from path:{}".format(hparams.struct_vae_network.pretrained_path))
        del struct_vae_weights
        weight_dtype = self.struct_vae.encoder.out_layer.weight.dtype
        self.struct_vae.eval()
        self.struct_vae_mean, self.struct_vae_std = load_mean_std(hparams, weight_dtype=weight_dtype,
                                                                  device=self.struct_vae.device, load_type='struct')
        print('[OverallGenerationPipe] struct_vae init done')

        flux_vae = AutoencoderKL.from_pretrained(FLUX_MODEL_DIR, subfolder="vae")
        flux_vae = flux_vae
        flux_vae.set_attn_processor(AttnProcessor2_0())
        flux_vae.eval()
        self.flux_model = flux_vae
        print('[OverallGenerationPipe] flux_vae init done')

        if hasattr(hparams, 'texflow_type') and hparams.texflow_type == 'cross':
            self.tex_flowmodel = SLatTextureFlowCrossModel(**hparams.texflow_network)
            tex_flowmodel_weights = torch.load(hparams.texflow_network.pretrained_path, map_location="cpu")
            self.tex_flowmodel.load_state_dict(tex_flowmodel_weights['module'], strict=True)
            print("[Load texflow_weight] from path:{}".format(hparams.texflow_network.pretrained_path))
            del tex_flowmodel_weights
            self.tex_flowmodel.eval()
        else:
            self.tex_flowmodel = SLatTextureFlowModel3(**hparams.texflow_network)
            tex_flowmodel_weights = torch.load(hparams.texflow_network.pretrained_path, map_location="cpu")
            self.tex_flowmodel.load_state_dict(tex_flowmodel_weights['module'], strict=True)
            print("[Load texflow_weight] from path:{}".format(hparams.texflow_network.pretrained_path))
            del tex_flowmodel_weights
            self.tex_flowmodel.eval()

        print('[OverallGenerationPipe] tex_flowmodel init done')
        self.use_dilate = False

        if hasattr(hparams, 'structdense_flow_network') and hparams.struct_type == 'dense':
            self.structdense_flowmodel = StructDenseFlowModel(**hparams.structdense_flow_network)
            structdense_weights = torch.load(hparams.structdense_flow_network.pretrained_path, map_location="cpu")
            self.structdense_flowmodel.load_state_dict(structdense_weights['module'], strict=True)
            print("[Load structdense_weights] from path:{}".format(hparams.structdense_flow_network.pretrained_path))
            del structdense_weights
            self.structdense_flowmodel.eval()
            print('[OverallGenerationPipe] structdense_weights init done')
        else:
            if hparams.classflow_type == 'add':
                self.structonly_flowmodel = StructOnlyFlowModel(**hparams.structonly_flow_network)
                structonly_weights = torch.load(hparams.structonly_flow_network.pretrained_path, map_location="cpu")
                self.structonly_flowmodel.load_state_dict(structonly_weights['module'], strict=True)
                print("[Load structonlyflow_weight] from path:{}".format(hparams.structonly_flow_network.pretrained_path))
                del structonly_weights
            elif hparams.classflow_type == 'cross':
                self.structonly_flowmodel = StructOnlyCrossFlowModel(**hparams.structonly_flow_network)
                structonly_weights = torch.load(hparams.structonly_flow_network.pretrained_path, map_location="cpu")
                self.structonly_flowmodel.load_state_dict(structonly_weights['module'], strict=True)
                print("[Load structonlyflow_weight] from path:{}".format(hparams.structonly_flow_network.pretrained_path))
                del structonly_weights
            elif hparams.classflow_type == 'addcross':
                self.structonly_flowmodel = StructOnlyCrossAddFlowModel(**hparams.structonly_flow_network)
                structonly_weights = torch.load(hparams.structonly_flow_network.pretrained_path, map_location="cpu")
                self.structonly_flowmodel.load_state_dict(structonly_weights['module'], strict=True)
                print("[Load structonlyflow_weight] from path:{}".format(hparams.structonly_flow_network.pretrained_path))
                del structonly_weights
            self.structonly_flowmodel.eval()
            print('[OverallGenerationPipe] structonly_flowmodel init done')

            if hasattr(hparams, 'refine_type') and hparams.refine_type == 'dilate':
                self.use_dilate = True
                self.structrefine_flowmodel = StructLatentRefineHierFlowModel(**hparams.structrefine_flow_network)
                structrefine_weights = torch.load(hparams.structrefine_flow_network.pretrained_path, map_location="cpu")
                self.structrefine_flowmodel.load_state_dict(structrefine_weights['module'], strict=True)
                print("[Load StructLatentRefineHierFlowModel weight] from path:{}".format(hparams.structrefine_flow_network.pretrained_path))
                del structrefine_weights
                self.structrefine_flowmodel.eval()
            elif hasattr(hparams, 'refine_type') and hparams.refine_type == 'cross':
                self.use_dilate = True
                self.structrefine_flowmodel = StructLatentRefineCrossHierFlowModel(**hparams.structrefine_flow_network)
                structrefine_weights = torch.load(hparams.structrefine_flow_network.pretrained_path, map_location="cpu")
                self.structrefine_flowmodel.load_state_dict(structrefine_weights['module'], strict=True)
                print("[Load StructLatentRefineCrossHierFlowModel weight] from path:{}".format(hparams.structrefine_flow_network.pretrained_path))
                del structrefine_weights
                self.structrefine_flowmodel.eval()
            else:
                self.structrefine_flowmodel = StructLatentRefineFlowModel(**hparams.structrefine_flow_network)
                structrefine_weights = torch.load(hparams.structrefine_flow_network.pretrained_path, map_location="cpu")
                self.structrefine_flowmodel.load_state_dict(structrefine_weights['module'], strict=True)
                print("[Load StructLatentRefineFlowModel weight] from path:{}".format(hparams.structrefine_flow_network.pretrained_path))
                del structrefine_weights
                self.structrefine_flowmodel.eval()
            print('[OverallGenerationPipe] structrefine_flowmodel init done')



        sigma_min = getattr(hparams.flow_param, 'sigma_min', 0)
        self.sampler = FlowEulerGuidanceIntervalSampler(sigma_min)

        self.update_param_grad()

        self.flow_params = copy.deepcopy(hparams.flow_param)
        self.latent_resolution = hparams.structonly_flow_network.latent_resolution
        self.scene_resolution = getattr(self.flow_params, 'scene_resolution', 360)
        self.min_valid_rate = 1.0 / self.latent_resolution * 1.2
        self.max_valid_rate = 0.16
        self.struct_activate_value_threshold = getattr(self.flow_params, 'struct_activate_value_threshold', 0.0)
        self.refine_activate_value_threshold = getattr(self.flow_params, 'refine_activate_value_threshold', 0.3)
        self.refine_activate_count_threshold = getattr(self.flow_params, 'refine_activate_count_threshold', 17)

        struct_level_num = len(self.struct_vae.encoder.model_channels)
        self.voxel_lens = []
        for i in range(struct_level_num):
            cur_voxel_len = 1.0 / self.scene_resolution * (2 ** i)
            self.voxel_lens.append(cur_voxel_len)

        print('[OverallGenerationPipe]struct_activate_value_threshold:{}, '
              'refine_activate_value_threshold:{} '
              'refine_activate_count_threshold:{}'.format(self.struct_activate_value_threshold,
                                                          self.refine_activate_value_threshold,
                                                          self.refine_activate_count_threshold))

        self.volume_count = self.latent_resolution**3
        self.dilation_len = getattr(self.flow_params, 'dilation_len', 3)
        self.nearest_len = getattr(self.flow_params, 'nearest_len', 3)
        self.dilate_range = np.arange(0, self.dilation_len) - self.dilation_len // 2
        self.dilation_offsets = self.get_dilation_offsets()

        self.nearest_range = np.arange(self.nearest_len)
        self.nearest_offsets = self.get_nearest_offsets()

    def get_dilation_offsets(self):

        offsets = []

        for i in self.dilate_range:
            for j in self.dilate_range:
                for k in self.dilate_range:
                    cur_ijk = [i, j, k]
                    offsets.append(cur_ijk)

        return np.array(offsets)


    def get_nearest_offsets(self):

        offsets = []
        for i in self.nearest_range:
            for j in self.nearest_range:
                for k in self.nearest_range:
                    cur_ijk = [i, j, k]
                    offsets.append(cur_ijk)

        return np.array(offsets)


    def update_param_grad(self):
        for cur_name, cur_param in self.named_parameters():
            cur_param.requires_grad = False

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


    def to_tensor(self, input_data):
        if isinstance(input_data, np.ndarray):
            return torch.from_numpy(input_data)
        return input_data

    def to_numpy(self, input_data):
        if isinstance(input_data, torch.Tensor):
            return input_data.detach().cpu().numpy()
        return input_data

    def get_dense_top_percent(self, src_dense_feats, dense_tensor, percent=0.15):
        n, h, w, m = dense_tensor.shape
        total_elements = h * w * m
        k = int(total_elements * percent)  # Calculate 15% of total elements

        value_list = []
        coord_list = []
        for cur_bidx in range(n):
            cur_dense_tensor = dense_tensor[cur_bidx:cur_bidx + 1]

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
            cur_values = src_dense_feats[cur_indices[:, 0], :, cur_indices[:, 1], cur_indices[:, 2], cur_indices[:, 3]]

            value_list.append(cur_values)
            coord_list.append(cur_indices)

        values = torch.cat(value_list, dim=0)
        indices = torch.cat(coord_list)
        return indices, values

    def get_sparse_top_percent(self, src_sp_feats, activate_values):

        value_list = []
        coord_list = []
        for cur_bidx in range(src_sp_feats.shape[0]):  # for each item
            cur_latent_slice = src_sp_feats.layout[cur_bidx]
            cur_latent_feats = src_sp_feats.feats[cur_latent_slice, :]
            cur_latent_coords = src_sp_feats.coords[cur_latent_slice, :]
            cur_activate_values = activate_values[cur_latent_slice]

            cur_mask = cur_activate_values < self.refine_activate_count_threshold  # 16 is the max value of gt_latent, average is 5, so small 17 maybe the

            cur_valid_rate = torch.sum(cur_mask) / self.volume_count
            
            if self.min_valid_rate <= cur_valid_rate and cur_valid_rate <= self.max_valid_rate:
                cur_coords = cur_latent_coords[cur_mask, :]
                cur_feats = cur_latent_feats[cur_mask, :]
            else:
                cur_k = int(self.max_valid_rate * self.volume_count)  # Calculate 15% of total elements
                if cur_valid_rate < self.min_valid_rate:
                    cur_k = int(self.min_valid_rate * self.volume_count)  # Calculate 15% of total elements

                if cur_k < cur_activate_values.shape[0]:
                    cur_threshold = torch.sort(cur_activate_values.reshape(-1), descending=True)[0][cur_k]
                    cur_mask = cur_activate_values >= cur_threshold

                    # Get values and indices
                    cur_indices = torch.nonzero(cur_mask).squeeze()
                    if cur_indices.shape[0] > cur_k:
                        cur_indices = cur_indices[:cur_k]
                    cur_coords = cur_latent_coords[cur_indices, :]
                    cur_feats = cur_latent_feats[cur_indices, :]
                else:
                    cur_coords = cur_latent_coords
                    cur_feats = cur_latent_feats

            value_list.append(cur_feats)
            coord_list.append(cur_coords)

        values = torch.cat(value_list, dim=0)
        coords = torch.cat(coord_list, dim=0)
        return coords, values

    def unique(self, x, dim=-1):
        unique, inverse = torch.unique(x, return_inverse=True, dim=dim)
        perm = torch.arange(inverse.size(dim), dtype=inverse.dtype, device=inverse.device)
        inverse, perm = inverse.flip([dim]), perm.flip([dim])
        return unique, inverse.new_empty(unique.size(dim)).scatter_(dim, inverse, perm)

    def get_down_sp_tensor(self, input_sp_tensor, input_down_scale=8):

        value_list = []
        coord_list = []
        for cur_bidx in range(input_sp_tensor.shape[0]):  # for each item
            cur_latent_slice = input_sp_tensor.layout[cur_bidx]
            cur_latent_feats = input_sp_tensor.feats[cur_latent_slice, :]
            cur_latent_coords = input_sp_tensor.coords[cur_latent_slice, :]

            cur_down_coords = cur_latent_coords[:, 1:] // input_down_scale
            cur_unique_coords, cur_unique_idxs = self.unique(cur_down_coords, dim=0)

            cur_temp_coords = cur_latent_coords[cur_unique_idxs]
            cur_temp_coords[:, 1:] = cur_unique_coords
            cur_temp_feat = cur_latent_feats[cur_unique_idxs]
            coord_list.append(cur_temp_coords)
            value_list.append(cur_temp_feat)
        new_sp_feats = sp.SparseTensor(coords=torch.cat(coord_list, dim=0), feats=torch.cat(value_list, dim=0))
        return new_sp_feats

    def merge_sparse_coord(self, input_pred_sptensor, input_gt_sptensor):

        if input_gt_sptensor is None:
            return input_pred_sptensor

        assert input_pred_sptensor.shape[0] == input_gt_sptensor.shape[0]

        gt_grid = sp_to_vdb(input_gt_sptensor, voxel_len=1, only_grid=True)

        new_gt_coords = []
        new_gt_feats = []

        for cur_bidx in range(gt_grid.grid_count):
            cur_pred_slice = input_pred_sptensor.layout[cur_bidx]
            cur_pred_coords = input_pred_sptensor.coords[cur_pred_slice,]
            cur_pred_mask = gt_grid[cur_bidx].ijk_to_index(cur_pred_coords[:, 1:]).jdata
            cur_mask = cur_pred_mask == -1
            cur_new_coords = cur_pred_coords[cur_mask, :]
            cur_new_feats = input_pred_sptensor.feats[cur_mask, :1]

            cur_gt_coords = input_gt_sptensor.coords
            cur_gt_feats = input_gt_sptensor.feats[:, :1]
            if cur_new_coords.shape[0] > 0:
                print(cur_gt_coords.shape, cur_new_coords.shape)
                cur_gt_coords = torch.cat([cur_gt_coords, cur_new_coords], dim=0)
                cur_gt_feats = torch.cat([cur_gt_feats, cur_new_feats], dim=0)

            # cur_gt_coords = cur_pred_coords[~cur_mask, :]
            # cur_gt_feats = input_pred_sptensor.feats[~cur_mask, :1]
            new_gt_coords.append(cur_gt_coords)
            new_gt_feats.append(cur_gt_feats)

        new_sp_feats = sp.SparseTensor(coords=torch.cat(new_gt_coords, dim=0), feats=torch.cat(new_gt_feats, dim=0))
        return new_sp_feats

    def extract_structonly_sparse_latents(self, input_dense_latents):  # input shape is nchwt
        # if input_dense_latents.ndim == 5:
        latent_sum = input_dense_latents[:, 0, ...]
        mask = latent_sum > self.struct_activate_value_threshold

        coords = torch.argwhere(mask)
        feats = input_dense_latents.permute(0, 2, 3, 4, 1)[mask, :]
        valid_rate = torch.sum(mask) / mask.numel()
        # if valid_rate > 0.15:
        #     coords, feats = self.get_sparse_top_percent(input_dense_latents, latent_sum)
        # else:
        if valid_rate < self.min_valid_rate:
            coords, feats = self.get_dense_top_percent(input_dense_latents, latent_sum, percent=self.min_valid_rate)

        return coords, feats

    def extract_structdense_sparse_latents(self, input_dense_latents):  # input shape is nchwt
        # if input_dense_latents.ndim == 5:

        latent_sum = torch.abs(input_dense_latents) < self.refine_activate_value_threshold
        latent_sum = torch.sum(latent_sum, dim=1)
        mask = latent_sum < self.refine_activate_count_threshold  # 16 is the max value of gt_latent, average is 5, so small 17 maybe the

        coords = torch.argwhere(mask)
        feats = input_dense_latents.permute(0, 2, 3, 4, 1)[mask, :]
        valid_rate = torch.sum(mask) / mask.numel()
        if valid_rate > 0.15:
            latent_sum = torch.sum(torch.abs(input_dense_latents / 32), dim=1)
            coords, feats = self.get_dense_top_percent(input_dense_latents, latent_sum)

        if valid_rate < self.min_valid_rate:
            coords, feats = self.get_dense_top_percent(input_dense_latents, latent_sum, percent=self.min_valid_rate*5.0)

        return coords, feats

    def extract_structrefine_sparse_latents(self, input_sp_latents):  # input shape is nchwt

        latent_sum = torch.abs(input_sp_latents.feats) < self.refine_activate_value_threshold
        latent_sum = torch.sum(latent_sum, dim=1)  # n,
        mask = latent_sum < self.refine_activate_count_threshold  # 16 is the max value of gt_latent, average is 5, so small 17 maybe the

        valid_rate = torch.sum(mask) / self.volume_count

        if valid_rate > self.max_valid_rate:
            coords, feats = self.get_sparse_top_percent(input_sp_latents, latent_sum)
        elif valid_rate < self.min_valid_rate:
            coords, feats = self.get_sparse_top_percent(input_sp_latents, latent_sum)
        else:
            coords = input_sp_latents.coords[mask, :]
            feats = input_sp_latents.feats[mask, :]

        # print('[extract_structrefine_sparse_latents] src shape:{} filter shape:{}, MInValue:{}'.format(latent_sum.shape[0], coords.shape[0], torch.min(coords)))
        return coords, feats

    def struct_vae_encoder_forward(self, x: sp.SparseTensor, sample_posterior=True, return_raw=False):
        with torch.no_grad():
            encoder_results = self.struct_vae.encoder_forward(x, sample_posterior=sample_posterior,
                                                              return_raw=return_raw)
        return encoder_results  # dict

    def encoder_forward(self, x: sp.SparseTensor, sample_posterior=True, return_raw=False):
        with torch.no_grad():
            encoder_results = self.struct_vae.encoder_forward(x, sample_posterior=sample_posterior,
                                                              return_raw=return_raw)
        return encoder_results  # dict

    def struct_decoder_forward(self, input_z):
        with torch.no_grad():
            encoder_results = self.struct_vae.decoder(input_z, voxel_lens=self.voxel_lens)
        return encoder_results  # sp_feats

    def texgs_decoder_forward(self, input_z, sp_extrinsics, sp_intrinsics):
        with torch.no_grad():
            encoder_results = self.tex_vae.decoder_forward(input_z)[0]
            render_result = self.tex_vae.render_forward(encoder_results, sp_extrinsics, sp_intrinsics)
        return render_result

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

    def get_dilation_idxs(self, input_ijks, jagged_latent_idxs=None):
        if jagged_latent_idxs is not None:
            src_ijk = np.concatenate([input_ijks, jagged_latent_idxs], axis=0)
        else:
            src_ijk = input_ijks

        dilate_ijk = np.expand_dims(src_ijk, axis=1) #kx1x3
        dilate_ijk = np.repeat(dilate_ijk, self.dilation_offsets.shape[0], axis=1) #kx8x3

        # if self.split == 'train':
        #     dilation_offsets = self.dilation_offsets[:, 2] + np.random.choice(self.dilate_range)
        # else:
        #     dilation_offsets = self.dilation_offsets

        dilate_ijk = dilate_ijk + self.dilation_offsets
        dilate_ijk = dilate_ijk.reshape((-1, 3))

        max_value = np.max(dilate_ijk, axis=1)
        min_value = np.min(dilate_ijk, axis=1)
        valid_mask = np.logical_and(min_value >= 0, max_value < self.latent_resolution)
        dilate_ijk = dilate_ijk[valid_mask, :]

        dilate_ijk = np.unique(dilate_ijk, axis=0)
        return dilate_ijk

    def get_nearest_idxs(self, input_down_ijks, jagged_latent_idxs=None):
        if jagged_latent_idxs is not None:
            src_down_ijk = np.concatenate([input_down_ijks, jagged_latent_idxs], axis=0)
        else:
            src_down_ijk = input_down_ijks
        down_ijk_data = self.to_numpy(src_down_ijk) // self.nearest_len #mx3
        down_ijk_data, unique_indices = np.unique(down_ijk_data, axis=0, return_index=True)

        up_sample_ijk = down_ijk_data * self.nearest_len #kx3
        up_sample_ijk = np.expand_dims(up_sample_ijk, axis=1) #kx1x3
        up_sample_ijk = np.repeat(up_sample_ijk, self.nearest_offsets.shape[0], axis=1) #kx8x3

        up_sample_ijk = up_sample_ijk + self.nearest_offsets
        up_sample_ijk = up_sample_ijk.reshape((-1, 3))
        max_value = np.max(up_sample_ijk, axis=1)
        valid_mask = max_value < self.latent_resolution
        up_sample_ijk = up_sample_ijk[valid_mask, :]
        return up_sample_ijk

    def dilate_stage1_voxels(self, input_sp_tensors):
        assert input_sp_tensors.shape[0] == 1
        coarse_voxels = input_sp_tensors.coords[:, 1:]
        coarse_voxels = self.to_numpy(coarse_voxels)
        coarse_ijks = self.get_dilation_idxs(coarse_voxels)
        coarse_ijks = self.get_nearest_idxs(coarse_ijks)
        coarse_ijks = self.to_tensor(coarse_ijks).to(input_sp_tensors.feats.device)

        batch_idx = torch.zeros((coarse_ijks.shape[0], 1), dtype=coarse_ijks.dtype).to(coarse_ijks)
        coarse_coords = torch.cat([batch_idx, coarse_ijks], dim=-1).to(torch.int32)
        coarse_feat = torch.zeros_like(coarse_coords, dtype=input_sp_tensors.feats.dtype)
        cur_sp_tensor = sp.SparseTensor(feats=coarse_feat, coords=coarse_coords)
        return cur_sp_tensor

    def get_flux_latents(self, input_image, render_shape):
        image_tensor = (input_image - 0.5) * 2
        image_tensor = image_tensor.to(self.flux_model.dtype).permute(0, 3, 1, 2)
        with torch.no_grad():
            latent_tensor = self.flux_model.encode(
                image_tensor).latent_dist.sample() * self.flux_model.config.scaling_factor

        latent_tensor = torch.nn.functional.interpolate(latent_tensor, render_shape, mode='bilinear')
        return latent_tensor.permute(0, 2, 3, 1)

    def structonly_inference(self, input_dense_latent, condition_dict, euler_scheduler, num_inference_steps=25,
                             cfg_strength=-1):

        device = input_dense_latent.device
        latents = input_dense_latent

        timesteps, num_inference_steps = retrieve_timesteps(euler_scheduler, num_inference_steps, device, sigmas=None)
        for i, t in enumerate(timesteps):

            timestep = t.unsqueeze(-1).to(latents.dtype)
            if cfg_strength > 0 and condition_dict['cond'] is not None:
                noise_uncond_pred = self.structonly_flowmodel(latents, timestep, condition_dict['neg_cond'],
                                                              cond_types=['un-cond'])
                noise_cond_pred = self.structonly_flowmodel(latents, timestep, condition_dict['cond'],
                                                            cond_types=[condition_dict['cond_type']])
                noise_pred = noise_uncond_pred + cfg_strength * (noise_cond_pred - noise_uncond_pred)
            else:
                noise_pred = self.structonly_flowmodel(latents, timestep, condition_dict['neg_cond'],
                                                       cond_types=['un-cond'])

            # compute the previous noisy sample x_t -> x_t-1
            latents = euler_scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        # latents is nchwt
        sparse_coords, sparse_feats = self.extract_structonly_sparse_latents(latents)
        sp_latents = sp.SparseTensor(coords=sparse_coords.to(torch.int32), feats=sparse_feats)
        return sp_latents

    def structrefine_inference(self, input_noised_latents, condition_dict, euler_scheduler, num_inference_steps=25,
                               cfg_strentgh=-1):

        device = input_noised_latents.device
        latents = input_noised_latents

        timesteps, num_inference_steps = retrieve_timesteps(euler_scheduler, num_inference_steps, device, sigmas=None)
        for i, t in enumerate(timesteps):

            timestep = t.unsqueeze(-1)
            if cfg_strentgh > 0 and condition_dict['cond'] is not None:
                noise_uncond_pred = self.structrefine_flowmodel(latents, timestep, condition_dict['neg_cond'],
                                                                cond_types=['un-cond'])
                noise_cond_pred = self.structrefine_flowmodel(latents, timestep, condition_dict['cond'],
                                                              cond_types=[condition_dict['cond_type']])
                noise_pred = noise_uncond_pred + cfg_strentgh * (noise_cond_pred - noise_uncond_pred)
            else:
                noise_pred = self.structrefine_flowmodel(latents, timestep, condition_dict['neg_cond'],
                                                         cond_types=['un-cond'])

            # compute the previous noisy sample x_t -> x_t-1
            latents = euler_scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        sparse_coords, sparse_feats = self.extract_structrefine_sparse_latents(latents)
        if sparse_feats.device != self.struct_vae_std.device:
            self.struct_vae_std = self.struct_vae_std.to(sparse_feats)
            self.struct_vae_mean = self.struct_vae_mean.to(sparse_feats)

        sparse_feats = sparse_feats * self.struct_vae_std + self.struct_vae_mean
        sp_latents = sp.SparseTensor(coords=sparse_coords.to(torch.int32), feats=sparse_feats)

        decoder_result = self.struct_decoder_forward(sp_latents)
        return sp_latents, decoder_result

    def structdense_inference(self, input_dense_latent, condition_dict, euler_scheduler, num_inference_steps=25,
                             cfg_strength=-1):

        device = input_dense_latent.device
        latents = input_dense_latent

        timesteps, num_inference_steps = retrieve_timesteps(euler_scheduler, num_inference_steps, device, sigmas=None)
        for i, t in enumerate(timesteps):

            timestep = t.unsqueeze(-1).to(latents.dtype)
            if cfg_strength > 0 and condition_dict['cond'] is not None:
                noise_uncond_pred = self.structdense_flowmodel(latents, timestep, condition_dict['neg_cond'],
                                                               cond_types=['un-cond'])
                noise_cond_pred = self.structdense_flowmodel(latents, timestep, condition_dict['cond'],
                                                             cond_types=[condition_dict['cond_type']])
                noise_pred = noise_uncond_pred + cfg_strength * (noise_cond_pred - noise_uncond_pred)
            else:
                noise_pred = self.structdense_flowmodel(latents, timestep, condition_dict['neg_cond'],
                                                        cond_types=['un-cond'])

            # compute the previous noisy sample x_t -> x_t-1
            latents = euler_scheduler.step(noise_pred, t, latents, return_dict=False)[0]
        # latents is nchwt
        sparse_coords, sparse_feats = self.extract_structdense_sparse_latents(latents)

        if sparse_feats.device != self.struct_vae_std.device:
            self.struct_vae_std = self.struct_vae_std.to(sparse_feats)
            self.struct_vae_mean = self.struct_vae_mean.to(sparse_feats)

        sparse_feats = sparse_feats * self.struct_vae_std + self.struct_vae_mean
        sp_latents = sp.SparseTensor(coords=sparse_coords.to(torch.int32), feats=sparse_feats)
        decoder_result = self.struct_decoder_forward(sp_latents)

        result_dict = {}
        result_dict['coarse_latent'] = sp_latents
        result_dict['level0_voxel'] = decoder_result
        return sp_latents, decoder_result

    def struct_inference(self, input_dense_latent, condition_dict, euler_scheduler, num_inference_steps=25,
                         cfg_strength=-1, coarse_gt=None):

        # if coarse_gt is None:
        coarse_sp_tensors = self.structonly_inference(input_dense_latent, condition_dict, euler_scheduler,
                                                      num_inference_steps, cfg_strength)
        # else:
        #     coarse_sp_tensors = coarse_gt
        result_dict = {}
        result_dict['coarse_latent'] = coarse_sp_tensors
        # mean and std normalize
        if coarse_gt is None:
            # if condition_dict['cond'] is not None and condition_dict['cond_type'] == 'image-cond':
            #     cond_sp_down = self.get_down_sp_tensor(condition_dict['cond'])
            #     coarse_sp_tensors = self.merge_sparse_coord(coarse_sp_tensors, cond_sp_down)

            if self.use_dilate:
                coarse_sp_tensors = self.dilate_stage1_voxels(coarse_sp_tensors)
                result_dict['dilate_latent'] = coarse_sp_tensors
            cur_noise = torch.randn((coarse_sp_tensors.feats.shape[0], self.structrefine_flowmodel.out_channels)).to(coarse_sp_tensors.feats)
            noise_sp_latents = sp.SparseTensor(feats=cur_noise, coords=coarse_sp_tensors.coords)
        else:
            if self.use_dilate:
                coarse_gt = self.dilate_stage1_voxels(coarse_gt)
            # coarse_gt = self.merge_sparse_coord(coarse_sp_tensors, coarse_gt)
            # coarse_gt = self.merge_sparse_coord(coarse_sp_tensors, condition_dict['cond'])
            cur_noise = torch.randn((coarse_gt.feats.shape[0], self.structrefine_flowmodel.out_channels)).to(coarse_sp_tensors.feats)
            noise_sp_latents = sp.SparseTensor(feats=cur_noise, coords=coarse_gt.coords)

        refined_sp_latents, struct_coords = self.structrefine_inference(noise_sp_latents, condition_dict,
                                                                        euler_scheduler, num_inference_steps,
                                                                        cfg_strength)
        result_dict['refine_latent'] = refined_sp_latents
        result_dict['level0_voxel'] = struct_coords
        return result_dict

    def texgs_inference(self, input_sp_gt_latent, condition_dict, euler_scheduler,
                        sp_extrinsics, sp_intrinsics,
                        num_inference_steps=50, cfg_strength=3.0):

        device = input_sp_gt_latent.device
        dtype = input_sp_gt_latent.feats.dtype
        latents = torch.randn((input_sp_gt_latent.feats.shape[0], self.tex_flowmodel.out_channels), device=device,
                              dtype=dtype)
        latents = input_sp_gt_latent.replace(feats=latents)

        timesteps, num_inference_steps = retrieve_timesteps(euler_scheduler, num_inference_steps, device, sigmas=None)
        for i, t in enumerate(timesteps):

            timestep = t.unsqueeze(-1)
            if cfg_strength > 0 and condition_dict['cond'] is not None:
                noise_uncond_pred = self.tex_flowmodel(latents, timestep, condition_dict['neg_cond'])
                noise_cond_pred = self.tex_flowmodel(latents, timestep, condition_dict['cond'])
                noise_pred = noise_uncond_pred + cfg_strength * (noise_cond_pred - noise_uncond_pred)
            else:
                noise_pred = self.tex_flowmodel(latents, timestep, condition_dict['neg_cond'])

            # compute the previous noisy sample x_t -> x_t-1
            latents = euler_scheduler.step(noise_pred, t, latents, return_dict=False)[0]

        if latents.device != self.tex_vae_std.device:
            self.tex_vae_std = self.tex_vae_std.to(latents.feats)
            self.tex_vae_mean = self.tex_vae_mean.to(latents.feats)

        latents = latents.replace(feats=(latents.feats * self.tex_vae_std + self.tex_vae_mean))
        flow_result = self.texgs_decoder_forward(latents, sp_extrinsics, sp_intrinsics)
        return flow_result