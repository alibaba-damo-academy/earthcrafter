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
from earthcrafter.renderers.voxel_render import get_semantic_feats, get_empty_struct_conditions
from earthcrafter.renderers.voxel_render import get_aligned_downview_semantics, get_empty_conditions, visual_struct
from earthcrafter.renderers.trajectory_utils import generate_spiral_c2ws, generate_circular_c2ws
from earthcrafter.utils.image_utils import draw_semantics, resize_height_to_360

from earthcrafter.models.sparse_struct_vae import SparseHierStructVAE
from .struct_only_flow_net import StructOnlyFlowModel
from .struct_latent_refine_net import StructLatentRefineFlowModel
from .sparse_texture_flow3 import SLatTextureFlowModel3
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

    def get_valid_crop_range(self, input_pos, patch_len, max_dim, offset):
        left_offset = offset
        right_offset = offset
        if input_pos == 0:
            left_offset = 0
            right_offset = offset

        if input_pos + patch_len >= (max_dim - 1):
            left_offset = offset
            right_offset = 0

        return left_offset, patch_len - right_offset - left_offset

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
            coords, feats = self.get_dense_top_percent(input_dense_latents, latent_sum,
                                                       percent=self.min_valid_rate * 5.0)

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

    def erase_empty_feats(self, input_sp_latents):
        latent_sum = torch.abs(input_sp_latents.feats) < self.refine_activate_value_threshold
        latent_sum = torch.sum(latent_sum, dim=1)  # n,
        mask = latent_sum < self.refine_activate_count_threshold  # 16 is the max value of gt_latent, average is 5, so small 17 maybe the
        print('[erase_empty_feats] Empty Rate:{}'.format(torch.sum(mask) / mask.numel()))

        new_feats = input_sp_latents.feats.clone()
        new_feats[mask, :] = 0
        sp_latents = input_sp_latents.replace(feats=new_feats)
        return sp_latents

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

    def texgs_decoder_forward(self, input_z):
        with torch.no_grad():
            encoder_results = self.tex_vae.decoder_forward(input_z)[0]
        return encoder_results

    def texgs_render(self, encoder_results, sp_extrinsics, sp_intrinsics):
        with torch.no_grad():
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

    def get_dilation_idxs(self, input_ijks, jagged_latent_idxs=None, max_dim=32):
        if jagged_latent_idxs is not None:
            src_ijk = np.concatenate([input_ijks, jagged_latent_idxs], axis=0)
        else:
            src_ijk = input_ijks

        dilate_ijk = np.expand_dims(src_ijk, axis=1)  # kx1x3
        dilate_ijk = np.repeat(dilate_ijk, self.dilation_offsets.shape[0], axis=1)  # kx8x3

        # if self.split == 'train':
        #     dilation_offsets = self.dilation_offsets[:, 2] + np.random.choice(self.dilate_range)
        # else:
        #     dilation_offsets = self.dilation_offsets

        dilate_ijk = dilate_ijk + self.dilation_offsets
        dilate_ijk = dilate_ijk.reshape((-1, 3))

        if isinstance(max_dim, (tuple, list)):
            valid_mask_i = np.logical_and(dilate_ijk[:, 0] >= 0, dilate_ijk[:, 0] < max_dim[0])
            valid_mask_j = np.logical_and(dilate_ijk[:, 1] >= 0, dilate_ijk[:, 1] < max_dim[1])
            valid_mask_k = np.logical_and(dilate_ijk[:, 2] >= 0, dilate_ijk[:, 2] < max_dim[2])
            valid_mask = np.logical_and(valid_mask_i, valid_mask_j)
            valid_mask = np.logical_and(valid_mask_k, valid_mask)
        else:
            max_value = np.max(dilate_ijk, axis=1)
            min_value = np.min(dilate_ijk, axis=1)
            valid_mask = np.logical_and(min_value >= 0, max_value < max_dim)
        dilate_ijk = dilate_ijk[valid_mask, :]

        dilate_ijk = np.unique(dilate_ijk, axis=0)
        return dilate_ijk

    def get_nearest_idxs(self, input_down_ijks, jagged_latent_idxs=None, max_dim=32):
        if jagged_latent_idxs is not None:
            src_down_ijk = np.concatenate([input_down_ijks, jagged_latent_idxs], axis=0)
        else:
            src_down_ijk = input_down_ijks
        down_ijk_data = self.to_numpy(src_down_ijk) // self.nearest_len  # mx3
        down_ijk_data, unique_indices = np.unique(down_ijk_data, axis=0, return_index=True)

        up_sample_ijk = down_ijk_data * self.nearest_len  # kx3
        up_sample_ijk = np.expand_dims(up_sample_ijk, axis=1)  # kx1x3
        up_sample_ijk = np.repeat(up_sample_ijk, self.nearest_offsets.shape[0], axis=1)  # kx8x3

        up_sample_ijk = up_sample_ijk + self.nearest_offsets
        up_sample_ijk = up_sample_ijk.reshape((-1, 3))

        if isinstance(max_dim, (tuple, list)):
            valid_mask_i = np.logical_and(up_sample_ijk[:, 0] >= 0, up_sample_ijk[:, 0] < max_dim[0])
            valid_mask_j = np.logical_and(up_sample_ijk[:, 1] >= 0, up_sample_ijk[:, 1] < max_dim[1])
            valid_mask_k = np.logical_and(up_sample_ijk[:, 2] >= 0, up_sample_ijk[:, 2] < max_dim[2])
            valid_mask = np.logical_and(valid_mask_i, valid_mask_j)
            valid_mask = np.logical_and(valid_mask_k, valid_mask)
        else:
            max_value = np.max(up_sample_ijk, axis=1)
            valid_mask = max_value < max_dim

        up_sample_ijk = up_sample_ijk[valid_mask, :]
        return up_sample_ijk

    def dilate_stage1_voxels(self, input_sp_tensors):
        assert input_sp_tensors.shape[0] == 1
        coarse_voxels = input_sp_tensors.coords[:, 1:]
        coarse_voxels = self.to_numpy(coarse_voxels)
        coarse_ijks = self.get_dilation_idxs(coarse_voxels, max_dim=self.latent_resolution)
        coarse_ijks = self.get_nearest_idxs(coarse_ijks, max_dim=self.latent_resolution)
        coarse_ijks = self.to_tensor(coarse_ijks).to(input_sp_tensors.feats.device)

        batch_idx = torch.zeros((coarse_ijks.shape[0], 1), dtype=coarse_ijks.dtype).to(coarse_ijks)
        coarse_coords = torch.cat([batch_idx, coarse_ijks], dim=-1).to(torch.int32)
        coarse_feat = torch.zeros_like(coarse_coords, dtype=input_sp_tensors.feats.dtype)
        cur_sp_tensor = sp.SparseTensor(feats=coarse_feat, coords=coarse_coords)
        return cur_sp_tensor

    def get_sigmas(self, noise_scheduler_copy, timesteps, n_dim=4, dtype=torch.float32, device='cuda'):
        sigmas = noise_scheduler_copy.sigmas.to(device=device, dtype=dtype)
        schedule_timesteps = noise_scheduler_copy.timesteps.to(device)
        timesteps = timesteps.to(device)

        step_indices = [(schedule_timesteps == t).nonzero().item() for t in timesteps]

        sigma = sigmas[step_indices].flatten()
        while len(sigma.shape) < n_dim:
            sigma = sigma.unsqueeze(-1)
        return sigma

    def get_flux_latents(self, input_image, render_shape):
        image_tensor = (input_image - 0.5) * 2
        image_tensor = image_tensor.to(self.flux_model.dtype).permute(0, 3, 1, 2)
        with torch.no_grad():
            latent_tensor = self.flux_model.encode(
                image_tensor).latent_dist.sample() * self.flux_model.config.scaling_factor

        latent_tensor = torch.nn.functional.interpolate(latent_tensor, render_shape, mode='bilinear')
        return latent_tensor.permute(0, 2, 3, 1)

    def structonly_mask_inference(self, input_dense_latent, condition_dict, euler_scheduler,
                                  history_latent, history_mask, num_inference_steps=50, cfg_strength=3.5):

        device = input_dense_latent.device
        latents = input_dense_latent.clone()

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
                noise_pred = self.structonly_flowmodel(latents, timestep, condition_dict['neg_cond'], cond_types=['un-cond'])

            # compute the previous noisy sample x_t -> x_t-1
            latents = euler_scheduler.step(noise_pred, t, latents, return_dict=False)[0]

            if i < len(timesteps) - 1:
                noise_timestep = timesteps[i + 1]
                cur_history_noised_latent = euler_scheduler.scale_noise(history_latent, torch.tensor([noise_timestep]), input_dense_latent)
            else:
                cur_history_noised_latent = history_latent

            # cur_sigmas = self.get_sigmas(euler_scheduler, timesteps=t.view(1,),
            #                              n_dim=latents.ndim, dtype=latents.dtype,
            #                              device=latents.device).squeeze()
            # cur_history_noised_latent = (1.0 - cur_sigmas) * history_latent + cur_sigmas * input_dense_latent
            # latents[history_mask] = cur_history_noised_latent[history_mask]
            latents = (1 - history_mask) * latents + history_mask * cur_history_noised_latent


        # latents is nchwt
        sparse_coords, sparse_feats = self.extract_structonly_sparse_latents(latents)
        # print(sparse_coords.shape)
        # print(sparse_coords[:10, :])
        sp_latents = sp.SparseTensor(coords=sparse_coords.to(torch.int32), feats=sparse_feats)
        return sp_latents

    def structrefine_mask_inference(self, input_noised_sp_latents, condition_dict, euler_scheduler,
                               history_latent, history_mask, num_inference_steps=25, cfg_strentgh=3.5):

        device = input_noised_sp_latents.feats.device
        random_noise = input_noised_sp_latents.feats.clone()
        latents = input_noised_sp_latents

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

            if i < len(timesteps) - 1:
                noise_timestep = timesteps[i + 1]
                cur_history_noised_latent = euler_scheduler.scale_noise(history_latent, torch.tensor([noise_timestep]), random_noise)
            else:
                cur_history_noised_latent = history_latent

            cur_feats = (1 - history_mask) * latents.feats + history_mask * cur_history_noised_latent
            latents = latents.replace(feats=cur_feats)

        sparse_coords, sparse_feats = self.extract_structrefine_sparse_latents(latents)
        if sparse_feats.device != self.struct_vae_std.device:
            self.struct_vae_std = self.struct_vae_std.to(sparse_feats)
            self.struct_vae_mean = self.struct_vae_mean.to(sparse_feats)
        #
        sparse_feats = sparse_feats * self.struct_vae_std + self.struct_vae_mean
        sp_latents = sp.SparseTensor(coords=sparse_coords.to(torch.int32), feats=sparse_feats)
        #
        decoder_result = self.struct_decoder_forward(sp_latents)
        return sp_latents, decoder_result

    def struct_inference(self, coarse_sp_tensors, condition_dict, euler_scheduler, num_inference_steps=25,
                         cfg_strength=-1.0, coarse_gt=None):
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
            cur_noise = torch.randn((coarse_sp_tensors.feats.shape[0], self.structrefine_flowmodel.out_channels)).to(
                coarse_sp_tensors.feats)
            noise_sp_latents = sp.SparseTensor(feats=cur_noise, coords=coarse_sp_tensors.coords)
        else:
            if self.use_dilate:
                coarse_gt = self.dilate_stage1_voxels(coarse_gt)
            # coarse_gt = self.merge_sparse_coord(coarse_sp_tensors, coarse_gt)
            # coarse_gt = self.merge_sparse_coord(coarse_sp_tensors, condition_dict['cond'])
            cur_noise = torch.randn((coarse_gt.feats.shape[0], self.structrefine_flowmodel.out_channels)).to(
                coarse_sp_tensors.feats)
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

    def texgs_mask_inference(self, input_sp_gt_latent, condition_dict, euler_scheduler,
                             history_latent, history_mask,
                             num_inference_steps=50, cfg_strength=3.0, render_gs=False):

        device = input_sp_gt_latent.device
        dtype = input_sp_gt_latent.feats.dtype
        random_noise = torch.randn((input_sp_gt_latent.feats.shape[0], self.tex_flowmodel.out_channels), device=device,
                              dtype=dtype)
        latents = input_sp_gt_latent.replace(feats=random_noise.clone())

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

            if i < len(timesteps) - 1:
                noise_timestep = timesteps[i + 1]
                cur_history_noised_latent = euler_scheduler.scale_noise(history_latent, torch.tensor([noise_timestep]), random_noise)
            else:
                cur_history_noised_latent = history_latent

            cur_feats = (1 - history_mask) * latents.feats + history_mask * cur_history_noised_latent
            latents = latents.replace(feats=cur_feats)

        src_latents = latents.feats.clone()
        if latents.device != self.tex_vae_std.device:
            self.tex_vae_std = self.tex_vae_std.to(latents.feats)
            self.tex_vae_mean = self.tex_vae_mean.to(latents.feats)

        latents = latents.replace(feats=(latents.feats * self.tex_vae_std + self.tex_vae_mean))
        gs_feats = self.tex_vae.gs_decoder.forward_feat(latents)
        if render_gs:
            gs_result = self.tex_vae.gs_decoder.forward_2dgs(gs_feats)[0]
        else:
            gs_result = None
        return src_latents, gs_feats, gs_result


    def sliding_window_crop(self, image_shape, window_shape, step):
        """
        Perform sliding window cropping on a 2D image map.

        Args:
            img_map (numpy.ndarray): Input 2D image map with shape (H, W)
            window_height (int): Height of the sliding window
            window_width (int): Width of the sliding window
            step (int): Step size (offset) for sliding the window

        Returns:
            list: List of cropped windows and their corresponding positions (top-left corner)
        """

        # Get image dimensions
        H, W = image_shape
        window_height, window_width = window_shape

        # Initialize list to store crops and their positions
        positions = []
        # Slide window across the image
        y_count = 0
        for y in range(0, H - window_height + 1, step):
            y_count += 1
            for x in range(0, W - window_width + 1, step):
                positions.append((y, x))

        x_count = len(positions) / y_count
        return positions, (x_count, y_count)

    def draw_dense_from_vertical_view(self, input_dense, threshold=0, value_scale=8, spatial_scale=8):

        temp_dense = input_dense.clone()

        dense_mask = input_dense > threshold
        dense_coords = torch.argwhere(dense_mask)


        temp_dense[dense_coords[:, 0], dense_coords[:, 1], dense_coords[:, 2]] = dense_coords[:, 2].to(temp_dense)
        max_z, max_idxs = torch.max(temp_dense, dim=-1)
        max_z = max_z.to(torch.float32) * value_scale
        max_z = max_z.unsqueeze(0).repeat((3, 1, 1)) / 255.0 #3, 32, 32
        max_z = max_z.unsqueeze(0).to(torch.float32)

        n, c, h, w = max_z.shape
        max_z = torch.nn.functional.interpolate(max_z, size=(h*spatial_scale, w*spatial_scale), mode="nearest")
        max_z = max_z[0]
        max_z = max_z.permute(1, 2, 0)
        return max_z

    def dense_coarse_dilation(self, input_dense_coarse):

        dense_mask = input_dense_coarse > 0
        coarse_voxels = torch.argwhere(dense_mask)
        dense_shape = input_dense_coarse.shape
        coarse_voxels = self.to_numpy(coarse_voxels)
        coarse_ijks = self.get_dilation_idxs(coarse_voxels, max_dim=dense_shape)
        coarse_ijks = self.get_nearest_idxs(coarse_ijks, max_dim=dense_shape)
        coarse_ijks = self.to_tensor(coarse_ijks).to(input_dense_coarse.device)

        new_coarse = input_dense_coarse.clone() * 0
        new_coarse[coarse_ijks[:, 0], coarse_ijks[:, 1], coarse_ijks[:, 2]] = 1
        return new_coarse

    def large_generation(self, args, global_semantic_map, euler_scheduler, semantic_colors, sp_intrinsics,
                         render_dict=None, num_inference_steps=50, cfg_strength=3.0, data_dtype=torch.float16):

        device = global_semantic_map.device
        H, W = global_semantic_map.shape
        overlap_step = 96
        refine_overlap_step = 96
        valid_offset = 10

        scene_voxel_len = 1.0 / 360

        latent_resolution = 32
        latent_channel = 32

        scene_resolution = latent_resolution * 8
        scene_win_shape = (scene_resolution, scene_resolution)
        scene_step = scene_resolution - overlap_step  # overlap is 64

        latent_step = scene_step // 8
        latent_overlap = overlap_step // 8
        latent_global_shape = (H // 8, W // 8)
        latent_win_shape = (latent_resolution, latent_resolution)

        struct_l0_positions, (x_count, y_count) = self.sliding_window_crop((H, W), scene_win_shape, scene_step)

        visual_image = torch.zeros(len(struct_l0_positions) * scene_resolution, scene_resolution * 4, 3)

        global_l3_dense_coarse = torch.zeros((latent_global_shape[0], latent_global_shape[1], latent_resolution), dtype=torch.float16, device=global_semantic_map.device) - 1
        global_l3_dense_mask = torch.zeros((latent_global_shape[0], latent_global_shape[1], latent_resolution), dtype=torch.uint8, device=global_semantic_map.device)

        uncond_grids = get_empty_struct_conditions(scene_resolution, device=device)
        uncond_semantics = torch.zeros((uncond_grids.shape[0], 1), dtype=torch.long).to(uncond_grids)
        uncond_semantic_feats = get_semantic_feats(uncond_semantics, 25)  # semantic_label==0 is ignored
        uncond_sp_tensor = sp.SparseTensor(feats=uncond_semantic_feats, coords=uncond_grids,
                                           shape=torch.Size((1, uncond_semantic_feats.shape[1])),
                                           layout=[slice(0, uncond_grids.shape[0])])

        result_dict = {}
        struct_conds = []
        for cur_l0_idx, cur_l0_position in enumerate(struct_l0_positions):
            cur_l0_y, cur_l0_x = cur_l0_position

            cur_cond_semantics = global_semantic_map[cur_l0_y:cur_l0_y+scene_win_shape[0], cur_l0_x: cur_l0_x + scene_win_shape[1]]
            print('Coarse Stage: cur_l0_y, cur_l0_x:', cur_l0_y, cur_l0_x, 'cur_cond_semantics:', cur_cond_semantics.shape)
            cur_cond_semantics_feats = get_semantic_feats(cur_cond_semantics, 25).flatten(0, 1)
            cur_cond_semantics_coords = get_empty_struct_conditions(scene_resolution, global_semantic_map.device)

            cur_cond_semantics_sptensor = sp.SparseTensor(feats=cur_cond_semantics_feats,
                                                          coords=cur_cond_semantics_coords,
                                                          shape=torch.Size((1, cur_cond_semantics_feats.shape[1])),
                                                          layout=[slice(0, cur_cond_semantics_coords.shape[0])])
            cur_semantic_cond_dict = {'cond': cur_cond_semantics_sptensor, 'neg_cond': uncond_sp_tensor,
                                      'cond_type': 'semantic-cond'}

            struct_conds.append(cur_semantic_cond_dict)

            cur_l3_y, cur_l3_x = cur_l0_y // 8, cur_l0_x // 8
            cur_l3_dense_coarse = global_l3_dense_coarse[cur_l3_y:cur_l3_y + latent_win_shape[0], cur_l3_x: cur_l3_x + latent_win_shape[1]]
            cur_l3_dense_keep_mask = global_l3_dense_mask[cur_l3_y:cur_l3_y + latent_win_shape[0], cur_l3_x: cur_l3_x + latent_win_shape[1]]

            cur_dense_noise = torch.randn((1, 1, latent_resolution, latent_resolution, latent_resolution), device=device, dtype=data_dtype)
            cur_dense_spresult = self.structonly_mask_inference(cur_dense_noise, cur_semantic_cond_dict, euler_scheduler,
                                                                num_inference_steps=num_inference_steps,
                                                                history_latent=cur_l3_dense_coarse.permute(1, 0, 2).reshape(*cur_dense_noise.shape),
                                                                history_mask=cur_l3_dense_keep_mask.permute(1, 0, 2).reshape(*cur_dense_noise.shape))

            cur_dense_mask_visual = self.draw_dense_from_vertical_view(cur_l3_dense_keep_mask)
            cur_dense_coarse_visual = self.draw_dense_from_vertical_view(cur_l3_dense_coarse)

            # cur_struct_result = self.struct_inference(cur_dense_spresult, cur_semantic_cond_dict, euler_scheduler,
            #                                           num_inference_steps=num_inference_steps,
            #                                           cfg_strength=cfg_strength,
            #                                           coarse_gt=None)

            # cur_coarse_sp_tensors, cur_struct_coords = cur_struct_result['coarse_latent'], cur_struct_result['level0_voxel']
            # # cur_refined_sp_latents = cur_struct_result['refine_latent']

            # cur_uncond_grids, cur_uncond_fluxfeat, cur_uncond_voxel_idxs = get_empty_conditions(
            #     cur_struct_coords,
            #     args.texflow_network.cond_in_channels,
            #     args.flow_param.uncond_fetch_num,
            #     uncond_value=args.flow_param.uncond_value,
            #     is_inference=True)
            # cur_image_uncond_feats = sp.SparseTensor(feats=cur_uncond_fluxfeat,
            #                                          coords=cur_uncond_grids,
            #                                          shape=torch.Size((1, cur_uncond_fluxfeat.shape[1])),
            #                                          layout=[slice(0, cur_uncond_grids.shape[0])])

            # cur_tex_valid_grids, cur_tex_valid_sem_feats, cur_tex_valid_voxel_idxs, cur_tex_cond_image = \
            #     get_aligned_downview_semantics(self, cur_struct_coords,
            #                                    input_semantics=cur_cond_semantics,
            #                                    voxel_len=None,
            #                                    sp_intrinsics=None,
            #                                    downview_map=cur_cond_semantics,
            #                                    semantic_num=25,
            #                                    semantic_colors=semantic_colors,
            #                                    device=self.device)

            # cur_semantic_cond_feats = sp.SparseTensor(feats=cur_tex_valid_sem_feats,
            #                                           coords=cur_tex_valid_grids,
            #                                           shape=torch.Size((1, cur_tex_valid_sem_feats.shape[1])),
            #                                           layout=[slice(0, cur_tex_valid_grids.shape[0])])

            # cur_trajectories_c2ws = generate_spiral_c2ws(cur_struct_coords.coords[:, 1:], voxel_len=render_dict['scene_voxel_len'],
            #                                              radius=render_dict['radius'], height_range=render_dict['height_range'],
            #                                              num_circles=render_dict['num_circles'],
            #                                              n_frames=render_dict['n_frames'])

            # cur_trajectories_w2cs = torch.inverse(cur_trajectories_c2ws)
            # cur_trajectories_intrinsics = sp_intrinsics[0, 0:1].repeat(cur_trajectories_w2cs.shape[0], 1, 1)

            # cur_cond_dict = {'cond': cur_semantic_cond_feats, 'neg_cond': cur_image_uncond_feats}
            # cur_final_result = self.texgs_inference(cur_struct_coords, cur_cond_dict, euler_scheduler,
            #                                         cur_trajectories_w2cs, cur_trajectories_intrinsics,
            #                                         num_inference_steps=num_inference_steps,
            #                                         cfg_strength=cfg_strength)

            # render_list.append(cur_final_result)

            cur_coarse_coords = cur_dense_spresult.coords[:, 1:]
            cur_l3_dense_coarse = cur_l3_dense_coarse * 0 - 1
            cur_l3_dense_coarse[cur_coarse_coords[:, 0], cur_coarse_coords[:, 1], cur_coarse_coords[:, 2]] = 1 #permute

            cur_l3_dense_keep_mask[...] = 1
            cur_l3_dense_coarse = cur_l3_dense_coarse.permute(1, 0, 2)
            global_l3_dense_coarse[cur_l3_y:cur_l3_y + latent_win_shape[0], cur_l3_x: cur_l3_x + latent_win_shape[1]] = cur_l3_dense_coarse
            global_l3_dense_mask[cur_l3_y:cur_l3_y + latent_win_shape[0], cur_l3_x: cur_l3_x + latent_win_shape[1]] = cur_l3_dense_keep_mask

            cur_dense_result_visual = self.draw_dense_from_vertical_view(cur_l3_dense_coarse)
            cur_semantics_visual = semantic_colors[cur_cond_semantics.long(), :].to(cur_dense_coarse_visual)

            cur_visual_image = torch.cat([cur_dense_coarse_visual, cur_dense_result_visual, cur_dense_mask_visual, cur_semantics_visual], dim=1)
            visual_image[cur_l0_idx*scene_resolution:(cur_l0_idx + 1) * scene_resolution] = cur_visual_image

            # break

            # global_l3_dense_coarse[latent_win_shape[0]:latent_win_shape[0] + latent_win_shape[0], latent_win_shape[1]: latent_win_shape[1] + latent_win_shape[1]] = cur_l3_dense_coarse
            # global_l3_dense_mask[latent_win_shape[0]:latent_win_shape[0] + latent_win_shape[0], latent_win_shape[1]: latent_win_shape[1] + latent_win_shape[1]] = cur_l3_dense_keep_mask.permute(1, 0, 2)

            # if len(render_list) == 2:
            #     break

        # LatentSFM: Stage2 of SturctFM
        torch.cuda.empty_cache()
        refine_scene_step = scene_resolution - refine_overlap_step  # overlap is 96
        struct_l0_positions, _ = self.sliding_window_crop((H, W), scene_win_shape, refine_scene_step)

        dilated_global_dense_coarse = self.dense_coarse_dilation(global_l3_dense_coarse)
        global_l3_refine_latents = torch.zeros((latent_global_shape[0], latent_global_shape[1], latent_resolution, latent_channel), dtype=torch.float16, device=global_semantic_map.device)
        global_l3_refine_mask = torch.zeros((latent_global_shape[0], latent_global_shape[1], latent_resolution), dtype=torch.uint8, device=global_semantic_map.device)

        visual_refine_image = torch.zeros(len(struct_l0_positions) * scene_resolution, scene_resolution * 5, 3)

        global_l0_coords = None

        for cur_l0_idx, cur_l0_position in enumerate(struct_l0_positions):
            cur_l0_y, cur_l0_x = cur_l0_position

            cur_l3_y, cur_l3_x = cur_l0_y // 8, cur_l0_x // 8
            cur_cond_semantics = global_semantic_map[cur_l0_y:cur_l0_y+scene_win_shape[0], cur_l0_x: cur_l0_x + scene_win_shape[1]]

            print('Refine Stage: cur_l0_y, cur_l0_x:', cur_l0_y, cur_l0_x, 'cur_cond_semantics:', cur_cond_semantics.shape)

            cur_l3_dilated_coarse = dilated_global_dense_coarse[cur_l3_y:cur_l3_y + latent_win_shape[0], cur_l3_x: cur_l3_x + latent_win_shape[1]]
            cur_l3_dense_refine_latents = global_l3_refine_latents[cur_l3_y:cur_l3_y + latent_win_shape[0], cur_l3_x: cur_l3_x + latent_win_shape[1]] #hwtc
            cur_l3_dense_refine_mask = global_l3_refine_mask[cur_l3_y:cur_l3_y + latent_win_shape[0], cur_l3_x: cur_l3_x + latent_win_shape[1]]

            cur_dense_mask_visual = self.draw_dense_from_vertical_view(cur_l3_dense_refine_mask)
            cur_dense_refine_history_visual = self.draw_dense_from_vertical_view(torch.sum(torch.abs(cur_l3_dense_refine_latents), dim=-1))

            cur_dense_coarse_mask = cur_l3_dilated_coarse > 0
            cur_history_gt_latents = cur_l3_dense_refine_latents[cur_dense_coarse_mask] #kx32
            cur_history_gt_mask = cur_l3_dense_refine_mask[cur_dense_coarse_mask].view(-1, 1)
            cur_dilated_coarse_coords = torch.argwhere(cur_dense_coarse_mask)
            cur_dilated_coarse_coords = cur_dilated_coarse_coords[:, [1, 0, 2]]

            batch_idx = torch.zeros((cur_dilated_coarse_coords.shape[0], 1), dtype=cur_dilated_coarse_coords.dtype).to(cur_dilated_coarse_coords)
            cur_coarse_sp_coords = torch.cat([batch_idx, cur_dilated_coarse_coords], dim=-1).to(torch.int32)

            cur_noise = torch.randn((cur_coarse_sp_coords.shape[0], latent_channel)).to(cur_l3_dense_refine_latents)
            cur_noise_sp_latents = sp.SparseTensor(feats=cur_noise, coords=cur_coarse_sp_coords)

            cur_semantic_cond_dict = struct_conds[cur_l0_idx]
            cur_refine_sp_result, cur_l0_sp_tensor = self.structrefine_mask_inference(cur_noise_sp_latents,
                                                                                      cur_semantic_cond_dict,
                                                                                      euler_scheduler,
                                                                                      num_inference_steps=num_inference_steps,
                                                                                      history_latent=cur_history_gt_latents,
                                                                                      history_mask=cur_history_gt_mask)

            # cur_refine_sp_result = self.erase_empty_feats(cur_refine_sp_result)

            cur_refine_coords = cur_refine_sp_result.coords[:, 1:]
            cur_l3_dense_refine_latents = cur_l3_dense_refine_latents * 0
            cur_l3_dense_refine_latents[cur_refine_coords[:, 0], cur_refine_coords[:, 1], cur_refine_coords[:, 2]] = cur_refine_sp_result.feats

            cur_l3_dense_refine_mask[...] = 1
            cur_l3_dense_refine_latents = cur_l3_dense_refine_latents.permute(1, 0, 2, 3)
            global_l3_refine_latents[cur_l3_y:cur_l3_y + latent_win_shape[0], cur_l3_x: cur_l3_x + latent_win_shape[1]] = cur_l3_dense_refine_latents
            global_l3_refine_mask[cur_l3_y:cur_l3_y + latent_win_shape[0], cur_l3_x: cur_l3_x + latent_win_shape[1]] = cur_l3_dense_refine_mask

            cur_l3_dense_refine_new_latents = global_l3_refine_latents[cur_l3_y:cur_l3_y + latent_win_shape[0], cur_l3_x: cur_l3_x + latent_win_shape[1]]

            cur_dense_result_visual = self.draw_dense_from_vertical_view(torch.sum(torch.abs(cur_l3_dense_refine_new_latents), dim=-1))
            cur_semantics_visual = semantic_colors[cur_cond_semantics.long(), :].to(cur_l3_dense_refine_new_latents)

            cur_global_l0_coords = cur_l0_sp_tensor.coords[:, 1:]
            cur_global_l0_coords = cur_global_l0_coords[:, [1, 0, 2]]

            if global_l0_coords is None:
                global_l0_coords = cur_global_l0_coords.clone()
            else:
                cur_global_l0_coords_temp = cur_global_l0_coords.clone()
                cur_global_l0_coords_temp[:, 0] += cur_l0_y
                cur_global_l0_coords_temp[:, 1] += cur_l0_x
                global_l0_coords = torch.cat([global_l0_coords, cur_global_l0_coords_temp], dim=0)

            cur_global_l0_coords[:, 1] = scene_resolution - cur_global_l0_coords[:, 1]
            cur_l0_struct_image = visual_struct(cur_global_l0_coords, normal_scale=scene_resolution, image_size=256)[0]

            cur_visual_image = torch.cat([cur_dense_refine_history_visual, cur_dense_result_visual, cur_l0_struct_image, cur_dense_mask_visual, cur_semantics_visual], dim=1)
            visual_refine_image[cur_l0_idx * scene_resolution:(cur_l0_idx + 1) * scene_resolution] = cur_visual_image

        global_l0_coords = torch.unique(global_l0_coords, dim=0)

        global_2dgs_l0_coords = global_l0_coords * 0
        global_tex_latent_feat = torch.zeros((global_l0_coords.shape[0], 8)).to(global_l3_refine_latents)

        gs_channels = self.tex_vae.gs_decoder.out_channels
        global_2dgs_feat = torch.zeros((global_l0_coords.shape[0], gs_channels)).to(global_l3_refine_latents)

        # TexFM: generate l0 coords
        torch.cuda.empty_cache()
        visual_tex_image = torch.zeros(len(struct_l0_positions) * scene_resolution, 711, 3)

        for cur_l0_idx, cur_l0_position in enumerate(struct_l0_positions):
            cur_l0_y, cur_l0_x = cur_l0_position

            cur_l3_y, cur_l3_x = cur_l0_y // 8, cur_l0_x // 8
            cur_cond_semantics = global_semantic_map[cur_l0_y:cur_l0_y+scene_win_shape[0], cur_l0_x: cur_l0_x + scene_win_shape[1]]

            print('TexFM Stage: cur_l0_y, cur_l0_x:', cur_l0_y, cur_l0_x, 'cur_cond_semantics:', cur_cond_semantics.shape)

            cur_keep_mask_y = torch.logical_and(global_l0_coords[:, 0] >= cur_l0_y, global_l0_coords[:, 0] < cur_l0_y + scene_resolution)
            cur_keep_mask_x = torch.logical_and(global_l0_coords[:, 1] >= cur_l0_x, global_l0_coords[:, 1] < cur_l0_x + scene_resolution)
            cur_keep_mask = torch.logical_and(cur_keep_mask_x, cur_keep_mask_y)

            cur_coords = global_l0_coords[cur_keep_mask, :]
            cur_history_feats = global_tex_latent_feat[cur_keep_mask, :]
            cur_history_gt_mask = torch.sum(torch.abs(cur_history_feats), dim=-1, keepdim=True) > 0
            cur_history_gt_mask = cur_history_gt_mask.to(cur_history_feats)

            cur_coords[:, 0] -= cur_l0_y
            cur_coords[:, 1] -= cur_l0_x

            cur_coords = cur_coords[:, [1, 0, 2]]

            batch_idx = torch.zeros((cur_coords.shape[0], 1), dtype=cur_coords.dtype).to(cur_coords)
            cur_sp_coords = torch.cat([batch_idx, cur_coords], dim=-1).to(torch.int32)

            cur_noise = torch.randn((cur_sp_coords.shape[0], 8)).to(cur_history_feats)
            cur_noise_sp_latents = sp.SparseTensor(feats=cur_noise, coords=cur_sp_coords)

            cur_uncond_grids, cur_uncond_fluxfeat, cur_uncond_voxel_idxs = get_empty_conditions(
                cur_noise_sp_latents,
                args.texflow_network.cond_in_channels,
                args.flow_param.uncond_fetch_num,
                uncond_value=args.flow_param.uncond_value,
                is_inference=True)
            cur_image_uncond_feats = sp.SparseTensor(feats=cur_uncond_fluxfeat,
                                                     coords=cur_uncond_grids,
                                                     shape=torch.Size((1, cur_uncond_fluxfeat.shape[1])),
                                                     layout=[slice(0, cur_uncond_grids.shape[0])])

            cur_tex_valid_grids, cur_tex_valid_sem_feats, cur_tex_valid_voxel_idxs, cur_tex_cond_image = \
                get_aligned_downview_semantics(self, cur_noise_sp_latents,
                                               input_semantics=cur_cond_semantics,
                                               voxel_len=None,
                                               sp_intrinsics=None,
                                               downview_map=cur_cond_semantics,
                                               semantic_num=25,
                                               semantic_colors=semantic_colors,
                                               device=self.device)

            cur_semantic_cond_feats = sp.SparseTensor(feats=cur_tex_valid_sem_feats,
                                                      coords=cur_tex_valid_grids,
                                                      shape=torch.Size((1, cur_tex_valid_sem_feats.shape[1])),
                                                      layout=[slice(0, cur_tex_valid_grids.shape[0])])

            cur_trajectories_c2ws = generate_spiral_c2ws(cur_noise_sp_latents.coords[:, 1:], voxel_len=render_dict['scene_voxel_len'],
                                                         radius=render_dict['radius'], height_range=render_dict['height_range'],
                                                         num_circles=render_dict['num_circles'],
                                                         n_frames=render_dict['n_frames'])

            cur_trajectories_w2cs = torch.inverse(cur_trajectories_c2ws)[:1, ]
            cur_trajectories_intrinsics = sp_intrinsics[0, 0:1].repeat(cur_trajectories_w2cs.shape[0], 1, 1)

            cur_cond_dict = {'cond': cur_semantic_cond_feats, 'neg_cond': cur_image_uncond_feats}
            cur_tex_latents, cur_gs_feats, cur_gs_result = self.texgs_mask_inference(cur_noise_sp_latents,
                                                                                     cur_cond_dict,
                                                                                     euler_scheduler,
                                                                                     cur_history_feats,
                                                                                     cur_history_gt_mask,
                                                                                     num_inference_steps=num_inference_steps,
                                                                                     cfg_strength=cfg_strength,
                                                                                     render_gs=True)

            cur_gs_coords = cur_noise_sp_latents.coords[:, 1:]

            x_min_offset, cur_valid_x_len = self.get_valid_crop_range(cur_l0_x, scene_resolution, W, valid_offset)
            y_min_offset, cur_valid_y_len = self.get_valid_crop_range(cur_l0_y, scene_resolution, H, valid_offset)

            cur_local_keep_mask_y = torch.logical_and(cur_gs_coords[:, 1] >= y_min_offset, cur_gs_coords[:, 1] < y_min_offset + cur_valid_y_len)
            cur_local_keep_mask_x = torch.logical_and(cur_gs_coords[:, 0] >= x_min_offset, cur_gs_coords[:, 0] < x_min_offset + cur_valid_x_len)
            cur_local_keep_mask = torch.logical_and(cur_local_keep_mask_x, cur_local_keep_mask_y)

            cur_gs_coords = cur_gs_coords[cur_local_keep_mask, :]
            cur_tex_latents = cur_tex_latents[cur_local_keep_mask, :]
            cur_gs_feats = cur_gs_feats.feats[cur_local_keep_mask, :]

            cur_valid_l0_x = cur_l0_x + x_min_offset
            cur_valid_l0_y = cur_l0_y + y_min_offset
            cur_keep_mask_y = torch.logical_and(global_l0_coords[:, 0] >= cur_valid_l0_y, global_l0_coords[:, 0] < cur_valid_l0_y + cur_valid_y_len)
            cur_keep_mask_x = torch.logical_and(global_l0_coords[:, 1] >= cur_valid_l0_x, global_l0_coords[:, 1] < cur_valid_l0_x + cur_valid_x_len)
            cur_valid_keep_mask = torch.logical_and(cur_keep_mask_x, cur_keep_mask_y)

            cur_gs_coords[:, 0] += cur_l0_x
            cur_gs_coords[:, 1] += cur_l0_y
            global_tex_latent_feat[cur_valid_keep_mask, :] = cur_tex_latents
            global_2dgs_feat[cur_valid_keep_mask, :] = cur_gs_feats
            global_2dgs_l0_coords[cur_valid_keep_mask, :] = cur_gs_coords

            cur_render_image = self.texgs_render(cur_gs_result, cur_trajectories_w2cs, cur_trajectories_intrinsics)['render'][0]
            cur_render_image = resize_height_to_360(cur_render_image, target_height=256).permute(0, 2, 3, 1)[..., [2, 1, 0]].to(cur_tex_latents)[0]

            cur_global_l0_coords = cur_coords.clone()
            cur_global_l0_coords[:, 1] = scene_resolution - cur_global_l0_coords[:, 1]
            cur_l0_struct_image = visual_struct(cur_global_l0_coords, normal_scale=scene_resolution, image_size=256)[0]

            cur_visual_image = torch.cat([cur_l0_struct_image, cur_render_image], dim=1)
            visual_tex_image[cur_l0_idx * scene_resolution:(cur_l0_idx + 1) * scene_resolution] = cur_visual_image

        batch_idx = torch.zeros((global_2dgs_l0_coords.shape[0], 1), dtype=global_2dgs_l0_coords.dtype).to(global_2dgs_l0_coords)
        global_2dgs_l0_coords = torch.cat([batch_idx, global_2dgs_l0_coords], dim=-1).to(torch.int32)

        global_2dgs_sp_latents = sp.SparseTensor(feats=global_2dgs_feat, coords=global_2dgs_l0_coords)
        gs_rep_result = self.tex_vae.gs_decoder.forward_2dgs(global_2dgs_sp_latents)[0]

        radius = torch.max(global_2dgs_l0_coords[:, 1:3]) * render_dict['scene_voxel_len'] / 2.0 * 2.5
        radius = radius.cpu().item()
        cur_trajectories_c2ws = generate_spiral_c2ws(global_2dgs_sp_latents.coords[:, 1:],
                                                     voxel_len=render_dict['scene_voxel_len'],
                                                     radius=radius,
                                                     height_range=render_dict['height_range'],
                                                     num_circles=render_dict['num_circles'],
                                                     n_frames=render_dict['n_frames'])

        del global_2dgs_sp_latents
        del global_tex_latent_feat
        del global_2dgs_feat

        global_l3_refine_latents_slice = global_l3_refine_latents[..., :3]
        del global_l3_refine_latents
        torch.cuda.empty_cache()

        cur_trajectories_w2cs = torch.inverse(cur_trajectories_c2ws)
        cur_trajectories_intrinsics = sp_intrinsics[0, 0:1].repeat(cur_trajectories_w2cs.shape[0], 1, 1)
        render_images = self.texgs_render(gs_rep_result, cur_trajectories_w2cs, cur_trajectories_intrinsics)['render']

        result_dict['global_l3_dense_coarse'] = global_l3_dense_coarse
        result_dict['visual_image'] = visual_image
        result_dict['global_l3_refine_latents'] = global_l3_refine_latents_slice
        result_dict['visual_refine_image'] = visual_refine_image
        result_dict['global_l0_coords'] = global_l0_coords
        result_dict['visual_tex_image'] = visual_tex_image
        result_dict['render_images'] = render_images
        return result_dict

