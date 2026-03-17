import torch
import numpy as np
from tqdm import tqdm
import utils3d
from PIL import Image
import torch.nn as nn
import torch.nn.functional as F
from ..renderers import OctreeRenderer, GaussianRenderer, MeshRenderer
from ..representations import Octree, Gaussian, MeshExtractResult
from ..modules import sparse as sp
from .random_utils import sphere_hammersley_sequence


def yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitchs, rs, fovs):
    is_list = isinstance(yaws, list)
    if not is_list:
        yaws = [yaws]
        pitchs = [pitchs]
    if not isinstance(rs, list):
        rs = [rs] * len(yaws)
    if not isinstance(fovs, list):
        fovs = [fovs] * len(yaws)
    extrinsics = []
    intrinsics = []
    for yaw, pitch, r, fov in zip(yaws, pitchs, rs, fovs):
        fov = torch.deg2rad(torch.tensor(float(fov))).cuda()
        yaw = torch.tensor(float(yaw)).cuda()
        pitch = torch.tensor(float(pitch)).cuda()
        orig = torch.tensor([
            torch.sin(yaw) * torch.cos(pitch),
            torch.cos(yaw) * torch.cos(pitch),
            torch.sin(pitch),
        ]).cuda() * r
        extr = utils3d.torch.extrinsics_look_at(orig, torch.tensor([0, 0, 0]).float().cuda(),
                                                torch.tensor([0, 0, 1]).float().cuda())
        intr = utils3d.torch.intrinsics_from_fov_xy(fov, fov)
        extrinsics.append(extr)
        intrinsics.append(intr)
    if not is_list:
        extrinsics = extrinsics[0]
        intrinsics = intrinsics[0]
    return extrinsics, intrinsics


def render_frames(sample, extrinsics, intrinsics, options={}, colors_overwrite=None, verbose=True, **kwargs):
    if isinstance(sample, Octree):
        renderer = OctreeRenderer()
        renderer.rendering_options.resolution = options.get('resolution', 512)
        renderer.rendering_options.near = options.get('near', 0.8)
        renderer.rendering_options.far = options.get('far', 1.6)
        renderer.rendering_options.bg_color = options.get('bg_color', (0, 0, 0))
        renderer.rendering_options.ssaa = options.get('ssaa', 4)
        renderer.pipe.primitive = sample.primitive
    elif isinstance(sample, Gaussian):
        renderer = GaussianRenderer()
        renderer.rendering_options.resolution = options.get('resolution', 512)
        renderer.rendering_options.near = options.get('near', 0.8)
        renderer.rendering_options.far = options.get('far', 1.6)
        renderer.rendering_options.bg_color = options.get('bg_color', (0, 0, 0))
        renderer.rendering_options.ssaa = options.get('ssaa', 1)
        renderer.pipe.kernel_size = kwargs.get('kernel_size', 0.1)
        renderer.pipe.use_mip_gaussian = True
    elif isinstance(sample, MeshExtractResult):
        renderer = MeshRenderer()
        renderer.rendering_options.resolution = options.get('resolution', 512)
        renderer.rendering_options.near = options.get('near', 1)
        renderer.rendering_options.far = options.get('far', 100)
        renderer.rendering_options.ssaa = options.get('ssaa', 4)
    else:
        raise ValueError(f'Unsupported sample type: {type(sample)}')

    rets = {}
    for j, (extr, intr) in tqdm(enumerate(zip(extrinsics, intrinsics)), desc='Rendering', disable=not verbose):
        if not isinstance(sample, MeshExtractResult):
            res = renderer.render(sample, extr, intr, colors_overwrite=colors_overwrite)
            if 'color' not in rets: rets['color'] = []
            if 'depth' not in rets: rets['depth'] = []
            rets['color'].append(
                np.clip(res['color'].detach().cpu().numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8))
            if 'percent_depth' in res:
                rets['depth'].append(res['percent_depth'].detach().cpu().numpy())
            elif 'depth' in res:
                rets['depth'].append(res['depth'].detach().cpu().numpy())
            else:
                rets['depth'].append(None)
        else:
            res = renderer.render(sample, extr, intr)
            if 'normal' not in rets: rets['normal'] = []
            rets['normal'].append(
                np.clip(res['normal'].detach().cpu().numpy().transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8))
    return rets


def render_video(sample, resolution=512, bg_color=(0, 0, 0), num_frames=300, r=2, fov=40, **kwargs):
    yaws = torch.linspace(0, 2 * 3.1415, num_frames)
    pitch = 0.25 + 0.5 * torch.sin(torch.linspace(0, 2 * 3.1415, num_frames))
    yaws = yaws.tolist()
    pitch = pitch.tolist()
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitch, r, fov)
    return render_frames(sample, extrinsics, intrinsics, {'resolution': resolution, 'bg_color': bg_color}, **kwargs)


def render_multiview(sample, resolution=512, nviews=30):
    r = 2
    fov = 40
    cams = [sphere_hammersley_sequence(i, nviews) for i in range(nviews)]
    yaws = [cam[0] for cam in cams]
    pitchs = [cam[1] for cam in cams]
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaws, pitchs, r, fov)
    res = render_frames(sample, extrinsics, intrinsics, {'resolution': resolution, 'bg_color': (0, 0, 0)})
    return res['color'], extrinsics, intrinsics


def render_snapshot(samples, resolution=512, bg_color=(0, 0, 0), offset=(-16 / 180 * np.pi, 20 / 180 * np.pi), r=10,
                    fov=8, **kwargs):
    yaw = [0, np.pi / 2, np.pi, 3 * np.pi / 2]
    yaw_offset = offset[0]
    yaw = [y + yaw_offset for y in yaw]
    pitch = [offset[1] for _ in range(4)]
    extrinsics, intrinsics = yaw_pitch_r_fov_to_extrinsics_intrinsics(yaw, pitch, r, fov)
    return render_frames(samples, extrinsics, intrinsics, {'resolution': resolution, 'bg_color': bg_color}, **kwargs)


class AugNormalDrop(nn.Module):
    def __init__(self, global_drop_rate=0.2, face_drop_rate=0.4, global_face_switch_prob=0.25, erode_iters=3,
                 down_scale=3, device='cuda'):
        super(AugNormalDrop, self).__init__()

        self.device = device
        self.up_vector = torch.Tensor([0, 0, 1]).to(device, dtype=torch.float32).reshape(1, 1, 1, 3)

        xy_vectors = torch.Tensor([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0]]).to(device,
                                                                                     dtype=torch.float32).reshape(1, 1,
                                                                                                                  4, 3)
        self.xy_vectors = self.to_tensor(xy_vectors, device=device)

        self.erode_iters = erode_iters
        self.down_scale = down_scale

        self.global_drop_rate = global_drop_rate
        self.face_drop_rate = face_drop_rate
        self.global_face_switch_prob = global_face_switch_prob

        # erode part
        # Define the 3x3 kernel with ones at the center and NSEW positions
        kernel = torch.tensor([[1, 1, 1],
                               [1, 1, 1],
                               [1, 1, 1]], dtype=torch.float32)
        # Reshape to (out_channels, in_channels, height, width)
        kernel = kernel.unsqueeze(0).unsqueeze(0)  # Shape: (1, 1, 3, 3)

        # Initialize Conv2d with the kernel, no bias
        self.conv = nn.Conv2d(in_channels=1, out_channels=1,
                              kernel_size=3, padding=1, bias=False)
        # Assign the predefined kernel to the convolution layer
        self.conv.weight = nn.Parameter(kernel, requires_grad=False)

        self.valid_color = 0.003 * 5

    def to_tensor(self, input_data, device='cuda', dtype=torch.float32):
        if isinstance(input_data, np.ndarray):
            tensor_data = torch.from_numpy(input_data).to(dtype)
            if device is not None:
                tensor_data = tensor_data.to(device).to(dtype)
            return tensor_data
        if device is not None:
            return input_data.to(device).to(dtype)
        return input_data.to(dtype)

    def erode_forward(self, x, iters=1, down_scale=1):
        with torch.no_grad():
            x = x[..., 0:1]  # n,h,w,1
            x = x.permute(0, 3, 1, 2)

            src_shape = x.shape[2:]
            down_shape = (src_shape[0] // down_scale, src_shape[1] // down_scale)
            # print(torch.unique(x))
            x = F.interpolate(x.float(), size=down_shape, mode="bilinear")
            x = (x > self.valid_color).float()

            for i in range(iters):
                x = self.conv(x)
                # Threshold: If convolution result ==5, set to 1; else 0
                x = (x > 8.99).float()

            x = F.interpolate(x, size=src_shape, mode="bilinear")

        return x > 0.5

    def dilate_forward(self, x, iters=1, down_scale=1):
        with torch.no_grad():
            x = x[..., 0:1]  # n,h,w,1
            x = x.permute(0, 3, 1, 2)

            src_shape = x.shape[2:]
            down_shape = (src_shape[0] // down_scale, src_shape[1] // down_scale)
            # print(torch.unique(x))
            x = F.interpolate(x.float(), size=down_shape, mode="bilinear")
            x = (x > self.valid_color).float()

            for i in range(iters):
                x = self.conv(x)
                # Threshold: If convolution result ==5, set to 1; else 0
                x = (x > 0.5).float()

            for i in range(iters):
                x = self.conv(x)
                # Threshold: If convolution result ==5, set to 1; else 0
                x = (x > 8.99).float()
                
            x = F.interpolate(x, size=src_shape, mode="bilinear")

        return x > 0.5

    def forward(self, input_c2w_t, render_normal, valid_mask):
        up_score = None
        if np.random.random() > 0.5:  # x is main direction
            if input_c2w_t[:, 0] > 0:
                filter_vector = self.xy_vectors[:, :, 0:1]
            else:
                filter_vector = self.xy_vectors[:, :, 1:2]
        else:  # y is main direction
            if input_c2w_t[:, 1] > 0:
                filter_vector = self.xy_vectors[:, :, 2:3]
            else:
                filter_vector = self.xy_vectors[:, :, 3:4]

        noised_filter_vector = 2 * (
                    torch.rand(filter_vector.shape, device=self.device) - 0.5) * self.global_drop_rate
        noised_filter_vector = self.to_tensor(noised_filter_vector, device=self.device) + filter_vector

        filter_score = render_normal * noised_filter_vector
        filter_score = torch.sum(filter_score, dim=-1, keepdim=True)  # nhw
        temp_mask = torch.logical_and(valid_mask, filter_score > 0)
        valid_score = filter_score[temp_mask]

        top_rate = np.random.random() * self.face_drop_rate
        if valid_score.shape[0] < 1000:
            return valid_mask, None

        sample_score = valid_score[::4]
        max_score = torch.max(sample_score)
        min_score = torch.min(sample_score)
        threshold = max_score - (max_score - min_score) * top_rate

        sample_mask = valid_score >= threshold
        cur_indices = torch.nonzero(sample_mask, as_tuple=False).squeeze()
        valid_count = cur_indices.numel()
        if valid_count == 0:
            return valid_mask, None

        total_count = valid_score.numel()
        valid_rate = valid_count * 1.0 / total_count
        if valid_rate > 0.4:
            new_k = int(0.4 * valid_score.shape[0])
            cur_indices = cur_indices[:new_k]

        valid_score[cur_indices] = 2
        filter_score[temp_mask] = valid_score

        filter_mask = filter_score > 1.5
        iters = self.erode_iters
        down_scale = self.down_scale
            
        left_mask = ~filter_mask
        left_mask = self.erode_forward(left_mask, iters=iters, down_scale=down_scale).permute(0, 2, 3, 1)
        left_mask = torch.logical_and(valid_mask, left_mask)

        return left_mask, up_score

