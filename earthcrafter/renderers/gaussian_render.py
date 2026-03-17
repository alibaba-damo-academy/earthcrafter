#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#
import sys

sys.path.append('/root/dl/trellis/')
import torch
import math
from easydict import EasyDict as edict
import numpy as np
from earthcrafter.representations.gaussian import Gaussian
from earthcrafter.renderers.sh_utils import eval_sh
# from ..representations.gaussian import Gaussian
# from .sh_utils import eval_sh
import torch.nn.functional as F
from easydict import EasyDict as edict


def intrinsics_to_projection(
        intrinsics: torch.Tensor,
        near: float,
        far: float,
) -> torch.Tensor:
    """
    OpenCV intrinsics to OpenGL perspective matrix

    Args:
        intrinsics (torch.Tensor): [3, 3] OpenCV intrinsics matrix
        near (float): near plane to clip
        far (float): far plane to clip
    Returns:
        (torch.Tensor): [4, 4] OpenGL perspective matrix
    """
    # print(intrinsics.shape)
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]
    ret = torch.zeros((4, 4), dtype=intrinsics.dtype, device=intrinsics.device)
    ret[0, 0] = 2 * fx
    ret[1, 1] = 2 * fy
    ret[0, 2] = 2 * cx - 1
    ret[1, 2] = - 2 * cy + 1
    ret[2, 2] = far / (far - near)
    ret[2, 3] = near * far / (near - far)
    ret[3, 2] = 1.
    return ret

def render(viewpoint_camera, pc: Gaussian, pipe, bg_color: torch.Tensor, scaling_modifier=1.0, override_color=None):
    """
    Render the scene.

    Background tensor (bg_color) must be on GPU!
    """
    # lazy import
    if 'GaussianRasterizer' not in globals():
        from diff_gaussian_rasterization import GaussianRasterizer, GaussianRasterizationSettings

    # Create zero tensor. We will use it to make pytorch return gradients of the 2D (screen-space) means
    screenspace_points = torch.zeros_like(pc.get_xyz, dtype=pc.get_xyz.dtype, requires_grad=True, device="cuda") + 0
    try:
        screenspace_points.retain_grad()
    except:
        pass
    # Set up rasterization configuration
    tanfovx = math.tan(viewpoint_camera.FoVx * 0.5)
    tanfovy = math.tan(viewpoint_camera.FoVy * 0.5)

    kernel_size = pipe.kernel_size
    subpixel_offset = torch.zeros((int(viewpoint_camera.image_height), int(viewpoint_camera.image_width), 2),
                                  dtype=torch.float32, device="cuda")

    raster_settings = GaussianRasterizationSettings(
        image_height=int(viewpoint_camera.image_height),
        image_width=int(viewpoint_camera.image_width),
        tanfovx=tanfovx,
        tanfovy=tanfovy,
        kernel_size=kernel_size,
        subpixel_offset=subpixel_offset,
        bg=bg_color,
        scale_modifier=scaling_modifier,
        viewmatrix=viewpoint_camera.world_view_transform,
        projmatrix=viewpoint_camera.full_proj_transform,
        sh_degree=pc.active_sh_degree,
        campos=viewpoint_camera.camera_center,
        prefiltered=False,
        debug=pipe.debug
    )

    rasterizer = GaussianRasterizer(raster_settings=raster_settings)

    means3D = pc.get_xyz
    means2D = screenspace_points
    opacity = pc.get_opacity

    # If precomputed 3d covariance is provided, use it. If not, then it will be computed from
    # scaling / rotation by the rasterizer.
    scales = None
    rotations = None
    cov3D_precomp = None
    if pipe.compute_cov3D_python:
        cov3D_precomp = pc.get_covariance(scaling_modifier)
    else:
        scales = pc.get_scaling
        rotations = pc.get_rotation

    # If precomputed colors are provided, use them. Otherwise, if it is desired to precompute colors
    # from SHs in Python, do it. If not, then SH -> RGB conversion will be done by rasterizer.
    shs = None
    colors_precomp = None
    if override_color is None:
        if pipe.convert_SHs_python:
            shs_view = pc.get_features.transpose(1, 2).view(-1, 3, (pc.max_sh_degree + 1) ** 2)
            dir_pp = (pc.get_xyz - viewpoint_camera.camera_center.repeat(pc.get_features.shape[0], 1))
            dir_pp_normalized = dir_pp / dir_pp.norm(dim=1, keepdim=True)
            sh2rgb = eval_sh(pc.active_sh_degree, shs_view, dir_pp_normalized)
            colors_precomp = torch.clamp_min(sh2rgb + 0.5, 0.0)
        else:
            shs = pc.get_features
    else:
        colors_precomp = override_color

    # print(opacity.dtype, scales.dtype, rotations.dtype)
    # print(means3D.dtype, means2D.dtype)
    # print(shs.dtype)
    print('means3D:{}'.format(torch.min(means3D), torch.max(means3D)))
    print('opacity:{}'.format(torch.min(opacity), torch.max(opacity)))
    print('scales:{}'.format(torch.min(scales), torch.max(scales)))

    # Rasterize visible Gaussians to image, obtain their radii (on screen).
    rendered_image, radii = rasterizer(
        means3D=means3D,
        means2D=means2D,
        shs=shs,
        colors_precomp=colors_precomp,
        opacities=opacity,
        scales=scales,
        rotations=rotations,
        cov3D_precomp=cov3D_precomp
    )

    # Those Gaussians that were frustum culled or had a radius of 0 were not visible.
    # They will be excluded from value updates used in the splitting criteria.
    return edict({"render": rendered_image,
                  "viewspace_points": screenspace_points,
                  "visibility_filter": radii > 0,
                  "radii": radii})

class GaussianRenderer:
    """
    Renderer for the Voxel representation.

    Args:
        rendering_options (dict): Rendering options.
    """

    def __init__(self, rendering_options={}) -> None:
        # print(rendering_options)
        self.pipe = edict({
            "kernel_size": 0.1,
            "convert_SHs_python": False,
            "compute_cov3D_python": False,
            "scale_modifier": 1.0,
            "debug": False
        })
        self.rendering_options = edict({
            "render_width": None,
            "render_height": None,
            "near": None,
            "far": None,
            "ssaa": 1,
            "bg_color": 'random',
        })
        self.rendering_options.update(rendering_options)
        print(self.rendering_options)
        self.bg_color = None

    def render(
            self,
            gausssian: Gaussian,
            extrinsics: torch.Tensor,
            intrinsics: torch.Tensor,
            colors_overwrite: torch.Tensor = None
    ) -> edict:
        """
        Render the gausssian.

        Args:
            gaussian : gaussianmodule
            extrinsics (torch.Tensor): (4, 4) camera extrinsics
            intrinsics (torch.Tensor): (3, 3) camera intrinsics
            colors_overwrite (torch.Tensor): (N, 3) override color

        Returns:
            edict containing:
                color (torch.Tensor): (3, H, W) rendered color image
        """
        render_width = self.rendering_options["render_width"]
        render_height = self.rendering_options["render_height"]

        near = self.rendering_options["near"]
        far = self.rendering_options["far"]
        ssaa = self.rendering_options["ssaa"]

        if self.rendering_options["bg_color"] == 'random':
            self.bg_color = torch.zeros(3, dtype=torch.float32, device="cuda")
            if np.random.rand() < 0.5:
                self.bg_color += 1
        else:
            self.bg_color = torch.tensor(self.rendering_options["bg_color"], dtype=torch.float32, device="cuda")

        view = extrinsics
        perspective = intrinsics_to_projection(intrinsics, near, far)
        camera = torch.inverse(view)[:3, 3]
        focalx = intrinsics[0, 0]
        focaly = intrinsics[1, 1]
        fovx = 2 * torch.atan(0.5 / focalx)
        fovy = 2 * torch.atan(0.5 / focaly)

        camera_dict = edict({
            "image_height": render_height * ssaa,
            "image_width": render_width * ssaa,
            "FoVx": fovx,
            "FoVy": fovy,
            "znear": near,
            "zfar": far,
            "world_view_transform": view.T.contiguous(),
            "projection_matrix": perspective.T.contiguous(),
            "full_proj_transform": (perspective @ view).T.contiguous(),
            "camera_center": camera
        })

        # Render
        render_ret = render(camera_dict, gausssian, self.pipe, self.bg_color, override_color=colors_overwrite,
                            scaling_modifier=self.pipe.scale_modifier)

        if ssaa > 1:
            render_ret.render = F.interpolate(render_ret.render[None], size=(resolution, resolution), mode='bilinear',
                                              align_corners=False, antialias=True).squeeze()

        ret = edict({
            'color': render_ret['render'],
            'mask': render_ret['visibility_filter']

        })
        return ret


if __name__ == '__main__':
    import os
    import cv2
    import json

    scene_dir = 'your_dataset_base_dir/video_results/landmark_l1_0001_idx140_-73.79536580142921_40.690529291663594_-73.78945036598296_40.695031850150116'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    pose_path = os.path.join(scene_dir, 'transforms.json')
    with open(pose_path, "rb") as f:
        pose_json = json.load(f)

    mesh_path = os.path.join(scene_dir, 'texture_mesh.pkl')
    mesh_obj = torch.load(mesh_path)
    planar_vertices = torch.from_numpy(mesh_obj['vertices']).to(torch.float32).to(device)
    colors = torch.from_numpy(mesh_obj['colors'] / 255.0).to(torch.float32).to(device)
    print(planar_vertices.device)
    rep_config = {
        "lr": {
            "_xyz": 1.0,
            "_features_dc": 1.0,
            "_opacity": 1.0,
            "_scaling": 1.0,
            "_rotation": 0.1
        },
        "perturb_offset": True,
        "voxel_size": 1.5,
        "num_gaussians": 1,
        "2d_filter_kernel_size": 0.1,
        "3d_filter_kernel_size": 9e-4,
        "scaling_bias": 4e-3,
        "opacity_bias": 0.1,
        "scaling_activation": "exp"
    }

    gs_layout = {
        '_xyz': {'shape': (rep_config['num_gaussians'], 3), 'size': rep_config['num_gaussians'] * 3},
        '_features_dc': {'shape': (rep_config['num_gaussians'], 1, 3),
                         'size': rep_config['num_gaussians'] * 3},
        '_scaling': {'shape': (rep_config['num_gaussians'], 3), 'size': rep_config['num_gaussians'] * 3},
        '_rotation': {'shape': (rep_config['num_gaussians'], 4), 'size': rep_config['num_gaussians'] * 4},
        '_opacity': {'shape': (rep_config['num_gaussians'], 1), 'size': rep_config['num_gaussians']},
    }

    representation = Gaussian(
        sh_degree=0,
        aabb=[-0.0, -0.0, -0.0, 1.0, 1.0, 1.0],
        mininum_kernel_size=rep_config['3d_filter_kernel_size'],
        scaling_bias=rep_config['scaling_bias'],
        opacity_bias=rep_config['opacity_bias'],
        scaling_activation=rep_config['scaling_activation'],
        device=device
    )

    opacities = torch.zeros((planar_vertices.shape[0], 1), dtype=torch.float32).to(planar_vertices) + 0.9
    scaling = torch.zeros((planar_vertices.shape[0], 3), dtype=torch.float32).to(planar_vertices) + 0.003
    rotation = torch.randn((planar_vertices.shape[0], 4), dtype=torch.float32).to(planar_vertices)
    rotation = rotation / torch.norm(rotation, dim=-1, keepdim=True)
    colors = colors.unsqueeze(1)

    representation.from_xyz(planar_vertices)
    representation.from_opacity(opacities=opacities)
    representation.from_scaling(scales=scaling)
    representation.from_features(features=colors)
    representation.from_rotation(rots=rotation)

    scales = representation.get_scaling
    print('Scale: Min:{}  Max:{}'.format(torch.min(scales), torch.max(scales)))
    render_width = 1280
    render_height = 720

    near = 0.0001
    far = 20.0
    ssaa = 1

    bg_color = torch.tensor([0, 0, 0], dtype=torch.float32, device=device)

    intrinsics = np.eye(3)
    intrinsics[0, 0] = 2041.66146
    intrinsics[1, 1] = 2041.66146
    intrinsics[0, 2] = render_width / 2.0
    intrinsics[1, 2] = render_height / 2.0
    intrinsics = torch.from_numpy(intrinsics).to(planar_vertices)

    focalx = intrinsics[0, 0]
    focaly = intrinsics[1, 1]
    # cx = intrinsics[0, 2]
    # cy = intrinsics[1, 2]
    #
    fovx = 2 * math.atan(render_width / (2 * focalx))
    fovy = 2 * math.atan(render_height / (2 * focaly))

    # focal_x = 0.5 / torch.tan(fov_x / 2)
    # focal_y = 0.5 / torch.tan(fov_y / 2)
    # cx = cy = 0.5

    perspective = intrinsics_to_projection(intrinsics, near, far)
    # perspective = intrinsics_to_projection(intrinsics, near, far)

    pipe = edict({
        "kernel_size": 0.1,
        "convert_SHs_python": False,
        "compute_cov3D_python": False,
        "scale_modifier": 1.0,
        "debug": True
    })

    for cur_frame_idx, cur_frame in enumerate(pose_json['frames'][-8:]):
        cur_image_path = cur_frame['file_path']
        cur_image_path = os.path.join(scene_dir, cur_image_path)
        cur_image = cv2.imread(cur_image_path, -1)

        cur_c2w = np.array(cur_frame['transform_matrix'])
        cur_c2w[:3, 1:3] *= -1

        view = np.linalg.inv(cur_c2w)
        view = torch.from_numpy(view).to(planar_vertices)

        camera = torch.inverse(view)[:3, 3]
        print(camera)
        camera_dict = edict({
            "image_height": render_height * ssaa,
            "image_width": render_width * ssaa,
            "FoVx": fovx,
            "FoVy": fovy,
            "znear": near,
            "zfar": far,
            "world_view_transform": view.T.contiguous(),
            "projection_matrix": perspective.T.contiguous(),
            "full_proj_transform": (perspective @ view).T.contiguous(),
            "camera_center": camera
        })

        render_ret = render(camera_dict, representation, pipe, bg_color, override_color=None, scaling_modifier=1.0)
        cur_3dgs_image = render_ret['render'].permute(1, 2, 0).cpu().detach().numpy()

        print(cur_3dgs_image.shape, cur_image.shape)
        save_dir = './image_visual/gs_test/'
        os.makedirs(save_dir, exist_ok=True)
        cur_save_path = os.path.join(save_dir, 'render_{}.jpg'.format(cur_frame_idx))
        cur_3dgs_image = np.clip(cur_3dgs_image * 255, 0, 255).astype(np.uint8)

        cur_image = np.concatenate([cur_image, cur_3dgs_image], axis=1)
        cv2.imwrite(cur_save_path, cur_image)
        print('loss image: {}'.format(cur_save_path))