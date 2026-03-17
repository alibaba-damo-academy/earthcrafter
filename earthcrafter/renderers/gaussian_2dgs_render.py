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
import copy
import sys

sys.path.append('/root/dl/trellis/')
import torch
import math
from easydict import EasyDict as edict
import numpy as np
from earthcrafter.representations.gaussian import Gaussian
import torch.nn.functional as F
from easydict import EasyDict as edict
from gsplat.rendering import rasterization_2dgs
from earthcrafter.renderers.prepare_voxel_data import *


def rgb_to_sh(rgb):
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def rendering(means, rotations, scales, opacities, colors, w2cs, intrinsics, sh_degree, render_shape, render_mode='RGB',
              down_scale=None, max_renders=30):
    if down_scale is not None:
        intrinsics = intrinsics.clone().detach()
        intrinsics[:, 0, 0] /= down_scale
        intrinsics[:, 1, 1] /= down_scale
        intrinsics[:, 0, 2] /= down_scale
        intrinsics[:, 1, 2] /= down_scale
        render_shape = (render_shape[0] // down_scale, render_shape[1] // down_scale)

    if w2cs.shape[0] > max_renders:
        w2c_list = torch.split(w2cs, 2)
        intrins_list = torch.split(intrinsics, 2)

        alpha_list = []
        render_list = []
        for cur_w2cs, cur_intrinsics in zip(w2c_list, intrins_list):
            (cur_render_colors,
             cur_render_alphas,
             cur_render_normals,
             cur_normals_from_depth,
             cur_render_distort,
             cur_render_median,
             cur_info) = rasterization_2dgs(
                means=means,
                quats=rotations,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=cur_w2cs,  # [C, 4, 4]
                Ks=cur_intrinsics,  # [C, 3, 3]
                sh_degree=sh_degree,
                width=render_shape[1],
                height=render_shape[0],
                render_mode=render_mode
            )
            render_list.append(cur_render_colors)
            alpha_list.append(cur_render_alphas)
        # if len(render_list) < 300:
        #     cur_render_colors = torch.cat(render_list, dim=0)
        #     cur_render_alphas = torch.cat(alpha_list, dim=0)
        # else:
        cur_render_colors = render_list
        cur_render_alphas = alpha_list
    else:
        (cur_render_colors,
         cur_render_alphas,
         cur_render_normals,
         cur_normals_from_depth,
         cur_render_distort,
         cur_render_median,
         cur_info) = rasterization_2dgs(
            means=means,
            quats=rotations,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=w2cs,  # [C, 4, 4]
            Ks=intrinsics,  # [C, 3, 3]
            sh_degree=sh_degree,
            width=render_shape[1],
            height=render_shape[0],
            render_mode=render_mode
        )
    return edict({"render": cur_render_colors, "alphas": cur_render_alphas})


def render_2dgs(pc, w2cs, intrinsics, render_shape, render_mode='RGB'):
    means3D = pc.get_xyz
    scales = pc.get_scaling
    opacities = pc.get_opacity.squeeze(-1)
    colors = pc.get_features
    rotations = pc.get_rotation
    # print('scales:Min{} Max:{}'.format(torch.min(scales), torch.max(scales)))
    # print('opacity:Min{} Max:{}'.format(torch.min(opacity), torch.max(opacity)))
    # print('means3D:Min{} Max:{}'.format(torch.min(means3D), torch.max(means3D)))

    result = rendering(
        means=means3D,
        rotations=rotations,
        scales=scales,
        opacities=opacities,
        colors=colors,
        w2cs=w2cs,  # [C, 4, 4]
        intrinsics=intrinsics,  # [C, 3, 3]
        sh_degree=pc.sh_degree,
        render_shape=render_shape,
        render_mode=render_mode
    )

    return result


def render_2dgs_mask(pc, w2cs, intrinsics, render_shape, down_scale=8, voxel_normal=None):
    means3D = pc.src_xyz
    if means3D.ndim == 3:
        means3D = means3D.flatten(0, 1)
    # print(torch.min(means3D), torch.max(means3D))
    scales = pc.get_scaling[:means3D.shape[0]].detach() * 0 + 1.0 / pc.resolution * 2.0
    opacities = pc.get_opacity[:means3D.shape[0]].squeeze(-1).detach() * 0 + 1
    if voxel_normal is None:
        colors = pc.get_features[:means3D.shape[0], 0:1, :3].detach() * 0 + 1.0
    else:
        assert voxel_normal.shape[0] == means3D.shape[
            0], 'Voxel normal shape:{} should equal to mean3d shape:{}'.format(voxel_normal.shape, means3D.shape)
        colors = voxel_normal
    rotations = pc.get_rotation[:means3D.shape[0]].detach()
    # print('scales:Min{} Max:{}'.format(torch.min(scales), torch.max(scales)))
    # print('opacity:Min{} Max:{}'.format(torch.min(opacity), torch.max(opacity)))
    # print('means3D:Min{} Max:{}'.format(torch.min(means3D), torch.max(means3D)))
    result = rendering(
        means=means3D,
        rotations=rotations,
        scales=scales,
        opacities=opacities,
        colors=colors,
        w2cs=w2cs,  # [C, 4, 4]
        intrinsics=intrinsics,  # [C, 3, 3]
        sh_degree=0,
        render_shape=render_shape,
        render_mode='RGB',
        down_scale=down_scale,
    )

    if voxel_normal is not None:
        points_result = rendering(
            means=means3D,
            rotations=rotations,
            scales=scales,
            opacities=opacities,
            colors=means3D.unsqueeze(1),
            w2cs=w2cs,  # [C, 4, 4]
            intrinsics=intrinsics,  # [C, 3, 3]
            sh_degree=0,
            render_shape=render_shape,
            render_mode='RGB',
            down_scale=down_scale,
        )

        render_normal = result['render'][..., :3]  # 0.7820
        render_points = points_result['render'][..., :3]  # nhw3

        batch_size = w2cs.shape[0]
        c2w = torch.inverse(w2cs)
        cur_t = c2w[:, :3, 3].reshape(batch_size, 1, 1, 3)  # nx1x1x3
        gb_viewdirs = F.normalize(cur_t - render_points, dim=-1)  # nhw3
        render_normal = F.normalize(render_normal, dim=-1)  # nhw3
        view_score = torch.sum(gb_viewdirs * render_normal, dim=-1)  # nhw
        valid_mask = view_score > 0

        # save_dir = './visual_intergs/'
        # os.makedirs(save_dir, exist_ok=True)
        # render_visual_normal = (render_normal + 1) / 2
        #
        # # render_valid_mask = render_valid_mask.repeat(1, 1, 1, 3)
        # view_visual_score = (view_score.unsqueeze(-1).repeat(1, 1, 1, 3) + 1) / 2
        #
        # for cur_sub_idx in range(w2cs.shape[0]):
        #     cur_save_path = os.path.join(save_dir,
        #                                  '{}_render_{}_{}.jpg'.format('sub_iters', 0, cur_sub_idx))
        #     render_valid_erode_mask = invalid_mask.unsqueeze(-1).repeat(1, 1, 1, 3).float()
        #
        #     # cur_image = (sp_gt_image[cur_sub_idx] * 0.3 + 0.7 * render_image[cur_sub_idx]) #.detach().cpu().numpy()
        #     cur_image = torch.cat([render_visual_normal[cur_sub_idx], view_visual_score[cur_sub_idx], render_valid_erode_mask[cur_sub_idx]],
        #                           dim=1).detach().cpu().numpy()
        #     cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)[..., ::-1]
        #     cv2.imwrite(cur_save_path, cur_image)
        #     print('loss image: {}  step:{}'.format(cur_save_path, 0))

        result['view_mask'] = valid_mask

    return result


class Gaussian2DgsRenderer:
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
        print('****************2DGS-Render****************')
        print(self.rendering_options)
        self.bg_color = None

    def render(
            self,
            gausssian: Gaussian,
            w2cs: torch.Tensor,
            intrinsics: torch.Tensor,
            is_mask: bool = False,
            down_scale=1,
            voxel_normal=None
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

        # Render
        render_shape = (render_height, render_width)
        if is_mask:
            render_ret = render_2dgs_mask(gausssian, w2cs, intrinsics, render_shape=render_shape, down_scale=down_scale,
                                          voxel_normal=voxel_normal)
        else:
            render_ret = render_2dgs(gausssian, w2cs, intrinsics, render_shape=render_shape)

        ret = edict({
            'render': render_ret['render'],
            'alphas': render_ret['alphas']

        })

        if 'view_mask' in render_ret:
            ret['view_mask'] = render_ret['view_mask']
        return ret

    def gaussian_opt(self, gausssian: Gaussian, w2cs, intrinsics, gt_images, lr_rate, loss_object, render_mode='RGB',
                     erode_layer=None, voxel_normal=None, is_main=False):

        src_offsets = gausssian._offsets.clone()
        src_scaling = gausssian._scaling.clone()
        src_rotation = gausssian._rotation.clone()
        src_opacity = gausssian._opacity.clone()
        src_features_dc = gausssian._features_dc.clone()

        batch_size = w2cs.shape[0]
        sh_degree = gausssian.sh_degree
        train_gaussian = gausssian
        optimizer = train_gaussian.get_train_parameters(batch_size, lr_rate)

        render_width = self.rendering_options["render_width"]
        render_height = self.rendering_options["render_height"]
        render_shape = (render_height, render_width)

        render_normal = None
        first_render_image = None
        render_valid_mask = None
        for cur_iter in range(gausssian.rep_config['gs_train_iters']):
            means3d = train_gaussian.get_xyz
            scales = train_gaussian.get_scaling
            opacities = train_gaussian.get_opacity.squeeze(-1)
            sh_colors = train_gaussian.get_features
            quats = train_gaussian.get_rotation

            render_result = rendering(means3d, quats, scales, opacities, sh_colors, w2cs, intrinsics,
                                      sh_degree=sh_degree, render_shape=render_shape)
            render_image = render_result['render'][..., :3]
            if cur_iter == 0:
                first_render_image = render_image.clone()

            if render_valid_mask is None:
                with torch.no_grad():
                    mask_means3D, mask_scales, mask_opacities, mask_rotations, mask_colors = gausssian.get_mask_params(voxel_normal)
                    # mask_colors = (mask_colors + 1) / 2
                    render_mask_result = rendering(mask_means3D, mask_rotations, mask_scales, mask_opacities, mask_colors,
                                                   w2cs, intrinsics, sh_degree=0, render_shape=render_shape, down_scale=8)
                    render_valid_mask = render_mask_result['alphas'][..., :1]  # 0.7820
                    render_normal = render_mask_result['render'][..., :3]  # 0.7820

                    render_mask_result = rendering(mask_means3D, mask_rotations, mask_scales, mask_opacities, mask_means3D.unsqueeze(1),
                                                   w2cs, intrinsics, sh_degree=0, render_shape=render_shape, down_scale=8)
                    render_points = render_mask_result['render'][..., :3]  #nhw3

                    c2w = torch.inverse(w2cs)
                    cur_t = c2w[:, :3, 3].reshape(batch_size, 1, 1, 3)  # nx1x1x3
                    gb_viewdirs = F.normalize(cur_t - render_points, dim=-1)  # nhw3
                    render_normal = F.normalize(render_normal, dim=-1)  # nhw3
                    view_score = torch.sum(gb_viewdirs * render_normal, dim=-1) # nhw1

                    render_valid_mask[view_score < 0] = 0
                    # view_score = F.interpolate(view_score.unsqueeze(1),
                    #                                   size=render_image.shape[1:3], mode="bilinear").squeeze(1)

                    # valid_view_mask = view_score.unsqueeze(-1) > 0

                    # normal_shape = render_normal.shape[1:3]
                    # render_normal = F.interpolate(render_normal, size=render_image.shape[1:3], mode="bilinear")
                    # render_normal = render_normal.permute(0, 2, 3, 1)
                    # print(torch.unique(render_valid_mask))

                    # ray_dirs = self.get_ray_dirs(w2cs, intrinsics, render_normal.shape[1:3])
                    # ray_dirs = ray_dirs / torch.norm(ray_dirs, dim=-1, keepdim=True)  # Normalize
                    # render_normal = render_normal / torch.norm(render_normal, dim=-1, keepdim=True)  # Normalize
                    # # ray_dirs = ray_dirs.reshape(render_normal.shape)
                    # view_score = torch.sum(ray_dirs * render_normal, dim=-1)
                    # render_normal = (render_normal + 1) / 2.0

                    if erode_layer is not None:
                        render_valid_mask = erode_layer(render_valid_mask, iters=2, down_scale=8).permute(0, 2, 3, 1)
                    else:
                        render_valid_mask = render_valid_mask > 0.3

                    render_invalid_mask = ~render_valid_mask.squeeze(-1)

                    del mask_means3D, mask_scales, mask_opacities, mask_rotations, mask_colors, render_mask_result
            else:
                render_invalid_mask = ~render_valid_mask[..., 0]

            # if is_main:
                # print('intra_iter:{}  gs num:{}  MeanScale:{}'.format(cur_iter, means3d.shape[0], torch.mean(scales)))
            # print(render_image.shape, render_invalid_mask.shape, gt_images.shape)
            # save_dir = './visual_intergs/'
            # os.makedirs(save_dir, exist_ok=True)
            # if cur_iter % 1 == 0:
            #     render_visual_normal = F.interpolate(render_normal.permute(0, 3, 1, 2), size=render_image.shape[1:3], mode="bilinear")
            #     render_visual_normal = (render_visual_normal.permute(0, 2, 3, 1) + 1) / 2

            #     # render_valid_mask = render_valid_mask.repeat(1, 1, 1, 3)
            #     render_valid_erode_mask = render_valid_mask.repeat(1, 1, 1, 3)
            #     view_visual_score = F.interpolate(view_score.unsqueeze(1),
            #                                       size=render_image.shape[1:3], mode="bilinear").squeeze(1).unsqueeze(-1)
            #     view_visual_score = (view_visual_score.repeat(1, 1, 1, 3) + 1) / 2

            #     for cur_sub_idx in range(w2cs.shape[0]):
            #         cur_save_path = os.path.join(save_dir,
            #                                      '{}_render_{}_{}.jpg'.format('sub_iters', cur_iter, cur_sub_idx))
            #         # cur_image = (sp_gt_image[cur_sub_idx] * 0.3 + 0.7 * render_image[cur_sub_idx]) #.detach().cpu().numpy()
            #         cur_image = torch.cat([gt_images[cur_sub_idx].clone(), render_visual_normal[cur_sub_idx], view_visual_score[cur_sub_idx],
            #                                render_valid_erode_mask[cur_sub_idx], render_image[cur_sub_idx]],
            #                               dim=1).detach().cpu().numpy()
            #         cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)[..., ::-1]
            #         cv2.imwrite(cur_save_path, cur_image)
            #         print('loss image: {}  step:{}'.format(cur_save_path, cur_iter))
            # print('Iter:{}   IterScale:{}    OuterScale:{}'.format(cur_iter, src_scaling[10000],
            #                                                        gausssian._scaling[10000]))

            image_loss = loss_object.l1_loss(render_image, gt_images.clone(), input_invalid_mask=render_invalid_mask)
            ssim_loss = loss_object.ssim_loss(render_image, gt_images.clone(), input_invalid_mask=render_invalid_mask)
            image_loss = loss_object.check_loss(image_loss) * loss_object.gs_pixel_weight
            ssim_loss = loss_object.check_loss(ssim_loss) * loss_object.gs_ssim_weight
            loss = image_loss + ssim_loss
            loss.backward()

            optimizer.step()
            optimizer.zero_grad()
            del means3d, quats, scales, opacities, sh_colors, render_result

        offsets_loss = loss_object.attribute_l1_loss(src_offsets, train_gaussian._offsets.detach())
        scales_loss = loss_object.attribute_l1_loss(src_scaling, train_gaussian._scaling.detach())
        quats_loss = loss_object.attribute_l1_loss(src_rotation, train_gaussian._rotation.detach())
        opacities_loss = loss_object.attribute_l1_loss(src_opacity, train_gaussian._opacity.detach())
        sh_colors_loss = loss_object.attribute_l1_loss(src_features_dc, train_gaussian._features_dc.detach())
        del optimizer, train_gaussian
        total_loss = offsets_loss + scales_loss + quats_loss + opacities_loss + sh_colors_loss
        return {'render': first_render_image, 'mask': render_valid_mask, 'loss': total_loss}


def global_test():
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
    sh_degree = 0
    color_channels = (sh_degree + 1) ** 2
    gs_layout = {
        '_xyz': {'shape': (rep_config['num_gaussians'], 3), 'size': rep_config['num_gaussians'] * 3},
        '_features_dc': {'shape': (rep_config['num_gaussians'], color_channels, 3),
                         'size': rep_config['num_gaussians'] * 3},
        '_scaling': {'shape': (rep_config['num_gaussians'], 3), 'size': rep_config['num_gaussians'] * 3},
        '_rotation': {'shape': (rep_config['num_gaussians'], 4), 'size': rep_config['num_gaussians'] * 4},
        '_opacity': {'shape': (rep_config['num_gaussians'], 1), 'size': rep_config['num_gaussians']},
    }

    representation = Gaussian(
        sh_degree=sh_degree,
        aabb=[-0.0, -0.0, -0.0, 1.0, 1.0, 1.0],
        scaling_bias=rep_config['scaling_bias'],
        opacity_bias=rep_config['opacity_bias'],
        scaling_activation=rep_config['scaling_activation'],
        device=device
    )

    opacities = torch.zeros((planar_vertices.shape[0], 1), dtype=torch.float32).to(planar_vertices) + 0.9
    scaling = torch.zeros((planar_vertices.shape[0], 3), dtype=torch.float32).to(planar_vertices) + 0.003
    rotation = torch.randn((planar_vertices.shape[0], 4), dtype=torch.float32).to(planar_vertices)
    rotation = rotation / torch.norm(rotation, dim=-1, keepdim=True)
    colors = colors[:, [2, 1, 0]].unsqueeze(1)
    colors = rgb_to_sh(colors)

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
        cur_w2c = np.linalg.inv(cur_c2w)

        cur_w2c = torch.from_numpy(cur_w2c).to(planar_vertices).unsqueeze(0)
        cur_intrinsic = intrinsics.unsqueeze(0)
        cur_2dgs_result = render_2dgs(representation, cur_w2c, cur_intrinsic,
                                      render_shape=(render_height, render_width))
        cur_2dgs_image = cur_2dgs_result['render'][0, :, :, 0:3].cpu().detach().numpy()

        print(cur_2dgs_image.shape, cur_image.shape)
        save_dir = './image_visual/gs_test/'
        os.makedirs(save_dir, exist_ok=True)
        cur_save_path = os.path.join(save_dir, 'render_{}.jpg'.format(cur_frame_idx))
        cur_2dgs_image = np.clip(cur_2dgs_image * 255, 0, 255).astype(np.uint8)
        cur_image = np.concatenate([cur_image, cur_2dgs_image], axis=1)
        cv2.imwrite(cur_save_path, cur_image)
        print('loss image: {}'.format(cur_save_path))


def visual_feat(input_feat):
    min_feat = torch.min(input_feat, dim=0, keepdim=True)[0]
    max_feat = torch.max(input_feat, dim=0, keepdim=True)[0]
    print(min_feat.shape, max_feat.shape)
    norm_feat = (input_feat - min_feat) / max_feat
    return norm_feat


def pose_alignment(input_poses,
                   input_local_offset, input_local_scale,
                   input_local_shape_scale):
    local_offset = np.array(input_local_offset)
    local_scale = np.array(input_local_scale)
    print('local_offset:{}   local_scale:{}   local_shape_scale:{}'.format(local_offset, local_scale,
                                                                           input_local_shape_scale))

    pose_t = input_poses[:3, 3]
    global_pose_t = (pose_t - local_offset) / local_scale  # convert to local range [-0.0, 1.0]
    global_pose_t = global_pose_t * input_local_shape_scale  # convert to local range [0, 0.95]
    new_poses = input_poses.copy()
    new_poses[:3, 3] = global_pose_t
    new_poses[:3, 1:3] *= -1

    new_poses = np.linalg.inv(new_poses)
    return new_poses


def cut_vertices_by_bbox(input_vertices, input_colors, input_bbox):
    vertex_mask = ((input_vertices[:, 0] >= input_bbox[0]) & (input_vertices[:, 0] < input_bbox[2]) &
                   (input_vertices[:, 1] >= input_bbox[1]) & (input_vertices[:, 1] < input_bbox[3]))

    valid_vertices = input_vertices[vertex_mask]
    valid_colors = input_colors[vertex_mask]
    return valid_vertices, valid_colors


def test_local_pipeline():
    from earthcrafter.dataloaders.sp_vae_loader import GSVAEDataset
    val_path = 'your_dataset_base_dir/trellis/train/grid_flux/128/val_128.lst'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    resolution = 128
    render_shape = (720, 1280)
    dataloader = GSVAEDataset(val_path, split='val', load_ref_num=1, train_height=render_shape[0],
                              train_width=render_shape[1])

    for i in range(len(dataloader)):
        cur_data = dataloader.__getitem__(i)

        sp_tensor = cur_data['sp_tensor']
        xyz = (sp_tensor.coords[sp_tensor.layout[0]][:, 1:].float() + 0.5) / resolution
        xyz = xyz.cuda()
        feats = sp_tensor.feats[sp_tensor.layout[0]][:, :3].float()
        colors = visual_feat(feats)

        representation = Gaussian(
            sh_degree=0,
            aabb=[-0.0, -0.0, -0.0, 1.0, 1.0, 1.0],
            scaling_bias=0.001,
            opacity_bias=0.01,
            scaling_activation='exp',
            device=device
        )

        opacities = torch.zeros((xyz.shape[0], 1), dtype=torch.float32).to(xyz) + 0.9
        scaling = torch.zeros((xyz.shape[0], 3), dtype=torch.float32).to(xyz) + 0.003
        rotation = torch.randn((xyz.shape[0], 4), dtype=torch.float32).to(xyz)
        rotation = rotation / torch.norm(rotation, dim=-1, keepdim=True)

        colors = colors[:, [2, 1, 0]].unsqueeze(1)
        colors = rgb_to_sh(colors).to(xyz)

        representation.from_xyz(xyz)
        representation.from_opacity(opacities=opacities)
        representation.from_scaling(scales=scaling)
        representation.from_features(features=colors)
        representation.from_rotation(rots=rotation)

        gt_image = cur_data['ref_images']
        ref_w2cs = cur_data['ref_w2c'].to(xyz)
        intrinsic = cur_data['intrinsic'].to(xyz)

        for cur_frame_idx in range(ref_w2cs.shape[0]):
            cur_image = gt_image[cur_frame_idx].cpu().detach().numpy()
            cur_extr = ref_w2cs[cur_frame_idx:cur_frame_idx + 1]
            cur_intr = intrinsic[cur_frame_idx:cur_frame_idx + 1]

            cur_2dgs_result = render_2dgs(representation, cur_extr, cur_intr, render_shape=render_shape)
            cur_2dgs_image = cur_2dgs_result['render'][0, :, :, 0:3].cpu().detach().numpy()

            print(cur_2dgs_image.shape, cur_image.shape)
            save_dir = './image_visual/gs_test/'
            os.makedirs(save_dir, exist_ok=True)
            cur_save_path = os.path.join(save_dir, 'render_{}_{}.jpg'.format(i, cur_frame_idx))
            cur_2dgs_image = np.clip(cur_2dgs_image * 255, 0, 255).astype(np.uint8)
            cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)
            cur_image = np.concatenate([cur_image, cur_2dgs_image], axis=1)
            cv2.imwrite(cur_save_path, cur_image)
            print('loss image: {}'.format(cur_save_path))


def test_whole_pipeline():
    scene_dir = 'your_dataset_base_dir/video_results/landmark_l1_0001_idx140_-73.79536580142921_40.690529291663594_-73.78945036598296_40.695031850150116'
    pose_path = os.path.join(scene_dir, 'transforms.json')
    with open(pose_path, "rb") as f:
        pose_json = json.load(f)

    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    vertex_norm_scale = 0.95
    scene_offset = [0.0] * 3
    scene_scale = [1.0] * 3
    use_local_norm = True

    mesh_path = os.path.join(scene_dir, 'texture_mesh.pkl')
    mesh_obj = torch.load(mesh_path)
    planar_vertices = torch.from_numpy(mesh_obj['vertices']).to(torch.float32).to(device)
    colors = torch.from_numpy(mesh_obj['colors'] / 255.0).to(torch.float32).to(device)
    print(planar_vertices.device)

    min_corner, max_corner = get_boundingbox_of_vertices(planar_vertices)
    print('Scene range: min_corner{}  max_corner{}'.format(min_corner, max_corner))
    center_bbox = get_sub_bbox(min_corner, max_corner, sub_shape=(200, 200))[0]

    sub_planar_vertices, sub_colors = cut_vertices_by_bbox(planar_vertices, colors, center_bbox)

    cur_sub_vertices, local_offset, local_scale, shape_scale = mesh_unit_norm(sub_planar_vertices,
                                                                              shape_scale=vertex_norm_scale)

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

    if use_local_norm:
        planar_vertices = cur_sub_vertices.to(device=device, dtype=torch.float32)
        colors = sub_colors.to(device=device, dtype=torch.float32)
    else:
        planar_vertices = sub_planar_vertices.to(device=device, dtype=torch.float32)
        colors = sub_colors.to(device=device, dtype=torch.float32)

    representation = Gaussian(
        sh_degree=0,
        aabb=[-0.0, -0.0, -0.0, 1.0, 1.0, 1.0],
        scaling_bias=rep_config['scaling_bias'],
        opacity_bias=rep_config['opacity_bias'],
        scaling_activation=rep_config['scaling_activation'],
        device=device
    )

    opacities = torch.zeros((planar_vertices.shape[0], 1), dtype=torch.float32).to(planar_vertices) + 0.9
    scaling = torch.zeros((planar_vertices.shape[0], 3), dtype=torch.float32).to(planar_vertices) + 0.003
    rotation = torch.randn((planar_vertices.shape[0], 4), dtype=torch.float32).to(planar_vertices)
    rotation = rotation / torch.norm(rotation, dim=-1, keepdim=True)
    colors = colors[:, [2, 1, 0]].unsqueeze(1)
    colors = rgb_to_sh(colors)

    representation.from_xyz(planar_vertices)
    representation.from_opacity(opacities=opacities)
    representation.from_scaling(scales=scaling)
    representation.from_features(features=colors)
    representation.from_rotation(rots=rotation)

    scales = representation.get_scaling
    print('Scale: Min:{}  Max:{}'.format(torch.min(scales), torch.max(scales)))
    render_width = 1280
    render_height = 720

    intrinsics = np.eye(3)
    intrinsics[0, 0] = 2041.66146
    intrinsics[1, 1] = 2041.66146
    intrinsics[0, 2] = render_width / 2.0
    intrinsics[1, 2] = render_height / 2.0
    intrinsics = torch.from_numpy(intrinsics).to(planar_vertices)

    for cur_frame_idx, cur_frame in enumerate(pose_json['frames'][-8:]):
        cur_image_path = cur_frame['file_path']
        cur_image_path = os.path.join(scene_dir, cur_image_path)
        cur_image = cv2.imread(cur_image_path, -1)

        cur_c2w = np.array(cur_frame['transform_matrix'])
        if use_local_norm:
            cur_c2w = pose_alignment(cur_c2w,
                                     input_local_offset=local_offset.cpu().numpy(),
                                     input_local_scale=local_scale.cpu().numpy(),
                                     input_local_shape_scale=shape_scale)
        else:
            cur_c2w[:3, 1:3] *= -1
            cur_w2c = np.linalg.inv(cur_c2w)

        cur_w2c = torch.from_numpy(cur_w2c).to(planar_vertices).unsqueeze(0)
        cur_intrinsic = intrinsics.unsqueeze(0)
        cur_2dgs_result = render_2dgs(representation, cur_w2c, cur_intrinsic,
                                      render_shape=(render_height, render_width))
        cur_2dgs_image = cur_2dgs_result['render'][0, :, :, 0:3].cpu().detach().numpy()

        print(cur_2dgs_image.shape, cur_image.shape)
        save_dir = './image_visual/gs_test/'
        os.makedirs(save_dir, exist_ok=True)
        cur_save_path = os.path.join(save_dir, 'render_{}.jpg'.format(cur_frame_idx))
        cur_2dgs_image = np.clip(cur_2dgs_image * 255, 0, 255).astype(np.uint8)
        cur_image = np.concatenate([cur_image, cur_2dgs_image], axis=1)
        cv2.imwrite(cur_save_path, cur_image)
        print('loss image: {}'.format(cur_save_path))


if __name__ == '__main__':
    import os
    import cv2
    import json

    # test_whole_pipeline()
    test_local_pipeline()

