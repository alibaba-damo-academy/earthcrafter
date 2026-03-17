import os
import cv2
import numpy as np
import torch
import fvdb
from fvdb import JaggedTensor
from fvdb.nn import VDBTensor
from earthcrafter.modules import sparse as sp
from earthcrafter.modules.utils import sp_to_vdb
from earthcrafter.utils.image_utils import draw_semantics, CLASSES
import torch.nn.functional as F
from pytorch3d.structures import Pointclouds
from pytorch3d.renderer import (
    look_at_view_transform,
    PointsRasterizationSettings,
    PointsRenderer,
    PointsRasterizer,
    AlphaCompositor,
    PerspectiveCameras,
    DirectionalLights  # Import DirectionalLights
)
from pytorch3d.ops.points_normals import estimate_pointcloud_normals


def convert_to_torch3d_camera_objects(gs_c2w_tensor, render_size, focal, device='cpu'):
    """
    将nx4x4的c2w tensor转换为PyTorch3D相机对象列表

    Args:
        c2w_tensor: torch.Tensor, shape为(n,4,4)的c2w矩阵
        render_size: tuple, 渲染尺寸 (width, height)
        focal: float, 焦距
        device: str, 设备类型

    Returns:
        list: PyTorch3D相机对象列表
    """
    torch3d_pose_list = []
    n = gs_c2w_tensor.shape[0]

    # 确保输入tensor在正确的设备上
    gs_c2w_tensor = gs_c2w_tensor.to(device).to(torch.float32)

    for i in range(n):
        cur_gs_c2w = gs_c2w_tensor[i]

        cur_nerf_c2w = cur_gs_c2w.clone()
        cur_nerf_c2w[:3, 1:3] *= -1

        cur_torch3d_c2w = cur_nerf_c2w.clone()
        cur_torch3d_c2w[:3, 2] *= -1
        cur_torch3d_c2w[:3, 0] *= -1

        cur_torch3d_c2w_R = cur_torch3d_c2w[:3, :3]

        cur_torch3d_w2c = torch.inverse(cur_torch3d_c2w)
        cur_torch3d_w2c_T = cur_torch3d_w2c[:3, -1]

        cur_torch3d_c2w_R = cur_torch3d_c2w_R.unsqueeze(0)
        cur_torch3d_w2c_T = cur_torch3d_w2c_T.unsqueeze(0)

        cur_camera = PerspectiveCameras(
            focal_length=focal,
            principal_point=((render_size[0] / 2, render_size[1] / 2),),
            image_size=((render_size[1], render_size[0]),),
            R=cur_torch3d_c2w_R,
            T=cur_torch3d_w2c_T,
            in_ndc=False,
            device=device
        )
        torch3d_pose_list.append(cur_camera)

    return torch3d_pose_list


def render_images(cameras, point_cloud, image_size, radius=0.0027778):
    # Points renderer setup
    raster_settings = PointsRasterizationSettings(
        image_size=(image_size[1], image_size[0]),
        radius=radius, points_per_pixel=1)

    rasterizer = PointsRasterizer(cameras=cameras, raster_settings=raster_settings)
    # renderer = PointsRenderer(rasterizer=rasterizer, compositor=AlphaCompositor(background_color=(0, 0, 0)))

    # Rendering
    # rend_images = renderer(point_cloud, cameras=cameras)

    fragments = rasterizer(point_cloud, cameras=cameras)
    idxs = fragments.idx
    # zbuf = fragments.zbuf
    # nearest_dist = fragments.dists

    valid_mask = idxs > 0  # nhw1
    feats = point_cloud.features_list()[0]
    c = feats.shape[1]
    render_image = torch.zeros((idxs.shape[0], image_size[1], image_size[0], c)).to(feats)

    valid_points_idxs = idxs[valid_mask]  # k,
    render_image[valid_mask.squeeze(-1), :] = feats[valid_points_idxs, :]
    return render_image, valid_mask, idxs, fragments


def render_voxels(input_sp_tensor, voxel_len, input_extrinsics_gs_w2c, focal, render_size, device,
                  new_feat=None, normal_filter=True, write_visual=False, radius_scale=1.5, normalDroper=None, input_step=None):
    points = input_sp_tensor.coords[:, 1:] * voxel_len  # mx3

    extrinsics_gs_c2w = torch.inverse(input_extrinsics_gs_w2c)  # nx4x4

    pose_list = convert_to_torch3d_camera_objects(extrinsics_gs_c2w, render_size, focal, device=device)

    if new_feat is None:
        point_feat = torch.cat([input_sp_tensor.feats[:, :3], points], dim=1)
    else:
        point_feat = new_feat
    pc_obj = Pointclouds(points=[points], features=[point_feat]).to(device)

    # render_image, valid_mask, idxs, valid_points_idxs, fragments
    render_result, render_mask, render_idxs, _ = render_images(pose_list[0], pc_obj, render_size, radius=voxel_len*radius_scale)
    # nhw6, nhw1, nhw1, k

    batch_size = 1  # extrinsics_c2w.shape[0] only support batch == 1
    render_points = render_result[..., 3:]
    render_normal = render_result[..., :3]

    if normal_filter:
        cur_t = extrinsics_gs_c2w[:, :3, 3].reshape(batch_size, 1, 1, 3)  # nx1x1x3
        gb_viewdirs = F.normalize(cur_t - render_points, dim=-1)  # nhw3
        render_normal = F.normalize(render_normal, dim=-1)  # nhw3
        view_score = torch.sum(gb_viewdirs * render_normal, dim=-1, keepdim=True)  # nhw1
        valid_mask = view_score > 0
        # print(valid_mask.shape, cur_point_idxs.shape)
        valid_mask = torch.logical_and(valid_mask, render_mask)
        if normalDroper is not None:
            pose_t = extrinsics_gs_c2w[:, :3, 3]
            valid_mask, _ = normalDroper(pose_t, render_normal, valid_mask)
    else:
        valid_mask = render_mask
        view_score = valid_mask

    if write_visual:
        save_dir = './visual_renders/'
        os.makedirs(save_dir, exist_ok=True)
        render_visual_normal = (render_normal + 1) / 2
        view_visual_score = (view_score.repeat(1, 1, 1, 3) + 1) / 2
        visual_valid_mask = (valid_mask.repeat(1, 1, 1, 3) + 1) / 2

        for cur_sub_idx in range(batch_size):
            if input_step is not None:
                cur_save_path = os.path.join(save_dir, 'voxel_render_{}_{}.jpg'.format(input_step, str(render_normal.device)[-1]))
            else:
                cur_save_path = os.path.join(save_dir, 'voxel_render_{}.jpg'.format(render_normal.device))

            # cur_image = (sp_gt_image[cur_sub_idx] * 0.3 + 0.7 * render_image[cur_sub_idx]) #.detach().cpu().numpy()
            cur_image = torch.cat(
                [render_visual_normal[cur_sub_idx], view_visual_score[cur_sub_idx], visual_valid_mask[cur_sub_idx]],
                dim=1).detach().cpu().numpy()
            cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)[..., ::-1]
            cv2.imwrite(cur_save_path, cur_image)
            print('visual_renders: {}'.format(cur_save_path))

    return render_idxs, valid_mask, render_normal, view_score


def create_circular_camera_trajectory(n_views=20, radius=1.0, height=0.75):
    angles = torch.linspace(0, 2 * np.pi, n_views)
    x = radius * torch.cos(angles)
    z = radius * torch.sin(angles)
    y = torch.ones_like(angles) * height
    camera_positions = torch.stack([x, y, z], dim=1)
    R, T = look_at_view_transform(eye=camera_positions)
    # print(R[0], T[0])
    return R, T

def normalize_pointcloud(points):
    center = torch.mean(points, dim=0)
    points = points - center
    scale = torch.max(torch.abs(points))
    points = points / scale
    return points

def render_pointcloud(points, R, T, device, image_size=512, point_size=0.04, normal_knn_num=20):
    """
    Render point cloud from different viewpoints
    """
    # Create point cloud object
    point_cloud = Pointclouds(points=[points], features=[points])
    # normals = -estimate_pointcloud_normals(point_cloud, normal_knn_num, use_symeig_workaround=False)[0]
    # normals = (normals + 1) / 2

    colors_r = -normalize_pointcloud(points[:, 0:1])
    colors_g = normalize_pointcloud(points[:, 1:2])
    colors_b = normalize_pointcloud(points[:, 2:3])

    colors = torch.cat([colors_r, colors_g,colors_b], dim=-1)
    colors = (colors + 1.0) / 2

    point_cloud = Pointclouds(points=[points], features=[colors])

    # Initialize rasterization settings
    raster_settings = PointsRasterizationSettings(
        image_size=image_size,
        radius=point_size,
        points_per_pixel=1
    )

    images = []
    for r, t in zip(R, T):
        # Create cameras for this specific view
        cameras = PerspectiveCameras(
            R=r.unsqueeze(0),
            T=t.unsqueeze(0),
            device=device,
            focal_length=4.0
        )

        # Create rasterizer with the current camera
        rasterizer = PointsRasterizer(cameras=cameras, raster_settings=raster_settings,)

        fragments = rasterizer(point_cloud, cameras=cameras)
        idxs = fragments.idx

        valid_mask = idxs > 0  # nhw1
        feats = point_cloud.features_list()[0]
        c = feats.shape[1]
        image = torch.zeros((idxs.shape[0], image_size, image_size, c)).to(feats)

        valid_points_idxs = idxs[valid_mask]  # k,
        image[valid_mask.squeeze(-1), :] = feats[valid_points_idxs, :]

        # image = image[0].cpu().numpy()
        # cur_colors, cur_normals, cur_semantics_colors = np.split(image, 3, axis=-1)
        # cur_merge_image = np.concatenate([cur_colors, cur_normals, cur_semantics_colors], axis=1)
        images.append(image)

    return torch.cat(images, dim=0)


def visual_struct(input_struct_tensor, norm_center=0.5, normal_scale=255, image_size=512, n_views=1, radius=2.5, height=3.0):
    voxel_idxs = None

    if isinstance(input_struct_tensor, sp.SparseTensor):
        voxel_idxs = input_struct_tensor.coords[:, 1:]
    elif isinstance(input_struct_tensor, VDBTensor):
        voxel_idxs = input_struct_tensor.grid.ijk.jdata
    elif isinstance(input_struct_tensor, fvdb.GridBatch):
        voxel_idxs = input_struct_tensor.ijk.jdata
    else:
        voxel_idxs = input_struct_tensor

    device = voxel_idxs.device
    point_coords = voxel_idxs / normal_scale - norm_center
    point_coords = point_coords[:, [0, 2, 1]] #xyz->xzy

    # normals = get_pointcloud_normals(point_coords)
    # point_colors = (normals + 1) / 2.0 #correspond to RGB 0-1

    # Create camera trajectory
    # Increase n_views for smoother video
    R, T = create_circular_camera_trajectory(n_views=n_views, radius=radius, height=height)
    R, T = R.to(device).to(torch.float32), T.to(device).to(torch.float32)

    voxel_len = 1.0 / normal_scale
    if normal_scale < 48:
        point_size = voxel_len
    else:
        point_size = voxel_len * 1.5
    # Render point cloud
    #image shape:nhwc
    images = render_pointcloud(point_coords, R, T, device, image_size=image_size, point_size=point_size)
    return images


def vertical_render_vdb(input_vdb, device='cpu'):
    assert input_vdb.grid_count == 1, '[vertical_render_vdb]Only support grid number is 1, Input Grid num:{}'.format(input_vdb.grid_count)
    global_grid = input_vdb.grid

    cur_bidx = 0
    cur_xy_coords = global_grid.ijk.jdata[:, :2]
    cur_voxel_lens = global_grid.voxel_sizes[cur_bidx]
    cur_voxel_origins = global_grid.origins[cur_bidx]

    cur_min_coord_xy, cur_max_coord_xy = torch.min(cur_xy_coords, dim=0)[0], torch.max(cur_xy_coords, dim=0)[0]

    # cur_min_x = cur_voxel_lens[0] * cur_min_coord_xy[0] + cur_voxel_origins[0]
    # cur_max_x = cur_voxel_lens[0] * cur_max_coord_xy[0] + cur_voxel_origins[0]
    # cur_min_y = cur_voxel_lens[1] * cur_min_coord_xy[1] + cur_voxel_origins[1]
    # cur_max_y = cur_voxel_lens[1] * cur_max_coord_xy[1] + cur_voxel_origins[1]

    cur_x_voxel_len = cur_max_coord_xy[0] - cur_min_coord_xy[0] + 1
    cur_y_voxel_len = cur_max_coord_xy[1] - cur_min_coord_xy[1] + 1
    # print(cur_x_voxel_len.item(), cur_y_voxel_len.item(), (cur_x_voxel_len * cur_y_voxel_len).item())
    # voxel_num = x_voxel_len * y_voxel_len

    # xy_grids = generate_meshgrid(y_voxel_len, x_voxel_len, device)  # h,w,2, c0 is x, c1 is y
    cur_xy_points = cur_xy_coords.clone().to(torch.float32)
    cur_xy_points[..., 0] = cur_xy_points[..., 0] * cur_voxel_lens[0] + cur_voxel_origins[0]
    cur_xy_points[..., 1] = cur_xy_points[..., 1] * cur_voxel_lens[1] + cur_voxel_origins[1]

    cur_z_points = cur_xy_points[..., 0:1] * 0
    cur_target_points = torch.cat([cur_xy_points, cur_z_points], dim=-1)
    cur_ray_o = cur_target_points.clone()
    cur_ray_o[..., 2] = 500

    cur_ray_d = cur_target_points - cur_ray_o
    cur_ray_d = cur_ray_d / torch.norm(cur_ray_d, dim=-1, keepdim=True)
    # print(cur_ray_o.shape, cur_ray_d.shape)
    cur_ray_o, cur_ray_d = fvdb.JaggedTensor([cur_ray_o]), fvdb.JaggedTensor([cur_ray_d])
    cur_vox, cur_times = global_grid.voxels_along_rays(cur_ray_o, cur_ray_d, 1, 1e-1)
    # for i, visect in enumerate(cur_vox):
    #     print(f"There are {len(visect)} rays, valid rays:{visect.jdata.shape[0]} in the {i}th set of intersections")

    cur_render_voxels = cur_vox[cur_bidx].jdata
    cur_render_idx = global_grid.ijk_to_index(cur_render_voxels).jdata
    image_x = cur_render_voxels[:, 0] - cur_min_coord_xy[0]
    image_y = cur_render_voxels[:, 1] - cur_min_coord_xy[1]

    texture = input_vdb.data.jdata
    tex_image = torch.zeros((cur_y_voxel_len, cur_x_voxel_len, texture.shape[-1]), dtype=texture.dtype).to(device)
    tex_image[image_y, image_x, :] = texture[cur_render_idx, :]

    render_grids = torch.zeros((cur_y_voxel_len, cur_x_voxel_len, cur_render_voxels.shape[-1]), dtype=cur_render_voxels.dtype).to(device) - 1
    # render_idxs[image_y, image_x] = cur_render_idx.unsqueeze(-1)
    render_grids[image_y, image_x] = cur_render_voxels

    render_idxs = torch.zeros((cur_y_voxel_len, cur_x_voxel_len), dtype=cur_render_idx.dtype).to(device) - 1
    render_idxs[image_y, image_x] = cur_render_idx

    return render_grids, tex_image, cur_min_coord_xy, render_idxs


def merge_feats(input_sp_tensor, input_feats, input_valid_mask, input_valid_render_idxs, input_view_score):
    cur_valid_fluxfeats = input_feats[input_valid_mask]  # kx16
    cur_valid_score = input_view_score[input_valid_mask]

    voxel_num = input_sp_tensor.feats.shape[0]
    latents = torch.zeros((voxel_num, cur_valid_fluxfeats.shape[1]), dtype=torch.float32).to(cur_valid_fluxfeats.device)
    weights = torch.zeros((voxel_num, 1), dtype=torch.float32).to(cur_valid_fluxfeats.device)

    cur_valid_fluxfeats = cur_valid_fluxfeats * cur_valid_score
    cur_valid_fluxfeats = cur_valid_fluxfeats.to(torch.float32)
    cur_valid_score = cur_valid_score.to(torch.float32)

    latents.index_add_(0, input_valid_render_idxs, cur_valid_fluxfeats)
    weights.index_add_(0, input_valid_render_idxs, cur_valid_score)
    latents = latents / (weights + 1e-6)

    # cur_unique_render_idxs, cur_inverse_idxs = torch.unique(cur_valid_src_voxel_idxs, return_inverse=True)
    # _, cur_unique_idxs = unique(cur_valid_src_voxel_idxs)
    # cur_valid_voxel_idxs = cur_valid_src_voxel_idxs[cur_unique_idxs]

    cur_valid_voxel_idxs = torch.unique(input_valid_render_idxs)
    cur_valid_fluxfeat = latents[cur_valid_voxel_idxs].to(input_feats.dtype)
    cur_valid_grids = input_sp_tensor.coords[cur_valid_voxel_idxs, :].to(torch.int32)  # k,4
    return cur_valid_fluxfeat, cur_valid_grids, cur_valid_voxel_idxs


def get_empty_conditions(input_sp_tensor, cond_channels, fetch_num=1, uncond_value=1.0, is_inference=False):

    sp_num = input_sp_tensor.feats.shape[0]
    if not is_inference:
        fetch_num = torch.randint(fetch_num // 2, int(fetch_num * 1.5), (1, ))[0]
        if sp_num < fetch_num:
            fetch_num = sp_num

        margin_len = sp_num - fetch_num + 1
        start_index = torch.randint(0, margin_len, (1,))[0]
        uncond_voxel_idxs = torch.arange(fetch_num).long().to(input_sp_tensor.feats.device) + start_index
    else:
        if sp_num < fetch_num:
            fetch_num = sp_num

        margin_len = sp_num - fetch_num
        start_index = margin_len // 2
        uncond_voxel_idxs = torch.arange(fetch_num).long().to(input_sp_tensor.feats.device) + start_index

    # if is_random:
    #     uncond_voxel_idxs = torch.randint(0, input_sp_tensor.feats.shape[0], (fetch_num,))
    # else:
    #     uncond_voxel_idxs = torch.arange(fetch_num).long().to(input_sp_tensor.feats.device)

    uncond_grids = input_sp_tensor.coords[uncond_voxel_idxs, :].to(torch.int32)  # k,4
    uncond_fluxfeat = torch.zeros((fetch_num, cond_channels)).to(input_sp_tensor.feats) + uncond_value
    return uncond_grids, uncond_fluxfeat, uncond_voxel_idxs


def generate_meshgrid(h, w, device):
    # Create a 1D tensor for rows and columns
    y = torch.arange(h)  # Row indices, torch.tensor([4, 5, 6])
    x = torch.arange(w)  # Column indices, torch.tensor([1, 2, 3])

    # Generate meshgrid
    grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')
    grid_x = grid_x.to(device)
    grid_y = grid_y.to(device)

    # Optionally, you can stack grids to get a 3D representation
    mesh_grid = torch.stack((grid_x, grid_y), dim=-1)  # Shape: (h, w, 2), c0 is x, c1 is y
    return mesh_grid


def get_empty_struct_conditions(input_src_resolution, device='cuda', flatten=True):

    #=semantic_channel
    # uncond_feats = torch.zeros((input_src_resolution*input_src_resolution, cond_channels), dtype=weight_type).to(device) + uncond_value

    xy_grid = generate_meshgrid(input_src_resolution, input_src_resolution, device)
    b_grid = xy_grid[..., :1].clone() * 0
    z_grid = xy_grid[..., :1].clone() * 0 + input_src_resolution // 2
    bxyz_grid = torch.cat([b_grid, xy_grid, z_grid], dim=-1)

    if flatten:
        uncond_coords = bxyz_grid.flatten(0, 1)
    else:
        uncond_coords = bxyz_grid
    return uncond_coords.to(torch.int32)


def get_semantic_feats(input_semantics, input_semantic_num, data_type=torch.float16):
    valid_voxel_semantics = F.one_hot(input_semantics.squeeze(-1).long(), num_classes=input_semantic_num + 1)
    valid_voxel_semantics = valid_voxel_semantics[..., 1:]  # semantic_label==0 is ignored
    return valid_voxel_semantics.to(data_type)


def get_aligned_condtion_feats(texflow_pipe, input_sp_tensor, input_gt_image, extrinsics_w2c, sp_intrinsics,
                               render_down_scale, input_voxel_len, render_shape, input_step, feat_channels,
                               accelerator, uncond_fetch_num=10000, uncond_value=1.0, radius_scale=1.5,
                               watermark_mask_fn=None, is_inference=False, normalDroper=None):
    if hasattr(texflow_pipe, 'module'):
        cur_flux_feat = texflow_pipe.module.get_flux_latents(input_gt_image, render_shape)  # nhwc
    else:
        cur_flux_feat = texflow_pipe.get_flux_latents(input_gt_image, render_shape)  # nhwc

    render_size = (render_shape[1], render_shape[0])
    with torch.no_grad():
        cur_focal = sp_intrinsics[0, 0, 0] / render_down_scale
        cur_render_idxs, cur_valid_mask, cur_render_normal, cur_view_score = render_voxels(input_sp_tensor,
                                                                                           input_voxel_len,
                                                                                           extrinsics_w2c,
                                                                                           cur_focal, render_size,
                                                                                           radius_scale=radius_scale,
                                                                                           device=accelerator.device,
                                                                                           input_step=input_step,
                                                                                           normalDroper=normalDroper)
        # nhw1, nhw1, nhw3

        # print('RenderShapes:', cur_render_idxs.shape, cur_valid_mask.shape, cur_render_normal.shape)
        if watermark_mask_fn is not None:
            watermask_rect = watermark_mask_fn(cur_valid_mask.shape[1:3])
            cur_valid_mask[:, watermask_rect[1]:watermask_rect[3], watermask_rect[0]:watermask_rect[2]] = False

    # print('ValidCount:{}   InvalidMask:{}'.format(torch.sum(render_result['alphas']), torch.sum(render_invalid_mask)))
    # print(sp_gt_image.shape, cur_valid_mask.shape, cur_render_normal.shape)
    # save_dir = './visual_texflow/'
    # os.makedirs(save_dir, exist_ok=True)
    # if input_step % 50 == 0 and accelerator.is_main_process:
    #     render_valid_mask = cur_valid_mask.repeat(1, 1, 1, 3) * 1.0
    #     cur_render_normal = (cur_render_normal + 1.0) / 2
    #     cur_sub_idx = 0
    #     cur_save_path = os.path.join(save_dir, '{}_render_{}.jpg'.format(args.train_params.visual_key, input_step))
    #     # cur_image = (sp_gt_image[cur_sub_idx] * 0.3 + 0.7 * render_image[cur_sub_idx]) #.detach().cpu().numpy()
    #     sp_gt_image = torch.nn.functional.interpolate(input_gt_image.permute(0, 3, 1, 2), render_shape,
    #                                                   mode='bilinear')
    #     sp_gt_image = sp_gt_image.permute(0, 2, 3, 1)
    #
    #     cur_image = torch.cat([sp_gt_image[cur_sub_idx], render_valid_mask[cur_sub_idx],
    #                            cur_render_normal[cur_sub_idx]], dim=1).detach().cpu().numpy()
    #     cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)[..., ::-1]
    #     cv2.imwrite(cur_save_path, cur_image)
    #     print('Tex flow cond image: {}'.format(cur_save_path))

    cur_valid_mask = cur_valid_mask.squeeze(-1)  # nhw
    cur_valid_src_voxel_idxs = cur_render_idxs[cur_valid_mask].squeeze()  # k,

    if cur_valid_src_voxel_idxs.ndim > 0 and cur_valid_src_voxel_idxs.shape[0] > 0:
        cur_view_score = cur_view_score * 0 + 1 #do not use view_score to merge feat, all tensor are equals
        cur_valid_fluxfeat, cur_valid_grids, cur_valid_voxel_idxs = merge_feats(input_sp_tensor, cur_flux_feat,
                                                                                cur_valid_mask,
                                                                                cur_valid_src_voxel_idxs,
                                                                                cur_view_score)  # k,4
        if cur_valid_src_voxel_idxs.ndim == 0 or cur_valid_grids.shape[0] == 0:
            cur_valid_grids, cur_valid_fluxfeat, cur_valid_voxel_idxs = get_empty_conditions(input_sp_tensor,
                                                                                             feat_channels,
                                                                                             uncond_fetch_num,
                                                                                             uncond_value=uncond_value,
                                                                                             is_inference=is_inference)
    else:
        cur_valid_grids, cur_valid_fluxfeat, cur_valid_voxel_idxs = get_empty_conditions(input_sp_tensor,
                                                                                         feat_channels,
                                                                                         uncond_fetch_num,
                                                                                         uncond_value=uncond_value,
                                                                                         is_inference=is_inference)
    return cur_valid_grids, cur_valid_fluxfeat, cur_valid_voxel_idxs  # nx4, nxc, nx1


def get_aligned_downview_semantics(texflow_pipe, input_sp_tensor, input_semantics, voxel_len, sp_intrinsics,
                                   semantic_num=None, semantic_colors=None, render_size=(512, 512),
                                   device='cuda', downview_map=None, write_visual=False):

    assert input_sp_tensor.shape[0] == 1, 'Batch size must be 1, Cur batch size:{}'.format(input_sp_tensor.shape[0])
    if downview_map is None:
        semantic_sp_tensor = input_sp_tensor.replace(feats=input_semantics.reshape(-1, 1))
    else:
        semantic_sp_tensor = input_sp_tensor.replace(feats=(input_sp_tensor.feats[:, :1] * 0).to(torch.int32))
    vdb_data, mapping_list = sp_to_vdb(semantic_sp_tensor, voxel_len=1, only_grid=False, voxel_origin=0, return_mapping=True)

    vdb_grids, render_image, min_xy_coords, vdb_render_idxs = vertical_render_vdb(vdb_data, device=device)
    #render_idxs, render_image: hw1, hwc
    h, w, c = render_image.shape
    if downview_map is not None:
        print('[get_aligned_downview_semantics] using input semantics')
        render_image = downview_map[min_xy_coords[1]:min_xy_coords[1] + h, min_xy_coords[0]:min_xy_coords[0] + w]

    # global_bxyz_grids = get_empty_struct_conditions(input_src_resolution=render_size[0], device=device, flatten=False)
    # global_semantics = torch.zeros((render_size[1], render_size[0], c), dtype=render_image.dtype).to(device)
    # global_semantics[min_xy_coords[1]:min_xy_coords[1] + h,
    #                  min_xy_coords[0]:min_xy_coords[0] + w, :] = render_image
    #
    # coords = input_sp_tensor.coords[:, 1:]
    # points = coords * voxel_len  # mx3
    # focal = sp_intrinsics[0, 0, 0]  # / (render_size[0] / 1280)
    #
    # xy = points[:, :2]
    # min_values = torch.min(xy, dim=0)[0]
    # max_values = torch.max(xy, dim=0)[0]
    # center = (max_values + min_values) / 2
    #
    # extrinsics_c2w = torch.eye(4)
    # extrinsics_c2w[:3, :] = torch.tensor([[1.0, 0.0, 0.0, 0.0],
    #                                       [0.0, -1.0, 0.0, 0.0],
    #                                       [0.0, 0.0, -1.0, 5.0]],
    #                                      dtype=torch.float32).to(device)
    # extrinsics_c2w[0, 3] = center[0]
    # extrinsics_c2w[1, 3] = center[1]
    # extrinsics_c2w = extrinsics_c2w.unsqueeze(0)
    #
    # pose_list = convert_to_torch3d_camera_objects(extrinsics_c2w, render_size, focal, device=device)
    #
    # pc_obj = Pointclouds(points=[points], features=[input_semantics]).to(device)
    # render_image, valid_mask, idxs, valid_points_idxs, fragments
    # render_result, render_mask, render_idxs, _ = render_images(pose_list[0], pc_obj, render_size, radius=voxel_len*2.0)
    # nhw6, nhw1, nhw1, k
    # print(semantic_colors.shape, render_result.shape)

    render_image = render_image.squeeze(-1).long()
    semantic_rgb = semantic_colors[render_image, :]
    if hasattr(texflow_pipe, 'module'):
        semantic_flux_feat = texflow_pipe.module.get_flux_latents(semantic_rgb.unsqueeze(0), (h, w))  # nhwc
    else:
        semantic_flux_feat = texflow_pipe.get_flux_latents(semantic_rgb.unsqueeze(0), (h, w))  # nhwc    # print(semantic_flux_feat.shape, render_image.shape)
    semantic_flux_feat = semantic_flux_feat[0]

    batch_size = 1  # extrinsics_c2w.shape[0] only support batch == 1
    valid_mask = vdb_render_idxs > -1 #hw1
    vdb_valid_voxel_idxs = vdb_render_idxs[valid_mask].squeeze()  # k,

    sp_to_vdb_mapping_idx = mapping_list[0]
    vdb_to_sp_mapping_idx = torch.argsort(sp_to_vdb_mapping_idx)
    # print('Mapping Sort:{}'.format(sp_to_vdb_mapping_idx[vdb_to_sp_mapping_idx][:10]))

    sp_valid_voxel_idxs = vdb_to_sp_mapping_idx[vdb_valid_voxel_idxs]

    # print(torch.unique(render_semantics), '\ninput_semantics:', torch.unique(input_semantics))
    if write_visual:
        save_dir = './visual_vdb_semantic_renders/'
        os.makedirs(save_dir, exist_ok=True)
        visual_valid_mask = (valid_mask.unsqueeze(-1).repeat(1, 1, 3).to(torch.float32) + 1) / 2
        # print(semantic_rgb.shape, visual_valid_mask.shape)

        cur_save_path = os.path.join(save_dir, 'voxel_semantic_render_{}.jpg'.format(str(input_sp_tensor.feats.device)))
        # cur_image = (sp_gt_image[cur_sub_idx] * 0.3 + 0.7 * render_image[cur_sub_idx]) #.detach().cpu().numpy()
        cur_image = torch.cat([semantic_rgb, visual_valid_mask], dim=1).detach().cpu().numpy()
        cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)[..., ::-1]
        cv2.imwrite(cur_save_path, cur_image)
        print('visual_semantic_renders: {}'.format(cur_save_path))

    view_score = semantic_flux_feat[..., 0:1] * 0 + 1
    valid_fluxfeat, valid_grids, valid_voxel_idxs = merge_feats(semantic_sp_tensor, semantic_flux_feat, valid_mask,
                                                                sp_valid_voxel_idxs, view_score)  # k,4
    # valid_voxel_idxs = render_idxs[valid_mask]  # k,
    # valid_voxel_semantics = input_semantics[valid_voxel_idxs, 0]
    # valid_voxel_coords = input_sp_tensor.coords[valid_voxel_idxs, :]

    # valid_voxel_semantics = F.one_hot(valid_voxel_semantics.long(), num_classes=semantic_num + 1)
    # valid_voxel_semantics = valid_voxel_semantics[:, 1:] * semantic_value_scale  # semantic_label==0 is ignored
    return valid_grids, valid_fluxfeat, valid_voxel_idxs, semantic_rgb.unsqueeze(0)


def visual_condition_merge(input_sp_tensor_list, input_cond_tensor, voxel_len, global_step, gt_images,
                           extrinsics_w2c, sp_intrinsics, render_down_scale, render_shape,
                           input_cond_voxel_idxs, acclerator):
    render_size = (render_shape[1], render_shape[0])
    focal = sp_intrinsics[0, 0, 0, 0] / render_down_scale

    for cur_bidx in range(len(input_cond_voxel_idxs)):

        cur_src_tensor = input_sp_tensor_list[cur_bidx]
        src_feat = cur_src_tensor.feats.clone() + 1
        # src_feat[:, :3] = torch.Tensor([1, 0, 0]).reshape(1, 3).to(src_feat)
        cur_src_tensor = cur_src_tensor.replace(src_feat)

        render_idxs, valid_mask, render_src, view_score = render_voxels(cur_src_tensor, voxel_len,
                                                                        extrinsics_w2c[cur_bidx],
                                                                        focal, render_size, acclerator.device,
                                                                        new_feat=None, write_visual=False)

        cur_cond_slice = input_cond_tensor.layout[cur_bidx]
        cur_cond_feats = input_cond_tensor.feats[cur_cond_slice] + 1
        cur_cond_coords = input_cond_tensor.coords[cur_cond_slice]
        cur_cond_coords[:, 0] = 0
        cur_cond_sp_tensor = sp.SparseTensor(feats=cur_cond_feats, coords=cur_cond_coords)
        cond_render_idxs, cond_valid_mask, render_cond, cond_view_score = render_voxels(cur_cond_sp_tensor,
                                                                                        voxel_len,
                                                                                        extrinsics_w2c[cur_bidx],
                                                                                        focal, render_size,
                                                                                        acclerator.device,
                                                                                        new_feat=None,
                                                                                        write_visual=False)

        merge_feat = cur_src_tensor.feats.clone()
        corr_src_idxs = input_cond_voxel_idxs[cur_bidx]
        merge_feat[corr_src_idxs, :3] = input_cond_tensor.feats[cur_cond_slice, :3]
        merge_sp_tensor = cur_src_tensor.replace(merge_feat)
        merge_render_idxs, merge_valid_mask, render_merge, merge_view_score = render_voxels(merge_sp_tensor,
                                                                                            voxel_len,
                                                                                            extrinsics_w2c[cur_bidx],
                                                                                            focal, render_size,
                                                                                            acclerator.device,
                                                                                            new_feat=None,
                                                                                            write_visual=False)

        if acclerator.is_main_process:
            cur_gt_image = gt_images[cur_bidx, 0:1].permute(0, 3, 1, 2)
            cur_gt_image = F.interpolate(cur_gt_image, render_shape)[0].permute(1, 2, 0)

            save_dir = './visual_cond_merges/'
            os.makedirs(save_dir, exist_ok=True)
            cur_save_path = os.path.join(save_dir, 'cond_render_{}_{}.jpg'.format(global_step, cur_bidx))
            # cur_image = (sp_gt_image[cur_sub_idx] * 0.3 + 0.7 * render_image[cur_sub_idx]) #.detach().cpu().numpy()
            cur_image = torch.cat([cur_gt_image, render_src[0] / 2, render_cond[0] / 2, render_merge[0] / 2],
                                  dim=1).detach().cpu().numpy()
            cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)[..., ::-1]
            cv2.imwrite(cur_save_path, cur_image)
            print('visual_cond_renders: {}'.format(cur_save_path))


def get_conditions(args, texflow_pipe, input_sp_tensor, extrinsics_w2c, sp_intrinsics,
                   is_inference=False, inference_cond_key=None,
                   render_down_scale=None, input_voxel_len=None, render_shape=None,
                   input_step=None, accelerator=None, input_gt_image=None, semantic_colors=None,
                   input_semantics=None, input_downview_map=None, watermark_mask_fn=None, radius_scale=1.5, normalDroper=None):
    data_type = input_sp_tensor.feats.dtype
    cond_image = None
    if hasattr(args, 'flow_network'):
        total_cond_channels = args.flow_network.cond_in_channels
        uncond_fetch_num = args.flow_param.uncond_fetch_num
    else:
        total_cond_channels = args.texflow_network.cond_in_channels
        uncond_fetch_num = args.flow_param.uncond_fetch_num
        
    if not is_inference:
        random_value = torch.rand(1)
        if random_value < args.flow_param.cond_probs[0]:  # empty cond
            valid_grids, total_feats, valid_voxel_idxs = get_empty_conditions(input_sp_tensor, total_cond_channels,
                                                                              uncond_fetch_num,
                                                                              uncond_value=args.flow_param.uncond_value,
                                                                              is_inference=is_inference)
        elif random_value < args.flow_param.cond_probs[1]:  # image cond
            valid_grids, valid_fluxfeat, valid_voxel_idxs = get_aligned_condtion_feats(texflow_pipe,
                                                                                       input_sp_tensor,
                                                                                       feat_channels=args.flow_param.image_feat_channels,
                                                                                       input_gt_image=input_gt_image,
                                                                                       extrinsics_w2c=extrinsics_w2c,
                                                                                       sp_intrinsics=sp_intrinsics,
                                                                                       render_down_scale=render_down_scale,
                                                                                       input_voxel_len=input_voxel_len,
                                                                                       render_shape=render_shape,
                                                                                       input_step=input_step,
                                                                                       radius_scale=radius_scale,
                                                                                       accelerator=accelerator,
                                                                                       uncond_fetch_num=uncond_fetch_num,
                                                                                       uncond_value=args.flow_param.uncond_value,
                                                                                       watermark_mask_fn=watermark_mask_fn,
                                                                                       is_inference=is_inference,
                                                                                       normalDroper=normalDroper)
            total_feats = valid_fluxfeat.to(data_type)
        else:  # semantic cond
            valid_grids, valid_semantics, valid_voxel_idxs, cond_image = get_aligned_downview_semantics(texflow_pipe,
                                                                                                        input_sp_tensor,
                                                                                                        input_semantics=input_semantics,
                                                                                                        voxel_len=input_voxel_len,
                                                                                                        sp_intrinsics=sp_intrinsics,
                                                                                                        semantic_num=args.flow_param.semantic_num,
                                                                                                        semantic_colors=semantic_colors,
                                                                                                        device=accelerator.device)
            total_feats = valid_semantics

        if args.flow_param.cond_drop_rate > 0 and valid_grids.shape[0] > 0:
            drop_rate = np.random.rand() * args.flow_param.cond_drop_rate
            voxel_num = valid_grids.shape[0]
            drop_num = int(drop_rate * voxel_num)
            left_len = voxel_num - drop_num
            cut_idx = torch.randint(0, 1 + drop_num, (1,)).item()

            valid_grids = valid_grids[cut_idx:cut_idx + left_len, ]
            total_feats = total_feats[cut_idx:cut_idx + left_len, ]
            valid_voxel_idxs = valid_voxel_idxs[cut_idx:cut_idx + left_len, ]

        return valid_grids, total_feats, valid_voxel_idxs, cond_image
    else:
        if inference_cond_key == 'image':
            valid_grids, valid_fluxfeat, valid_voxel_idxs = get_aligned_condtion_feats(texflow_pipe,
                                                                                       input_sp_tensor,
                                                                                       feat_channels=args.flow_param.image_feat_channels,
                                                                                       input_gt_image=input_gt_image,
                                                                                       extrinsics_w2c=extrinsics_w2c,
                                                                                       sp_intrinsics=sp_intrinsics,
                                                                                       render_down_scale=render_down_scale,
                                                                                       input_voxel_len=input_voxel_len,
                                                                                       render_shape=render_shape,
                                                                                       input_step=input_step,
                                                                                       accelerator=accelerator,
                                                                                       uncond_fetch_num=uncond_fetch_num,
                                                                                       uncond_value=args.flow_param.uncond_value,
                                                                                       watermark_mask_fn=watermark_mask_fn,
                                                                                       is_inference=is_inference)
            total_feats = valid_fluxfeat
        elif inference_cond_key == 'semantic':
            valid_grids, valid_semantics, valid_voxel_idxs, cond_image = get_aligned_downview_semantics(texflow_pipe, input_sp_tensor,
                                                                                                        input_semantics=input_semantics,
                                                                                                        voxel_len=input_voxel_len,
                                                                                                        sp_intrinsics=sp_intrinsics,
                                                                                                        downview_map=input_downview_map,
                                                                                                        semantic_num=args.flow_param.semantic_num,
                                                                                                        semantic_colors=semantic_colors,
                                                                                                        device=accelerator.device)
            total_feats = valid_semantics
        else:
            valid_grids, total_feats, valid_voxel_idxs = get_empty_conditions(input_sp_tensor, total_cond_channels,
                                                                              uncond_fetch_num,
                                                                              uncond_value=args.flow_param.uncond_value,
                                                                              is_inference=is_inference)

        return valid_grids, total_feats, valid_voxel_idxs, cond_image


def get_aligned_struct_condtion_feats(input_sp_tensor, input_semantics, input_src_resolution, extrinsics_w2c, sp_intrinsics,
                                      render_down_scale, input_voxel_len, render_shape, input_step, accelerator,
                                      watermark_mask_fn=None, normal_filter=False, radius_scale=1.5, normalDroper=None):

    device = input_sp_tensor.feats.device
    render_size = (render_shape[1], render_shape[0])
    with torch.no_grad():
        cur_focal = sp_intrinsics[0, 0, 0] / render_down_scale
        cur_render_idxs, cur_valid_mask, cur_render_normal, cur_view_score = render_voxels(input_sp_tensor,
                                                                                           input_voxel_len,
                                                                                           extrinsics_w2c,
                                                                                           cur_focal, render_size,
                                                                                           device=accelerator.device,
                                                                                           normal_filter=normal_filter,
                                                                                           radius_scale=radius_scale,
                                                                                           input_step=input_step,
                                                                                           normalDroper=normalDroper)
        # print('RenderShapes:', cur_render_idxs.shape, cur_valid_mask.shape, cur_render_normal.shape)
        if watermark_mask_fn is not None:
            watermask_rect = watermark_mask_fn(cur_valid_mask.shape[1:3])
            cur_valid_mask[:, watermask_rect[1]:watermask_rect[3], watermask_rect[0]:watermask_rect[2]] = False

    cur_valid_mask = cur_valid_mask.squeeze(-1)  # nhw
    cur_valid_src_voxel_idxs = cur_render_idxs[cur_valid_mask].squeeze()  # k,

    if cur_valid_src_voxel_idxs.ndim > 0 and cur_valid_src_voxel_idxs.shape[0] > 0:
        cur_valid_grids = input_sp_tensor.coords[cur_valid_src_voxel_idxs, :].to(torch.int32)  # k,4
        cur_valid_feats = input_semantics[cur_valid_src_voxel_idxs, :]
        cond_type = 'image-cond'
    else:
        cur_valid_grids = get_empty_struct_conditions(input_src_resolution, device=device)
        cur_valid_feats = torch.zeros((cur_valid_grids.shape[0], 1), dtype=torch.long).to(cur_valid_grids)
        cond_type = 'un-cond'

    return cur_valid_grids, cur_valid_feats, cond_type  # nx4, nxc


def get_aligned_struct_downview_semantics(input_sp_tensor, input_src_resolution,
                                          device='cuda', write_visual=False):

    vdb_data = sp_to_vdb(input_sp_tensor, voxel_len=1, only_grid=False, voxel_origin=0)

    render_grids, render_image, min_xy_coords, _ = vertical_render_vdb(vdb_data, device=device)
    #h,wxc
    h, w, c = render_image.shape

    global_bxyz_grids = get_empty_struct_conditions(input_src_resolution=input_src_resolution, device=device, flatten=False)

    # check alignment of xy coords
    # set z to global_xyz
    # z_render_coords = render_grids[:, :, 2]
    # z_render_coords[z_render_coords < 0] = 0
    # global_bxyz_grids[min_xy_coords[1]:min_xy_coords[1] + h, min_xy_coords[0]:min_xy_coords[0] + w, 3] = z_render_coords
    # if str(input_sp_tensor.feats.device) == 'cuda:0':
    #     print(render_grids[:5, :5, 0])
    #     print(global_bxyz_grids[:5, :5, 1])
    #     print(render_image[:5, :5, 0])

    global_semantics = torch.zeros((input_src_resolution, input_src_resolution, c), dtype=render_image.dtype).to(device)
    global_semantics[min_xy_coords[1]:min_xy_coords[1] + h,
                     min_xy_coords[0]:min_xy_coords[0] + w, :] = render_image
    # print(torch.unique(render_semantics), '\ninput_semantics:', torch.unique(input_semantics))
    if write_visual:
        render_semantics = global_semantics
        save_dir = './visual_voxel_semantic_renders/'
        os.makedirs(save_dir, exist_ok=True)

        for cur_sub_idx in range(1):
            cur_save_path = os.path.join(save_dir, 'voxel_semantic_render_{}_{}.jpg'.format('sub_iters',
                                                                                            str(input_sp_tensor.feats.device)))
            # cur_image = (sp_gt_image[cur_sub_idx] * 0.3 + 0.7 * render_image[cur_sub_idx]) #.detach().cpu().numpy()
            cur_image = draw_semantics(render_semantics)
            cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)[..., ::-1]
            cv2.imwrite(cur_save_path, cur_image)
            print('visual_voxel_semantic_renders: {}'.format(cur_save_path))

    return global_bxyz_grids.flatten(0, 1), global_semantics.flatten(0, 1)


def get_struct_conditions(args, input_sp_tensor, extrinsics_w2c, sp_intrinsics,
                          is_inference=False, inference_cond_key=None,
                          render_down_scale=None, input_voxel_len=None, render_shape=None,
                          input_step=None, accelerator=None, normal_filter=True,
                          input_semantics=None, watermark_mask_fn=None, radius_scale=1.5, normalDroper=None):
    device = input_sp_tensor.feats.device
    semantic_num = args.flow_param.semantic_num
    train_resolution = args.train_resolution
    if not is_inference:
        random_value = torch.rand(1)
        if random_value < args.flow_param.cond_probs[0]:  # empty cond
            valid_grids = get_empty_struct_conditions(train_resolution, device=device) #ground xyz
            valid_semantics = torch.zeros((valid_grids.shape[0], 1), dtype=torch.long).to(valid_grids)
            cond_type = 'un-cond'
        elif random_value < args.flow_param.cond_probs[1]:  # image cond
            valid_grids, valid_semantics, cond_type = get_aligned_struct_condtion_feats(input_sp_tensor, input_semantics,
                                                                                        input_src_resolution=train_resolution,
                                                                                        extrinsics_w2c=extrinsics_w2c,
                                                                                        sp_intrinsics=sp_intrinsics,
                                                                                        render_down_scale=render_down_scale,
                                                                                        input_voxel_len=input_voxel_len,
                                                                                        render_shape=render_shape,
                                                                                        input_step=input_step,
                                                                                        accelerator=accelerator,
                                                                                        watermark_mask_fn=watermark_mask_fn,
                                                                                        radius_scale=radius_scale,
                                                                                        normal_filter=normal_filter,
                                                                                        normalDroper=normalDroper)
        else:  # semantic cond
            semantic_sp_tensor = input_sp_tensor.replace(feats=input_semantics)
            valid_grids, valid_semantics = get_aligned_struct_downview_semantics(semantic_sp_tensor,
                                                                                 train_resolution,
                                                                                 device=accelerator.device)
            cond_type = 'semantic-cond'

        if normalDroper is None and args.flow_param.cond_drop_rate > 0 and cond_type == 'image-cond':
            drop_rate = np.random.rand() * args.flow_param.cond_drop_rate
            voxel_num = valid_grids.shape[0]
            drop_num = int(drop_rate * voxel_num)
            left_len = voxel_num - drop_num
            cut_idx = torch.randint(0, 1 + drop_num, (1,)).item()

            valid_grids = valid_grids[cut_idx:cut_idx + left_len, ]
            valid_semantics = valid_semantics[cut_idx:cut_idx + left_len, ]

        valid_voxel_semantics = get_semantic_feats(valid_semantics, semantic_num)  # semantic_label==0 is ignored

        if cond_type == 'image-cond':  # voxel + semantic pair cond
            if torch.rand(1) > 0.3:  # random remove semantic pair cond
                valid_voxel_semantics = valid_voxel_semantics * 0

        # print('cond_type:', cond_type, 'valid_voxel_semantics:', valid_semantics.shape)
        return valid_grids.to(torch.int32), valid_voxel_semantics, cond_type
    else:
        if inference_cond_key == 'image':
            valid_grids, valid_semantics, cond_type = get_aligned_struct_condtion_feats(input_sp_tensor, input_semantics,
                                                                                        input_src_resolution=train_resolution,
                                                                                        extrinsics_w2c=extrinsics_w2c,
                                                                                        sp_intrinsics=sp_intrinsics,
                                                                                        render_down_scale=render_down_scale,
                                                                                        input_voxel_len=input_voxel_len,
                                                                                        render_shape=render_shape,
                                                                                        input_step=input_step,
                                                                                        accelerator=accelerator,
                                                                                        watermark_mask_fn=watermark_mask_fn,
                                                                                        normal_filter=normal_filter)
        else:
            semantic_sp_tensor = input_sp_tensor.replace(feats=input_semantics)
            valid_grids, valid_semantics = get_aligned_struct_downview_semantics(semantic_sp_tensor,
                                                                                 train_resolution,
                                                                                 device=accelerator.device)
            cond_type = 'semantic-cond'

        # valid_voxel_semantics = get_semantic_feats(valid_semantics, semantic_num)  # semantic_label==0 is ignored
        return valid_grids.to(torch.int32), valid_semantics, cond_type


def get_aligned_condtion_feats_wo_uncond(texflow_pipe, input_sp_tensor, input_gt_image, extrinsics_w2c, sp_intrinsics,
                                         render_down_scale, input_voxel_len, render_shape, input_step, feat_channels,
                                         accelerator, uncond_fetch_num=10000, uncond_value=1.0, radius_scale=1.5,
                                         watermark_mask_fn=None, is_inference=False, normalDroper=None):
    if hasattr(texflow_pipe, 'module'):
        cur_flux_feat = texflow_pipe.module.get_flux_latents(input_gt_image, render_shape)  # nhwc
    else:
        cur_flux_feat = texflow_pipe.get_flux_latents(input_gt_image, render_shape)  # nhwc

    render_size = (render_shape[1], render_shape[0])
    with torch.no_grad():
        cur_focal = sp_intrinsics[0, 0, 0] / render_down_scale
        cur_render_idxs, cur_valid_mask, cur_render_normal, cur_view_score = render_voxels(input_sp_tensor,
                                                                                           input_voxel_len,
                                                                                           extrinsics_w2c,
                                                                                           cur_focal, render_size,
                                                                                           radius_scale=radius_scale,
                                                                                           device=accelerator.device,
                                                                                           input_step=input_step,
                                                                                           normalDroper=normalDroper)
        # nhw1, nhw1, nhw3

        # print('RenderShapes:', cur_render_idxs.shape, cur_valid_mask.shape, cur_render_normal.shape)
        if watermark_mask_fn is not None:
            watermask_rect = watermark_mask_fn(cur_valid_mask.shape[1:3])
            cur_valid_mask[:, watermask_rect[1]:watermask_rect[3], watermask_rect[0]:watermask_rect[2]] = False

    # print('ValidCount:{}   InvalidMask:{}'.format(torch.sum(render_result['alphas']), torch.sum(render_invalid_mask)))
    # print(sp_gt_image.shape, cur_valid_mask.shape, cur_render_normal.shape)
    # save_dir = './visual_texflow/'
    # os.makedirs(save_dir, exist_ok=True)
    # if input_step % 50 == 0 and accelerator.is_main_process:
    #     render_valid_mask = cur_valid_mask.repeat(1, 1, 1, 3) * 1.0
    #     cur_render_normal = (cur_render_normal + 1.0) / 2
    #     cur_sub_idx = 0
    #     cur_save_path = os.path.join(save_dir, '{}_render_{}.jpg'.format(args.train_params.visual_key, input_step))
    #     # cur_image = (sp_gt_image[cur_sub_idx] * 0.3 + 0.7 * render_image[cur_sub_idx]) #.detach().cpu().numpy()
    #     sp_gt_image = torch.nn.functional.interpolate(input_gt_image.permute(0, 3, 1, 2), render_shape,
    #                                                   mode='bilinear')
    #     sp_gt_image = sp_gt_image.permute(0, 2, 3, 1)
    #
    #     cur_image = torch.cat([sp_gt_image[cur_sub_idx], render_valid_mask[cur_sub_idx],
    #                            cur_render_normal[cur_sub_idx]], dim=1).detach().cpu().numpy()
    #     cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)[..., ::-1]
    #     cv2.imwrite(cur_save_path, cur_image)
    #     print('Tex flow cond image: {}'.format(cur_save_path))

    cur_valid_mask = cur_valid_mask.squeeze(-1)  # nhw
    cur_valid_src_voxel_idxs = cur_render_idxs[cur_valid_mask].squeeze()  # k,

    if cur_valid_src_voxel_idxs.ndim > 0 and cur_valid_src_voxel_idxs.shape[0] > 0:
        cur_view_score = cur_view_score * 0 + 1  # do not use view_score to merge feat, all tensor are equals
        cur_valid_fluxfeat, cur_valid_grids, cur_valid_voxel_idxs = merge_feats(input_sp_tensor, cur_flux_feat,
                                                                                cur_valid_mask,
                                                                                cur_valid_src_voxel_idxs,
                                                                                cur_view_score)  # k,4
        if cur_valid_src_voxel_idxs.ndim == 0 or cur_valid_grids.shape[0] == 0:
            cur_valid_grids, cur_valid_fluxfeat, cur_valid_voxel_idxs = None, None, None
    else:
        cur_valid_grids, cur_valid_fluxfeat, cur_valid_voxel_idxs = None, None, None

    return cur_valid_grids, cur_valid_fluxfeat, cur_valid_voxel_idxs  # nx4, nxc, nx1


def get_conditions_down_uncond(args, texflow_pipe, input_sp_tensor, extrinsics_w2c, sp_intrinsics,
                               is_inference=False, inference_cond_key=None,
                               render_down_scale=None, input_voxel_len=None, render_shape=None,
                               input_step=None, accelerator=None, input_gt_image=None, semantic_colors=None,
                               input_semantics=None, input_downview_map=None, watermark_mask_fn=None, radius_scale=1.5,
                               normalDroper=None):
    data_type = input_sp_tensor.feats.dtype
    cond_image = None
    if hasattr(args, 'flow_network'):
        total_cond_channels = args.flow_network.cond_in_channels
        uncond_fetch_num = args.flow_param.uncond_fetch_num
    else:
        total_cond_channels = args.texflow_network.cond_in_channels
        uncond_fetch_num = args.flow_param.uncond_fetch_num

    if not is_inference:
        random_value = torch.rand(1)
        if random_value < args.flow_param.cond_probs[0]:  # empty cond
            valid_grids, valid_semantics, valid_voxel_idxs, cond_image = get_aligned_downview_semantics(texflow_pipe,
                                                                                                        input_sp_tensor,
                                                                                                        input_semantics=input_semantics * 0,
                                                                                                        voxel_len=input_voxel_len,
                                                                                                        sp_intrinsics=sp_intrinsics,
                                                                                                        semantic_num=args.flow_param.semantic_num,
                                                                                                        semantic_colors=semantic_colors,
                                                                                                        device=accelerator.device)
            total_feats = valid_semantics
        elif random_value < args.flow_param.cond_probs[1]:  # image cond
            valid_grids, valid_fluxfeat, valid_voxel_idxs = get_aligned_condtion_feats_wo_uncond(texflow_pipe,
                                                                                                 input_sp_tensor,
                                                                                                 feat_channels=args.flow_param.image_feat_channels,
                                                                                                 input_gt_image=input_gt_image,
                                                                                                 extrinsics_w2c=extrinsics_w2c,
                                                                                                 sp_intrinsics=sp_intrinsics,
                                                                                                 render_down_scale=render_down_scale,
                                                                                                 input_voxel_len=input_voxel_len,
                                                                                                 render_shape=render_shape,
                                                                                                 input_step=input_step,
                                                                                                 radius_scale=radius_scale,
                                                                                                 accelerator=accelerator,
                                                                                                 uncond_fetch_num=uncond_fetch_num,
                                                                                                 uncond_value=args.flow_param.uncond_value,
                                                                                                 watermark_mask_fn=watermark_mask_fn,
                                                                                                 is_inference=is_inference,
                                                                                                 normalDroper=normalDroper)
            if valid_grids is None:
                valid_grids, valid_semantics, valid_voxel_idxs, cond_image = get_aligned_downview_semantics(
                    texflow_pipe,
                    input_sp_tensor,
                    input_semantics=input_semantics * 0,
                    voxel_len=input_voxel_len,
                    sp_intrinsics=sp_intrinsics,
                    semantic_num=args.flow_param.semantic_num,
                    semantic_colors=semantic_colors,
                    device=accelerator.device)

                total_feats = valid_semantics
            else:
                total_feats = valid_fluxfeat.to(data_type)
        else:  # semantic cond
            valid_grids, valid_semantics, valid_voxel_idxs, cond_image = get_aligned_downview_semantics(texflow_pipe,
                                                                                                        input_sp_tensor,
                                                                                                        input_semantics=input_semantics,
                                                                                                        voxel_len=input_voxel_len,
                                                                                                        sp_intrinsics=sp_intrinsics,
                                                                                                        semantic_num=args.flow_param.semantic_num,
                                                                                                        semantic_colors=semantic_colors,
                                                                                                        device=accelerator.device)
            total_feats = valid_semantics

        if args.flow_param.cond_drop_rate > 0 and valid_grids.shape[0] > 0:
            drop_rate = np.random.rand() * args.flow_param.cond_drop_rate
            voxel_num = valid_grids.shape[0]
            drop_num = int(drop_rate * voxel_num)
            left_len = voxel_num - drop_num
            cut_idx = torch.randint(0, 1 + drop_num, (1,)).item()

            valid_grids = valid_grids[cut_idx:cut_idx + left_len, ]
            total_feats = total_feats[cut_idx:cut_idx + left_len, ]
            valid_voxel_idxs = valid_voxel_idxs[cut_idx:cut_idx + left_len, ]

        return valid_grids, total_feats, valid_voxel_idxs, cond_image
    else:
        if inference_cond_key == 'image':
            valid_grids, valid_fluxfeat, valid_voxel_idxs = get_aligned_condtion_feats_wo_uncond(texflow_pipe,
                                                                                                 input_sp_tensor,
                                                                                                 feat_channels=args.flow_param.image_feat_channels,
                                                                                                 input_gt_image=input_gt_image,
                                                                                                 extrinsics_w2c=extrinsics_w2c,
                                                                                                 sp_intrinsics=sp_intrinsics,
                                                                                                 render_down_scale=render_down_scale,
                                                                                                 input_voxel_len=input_voxel_len,
                                                                                                 render_shape=render_shape,
                                                                                                 input_step=input_step,
                                                                                                 accelerator=accelerator,
                                                                                                 uncond_fetch_num=uncond_fetch_num,
                                                                                                 uncond_value=args.flow_param.uncond_value,
                                                                                                 watermark_mask_fn=watermark_mask_fn,
                                                                                                 is_inference=is_inference)
            if valid_grids is None:
                valid_grids, valid_semantics, valid_voxel_idxs, cond_image = get_aligned_downview_semantics(
                    texflow_pipe,
                    input_sp_tensor,
                    input_semantics=input_semantics * 0,
                    voxel_len=input_voxel_len,
                    sp_intrinsics=sp_intrinsics,
                    semantic_num=args.flow_param.semantic_num,
                    semantic_colors=semantic_colors,
                    device=accelerator.device)

                total_feats = valid_semantics
            else:
                total_feats = valid_fluxfeat.to(data_type)
        elif inference_cond_key == 'semantic':
            valid_grids, valid_semantics, valid_voxel_idxs, cond_image = get_aligned_downview_semantics(texflow_pipe,
                                                                                                        input_sp_tensor,
                                                                                                        input_semantics=input_semantics,
                                                                                                        voxel_len=input_voxel_len,
                                                                                                        sp_intrinsics=sp_intrinsics,
                                                                                                        downview_map=input_downview_map,
                                                                                                        semantic_num=args.flow_param.semantic_num,
                                                                                                        semantic_colors=semantic_colors,
                                                                                                        device=accelerator.device)
            total_feats = valid_semantics
        else:
            valid_grids, valid_semantics, valid_voxel_idxs, cond_image = get_aligned_downview_semantics(texflow_pipe,
                                                                                                        input_sp_tensor,
                                                                                                        input_semantics=input_semantics * 0,
                                                                                                        voxel_len=input_voxel_len,
                                                                                                        sp_intrinsics=sp_intrinsics,
                                                                                                        downview_map=input_downview_map,
                                                                                                        semantic_num=args.flow_param.semantic_num,
                                                                                                        semantic_colors=semantic_colors,
                                                                                                        device=accelerator.device)
            total_feats = valid_semantics

        return valid_grids, total_feats, valid_voxel_idxs, cond_image
