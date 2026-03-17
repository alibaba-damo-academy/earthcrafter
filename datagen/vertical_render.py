import os
import time
import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import cv2
from earthcrafter.modules import sparse as sp
from earthcrafter.modules.utils import vdb_to_sp, sp_to_vdb

import fvdb
from fvdb import JaggedTensor
from fvdb.nn import VDBTensor

COLORS = [[0, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128],
          [128, 0, 128], [0, 128, 128], [128, 128, 128], [64, 0, 0],
          [192, 0, 0], [64, 128, 0], [192, 128, 0], [64, 0, 128],
          [192, 0, 128], [64, 128, 128], [192, 128, 128], [0, 64, 0],
          [128, 64, 0], [0, 192, 0], [128, 192, 0], [0, 64, 128],
          [224, 5, 255], [235, 255, 7], [150, 5, 61], [61, 230, 250],
          [255, 8, 41], [31, 255, 0], [250, 10, 15], [0, 102, 200]]

CLASSES = ['agriculture filed', 'woodland', 'grassland', 'building', 'road', 'excavated land', 'bare land', 'water',
           'pavement', 'ship', 'storage tank', 'baseball diamond', 'tennis court', 'basketball court',
           'ground track field', 'bridge',
           'vehicle', 'helicopter', 'swimming pool', 'roundabout', 'soccer ball field', 'plane', 'harbor', 'greenhouse',
           'solar panel']

CLASSES_CN = ['种植土地', '林地', '草地', '房屋建筑', '道路', '人工裸地', '自然裸地', '水域', '硬化地表',
              '船', '油罐', '棒球场', '网球场', '篮球场', '田径场', '桥梁', '车辆', '直升机', '游泳池', '环岛',
              '足球场', '飞机', '码头', '温室大棚', '光伏板']


def draw_semantic_colors(input_vertices_semantic_ids):
    vertice_semantic_ids = input_vertices_semantic_ids.squeeze()

    vertice_semantic_colors = torch.zeros((input_vertices_semantic_ids.shape[0], 3), dtype=torch.float32).to(
        input_vertices_semantic_ids.device)
    for cur_sem_id in range(len(CLASSES)):
        vertice_semantic_colors[cur_sem_id == vertice_semantic_ids, :] = torch.from_numpy(
            np.array(COLORS[cur_sem_id])).to(vertice_semantic_colors)

    vertice_semantic_colors = vertice_semantic_colors / 255
    return vertice_semantic_colors


# Previous functions remain the same
def normalize_pointcloud(points):
    center = torch.mean(points, dim=0)
    points = points - center
    scale = torch.max(torch.abs(points))
    points = points / scale
    return points


def create_circular_camera_trajectory(n_views=20, radius=1.0, height=0.75):
    angles = torch.linspace(0, 2 * np.pi, n_views)
    x = radius * torch.cos(angles)
    z = radius * torch.sin(angles)
    y = torch.ones_like(angles) * height
    camera_positions = torch.stack([x, y, z], dim=1)
    R, T = look_at_view_transform(eye=camera_positions)
    return R, T


def render_pointcloud(points, colors, R, T, device, image_size=512, point_size=0.02):
    """
    Render point cloud from different viewpoints
    """
    # Create point cloud object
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
            device=device
        )

        # Create rasterizer with the current camera
        rasterizer = PointsRasterizer(
            cameras=cameras,
            raster_settings=raster_settings,
        )

        fragments = rasterizer(point_cloud, cameras=cameras)
        idxs = fragments.idx

        valid_mask = idxs > 0  # nhw1
        feats = point_cloud.features_list()[0]
        c = feats.shape[1]
        image = torch.zeros((idxs.shape[0], image_size, image_size, c)).to(feats)

        valid_points_idxs = idxs[valid_mask]  # k,
        image[valid_mask.squeeze(-1), :] = feats[valid_points_idxs, :]
        images.append(image[0])

    return torch.stack(images)


def save_renders_to_video(images, output_path, fps=30):
    """
    Save rendered images as a video
    Args:
        images: (N, H, W, 3) tensor of images
        output_path: path to save the video
        fps: frames per second
    """
    # Convert images to numpy array and ensure proper format
    images = (images.cpu().numpy() * 255).astype(np.uint8)

    # Get video dimensions
    height, width, c = images[0].shape

    # Create video writer
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(output_path, fourcc, fps, (int(width * c / 3), height))

    # Write frames
    image_count = 0
    for image in images:
        cur_colors, cur_normals, cur_semantics_colors = np.split(image, 3, axis=-1)
        cur_merge_image = np.concatenate([cur_colors, cur_normals, cur_semantics_colors], axis=1)
        # cv2.imwrite('merge_image_{}.jpg'.format(image_count), cur_merge_image)
        # Convert from RGB to BGR (OpenCV uses BGR)
        # cur_merge_image = cv2.cvtColor(cur_merge_image, cv2.COLOR_RGB2BGR)
        out.write(cur_merge_image)
        image_count += 1

    # Release video writer
    out.release()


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


def vertical_render_vdb(input_vdb, device='cpu'):
    assert input_vdb.grid_count == 1, 'Only support grid number is 1, Input Grid num:{}'.format(input_vdb.grid_count)
    global_grid = input_vdb.grid

    cur_bidx = 0
    cur_xy_coords = global_grid.ijk.jdata[:, :2]
    cur_voxel_lens = global_grid.voxel_sizes[cur_bidx]
    cur_voxel_origins = global_grid.origins[cur_bidx]

    cur_min_coord_xy, cur_max_coord_xy = torch.min(cur_xy_coords, dim=0)[0], torch.max(cur_xy_coords, dim=0)[0]
    # print(cur_min_coord_xy, cur_max_coord_xy)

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
    tex_image = torch.zeros((cur_y_voxel_len, cur_x_voxel_len, 3), dtype=torch.float32).to(device)
    tex_image[image_y, image_x, :] = texture[cur_render_idx, :]

    render_idxs = torch.zeros((cur_y_voxel_len, cur_x_voxel_len, 1), dtype=torch.long).to(device) - 1
    render_idxs[image_y, image_x] = cur_render_idx.unsqueeze(-1)

    return render_idxs, tex_image


def arg_parser():
    args = argparse.ArgumentParser()
    args.add_argument('--path', type=str, required=True)
    args.add_argument('--out_dir', type=str, required=True)
    args.add_argument('--resolution', type=int, default=360)
    args = args.parse_args()
    return args


if __name__ == '__main__':
    # debug = True
    # args = arg_parser()
    # voxel_path = args.path
    # out_dir = args.out_dir
    # os.makedirs(out_dir, exist_ok=True)

    voxel_path = '/Users/shuyao/dl/3D/trellis/scene_r6.pkl'
    voxel_path = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/gaxis_task3/landmark_l3_lon-71_lat37_0001_idx1567_-75.16592086860925_39.94780814539692_-75.16006990665439_39.95231128382119/scene_r0.pkl'
    resolution = 360  # args.resolution
    voxel_len = 1.0
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_views = 120
    image_size = 512
    radius = 1.25
    height = 0.75

    voxel_dict = torch.load(voxel_path, weights_only=False, map_location='cpu')

    path_splits = voxel_path.split('/')
    file_name = "{}_{}".format(path_splits[-2], path_splits[-1][:-4])

    grid_idxs = torch.from_numpy(voxel_dict['grid_idxs']).to(device).to(torch.int32)
    latents = voxel_dict['latents'].to(device)
    semantics = voxel_dict['semantics'].to(device)
    normals = (latents[:, 0:3].to(torch.float32) + 1) / 2
    colors = (latents[:, 3:6].to(torch.float32) + 1) / 2
    semantics_colors = draw_semantic_colors(semantics)
    textures = torch.cat([colors, normals, semantics_colors], dim=1).to(torch.float32).to(device)
    print(grid_idxs.shape)

    # valid_mask = grid_idxs[:, 0] < 128
    # grid_idxs = grid_idxs[valid_mask, :]
    # latents = latents[valid_mask, :]
    # semantics_colors = semantics_colors[valid_mask, :]
    # normals = normals[valid_mask, :]
    # colors = colors[valid_mask, :]

    print(torch.min(grid_idxs[:, 0]), torch.max(grid_idxs[:, 0]))

    run_times = 20
    start_time = time.time()
    for i in range(run_times):
        batch_idx = torch.zeros((grid_idxs.shape[0], 1), dtype=grid_idxs.dtype).to(grid_idxs)
        sp_grid_idxs = torch.cat([batch_idx, grid_idxs], dim=-1).to(torch.int32)
        sp_tensor = sp.SparseTensor(feats=semantics_colors, coords=sp_grid_idxs)
        print('Grid-idxs and Sp_coords diff:', torch.sum(torch.abs(grid_idxs - sp_tensor.coords[:, 1:])))

        # coords_idxs = JaggedTensor([grid_idxs])
        vdb_data = sp_to_vdb(sp_tensor, voxel_len=1, only_grid=False, voxel_origin=0)
        print(torch.sum(torch.abs(grid_idxs - vdb_data.ijk.jdata)))

        render_idxs, render_image = vertical_render_vdb(vdb_data, device=device)

    end_time = time.time()
    print('Voxel Num:{} Average Time:{}'.format(grid_idxs.shape, (end_time - start_time) / run_times))

    render_image = torch.clip(render_image * 255, 0, 255)
    render_image = render_image.cpu().numpy().astype(np.uint8)
    # cv2.imshow("image", render_image)
    # cv2.waitKey(0)
    print(render_image.shape)
    save_path = 'vertical_render2.jpg'
    cv2.imwrite(save_path, render_image)
    print('Save: {}'.format(save_path))


