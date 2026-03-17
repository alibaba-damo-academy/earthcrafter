import os

import torch
import argparse
import numpy as np
import matplotlib.pyplot as plt
import cv2
from pytorch3d.structures import Pointclouds
from pytorch3d.vis.plotly_vis import AxisArgs, plot_scene
from pytorch3d.renderer import (
    look_at_view_transform,
    PointsRasterizationSettings,
    PointsRenderer,
    PointsRasterizer,
    AlphaCompositor,
    PerspectiveCameras,
    DirectionalLights  # Import DirectionalLights
)
from diffusers.utils import export_to_video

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
    # print(R[0], T[0])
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
            device=device,
            focal_length=4.0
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

        cur_image = image[0].cpu().numpy() * 255
        cur_image = np.clip(cur_image, 0, 255).astype(np.uint8)
        images.append(cur_image)

    return images


def arg_parser():
    args = argparse.ArgumentParser()
    args.add_argument('--path', type=str, required=True)
    args.add_argument('--out_dir', type=str, required=True)
    args.add_argument('--resolution', type=int, default=360)
    args = args.parse_args()
    return args


if __name__ == '__main__':
    debug = True
    args = arg_parser()
    text_path = args.path
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)

    voxel_len = 1.0 / args.resolution
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_views = 120
    image_size = 512
    radius = 3.5
    height = 3.0

    for cur_line in open(text_path, 'r').readlines():
        cur_voxel_path = cur_line.strip().split(',')[0]
        voxel_dict = torch.load(cur_voxel_path, weights_only=False, map_location='cpu')

        path_splits = cur_voxel_path.split('/')
        file_name = "{}_{}".format(path_splits[-2], path_splits[-1][:-4])

        points = voxel_dict['grid_idxs'] * voxel_len
        latents = voxel_dict['latents']
        semantics = voxel_dict['semantics']
        normals = (latents[:, 0:3] + 1) / 2
        textures = normals.to(torch.float32).to(device)

        # Normalize point cloud
        points = torch.from_numpy(points).to(device).to(torch.float32)
        points = normalize_pointcloud(points)[:, [0, 2, 1]]  # xyz->xzy

        # Create camera trajectory
        # Increase n_views for smoother video
        R, T = create_circular_camera_trajectory(n_views=n_views, radius=radius, height=height)
        R = R[0:1]
        T = T[0:1]
        R, T = R.to(device).to(torch.float32), T.to(device).to(torch.float32)

        # Render point cloud
        images = render_pointcloud(points, textures, R, T, device, image_size=image_size, point_size=voxel_len * 1.5)

        # Save to video
        output_path = os.path.join(out_dir, '{}.jpg'.format(file_name))
        # save_renders_to_video(images, output_path, fps=30)
        cv2.imwrite(output_path, images[0])
        print(f"Image saved to: {output_path}")