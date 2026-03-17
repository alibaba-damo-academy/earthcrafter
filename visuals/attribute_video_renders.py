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

colors_claude = [
    (0, 0, 0),
    (231, 76, 60),  # 鲜红色
    (52, 152, 219),  # 明亮蓝
    (46, 204, 113),  # 翡翠绿
    (155, 89, 182),  # 紫水晶
    (241, 196, 15),  # 明黄色
    (230, 126, 34),  # 胡萝卜橙
    (26, 188, 156),  # 青绿色
    (231, 76, 160),  # 粉红色
    (52, 73, 94),  # 深蓝灰
    (22, 160, 133),  # 绿松石
    (192, 57, 43),  # 深红色
    (41, 128, 185),  # 钴蓝
    (39, 174, 96),  # 翠绿色
    (142, 68, 173),  # 深紫色
    (243, 156, 18),  # 橙黄色
    (211, 84, 0),  # 南瓜色
    (127, 140, 141),  # 中性灰
    (108, 122, 137),  # 石板灰
    (163, 140, 89),  # 暖棕色
    (97, 159, 182),  # 粉蓝色
    (187, 143, 206),  # 淡紫色
    (240, 147, 43),  # 明橙色
    (77, 175, 124),  # 薄荷绿
    (176, 58, 46),  # 砖红色
    (93, 173, 226)  # 天蓝色
]

colors_claude = torch.tensor(colors_claude, dtype=torch.float32, device='cpu').reshape(-1, 3) / 255


def draw_semantic_colors(input_vertices_semantic_ids):
    vertice_semantic_ids = input_vertices_semantic_ids.squeeze()

    vertice_semantic_colors = torch.zeros((input_vertices_semantic_ids.shape[0], 3), dtype=torch.float32).to(
        input_vertices_semantic_ids.device)
    for cur_sem_id in range(len(CLASSES)):
        vertice_semantic_colors[cur_sem_id == vertice_semantic_ids, :] = torch.from_numpy(
            np.array(COLORS[cur_sem_id])).to(vertice_semantic_colors)

    vertice_semantic_colors = vertice_semantic_colors / 255
    return vertice_semantic_colors


def feature_to_colors(input_feat):
    min_feat = torch.min(input_feat, dim=0, keepdim=True)[0]
    max_feat = torch.max(input_feat, dim=0, keepdim=True)[0]

    feature_normalized = (input_feat - min_feat) / (max_feat - min_feat)
    return feature_normalized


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
        # print(R, T)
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
        image = torch.zeros((idxs.shape[0], image_size, image_size, c)).to(feats) + 1

        valid_points_idxs = idxs[valid_mask]  # k,
        image[valid_mask.squeeze(-1), :] = feats[valid_points_idxs, :]

        cur_image = image[0]
        cur_image = torch.cat([cur_image[..., :3], cur_image[..., 3:6], cur_image[..., 6:]], dim=1).cpu().numpy()
        images.append(cur_image)

    return images #nh(w*3)3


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
    out_dir = './visuals/pickdata_attributes_renders'
    os.makedirs(out_dir, exist_ok=True)
    base_dir = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/video_results/'

    pick_list = [
        'landmark_l1_0001_idx66_-73.64512703287546_40.65693358846137_-73.63921456606646_40.661436173232055/scene_r0.pkl',
        'landmark_l1_0001_idx29_-73.74155108451116_40.631063100435526_-73.735640900291_40.63556570544324/scene_r6.pkl',
        'landmark_l1_0001_idx516_-73.98692734029216_40.84634050602074_-73.98099807091904_40.85084294254591/scene_r4.pkl',
        'landmark_l1_0001_idx424_-73.85409314602816_40.804156173787746_-73.84816763278424_40.80865864334233/scene_r3.pkl',
        'landmark_l1_0001_idx552_-74.11421382986737_40.86215064757403_-74.10828315068609_40.86665307171838/scene_r0.pkl',
        'landmark_l1_0001_idx331_-74.08832555435566_40.761864045138594_-74.08240379882956_40.76636654779986/scene_r3.pkl',
        'landmark_l1_0001_idx892_-73.87191269178928_41.07672445898807_-73.86596276719695_41.081226715005634/scene_r8.pkl',
        'landmark_l1_0001_idx542_-73.88514680221557_40.86166556368545_-73.8792161663065_40.86616798820968/scene_r5.pkl',
        'landmark_l1_0001_idx522_-73.92122254517665_40.852377105522855_-73.9152927376458_40.856879537320914/scene_r5.pkl',
        'landmark_l1_0001_idx953_-73.9483779437192_41.129238398065276_-73.9424232772389_41.1337406129097/scene_r3.pkl',
        'landmark_l1_0001_idx705_-74.20040228049629_40.94907049398575_-74.19446383046149_40.953572850046356/scene_r2.pkl',
        'landmark_l1_0001_idx445_-74.16299268677082_40.81331886945986_-74.15706635835159_40.81782133184087/scene_r0.pkl',
        'landmark_l1_0001_idx542_-73.88514680221557_40.86166556368545_-73.8792161663065_40.86616798820968/scene_r0.pkl',
        'landmark_l1_0001_idx440_-73.92055690687272_40.80857582699429_-73.91463100047359_40.813078293088715/scene_r0.pkl',
        'landmark_l1_0001_idx406_-73.9564429005176_40.796466695851294_-73.95051807109105_40.80096917142579/scene_r0.pkl',
        'landmark_l1_0001_idx138_-73.93830534965758_40.69138315275446_-73.93238983869561_40.695885710572874/scene_r5.pkl',
        'landmark_l1_0001_idx136_-73.95411525102182_40.68949671541065_-73.94819990689257_40.693999274705064/scene_r6.pkl',
        'landmark_l1_0001_idx127_-74.11377942258973_40.68762824413679_-74.10786424368868_40.692130804893154/scene_r0.pkl',
        'landmark_l1_0001_idx87_-73.99412511547064_40.66660794230623_-73.9882117943158_40.671110519508474/scene_r5.pkl',
        'landmark_l1_0001_idx41_-74.08277378852046_40.64357544064334_-74.07686250069055_40.64807803586368/scene_r3.pkl',
        'landmark_l1_0001_idx23_-74.10759057906897_40.63491579493261_-74.10168005510867_40.63941839692675/scene_r0.pkl',
        'landmark_l1_0001_idx2_-73.67112817779044_40.58234034799059_-73.6652222843818_40.58684299110385/scene_r0.pkl']

    voxel_len = 1.0 / 360
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    n_views = 120
    image_size = 512
    radius = 3.5
    height = 3.0

    # voxel_path = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/video_results/landmark_l1_0001_idx406_-73.9564429005176_40.796466695851294_-73.95051807109105_40.80096917142579/scene_r0.pkl'
    # voxel_dict = torch.load(voxel_path, weights_only=False, map_location='cpu')
    
    for cur_pick_name in pick_list:
        cur_voxel_path = os.path.join(base_dir, cur_pick_name)
        path_splits = cur_voxel_path.split('/')
        file_name = "{}_{}".format(path_splits[-2], path_splits[-1][:-4])

        voxel_dict = torch.load(cur_voxel_path, weights_only=False, map_location='cpu')

        points = voxel_dict['grid_idxs'] * voxel_len
        latents = voxel_dict['latents']
        semantics = voxel_dict['semantics']
        normals_colors = (latents[:, 0:3] + 1) / 2
        rgb_colors = (latents[:, 3:6] + 1) / 2
    
        # normals_colors = normals_colors.clone()
        # normals_colors[::2, :] = 1 - normals_colors[::2, :]
    
        normals_colors = normals_colors.to(torch.float32).to(device)
        rgb_colors = rgb_colors.to(torch.float32).to(device)
    
        semantics = semantics.to(torch.long).to(device).squeeze()
        colors_claude = colors_claude.to(device)
        sem_colors = colors_claude[semantics, :][:, [2, 1, 0]]
    
        # Normalize point cloud
        points = torch.from_numpy(points).to(device).to(torch.float32)
        points = normalize_pointcloud(points)[:, [0, 2, 1]]  # xyz->xzy
    
        # Create camera trajectory
        # Increase n_views for smoother video
        R, T = create_circular_camera_trajectory(n_views=n_views, radius=radius, height=height)
        R, T = R.to(device).to(torch.float32), T.to(device).to(torch.float32)
    
        textures = [rgb_colors, sem_colors, normals_colors]
        textures = torch.cat(textures, dim=-1)
        textures = torch.clip(textures, 0, 1)
        attribute_names = ['rgb_colors', 'normals_colors', 'feat_colors', 'sem_colors', 'noised_colors']
    
        # Render point cloud
        images = render_pointcloud(points, textures, R, T, device, image_size=image_size, point_size=voxel_len * 2.5)
    
        # Save to video
        output_path = os.path.join(out_dir, '{}.mp4'.format(file_name))
        export_to_video(images, output_path, fps=30)
        print(f"Video saved to: {output_path}")
    
        output_path = os.path.join(out_dir, '{}.jpg'.format(file_name))
        # cur_image = 
        cv2.imwrite(output_path, (images[0][100:450] * 255).astype(np.uint8)[..., ::-1])
        print(f"Image saved to: {output_path}")

