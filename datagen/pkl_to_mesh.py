import os
import cv2
import torch
import argparse
import numpy as np
import open3d as o3d
import matplotlib.pyplot as plt
from diffusers.utils import export_to_video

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


def to_tensor(input_data):
    if isinstance(input_data, np.ndarray):
        return torch.from_numpy(input_data)
    return input_data


def to_numpy(input_data):
    if isinstance(input_data, torch.Tensor):
        return input_data.detach().cpu().numpy()
    return input_data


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

    voxel_path = 'landmark_l1_0001_idx1002_-73.96630197211658_41.196376472082605_-73.96034122486715_41.200878634273195/training_mesh.pkl'
    save_color_path = 'landmark_l1_0001_idx1002_-73.96630197211658_41.196376472082605_-73.96034122486715_41.200878634273195/mesh_color.obj'
    save_semantic_path = 'landmark_l1_0001_idx1002_-73.96630197211658_41.196376472082605_-73.96034122486715_41.200878634273195/mesh_semantic.obj'
    save_normal_path = 'landmark_l1_0001_idx1002_-73.96630197211658_41.196376472082605_-73.96034122486715_41.200878634273195/mesh_normal.obj'

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    voxel_dict = torch.load(voxel_path, weights_only=False, map_location='cpu')

    vertices = voxel_dict['vertices']
    faces = voxel_dict['faces']
    colors = voxel_dict['colors'] / 255
    semantic_ids = voxel_dict['semantic_ids']

    semantic_ids = to_tensor(semantic_ids)
    semantics = semantic_ids.to(torch.long).to(device).squeeze()
    colors_claude = colors_claude.to(device)
    sem_colors = colors_claude[semantics, :]

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(to_numpy(vertices))
    mesh.triangles = o3d.utility.Vector3iVector(to_numpy(faces))
    mesh.vertex_colors = o3d.utility.Vector3dVector(to_numpy(colors))
    o3d.io.write_triangle_mesh(save_color_path, mesh)

    mesh.vertex_colors = o3d.utility.Vector3dVector(to_numpy(sem_colors))
    o3d.io.write_triangle_mesh(save_semantic_path, mesh)

    # Compute vertex normals
    mesh.compute_vertex_normals()

    # Access vertex normals
    vertex_normals = mesh.vertex_normals
    vertex_normals = (np.array(vertex_normals) + 1) / 2.0
    mesh.vertex_colors = o3d.utility.Vector3dVector(to_numpy(vertex_normals))
    o3d.io.write_triangle_mesh(save_normal_path, mesh)