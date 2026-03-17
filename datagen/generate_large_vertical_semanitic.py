import copy
import random
import sys
import cv2
import time
import os
import json
import numpy as np
import torch
import argparse
import open3d as o3d
import open3d.core as o3c
from pytorch3d.ops import knn_points
import torch.nn.functional as F

from earthcrafter.modules import sparse as sp
from earthcrafter.modules.utils import sp_to_vdb
from earthcrafter.renderers.voxel_render import vertical_render_vdb

device = torch.device('cuda')
base_latent_channel = 16
print('Load flux vae success')

SEMANTIC_TREE_GRASS_RATE = 0.85
MAX_DIST_THRESHOLD = 6 * 600.0 / 512 * np.sqrt(3)  # 10*sqrt(3)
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
colors_claude = torch.tensor(colors_claude, dtype=torch.float32, device='cuda').reshape(-1, 3) / 255


def write_list(input_path, input_list):
    line_count = 0
    with open(input_path, 'w') as f:
        for cur_line_data in input_list:
            f.write(cur_line_data + '\n')
            line_count += 1
    print('Write List Lines:{}       PTAH: {}'.format(line_count, input_path))


def get_filename(input_path, with_suffix=False):
    base_name = os.path.basename(input_path)

    if with_suffix:
        return base_name
    result = base_name.rfind('.')
    if result < 0:
        return base_name
    else:
        return base_name[0:result]


def load_dir_to_List(dir_dir):
    data_list = []
    for cur_scene_name in os.listdir(dir_dir):
        cur_scene_dir = os.path.join(dir_dir, cur_scene_name)
        cur_mesh_path = os.path.join(cur_scene_dir, 'training_mesh.pkl')
        if os.path.isfile(cur_mesh_path):
            data_list.append(cur_scene_dir)
    print('[load_dir_to_List] DataList size:{}'.format(len(data_list)))
    return data_list


def create_full_permissions_dir(directory_path):
    if os.path.isdir(directory_path):
        return False

    try:
        # Create the directory with 777 permissions
        os.umask(0)
        os.makedirs(directory_path, mode=0o777)
        print(f"{directory_path} created with permissions 777")
    except OSError as e:
        print(f"Error: {e.strerror}")
        return True

    return True


def parser_frames(input_pose_path):
    if not os.path.isfile(input_pose_path):
        print('[parser_region_from_pose]Warning: Pose file not exist: {}'.format(input_pose_path))
        return None

    with open(input_pose_path, "rb") as f:
        json_data = json.load(f)

    return json_data


def draw_semantic_colors(input_vertices_semantic_ids, mesh_obj):
    vertice_semantic_ids = input_vertices_semantic_ids.squeeze(-1)

    vertices = torch.from_numpy(np.array(mesh_obj.vertices)).to(input_vertices_semantic_ids.device)
    vertice_semantic_colors = vertices.clone() * 0.0
    for cur_sem_id in range(len(CLASSES)):
        vertice_semantic_colors[cur_sem_id == vertice_semantic_ids, :] = torch.from_numpy(
            np.array(COLORS[cur_sem_id])).to(vertice_semantic_colors)

    mesh_obj.vertex_colors = o3d.utility.Vector3dVector(vertice_semantic_colors.cpu().numpy() / 255)
    print('[draw_semantic_colors]VertexNum:{}  FaceNum:{}'.format(len(mesh_obj.vertices), len(mesh_obj.triangles)))
    return mesh_obj


def sample_pose_by_height(input_poses, input_sample_idxs, input_height_stride=50.0, show_log=False):
    t_list = []
    for cur_frame in input_poses:
        cur_c2w = cur_frame['transform_matrix']
        if not isinstance(cur_c2w, np.ndarray):
            cur_c2w = np.array(cur_c2w)
        cur_t = cur_c2w[2, 3]
        t_list.append(cur_t)

    t_data = np.array(t_list)
    level_idxs = t_data // input_height_stride
    level_idxs = level_idxs.astype(np.int32)
    level_set = np.unique(level_idxs)
    sort_idxs = np.argsort(level_set)

    sample_idxs = input_sample_idxs
    if len(level_set) == 2:
        sample_idxs = [-1]
        print(
            '[sample_idxs]Warning: using last idx to generate semantic, as there are only two height levels:{}'.format(
                level_idxs))

    sample_poses = []
    for cur_sample_idx in sample_idxs:
        cur_level_idx = level_set[sort_idxs[cur_sample_idx]]
        cur_sample_idxs = np.nonzero(level_idxs == cur_level_idx)[0]
        if len(cur_sample_idxs) == 0:
            continue

        for cur_idx in cur_sample_idxs:
            sample_poses.append(input_poses[cur_idx])

        if show_log:
            print('[sample_pose_by_height]SampleIdx:{}    HeightValue:{}   SampleNum:{}'.format(cur_sample_idx,
                                                                                                t_data[
                                                                                                    cur_sample_idxs[
                                                                                                        0]],
                                                                                                len(cur_sample_idxs)))
    print('[sample_pose_by_height]TotalNum:{}    SampleNum:{}'.format(len(input_poses), len(sample_poses)))
    return sample_poses


def to_numpy(input_vertices):
    if isinstance(input_vertices, torch.Tensor):
        vertices = input_vertices.cpu().numpy()
    else:
        vertices = input_vertices
    return vertices


def to_tensor(input_data):
    if isinstance(input_data, np.ndarray):
        data = torch.from_numpy(input_data)
    else:
        data = input_data

    return data


def gather_nearest_five(img: torch.Tensor) -> torch.Tensor:
    """
    对于每个像素，收集其最近的五个邻近像素（包括自身）。

    参数:
        img (torch.Tensor): 输入图像张量，形状为 (C, H, W)

    返回:
        torch.Tensor: 收集后的张量，形状为 (C, 5, H, W)
    """
    # 检查输入张量维度
    if img.dim() != 3:
        raise ValueError("输入图像必须是三维张量 (C, H, W)")

    C, H, W = img.shape

    # 使用复制填充处理边界，避免在收集邻近像素时超出边界
    # 填充顺序: (pad_left, pad_right, pad_top, pad_bottom)
    img_padded = F.pad(img.unsqueeze(0), (1, 1, 1, 1), mode='replicate')  # 形状: (1, C, H+2, W+2)
    img_padded = img_padded.squeeze(0)  # 形状: (C, H+2, W+2)

    # 定义五个偏移：包括自身和四个主要方向
    shifts = [
        (0, 0),  # 中心
        (-1, 0),  # 上
        (1, 0),  # 下
        (0, -1),  # 左
        (0, 1)  # 右
    ]

    gathered = []
    for dy, dx in shifts:
        # 对每个偏移，截取对应的邻近像素区域
        shifted = img_padded[:, 1 + dy: 1 + dy + H, 1 + dx: 1 + dx + W]
        gathered.append(shifted)

    # 将五个邻近区域堆叠在新维度1上
    result = torch.cat(gathered, dim=0)  # 形状: (C, 5, H, W)
    result = result.view(-1, H, W)
    return result


def get_boundingbox_of_vertices(input_vertices):
    if isinstance(input_vertices, np.ndarray):
        min_x, max_x = np.min(input_vertices[:, 0]), np.max(input_vertices[:, 0])
        min_y, max_y = np.min(input_vertices[:, 1]), np.max(input_vertices[:, 1])
        min_z, max_z = np.min(input_vertices[:, 2]), np.max(input_vertices[:, 2])
    else:
        min_x, max_x = torch.min(input_vertices[:, 0]).cpu().numpy().item(), torch.max(
            input_vertices[:, 0]).cpu().numpy().item()
        min_y, max_y = torch.min(input_vertices[:, 1]).cpu().numpy().item(), torch.max(
            input_vertices[:, 1]).cpu().numpy().item()
        min_z, max_z = torch.min(input_vertices[:, 2]).cpu().numpy().item(), torch.max(
            input_vertices[:, 2]).cpu().numpy().item()

    return [(min_x, min_y, min_z), (max_x, max_y, max_z)]


def center_to_bbox(input_center, input_shape):
    half_x = input_shape[1] / 2.0
    half_y = input_shape[0] / 2.0

    return [input_center[0] - half_x, input_center[1] - half_y, input_center[0] + half_x,
            input_center[1] + half_y]


def get_sub_bbox(input_min_corner, input_max_corner, sub_shape=(150.0 / 1.0, 150.0 / 1.0)):
    center_x = (input_max_corner[0] + input_min_corner[0]) / 2.0
    center_y = (input_max_corner[1] + input_min_corner[1]) / 2.0

    bbox_centers = [(center_x, center_y),
                    (center_x - sub_shape[1], center_y),  # left
                    (center_x + sub_shape[1], center_y),  # right

                    (center_x - sub_shape[1], center_y - sub_shape[0]),  # left + down
                    (center_x + sub_shape[1], center_y + sub_shape[0]),  # right + up

                    (center_x, center_y - sub_shape[0]),  # up
                    (center_x, center_y + sub_shape[0]),  # down

                    (center_x - sub_shape[1], center_y + sub_shape[0]),  # left + up
                    (center_x + sub_shape[1], center_y - sub_shape[0]),  # right + down
                    ]
    bbox_list = []
    for cur_center in bbox_centers:
        cur_bbox = center_to_bbox(cur_center, sub_shape)
        bbox_list.append(cur_bbox)

    return bbox_list


def get_knn(input_base_vertices, input_query_vertices, scale=1.0, K=1, device='cuda'):
    if isinstance(input_base_vertices, np.ndarray):
        input_base_vertices = torch.from_numpy(input_base_vertices).to(device).to(torch.float32)

    if isinstance(input_query_vertices, np.ndarray):
        input_query_vertices = torch.from_numpy(input_query_vertices).to(device).to(torch.float32)

    base_tensors = input_base_vertices.unsqueeze(0).to(device) * scale  # Shape: (1, N, 3)
    query_tensors = input_query_vertices.unsqueeze(0).to(device) * scale  # Shape: (1, M, 3)
    dist, idx, _ = knn_points(query_tensors, base_tensors, K=K)
    return dist[0], idx[0]


def compute_vertex_normals(vertices, triangles, face_normals):
    """
    Compute vertex normals by averaging adjacent face normals using PyTorch.

    Parameters:
        vertices (torch.Tensor): Tensor of shape (n_vertices, 3).
        triangles (torch.Tensor): Tensor of shape (n_faces, 3).
        face_normals (torch.Tensor): Tensor of shape (n_faces, 3).

    Returns:
        torch.Tensor: Vertex normals of shape (n_vertices, 3), normalized to unit vectors.
    """

    vertices = to_tensor(vertices).to(device)
    triangles = to_tensor(triangles).to(device)
    face_normals = to_tensor(face_normals).to(device).to(torch.float32)

    n_vertices = vertices.shape[0]
    n_faces = triangles.shape[0]

    # Flatten the triangles tensor to get all vertex indices
    vertex_indices = triangles.view(-1)  # Shape: (n_faces * 3,)
    # print('[compute_vertex_normals]vertex_indices:{}  face_normals:{}'.format(vertex_indices[:1],
    #                                                                           face_normals[:1]))
    # Repeat each face normal three times (for each vertex of the face)
    repeated_normals = face_normals.unsqueeze(1).repeat(1, 3, 1).view(-1, 3)  # Shape: (n_faces * 3, 3)
    # print(repeated_normals.shape)
    # print('[compute_vertex_normals]vertex_indices:{}  repeated_normals:{}'.format(vertex_indices[:3],
    #                                                                               repeated_normals[:3]))

    # Initialize a tensor to accumulate normals for each vertex
    vertex_normals = torch.zeros((n_vertices, 3), device=vertices.device, dtype=torch.float32)
    # print('[compute_vertex_normals]vertices:{}  repeated_normals:{}'.format(vertices.shape,
    #                                                                         repeated_normals.shape))

    # Use scatter_add_ to accumulate normals
    vertex_normals.index_add_(0, vertex_indices, repeated_normals)

    # Normalize the vertex normals to unit vectors
    vertex_normals = vertex_normals / vertex_normals.norm(dim=1, keepdim=True).clamp(min=1e-8)

    return vertex_normals


def fill_unseen_vertices(planar_vertices, latents, count, max_dist_threshold=MAX_DIST_THRESHOLD):
    seen_mask = count[:, 0] > 0

    valid_vertices = planar_vertices[seen_mask]  # real scene scale
    invalid_vertices = planar_vertices[~seen_mask]
    if invalid_vertices.shape[0] == 0:
        return latents

    valid_latents = latents[seen_mask]

    src_near_dists, near_idxs = get_knn(valid_vertices, invalid_vertices, K=3)  # norm scene scale
    # print('[fill_unseen_vertices]ValidNum:{}  InvalidNum:{}   NearShape:{}'.format(valid_vertices.shape[0],
    #                                                                                invalid_vertices.shape[0],
    #                                                                                src_near_dists.shape))
    near_dists = torch.pow(src_near_dists, exponent=2)  # back to real scene
    # print(
    #     '[fill_unseen_vertices] min dist:{}  max dist:{}'.format(torch.min(src_near_dists), torch.max(src_near_dists)))

    max_dist = torch.max(near_dists, dim=-1, keepdim=True)[0]
    near_dists = max_dist - near_dists
    near_dists[src_near_dists > max_dist_threshold] = 0.0

    near_weights = F.normalize(near_dists, p=1)  # mx3

    near_feats = valid_latents[near_idxs, :]  # mx3x3
    near_weights = near_weights.unsqueeze(-1)  # mx3x1

    invalid_latents = near_feats * near_weights
    invalid_latents = torch.sum(invalid_latents, dim=1)  # mx3

    # Combine valid and invalid latents
    all_latents = latents.clone()
    all_latents[~seen_mask] = invalid_latents

    return all_latents


def cut_mesh_by_bbox(input_mesh, input_vertices, input_bbox):
    new_mesh = copy.deepcopy(input_mesh)

    vertex_mask = ((input_vertices[:, 0] >= input_bbox[0]) & (input_vertices[:, 0] < input_bbox[2]) &
                   (input_vertices[:, 1] >= input_bbox[1]) & (input_vertices[:, 1] < input_bbox[3]))

    if isinstance(vertex_mask, torch.Tensor):
        vertex_mask = vertex_mask.cpu().numpy()

    new_mesh.remove_vertices_by_mask(~vertex_mask)
    return new_mesh, vertex_mask


def generate_meshgrid(h, w):
    # Create a 1D tensor for rows and columns
    y = torch.arange(h)  # Row indices
    x = torch.arange(w)  # Column indices

    # Generate meshgrid
    grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')

    # Optionally, you can stack grids to get a 3D representation
    mesh_grid = torch.stack((grid_x, grid_y), dim=-1)  # Shape: (h, w, 2)

    return mesh_grid


def collect_dir_path_recurisive_to_list(input_dir, output_list, suffixs=None, dst_dir=None):
    cur_file_names = os.listdir(input_dir)
    count = 0
    for cur_file_name in cur_file_names:
        cur_file = os.path.join(input_dir, cur_file_name)
        if os.path.isdir(cur_file):
            if dst_dir is not None:
                cur_dst_dir = cur_file.replace(input_dir, dst_dir)
                os.makedirs(cur_dst_dir, exist_ok=True)
            collect_dir_path_recurisive_to_list(cur_file, output_list, suffixs)
        else:
            if suffixs is not None:
                if cur_file_name.split('.')[-1] in suffixs:
                    output_list.append(cur_file)
                    count += 1
            else:
                output_list.append(cur_file)
                count += 1

    print("[collect_dir_path_recurisive_to_list]File count:{0: <8d}cur folder:{1}".format(count, input_dir))


def numpy2pytorch(imgs):
    h = torch.from_numpy(np.stack(imgs, axis=0)).float() / 127.5 - 1.0  # so that 127 must be strictly 0.0
    h = h.movedim(-1, 1)
    return h


def build_name_path_dict(input_dirs):
    file_dict = {}
    for cur_file in input_dirs:
        cur_file_name = cur_file.strip().split('/')[-1]
        file_dict[cur_file_name] = cur_file

    print('[build_name_path_dict] File_dict num:{}'.format(len(file_dict)))
    return file_dict


def downview_mesh_render(mesh, xy_range_rect, vertex_semantics, image_shape, camera_top=500.0, device='cuda'):
    """
    Convert a mesh to a voxel grid.

    Args:
        mesh (pytorch3d.structures.Meshes): Input mesh.
        voxel_size (float): Size of the voxel grid.

    Returns:
        torch.Tensor: Voxel grid of size (1, 1, H, W, D).
    """

    # Create scene and add the cube mesh
    cube = o3d.t.geometry.TriangleMesh.from_legacy(mesh)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(cube)

    # vertices = mesh.vertices
    # vertices = torch.from_numpy(vertices)
    min_x, min_y, max_x, max_y = xy_range_rect
    range_x = (max_x - min_x)
    range_y = (max_y - min_y)
    image_h, image_w = image_shape[0:2]

    image_idxs = generate_meshgrid(image_h, image_w).to(device)  # Shape: (h, w, 2)
    image_xy_coords = image_idxs.clone().to(torch.float32)

    rays = torch.zeros((image_shape[0], image_shape[1], 6), dtype=torch.float32).to(device)

    # map mesh_grid_idxs to range [0-1], next map to x-range or y-range
    rays[..., 0] = image_xy_coords[..., 0] / ((image_w - 1) / range_x) + min_x
    rays[..., 1] = image_xy_coords[..., 1] / ((image_h - 1) / range_y) + min_y
    rays[..., 2] = camera_top
    rays[..., 5] = -1
    # rays = rays.cpu().numpy()
    # rays = o3d.cuda.pybind.core.Tensor(rays)
    rays = o3c.Tensor.from_dlpack(torch.utils.dlpack.to_dlpack(rays.cpu()))
    # print(rays[0:2, 0:2, :])
    ans = scene.cast_rays(rays)

    face_idxs = ans['primitive_ids'].to(o3c.Dtype.Int64)
    bary_centorids = ans['primitive_uvs']  # hxwx2
    hit_distance = ans['t_hit']

    # To PyTorch
    face_idxs = torch.utils.dlpack.from_dlpack(face_idxs.to_dlpack()).to(device)
    bary_centorids = torch.utils.dlpack.from_dlpack(bary_centorids.to_dlpack()).to(device)
    hit_distance = torch.utils.dlpack.from_dlpack(hit_distance.to_dlpack()).to(device)
    #
    # print(bary_centorids.device, face_idxs.dtype, hit_distance.dtype)
    # print(bary_centorids.shape, face_idxs.shape, hit_distance.shape)

    s = 1 - torch.sum(bary_centorids, dim=-1, keepdims=True)
    bary_centorids = torch.cat([bary_centorids, s], dim=-1)
    mesh_faces = torch.from_numpy(np.array(mesh.triangles)).to(device).to(torch.long)
    vertex_colors = torch.from_numpy(np.array(mesh.vertex_colors).astype(np.float32)).to(device)

    valid_mask = face_idxs < mesh_faces.shape[0]  # hxw
    valid_face_idxs = face_idxs[valid_mask]  # nx1
    vertice_idxs = mesh_faces[valid_face_idxs]  # nx3

    valid_bary_centorids = bary_centorids[valid_mask]
    max_vertex_idx = torch.argmax(valid_bary_centorids, dim=-1, keepdim=True)
    winner_vertice_idxs = torch.gather(vertice_idxs, dim=1, index=max_vertex_idx)[:, 0]
    valid_semantic = vertex_semantics[winner_vertice_idxs, :]
    # print(winner_vertice_idxs.shape, valid_colors.shape)
    image = bary_centorids[:, :, 0].to(valid_semantic.dtype) * 0
    print(valid_mask.shape, valid_semantic.shape, torch.sum(valid_mask))
    image[valid_mask] = valid_semantic.squeeze()

    return image, valid_mask

def unique(x, dim=0):
    unique, inverse = torch.unique(x, return_inverse=True, dim=dim)
    perm = torch.arange(inverse.size(dim), dtype=inverse.dtype, device=inverse.device)
    inverse, perm = inverse.flip([dim]), perm.flip([dim])
    return unique, inverse.new_empty(unique.size(dim)).scatter_(dim, inverse, perm)


def arg_parser():
    args = argparse.ArgumentParser()
    args.add_argument('--num_vox', type=int, required=True)
    args.add_argument('--crop_num', type=int, default=9)
    args.add_argument('--num_split', type=int, default=50)
    args.add_argument('--process_num', type=int, default=16)
    args.add_argument('--swap_yz', type=int, default=0)
    args.add_argument('--use_normal', type=int, default=0)
    args.add_argument('--use_color', type=int, default=0)
    args.add_argument('--use_five_color', type=int, default=1)
    args.add_argument('--use_semantic', type=int, default=0)
    args.add_argument('--use_ref', type=int, default=1)
    args.add_argument('--norm_scale', type=float, default=1)
    args.add_argument('--scene_len', type=int, default=500)
    args = args.parse_args()
    return args


if __name__ == '__main__':
    debug = True
    # args = arg_parser()

    save_dir = 'your_dataset_base_dir/trellis/debug/semantics/'

    val_path = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/val_height_group20_minval8_filtered.lst'
    base_dirs = [
        'your_dataset_base_dir/video_results',
        'your_dataset_base_dir/aerial_frames/gaxis_task2',
        'your_dataset_base_dir/aerial_frames/gaxis_task3',
        'your_dataset_base_dir/aerial_frames/gaxis_task4',
        'your_dataset_base_dir/aerial_frames/gaxis_task5',
        'your_dataset_base_dir/aerial_frames/gaxis_task6',
        'your_dataset_base_dir/aerial_frames/gaxis_task7',
        'your_dataset_base_dir/aerial_frames/gaxis_task8',
        'your_dataset_base_dir/aerial_frames/gaxis_task9',
    ]

    file_dict = build_name_path_dict(base_dirs)

    semantic_list = []
    val_list = open(val_path, 'r').readlines()
    random.shuffle(val_list)
    for cur_idx, cur_val_path in enumerate(val_list):
        cur_splits = cur_val_path.split('/')
        cur_task_name = cur_splits[-3]
        cur_dir_name = cur_splits[-2]
        print('CurIdx:{}   Total:{} Process: {}'.format(cur_idx, len(base_dirs), cur_dir_name))

        cur_save_path = os.path.join(save_dir, '{}.png'.format(cur_dir_name))
        if os.path.isfile(cur_save_path):
            continue

        if cur_task_name not in file_dict:
            continue

        cur_mesh_path = os.path.join(file_dict[cur_task_name], cur_dir_name, 'training_mesh.pkl')
        if not os.path.isfile(cur_mesh_path):
            print('Warning: not exist scene mesh: {}'.format(cur_mesh_path))
            continue

        try:
            cur_mesh_dict = torch.load(cur_mesh_path, weights_only=False)  # norm scene scale
            # save_dict = dict(vertices=vertices, faces=faces, colors=colors, semantic_ids=semantic_ids)
        except Exception as e:
            print('Error:Scene Mesh load failed!! {} \n {}'.format(cur_mesh_path, e))
            continue

        cur_pose_path = os.path.join(file_dict[cur_task_name], cur_dir_name, 'transforms.json')
        if not os.path.isfile(cur_pose_path):
            continue

        cur_pose_json = parser_frames(cur_pose_path)
        scene_offset = cur_pose_json['scene_offset']
        scene_scale = cur_pose_json['scene_scale']

        cur_mesh = o3d.geometry.TriangleMesh()  # norm scene scale
        cur_mesh.vertices = o3d.utility.Vector3dVector(cur_mesh_dict['vertices'])  # norm scene scale
        cur_mesh.triangles = o3d.utility.Vector3iVector(cur_mesh_dict['faces'])
        if 'semantic_ids' in cur_mesh_dict:
            src_semantics = cur_mesh_dict['semantic_ids']
        elif 'semantic_id' in cur_mesh_dict:
            src_semantics = cur_mesh_dict['semantic_id']
        else:
            src_semantics = None

        panoptic_vertices = torch.from_numpy(cur_mesh_dict['vertices']).cuda()
        min_corner, max_corner = get_boundingbox_of_vertices(panoptic_vertices)
        center_bbox = get_sub_bbox(min_corner, max_corner, sub_shape=(500 / scene_scale, 500 / scene_scale))[
            0]  # norm scene scale

        center_mesh, vertex_mask = cut_mesh_by_bbox(cur_mesh, np.array(cur_mesh.vertices), center_bbox)
        center_semantics = src_semantics[vertex_mask]

        planar_vertices = torch.from_numpy(np.array(center_mesh.vertices)).to(torch.float32).to(
            device)  # norm scene scale

        center_mesh = center_mesh.subdivide_midpoint(number_of_iterations=1)
        # print('[Mesh subdivide_midpoint] done !!!', np.sum(center_semantics > 0))

        center_dense_vertices = torch.from_numpy(np.array(center_mesh.vertices)).to(torch.float32).to(
            device)  # norm scene scale
        center_semantics_temp = torch.from_numpy(center_semantics).to(torch.int32).to(device)
        src_near_dists, near_idxs = get_knn(planar_vertices, center_dense_vertices, K=1)  # norm scene scale
        center_semantics = center_semantics_temp[near_idxs]

        min_corner, max_corner = get_boundingbox_of_vertices(center_dense_vertices)
        xy_range_rect = [min_corner[0], min_corner[1], max_corner[0], max_corner[1]]
        print('[center_mesh] min_corner:{}  max_corner:{}'.format(min_corner, max_corner))
        # print(torch.unique(center_semantics))

        center_dense_vertices[:, 0] += min_corner[0]
        center_dense_vertices[:, 1] += min_corner[1]
        center_dense_vertices[:, 2] += min_corner[2]

        voxel_len = 200 / 360.0 / scene_scale

        voxel_grids = center_dense_vertices / voxel_len
        voxel_grids = voxel_grids.to(torch.int32)
        _, cur_unique_idxs = unique(voxel_grids)

        voxel_grids = voxel_grids[cur_unique_idxs, :]
        voxel_semantics = center_semantics[cur_unique_idxs]
        # print('voxel_grids:', voxel_grids.shape)
        
        batch_idx = torch.zeros((voxel_grids.shape[0], 1), dtype=voxel_grids.dtype).to(voxel_grids)
        cur_sp_coords = torch.cat([batch_idx, voxel_grids], dim=-1).to(torch.int32)

        semantic_sp_tensor = sp.SparseTensor(feats=voxel_semantics.view(-1, 1), coords=cur_sp_coords)

        vdb_data, mapping_list = sp_to_vdb(semantic_sp_tensor, voxel_len=1, only_grid=False, voxel_origin=0, return_mapping=True)

        vdb_grids, semantic_map, min_xy_coords, vdb_render_idxs = vertical_render_vdb(vdb_data, device=device)

        downview_semantic_image = semantic_map.squeeze()
        # downview_voxel_len = int(500 / 200.0 * 360)
        # downview_shape = (downview_voxel_len, downview_voxel_len)
        # corner_view_height = torch.max(planar_vertices[:, 2]).cpu().item()
        # corner_view_height = corner_view_height * 1.5
        # downview_semantic_image, downview_valid_mask = downview_mesh_render(center_mesh, xy_range_rect,
        #                                                                     center_semantics,
        #                                                                     downview_shape,
        #                                                                     camera_top=corner_view_height)

        cv2.imwrite(cur_save_path, downview_semantic_image.cpu().numpy().astype(np.uint8))
        print('[Semantic save to]: {}'.format(cur_save_path))

        # print(torch.unique(downview_semantic_image))
        semantic_rgb = colors_claude[downview_semantic_image, :] * 255
        semantic_rgb = torch.clip(semantic_rgb, 0, 255).cpu().numpy().astype(np.uint8)
        cur_rgb_save_path = os.path.join(save_dir, '{}.jpg'.format(cur_dir_name))
        cv2.imwrite(cur_rgb_save_path, semantic_rgb)
        print('[Semantic save to]: {}'.format(cur_rgb_save_path))

        semantic_list.append(cur_save_path)



