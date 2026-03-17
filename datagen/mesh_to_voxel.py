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
from nvdiffrast_render import NVDiffRasterizerContext
import point_cloud_utils as pcu
from point_cloud_utils import voxelize_triangle_mesh
from spconv.utils import Point2VoxelGPU3d
from cumm import tensorview as tv
import torch.nn.functional as F

from diffusers import AutoencoderKL
from diffusers.models.attention_processor import AttnProcessor2_0

flux_base_idr = '/mnt/3d_shuyao/models/FLUX.1-dev/'
vae = AutoencoderKL.from_pretrained(flux_base_idr, subfolder="vae")
device = torch.device('cuda')
vae = vae.to(device=device, dtype=torch.bfloat16)
vae.set_attn_processor(AttnProcessor2_0())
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


def get_central_five_bboxs(input_min_corner, input_max_corner, sub_shape=(200.0 / 1.0, 200.0 / 1.0)):
    center_x = (input_max_corner[0] + input_min_corner[0]) / 2.0
    center_y = (input_max_corner[1] + input_min_corner[1]) / 2.0

    moeve_offset_x = sub_shape[1] / 2
    moeve_offset_y = sub_shape[0] / 2
    bbox_centers = [(center_x, center_y),
                    (center_x - moeve_offset_x, center_y - moeve_offset_y),  # left + down
                    (center_x + moeve_offset_x, center_y + moeve_offset_y),  # right + up
                    (center_x - moeve_offset_x, center_y + moeve_offset_y),  # left + up
                    (center_x + moeve_offset_x, center_y - moeve_offset_y),  # right + down
                    ]
    bbox_list = []
    for cur_center in bbox_centers:
        cur_bbox = center_to_bbox(cur_center, sub_shape)
        bbox_list.append(cur_bbox)

    return bbox_list


def get_central_nine_bboxs(input_min_corner, input_max_corner, scene_len, sub_shape=(200.0 / 1.0, 200.0 / 1.0)):
    # scene_width = input_max_corner[0] - input_min_corner[0]
    # scene_height = input_max_corner[1] - input_min_corner[1]
    # move_offset_x = scene_width / 3  #500/3=180
    # move_offset_y = scene_height / 3

    half_x = sub_shape[1] / 2
    half_y = sub_shape[0] / 2

    center_x = (input_max_corner[0] + input_min_corner[0]) / 2.0
    center_y = (input_max_corner[1] + input_min_corner[1]) / 2.0
    move_x = scene_len / 2 - half_x
    move_y = scene_len / 2 - half_y

    # bbox_centers = []
    # for i in range(3):
    #     cur_center_y = input_min_corner[1] + i * move_offset_y + half_y
    #     for j in range(3):
    #         cur_center_x = input_min_corner[0] + j * move_offset_x + half_x
    #         bbox_centers.append((cur_center_x, cur_center_y))

    bbox_centers = [(center_x, center_y),
                    (center_x - move_x, center_y),  # left
                    (center_x + move_x, center_y),  # right

                    (center_x, center_y - move_y),  # down
                    (center_x, center_y + move_y),  # up

                    (center_x - move_x, center_y - move_y),  # left + down
                    (center_x - move_x, center_y + move_y),  # left + up

                    (center_x + move_x, center_y + move_y),  # right + up
                    (center_x + move_x, center_y - move_y),  # right + down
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


def multi_dim_scatter_add(input_base, input_idxs, input_values):
    n, c = input_base.shape
    for i in range(c):
        input_base[:, i].scatter_add_(0, input_idxs, input_values[:, i])


def generate_meshgrid(h, w):
    # Create a 1D tensor for rows and columns
    y = torch.arange(h)  # Row indices
    x = torch.arange(w)  # Column indices

    # Generate meshgrid
    grid_y, grid_x = torch.meshgrid(y, x, indexing='ij')

    # Optionally, you can stack grids to get a 3D representation
    mesh_grid = torch.stack((grid_x, grid_y), dim=-1)  # Shape: (h, w, 2)

    return mesh_grid


def render_heightmap(mesh, xy_range_rect, image_shape, camera_top=500.0, device='cuda'):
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
    hit_distance = ans['t_hit']

    # To PyTorch
    face_idxs = torch.utils.dlpack.from_dlpack(face_idxs.to_dlpack()).to(device)
    hit_distance = torch.utils.dlpack.from_dlpack(hit_distance.to_dlpack()).to(device)
    # print(bary_centorids.device, face_idxs.dtype, hit_distance.dtype)
    # print(bary_centorids.shape, face_idxs.shape, hit_distance.shape)

    mesh_faces = torch.from_numpy(np.array(mesh.triangles)).to(device).to(torch.long)
    valid_mask = face_idxs.cpu().numpy() < mesh_faces.shape[0]  # hxw
    hit_distance = hit_distance.cpu().numpy()

    scene_height_map = camera_top - hit_distance
    offset = camera_top / 50
    scene_height_map += offset
    scene_height_map[~valid_mask] = 0
    scene_height_map = np.clip(scene_height_map, 0, 150) / 150.0
    scene_height_map = np.clip(scene_height_map * 255, 0, 255).astype(np.uint8)
    return scene_height_map


def get_height_map(input_mesh, camera_height, downview_shape=(512, 512), device='cuda'):
    cur_vertices = torch.from_numpy(np.array(input_mesh.vertices)).to(torch.float32).to(device)

    cur_min_corner, cur_max_corner = get_boundingbox_of_vertices(cur_vertices)
    cur_xy_range_rect = [cur_min_corner[0], cur_min_corner[1], cur_max_corner[0], cur_max_corner[1]]
    print('[get_height_map] min_corner:{}  max_corner:{}'.format(cur_min_corner, cur_max_corner))

    scene_height_map = render_heightmap(input_mesh, cur_xy_range_rect, downview_shape, camera_top=camera_height)
    return scene_height_map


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


def get_flux_latents(input_image, render_shape):
    image = np.expand_dims(input_image, axis=0)
    image_tensor = numpy2pytorch(image).cuda().to(device=vae.device, dtype=vae.dtype)
    with torch.no_grad():
        latent_tensor = vae.encode(image_tensor).latent_dist.sample() * vae.config.scaling_factor

    latent_tensor = torch.nn.functional.interpolate(latent_tensor, render_shape, mode='bilinear')
    return latent_tensor


def get_hierarchical_flux_latents(input_image, render_shape, down_scales=[1, 2, 4], use_five_color=False):
    image = np.expand_dims(input_image, axis=0)
    image_tensor = numpy2pytorch(image).cuda().to(device=vae.device, dtype=vae.dtype)
    with torch.no_grad():
        latent_tensor = vae.encode(image_tensor).latent_dist.sample() * vae.config.scaling_factor

    latent_h, latent_w = latent_tensor.shape[2:]

    if use_five_color:
        image_color = torch.nn.functional.interpolate(image_tensor, render_shape, mode='bilinear')
        near_five_colors = gather_nearest_five(image_color[0]).unsqueeze(0)
        latent_feats = [near_five_colors]
    else:
        latent_feats = []

    for cur_down_scale in down_scales:
        if cur_down_scale == 1:
            cur_feat = latent_tensor
            cur_feat = torch.nn.functional.interpolate(cur_feat, render_shape, mode='bilinear')
        else:
            cur_feat = torch.nn.functional.interpolate(latent_tensor,
                                                       (latent_h // cur_down_scale, latent_w // cur_down_scale),
                                                       mode='bilinear')
            cur_feat = torch.nn.functional.interpolate(cur_feat, render_shape, mode='nearest')

        latent_feats.append(cur_feat)

    latent_tensor = torch.cat(latent_feats, dim=1)
    return latent_tensor


def map_to_img_axis(input_rect, input_shape):
    img_h, img_w = input_shape[0:2]

    tl_x = int(input_rect[0] * img_w + 0.5)
    tl_y = int(input_rect[1] * img_h + 0.5)

    br_x = int(input_rect[2] * img_w + 0.5)
    br_y = int(input_rect[3] * img_h + 0.5)
    return [tl_x, tl_y, br_x, br_y]


def mesh_unit_norm(verts, shape_scale=1.0):
    verts = to_tensor(verts)
    max_values = verts.max(0)[0]
    min_values = verts.min(0)[0]
    offset = min_values
    verts = verts - offset
    # print(max_values, min_values)

    norm_scale = (max_values - min_values).max()
    verts = verts / norm_scale
    verts = verts * shape_scale
    return verts, offset, norm_scale, shape_scale


def results_to_list(input_results):
    new_list = []
    for cur_result in input_results:
        if isinstance(cur_result, list):
            for cur_item in cur_result:
                if cur_item is not None:
                    new_list.append(cur_item)
        else:
            if cur_result is not None:
                new_list.append(cur_result)
    return new_list


def get_vertex_normal(input_vertices, input_faces_normals, input_faces):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    if isinstance(input_vertices, np.ndarray):
        input_vertices = torch.from_numpy(input_vertices).to(device).to(torch.float32)

    if isinstance(input_faces_normals, np.ndarray):
        input_faces_normals = torch.from_numpy(input_faces_normals).to(device).to(torch.float32)

    if isinstance(input_faces, np.ndarray):
        input_faces = torch.from_numpy(input_faces).to(device).to(torch.int64)

    vertex_normals = torch.zeros_like(input_vertices)

    # Use scatter_add_ to accumulate face normals to vertex normals
    for i in range(3):
        # Gather the normals into shape (num_faces, 3, 3)
        # where we duplicate the face normal for each vertex in the face
        vertex_normals.index_add_(0, input_faces[:, i], input_faces_normals)

    # Normalize the vertex normals
    vertex_normals = torch.nn.functional.normalize(vertex_normals, p=2, dim=1)
    # print('[get_vertex_normal]SrcMin:{}  Max:{}    NewMin:{}   Max:{}'.format(torch.min(input_faces_normals),
    #                                                                           torch.max(input_faces_normals),
    #                                                                           torch.min(vertex_normals),
    #                                                                           torch.max(vertex_normals)))
    return vertex_normals


def get_grid(input_vertices, input_faces, vox_size):
    ijk = voxelize_triangle_mesh(input_vertices, input_faces.astype(np.int32), vox_size, np.zeros(3))
    grid = fvdb.sparse_grid_from_ijk(fvdb.JaggedTensor([torch.from_numpy(ijk).cuda()]), voxel_sizes=vox_size,
                                     origins=[0.0 / 2.0] * 3)  # build sparse grid obj
    return grid


def get_sparse_grid(input_points, num_vox, target_voxel_size):
    if num_vox == 512:
        # not splatting
        target_grid = fvdb.sparse_grid_from_points(
            fvdb.JaggedTensor(input_points), voxel_sizes=target_voxel_size,
            origins=[target_voxel_size / 2.0] * 3)
    elif num_vox == 16:
        # splatting
        # target_voxel_size = 0.08
        target_grid = fvdb.sparse_grid_from_nearest_voxels_to_points(
            fvdb.JaggedTensor(input_points), voxel_sizes=target_voxel_size,
            origins=[target_voxel_size / 2.0] * 3)
    elif num_vox == 128:
        # splatting
        # target_voxel_size = 0.01
        target_grid = fvdb.sparse_grid_from_points(
            fvdb.JaggedTensor(input_points), voxel_sizes=target_voxel_size,
            origins=[target_voxel_size / 2.0] * 3)
    elif num_vox == 256:
        # target_voxel_size = 0.005
        target_grid = fvdb.sparse_grid_from_points(
            fvdb.JaggedTensor(input_points), voxel_sizes=target_voxel_size,
            origins=[target_voxel_size / 2.0] * 3)
    elif num_vox == 1024:
        # target_voxel_size = 0.00125
        target_grid = fvdb.sparse_grid_from_points(
            fvdb.JaggedTensor(input_points), voxel_sizes=target_voxel_size,
            origins=[target_voxel_size / 2.0] * 3)
    else:
        raise NotImplementedError

    return target_grid


def get_frame_vertice_idxs(input_json, vertices, faces, device):
    render_shape = (input_json['h'] // 2, input_json['w'] // 2)
    render_obj = NVDiffRasterizerContext('cuda', device, render_shape=render_shape, fov_deg=input_json['fovy'])

    frame_vertice_dict = {}
    frame_num = len(input_json['frames'])
    for cur_idx, cur_frame in enumerate(input_json['frames']):
        if cur_idx % 500 == 0:
            print('[render_frame_vertice_idxs]RednerIdx:{}  Total:{}'.format(cur_idx, frame_num))

        cur_render_rast = render_obj.render_scene_mesh(cur_frame, vertices, faces)
        if cur_render_rast is None:
            del render_obj
            torch.cuda.empty_cache()
            return None

        cur_pix_to_face = cur_render_rast[..., 3:4].to(torch.long).squeeze() - 1
        cur_render_mask = cur_pix_to_face > -1
        cur_valid_faces = cur_pix_to_face[cur_render_mask]
        cur_vertices_idxs = faces[cur_valid_faces, :].flatten()
        cur_vertices_idxs = torch.unique(cur_vertices_idxs)
        frame_vertice_dict[cur_idx] = cur_vertices_idxs

    return frame_vertice_dict


def set_match_score(input_frame_vertices, input_region_mask):
    valid_mask = input_region_mask[input_frame_vertices]
    if valid_mask.shape[0] == 0:
        return 0.0
    return torch.sum(valid_mask)


def region_match(input_region_mask_dict, input_frame_dict, input_json, ref_score=15):
    region_sum_dict = {}
    for cur_region_idx in input_region_mask_dict.keys():
        cur_region_mask = input_region_mask_dict[cur_region_idx]
        region_sum_dict[cur_region_idx] = torch.sum(cur_region_mask)
        print('[region_match]cur_region_idx:{}  region sum:{}'.format(cur_region_idx,
                                                                      region_sum_dict[cur_region_idx]))

    frames = input_json['frames']
    ref_path_dict = {}
    ref_score_dict = {}
    ref_idx_dict = {}
    ref_pose_dict = {}

    max_score = 0
    min_score = 100
    for cur_frame_idx in input_frame_dict.keys():

        cur_frame_vertices = input_frame_dict[cur_frame_idx]
        for cur_region_idx in input_region_mask_dict.keys():
            cur_region_mask = input_region_mask_dict[cur_region_idx]
            cur_match_sum = set_match_score(cur_frame_vertices, cur_region_mask)
            cur_match_score = cur_match_sum / (region_sum_dict[cur_region_idx] + 1e-5) * 100
            if cur_match_score > max_score:
                max_score = cur_match_score

            if cur_match_score < min_score:
                min_score = cur_match_score

            if cur_match_score > ref_score:

                cur_image_path = frames[cur_frame_idx]['file_path']
                if cur_region_idx in ref_path_dict:
                    ref_path_dict[cur_region_idx].append(cur_image_path)
                else:
                    ref_path_dict[cur_region_idx] = [cur_image_path]

                cur_match_score = int(cur_match_score.cpu().item())
                if cur_region_idx in ref_score_dict:
                    ref_score_dict[cur_region_idx].append(cur_match_score)
                else:
                    ref_score_dict[cur_region_idx] = [cur_match_score]

                if cur_region_idx in ref_idx_dict:
                    ref_idx_dict[cur_region_idx].append(cur_frame_idx)
                else:
                    ref_idx_dict[cur_region_idx] = [cur_frame_idx]

                cur_image_pose = frames[cur_frame_idx]['transform_matrix']
                cur_image_pose = np.array(cur_image_pose)
                if cur_region_idx in ref_pose_dict:
                    ref_pose_dict[cur_region_idx].append(cur_image_pose)
                else:
                    ref_pose_dict[cur_region_idx] = [cur_image_pose]

    print('[region_match]min_score:{}   max_score:{}'.format(min_score, max_score))
    return ref_path_dict, ref_score_dict, ref_idx_dict, ref_pose_dict


def compute_refs(pose_json, panoptic_mesh, cut_bboxs, device):
    # save_dict = dict(vertices=vertices, faces=faces, colors=colors, semantic_id=semantic_id)
    # scene_offset = pose_json['scene_offset']
    scene_scale = pose_json['scene_scale']

    vertices = torch.from_numpy(np.array(panoptic_mesh.vertices)).to(torch.float32).to(device)  # norm scene scale

    # vertices *= scene_scale
    # vertices[:, 0] += scene_offset[0]
    # vertices[:, 1] += scene_offset[1]
    # vertices[:, 2] += scene_offset[2]

    panoptic_mesh.vertices = o3d.utility.Vector3dVector(vertices.cpu().numpy())
    src_vertice_num = vertices.shape[0]
    voxel_size = 4.0 / scene_scale * 1.5
    panoptic_mesh = panoptic_mesh.simplify_vertex_clustering(voxel_size=voxel_size,
                                                             contraction=o3d.geometry.SimplificationContraction.Average)

    panoptic_vertices = torch.from_numpy(np.array(panoptic_mesh.vertices)).to(device).to(torch.float32)
    panoptic_faces = torch.from_numpy(np.array(panoptic_mesh.triangles)).to(device)
    new_vertice_num = panoptic_vertices.shape[0]
    print('[Mesh Simplify]src_vertice_num:{}   new_vertice_num:{}'.format(src_vertice_num, new_vertice_num))
    torch.cuda.empty_cache()

    # panoptic_vertices[:, 0] -= scene_offset[0]
    # panoptic_vertices[:, 1] -= scene_offset[1]
    # panoptic_vertices[:, 2] -= scene_offset[2]
    # panoptic_vertices /= scene_scale

    region_mask_dict = {}
    for cur_scene_idx, cur_cut_bbox in enumerate(cut_bboxs):
        cur_vertex_mask = (
                (panoptic_vertices[:, 0] >= cur_cut_bbox[0]) & (panoptic_vertices[:, 0] < cur_cut_bbox[2]) &
                (panoptic_vertices[:, 1] >= cur_cut_bbox[1]) & (panoptic_vertices[:, 1] < cur_cut_bbox[3]))

        region_mask_dict[cur_scene_idx] = cur_vertex_mask

    frame_vertices_dict = get_frame_vertice_idxs(pose_json, panoptic_vertices, panoptic_faces, device=device)
    if frame_vertices_dict is None:
        return None, None, None, None

    ref_path_dict, ref_score_dict, ref_idx_dict, ref_pose_dict = region_match(region_mask_dict,
                                                                              frame_vertices_dict,
                                                                              pose_json)
    return ref_path_dict, ref_score_dict, ref_idx_dict, ref_pose_dict


def cal_image_gradients(input_image):
    x = cv2.Sobel(input_image, cv2.CV_16S, 1, 0)
    y = cv2.Sobel(input_image, cv2.CV_16S, 0, 1)
    absX = cv2.convertScaleAbs(x)
    absY = cv2.convertScaleAbs(y)
    gradient_map = cv2.addWeighted(absX, 0.5, absY, 0.5, 0)
    return gradient_map


def check_scene_from_heightmap(input_mesh, center_bbox, scene_offset, scene_scale):
    temp_mesh = copy.deepcopy(input_mesh)

    center_mesh, _ = cut_mesh_by_bbox(temp_mesh, np.array(temp_mesh.vertices), center_bbox)

    center_vertices = np.array(center_mesh.vertices)
    center_vertices *= scene_scale  # back to real scene coords
    center_vertices[:, 0] += scene_offset[0]
    center_vertices[:, 1] += scene_offset[1]
    center_vertices[:, 2] += scene_offset[2]
    center_mesh.vertices = o3d.utility.Vector3dVector(center_vertices)
    height_map = get_height_map(center_mesh, camera_height=500)

    # temp_save_dir = './visuals/height/'
    # os.makedirs(temp_save_dir, exist_ok=True)
    # height_path = os.path.join(temp_save_dir, '{}.jpg'.format(os.path.basename(scene_dir)))
    # cv2.imwrite(height_path, height_map)

    gradient_map = cal_image_gradients(height_map)
    max_grad = np.percentile(gradient_map, 98)
    mean_grad = np.mean(gradient_map)
    # last_path = os.path.join(scene_dir, frame_list[-1]['file_path'])
    if max_grad < 20 or mean_grad < 2.0:
        # print('\n')
        # print('[Height Map]: {}'.format(height_path))
        # print('[check_scene_from_heightmap]max_grad:{}  mean_grad:{} last_path: {}'.format(max_grad, mean_grad, last_path))
        # print('\n')
        return False

    return True


def texture_mesh(input_task_dir, input_planar_mesh, input_json_data, input_sample_frames, center_region_len=420,
                 down_scales=[1, 2, 4], exp_view=3.0, exp_depth=3.0, use_five_color=False, src_semantics=None):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cur_start = time.time()
    planar_vertices = torch.from_numpy(np.array(input_planar_mesh.vertices)).to(torch.float32).to(
        device)  # norm scene scale
    src_vertex_num = planar_vertices.shape[0]
    scene_offset = input_json_data['scene_offset']
    scene_scale = input_json_data['scene_scale']

    min_corner, max_corner = get_boundingbox_of_vertices(planar_vertices)
    print('[texture_mesh]Scene range: min_corner:{}  max_corner:{}'.format(min_corner, max_corner))
    center_bbox = get_sub_bbox(min_corner, max_corner,
                               sub_shape=(center_region_len / scene_scale, center_region_len / scene_scale))[
        0]  # norm scene scale

    center_mesh, valid_mask = cut_mesh_by_bbox(input_planar_mesh, np.array(input_planar_mesh.vertices), center_bbox)
    center_mesh = center_mesh.subdivide_midpoint(number_of_iterations=1)

    if src_semantics is not None:
        if src_semantics.shape[0] != planar_vertices.shape[0]:
            print('[texture_mesh]src_semantics Shape:{} must be equal to planar_vertices shape:{}'.format(
                src_semantics.shape, planar_vertices.shape))
            return None, None
        center_dense_vertices = torch.from_numpy(np.array(center_mesh.vertices)).to(torch.float32).to(
            device)  # norm scene scale
        src_semantics = torch.from_numpy(src_semantics).to(torch.int32).to(device)
        src_near_dists, near_idxs = get_knn(planar_vertices, center_dense_vertices, K=1)  # norm scene scale
        center_semantics = src_semantics[near_idxs]
        print('[texture_mesh]src_semantics shape:{}  new semantics shape:{}'.format(src_semantics.shape,
                                                                                    center_semantics.shape))
    else:
        center_semantics = None

    planar_vertices = torch.from_numpy(np.array(center_mesh.vertices)).to(torch.float32).to(device)
    planar_faces = torch.from_numpy(np.array(center_mesh.triangles)).to(device).to(torch.long)
    center_mesh.compute_triangle_normals()
    face_normals = np.array(center_mesh.triangle_normals)
    face_normals = torch.from_numpy(face_normals).to(torch.float32).to(device)
    print('[texture_mesh]SrcVertex Num:{}   CenterVertex Num:{}   Subdivide Num:{}'.format(src_vertex_num,
                                                                                           np.sum(valid_mask),
                                                                                           planar_vertices.shape[
                                                                                               0]))

    min_corner, max_corner = get_boundingbox_of_vertices(planar_vertices)
    print('[texture_mesh]Scene Cut and Norm range: min_corner:{}  max_corner:{}'.format(min_corner, max_corner))

    render_shape = (input_json_data['h'] // 2, input_json_data['w'] // 2)
    render_obj = NVDiffRasterizerContext('cuda', device, render_shape=render_shape,
                                         fov_deg=input_json_data['fovy'])

    latent_channel = base_latent_channel * len(down_scales) + (5 * 3 if use_five_color else 0)
    latents = torch.zeros((planar_vertices.shape[0], latent_channel), dtype=torch.float32).to(device)
    weights = torch.zeros((planar_vertices.shape[0], 1), dtype=torch.float32).to(device)

    mask_rect = map_to_img_axis((0.78125, 0.82407407, 0.91145833, 0.87962963), render_shape)
    cur_mask = np.ones(render_shape, dtype=np.uint8)
    cur_mask[mask_rect[1]:mask_rect[3], mask_rect[0]:mask_rect[2]] = 0
    water_mask = torch.from_numpy(cur_mask).cuda() > 0

    cur_render_rast = None
    valid_count = 0
    for cur_frame_idx, cur_frame in enumerate(input_sample_frames):
        if cur_frame_idx % 100 == 0:
            print('[texture_mesh]Rendering:Idx:{}  Total:{}'.format(cur_frame_idx, len(input_sample_frames)))
        cur_image_path = cur_frame['file_path']
        cur_image_path = os.path.join(input_task_dir, cur_image_path)
        cur_image = cv2.imread(cur_image_path, -1)[:, :, ::-1]  # BGR to RGB
        # cur_image = torch.from_numpy(cur_image).cuda().to(vae.dtype)

        cur_c2w = np.array(cur_frame['transform_matrix'])
        cur_render_rast, cur_depth = render_obj.render_scene_mesh(cur_c2w, planar_vertices, planar_faces,
                                                                  return_depth=True)
        if cur_render_rast is None:
            continue

        cur_gb_pos, _ = render_obj.interpolate_one(planar_vertices, cur_render_rast, planar_faces)  # nhw3
        valid_count += 1

        cur_pix_to_face = cur_render_rast[..., 3:4].to(torch.long).squeeze() - 1
        cur_valid_render_mask = cur_pix_to_face > -1
        cur_valid_mask = torch.logical_and(cur_valid_render_mask, water_mask)
        if torch.sum(cur_valid_mask) < 100:
            continue

        cur_latents = \
        get_hierarchical_flux_latents(cur_image, render_shape, down_scales=down_scales, use_five_color=use_five_color)[
            0].permute(1, 2, 0)
        cur_latents = cur_latents.to(torch.float32)

        cur_valid_latents = cur_latents[cur_valid_mask]  # Mx16
        cur_valid_face_idxs = cur_pix_to_face[cur_valid_mask]  # Mx1
        cur_valid_vertex_idxs = planar_faces[cur_valid_face_idxs]  # Mx3
        # print('cur_valid_vertex_idxs:{}  cur_valid_sem_image:{}'.format(cur_valid_vertex_idxs.shape,
        #                                                                 cur_valid_image.shape))

        cur_gb_pos = cur_gb_pos[0, cur_valid_mask]  # Mx3
        cur_t = torch.from_numpy(cur_c2w[:3, 3]).to(cur_gb_pos.device).reshape((1, 3)).to(torch.float32)
        cur_gb_viewdirs = F.normalize(cur_t - cur_gb_pos, dim=-1)  # Mx3
        cur_valid_normals = face_normals[cur_valid_face_idxs]  # Mx3
        cur_valid_normals = F.normalize(cur_valid_normals, p=2, dim=-1, eps=1e-6)  # Mx3
        cur_view_score = cur_gb_viewdirs * cur_valid_normals  # Mx3
        cur_view_score = torch.abs(torch.sum(cur_view_score, dim=1))  # Mx0 [0, 1.0]
        cur_view_score = torch.pow(cur_view_score, exponent=exp_view)  # view_score * dist_score

        cur_valid_depth = torch.clip(cur_depth[0, cur_valid_mask], 0, 2.0)
        cur_depth_score = 1.0 - cur_valid_depth / 2.0  # 300m = 1.0
        cur_depth_score = torch.clip(cur_depth_score, 0, 1.0)
        cur_depth_score = torch.pow(cur_depth_score, exponent=exp_depth)  # view_score * dist_score

        cur_score = cur_view_score.squeeze() * cur_depth_score.squeeze()
        cur_score = cur_score.reshape(-1, 1, 1).repeat((1, 3, 1)).view(-1, 1)

        # print('[TextureMesh]view_score:{}   depth_score:{}     score:{}'.format(torch.max(cur_view_score), torch.max(cur_depth_score), torch.max(cur_score)))
        cur_valid_vertex_idxs = cur_valid_vertex_idxs.flatten()
        cur_valid_latents = cur_valid_latents.view(-1, latent_channel)

        cur_valid_latents = cur_valid_latents.unsqueeze(1).repeat((1, 3, 1)).view(-1, latent_channel)  # Mx3x3

        cur_valid_latents = cur_valid_latents * cur_score

        # print('cur_valid_sem_image:{}  Colors:{}'.format(cur_valid_image.shape, cur_valid_image[0:5, :]))
        # cur_count = torch.ones((cur_valid_vertex_idxs.shape[0], 1)).to(count)
        # multi_dim_scatter_add(latents, cur_valid_vertex_idxs, cur_valid_latents)
        # multi_dim_scatter_add(weights, cur_valid_vertex_idxs, cur_score)

        latents.index_add_(0, cur_valid_vertex_idxs, cur_valid_latents)
        weights.index_add_(0, cur_valid_vertex_idxs, cur_score)

        del cur_latents

    torch.cuda.empty_cache()
    latents = latents / (weights + 1e-6)
    if cur_render_rast is not None:
        del cur_render_rast

    # knn to fill unseen vertices
    latents = fill_unseen_vertices(planar_vertices * scene_scale, latents, weights)

    latents_sum = torch.sum(torch.abs(latents), dim=1)
    invalid_mask = latents_sum < 1e-5
    print('[texture_mesh]Remove unseen vertice num:{}'.format(torch.sum(invalid_mask)))

    center_mesh.remove_vertices_by_mask(invalid_mask.cpu().numpy())

    # mesh_color = torch.clip((latents[:, :3] + 1) / 2, 0, 1).cpu().numpy()
    # center_mesh.vertex_colors = o3d.utility.Vector3dVector(mesh_color)

    # normal_colors = (latents[:, :3].cpu().numpy() + 1) / 2
    # center_mesh.vertex_colors = o3d.utility.Vector3dVector(normal_colors)
    latents = latents[~invalid_mask]
    latents = latents.to(device=vae.device, dtype=torch.float16).cpu()  # convert to RGB order
    if center_semantics is not None:
        center_semantics = center_semantics[~invalid_mask]
        print('[texture_mesh]latents shape:{}  center_semantics shape:{}'.format(latents.shape, center_semantics.shape))

    # input_planar_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    # input_planar_mesh.triangles = o3d.utility.Vector3iVector(planar_faces.cpu().numpy())
    vertices = np.array(center_mesh.vertices).astype(np.float32)
    faces = np.array(center_mesh.triangles).astype(np.int32)
    save_dict = dict(vertices=vertices, faces=faces, latents=latents, semantics=center_semantics)
    # invalid_face = viewscore_count.cpu().numpy() == 0
    # input_planar_mesh.remove_triangles_by_mask(invalid_face)
    end_time = time.time()
    take_time = end_time - cur_start
    print('[texture_mesh]Latents Shape:{}'.format(latents.shape))
    print('[texture_mesh]Frames:{0}   Time:{1:.2f} '.format(len(input_sample_frames), take_time))
    return save_dict, center_mesh


def mesh_sample(input_vertices, input_faces, input_vertex_feat, input_face_feat, sample_num=1500000):
    vertices = to_numpy(input_vertices)
    faces = to_numpy(input_faces)
    SrcVnum = vertices.shape[0]
    try:
        fid, bc = pcu.sample_mesh_random(vertices, faces, sample_num)
    except:
        fid, bc = pcu.sample_mesh_random(vertices, faces, sample_num - 500000)

    sample_v_feat = to_numpy(input_vertex_feat)
    sample_v_feat = pcu.interpolate_barycentric_coords(faces, fid, bc, sample_v_feat)

    sample_f_feat = to_numpy(input_face_feat)
    sample_f_feat = sample_f_feat[fid]

    new_vertices = pcu.interpolate_barycentric_coords(faces, fid, bc, vertices)
    print('[mesh_sample] SrcVnum:{}   NewNum:{}'.format(SrcVnum, new_vertices.shape[0]))
    return new_vertices, sample_v_feat, sample_f_feat


def process_mesh(input_params):
    input_scene_dir = input_params['scene_dir']
    save_dir = input_params['save_dir']
    num_vox = input_params['num_vox']
    swap_yz = input_params['swap_yz']
    use_ref = input_params['use_ref']
    debug = input_params['debug']
    flux_down_scales = input_params['flux_down_scales']
    use_five_color = input_params['use_five_color']

    vertex_norm_scale = 1.0
    region_len = input_params['region_len']
    scene_len = input_params['scene_len']
    crop_num = input_params['crop_num']

    max_height = region_len / 2.0

    sample_idxs = input_params['sample_idxs']
    height_stride = input_params['height_stride']

    scene_name = os.path.basename(input_scene_dir)
    print('[process_scene_mesh] {}'.format(scene_name))

    save_dir = os.path.join(save_dir, scene_name)

    if os.path.exists(save_dir) and not debug:
        print('[Processed] {}'.format(scene_name))
        return None

    print('[Processing...] {}'.format(scene_name))
    create_full_permissions_dir(save_dir)
    if torch.cuda.is_available():
        device = 'cuda'
    else:
        device = 'cpu'

    cur_start_time = time.time()
    cur_mesh_path = os.path.join(input_scene_dir, 'training_mesh.pkl')
    if not os.path.isfile(cur_mesh_path):
        print('Warning: not exist scene mesh: {}'.format(cur_mesh_path))
        return None

    cur_pose_path = os.path.join(input_scene_dir, 'transforms.json')
    if not os.path.isfile(cur_pose_path):
        return None

    try:
        cur_mesh_dict = torch.load(cur_mesh_path, weights_only=False)  # norm scene scale
        # save_dict = dict(vertices=vertices, faces=faces, colors=colors, semantic_ids=semantic_ids)
    except Exception as e:
        print('Error:Scene Mesh load failed!! {} \n {}'.format(cur_mesh_path, e))
        return None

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

    # if src_semantics is not None:
    #     data, data_count = np.unique(src_semantics, return_counts=True)
    #     print(data, data_count)

    panoptic_vertices = torch.from_numpy(cur_mesh_dict['vertices']).cuda()
    min_corner, max_corner = get_boundingbox_of_vertices(panoptic_vertices)
    print('Scene range: min_corner{}  max_corner{}'.format(min_corner, max_corner))  # global scene range
    # cut_bboxs = get_sub_bbox(min_corner, max_corner, sub_shape=(region_len, region_len))
    if crop_num < 7:
        cut_bboxs = get_central_five_bboxs(min_corner, max_corner, sub_shape=(region_len / scene_scale,
                                                                              region_len / scene_scale))  # norm scene scale
    else:
        cut_bboxs = get_central_nine_bboxs(min_corner, max_corner, scene_len / scene_scale,
                                           sub_shape=(
                                           region_len / scene_scale, region_len / scene_scale))  # norm scene scale

    center_bbox = get_sub_bbox(min_corner, max_corner, sub_shape=(400 / scene_scale, 400 / scene_scale))[
        0]  # norm scene scale

    check_result = check_scene_from_heightmap(cur_mesh, center_bbox, scene_offset, scene_scale)
    if not check_result:
        return None

    cur_sample_frames = sample_pose_by_height(cur_pose_json['frames'], sample_idxs, height_stride, show_log=True)

    mesh_dict, center_mesh = texture_mesh(input_scene_dir, cur_mesh, cur_pose_json, cur_sample_frames,
                                          center_region_len=scene_len, down_scales=flux_down_scales,
                                          use_five_color=use_five_color, src_semantics=src_semantics)
    torch.cuda.empty_cache()
    if mesh_dict is None:
        return None

    # #for visual
    # center_mesh = draw_semantic_colors(mesh_dict['semantics'], center_mesh)
    # cur_save_path = os.path.join(save_dir, '{}_semantics.ply'.format(scene_name))
    # o3d.io.write_triangle_mesh(cur_save_path, center_mesh)
    # print('Semantic Center Mesh Save to: {}'.format(cur_save_path))
    #
    # latents = mesh_dict['latents']
    # # print(torch.max(latents[:, 6:9], dim=0)[0], torch.min(latents[:, :3], dim=0)[0])
    # mesh_color = torch.clip((latents[:, 0:3].float() + 1) / 2, 0, 1).cpu().numpy()
    # center_mesh.vertex_colors = o3d.utility.Vector3dVector(mesh_color)
    # # print('[texture_mesh]center_mesh.vertex_colors  shape:{}  vvertice:{}'.format(np.array(center_mesh.vertex_colors).shape, vertice_data.shape))
    # cur_save_path = os.path.join(save_dir, '{}_rgb.ply'.format(scene_name))
    # o3d.io.write_triangle_mesh(cur_save_path, center_mesh)
    # print('Color Center Mesh Save to: {}'.format(cur_save_path))
    # return None

    center_mesh_latents = mesh_dict['latents'].cuda()
    center_mesh_semantics = mesh_dict['semantics'].cuda()

    if use_ref:
        ref_path_dict, ref_score_dict, ref_idx_dict, ref_pose_dict = compute_refs(cur_pose_json, center_mesh,
                                                                                  cut_bboxs,
                                                                                  device=device)
        if ref_path_dict is None:
            print('compute ref error: {}'.format(scene_name))
            return None

    center_vertices = torch.from_numpy(np.array(center_mesh.vertices)).to(torch.float32).to(device)  # norm scene scale

    save_list = []
    for cur_scene_idx, cur_cut_bbox in enumerate(cut_bboxs):
        if use_ref:
            if cur_scene_idx not in ref_path_dict:
                print('Warning: cur_scene_idx:{} not in ref keys: {}  SceneName:{}'.format(cur_scene_idx,
                                                                                           ref_path_dict.keys(),
                                                                                           scene_name))
                continue

        cur_cut_mesh, cur_vertex_mask = cut_mesh_by_bbox(center_mesh, center_vertices, cur_cut_bbox)  # norm scene scale
        # vertex_mask = ((panoptic_vertices[:, 0] >= cur_cut_bbox[0]) & (panoptic_vertices[:, 0] < cur_cut_bbox[2]) &
        #                (panoptic_vertices[:, 1] >= cur_cut_bbox[1]) & (panoptic_vertices[:, 1] < cur_cut_bbox[3]))

        # cur_panoptic_src_labels = np.array(cur_sub_mesh.vertex_colors, dtype=np.float32)[:, 0]
        cur_sub_vertices = np.array(cur_cut_mesh.vertices)
        if cur_sub_vertices.shape[0] < 2000:
            continue

        cur_max_height = np.max(cur_sub_vertices[:, 2]) * scene_scale
        cur_min_height = np.min(cur_sub_vertices[:, 2]) * scene_scale
        if cur_max_height > max_height or (cur_max_height - cur_min_height) < 5:
            print('Warning: Scene max height is:{}  min height:{}    Limit Height:{}'.format(cur_max_height,
                                                                                             cur_min_height,
                                                                                             max_height))
            continue

        cur_sub_faces = np.array(cur_cut_mesh.triangles)
        cur_sub_latents = center_mesh_latents[cur_vertex_mask]
        cur_sub_semantics = center_mesh_semantics[cur_vertex_mask]
        cur_cut_mesh.compute_triangle_normals()
        cur_sub_f_normals = np.array(cur_cut_mesh.triangle_normals)

        cur_sub_vertices = torch.from_numpy(cur_sub_vertices).to(dtype=torch.float32, device=cur_sub_latents.device)
        cur_sub_vertices, offset, norm_scale, shape_scale = mesh_unit_norm(cur_sub_vertices,
                                                                           shape_scale=vertex_norm_scale)

        cur_sub_normals = compute_vertex_normals(cur_sub_vertices, cur_sub_faces, cur_sub_f_normals)
        # cur_sub_vertices, cur_sub_latents, cur_sub_normals = \
        #     mesh_sample(cur_sub_vertices, input_faces=cur_sub_faces, input_vertex_feat=cur_sub_latents, input_face_feat=cur_sub_f_normals)

        cur_sub_latents = torch.cat([cur_sub_normals, cur_sub_latents], dim=1)
        vox_size = 1.0 * shape_scale / num_vox
        gen = Point2VoxelGPU3d(vsize_xyz=[vox_size, vox_size, vox_size],
                               coors_range_xyz=[0, 0, 0, 1.0, 1.0, 1.0],
                               num_point_features=(3 + cur_sub_latents.shape[1]),
                               max_num_voxels=2000000,
                               max_num_points_per_voxel=8)

        # cur_sub_vertices += (vox_size / 2.0) #remove half-voxel offset, as coords = sp.coord_idxs + 0.5

        cur_vertices_features = torch.cat([cur_sub_vertices, cur_sub_latents], dim=1)
        cur_vertices_features = cur_vertices_features.cpu().numpy()
        cur_vertices_features_tv = tv.from_numpy(cur_vertices_features).cuda()

        # nx5x19, nx3, nx1
        cur_voxel_feats, cur_coord_idxs, cur_num_per_voxel = gen.point_to_voxel_hash(cur_vertices_features_tv,
                                                                                     empty_mean=False)  # 选择points序列中，第一个进入voxel的point作为最终point,不是mean也不是最近邻
        cur_voxel_feats = cur_voxel_feats.cpu().numpy()
        cur_num_per_voxel = cur_num_per_voxel.cpu().numpy()
        cur_coord_idxs = cur_coord_idxs.cpu().numpy()
        print('[VoxelInfo]:RegionLen:{}  VoxelResolution:{}   VoxelNum:{}'.format(region_len, num_vox,
                                                                                  cur_voxel_feats.shape[0]))

        cur_voxel_feats = cur_voxel_feats[:, :, 3:]  # nx5x16
        cur_voxel_feats = np.sum(cur_voxel_feats, axis=1)
        cur_voxel_feats = cur_voxel_feats / cur_num_per_voxel[..., None]
        cur_coord_idxs = cur_coord_idxs[:, [2, 1, 0]].astype(np.uint16)
        cur_voxel_feats = torch.from_numpy(cur_voxel_feats).to(torch.float16)

        if center_mesh_semantics is not None:
            voxel_points = cur_coord_idxs * vox_size
            print('voxel semantic get_knn range:',torch.max(cur_sub_vertices, dim=0)[0], np.max(voxel_points, axis=0))
            _, near_idxs = get_knn(cur_sub_vertices, voxel_points, K=1)  # norm scene scale
            cur_sub_semantics = cur_sub_semantics[near_idxs]
            cur_sub_semantics = cur_sub_semantics.to(torch.uint8).cpu()
        else:
            cur_sub_semantics = None

        if debug:
            cur_min_corner, cur_max_corner = get_boundingbox_of_vertices(cur_sub_vertices)
            print('sub_vertices range:cur_min_corner:{}  cur_max_corner:{}'.format(cur_min_corner,
                                                                                   cur_max_corner))

        # grid = get_grid(cur_sub_vertices, cur_sub_f, vox_size)
        # # normalize xyz to conv-onet scale
        # xyz_norm = grid.grid_to_world(grid.ijk.float()).jdata  # get voxel coords

        cur_save_path = os.path.join(save_dir, 'scene_r{}.pkl'.format(cur_scene_idx))
        save_dict = {
            "grid_idxs": cur_coord_idxs,
            'offset': list(offset),
            "scale": norm_scale.item(),
            "shape_scale": shape_scale,
            'swap_yz': swap_yz,
            'cut_bbox': cur_cut_bbox,
            'scene_offset': scene_offset,
            'scene_scale': scene_scale
        }

        if use_ref:
            save_dict['ref_path'] = ref_path_dict[cur_scene_idx]
            save_dict['ref_score'] = ref_score_dict[cur_scene_idx]
            save_dict['ref_idx'] = ref_idx_dict[cur_scene_idx]
            save_dict['ref_pose'] = ref_pose_dict[cur_scene_idx]
            save_dict['ref_dir'] = input_scene_dir

        save_dict['latents'] = cur_voxel_feats.cpu()
        save_dict['semantics'] = cur_sub_semantics

        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()
        try:
            torch.save(save_dict, cur_save_path)
        except:
            continue

        cur_line = cur_save_path
        save_list.append(cur_line)

    gap_time = time.time() - cur_start_time
    print('mesh_to_voxel time:{0:.2f}'.format(gap_time))
    return save_list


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
    args.add_argument('--region_len', type=int, default=200)
    args = args.parse_args()
    return args


if __name__ == '__main__':
    debug = True
    args = arg_parser()

    if debug:
        save_dir = 'your_dataset_base_dir/trellis/train/grid_flux_hier_debug/'
        base_dirs = [
            'your_dataset_base_dir/video_results',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task3',
        ]
    else:
        save_dir = 'your_dataset_base_dir/trellis/train/grid_flux_hier/'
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

    num_vox = args.num_vox
    process_num = args.process_num
    swap_yz = args.swap_yz > 0
    use_normal = args.use_normal > 0
    use_color = args.use_color > 0
    use_semantic = args.use_semantic > 0
    use_five_color = args.use_five_color > 0
    use_ref = args.use_ref
    num_split = args.num_split
    crop_num = args.crop_num

    norm_scale = args.norm_scale
    region_len = args.region_len
    scene_len = args.scene_len

    max_height = region_len / 2.0

    sample_idxs = [-1, ]
    height_stride = 25 / 300.0  # 20 meters / radius
    flux_down_scales = [1, 2, 4]
    print(
        '[mesh_to_voxel]region_len:{}, num_vox:{} flux_down_scales:{} use_five_color:{}  scene_len:{} max_height:{} crop_num:{}'.format(
            region_len, num_vox,
            flux_down_scales, use_five_color,
            scene_len, max_height, crop_num))
    print('[mesh_to_voxel]Save Path:{}'.format(save_dir))

    save_dir = os.path.join(save_dir, 'tex_scene{}_region{}_vox{}'.format(scene_len,region_len, num_vox))
    create_full_permissions_dir(save_dir)

    val_list = []
    train_list = []
    for cur_idx, cur_task_dir in enumerate(base_dirs):
        print('CurIdx:{}   Total:{} Process: {}'.format(cur_idx, len(base_dirs), cur_task_dir))
        cur_splits = cur_task_dir.split('/')
        if cur_splits[-1] == '/':
            cur_task_name = cur_splits[-2]
        else:
            cur_task_name = cur_splits[-1]
        cur_save_dir = os.path.join(save_dir, cur_task_name)
        create_full_permissions_dir(cur_save_dir)

        cur_scene_dirs = load_dir_to_List(cur_task_dir)
        print('CurIdx:{}   Total:{} Process: {}  Mesh num:{}   Save to:{}'.format(cur_idx, len(base_dirs),
                                                                                  cur_task_name,
                                                                                  len(cur_scene_dirs),
                                                                                  cur_save_dir))

        cur_data_list = []
        for cur_idx, cur_scene_dir in enumerate(cur_scene_dirs[::50]):
            cur_gpu_id = cur_idx % 8
            cur_param_dict = dict(scene_dir=cur_scene_dir, save_dir=cur_save_dir, debug=debug,
                                  num_vox=num_vox, swap_yz=swap_yz, max_height=max_height,
                                  region_len=region_len, scene_len=scene_len,
                                  use_normal=use_normal, use_color=use_color, use_semantic=use_semantic,
                                  use_ref=use_ref, flux_down_scales=flux_down_scales,
                                  sample_idxs=sample_idxs, height_stride=height_stride,
                                  use_five_color=use_five_color, crop_num=crop_num,
                                  norm_scale=norm_scale, gpu_id=cur_gpu_id)

            cur_data_list.append(cur_param_dict)

        random.shuffle(cur_data_list)
        if debug:
            if len(cur_data_list) > 200:
                cur_data_list = cur_data_list[:200]

        for cur_item in cur_data_list:
            process_mesh(cur_item)