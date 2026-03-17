import os
import multiprocessing as mp
from functools import partial
import json
import cv2
from nvdiffrast_render import NVDiffRasterizerContext

import numpy as np
import torch
from pytorch3d.ops import knn_points
import open3d as o3d

UINT16_MAX = 65535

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
Focal = 2041.66146


def to_tensor(input_data, device=None):
    if isinstance(input_data, np.ndarray):
        tensor_data = torch.from_numpy(input_data)
        if device is not None:
            tensor_data = tensor_data.to(device)
        return tensor_data
    if device is not None:
        return input_data.to(device)
    return input_data


def to_numpy(input_data):
    if isinstance(input_data, torch.Tensor):
        return input_data.detach().cpu().numpy()
    return input_data

def write_list(input_path, input_list):
    line_count = 0
    with open(input_path, 'w') as f:
        for cur_line_data in input_list:
            f.write(cur_line_data + '\n')
            line_count += 1


def parser_frames(input_pose_path):
    if not os.path.isfile(input_pose_path):
        print('[parser_region_from_pose]Warning: Pose file not exist: {}'.format(input_pose_path))
        return None

    with open(input_pose_path, "rb") as f:
        json_data = json.load(f)

    return json_data


def get_knn(input_base_vertices, input_query_vertices, scale=1.0, K=1, device='cuda'):
    if isinstance(input_base_vertices, np.ndarray):
        input_base_vertices = torch.from_numpy(input_base_vertices).to(device).to(torch.float32)

    if isinstance(input_query_vertices, np.ndarray):
        input_query_vertices = torch.from_numpy(input_query_vertices).to(device).to(torch.float32)

    base_tensors = input_base_vertices.unsqueeze(0).to(device) * scale  # Shape: (1, N, 3)
    query_tensors = input_query_vertices.unsqueeze(0).to(device) * scale  # Shape: (1, M, 3)
    dist, idx, _ = knn_points(query_tensors, base_tensors, K=K)
    return dist[0], idx[0]


def visual_depth(input_depth_map, input_valid_mask):
    valid_depth = input_depth_map[input_valid_mask]

    min_depth = torch.min(valid_depth)
    max_depth = torch.max(valid_depth)

    # valid_num = np.sum(valid_mask)
    # valid_rate = 100.0 * valid_num / (h * w)
    # print(min_depth, max_depth, valid_num, valid_rate)
    new_image = (input_depth_map - min_depth) / (max_depth - min_depth) * 255
    new_image[~input_valid_mask] = 0
    new_image = torch.clip(new_image, 0, 255)
    new_image = new_image.repeat((1, 1, 3))
    return new_image


def sample_ref_images(ref_dir, ref_poses, img_list, ref_scores, ref_score=15, height_stride=80 / 500):
    # Use a set to keep track of the tried paths
    ref_scores = np.array(ref_scores)
    valid_mask = ref_scores > ref_score
    valid_idxs = np.nonzero(valid_mask)[0].tolist()

    ref_poses = [ref_poses[cur_idx] for cur_idx in valid_idxs]
    img_list = [img_list[cur_idx] for cur_idx in valid_idxs]

    img_list_length = len(img_list)
    # print('[random_load_images]ref_poses:{} img_list:{}'.format(len(ref_poses), img_list[0]))

    sampled_indices = np.arange(0, img_list_length)

    height_set = set()

    pose_list = []
    data_list = []
    for cur_idx in sampled_indices:
        # Get the path from the img_list
        random_path = img_list[cur_idx]
        random_path = os.path.join(ref_dir, random_path)

        cur_ref_pose = ref_poses[cur_idx]

        cur_height = cur_ref_pose[2, 3]
        cur_height_step = int(cur_height // height_stride)
        # print(cur_height_step)
        if cur_height_step in height_set:
            continue

        height_set.add(cur_height_step)
        data_list.append(random_path)
        pose_list.append(cur_ref_pose)

    return data_list, pose_list


def depth_to_points_torch(depth_map, c2w, A):
    """
    Convert depth map to point cloud using PyTorch

    Args:
        depth_map: (H, W) torch tensor of depth values
        c2w: (4, 4) camera to world transformation matrix
        A: (3, 3) camera intrinsic matrix

    Returns:
        points: (N, 3) point cloud in world coordinates
    """

    # Ensure inputs are torch tensors
    if not isinstance(depth_map, torch.Tensor):
        depth_map = torch.from_numpy(depth_map)
    if not isinstance(c2w, torch.Tensor):
        c2w = torch.from_numpy(c2w)
    if not isinstance(A, torch.Tensor):
        A = torch.from_numpy(A)

    # Move to the same device as depth_map
    device = depth_map.device
    c2w = c2w.to(device)
    A = A.to(device)

    # Get image dimensions
    H, W = depth_map.shape

    # Create pixel coordinate grid
    y, x = torch.meshgrid(torch.arange(H, device=device),
                          torch.arange(W, device=device),
                          indexing='ij')

    # Flatten coordinates and depth
    x = x.reshape(-1)
    y = y.reshape(-1)
    z = depth_map.reshape(-1)

    # Convert to homogeneous pixel coordinates
    pixels_homogeneous = torch.stack([x, y, torch.ones_like(x)], dim=0).to(torch.float32)  # (3, N)

    # Convert from pixel coordinates to camera coordinates
    A_inv = torch.inverse(A)
    rays_camera = A_inv @ pixels_homogeneous  # (3, N)

    # Scale rays by depth
    points_camera = rays_camera * z[None, :]  # (3, N)

    # Convert to homogeneous coordinates
    points_camera_homogeneous = torch.cat([
        points_camera,
        torch.ones_like(z)[None, :]
    ], dim=0)  # (4, N)

    # Transform to world coordinates
    points_world_homogeneous = c2w @ points_camera_homogeneous  # (4, N)

    # Convert from homogeneous coordinates to 3D points
    points_world = points_world_homogeneous[:3, :].T  # (N, 3)

    # Remove points with zero or invalid depth
    mask = z > 0
    points_world = points_world[mask]

    return points_world


def depth_to_pointcloud(depth_map, c2w, focal):
    """
    Generate a point cloud from depth map and image map.

    Args:
        depth_map (torch.Tensor): Depth map of shape (H, W).
        image_map (torch.Tensor): Image map of shape (H, W, C).
        focal (float): Focal length of the camera.
        cx (float): Camera center x-coordinate (usually width / 2).
        cy (float): Camera center y-coordinate (usually height / 2).

    Returns:
        point_cloud (torch.Tensor): Point cloud of shape (N, 3) where N is the number of valid points.
    """

    # Get the size of the depth map / image
    H, W = depth_map.shape
    cx, cy = W / 2.0, H / 2.0
    # Create a grid of (x, y) coordinates

    x_grid, y_grid = torch.meshgrid(torch.arange(W, device=depth_map.device), torch.arange(H, device=depth_map.device))
    x_grid = x_grid.t()  # Transpose to have shape (H, W)
    y_grid = y_grid.t()  # Transpose to have shape (H, W)

    # Calculate 3D coordinates
    Z = depth_map
    X = (x_grid - cx) * Z / focal
    Y = (y_grid - cy) * Z / focal
    # Y = -(y_grid - cy) * Z / focal

    # Stack to create point cloud
    points_camera = torch.stack((X, Y, Z), dim=-1)  # Shape (H, W, 3)
    # points_camera = torch.stack((X, Y, -Z), dim=-1)  # Shape (H, W, 3)

    points_camera = points_camera

    # Flatten point cloud and filter out points with zero depth
    points_camera = points_camera.view(-1, 3)

    points_camera = torch.cat([points_camera, torch.ones(points_camera.shape[0], 1, device=points_camera.device)],
                              dim=-1)  # Shape (N, 4)
    points_world = (c2w @ points_camera.t()).t()[:, :3]  # Shape (N, 3)

    valid_points_mask = (Z.view(-1) > 0)


    return points_world, valid_points_mask


def bin_count(input_points, num_bins=10):
    for cur_idx in range(input_points.shape[1]):
        cur_values = input_points[:, cur_idx]
        # Define the range for bins
        cur_min_value = cur_values.min().item()
        cur_max_value = cur_values.max().item()
        cur_diff = cur_max_value - cur_min_value
        bin_counts = torch.histc(cur_values, bins=num_bins, min=cur_min_value, max=cur_max_value)
        print('[bin_count]Idx:{}  MinValue:{}   MaxValue:{}  Diff:{}'.format(cur_idx, cur_min_value, cur_max_value, cur_diff))
        print(bin_counts)


def save_points_to_obj(points, colors, filename):
    """
    Saves the given points and their colors to an OBJ file using Open3D.

    Parameters:
    - points (np.ndarray): A (N, 3) array of 3D points.
    - colors (np.ndarray): A (N, 3) array of RGB colors, values between 0 and 1.
    - filename (str): The output OBJ filename.
    """
    if not isinstance(points, np.ndarray) or not isinstance(colors, np.ndarray):
        points = to_numpy(points)
        colors = to_numpy(colors)

    if points.shape[1] != 3 or colors.shape[1] != 3:
        raise ValueError("Points and colors must have shape (N, 3).")

    if points.shape[0] != colors.shape[0]:
        raise ValueError("Points and colors must have the same number of elements.")

    # Create an Open3D PointCloud object
    pcd = o3d.geometry.PointCloud()

    # Assign points
    pcd.points = o3d.utility.Vector3dVector(points)

    # Assign colors
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Save to OBJ
    success = o3d.io.write_point_cloud(filename, pcd)

    if not success:
        raise IOError(f"Failed to write point cloud to {filename}")
    else:
        print(f"Successfully saved point cloud to {filename}")


def process_line(input_line, input_save_dir, colors_claude):
    voxel_path, scene_dir = input_line

    cur_mesh_path = os.path.join(scene_dir, 'training_mesh.pkl')
    if not os.path.isfile(cur_mesh_path):
        print('Warning: not exist scene mesh: {}'.format(cur_mesh_path))
        return None

    scene_name = os.path.split(scene_dir)[-1]
    cur_pose_path = os.path.join(scene_dir, 'transforms.json')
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

    if torch.cuda.is_available():
        # gpu_id = np.random.randint(0, 7, (1,))[0]
        # torch.cuda.set_device(0)
        device = 'cuda'
    else:
        device = 'cpu'

    voxel_data = torch.load(voxel_path, weights_only=False, map_location='cpu')

    ref_names = voxel_data['ref_path']
    ref_poses = voxel_data['ref_pose']
    ref_scores = voxel_data['ref_score']

    ref_path_list, ref_pose_c2ws_list = sample_ref_images(voxel_data['ref_dir'], ref_poses, ref_names, ref_scores)

    render_shape = (cur_pose_json['h'], cur_pose_json['w'])
    render_obj = NVDiffRasterizerContext('cuda', device, render_shape=render_shape, fov_deg=cur_pose_json['fovy'])

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(to_numpy(cur_mesh_dict['vertices']))
    mesh.triangles = o3d.utility.Vector3iVector(to_numpy(cur_mesh_dict['faces']))
    mesh.vertex_colors = o3d.utility.Vector3dVector(to_numpy(cur_mesh_dict['colors'])/255.0)

    planar_vertices = to_tensor(cur_mesh_dict['vertices']).to(torch.float32).to(device)
    planar_faces = to_tensor(cur_mesh_dict['faces']).to(device).to(torch.long)
    colors = to_tensor(cur_mesh_dict['colors']/255.0).to(device).to(torch.float32)
    print(torch.min(colors), torch.max(colors))

    max_h = torch.max(planar_vertices[:, -1]) * 300
    max_h = int(max_h.item())
    # print(planar_vertices.shape, planar_vertices[1, :])

    # Camera intrinsics
    focal = 2041.66146
    data_type = torch.float32
    data_list = []
    for cur_idx, cur_c2w in enumerate(ref_pose_c2ws_list):

        cur_render_rast, cur_depth = render_obj.render_scene_mesh(cur_c2w, planar_vertices, planar_faces,
                                                                  return_depth=True)
        if cur_render_rast is None:
            continue

        cur_gb_pos, _ = render_obj.interpolate_one(planar_vertices, cur_render_rast, planar_faces)  # nhw3
        cur_colors, _ = render_obj.interpolate_one(colors, cur_render_rast, planar_faces)  # nhw3
        _, cur_h, cur_w, cur_c = cur_gb_pos.shape

        cur_pix_to_face = cur_render_rast[..., 3:4].to(torch.long).squeeze() - 1
        cur_valid_mask = cur_pix_to_face > -1
        cur_valid_mask = cur_valid_mask.squeeze()

        cur_valid_face_idxs = cur_pix_to_face[cur_valid_mask]

        face_mask = torch.ones((planar_faces.shape[0], 1), dtype=torch.int32, device=device)
        face_mask[cur_valid_face_idxs, :] = 0
        
        cur_depth = cur_depth.squeeze()
        cur_c2w = to_tensor(cur_c2w, device).to(data_type)
        cur_c2w[:3, 1:3] *= -1
        cur_map_points, _ = depth_to_pointcloud(cur_depth.to(data_type), cur_c2w, focal)
        cur_valid_mask = cur_valid_mask.flatten()
        cur_map_points = cur_map_points[cur_valid_mask, :]
        cur_colors = cur_colors.view(-1, 3)[cur_valid_mask, :]

        cur_src_image_path = ref_path_list[cur_idx]
        cur_frame_name = os.path.split(cur_src_image_path)[-1]
        cur_frame_name = cur_frame_name[:-4]

        # cur_mesh_path = os.path.join(input_save_dir, '{}_mesh.obj'.format(cur_frame_name))
        # o3d.io.write_triangle_mesh(cur_mesh_path, mesh)

        cur_pointcloud_path = os.path.join(input_save_dir, '{}_pointcloud.ply'.format(cur_frame_name))
        save_points_to_obj(cur_map_points, cur_colors, cur_pointcloud_path)

        if cur_idx > 2:
            break

    return data_list


if __name__ == '__main__':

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

    base_dir_dict = {}
    for cur_base_dir in base_dirs:
        cur_dir_name = os.path.split(cur_base_dir)[1]
        base_dir_dict[cur_dir_name] = cur_base_dir

    save_dir = 'your_dataset_base_dir/eval_data_mesh/'
    os.makedirs(save_dir, exist_ok=True)

    all_txt = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/val_height_group20_minval8_filtered.lst'

    scene_list = open(all_txt, 'r').readlines()[::-100]
    print('TotalSceneNum:{}'.format(len(scene_list)))

    mesh_list = []
    for cur_line in scene_list:
        cur_voxel_path = cur_line.strip().split(',')[0]

        cur_path_split = cur_voxel_path.split('/')

        cur_task_name = cur_path_split[9]
        cur_scene_name = cur_path_split[10]

        cur_mesh_dir = os.path.join(base_dir_dict[cur_task_name], cur_scene_name)
        mesh_list.append((cur_voxel_path, cur_mesh_dir))

    total_count = len(mesh_list)
    # Create a pool of workers

    colors_claude = colors_claude.cuda()

    image_save_dir = os.path.join(save_dir, 'images')
    txt_save_path = os.path.join(save_dir, 'eval_info.txt')

    os.makedirs(image_save_dir, exist_ok=True)

    all_results = []
    for cur_count, cur_data in enumerate(mesh_list):
        cur_data = process_line(cur_data, image_save_dir, colors_claude)
        if cur_data is not None:
            all_results.extend(cur_data)

        if cur_count % 40 == 0:
            print('CudIdx:{}  Total:{}'.format(cur_count, len(mesh_list)))

    write_list(txt_save_path, all_results)
    # print('TotalScene:{}  SemantcCounts:{}'.format(total_count, count_vec))


