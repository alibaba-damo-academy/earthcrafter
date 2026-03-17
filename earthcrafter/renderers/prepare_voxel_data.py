import copy
import random
import sys
import cv2

import os
import json
import numpy as np
from tqdm import tqdm
import torch
import fvdb
import argparse
from functools import partial


SEMANTIC_TREE_GRASS_RATE = 0.85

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
        cur_mesh_path = os.path.join(cur_scene_dir, 'latent_mesh.pkl')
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

    return [input_center[0] - half_x, input_center[1] - half_y, input_center[0] + half_x, input_center[1] + half_y]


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


def get_knn(input_base_vertices, input_query_vertices, scale=1.0, device='cuda'):
    if isinstance(input_base_vertices, np.ndarray):
        input_base_vertices = torch.from_numpy(input_base_vertices).to(device).to(torch.float32)

    if isinstance(input_query_vertices, np.ndarray):
        input_query_vertices = torch.from_numpy(input_query_vertices).to(device).to(torch.float32)

    base_tensors = input_base_vertices.unsqueeze(0).to(device) * scale  # Shape: (1, N, 3)
    query_tensors = input_query_vertices.unsqueeze(0).to(device) * scale  # Shape: (1, M, 3)
    dist, idx, _ = knn_points(query_tensors, base_tensors, K=1)
    return dist[0, :, 0], idx[0, :, 0]


def cut_mesh_by_bbox(input_mesh, input_vertices, input_bbox):
    new_mesh = copy.deepcopy(input_mesh)

    vertex_mask = ((input_vertices[:, 0] >= input_bbox[0]) & (input_vertices[:, 0] < input_bbox[2]) &
                   (input_vertices[:, 1] >= input_bbox[1]) & (input_vertices[:, 1] < input_bbox[3]))

    if isinstance(vertex_mask, torch.Tensor):
        vertex_mask = vertex_mask.cpu().numpy()

    new_mesh.remove_vertices_by_mask(~vertex_mask)
    return new_mesh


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

    #map mesh_grid_idxs to range [0-1], next map to x-range or y-range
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


def filter_extreme_values(arr, percent=2):
    # Make sure arr is a numpy array
    arr = np.asarray(arr)

    # Flatten the array to ensure it is 1-D for percentile calculation
    flat_arr = arr.flatten()

    # Calculate the threshold values for the smallest and largest 1%
    lower_threshold = np.percentile(flat_arr, percent)
    upper_threshold = np.percentile(flat_arr, 100 - percent)

    # Filter the array
    filtered_flat_arr = flat_arr[(flat_arr > lower_threshold) & (flat_arr < upper_threshold)]

    # Reshape the filtered array back to 2D (m, 1) if needed
    filtered_arr = filtered_flat_arr.reshape(-1, )

    return filtered_arr


def mesh_unit_norm(verts, shape_scale=0.9):
    max_values = verts.max(0)[0]
    min_values = verts.min(0)[0]
    verts = verts - min_values

    norm_scale = (max_values - min_values).max()
    verts = verts / norm_scale
    verts = verts * shape_scale
    print('[mesh_unit_norm]Min:{}  Max:{}'.format(torch.min(verts), torch.max(verts)))
    return verts, min_values, norm_scale, shape_scale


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
            fvdb.JaggedTensor(input_points), voxel_sizes=target_voxel_size, origins=[target_voxel_size / 2.0] * 3)
    elif num_vox == 16:
        # splatting
        # target_voxel_size = 0.08
        target_grid = fvdb.sparse_grid_from_nearest_voxels_to_points(
            fvdb.JaggedTensor(input_points), voxel_sizes=target_voxel_size, origins=[target_voxel_size / 2.0] * 3)
    elif num_vox == 128:
        # splatting
        # target_voxel_size = 0.01
        target_grid = fvdb.sparse_grid_from_points(
            fvdb.JaggedTensor(input_points), voxel_sizes=target_voxel_size, origins=[target_voxel_size / 2.0] * 3)
    elif num_vox == 256:
        # target_voxel_size = 0.005
        target_grid = fvdb.sparse_grid_from_points(
            fvdb.JaggedTensor(input_points), voxel_sizes=target_voxel_size, origins=[target_voxel_size / 2.0] * 3)
    elif num_vox == 1024:
        # target_voxel_size = 0.00125
        target_grid = fvdb.sparse_grid_from_points(
            fvdb.JaggedTensor(input_points), voxel_sizes=target_voxel_size, origins=[target_voxel_size / 2.0] * 3)
    else:
        raise NotImplementedError

    return target_grid


def get_frame_vertice_idxs(input_json, vertices, faces, device):
    scene_offset = input_json['scene_offset']
    scene_scale = input_json['scene_scale']
    vertices[:, 0] -= scene_offset[0]
    vertices[:, 1] -= scene_offset[1]
    vertices[:, 2] -= scene_offset[2]
    vertices /= scene_scale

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
        print('[region_match]cur_region_idx:{}  region sum:{}'.format(cur_region_idx, region_sum_dict[cur_region_idx]))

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

    src_vertice_num = np.array(panoptic_mesh.vertices).shape[0]
    voxel_size = 4.0
    panoptic_mesh = panoptic_mesh.simplify_vertex_clustering(voxel_size=voxel_size,
                                                             contraction=o3d.geometry.SimplificationContraction.Average)

    panoptic_vertices = torch.from_numpy(np.array(panoptic_mesh.vertices)).to(device).to(torch.float32)
    panoptic_faces = torch.from_numpy(np.array(panoptic_mesh.triangles)).to(device)
    new_vertice_num = panoptic_vertices.shape[0]
    print('[Mesh Simplify]src_vertice_num:{}   new_vertice_num:{}'.format(src_vertice_num, new_vertice_num))
    torch.cuda.empty_cache()

    region_mask_dict = {}
    for cur_scene_idx, cur_cut_bbox in enumerate(cut_bboxs):
        cur_vertex_mask = ((panoptic_vertices[:, 0] >= cur_cut_bbox[0]) & (panoptic_vertices[:, 0] < cur_cut_bbox[2]) &
                           (panoptic_vertices[:, 1] >= cur_cut_bbox[1]) & (panoptic_vertices[:, 1] < cur_cut_bbox[3]))

        region_mask_dict[cur_scene_idx] = cur_vertex_mask

    frame_vertices_dict = get_frame_vertice_idxs(pose_json, panoptic_vertices, panoptic_faces, device=device)
    if frame_vertices_dict is None:
        return None, None, None, None

    ref_path_dict, ref_score_dict, ref_idx_dict, ref_pose_dict = region_match(region_mask_dict, frame_vertices_dict,
                                                                              pose_json)
    return ref_path_dict, ref_score_dict, ref_idx_dict, ref_pose_dict


def check_scene_from_building(input_mesh, semantic_ids, center_bbox, scene_dir=None, frame_list=None):
    temp_mesh = copy.deepcopy(input_mesh)
    semantic_ids = semantic_ids.cpu().numpy().copy() / 255.0
    semantic_texture = np.stack([semantic_ids, semantic_ids, semantic_ids], axis=-1)
    temp_mesh.vertex_colors = o3d.utility.Vector3dVector(semantic_texture)

    center_mesh = cut_mesh_by_bbox(temp_mesh, np.array(temp_mesh.vertices), center_bbox)
    center_mesh_colors = np.array(center_mesh.vertex_colors)
    # print('[center_mesh_colors]src num:{} vertice count:{}'.format(semantic_ids.shape[0], center_mesh_colors.shape[0]))

    texture_colors = np.array(center_mesh_colors[:, 0] * 255).astype(np.uint8)

    none_building_mask = texture_colors < 15

    building_mesh = copy.deepcopy(center_mesh)
    building_mesh.remove_vertices_by_mask(none_building_mask)
    building_vertices = np.array(building_mesh.vertices)
    last_path = os.path.join(scene_dir, frame_list[-1]['file_path'])

    if building_vertices.shape[0] > 9000:
        z_coords = building_vertices[:, 2]
        z_coords = filter_extreme_values(z_coords)

        build_max, build_min, build_mean = np.max(z_coords), np.min(z_coords), np.mean(z_coords)

        if build_max - build_mean < 6.0 and build_max < 9.0:
            print('[Building]Max:{}  Min:{}  Mean:{}  Count:{}'.format(build_max, build_min, build_mean,
                                                                       z_coords.shape[0]))
            print('[Warning] Invalid aerial source name: {}'.format(last_path))
            return False
        else:
            return True

    none_tree_mask = texture_colors != 2
    tree_mesh = copy.deepcopy(center_mesh)
    tree_mesh.remove_vertices_by_mask(none_tree_mask)
    tree_vertices = np.array(tree_mesh.vertices)

    if tree_vertices.shape[0] > 9000:
        tree_coords = tree_vertices[:, 2]
        tree_coords = filter_extreme_values(tree_coords)
        tree_max, tree_min, tree_mean = np.max(tree_coords), np.min(tree_coords), np.mean(tree_coords)
        if tree_max - tree_mean < 5.0 and tree_max < 9.0:
            print('[Tree]Max:{}  Min:{}  Mean:{}  Count:{}'.format(tree_max, tree_min, tree_mean, tree_coords.shape[0]))
            print('[Warning] Invalid aerial source name: {}'.format(last_path))
            return False
        else:
            return True

    return False


def cal_image_gradients(input_image):
    x = cv2.Sobel(input_image, cv2.CV_16S, 1, 0)
    y = cv2.Sobel(input_image, cv2.CV_16S, 0, 1)
    absX = cv2.convertScaleAbs(x)
    absY = cv2.convertScaleAbs(y)
    gradient_map = cv2.addWeighted(absX, 0.5, absY, 0.5, 0)
    return gradient_map


def check_scene_from_heightmap(input_mesh, center_bbox, scene_dir=None, frame_list=None):
    temp_mesh = copy.deepcopy(input_mesh)

    center_mesh = cut_mesh_by_bbox(temp_mesh, np.array(temp_mesh.vertices), center_bbox)

    height_map = get_height_map(center_mesh, camera_height=500)

    temp_save_dir = './visuals/height/'
    os.makedirs(temp_save_dir, exist_ok=True)
    height_path = os.path.join(temp_save_dir, '{}.jpg'.format(os.path.basename(scene_dir)))
    cv2.imwrite(height_path, height_map)

    gradient_map = cal_image_gradients(height_map)
    max_grad = np.percentile(gradient_map, 98)
    mean_grad = np.mean(gradient_map)
    last_path = os.path.join(scene_dir, frame_list[-1]['file_path'])
    if max_grad < 20 or mean_grad < 2.0:
        # print('\n')
        # print('[Height Map]: {}'.format(height_path))
        # print('[check_scene_from_heightmap]max_grad:{}  mean_grad:{} last_path: {}'.format(max_grad, mean_grad, last_path))
        # print('\n')
        return False

    return True


def process_mesh(input_params):
    input_scene_dir = input_params['scene_dir']
    save_dir = input_params['save_dir']
    num_vox = input_params['num_vox']
    swap_yz = input_params['swap_yz']
    use_normal = input_params['use_normal']
    use_color = input_params['use_color']
    use_semantic = input_params['use_semantic']
    use_ref = input_params['use_ref']
    debug = input_params['debug']
    gpu_id = input_params['gpu_id']

    vertex_norm_scale = input_params['norm_scale']
    max_height = input_params['max_height']
    region_len = input_params['region_len']

    scene_name = os.path.basename(input_scene_dir)
    print('[process_scene_mesh] {}'.format(scene_name))

    save_dir = os.path.join(save_dir, scene_name)

    if os.path.exists(save_dir) and not debug:
        save_list = []
        for i in range(9):
            cur_save_path = os.path.join(save_dir, 'scene_r{}.pkl'.format(i))
            if os.path.isfile(cur_save_path):
                cur_line = cur_save_path
                save_list.append(cur_line)
        return save_list

    create_full_permissions_dir(save_dir)
    if torch.cuda.is_available():
        gpu_id = 0 if debug else gpu_id
        torch.cuda.set_device(gpu_id)
        device = 'cuda'
    else:
        device = 'cpu'

    vox_size = 1.0 / num_vox

    latent_path = os.path.join(input_scene_dir, 'latent_mesh.pkl')
    try:
        mesh_dict = torch.load(latent_path)
    except Exception as e:
        print('[voxel_latent]Warning: Load panoptic Mesh Failed: {}'.format(latent_path))
        return None

    torch.cuda.empty_cache()

    pose_path = os.path.join(input_scene_dir, 'transforms.json')
    try:
        with open(pose_path, "rb") as f:
            pose_json = json.load(f)
    except Exception as e:
        print('[load pose]Load Json error: {}'.format(pose_path))
        print(e)
        return None

    scene_offset = pose_json['scene_offset']
    scene_scale = pose_json['scene_scale']

    panoptic_vertices = torch.from_numpy(mesh_dict['vertices']).cuda()

    panoptic_vertices *= scene_scale
    panoptic_vertices[:, 0] += scene_offset[0]
    panoptic_vertices[:, 1] += scene_offset[1]
    panoptic_vertices[:, 2] += scene_offset[2]

    global_latents = mesh_dict['latents'].cuda()
    # colors = torch.from_numpy(mesh_dict['colors'] / 255.0).cuda()
    # semantic_ids = torch.from_numpy(mesh_dict['semantic_id']).cuda()
    # save_dict = dict(vertices=vertices, faces=faces, latents=latents)

    panoptic_mesh = o3d.geometry.TriangleMesh()
    panoptic_mesh.vertices = o3d.utility.Vector3dVector(panoptic_vertices.cpu().numpy())
    panoptic_mesh.triangles = o3d.utility.Vector3iVector(mesh_dict['faces'])
    # panoptic_mesh.vertex_colors = o3d.utility.Vector3dVector(mesh_dict['latents'])

    min_corner, max_corner = get_boundingbox_of_vertices(panoptic_vertices)
    print('Scene range: min_corner{}  max_corner{}'.format(min_corner, max_corner))
    cut_bboxs = get_sub_bbox(min_corner, max_corner, sub_shape=(region_len, region_len))

    center_bbox = get_sub_bbox(min_corner, max_corner, sub_shape=(400, 400))[0]

    print('[scene_name]: {}'.format(scene_name))
    check_result = check_scene_from_heightmap(panoptic_mesh, center_bbox, scene_dir=input_scene_dir, frame_list=pose_json['frames'])
    if not check_result:
        return None

    if use_ref:
        ref_path_dict, ref_score_dict, ref_idx_dict, ref_pose_dict = compute_refs(pose_json, panoptic_mesh, cut_bboxs,
                                                                                  device=device)
        if ref_path_dict is None:
            print('compute ref error: {}'.format(scene_name))
            return None

    save_list = []
    for cur_scene_idx, cur_cut_bbox in enumerate(cut_bboxs):
        if use_ref:
            if cur_scene_idx not in ref_path_dict:
                print('Warning: cur_scene_idx:{} not in ref keys: {}  SceneName:{}'.format(cur_scene_idx,
                                                                                           ref_path_dict.keys(),
                                                                                           scene_name))
                continue

        cur_sub_mesh = cut_mesh_by_bbox(panoptic_mesh, panoptic_vertices, cur_cut_bbox)

        # cur_panoptic_src_labels = np.array(cur_sub_mesh.vertex_colors, dtype=np.float32)[:, 0]
        cur_sub_src_vertices = np.array(cur_sub_mesh.vertices, dtype=np.float32)

        cur_sub_mesh = cur_sub_mesh.subdivide_midpoint(number_of_iterations=1)
        cur_sub_vertices = np.array(cur_sub_mesh.vertices, dtype=np.float32)
        print('[mesh subdivide]SrcVertex Num:{}   NewVertex Num:{}'.format(cur_sub_src_vertices.shape[0],
                                                                           cur_sub_vertices.shape[0]))
        if cur_sub_vertices.shape[0] < 2000:
            continue

        cur_max_height = np.max(cur_sub_vertices[:, 2])
        cur_min_height = np.min(cur_sub_vertices[:, 2])
        if cur_max_height > max_height or (cur_max_height - cur_min_height) < 5:
            print('Warning: Scene max height is:{}  min height:{}    Limit Height:{}'.format(cur_max_height,
                                                                                             cur_min_height,
                                                                                             max_height))
            continue

        cur_sub_f = np.array(cur_sub_mesh.triangles)
        cur_dist, cur_idx = get_knn(panoptic_vertices, cur_sub_vertices)
        cur_latents = global_latents[cur_idx]

        # cur_vertices[:, 2] = np.clip(cur_vertices[:, 2], -100, max_height)
        cur_sub_vertices, offset, norm_scale, shape_scale = mesh_unit_norm(cur_sub_vertices,
                                                                           shape_scale=vertex_norm_scale)

        if debug:
            cur_min_corner, cur_max_corner = get_boundingbox_of_vertices(cur_sub_vertices)
            print('sub_vertices range:cur_min_corner:{}  cur_max_corner:{}'.format(cur_min_corner, cur_max_corner))

        if swap_yz:
            v_x = cur_sub_vertices[:, 0]
            v_y = cur_sub_vertices[:, 1]
            v_z = cur_sub_vertices[:, 2]
            cur_sub_vertices = np.stack([v_x, v_z, v_y], axis=-1)

        grid = get_grid(cur_sub_vertices, cur_sub_f, vox_size)

        # normalize xyz to conv-onet scale
        xyz_norm = grid.grid_to_world(grid.ijk.float()).jdata  # get voxel coords

        if debug:
            cur_min_corner, cur_max_corner = get_boundingbox_of_vertices(xyz_norm)
            print('xyz_norm range:cur_min_corner:{}  cur_max_corner:{}'.format(cur_min_corner, cur_max_corner))

            cur_min_corner, cur_max_corner = get_boundingbox_of_vertices(grid.ijk.jdata)
            print('Grid IJK Limit range:cur_min_corner:{}  cur_max_corner:{}'.format(cur_min_corner, cur_max_corner))

        cur_save_path = os.path.join(save_dir, 'scene_r{}.pkl'.format(cur_scene_idx))
        save_dict = {
            "grid_idxs": grid.ijk.jdata.to("cpu"),
            # "ref_xyz": ref_xyz.cpu(),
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

        cur_dist, cur_idx = get_knn(cur_sub_vertices, xyz_norm)
        # get target normal
        cur_latents = cur_latents[cur_idx, :]
        save_dict['latents'] = cur_latents.cpu()

        del grid
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()
        try:
            torch.save(save_dict, cur_save_path)
        except:
            continue

        cur_line = cur_save_path
        save_list.append(cur_line)
    return save_list


def process_refs(data_list, num_processes=4):
    # Create a pool of worker processes
    pool = Pool(processes=num_processes)

    # Partial function to fix the some_parameter argument
    process_func = partial(process_mesh, )

    # Use map to apply the function to all items in data_list
    results = pool.map(process_func, data_list)

    # Close the pool and wait for all processes to finish
    pool.close()
    pool.join()

    return results


def arg_parser():
    args = argparse.ArgumentParser()
    args.add_argument('--num_vox', type=int, required=True)
    args.add_argument('--num_split', type=int, default=50)
    args.add_argument('--process_num', type=int, default=16)
    args.add_argument('--swap_yz', type=int, default=0)
    args.add_argument('--use_normal', type=int, default=0)
    args.add_argument('--use_color', type=int, default=0)
    args.add_argument('--use_semantic', type=int, default=0)
    args.add_argument('--use_ref', type=int, default=1)
    args.add_argument('--norm_scale', type=float, default=0.95)
    args.add_argument('--region_len', type=int, required=True)
    args = args.parse_args()
    return args


if __name__ == '__main__':
    debug = False
    args = arg_parser()

    if debug:
        save_dir = 'your_dataset_base_dir/trellis/debug/grid_flux/'
        base_dirs = [
            'your_dataset_base_dir/video_results',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task3',
        ]
    else:
        save_dir = 'your_dataset_base_dir/trellis/train/grid_flux/'
        base_dirs = [
            'your_dataset_base_dir/video_results',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task3',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task2',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task5',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task6',
        ]

    num_vox = args.num_vox
    process_num = args.process_num
    swap_yz = args.swap_yz > 0
    use_normal = args.use_normal > 0
    use_color = args.use_color > 0
    use_semantic = args.use_semantic > 0
    use_ref = args.use_ref
    num_split = args.num_split
    norm_scale = args.norm_scale
    region_len = args.region_len
    max_height = region_len / 2.0

    print(
        '[BuildingParam]num_vox:{}, swap_yz:{} use_normal:{}  num_split:{}  norm_scale:{} max_height:{}'.format(num_vox,
                                                                                                                swap_yz,
                                                                                                                use_normal,
                                                                                                                num_split,
                                                                                                                norm_scale,
                                                                                                                max_height))
    print('[BuildingParam]Save Path:{}'.format(save_dir))

    save_dir = os.path.join(save_dir, "%s" % str(num_vox))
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
        print('CurIdx:{}   Total:{} Process: {}  Mesh num:{}   Save to:{}'.format(cur_idx, len(base_dirs), cur_task_name,
                                                                                  len(cur_scene_dirs), cur_save_dir))

        cur_scene_dirs = cur_scene_dirs[:100]

        cur_val_list = []
        cur_train_list = []
        for cur_idx, cur_scene_dir in enumerate(cur_scene_dirs):

            cur_gpu_id = cur_idx % 8
            cur_param_dict = dict(scene_dir=cur_scene_dir, save_dir=cur_save_dir, debug=debug,
                                  num_vox=num_vox, swap_yz=swap_yz, max_height=max_height, region_len=region_len,
                                  use_normal=use_normal, use_color=use_color, use_semantic=use_semantic,
                                  use_ref=use_ref,
                                  norm_scale=norm_scale, gpu_id=cur_gpu_id)

            if cur_idx % args.num_split == 0:
                cur_val_list.append(cur_param_dict)
            else:
                cur_train_list.append(cur_param_dict)

        random.shuffle(cur_val_list)
        random.shuffle(cur_train_list)
        if debug:
            if len(cur_val_list) > 0:
                process_mesh(cur_val_list[-1])

            if len(cur_train_list) > 200:
                cur_train_list = cur_train_list[:200]

            for cur_item in cur_train_list:
                process_mesh(cur_item)
        else:
            val_results = process_refs(cur_val_list, num_processes=process_num)
            train_results = process_refs(cur_train_list, num_processes=process_num)
            val_results = results_to_list(val_results)
            train_results = results_to_list(train_results)

            val_list.extend(val_results)
            train_list.extend(train_results)

    train_txt_path = os.path.join(save_dir, 'train_{}.lst'.format(num_vox))
    val_txt_path = os.path.join(save_dir, 'val_{}.lst'.format(num_vox))
    test_txt_path = os.path.join(save_dir, 'test_{}.lst'.format(num_vox))
    write_list(train_txt_path, train_list)
    write_list(val_txt_path, val_list)
    write_list(test_txt_path, val_list)

