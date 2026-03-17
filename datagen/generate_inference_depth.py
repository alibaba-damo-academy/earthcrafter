import os
import multiprocessing as mp
from functools import partial
import json
import cv2
from nvdiffrast_render import NVDiffRasterizerContext

import numpy as np
import torch
from pytorch3d.ops import knn_points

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


def sample_ref_images(ref_dir, ref_poses, img_list, ref_scores, ref_score=15, height_stride=100 / 500):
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

    planar_vertices = to_tensor(cur_mesh_dict['vertices']).to(torch.float32).to(device)
    planar_faces = to_tensor(cur_mesh_dict['faces']).to(device).to(torch.long)
    semantic_ids = to_tensor(cur_mesh_dict['semantic_ids']).to(device).to(torch.long)

    max_h = torch.max(planar_vertices[:, -1]) * 300
    max_h = int(max_h.item())
    # print(planar_vertices.shape, planar_vertices[1, :])

    # Camera intrinsics
    focal = 2041.66146
    cx, cy = render_shape[1] / 2, render_shape[0] / 2

    data_type = torch.float32
    data_list = []
    for cur_idx, cur_c2w in enumerate(ref_pose_c2ws_list):

        cur_render_rast, cur_depth = render_obj.render_scene_mesh(cur_c2w, planar_vertices, planar_faces,
                                                                  return_depth=True)
        if cur_render_rast is None:
            continue

        cur_gb_pos, _ = render_obj.interpolate_one(planar_vertices, cur_render_rast, planar_faces)  # nhw3
        _, cur_h, cur_w, cur_c = cur_gb_pos.shape

        _, cur_near_idxs = get_knn(planar_vertices, cur_gb_pos.view(-1, 3), K=1)  # norm scene scale

        cur_depth = cur_depth.squeeze()
        cur_semantic_map = semantic_ids[cur_near_idxs].view(cur_h, cur_w)
        cur_pix_to_face = cur_render_rast[..., 3:4].to(torch.long).squeeze()
        cur_invalid_mask = cur_pix_to_face == -1
        cur_invalid_mask = cur_invalid_mask.squeeze()
        cur_semantic_map[cur_invalid_mask] = 0
        cur_depth[cur_invalid_mask] = 0


        cur_depth = cur_depth * UINT16_MAX / 2
        cur_depth = torch.clip(cur_depth, 0, UINT16_MAX)
        cur_depth = cur_depth.cpu().numpy().astype(np.uint16)

        cur_src_image_path = ref_path_list[cur_idx]
        cur_frame_name = os.path.split(cur_src_image_path)[-1]
        cur_frame_name = cur_frame_name[:-4]

        cur_scene_dir = os.path.join(input_save_dir, 'h{}_{}'.format(max_h, scene_name))
        os.makedirs(cur_scene_dir, exist_ok=True)

        cur_depth_path = os.path.join(cur_scene_dir, '{}_depth.png'.format(cur_frame_name))
        cv2.imwrite(cur_depth_path, cur_depth)

        cur_semantic_map = cur_semantic_map.cpu().numpy().astype(np.uint8)
        cur_sem_path = os.path.join(cur_scene_dir, '{}_semantic.png'.format(cur_frame_name))
        cv2.imwrite(cur_sem_path, cur_semantic_map)

        cur_rgb_image = cv2.imread(cur_src_image_path)
        cur_rgb_path = os.path.join(cur_scene_dir, '{}_rgb.jpg'.format(cur_frame_name))
        cv2.imwrite(cur_rgb_path, cur_rgb_image)

        cur_pose_path = os.path.join(cur_scene_dir, '{}_pose.pkl'.format(cur_frame_name))
        cur_pose = dict()
        cur_pose['c2w'] = cur_c2w
        cur_pose['fovy'] = cur_pose_json['fovy']
        cur_pose['focal'] = Focal
        cur_pose['name'] = cur_frame_name
        torch.save(cur_pose, cur_pose_path)

        data_list.append(cur_pose_path)

        print('Depth Save to: {}'.format(cur_depth_path))
        print('Semantic Save to: {}'.format(cur_sem_path))
        print('RGB Save to: {}'.format(cur_rgb_path))

        # cur_sem_rgb = colors_claude[cur_semantic_map.to(torch.long), :]
        # cur_sem_rgb = torch.clip(cur_sem_rgb * 255, 0, 255).cpu().numpy().astype(np.uint8)
        # cur_visual_depth = visual_depth(cur_depth, ~cur_invalid_mask).cpu().numpy().astype(np.uint8)
        # cur_visual = np.concatenate([cur_rgb_image, cur_sem_rgb, cur_visual_depth], axis=1)
        #
        # cur_save_path = os.path.join(cur_scene_dir, '{}.jpg'.format(cur_idx))
        # cv2.imwrite(cur_save_path, cur_visual)
        # print('Renders Save to: {}'.format(cur_save_path))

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

    save_dir = 'your_dataset_base_dir/eval_data_stride20/'
    os.makedirs(save_dir, exist_ok=True)

    all_txt = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/val_height_group20_minval8_filtered.lst'

    scene_list = open(all_txt, 'r').readlines()[::20]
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

