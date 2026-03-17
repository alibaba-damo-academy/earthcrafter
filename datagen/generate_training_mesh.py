import copy
import os
import sys
import random
pth = '/'.join(sys.path[0].split('/')[:-1])
sys.path.insert(0, pth)
import math
import logging
import argparse
import json
import time
import cv2
import torch
import numpy as np
from PIL import Image
import open3d as o3d
from pytorch3d.ops import knn_points
from utils.basic_utils import *
import torch.nn.functional as F
from pymeshfix._meshfix import PyTMesh
from utils.nvdiffrast_render import NVDiffRasterizerContext
from utils.sample_utils import sample_pose_by_height
from utils.lift_utils import create_3d_bbox_faces
from utils.mesh_utils import *
from utils.building_parser_utils import *


logger = logging.getLogger(__name__)

COLORS = [[128, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128],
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

mapping_dict = {0: 1,  #'agriculture filed' 耕地
                1: 2,  #'woodland', ；林地
                2: 3,  #'grassland', 草地
                3: 15,  #'building', 建筑物
                4: 5,  #'road', 道路
                5: 6,  #'excavated land' 人工裸地
                6: 6,  #'bare land' 自然裸地
                7: 7,  #'water' 水

                8: 6,  # 'pavement', 硬化地表
                9: 0,  # 'ship', 船
                10: 0,  # 'storage tank', 油罐
                11: 8,  # 'baseball diamond' 棒球场
                12: 9,  # 'tennis court' 网球场
                13: 10,  # 'basketball court' 篮球场
                14: 11,  # ''ground track field', 田径场
                15: 12,  # 'bridge' 桥梁

                16: 0,  # 'vehicle',  车辆
                17: 0,  # helicopter 直升机
                18: 13,  # swimming pool 游泳池
                19: 14,  # 'roundabout', 环岛
                20: 4,  # ''soccer ball field'', 足球场
                21: 0,  # 'plane'
                22: 0,  # 'harbor'
                23: 0,  # 'greenhouse'
                24: 0,  #solar panel
                }

source_semantic_num = len(CLASSES)
color_dict = {}
filter_ids = []
class_id = 16
building_id = 15
road_id = 5
ground_ids = [3, 6] #grass, pavement,
PANOPTIC_COLORS = COLORS[:(building_id + 1)]
print('[GlobalInfo]Source SemanticNum:{}   PanopticNum:{}   BuildingId:{}   ID 0 denotes useless labels in panoptic IDs'.format(source_semantic_num, building_id - 1, building_id))


def get_filename(input_path, with_suffix=False):
    base_name = os.path.basename(input_path)

    if with_suffix:
        return base_name
    result = base_name.rfind('.')
    if result < 0:
        return base_name
    else:
        return base_name[0:result]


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

    try:
        with open(input_pose_path, "rb") as f:
            json_data = json.load(f)
    except Exception as e:
        print(e)
        return None

    return json_data


def multi_dim_scatter_add(input_base, input_idxs, input_values):
    n, c = input_base.shape
    for i in range(c):
        input_base[:, i].scatter_add_(0, input_idxs, input_values[:, i])


def panotopic_to_semantic(input_panoptic_map, input_panoptic_dict):
    # print('[panotopic_to_semantic] input_panoptic_map ids:{}'.format(torch.unique(input_panoptic_map)))
    semantic_map = torch.zeros(input_panoptic_map.shape, dtype=torch.int32).to(input_panoptic_map.device) - 1
    for cur_region_id in input_panoptic_dict:
        cur_region_dict = input_panoptic_dict[cur_region_id]
        cur_mask = input_panoptic_map == cur_region_dict['id']
        cur_class_id = cur_region_dict["category_id"]
        semantic_map[cur_mask] = cur_class_id

    # print('[panotopic_to_semantic] semantic ids:{}'.format(torch.unique(semantic_map)))
    return semantic_map


def map_semantic_to_ids(input_semantic_image):

    if isinstance(input_semantic_image, torch.Tensor):
        semantic_map = torch.zeros(input_semantic_image.shape[0:2], dtype=torch.uint8).to(input_semantic_image.device)
    else:
        semantic_map = np.zeros(input_semantic_image.shape[0:2], dtype=np.uint8)

    source_semantic_image = torch.clip(input_semantic_image, 0, 255).to(torch.uint8)
    source_semantic_ids = torch.unique(source_semantic_image) # 0 is ignore
    print('[source_semantic_ids] ids:{}   ID 0 is ignored'.format(source_semantic_ids.cpu().numpy()))

    for cur_sem_id in source_semantic_ids:
        if cur_sem_id == 0:
            continue
        cur_mask = source_semantic_image == cur_sem_id
        semantic_map[cur_mask] = mapping_dict[cur_sem_id.cpu().numpy().item() - 1]

    # for cur_src_id in color_dict:
    #     cur_color = color_dict[cur_src_id]
    #     if isinstance(input_semantic_image, torch.Tensor):
    #         cur_color = torch.from_numpy(np.array(cur_color)).to(input_semantic_image.device)
    #         cur_mask = torch.all(input_semantic_image == cur_color, dim=2)
    #     else:
    #         cur_mask = np.all(input_semantic_image == cur_color, axis=2)
    #     semantic_map[cur_mask] = mapping_dict[cur_src_id]

    print('[map_semantic_to_ids] ids:{}   ID 0 is ignored'.format(torch.unique(semantic_map).cpu().numpy()))
    if isinstance(input_semantic_image, torch.Tensor):
        semantic_map = semantic_map.cpu().numpy()
    return semantic_map


def visualize_paint(input_pred, colors):
    pred = np.uint8(input_pred)

    paint_image = np.zeros((*input_pred.shape, 3), dtype=np.uint8)
    for cur_class_id in np.unique(input_pred):
        if cur_class_id == 0:
            cur_color = np.array((0, 0, 0), dtype=np.uint8)[np.newaxis, np.newaxis, :]
        else:
            if cur_class_id < len(colors):
                cur_color = colors[cur_class_id]
            else:
                cur_color = np.random.randint(0, 255, (1, 3), dtype=np.uint8)
        paint_image[pred == cur_class_id] = cur_color

    return paint_image


def visualize_mesh(input_mesh, colors):
    new_mesh = copy.deepcopy(input_mesh)
    src_texture = (np.array(new_mesh.vertex_colors)[:, 0] * 255).astype(np.uint8)

    paint_image = np.zeros((src_texture.shape[0], 3), dtype=np.uint8)
    for cur_class_id in np.unique(src_texture):
        if cur_class_id == 0:
            cur_color = np.array((0, 0, 0), dtype=np.uint8)
        else:
            if cur_class_id < len(colors):
                cur_color = colors[cur_class_id]
            else:
                cur_color = np.random.randint(0, 255, (1, 3), dtype=np.uint8)
        paint_image[src_texture == cur_class_id] = cur_color

    new_mesh.vertex_colors = o3d.utility.Vector3dVector(paint_image/255.0)
    return new_mesh


def draw_semantic_colors(input_vertices_onehot, vertices, mesh_obj, building_bbox_vertices=None,
                         building_bbox_faces=None):
    hot_score = torch.sum(input_vertices_onehot, dim=1)
    invalid_mask = hot_score < 0.1

    vertice_semantic_ids = torch.argmax(input_vertices_onehot, dim=1) + 1

    vertice_semantic_colors = vertices.clone() * 0.0
    vertice_semantic_colors[:, 0] = vertice_semantic_ids
    vertice_semantic_colors[:, 1] = vertice_semantic_ids
    vertice_semantic_colors[:, 2] = vertice_semantic_ids

    # for cur_sem_id in range(len(CLASSES)):
    #     vertice_semantic_colors[cur_sem_id == vertice_semantic_ids, :] = torch.from_numpy(
    #         np.array(COLORS[cur_sem_id])).to(vertice_semantic_colors)

    vertice_semantic_colors[invalid_mask, :] = torch.from_numpy(np.array([0, 0, 0])).to(vertice_semantic_colors)
    vertice_semantic_colors = vertice_semantic_colors / 255
    if building_bbox_faces is not None:
        src_vertices = np.array(mesh_obj.vertices)
        src_faces = np.array(mesh_obj.triangles)

        building_colors = building_bbox_vertices * 0 + np.array([COLORS[-2]])
        building_colors /= 255

        mesh = o3d.geometry.TriangleMesh()
        mesh.vertices = o3d.utility.Vector3dVector(building_bbox_vertices)
        mesh.triangles = o3d.utility.Vector3iVector(building_bbox_faces)
        mesh.vertex_colors = o3d.utility.Vector3dVector(building_colors)

        new_vertices = np.concatenate([src_vertices, building_bbox_vertices], axis=0)
        building_bbox_faces += src_vertices.shape[0]
        new_faces = np.concatenate([src_faces, building_bbox_faces], axis=0)
        mesh_obj.vertices = o3d.utility.Vector3dVector(new_vertices)
        mesh_obj.triangles = o3d.utility.Vector3iVector(new_faces)
        vertice_semantic_colors = vertice_semantic_colors.detach().cpu().numpy()

        vertice_semantic_colors = np.concatenate([vertice_semantic_colors, building_colors], axis=0)
    else:
        vertice_semantic_colors = vertice_semantic_colors.detach().cpu().numpy()
        mesh = None

    mesh_obj.vertex_colors = o3d.utility.Vector3dVector(vertice_semantic_colors)
    # print('[draw_semantic_colors]')
    # mesh_obj.fill_holes()
    # face_num = len(mesh_obj.triangles)
    # mesh_obj = o3d.t.geometry.TriangleMesh.from_legacy(mesh_obj).fill_holes().to_legacy()
    print('[draw_semantic_colors]VertexNum:{}  FaceNum:{}'.format(len(mesh_obj.vertices), len(mesh_obj.triangles)))
    return mesh_obj, mesh


def draw_empty_vertices(input_mesh):
    vs, fs = np.array(input_mesh.vertices), np.array(input_mesh.triangles)
    vertex_colors = np.array(input_mesh.vertex_colors)

    valid_mask = np.sum(vertex_colors, axis=1) > 0.001
    valid_vertices = vs[valid_mask, :]
    valid_colors = vertex_colors[valid_mask, :]
    invalid_vs = vs[~valid_mask, :]

    vs_tensor = torch.tensor(valid_vertices, dtype=torch.float32).unsqueeze(0).to(device)  # Shape: (1, N, 3)
    outvs_tensor = torch.tensor(invalid_vs, dtype=torch.float32).unsqueeze(0).to(device)  # Shape: (1, M, 3)
    dist, idx, _ = knn_points(outvs_tensor, vs_tensor, K=1)
    idx = idx.cpu().numpy()[0, :, 0]
    invalid_colors = valid_colors[idx, :]
    vertex_colors[~valid_mask, :] = invalid_colors
    input_mesh.vertex_colors = o3d.utility.Vector3dVector(vertex_colors)
    print('[draw_empty_vertices] done.')


def map_to_img_axis(input_rect, input_shape):
    img_h, img_w = input_shape[0:2]

    tl_x = int(input_rect[0] * img_w + 0.5)
    tl_y = int(input_rect[1] * img_h + 0.5)

    br_x = int(input_rect[2] * img_w + 0.5)
    br_y = int(input_rect[3] * img_h + 0.5)
    return [tl_x, tl_y, br_x, br_y]


def fill_holes(input_mesh, numEdges=700, device='cuda'):
    start_time = time.time()
    vs, fs = np.array(input_mesh.vertices), np.array(input_mesh.triangles)
    # vertex_colors = np.array(input_mesh.vertex_colors)

    mfix = PyTMesh(False)
    mfix.load_array(vs, fs)
    mfix.fill_small_boundaries(nbe=numEdges, refine=False)
    out_vs, out_fs = mfix.return_arrays()

    # vs_tensor = torch.tensor(vs, dtype=torch.float32).unsqueeze(0).to(device)  # Shape: (1, N, 3)
    # outvs_tensor = torch.tensor(out_vs, dtype=torch.float32).unsqueeze(0).to(device)  # Shape: (1, M, 3)
    # dist, idx, _ = knn_points(outvs_tensor, vs_tensor, K=1)
    # print(idx.shape, out_vs.shape)

    # idx = idx.cpu().numpy()[0, :, 0]
    # out_colors = vertex_colors[idx, :].astype(np.float64)
    # print(idx.shape, vertex_colors.shape, out_colors.shape)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(out_vs)
    mesh.triangles = o3d.utility.Vector3iVector(out_fs)
    # mesh.vertex_colors = o3d.utility.Vector3dVector(out_colors)

    end_time = time.time()
    total_time = end_time - start_time
    print('[fill_holes]VertexNum:{0}  TotalTime:{1:.2f} '.format(out_vs.shape[0], total_time))

    return mesh


def knn_painting(input_base_vertices, input_query_vertices, device='cuda'):
    base_tensors = input_base_vertices.unsqueeze(0).to(device)  # Shape: (1, N, 3)
    query_tensors = input_query_vertices.unsqueeze(0).to(device)  # Shape: (1, M, 3)
    dist, idx, _ = knn_points(query_tensors, base_tensors, K=1)
    return dist, idx

def clean_mesh(input_json, mesh_obj, device='cuda'):
    # mesh.vertices, mesh.faces
    print('[clean_mesh]ing...')
    start_time = time.time()
    vertices = torch.from_numpy(np.array(mesh_obj.vertices)).to(torch.float32).to(device)
    faces = torch.from_numpy(np.array(mesh_obj.triangles)).to(device)
    print('Source Scene VNum:{}  FNum:{}'.format(vertices.shape[0], faces.shape[0]))
    if vertices.shape[0] > 8000000:
        print('[clean_mesh]Warning: too much vertices, and skip')
        return None

    scene_offset = input_json['scene_offset']
    scene_scale = input_json['scene_scale']
    vertices[:, 0] -= scene_offset[0]
    vertices[:, 1] -= scene_offset[1]
    vertices[:, 2] -= scene_offset[2]
    vertices /= scene_scale

    render_shape = (input_json['h'] // 2, input_json['w'] // 2)
    render_obj = NVDiffRasterizerContext('cuda', device, render_shape=render_shape, fov_deg=input_json['fovy'])

    vertex_sign = torch.zeros((vertices.shape[0],), dtype=torch.uint8).to(device)
    frame_num = len(input_json['frames'])
    for cur_frame in input_json['frames']:

        cur_render_rast = render_obj.render_scene_mesh(cur_frame, vertices, faces)
        if cur_render_rast is None:
            del render_obj
            torch.cuda.empty_cache()
            return None

        cur_pix_to_face = cur_render_rast[..., 3:4].to(torch.long).squeeze() - 1
        cur_render_mask = cur_pix_to_face > -1
        cur_valid_faces = cur_pix_to_face[cur_render_mask]
        cur_vertices_idxs = faces[cur_valid_faces, :].flatten()
        if cur_vertices_idxs.shape[0] == 0:
            continue
        # print(torch.min(cur_vertices_idxs), torch.max(cur_vertices_idxs))
        vertex_sign[cur_vertices_idxs] = 1

    del render_obj
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    torch.cuda.synchronize()

    mesh_obj.remove_vertices_by_mask((vertex_sign == 0).detach().cpu().numpy())
    mesh_obj.remove_unreferenced_vertices()

    triangle_clusters, cluster_n_triangles, cluster_area = mesh_obj.cluster_connected_triangles()
    if len(triangle_clusters) == 0:
        print('[clean_mesh]Warning: Cluster Failed')
        return None

    max_cluster_idx = np.argmax(cluster_n_triangles)
    selectd_triangle = triangle_clusters == max_cluster_idx
    print('[clean_mesh]Cluster num:{}  MaxFaceCount:{}'.format(len(cluster_n_triangles), cluster_n_triangles[max_cluster_idx]))
    mesh_obj.remove_triangles_by_mask(~selectd_triangle)
    mesh_obj.remove_unreferenced_vertices()

    mesh_obj = fill_holes(mesh_obj)
    end_time = time.time()
    total_time = end_time - start_time

    old_vnum = vertices.shape[0]
    new_vnum = len(mesh_obj.vertices)
    print('[clean_mesh]OldVertexNum:{0}   VertexNum:{1}   Rate:{2:.2f}'.format(old_vnum, new_vnum, 1.0 * new_vnum / old_vnum * 100))
    print('[clean_mesh]Frames:{0}     TotalTime:{1:.2f}    PerTime:{2:.2f}'.format(frame_num, total_time,
                                                                                    total_time / frame_num))
    return mesh_obj


def extract_planar_mesh(input_scene_mesh):
    try:
        scene_mesh = o3d.io.read_triangle_mesh(input_scene_mesh)
    except Exception as e:
        print('Error:Scene Mesh load failed!! {} \n {}'.format(input_scene_mesh, e))
        return None

    planar_mesh = clean_mesh(cur_pose_json, scene_mesh, device)
    return planar_mesh


def extract_semantic_mesh(input_scene_dir, input_planar_mesh, input_json_data, input_sample_frames):

    cur_start = time.time()
    planar_vertices = torch.from_numpy(np.array(input_planar_mesh.vertices)).to(torch.float32).to(device)
    planar_faces = torch.from_numpy(np.array(input_planar_mesh.triangles)).to(device).to(torch.long)

    scene_offset = input_json_data['scene_offset']
    scene_scale = input_json_data['scene_scale']
    planar_vertices[:, 0] -= scene_offset[0]
    planar_vertices[:, 1] -= scene_offset[1]
    planar_vertices[:, 2] -= scene_offset[2]
    planar_vertices /= scene_scale

    render_shape = (cur_pose_json['h'], cur_pose_json['w'])
    render_obj = NVDiffRasterizerContext('cuda', device, render_shape=render_shape, fov_deg=cur_pose_json['fovy'])

    planar_vertices_onehot = torch.zeros((planar_vertices.shape[0], source_semantic_num), dtype=torch.float16).to(device)

    save_dir = os.path.join(input_scene_dir, 'semantic')

    # pano_results = []
    cur_render_rast = None
    valid_count = 0
    for cur_frame_idx, cur_frame in enumerate(input_sample_frames):
        cur_image_path = cur_frame['file_path']
        cur_image_path = os.path.join(input_scene_dir, cur_image_path)

        cur_file_name = get_filename(cur_image_path)
        cur_label_path = os.path.join(save_dir, '{}_label.png'.format(cur_file_name))
        cur_json_path = os.path.join(save_dir, '{}.json'.format(cur_file_name))
        if not os.path.isfile(cur_json_path):
            print('Warning: not exist semantic json: {}'.format(cur_json_path))
            continue

        if not os.path.isfile(cur_label_path):
            print('Warning: not exist semantic label: {}'.format(cur_label_path))
            continue

        try:
            with open(cur_json_path, "rb") as f:
                cur_semantic_json = json.load(f)
        except Exception as e:
            print('Error:Semantic Json load failed!! {} \n {}'.format(cur_json_path, e))
            continue

        cur_label_image = cv2.imread(cur_label_path, -1)
        cur_label_image = cv2.resize(cur_label_image, (render_shape[1], render_shape[0]), interpolation=cv2.INTER_NEAREST)
        cur_label_image = torch.from_numpy(cur_label_image).to(device)

        cur_render_rast = render_obj.render_scene_mesh(cur_frame, planar_vertices, planar_faces)
        if cur_render_rast is None:
            continue

        valid_count += 1
        cur_pix_to_face = cur_render_rast[..., 3:4].to(torch.long).squeeze() - 1
        cur_render_mask = cur_pix_to_face > -1

        # if cur_frame_idx > (len(cur_sample_frames) - 16):
        #     pano_results.append([cur_label_image, cur_semantic_json, cur_pix_to_face])
        # print('cur_label_image:{}  cur_render_mask:{}'.format(cur_label_image.shape, cur_render_mask.shape))

        cur_semantic_image = panotopic_to_semantic(cur_label_image, cur_semantic_json)
        # print('cur_semantic_image:{}'.format(cur_semantic_image.shape))

        cur_semantic_mask = cur_semantic_image >= 0
        cur_valid_mask = torch.logical_and(cur_render_mask, cur_semantic_mask)

        cur_valid_sem_image = cur_semantic_image[cur_valid_mask]  # Mx1
        cur_valid_face_idxs = cur_pix_to_face[cur_valid_mask]  # Mx1
        cur_valid_vertex_idxs = planar_faces[cur_valid_face_idxs]  # Mx3
        cur_valid_sem_image = cur_valid_sem_image.reshape((-1, 1)).repeat((1, 3))
        # print('cur_valid_vertex_idxs:{}  cur_valid_sem_image:{}'.format(cur_valid_vertex_idxs.shape,
        #                                                                 cur_valid_sem_image.shape))

        cur_valid_vertex_idxs = cur_valid_vertex_idxs.flatten()
        cur_valid_sem_image = cur_valid_sem_image.flatten()
        # print('cur_valid_vertex_idxs:{}  cur_valid_sem_image:{}'.format(cur_valid_vertex_idxs.shape,
        #                                                                 cur_valid_sem_image.shape))

        cur_valid_sem_image_onehot = torch.nn.functional.one_hot(cur_valid_sem_image.to(torch.long),
                                                                 num_classes=source_semantic_num).to(torch.float16)
        # print('cur_valid_sem_image_onehot:{}  cur_vertices_onehot:{}'.format(cur_valid_sem_image_onehot.shape,
        #                                                                      cur_vertices_onehot.shape))

        multi_dim_scatter_add(planar_vertices_onehot, cur_valid_vertex_idxs, cur_valid_sem_image_onehot)
        # planar_vertices_onehot[cur_valid_vertex_idxs, :] += cur_valid_sem_image_onehot

    if cur_render_rast is not None:
        del cur_render_rast
        torch.cuda.empty_cache()

    if valid_count < 16:
        print('Error:Semantic Json valid num:{} too few!!'.format(valid_count))
        return None
    # cur_clusters = extract_building_instances(cur_top_pno_results, cur_faces)
    # cur_bboxes = generate_building_bbox(cur_clusters, cur_vertices)
    # cur_building_vertice, cur_build_faces = generate_bbox_3D_faces(cur_bboxes)
    semantic_mesh, _ = draw_semantic_colors(planar_vertices_onehot, planar_vertices, input_planar_mesh)

    end_time = time.time()
    take_time = end_time - cur_start
    print('[extract_semantic_mesh]Frames:{0}   Time:{1:.2f} '.format(len(input_sample_frames), take_time))
    # draw_empty_vertices(cur_mesh)
    return semantic_mesh


def fix_mesh_by_downview(input_mesh, input_json_data, input_scene_name, validrate_threshold=85):
    scene_offset = input_json_data['scene_offset']
    scene_scale = input_json_data['scene_scale']
    scene_top_view_height = input_json_data['frames'][-17]['transform_matrix'][2][3]
    scene_top_view_height *= scene_scale  # map to [-1, 1.0]
    scene_top_view_height += scene_offset[2]
    filter_mesh = mesh_filter_by_height(input_mesh, scene_top_view_height)
    if filter_mesh is None:
        print('[mesh_filter_by_height]Warning: too less vertexs')
        return None

    semantic_mesh_color_ids = torch.from_numpy(np.array(filter_mesh.vertex_colors)[:, 0] * 255).to(device)

    corner_view_height = input_json_data['frames'][-1]['transform_matrix'][2][3]
    corner_view_height *= scene_scale  # map to [-1, 1.0]
    corner_view_height += scene_offset[2]

    vertices = torch.from_numpy(np.array(filter_mesh.vertices)).to(torch.float32).to(device)

    min_corner, max_corner = get_boundingbox_of_vertices(vertices)
    xy_range_rect = [min_corner[0], min_corner[1], max_corner[0], max_corner[1]]
    print('[extract_building_instances_by_downview] min_corner:{}  max_corner:{}'.format(min_corner, max_corner))

    downview_semantic_image, downview_hit_distance, downview_valid_mask, downview_face_idxs = \
        downview_mesh_render(filter_mesh, xy_range_rect, downview_shape, camera_top=corner_view_height, to_numpy=True)

    valid_rate = 1.0 * np.sum(downview_valid_mask) / (downview_valid_mask.shape[0] * downview_valid_mask.shape[1]) * 100
    print('[extract_building_instances_by_downview] ValidRate:{0:.2f}  Name:{1}'.format(valid_rate, input_scene_name))
    if valid_rate < validrate_threshold:
        print('[extract_building_instances_by_downview]Warning: too much invalid regions, and skip')
        return None

    new_mesh = fix_water_regions(filter_mesh, downview_semantic_image[:, :, 0], downview_face_idxs, downview_valid_mask, water_id=8)
    # if new_mesh is not None:
    #     filter_mesh = new_mesh
    #     vertices = torch.from_numpy(np.array(filter_mesh.vertices)).to(torch.float32).to(device)
    return new_mesh


def texture_mesh(input_task_dir, input_planar_mesh, input_json_data, input_sample_frames):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    cur_start = time.time()
    planar_vertices = torch.from_numpy(np.array(input_planar_mesh.vertices)).to(torch.float32).to(device)
    planar_faces = torch.from_numpy(np.array(input_planar_mesh.triangles)).to(device).to(torch.long)
    semantic_ids = np.clip(np.array(input_planar_mesh.vertex_colors)[:, 0] * 255, 0, 255)
    semantic_ids = semantic_ids.astype(np.uint8)

    input_planar_mesh.compute_triangle_normals()
    face_normals = np.array(input_planar_mesh.triangle_normals)
    face_normals = torch.from_numpy(face_normals).to(torch.float32).to(device)

    scene_offset = input_json_data['scene_offset']
    scene_scale = input_json_data['scene_scale']
    planar_vertices[:, 0] -= scene_offset[0]
    planar_vertices[:, 1] -= scene_offset[1]
    planar_vertices[:, 2] -= scene_offset[2]
    planar_vertices /= scene_scale

    cur_min_corner, cur_max_corner = get_boundingbox_of_vertices(planar_vertices)
    print('[texture_mesh] min_corner:{}  max_corner:{}'.format(cur_min_corner, cur_max_corner))

    render_shape = (input_json_data['h'], input_json_data['w'])
    render_obj = NVDiffRasterizerContext('cuda', device, render_shape=render_shape, fov_deg=input_json_data['fovy'])

    colors = torch.zeros((planar_vertices.shape[0], 3), dtype=torch.float32).to(device)
    count = torch.zeros((planar_vertices.shape[0], 1), dtype=torch.float32).to(device)

    face_viewscores = torch.zeros((planar_faces.shape[0],), dtype=torch.float32).to(device)
    viewscore_count = torch.zeros((planar_faces.shape[0],), dtype=torch.int32).to(device)

    mask_rect = map_to_img_axis((0.78125, 0.82407407, 0.91145833, 0.87962963), render_shape)
    cur_mask = np.ones(render_shape, dtype=np.uint8)
    cur_mask[mask_rect[1]:mask_rect[3], mask_rect[0]:mask_rect[2]] = 0
    water_mask = torch.from_numpy(cur_mask).cuda() > 0

    cur_render_rast = None
    valid_count = 0
    for cur_frame_idx, cur_frame in enumerate(input_sample_frames):
        cur_image_path = cur_frame['file_path']
        cur_image_path = os.path.join(input_task_dir, cur_image_path)

        cur_image = cv2.imread(cur_image_path, -1)
        cur_image = torch.from_numpy(cur_image).cuda().to(torch.float32)

        cur_c2w = np.array(cur_frame['transform_matrix'])
        cur_render_rast = render_obj.render_scene_mesh(cur_c2w, planar_vertices, planar_faces)
        if cur_render_rast is None:
            continue

        cur_gb_pos, _ = render_obj.interpolate_one(planar_vertices, cur_render_rast, planar_faces)  # nhw3

        valid_count += 1

        cur_pix_to_face = cur_render_rast[..., 3:4].to(torch.long).squeeze() - 1
        cur_valid_render_mask = cur_pix_to_face > -1
        cur_valid_mask = torch.logical_and(cur_valid_render_mask, water_mask)

        cur_valid_image = cur_image[cur_valid_mask] / 255.0  # Mx3
        cur_valid_face_idxs = cur_pix_to_face[cur_valid_mask]  # Mx1
        cur_valid_vertex_idxs = planar_faces[cur_valid_face_idxs]  # Mx3
        cur_valid_image = cur_valid_image.reshape((-1, 1, 3)).repeat((1, 3, 1))  # Mx3x3
        # print('cur_valid_vertex_idxs:{}  cur_valid_sem_image:{}'.format(cur_valid_vertex_idxs.shape,
        #                                                                 cur_valid_image.shape))

        cur_valid_vertex_idxs = cur_valid_vertex_idxs.flatten()
        cur_valid_image = cur_valid_image.view(-1, 3)
        # print('cur_valid_sem_image:{}  Colors:{}'.format(cur_valid_image.shape, cur_valid_image[0:5, :]))
        cur_count = torch.ones((cur_valid_vertex_idxs.shape[0], 1)).to(count)

        multi_dim_scatter_add(colors, cur_valid_vertex_idxs, cur_valid_image)
        multi_dim_scatter_add(count, cur_valid_vertex_idxs, cur_count)

        cur_gb_pos = cur_gb_pos[0, cur_valid_mask]  # Mx3
        cur_t = torch.from_numpy(cur_c2w[:3, 3]).to(cur_valid_image.device).reshape((1, 3)).to(torch.float32)
        cur_gb_viewdirs = F.normalize(cur_t - cur_gb_pos, dim=-1)  # Mx3
        cur_valid_normals = face_normals[cur_valid_face_idxs]  # Mx3
        cur_valid_normals = F.normalize(cur_valid_normals, p=2, dim=-1, eps=1e-6)  # Mx3
        cur_view_score = cur_gb_viewdirs * cur_valid_normals  # Mx3
        cur_view_score = torch.sum(cur_view_score, dim=1)  # Mx0

        face_viewscores[cur_valid_face_idxs] = cur_view_score
        viewscore_count[cur_valid_face_idxs] = 1

    colors = colors / (count + 1e-5)
    if cur_render_rast is not None:
        del cur_render_rast
        torch.cuda.empty_cache()

    wrong_mask = face_viewscores < 0
    wrong_faces = planar_faces[wrong_mask]
    print('Total Face num:{}  Wrong face num:{}  Seen num:{}'.format(planar_faces.shape[0], wrong_faces.shape[0],
                                                                     torch.sum(viewscore_count)))

    wrong_faces = wrong_faces[:, [2, 1, 0]]
    planar_faces[wrong_mask] = wrong_faces

    colors = colors[:, [2, 1, 0]].cpu().numpy()  # convert to RGB order
    input_planar_mesh.vertex_colors = o3d.utility.Vector3dVector(colors)
    input_planar_mesh.triangles = o3d.utility.Vector3iVector(planar_faces.cpu().numpy())

    colors = np.clip(colors * 255, 0, 255).astype(np.uint8)
    vertices = planar_vertices.cpu().numpy().astype(np.float32)
    faces = planar_faces.cpu().numpy().astype(np.int32)

    save_dict = dict(vertices=vertices, faces=faces, colors=colors, semantic_ids=semantic_ids)
    end_time = time.time()
    take_time = end_time - cur_start
    print('[texture_mesh]Frames:{0}   Time:{1:.2f} '.format(len(input_sample_frames), take_time))
    return save_dict


def arg_parse():
    parser = argparse.ArgumentParser(description='generate esp file for google aerial studio')
    parser.add_argument("--aerial_dir", dest='aerial_dir', type=str, help="directory to aerial files", required=False)
    parser.add_argument("--down_resolution", dest='down_resolution', type=int, default=2400, help="resolution of downview rendering")
    return parser.parse_args()


if __name__ == '__main__':
    # args = arg_parse()
    # aerial_dir = args.aerial_dir
    debug = False

    downview_shape = (2400, 2400)
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    building_area_threshold = 3600  # 600m / resolution
    sample_idxs = [-2, -1]
    height_stride = 25 / 300.0  # 20 meters / radius

    if debug:
        video_dirs = [
            'your_dataset_base_dir/video_results',
        ]
    else:
        video_dirs = [
            'your_dataset_base_dir/video_results',
            #'your_dataset_base_dir/aerial_frames/gaxis_task2',
            #'your_dataset_base_dir/aerial_frames/gaxis_task3',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task4',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task5',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task6',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task7',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task8',
            # 'your_dataset_base_dir/aerial_frames/gaxis_task9',
        ]

    total_count = 0
    for cur_video_dir in video_dirs:
        cur_task_name = os.path.basename(cur_video_dir)
        cur_scene_names = os.listdir(cur_video_dir)

        random.shuffle(cur_scene_names)
        total_time = 0
        cur_process_count = 0
        for cur_scene_idx, cur_scene_name in enumerate(cur_scene_names):
            print('[TrainingMesh]Task:{} CurIdx:{}  Total:{} SceneName:{}'.format(cur_task_name, cur_scene_idx, len(cur_scene_names), cur_scene_name))
            cur_start = time.time()
            cur_scene_dir = os.path.join(cur_video_dir, cur_scene_name)
            if os.path.isfile(cur_scene_dir):
                continue

            total_count += 1
            cur_mesh_save_path = os.path.join(cur_scene_dir, 'training_mesh.pkl')
            if os.path.isfile(cur_mesh_save_path) and not debug:
                try:
                    temp = torch.load(cur_mesh_save_path, weights_only=False)
                    print('[Already processed]:Idx:{}  SceneName:{}'.format(cur_scene_idx, cur_scene_name))
                    continue
                except:
                    os.remove(cur_mesh_save_path)

            time.sleep(random.random() * 0.5)
            cur_sign_path = os.path.join(cur_scene_dir, 'Tdata3.txt')
            if os.path.isfile(cur_sign_path):
                print('[Already processed]:Idx:{}  SceneName:{}'.format(cur_scene_idx, cur_scene_name))
                continue

            if not debug:
                write_list(cur_sign_path, ['ing'])

            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
            torch.cuda.synchronize()

            cur_pose_path = os.path.join(cur_scene_dir, 'transforms.json')
            if not os.path.isfile(cur_pose_path):
                continue

            cur_mesh_path = os.path.join(cur_scene_dir, 'scene_mesh_512.ply')
            if not os.path.isfile(cur_mesh_path):
                print('Warning: not exist scene mesh: {}'.format(cur_mesh_path))
                continue

            print('[TrainingMesh] Index:{}, Total:{}, Name:{}'.format(cur_scene_idx, len(cur_scene_names), cur_scene_name))

            cur_pose_json = parser_frames(cur_pose_path)
            if cur_pose_json is None:
                continue

            print('[TrainingMesh]extract_planar_mesh...')
            cur_mesh = extract_planar_mesh(cur_mesh_path)
            if cur_mesh is None:
                print('[TrainingMesh]Warning: planar mesh failed: {}'.format(cur_mesh_path))
                continue

            print('[TrainingMesh]extract_semantic_mesh...')
            cur_sample_frames = sample_pose_by_height(cur_pose_json['frames'], sample_idxs, height_stride, show_log=True)
            cur_mesh = extract_semantic_mesh(cur_scene_dir, cur_mesh, cur_pose_json, cur_sample_frames) #semantic mesh, id 0 is valid
            if cur_mesh is None:
                print('[TrainingMesh]Error: semantic mesh failed: {}'.format(cur_mesh_path))
                continue

            cur_mesh = fix_mesh_by_downview(cur_mesh, cur_pose_json, cur_scene_name)
            if cur_mesh is None:
                print('[TrainingMesh]Error: fix mesh failed: {}'.format(cur_mesh_path))
                continue

            # cur_mesh = visualize_mesh(cur_mesh, PANOPTIC_COLORS)
            # cur_semantic_mesh_save_path = os.path.join(cur_scene_dir, 'semantic_mesh.ply')
            # o3d.io.write_triangle_mesh(cur_semantic_mesh_save_path, cur_mesh)
            # print('[TraingData] Semantic2-Mesh Save to: {}'.format(cur_semantic_mesh_save_path))

            cur_dict = texture_mesh(cur_scene_dir, cur_mesh, cur_pose_json, cur_sample_frames)
            if not debug:
                torch.save(cur_dict, cur_mesh_save_path)
                print('[TrainingMesh] Training-Mesh Save to: {}'.format(cur_mesh_save_path))
            cur_process_count += 1
            cur_end_time = time.time()
            cur_take_time = cur_end_time - cur_start
            total_time += cur_take_time
            average_time = total_time / cur_process_count
            print('[TrainingMesh]CurIdx:{0}   Total:{1}  AvgTime:{2:.2f} TotalTime:{3:.2f}'.format(cur_scene_idx,
                                                                                                        len(cur_scene_names),
                                                                                                        average_time,
                                                                                                        total_time))
        print('TrainingMesh Done!!!')


