import polyscope as ps
import point_cloud_utils as pcu
from matplotlib import cm
import open3d as o3d
import torch
import numpy as np
import os

COLORS = [[0, 0, 0], [0, 128, 0], [128, 128, 0], [0, 0, 128],
          [128, 0, 128], [0, 128, 128], [128, 128, 128], [64, 0, 0],
          [192, 0, 0], [64, 128, 0], [192, 128, 0], [64, 0, 128],
          [192, 0, 128], [64, 128, 128], [192, 128, 128], [0, 64, 0],
          [128, 64, 0], [0, 192, 0], [128, 192, 0], [0, 64, 128],
          [224, 5, 255], [235, 255, 7], [150, 5, 61], [61, 230, 250],
          [255, 8, 41], [31, 255, 0], [250, 10, 15], [0, 102, 200]]

colors_gpt4 = [
    (0, 0, 0),
    (30, 144, 255),  # 道奇蓝
    (0, 191, 255),   # 鲜蓝色
    (255, 69, 0),    # 酱色
    (60, 179, 113),  # 中浅绿
    (255, 20, 147),  # 深粉色
    (255, 215, 0),   # 金色
    (255, 140, 0),   # 暗橙色
    (127, 255, 0),   # 春绿
    (0, 255, 127),   # 弹跳绿
    (255, 105, 180), # 热粉色
    (255, 165, 0),   # 橙色
    (124, 252, 0),   # 草绿色
    (255, 0, 255),   # 洋红色
    (50, 205, 50),   # 酸橙绿
    (0, 255, 255),   # 青色
    (123, 104, 238), # 色域紫
    (255, 99, 71),   # 番茄色
    (0, 250, 154),   # 中海绿
    (255, 239, 0),   # 电黄
    (152, 251, 152), # 苍色绿
    (255, 0, 0),     # 红色
    (238, 130, 238), # 紫罗兰色
    (75, 0, 130),    # 靛青色
    (0, 128, 128),   # 蓝绿色
    (128, 0, 128)    # 紫色
]

colors_gemini = [
    (242, 64, 64),    # Vivid Red
    (242, 113, 64),   # Vivid Orange-Red
    (242, 162, 64),   # Vivid Orange
    (242, 211, 64),   # Vivid Yellow-Orange
    (211, 242, 64),   # Vivid Lime-Yellow
    (162, 242, 64),   # Vivid Lime Green
    (113, 242, 64),   # Vivid Green-Lime
    (64, 242, 64),    # Vivid Green
    (64, 242, 113),   # Vivid Green-Spring Green
    (64, 242, 162),   # Vivid Spring Green-Cyan
    (64, 242, 211),   # Vivid Cyan-Spring Green
    (64, 211, 242),   # Vivid Cyan
    (64, 162, 242),   # Vivid Sky Blue
    (64, 113, 242),   # Vivid Blue-Sky Blue
    (64, 64, 242),    # Vivid Blue
    (113, 64, 242),   # Vivid Blue-Violet
    (162, 64, 242),   # Vivid Violet
    (211, 64, 242),   # Vivid Magenta-Violet
    (242, 64, 211),   # Vivid Magenta
    (242, 64, 162),   # Vivid Pink-Magenta
    (242, 64, 113),   # Vivid Pink/Rose
    (242, 64, 79),    # Vivid Red-Pink (approaching start)
    (242, 79, 64),    # Vivid Red (slightly orange shifted)
    (242, 96, 64),    # Vivid Red-Orange (slightly orange shifted)
    (242, 129, 64)    # Vivid Orange-Red (slightly orange shifted)
]

colors_claude = [
    (0, 0, 0),
(231, 76, 60), # 鲜红色
(52, 152, 219), # 明亮蓝
(46, 204, 113), # 翡翠绿
(155, 89, 182), # 紫水晶
(241, 196, 15), # 明黄色
(230, 126, 34), # 胡萝卜橙
(26, 188, 156), # 青绿色
(231, 76, 160), # 粉红色
(52, 73, 94), # 深蓝灰
(22, 160, 133), # 绿松石
(192, 57, 43), # 深红色
(41, 128, 185), # 钴蓝
(39, 174, 96), # 翠绿色
(142, 68, 173), # 深紫色
(243, 156, 18), # 橙黄色
(211, 84, 0), # 南瓜色
(127, 140, 141), # 中性灰
(108, 122, 137), # 石板灰
(163, 140, 89), # 暖棕色
(97, 159, 182), # 粉蓝色
(187, 143, 206), # 淡紫色
(240, 147, 43), # 明橙色
(77, 175, 124), # 薄荷绿
(176, 58, 46), # 砖红色
(93, 173, 226) # 天蓝色
]

colors_claude = torch.tensor(colors_claude, dtype=torch.float32, device='cpu').reshape(-1, 3) / 255
colors_gemini = torch.tensor(colors_gemini, dtype=torch.float32, device='cpu').reshape(-1, 3) / 255
colors_gpt4 = torch.tensor(colors_gpt4, dtype=torch.float32, device='cpu').reshape(-1, 3) / 255


def get_filename(input_path, with_suffix=False):
    base_name = os.path.basename(input_path)

    if with_suffix:
        return base_name
    result = base_name.rfind('.')
    if result < 0:
        return base_name
    else:
        return base_name[0:result]


def find_files_with_suffixes(directory, suffixes):
    directory_path = Path(directory)
    matches = []

    for suffix in suffixes:
        matches.extend(directory_path.rglob(f"*.{suffix}"))

    return matches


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

    # print("[collect_dir_path_recurisive_to_list]File count:{0: <8d}cur folder:{1}".format(count, input_dir))


def color_by_height(points):
    # Normalize z-coordinates to [0,1]
    z = points[:, 2]
    z_normalized = (z - z.min()) / (z.max() - z.min())

    # Create color map (from blue to red)
    colors = torch.zeros((len(points), 3))
    colors[:, 0] = z_normalized  # Red channel
    colors[:, 2] = 1 - z_normalized  # Blue channel

    return colors


def color_by_feature(feature, colormap='viridis'):
    # Normalize feature values to [0,1]
    feature_normalized = (feature - feature.min()) / (feature.max() - feature.min())

    # Apply colormap
    cmap = cm.get_cmap(colormap)
    colors = cmap(feature_normalized)[:, :3]

    return colors


def color_by_normals(grids, resolution=360):

    grid_points = grids * 1.0 / resolution

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(grid_points)
    # colors = color_by_curvature(pcd)
    pcd.colors = o3d.utility.Vector3dVector(grid_points)

    # Estimate normals
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=0.1, max_nn=30))

    # Convert normals to colors (mapping normal vector components to RGB)
    normals = np.asarray(pcd.normals)[:, ::-1]
    colors = (normals + 1) / 2  # Transform from [-1,1] to [0,1]

    return np.ascontiguousarray(colors)


def color_by_curvature(grids, radius=0.1, resolution=360):

    grid_points = grids * 1.0 / resolution

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(grid_points)
    # colors = color_by_curvature(pcd)
    pcd.colors = o3d.utility.Vector3dVector(grid_points)

    # Estimate normals if not already computed
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30))

    # Calculate curvature
    pcd_tree = o3d.geometry.KDTreeFlann(pcd)
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    curvatures = []

    for i in range(len(points)):
        [k, idx, _] = pcd_tree.search_radius_vector_3d(points[i], radius)
        if k > 3:
            neighbor_normals = normals[idx[1:]]
            curvature = np.var(neighbor_normals, axis=0).sum()
            curvatures.append(curvature)
        else:
            curvatures.append(0)

    curvatures = np.array(curvatures)
    colors = color_by_feature(curvatures, 'hot')
    return colors


def to_tensor(input_data):
    if isinstance(input_data, np.ndarray):
        return torch.from_numpy(input_data)
    return input_data


def to_numpy(input_data):
    if isinstance(input_data, torch.Tensor):
        return input_data.detach().cpu().numpy()
    return input_data


def normalize_pointcloud(points):
    center = torch.mean(points, dim=0)
    points = points - center
    scale = torch.max(torch.abs(points))
    points = points / scale
    return points


def get_semantic_colors(input_semantic, color_maps):
    sem_colors = color_maps[input_semantic.squeeze(), :]
    return sem_colors


def grid_to_colors(ijk_data):
    ijk_data = to_tensor(ijk_data)
    feature = ijk_data.to(torch.float32)
    feature = (feature - feature.min(dim=0).values) / (feature.max(dim=0).values - feature.min(dim=0).values)
    return feature


def visualize_grid_color(ijk_data, rgb_colors, voxel_sizes=(1.0, 1.0, 1.0), ignore_disabled: bool = False):
    grid_mesh = pcu.voxel_grid_geometry(ijk_data.cpu().numpy(), voxel_sizes, gap_fraction=0.1)
    grid_color = rgb_colors.cpu().numpy().repeat(8, axis=0).reshape(-1, 3)

    ps.register_surface_mesh(f"grid", grid_mesh[0], grid_mesh[1], enabled=True).add_color_quantity("color", grid_color, enabled=True)


def compare_semantic_colors():
    label_list = ['gpt', 'claude', 'gemini']
    for cur_idx, cur_map_colors in enumerate([colors_gpt4, colors_claude, colors_gemini]):
        cur_sem_colors = get_semantic_colors(semantics, cur_map_colors)

        ps.remove_all_structures()
        ps.look_at(target, grid_center)  # Set camera position and target
        visualize_grid_color(grids, colors, voxel_sizes=(1, 1, 1))
        cur_key = label_list[cur_idx]

        output_path = './figures_{}.png'.format(cur_key)
        # Create the visualization
        ps.screenshot(filename=output_path)

def compare_drawing_methods():
    ijk_colors = grid_to_colors(grids)
    height_colors = color_by_height(grids)
    feat_colors = color_by_feature(latents[:, 19])
    normal_colors = color_by_normals(grids)
    curvature_colors = color_by_curvature(grids)

    semantics = to_tensor(semantics).to(torch.long)

    target = grid_center.clone()
    target[2] = 600 // down_times
    target[0] = 180 // down_times
    target[1] = 0

    label_list = ['height', 'feat', 'normal', 'curvature']
    for cur_idx, cur_colors in enumerate([height_colors, feat_colors, normal_colors, curvature_colors]):
        cur_colors = to_tensor(cur_colors)
        ps.remove_all_structures()
        ps.look_at(target, grid_center)  # Set camera position and target
        visualize_grid_color(grids, cur_colors, voxel_sizes=(1, 1, 1))
        cur_key = label_list[cur_idx]

        output_path = './figures_{}.png'.format(cur_key)
        # Create the visualization
        ps.screenshot(filename=output_path)


def comopare_points():
    output_path = './figures.png'
    data_path = '/Users/shuyao/dl/3D/trellis/assets/train_datas/landmark__lon-111_lat37_0001_idx1934_scene_r2.pkl'
    data_path = '/Users/shuyao/dl/3D/trellis/assets/train_datas/landmark_l8_lon-87_lat37_0001_idx4123_scene_r4.pkl'
    data = torch.load(data_path, map_location='cpu')

    down_times = 16
    grids = data['grid_idxs']
    semantics = data['semantics'].squeeze(-1)
    latents = data['latents']

    grids = grids // down_times
    grids, unique_indices = np.unique(grids, axis=0, return_index=True)

    semantics = semantics[unique_indices]
    latents = latents[unique_indices]
    grids = to_tensor(grids).to(torch.int32)

    grid_center = torch.mean(grids.float(), dim=0).to(torch.int32)
    min_coords = torch.min(grids, dim=0)[0]
    max_coords = torch.max(grids, dim=0)[0]
    print(min_coords.cpu().numpy(), grid_center.cpu().numpy(), max_coords.cpu().numpy())

    # ijk_colors = grid_to_colors(grids)
    # height_colors = color_by_height(grids)
    # feat_colors = color_by_feature(latents[:, 19])
    # normal_colors = color_by_normals(grids)
    # curvature_colors = color_by_curvature(grids)
    # semantics = to_tensor(semantics).to(torch.long)

    target = grid_center.clone()
    target[2] = 600 // down_times
    target[0] = 180 // down_times
    target[1] = 0

    matplot_color_names = ['binary', 'gist_yarg', 'gist_gray', 'gray', 'bone',
                           'pink', 'spring', 'summer', 'autumn', 'winter', 'cool',
                           'Wistia', 'hot', 'afmhot', 'gist_heat', 'copper']
    matplot_color_names.extend(['twilight', 'twilight_shifted', 'hsv'])
    for cur_idx, cur_color_name in enumerate(matplot_color_names):
        cur_colors = color_by_feature(latents[:, 19], colormap=cur_color_name)

        cur_colors = to_tensor(cur_colors)
        ps.remove_all_structures()
        ps.look_at(target, grid_center)  # Set camera position and target
        # visualize_grid_color(grids, cur_colors, voxel_sizes=(1, 1, 1))
        cur_key = matplot_color_names[cur_idx]

        ps.register_point_cloud("pcd_1", grids, radius=0.02, enabled=True).add_color_quantity("feature", cur_colors, enabled=True)

        output_path = './points_down16_{}.png'.format(cur_key)
        # Create the visualization
        ps.screenshot(filename=output_path)

    matplot_color_names = ['binary', 'gist_yarg', 'gist_gray', 'gray', 'bone',
                           'pink', 'spring', 'summer', 'autumn', 'winter', 'cool',
                           'Wistia', 'hot', 'afmhot', 'gist_heat', 'copper']
    matplot_color_names.extend(['twilight', 'twilight_shifted', 'hsv'])
    for cur_idx, cur_color_name in enumerate(matplot_color_names):
        cur_colors = color_by_feature(latents[:, 19], colormap=cur_color_name)

        cur_colors = to_tensor(cur_colors)
        ps.remove_all_structures()
        ps.look_at(target, grid_center)  # Set camera position and target
        # visualize_grid_color(grids, cur_colors, voxel_sizes=(1, 1, 1))
        cur_key = matplot_color_names[cur_idx]

        ps.register_point_cloud("pcd_1", grids, radius=0.02, enabled=True).add_color_quantity("feature", cur_colors, enabled=True)

        output_path = './points_down16_{}.png'.format(cur_key)
        # Create the visualization
        ps.screenshot(filename=output_path)


def compare_scenes():
    save_dir = './visuals/pick_scenes'
    scene_dir = 'pick_drawing_scenes/'
    down_times = 2

    os.makedirs(save_dir, exist_ok=True)

    color_scheme = ''
    voxel_list = []
    collect_dir_path_recurisive_to_list(scene_dir, voxel_list, suffixs=['pkl'])

    for cur_voxel_path in voxel_list:
        cur_file_name = get_filename(cur_voxel_path)
        cur_data = torch.load(cur_voxel_path, map_location='cpu')

        cur_grids = cur_data['grid_idxs']
        # semantics = cur_data['semantics'].squeeze(-1)
        latents = cur_data['latents']

        cur_grids = cur_grids // down_times
        cur_grids, unique_indices = np.unique(cur_grids, axis=0, return_index=True)

        # semantics = semantics[unique_indices]
        latents = latents[unique_indices]
        cur_grids = to_tensor(cur_grids).to(torch.int32)

        grid_center = torch.mean(cur_grids.float(), dim=0).to(torch.int32)
        min_coords = torch.min(cur_grids, dim=0)[0]
        max_coords = torch.max(cur_grids, dim=0)[0]
        print(min_coords.cpu().numpy(), grid_center.cpu().numpy(), max_coords.cpu().numpy())

        target = grid_center.clone()
        target[2] = 600 // down_times
        target[0] = 180 // down_times
        target[1] = 0

        # matplot_color_names = ['binary', 'gist_yarg', 'gist_gray', 'gray', 'bone',
        #                        'pink', 'spring', 'summer', 'autumn', 'winter', 'cool',
        #                        'Wistia', 'hot', 'afmhot', 'gist_heat', 'copper']
        # matplot_color_names.extend(['twilight', 'twilight_shifted', 'hsv'])
        # for cur_idx, cur_color_name in enumerate(matplot_color_names):
        cur_colors = color_by_feature(cur_grids[:, -1], colormap=color_scheme)
        # cur_colors = color_by_height(cur_grids)

        cur_colors = cur_grids / cur_grids.max()

        cur_colors = to_tensor(cur_colors)
        ps.remove_all_structures()
        ps.look_at(target, grid_center)  # Set camera position and target
        visualize_grid_color(cur_grids, cur_colors, voxel_sizes=(1, 1, 1))
        # cur_key = matplot_color_names[cur_idx]

        # ps.register_point_cloud("pcd_1", cur_grids, radius=0.02, enabled=True).add_color_quantity("feature", cur_colors,
        #                                                                                       enabled=True)

        output_path = os.path.join(save_dir, '{}_ijk_{}.png'.format(color_scheme, cur_file_name))
        # Create the visualization
        ps.screenshot(filename=output_path)


def final_texvae_plot():
    color_name = 'twilight_shifted'

    output_path = './figures.png'
    data_path = 'pick_drawing_scenes/landmark_l1_0001_idx406_-73.9564429005176_40.796466695851294_-73.95051807109105_40.80096917142579_scene_r0.jpg.pkl'
    data = torch.load(data_path, map_location='cpu')

    down_times = 4
    grids = data['grid_idxs']
    semantics = data['semantics'].squeeze(-1)
    latents = data['latents']

    grids = grids // down_times
    grids, unique_indices = np.unique(grids, axis=0, return_index=True)

    semantics = semantics[unique_indices]
    latents = latents[unique_indices]
    grids = to_tensor(grids).to(torch.int32)
    grids = grids[:, [0, 2, 1]]

    grid_center = torch.mean(grids.float(), dim=0).to(torch.int32)
    min_coords = torch.min(grids, dim=0)[0]
    max_coords = torch.max(grids, dim=0)[0]
    print(min_coords.cpu().numpy(), grid_center.cpu().numpy(), max_coords.cpu().numpy())

    # TexVAE Input: sparse voxel feat
    # cur_colors = grid_to_colors(grids)

    # sparse voxel feat
    task_name = 'textgs_latent'
    cur_colors = color_by_feature(grids[:, 1], colormap=color_name)

    task_name = 'textgs_decoder'
    sem_image = to_tensor(semantics).squeeze().to(torch.long)
    cur_colors = colors_claude[sem_image, :]

    cur_colors = (latents[:, 3:6] + 1) / 2

    # height_colors = color_by_height(grids)
    # normal_colors = color_by_normals(grids)
    # curvature_colors = color_by_curvature(grids)
    # semantics = to_tensor(semantics).to(torch.long)

    target = grid_center.clone()
    target[1] = 500 // down_times
    target[0] += 360 // down_times
    # target[1] += 360 // down_times

    # cur_colors = color_by_feature(latents[:, 19], colormap=color_name)
    # cur_colors = (-latents[:, 0:3] + 1) / 2

    cur_colors = to_tensor(cur_colors)
    ps.remove_all_structures()
    ps.look_at(target, grid_center)  # Set camera position and target
    visualize_grid_color(grids, cur_colors, voxel_sizes=(1, 1, 1))

    # ps.register_point_cloud("pcd_1", grids, radius=0.02, enabled=True).add_color_quantity("feature", cur_colors, enabled=True)

    output_path = './{}_down{}_{}.png'.format(task_name, down_times, color_name)
    # Create the visualization
    ps.screenshot(filename=output_path)


def final_structvae_plot():
    color_name = 'twilight_shifted'

    output_path = './figures.png'
    data_path = 'pick_drawing_scenes/landmark_l1_0001_idx406_-73.9564429005176_40.796466695851294_-73.95051807109105_40.80096917142579_scene_r0.jpg.pkl'
    data = torch.load(data_path, map_location='cpu')

    down_times = 2
    grids = data['grid_idxs']
    semantics = data['semantics'].squeeze(-1)
    latents = data['latents']

    grids = grids // down_times
    grids, unique_indices = np.unique(grids, axis=0, return_index=True)

    semantics = semantics[unique_indices]
    latents = latents[unique_indices]
    grids = to_tensor(grids).to(torch.int32)
    grids = grids[:, [0, 2, 1]]

    grid_center = torch.mean(grids.float(), dim=0).to(torch.int32)
    min_coords = torch.min(grids, dim=0)[0]
    max_coords = torch.max(grids, dim=0)[0]
    print(min_coords.cpu().numpy(), grid_center.cpu().numpy(), max_coords.cpu().numpy())

    # TexVAE Input: sparse voxel feat
    # cur_colors = grid_to_colors(grids)

    # sparse voxel feat
    task_name = 'textgs_latent'
    cur_colors = color_by_feature(grids[:, 1], colormap=color_name)

    task_name = 'textgs_decoder'
    sem_image = to_tensor(semantics).squeeze().to(torch.long)
    cur_colors = colors_claude[sem_image, :]

    # height_colors = color_by_height(grids)
    # normal_colors = color_by_normals(grids)
    # curvature_colors = color_by_curvature(grids)
    # semantics = to_tensor(semantics).to(torch.long)

    target = grid_center.clone()
    target[1] = 500 // down_times
    target[0] += 360 // down_times
    # target[1] += 360 // down_times

    # cur_colors = color_by_feature(latents[:, 19], colormap=color_name)
    # cur_colors = (-latents[:, 0:3] + 1) / 2

    cur_colors = to_tensor(cur_colors)
    ps.remove_all_structures()
    ps.look_at(target, grid_center)  # Set camera position and target
    visualize_grid_color(grids, cur_colors, voxel_sizes=(1, 1, 1))

    # ps.register_point_cloud("pcd_1", grids, radius=0.02, enabled=True).add_color_quantity("feature", cur_colors, enabled=True)

    output_path = './{}_down{}_{}.png'.format(task_name, down_times, color_name)
    # Create the visualization
    ps.screenshot(filename=output_path)


def draw_semantic():
    import cv2

    label_dir = 'landmark_l1_0001_idx406_-73.9564429005176_40.796466695851294_-73.95051807109105_40.80096917142579/semantic'

    label_list = []

    collect_dir_path_recurisive_to_list(label_dir, label_list, suffixs=['png'])

    for cur_path in label_list:

        cur_filename = get_filename(cur_path)
        sem_image = cv2.imread(cur_path, -1)

        sem_image = to_tensor(sem_image).squeeze().to(torch.long)
        sem_colors = colors_claude[sem_image, :]

        sem_colors = to_numpy(sem_colors)

        sem_colors = np.clip(sem_colors * 255, 0, 255).astype(np.uint8)

        cur_save_path = os.path.join(label_dir, '{}.jpg'.format(cur_filename))
        cv2.imwrite(cur_save_path, sem_colors)
        # cv2.imshow('sem_color', sem_colors)
        # cv2.waitKey(0)



if __name__ == "__main__":

    ps.init()
    ps.set_ground_plane_mode("shadow_only")
    ps.set_navigation_style("free")

    ps.set_ground_plane_mode("none")
    ps.set_window_size(512, 512)

    # 关闭坐标轴
    # ps.set_coordinate_axes_visible(False)

    # 可以设置背景颜色（可选）
    # ps.set_background_color((1.0, 1.0, 1.0))  # 白色背景

    # compare_scenes()

    final_texvae_plot()

    # draw_semantic()


    # ps.show()