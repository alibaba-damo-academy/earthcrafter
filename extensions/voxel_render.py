import os
import cv2
import time
import numpy as np
import torch
from pytorch3d.structures import Pointclouds
from pytorch3d.renderer import PointsRenderer, AlphaCompositor, PointsRasterizationSettings, PointsRasterizer
from pytorch3d.renderer.cameras import PerspectiveCameras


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


def convert_to_torch3d_camera_objects(input_nerf_c2w_list, render_size, focal, device='cpu'):
    troch3d_pose_list = []
    for i in range(len(input_nerf_c2w_list)):
        if isinstance(input_nerf_c2w_list[i], np.ndarray):
            cur_c2w = input_nerf_c2w_list[i]
        elif hasattr(input_nerf_c2w_list[i], 'c2w'):
            cur_c2w = input_nerf_c2w_list[i].c2w
        else:
            cur_c2w = None

        cur_c2w = torch.from_numpy(cur_c2w).to(device).to(torch.float32)
        cur_c2w[:, [0, 1]] *= -1  # pytorch3d的xy正好是opencv的-x,-y

        cur_c2w_R = cur_c2w[:3, :3]
        cur_w2c = cur_c2w.inverse()

        # 注意pytorch3d的相机需要的T是w2c里的T， R是w2c里的R.T，即c2w里的R（旋转矩阵为正交矩阵）
        cur_w2c_T = cur_w2c[:3, -1]

        cur_c2w_R = cur_c2w_R.unsqueeze(0).to(device)
        cur_w2c_T = cur_w2c_T.unsqueeze(0).to(device)

        cur_camera = PerspectiveCameras(focal_length=focal, principal_point=((render_size[0] / 2, render_size[1] / 2),),
                                        image_size=((render_size[1], render_size[0]),),
                                        R=cur_c2w_R, T=cur_w2c_T, in_ndc=False, device=device)
        troch3d_pose_list.append(cur_camera)

    return troch3d_pose_list


def random_load_images(ref_dir, ref_poses, img_list, ref_scores, load_num, ref_score=30):
    # Use a set to keep track of the tried paths
    ref_scores = np.array(ref_scores)

    valid_mask = ref_scores > ref_score
    valid_idxs = np.nonzero(valid_mask)[0].tolist()

    ref_poses = [ref_poses[cur_idx] for cur_idx in valid_idxs]
    img_list = [img_list[cur_idx] for cur_idx in valid_idxs]

    img_list_length = len(img_list)
    # print('[random_load_images]ref_poses:{} img_list:{}'.format(len(ref_poses), img_list[0]))

    sampled_indices = np.arange(0, img_list_length)

    pose_list = []
    data_list = []
    for cur_idx in sampled_indices:
        # Get the path from the img_list
        random_path = img_list[cur_idx]

        random_path = os.path.join(ref_dir, random_path)
        try:
            image_data = cv2.imread(random_path)
            # if self.train_height != image_data.shape[0]:
            #     image_data = cv2.resize(image_data, (self.train_width, self.train_height))

            # cur_invalid_rate = self.empty_image_check(image_data)
            # if cur_invalid_rate > self.empty_rate:
            #     print('Warning: Empty Image: {}'.format(random_path))
            #     continue

            data_list.append(image_data[:, :, ::-1])
            pose_list.append(ref_poses[cur_idx])
        except:
            print('Pkl load image condition failed.  Path:{} '.format(random_path))

        if len(data_list) >= load_num:
            break

    return data_list, pose_list


def load_ref_image(input_dict, load_ref_num=4):
    ref_names = input_dict['ref_path']
    ref_poses = input_dict['ref_pose']
    ref_scores = input_dict['ref_score']

    ref_dir = input_dict['ref_dir']

    ref_images, ref_poses = random_load_images(ref_dir, ref_poses, ref_names, ref_scores, load_ref_num)
    return ref_images, ref_poses


def pose_alignment(input_poses,
                   input_local_offset, input_local_scale,
                   input_local_shape_scale, input_swap_yz=False):

    # print('global_offset:{}   global_scale:{}'.format(global_offset, global_scale))
    local_offset = np.array(input_local_offset)
    local_scale = np.array(input_local_scale)

    pose_t = input_poses[:, :3, 3]
    local_pose_t = (pose_t - local_offset) / local_scale  # convert to local range [-0.5, 0.5]
    # print(global_pose_t)
    local_pose_t = local_pose_t * input_local_shape_scale  # convert to local range [-0.95, 0.95]
    # print(global_pose_t)
    # print('pose_t:{}'.format(pose_t))
    new_poses = input_poses.copy()
    new_poses[:, :3, 3] = local_pose_t

    new_poses[:, :3, 1:3] *= -1

    if input_swap_yz:
        for cur_idx in range(new_poses.shape[0]):
            new_poses[cur_idx] = self.swap_yz_axis(new_poses[cur_idx])

    # new_poses = np.linalg.inv(new_poses) #w2c
    return new_poses



def render_images(cameras, point_cloud, image_size, radius=0.0027778):
    # Points renderer setup
    raster_settings = PointsRasterizationSettings(
        image_size=(image_size[1], image_size[0]),
        radius=radius,
        points_per_pixel=1
    )

    rasterizer = PointsRasterizer(cameras=cameras, raster_settings=raster_settings)
    # renderer = PointsRenderer(rasterizer=rasterizer, compositor=AlphaCompositor(background_color=(0, 0, 0)))

    # Rendering
    # rend_images = renderer(point_cloud, cameras=cameras)

    fragments = rasterizer(point_cloud, cameras=cameras)
    idxs = fragments.idx
    zbuf = fragments.zbuf
    # nearest_dist = fragments.dists
    
    valid_mask = idxs > 0
    feats = point_cloud.features_list()[0]
    c = feats.shape[1]
    render_image = torch.zeros((idxs.shape[0], image_size[1], image_size[0], c)).to(feats)
    render_image[valid_mask.squeeze(-1), :] = feats[idxs[valid_mask], :]
    return render_image, idxs, zbuf, valid_mask


if __name__ == '__main__':
    save_dir = './temp_render'
    os.makedirs(save_dir, exist_ok=True)

    data_lines = [
        'your_dataset_base_dir/trellis/train/grid_fluxhier_5color_9crop/tex_len200_vox360/gaxis_task9/landmark__lon-119_lat37_0001_idx7841_-122.62273176841252_38.26146564186402_-122.61701859229643_38.2659700865926/scene_r1.pkl,47',
        'your_dataset_base_dir/trellis/train/grid_fluxhier_5color_9crop/tex_len200_vox360/gaxis_task9/landmark__lon-95_lat37_0001_idx2221_-95.98357345211424_36.01496665115973_-95.97802677631105_36.01947280710748/scene_r2.pkl,58',
        'your_dataset_base_dir/trellis/train/grid_fluxhier_5color_9crop/tex_len200_vox360/gaxis_task9/landmark__lon-119_lat37_0001_idx2340_-117.72333689932957_34.09333536930981_-117.71791867614954_34.09784295546578/scene_r0.pkl,61']
    device = torch.device("cuda")
    dtype = torch.float32
    voxel_len = 1.0 / 360
    vox_origin = [0.0, 0.0, 0.0]

    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")
    down_scale = 2
    render_size = (1280 // down_scale, 720 // down_scale)
    focal = 2041.66146 / down_scale
    intrinsic = [focal, focal, 0, 0]
    intrinsic = to_tensor(np.array(intrinsic))

    for cur_idx, cur_line in enumerate(data_lines):
        cur_pkl_path, cur_height = cur_line.strip().split(',')
        cur_data = torch.load(cur_pkl_path, weights_only=False, map_location='cpu')

        cur_ref_images, cur_ref_poses = load_ref_image(cur_data, load_ref_num=40)

        cur_grid_idxs = cur_data['grid_idxs'].astype(np.int32)
        cur_latents = cur_data['latents']
        print(cur_latents.shape)

        start_time = time.time()
        cur_rgb = (cur_latents[:, 0:6] + 1.0) / 2
        cur_rgb = to_tensor(cur_rgb).to(torch.float32)
        # print(torch.min(cur_rgb), torch.max(cur_rgb))

        cur_points = cur_grid_idxs * voxel_len
        cur_points = to_tensor(cur_points).to(torch.float32)

        cur_ref_poses = np.array(cur_ref_poses)
        cur_ref_poses = pose_alignment(cur_ref_poses,
                                       input_local_offset=cur_data['offset'],
                                       input_local_scale=cur_data['scale'],
                                       input_local_shape_scale=cur_data['shape_scale'],
                                       input_swap_yz=cur_data['swap_yz'])

        cur_torch3d_poses = convert_to_torch3d_camera_objects(cur_ref_poses, render_size, focal, device=device)

        cur_pc_obj = Pointclouds(points=[cur_points], features=[cur_rgb]).to(device)

        for cur_pose_idx, cur_torch3d_pose in enumerate(cur_torch3d_poses):
            cur_image = cur_ref_images[cur_pose_idx]
            cur_h, cur_w = cur_image.shape[0:2]

            cur_image, cur_point_idxs, cur_zbuf, cur_nearest_dist = render_images(cur_torch3d_pose, cur_pc_obj, render_size, radius=voxel_len)
            cur_image = cur_image[..., :3]
            # cur_image = cur_image * 255

            # cur_save_path = os.path.join(save_dir, 'vdb_render_{}_{}.jpg'.format(cur_idx, cur_pose_idx))
            # # cur_image = (sp_gt_image[cur_sub_idx] * 0.3 + 0.7 * render_image[cur_sub_idx]) #.detach().cpu().numpy()
            # cur_image = cur_image[0].detach().cpu().numpy()
            # cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)
            # print(cur_image.shape)
            # cv2.imwrite(cur_save_path, cur_image)
            # print('render image: {}'.format(cur_save_path))
        end_time = time.time()
        avg_time = (end_time - start_time) / len(cur_torch3d_poses)
        print(avg_time)