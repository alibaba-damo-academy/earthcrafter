import copy
import os
import cv2
import torch
import torch
import numpy as np
import matplotlib.pyplot as plt
from pytorch3d.renderer import (
    look_at_view_transform,
    PointLights,
    PointsRasterizationSettings,
    PointsRenderer,
    PointsRasterizer,
    AlphaCompositor,
    OpenGLPerspectiveCameras,
    FoVPerspectiveCameras,
    PerspectiveCameras,
)
from pytorch3d.structures import Pointclouds


def compute_pose_from_camera_target(camera_pos, target_pos, up=np.array([0, 1, 0])):
    """
    Compute camera pose (camera-to-world transformation matrix)

    Args:
        camera_pos: numpy array of shape (3,), camera position in world coordinates
        target_pos: numpy array of shape (3,), target position in world coordinates

    Returns:
        c2w: numpy array of shape (4, 4), camera-to-world transformation matrix
    """
    # Convert inputs to numpy arrays if they aren't already
    camera_pos = np.array(camera_pos)
    target_pos = np.array(target_pos)

    # Compute camera axes
    z_axis = camera_pos - target_pos  # Forward direction (reversed because camera looks toward -z)
    z_axis = z_axis / np.linalg.norm(z_axis)  # Normalize

    x_axis = np.cross(up, z_axis)  # Right direction
    x_axis = x_axis / np.linalg.norm(x_axis)  # Normalize

    y_axis = np.cross(z_axis, x_axis)  # Up direction
    y_axis = y_axis / np.linalg.norm(y_axis)  # Normalize

    # Build rotation matrix
    R = np.stack([x_axis, y_axis, z_axis], axis=1)

    # Build 4x4 transformation matrix
    c2w = np.eye(4)
    c2w[:3, :3] = R
    c2w[:3, 3] = camera_pos
    # c2w[:4, 2] *= -1
    return c2w


def get_camera_pose(view_p, center, up=torch.tensor([0, 1, 0])):
    """
    Compute the camera-to-world transformation matrix.

    Args:
        view_p (torch.Tensor): Camera position, shape (3,).
        center (torch.Tensor): Look-at point, shape (3,).
        up (torch.Tensor): Up direction, shape (3,).

    Returns:
        torch.Tensor: c2w transformation matrix, shape (4, 4).
    """
    # Compute the forward, right, and up vectors
    # forward = (center - view_p)
    # forward = forward / torch.norm(forward)
    # up = up.to(center)
    # right = torch.cross(up, forward)
    # right = right / torch.norm(right)
    #
    # true_up = torch.cross(forward, right)
    # true_up = true_up / torch.norm(true_up)
    #
    # # Create rotation matrix
    # R = torch.stack([right, true_up, forward], dim=1)  # Shape (3,3)

    # Compute camera Z axis (points towards -Z in PyTorch3D)
    camera_z = view_p - center  # Direction from center to eye
    camera_z = camera_z / torch.norm(camera_z, dim=1, keepdim=True)

    # Compute camera X axis (right)
    camera_x = torch.cross(up, camera_z)
    camera_x = camera_x / torch.norm(camera_x, dim=1, keepdim=True)

    # Compute camera Y axis (up)
    camera_y = torch.cross(camera_z, camera_x)

    # Construct rotation matrix R (world to camera)
    R = torch.stack([camera_x, camera_y, camera_z], dim=1)  # (1, 3, 3)

    # Create translation vector
    t = view_p

    # Assemble into a homogeneous transformation matrix
    c2w = torch.eye(4)
    c2w[:3, :3] = R
    c2w[:3, 3] = t

    return c2w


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


def render_point_cloud(points_np, colors_np, c2w_matrix, image_size=512, point_radius=0.01):
    """
    Renders a point cloud given points, colors, and a camera-to-world matrix.

    Args:
        points_np (np.ndarray): Nx3 array of point coordinates.
        colors_np (np.ndarray): Nx3 array of point colors (values in [0, 1]).
        c2w_matrix (np.ndarray): 4x4 camera-to-world transformation matrix.
        image_size (int): Size of the output image (image_size x image_size).
        point_radius (float): Radius of rendered points.

    Returns:
        np.ndarray: Rendered image as a (image_size, image_size, 3) array.
    """
    device = torch.device("cuda:0") if torch.cuda.is_available() else torch.device("cpu")

    # Convert to PyTorch tensors
    points = torch.from_numpy(points_np).float().to(device)  # Shape: (N, 3)
    colors = torch.from_numpy(colors_np).float().to(device)  # Shape: (N, 3)

    # Create a Pointclouds object
    point_cloud = Pointclouds(points=[points], features=[colors])

    # Convert c2w to PyTorch tensor
    c2w = torch.from_numpy(c2w_matrix).float().to(device)

    # Invert to get world-to-camera matrix
    w2c = torch.inverse(c2w)

    # Extract rotation and translation
    R = w2c[:3, :3].unsqueeze(0)  # Shape: (1, 3, 3)
    T = w2c[:3, 3].unsqueeze(0)  # Shape: (1, 3)

    # Define camera
    cameras = OpenGLPerspectiveCameras(R=R, T=T, device=device)

    # Define rasterization settings
    raster_settings = PointsRasterizationSettings(
        image_size=image_size,
        radius=point_radius,
        points_per_pixel=10
    )

    # Create rasterizer and shader
    rasterizer = PointsRasterizer(cameras=cameras, raster_settings=raster_settings)
    renderer = PointsRenderer(
        rasterizer=rasterizer,
        compositor=AlphaCompositor(background_color=(0, 0, 0))
    )

    # Render the image
    images = renderer(point_cloud, cameras=cameras)

    # Convert to NumPy
    image = images[0, ..., :3].cpu().numpy()

    return image


def swap_yz_axis(c2w):
    # Split the c2w into rotation and translation components
    R = c2w[:3, :3]
    t = c2w[:3, 3]

    # Swap y and z in the rotation matrix
    R_swapped = R[[0, 2, 1], :]

    # Swap y and z in the translation vector
    t_swapped = t[[0, 2, 1]]

    # Combine the rotation and translation back into a 4x4 matrix
    c2w_swapped = np.eye(4)
    c2w_swapped[:3, :3] = R_swapped
    c2w_swapped[:3, 3] = t_swapped
    # print(c2w_swapped)
    return c2w_swapped


def pose_alignment(input_poses,
                   input_local_offset, input_local_scale,
                   input_local_shape_scale, input_swap_yz=False):
    print('global_offset:{}   global_scale:{}  input_local_shape_scale:{}'.format(input_local_offset, input_local_scale,
                                                                                  input_local_shape_scale))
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

    if input_swap_yz:
        for cur_idx in range(new_poses.shape[0]):
            new_poses[cur_idx] = swap_yz_axis(new_poses[cur_idx])

    # new_poses = np.linalg.inv(new_poses)
    return new_poses


def convert_to_torch3d_camera_objects_old(c2w_tensor, render_size, focal, device='cpu'):
    """
    将nx4x4的c2w tensor转换为PyTorch3D相机对象列表

    Args:
        c2w_tensor: torch.Tensor, shape为(n,4,4)的c2w矩阵
        render_size: tuple, 渲染尺寸 (width, height)
        focal: float, 焦距
        device: str, 设备类型

    Returns:
        list: PyTorch3D相机对象列表
    """
    torch3d_pose_list = []
    n = c2w_tensor.shape[0]

    # 确保输入tensor在正确的设备上
    c2w_tensor = c2w_tensor.to(device).to(torch.float32)

    for i in range(n):
        cur_c2w = c2w_tensor[i]

        cur_c2w[:3, [0, 1]] *= -1

        cur_c2w_R = cur_c2w[:3, :3]
        cur_w2c = torch.inverse(cur_c2w)

        # 注意pytorch3d的相机需要的T是w2c里的T， R是w2c里的R.T，即c2w里的R
        cur_w2c_T = cur_w2c[:3, -1]

        # 增加batch维度
        cur_c2w_R = cur_c2w_R.unsqueeze(0)
        cur_w2c_T = cur_w2c_T.unsqueeze(0)

        cur_camera = PerspectiveCameras(
            focal_length=focal,
            principal_point=((render_size[0] / 2, render_size[1] / 2),),
            image_size=((render_size[1], render_size[0]),),
            R=cur_c2w_R,
            T=cur_w2c_T,
            in_ndc=False,
            device=device
        )
        torch3d_pose_list.append(cur_camera)

    return torch3d_pose_list


if __name__ == '__main__':
    debug = True

    resolution = 360
    voxel_len = 1.0 / resolution
    render_width = 1280
    render_height = 720
    render_size = (1280, 720)
    focal = 2041.66146
    device = 'cuda' if torch.cuda.is_available() else 'cpu'



    ref_idx = 1
    for scene_idx in range(9):
        voxel_path = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/video_results/landmark_l1_0001_idx406_-73.9564429005176_40.796466695851294_-73.95051807109105_40.80096917142579/scene_r{}.pkl'.format(scene_idx)
        voxel_dict = torch.load(voxel_path, weights_only=False, map_location='cpu')

        path_splits = voxel_path.split('/')
        file_name = "{}_{}".format(path_splits[-2], path_splits[-1][:-4])

        src_points = voxel_dict['grid_idxs'] * voxel_len
        latents = voxel_dict['latents']
        rgb_colors = (latents[:, 3:6] + 1) / 2

        src_points = to_tensor(src_points)
        points = src_points.clone().to(torch.float32)
        # points[:, 2] = src_points[:, 1]
        # points[:, 1] = src_points[:, 2]
        # points = src_points[:, [0, 2, 1]]  # xyz->xzy

        ref_names = voxel_dict['ref_path']
        ref_poses = voxel_dict['ref_pose']
        ref_scores = voxel_dict['ref_score']
        ref_dir = voxel_dict['ref_dir']
        for ref_idx in range(len(ref_names)):
            image_path = os.path.join(ref_dir, ref_names[ref_idx])
            src_image = cv2.imread(image_path)
            c2w = np.stack(ref_poses, axis=0)[ref_idx:ref_idx + 1]
    
            c2w = pose_alignment(c2w,
                                 input_local_offset=voxel_dict['offset'],
                                 input_local_scale=voxel_dict['scale'],
                                 input_local_shape_scale=voxel_dict['shape_scale'],
                                 input_swap_yz=False)
    
            src_input_pose = copy.deepcopy(c2w)
            src_input_pose[:, :3, 1:3] *= -1
            src_input_pose = to_tensor(src_input_pose, device).to(torch.float32)
    
            c2w = to_tensor(c2w, device).to(torch.float32)
            c2w[:, :3, 2] *= -1
            c2w[:, :3, 0] *= -1
    
            mean_points = torch.mean(points, dim=0).to(torch.float32).reshape(1, 3)
            ref_w2c = torch.inverse(c2w)
            # ref_R, ref_T = ref_w2c[:, :3, :3].reshape(-1, 3, 3), ref_w2c[:, :3, 3].reshape(-1, 3)
            ref_c2w_R = c2w[:, :3, :3].reshape(-1, 3, 3)
            ref_w2c_T = ref_w2c[:, :3, 3].reshape(-1, 3)
    
            # xyz = c2w[0:1, :3, 3] * 0 + 1.0
            # print('Camera Position:', xyz, ' mean_points:', mean_points, ' Ref T:', c2w[0:1, :3, 3])
            # c2w_R, w2c_T = look_at_view_transform(eye=xyz, at=mean_points)
            # c2w_R, w2c_T = c2w_R.to(device).to(torch.float32), w2c_T.to(device).to(torch.float32)
            #
            # look_w2c = torch.eye(4, device=device, dtype=torch.float32)  # torch.cat([w2c_R, w2c_T[:, None, :]], dim=-1)
            # look_w2c[:3, :3] = c2w_R[0].transpose(1, 0)
            # look_w2c[:3, 3] = w2c_T[0]
            # look_c2w = torch.inverse(look_w2c)
            # print('Camera Position:', xyz, ' TransT:', w2c_T)
            # print('Camera Rotation c2w_R:', c2w_R, ' LookAt c2w_T:', look_c2w[:3, 3])
            #
            # look_camera = PerspectiveCameras(
            #     focal_length=focal,
            #     principal_point=((render_size[0] / 2, render_size[1] / 2),),
            #     image_size=((render_size[1], render_size[0]),),
            #     R=c2w_R,
            #     T=w2c_T,
            #     in_ndc=False,
            #     device=device
            # )
    
            src_pose = convert_to_torch3d_camera_objects_old(src_input_pose, render_size, focal, device=device)[0]
    
            ref_camera = PerspectiveCameras(
                focal_length=focal,
                principal_point=((render_size[0] / 2, render_size[1] / 2),),
                image_size=((render_size[1], render_size[0]),),
                R=ref_c2w_R,
                T=ref_w2c_T,
                in_ndc=False,
                device=device
            )
    
            points = to_tensor(points, device=device)
            colors = to_tensor(rgb_colors, device=device)
            point_cloud = Pointclouds(points=[points.to(torch.float32)], features=[colors.to(torch.float32)])
    
            # Step 6: Setup rasterization and rendering
            raster_settings = PointsRasterizationSettings(
                image_size=(render_size[1], render_size[0]),
                radius=0.01,  # Size of each point in NDC
                points_per_pixel=10  # Max number of points to consider per pixel
            )
            rasterizer = PointsRasterizer(cameras=ref_camera, raster_settings=raster_settings)
            renderer = PointsRenderer(rasterizer=rasterizer, compositor=AlphaCompositor())
            ref_image = renderer(point_cloud)  # Shape: (1, H, W, 4)
    
            rasterizer2 = PointsRasterizer(cameras=src_pose, raster_settings=raster_settings)
            renderer2 = PointsRenderer(rasterizer=rasterizer2, compositor=AlphaCompositor())
            old_image = renderer2(point_cloud)  # Shape: (1, H, W, 4)
    
            ref_image = torch.cat([ref_image, old_image], dim=2)
    
            rendered_image = ref_image
            rendered_image = torch.clip(rendered_image * 255, 0, 255)
            rendered_image = rendered_image[0, :, :, :3].cpu().detach().numpy().astype(np.uint8)
            rendered_image = np.concatenate([rendered_image, src_image], axis=1)
            save_dir = './debugs/'
            os.makedirs(save_dir, exist_ok=True)
            id = np.random.randint(0, 10000, (1,))[0]
            save_path = './debugs/scene{}_pose{}_align{}.jpg'.format(scene_idx, ref_idx, id)
            cv2.imwrite(save_path, rendered_image)
        
            print('Image Save to: {}'.format(save_path))