import torch
import numpy as np
import sys

sys.path.append('/root/dl/trellis/')

import math
from easydict import EasyDict as edict
import numpy as np
from earthcrafter.representations.gaussian import Gaussian
import torch.nn.functional as F
from easydict import EasyDict as edict
from gsplat.rendering import rasterization_2dgs
from earthcrafter.renderers.prepare_voxel_data import *
from earthcrafter.renderers.gaussian_2dgs_render import render_2dgs


def rgb_to_sh(rgb):
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def visual_feat(input_feat):
    min_feat = torch.min(input_feat, dim=0, keepdim=True)[0]
    max_feat = torch.max(input_feat, dim=0, keepdim=True)[0]
    print(min_feat.shape, max_feat.shape)
    norm_feat = (input_feat - min_feat) / max_feat
    return norm_feat


def generate_circular_c2ws(voxel_idxs, voxel_len,
                           radius=2.0,  # Radius of the circle
                           height=2.0,  # Height in Z axis
                           n_frames=60):
    """
    Generate camera-to-world poses for a circular path.
    Returns a list of 4x4 camera-to-world transformation matrices.
    """
    points = voxel_idxs.to(torch.float32) * voxel_len
    scene_centers = torch.mean(points, dim=0).cpu().numpy()
    # print('scene_centers:', scene_centers)

    poses = []
    for i in range(n_frames):
        # Calculate angle for current frame (counter-clockwise rotation)
        angle = (i * 2 * np.pi / n_frames)

        # Calculate camera position on the circle (in XY plane)
        cam_x = scene_centers[0] + radius * np.cos(angle)
        cam_y = scene_centers[1] + radius * np.sin(angle)
        cam_z = scene_centers[2] + height
        camera_position = np.array([cam_x, cam_y, cam_z])

        # Calculate camera orientation
        forward = scene_centers - camera_position
        forward = forward / np.linalg.norm(forward)

        # Right vector (cross product of forward and world up)
        world_up = np.array([0, 0, 1])  # Z is up
        right = np.cross(forward, world_up)
        right = right / np.linalg.norm(right)

        # Up vector (cross product of right and forward)
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)

        # Construct camera-to-world transformation matrix
        c2w = np.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = -up
        c2w[:3, 2] = forward
        c2w[:3, 3] = camera_position
        poses.append(c2w)

    poses = torch.from_numpy(np.array(poses)).to(torch.float32).to(voxel_idxs.device)
    return poses


def generate_spiral_c2ws(voxel_idxs, voxel_len,
                         radius=2.0,  # Radius of the circle
                         height_range=[0.5, 2.5],  # Height in Z axis
                         num_circles=2,
                         n_frames=60, final_horitional_scale=0.2):
    """
    Generate camera-to-world poses for a circular path.
    Returns a list of 4x4 camera-to-world transformation matrices.
    """
    points = voxel_idxs.to(torch.float32) * voxel_len
    min_coords = torch.min(points, dim=0)[0]
    max_coords = torch.max(points, dim=0)[0]
    scene_centers = (min_coords + max_coords) / 2
    scene_centers = scene_centers.cpu().numpy()
    # print('scene_centers:', scene_centers)
    min_height = height_range[0]
    max_height = height_range[1]
    height_range = max_height - min_height
    poses = []
    for i in range(n_frames):
        # Calculate angle for current frame (counter-clockwise rotation)
        cur_rate = i / n_frames
        angle = cur_rate * 2 * np.pi * num_circles
        # Calculate camera position on the circle (in XY plane)
        cam_x = scene_centers[0] + radius * np.cos(angle) * (2.0 - cur_rate * 1.5)
        cam_y = scene_centers[1] + radius * np.sin(angle) * (2.0 - cur_rate * 1.5)
        cam_z = scene_centers[2] + max_height - cur_rate * height_range
        camera_position = np.array([cam_x, cam_y, cam_z])

        target_angle = angle + np.pi
        target_x = scene_centers[0] + radius * np.cos(target_angle) * final_horitional_scale  # * (1.0 - cur_rate)
        target_y = scene_centers[1] + radius * np.sin(target_angle) * final_horitional_scale  # * (1.0 - cur_rate)
        target_z = scene_centers[2] / 2
        target_position = np.array([target_x, target_y, target_z])

        # Calculate camera orientation
        forward = target_position - camera_position
        forward = forward / np.linalg.norm(forward)

        # Right vector (cross product of forward and world up)
        world_up = np.array([0, 0, 1])  # Z is up
        right = np.cross(forward, world_up)
        right = right / np.linalg.norm(right)

        # Up vector (cross product of right and forward)
        up = np.cross(right, forward)
        up = up / np.linalg.norm(up)

        # Construct camera-to-world transformation matrix
        c2w = np.eye(4)
        c2w[:3, 0] = right
        c2w[:3, 1] = -up
        c2w[:3, 2] = forward
        c2w[:3, 3] = camera_position
        poses.append(c2w)

    poses = torch.from_numpy(np.array(poses)).to(torch.float32).to(voxel_idxs.device)
    return poses


def generate_vertical_c2w(voxel_idxs, voxel_len,
                          height_range=[0.5, 2.5],  # Height in Z axis
                          num_circles=2,
                          n_frames=60):
    """
    Generate camera-to-world poses for a circular path.
    Returns a list of 4x4 camera-to-world transformation matrices.
    """
    points = voxel_idxs.to(torch.float32) * voxel_len
    min_coords = torch.min(points, dim=0)[0]
    max_coords = torch.max(points, dim=0)[0]
    scene_centers = (min_coords + max_coords) / 2
    scene_centers = scene_centers.cpu().numpy()

    min_height = height_range[0]
    max_height = height_range[1] * 5.0
    height_range = max_height - min_height
    poses = []
    # Calculate camera position on the circle (in XY plane)
    cam_x = scene_centers[0]
    cam_y = scene_centers[1]
    cam_z = scene_centers[2] + 2.9466666666666663 #determined by render size and scene range
    camera_position = np.array([cam_x, cam_y, cam_z])

    target_x = scene_centers[0]
    target_y = scene_centers[1]
    target_z = scene_centers[2]
    target_position = np.array([target_x, target_y, target_z])

    # Calculate camera orientation
    forward = target_position - camera_position
    forward = forward / np.linalg.norm(forward)

    # Right vector (cross product of forward and world up)
    world_up = np.array([0, 0, 1])  # Z is up
    right = np.cross(forward, world_up)
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1, 0, 0])
    else:
        right = right / np.linalg.norm(right)

    # Up vector (cross product of right and forward)
    up = np.cross(right, forward)
    up = up / np.linalg.norm(up)

    # Construct camera-to-world transformation matrix
    c2w = np.eye(4)
    c2w[:3, 0] = right
    c2w[:3, 1] = -up
    c2w[:3, 2] = forward
    c2w[:3, 3] = camera_position
    poses.append(c2w)

    poses = torch.from_numpy(np.array(poses)).to(torch.float32).to(voxel_idxs.device)
    return poses


def test_local_pipeline():
    from earthcrafter.dataloaders.sp_vae_loader2 import GSVAEDataset2 as GSVAEDataset
    val_path = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/val_height_group20_minval8.lst'
    device = 'cuda' if torch.cuda.is_available() else 'cpu'

    resolution = 360
    voxel_len = 1.0 / resolution
    radius = resolution / 2 * voxel_len
    n_frames = 30
    height = resolution / 2 * voxel_len + 1.0
    height_range = [0.5, 1.5]

    render_shape = (720, 1280)
    dataloader = GSVAEDataset(val_path, split='val', train_iter=1000, load_ref_num=1,
                              train_height=render_shape[0], train_width=render_shape[1])

    for i in range(len(dataloader)):
        cur_data = dataloader.__getitem__(i)

        sp_tensor = cur_data['sp_tensor']
        voxel_idxs = sp_tensor.coords[sp_tensor.layout[0]][:, 1:]
        xyz = (voxel_idxs.float() + 0.5) / resolution
        xyz = xyz.cuda()
        feats = sp_tensor.feats[sp_tensor.layout[0]][:, :3].float()
        colors = (feats + 1.0) / 2.0

        representation = Gaussian(
            sh_degree=0,
            aabb=[-0.0, -0.0, -0.0, 1.0, 1.0, 1.0],
            scaling_bias=0.001,
            opacity_bias=0.01,
            scaling_activation='exp',
            device=device
        )

        opacities = torch.zeros((xyz.shape[0], 1), dtype=torch.float32).to(xyz) + 0.9
        scaling = torch.zeros((xyz.shape[0], 3), dtype=torch.float32).to(xyz) + voxel_len * 3
        rotation = torch.randn((xyz.shape[0], 4), dtype=torch.float32).to(xyz)
        rotation = rotation / torch.norm(rotation, dim=-1, keepdim=True)

        colors = colors[:, [2, 1, 0]].unsqueeze(1)
        colors = rgb_to_sh(colors).to(xyz)

        representation.from_xyz(xyz)
        representation.from_opacity(opacities=opacities)
        representation.from_scaling(scales=scaling)
        representation.from_features(features=colors)
        representation.from_rotation(rots=rotation)

        gt_image = cur_data['ref_images']
        ref_w2cs = cur_data['ref_w2cs'].to(xyz)
        intrinsic = cur_data['intrinsic'].to(xyz)

        # circle_poses = generate_circular_c2ws(voxel_idxs, voxel_len, radius=radius, height=height, n_frames=n_frames)
        circle_poses = generate_spiral_c2ws(voxel_idxs, voxel_len, radius=radius, height_range=height_range,
                                            n_frames=n_frames, num_circles=3)

        circle_poses = np.array(circle_poses)
        circle_poses = torch.from_numpy(circle_poses).to(xyz)
        circle_poses = torch.inverse(circle_poses)
        print(circle_poses.shape)

        for cur_frame_idx in range(ref_w2cs.shape[0]):
            cur_image = gt_image[cur_frame_idx].cpu().detach().numpy()
            cur_extr = circle_poses[cur_frame_idx:cur_frame_idx + 1]
            cur_intr = intrinsic[cur_frame_idx:cur_frame_idx + 1]

            cur_2dgs_result = render_2dgs(representation, cur_extr, cur_intr, render_shape=render_shape)
            cur_2dgs_image = cur_2dgs_result['render'][0, :, :, 0:3].cpu().detach().numpy()

            print(cur_2dgs_image.shape, cur_image.shape)
            save_dir = './image_visual/gs_trajectory_test/'
            os.makedirs(save_dir, exist_ok=True)
            cur_save_path = os.path.join(save_dir, 'render_{}_{}.jpg'.format(i, cur_frame_idx))
            cur_2dgs_image = np.clip(cur_2dgs_image * 255, 0, 255).astype(np.uint8)
            cur_image = np.clip(cur_image * 255, 0, 255).astype(np.uint8)
            cur_image = np.concatenate([cur_image, cur_2dgs_image], axis=1)
            cv2.imwrite(cur_save_path, cur_image)
            print('loss image: {}'.format(cur_save_path))


if __name__ == '__main__':
    import os
    import cv2

    test_local_pipeline()

