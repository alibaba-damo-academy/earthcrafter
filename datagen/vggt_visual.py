# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the license found in the
# LICENSE file in the root directory of this source tree.
import sys
import os
import glob
import time
import threading
import argparse
from typing import List, Optional

import numpy as np
import torch
from tqdm.auto import tqdm
import open3d as o3d
import cv2
import copy

sys.path.append('/mnt/3d_shuyao/dl/vggt')
from vggt.models.vggt import VGGT
from vggt.utils.load_fn import load_and_preprocess_images
from vggt.utils.geometry import closed_form_inverse_se3, unproject_depth_map_to_point_map
from vggt.utils.pose_enc import pose_encoding_to_extri_intri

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


def get_filename(input_path, with_suffix=False):
    base_name = os.path.basename(input_path)

    if with_suffix:
        return base_name
    result = base_name.rfind('.')
    if result < 0:
        return base_name
    else:
        return base_name[0:result]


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


def preprocess_point_cloud(pcd, voxel_size=0.2):
    """
    Downsample the point cloud and estimate normals.
    """
    print("Downsampling the point cloud with a voxel size of %.3f..." % voxel_size)
    pcd_down = pcd.voxel_down_sample(voxel_size)

    print("Estimating normals...")
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
    )
    return pcd_down


def segment_ground_plane(pcd, distance_threshold=0.3, ransac_n=3, num_iterations=1000):
    """
    Segment the ground plane using RANSAC.
    """
    # print("Segmenting the ground plane...")
    plane_model, inliers = pcd.segment_plane(distance_threshold=distance_threshold,
                                             ransac_n=ransac_n,
                                             num_iterations=num_iterations)
    [a, b, c, d] = plane_model
    # print(f"Plane equation: {a:.4f}x + {b:.4f}y + {c:.4f}z + {d:.4f} = 0")
    plane = pcd.select_by_index(inliers)
    non_plane = pcd.select_by_index(inliers, invert=True)
    return plane, non_plane, plane_model


def compute_rotation_matrix(plane_model):
    """
    Compute the rotation matrix to align the plane normal to the Z-axis.
    """
    [a, b, c, d] = plane_model
    normal = np.array([a, b, c])
    normal = normal / np.linalg.norm(normal)
    # print(f"Normal vector of the plane: {normal}")

    # Desired normal is [0, 0, 1]
    desired_normal = np.array([0, 0, 1])

    # Compute rotation axis (cross product) and angle
    rotation_axis = np.cross(normal, desired_normal)
    if np.linalg.norm(rotation_axis) < 1e-6:
        # The normals are already aligned
        # print("The plane is already aligned to the Z-axis.")
        return np.identity(3)
    rotation_axis = rotation_axis / np.linalg.norm(rotation_axis)
    angle = np.arccos(np.clip(np.dot(normal, desired_normal), -1.0, 1.0))
    # print(f"Rotation axis: {rotation_axis}, angle: {np.degrees(angle):.2f} degrees")

    # Compute rotation matrix using Rodrigues' rotation formula
    K = np.array([[0, -rotation_axis[2], rotation_axis[1]],
                  [rotation_axis[2], 0, -rotation_axis[0]],
                  [-rotation_axis[1], rotation_axis[0], 0]])
    R = np.identity(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)
    return R


def align_point_cloud(pcd, R, center=None):
    """
    Rotate the point cloud using the rotation matrix R.
    Optionally translate so that the specified center is at the origin.
    """
    pcd_copy = copy.deepcopy(pcd)
    if center is not None:
        pcd_copy.translate(-center)
    pcd_copy.rotate(R, center=(0, 0, 0))
    return pcd_copy


def get_colibration_matrix(input_points, input_colors, input_confs, input_conf_threshold=50):
    init_threshold_val = np.percentile(input_confs, input_conf_threshold)
    init_conf_mask = (input_confs >= init_threshold_val) & (input_confs > 0.1)

    points_centered = input_points[init_conf_mask]
    colors_flat = input_colors[init_conf_mask]

    map_points = to_numpy(points_centered)
    colors = to_numpy(colors_flat)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(map_points)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    # Preprocess the point cloud
    pcd_down = preprocess_point_cloud(pcd, voxel_size=0.005)

    # Segment the ground plane
    plane, non_plane, plane_model = segment_ground_plane(pcd_down,
                                                         distance_threshold=0.5,
                                                         ransac_n=3,
                                                         num_iterations=1000)

    print(f"Ground plane has {np.asarray(plane.points).shape[0]} points.")
    print(f"Non-ground cloud has {np.asarray(non_plane.points).shape[0]} points.")

    # Compute rotation matrix to align the ground plane to the Z-axis
    R = compute_rotation_matrix(plane_model)
    return R


def convert_to_torch3d_camera_objects(gs_c2w_tensor, render_size, focal, device='cpu'):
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
    n = gs_c2w_tensor.shape[0]

    # 确保输入tensor在正确的设备上
    gs_c2w_tensor = gs_c2w_tensor.to(device).to(torch.float32)

    for i in range(n):
        cur_gs_c2w = gs_c2w_tensor[i]

        cur_nerf_c2w = cur_gs_c2w.clone()
        cur_nerf_c2w[:3, 1:3] *= -1

        cur_torch3d_c2w = cur_nerf_c2w.clone()
        cur_torch3d_c2w[:3, 2] *= -1
        cur_torch3d_c2w[:3, 0] *= -1

        cur_torch3d_c2w_R = cur_torch3d_c2w[:3, :3]

        cur_torch3d_w2c = torch.inverse(cur_torch3d_c2w)
        cur_torch3d_w2c_T = cur_torch3d_w2c[:3, -1]

        cur_torch3d_c2w_R = cur_torch3d_c2w_R.unsqueeze(0)
        cur_torch3d_w2c_T = cur_torch3d_w2c_T.unsqueeze(0)

        cur_camera = PerspectiveCameras(
            focal_length=focal,
            principal_point=((render_size[0] / 2, render_size[1] / 2),),
            image_size=((render_size[1], render_size[0]),),
            R=cur_torch3d_c2w_R,
            T=cur_torch3d_w2c_T,
            in_ndc=False,
            device=device
        )
        torch3d_pose_list.append(cur_camera)

    return torch3d_pose_list


def vggt_pred(pred_dict: dict):
    """
    Visualize predicted 3D points and camera poses with viser.

    Args:
        pred_dict (dict):
            {
                "images": (S, 3, H, W)   - Input images,
                "world_points": (S, H, W, 3),
                "world_points_conf": (S, H, W),
                "depth": (S, H, W, 1),
                "depth_conf": (S, H, W),
                "extrinsic": (S, 3, 4),
                "intrinsic": (S, 3, 3),
            }
        port (int): Port number for the viser server.
        init_conf_threshold (float): Initial percentage of low-confidence points to filter out.
        use_point_map (bool): Whether to visualize world_points or use depth-based points.
        mask_sky (bool): Whether to apply sky segmentation to filter out sky points.
        image_folder (str): Path to the folder containing input images.
    """

    # Unpack prediction dict
    images = pred_dict["images"]  # (S, 3, H, W)
    world_points_map = pred_dict["world_points"]  # (S, H, W, 3)
    conf_map = pred_dict["world_points_conf"]  # (S, H, W)

    depth_map = pred_dict["depth"]  # (S, H, W, 1)
    depth_conf = pred_dict["depth_conf"]  # (S, H, W)

    extrinsics_cam = pred_dict["extrinsic"]  # (S, 3, 4)
    intrinsics_cam = pred_dict["intrinsic"]  # (S, 3, 3)

    # Compute world points from depth if not using the precomputed point map
    world_points = unproject_depth_map_to_point_map(depth_map, extrinsics_cam, intrinsics_cam)
    conf = depth_conf

    # Convert images from (S, 3, H, W) to (S, H, W, 3)
    # Then flatten everything for the point cloud
    colors = images.transpose(0, 2, 3, 1)  # now (S, H, W, 3)
    S, H, W, _ = world_points.shape

    # Flatten
    points = world_points.reshape(-1, 3)
    colors_flat = colors.reshape(-1, 3)
    conf_flat = conf.reshape(-1)

    cam_to_world_mat = closed_form_inverse_se3(extrinsics_cam)  # shape (S, 4, 4) typically
    # For convenience, we store only (3,4) portion
    cam_to_world = cam_to_world_mat[:, :3, :]

    # Compute scene center and recenter
    scene_center = np.mean(points, axis=0)
    points_centered = points - scene_center
    cam_to_world[..., -1] -= scene_center
    return points_centered, colors_flat, conf_flat, cam_to_world, intrinsics_cam


# Helper functions for sky segmentation
parser = argparse.ArgumentParser(description="VGGT demo with viser for 3D visualization")
parser.add_argument(
    "--image_folder", type=str, default="examples/kitchen/images/", help="Path to folder containing images"
)
parser.add_argument(
    "--save_dir", type=str, default="results/", help="Path to folder containing images"
)
parser.add_argument("--use_point_map", action="store_true", help="Use point map instead of depth-based points")
parser.add_argument("--background_mode", action="store_true", help="Run the viser server in background mode")
parser.add_argument(
    "--conf_threshold", type=float, default=25.0, help="Initial percentage of low-confidence points to filter out"
)
parser.add_argument("--mask_sky", action="store_true", help="Apply sky segmentation to filter out sky points")


def main():
    """
    Main function for the VGGT demo with viser for 3D visualization.

    This function:
    1. Loads the VGGT model
    2. Processes input images from the specified folder
    3. Runs inference to generate 3D points and camera poses
    4. Optionally applies sky segmentation to filter out sky points
    5. Visualizes the results using viser

    Command-line arguments:
    --image_folder: Path to folder containing input images
    --use_point_map: Use point map instead of depth-based points
    --background_mode: Run the viser server in background mode
    --port: Port number for the viser server
    --conf_threshold: Initial percentage of low-confidence points to filter out
    --mask_sky: Apply sky segmentation to filter out sky points
    """
    args = parser.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Initializing and loading VGGT model...")
    model = VGGT.from_pretrained("facebook/VGGT-1B")

    # model = VGGT()
    # _URL = "https://huggingface.co/facebook/VGGT-1B/resolve/main/model.pt"
    # model.load_state_dict(torch.hub.load_state_dict_from_url(_URL))

    model.eval()
    model = model.to(device)

    data_list = []
    collect_dir_path_recurisive_to_list(args.image_folder, data_list, suffixs=['jpg'])
    # Use the provided image folder path
    print(f"Loading images from {args.image_folder}...")
    image_names = glob.glob(os.path.join(args.image_folder, "*"))
    print(f"Found {len(image_names)} images")

    save_dir = args.save_dir
    for cur_idx, cur_image_name in enumerate(data_list):

        images = load_and_preprocess_images([cur_image_name]).to(device)
        print(f"Preprocessed images shape: {images.shape}")

        src_image = cv2.imread(cur_image_name)
        cur_render_shape = src_image.shape[:2]

        print("Running inference...")
        dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16

        with torch.no_grad():
            with torch.cuda.amp.autocast(dtype=dtype):
                predictions = model(images)

        print("Converting pose encoding to extrinsic and intrinsic matrices...")
        extrinsic, intrinsic = pose_encoding_to_extri_intri(predictions["pose_enc"], images.shape[-2:])
        predictions["extrinsic"] = extrinsic
        predictions["intrinsic"] = intrinsic

        print("Processing model outputs...")
        for key in predictions.keys():
            if isinstance(predictions[key], torch.Tensor):
                predictions[key] = predictions[key].cpu().numpy().squeeze(
                    0)  # remove batch dimension and convert to numpy

        if args.use_point_map:
            print("Visualizing 3D points from point map")
        else:
            print("Visualizing 3D points by unprojecting depth map by cameras")

        if args.mask_sky:
            print("Sky segmentation enabled - will filter out sky points")

        print("Starting viser visualization...")
        init_conf_threshold = args.conf_threshold
        points_centered, colors_flat, conf_flat, cam_to_world, intrinsics_cam = vggt_pred(predictions)

        cur_colibration_R = get_colibration_matrix(points_centered, colors_flat, conf_flat)
        # Align the original point cloud (not the downsampled one)

        cur_colibration_R = to_tensor(cur_colibration_R, device).to(torch.float32)
        cur_cam_to_world = to_tensor(cam_to_world, device).to(torch.float32)[0]
        cur_intrinsics_cam = to_tensor(intrinsics_cam, device).to(torch.float32)[0]

        cur_init_threshold_val = np.percentile(conf_flat, init_conf_threshold)
        cur_init_conf_mask = (conf_flat >= cur_init_threshold_val) & (conf_flat > 0.1)
        cur_points_centered = points_centered[cur_init_conf_mask]
        cur_colors_flat = colors_flat[cur_init_conf_mask]

        cur_colors_flat = to_tensor(cur_colors_flat, device).to(torch.float32)
        cur_points_centered = to_tensor(cur_points_centered, device).to(torch.float32)
        cur_colibrated_points = cur_points_centered

        cur_colibrated_points = cur_points_centered @ cur_colibration_R.T
        cur_cam_to_world[:3, 3:4] = cur_colibration_R @ cur_cam_to_world[:3, 3:4]  # 1x3 @ 3x3
        cur_cam_to_world[:3, :3] = cur_colibration_R @ cur_cam_to_world[:3, :3]  # 1x3 @ 3x3

        # flip Z to align the direction of city mesh
        # cur_colibrated_points[:, 2] = -cur_colibrated_points[:, 2]
        cur_cam_to_world[2, :] = -cur_cam_to_world[2, :]
        # cur_cam_to_world[:3, 0] *= -1
        cur_cam_to_world[:3, 1] *= -1
        cur_cam_to_world[:3, 2] *= -1

        cur_gs_param_temp = cur_cam_to_world.clone()
        cur_gs_param_temp[:3, 1:3] *= -1

        cur_gs_param = torch.eye(4, device=device, dtype=torch.float32)
        cur_gs_param[:3, :] = cur_gs_param_temp

        cur_render_size = (cur_render_shape[1], cur_render_shape[0])
        cur_focal = cur_intrinsics_cam[0, 0]* (cur_render_size[0] / 518.0 )
        cur_voxel_cameras = \
        convert_to_torch3d_camera_objects(cur_gs_param.unsqueeze(0), cur_render_size, cur_focal, device=device)[0]

        point_cloud = Pointclouds(points=[cur_colibrated_points.to(torch.float32)],
                                  features=[cur_colors_flat.to(torch.float32)])
        raster_settings = PointsRasterizationSettings(
            image_size=(cur_render_size[1], cur_render_size[0]),
            radius=0.01,  # Size of each point in NDC
            points_per_pixel=5  # Max number of points to consider per pixel
        )
        rasterizer = PointsRasterizer(cameras=cur_voxel_cameras, raster_settings=raster_settings)
        renderer = PointsRenderer(rasterizer=rasterizer, compositor=AlphaCompositor())
        rendered_image = renderer(point_cloud)  # Shape: (1, H, W, 4)

        cur_frame_name = get_filename(cur_image_name)
        rendered_image = torch.clip(rendered_image * 255, 0, 255)
        rendered_image = rendered_image[0, :, :, :3].cpu().detach().numpy().astype(np.uint8)
        rendered_image = np.concatenate([rendered_image[:, :, ::-1], src_image], axis=1)
        save_dir = './debugs/'
        os.makedirs(save_dir, exist_ok=True)
        id = np.random.randint(0, 10000, (1,))[0]
        save_path = './debugs/{}_{}.jpg'.format(cur_frame_name, id)
        cv2.imwrite(save_path, rendered_image)

        print('Image Save to: {}'.format(save_path))
        # break


if __name__ == "__main__":
    main()