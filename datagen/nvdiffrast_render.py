# Basic types
import os
import sys
import math
import torch
import numpy as np
import nvdiffrast.torch as dr
import torch.nn.functional as F
from typing import (Optional, Tuple, Union, )

def get_projection_matrix(
        fovy, aspect_wh: float, near: float, far: float):
    batch_size = fovy.shape[0]
    proj_mtx = torch.zeros(batch_size, 4, 4, dtype=torch.float32)
    proj_mtx[:, 0, 0] = 1.0 / (torch.tan(fovy / 2.0) * aspect_wh)
    proj_mtx[:, 1, 1] = -1.0 / torch.tan(
        fovy / 2.0
    )  # add a negative sign here as the y axis is flipped in nvdiffrast output
    proj_mtx[:, 2, 2] = -(far + near) / (far - near)
    proj_mtx[:, 2, 3] = -2.0 * far * near / (far - near)
    proj_mtx[:, 3, 2] = -1.0
    return proj_mtx


def get_mvp_matrix(c2w, proj_mtx):
    # calculate w2c from c2w: R' = Rt, t' = -Rt * t
    # mathematically equivalent to (c2w)^-1
    w2c = torch.zeros(c2w.shape[0], 4, 4).to(c2w)
    w2c[:, :3, :3] = c2w[:, :3, :3].permute(0, 2, 1)
    w2c[:, :3, 3:] = -c2w[:, :3, :3].permute(0, 2, 1) @ c2w[:, :3, 3:]
    w2c[:, 3, 3] = 1.0
    # calculate mvp matrix by proj_mtx @ w2c (mv_mtx)
    mvp_mtx = proj_mtx @ w2c
    return mvp_mtx


def get_full_projection_matrix(c2w, proj_mtx):
    return (c2w.unsqueeze(0).bmm(proj_mtx.unsqueeze(0))).squeeze(0)


class NVDiffRasterizerContext:
    def __init__(self, context_type: str, device: torch.device, render_shape: (int, int), fov_deg: float) -> None:
        self.device = device
        self.ctx = self.initialize_context(context_type, device)

        self.render_H, self.render_W = render_shape[0:2]
        fovy_deg = torch.tensor(fov_deg).view(-1).to(device)
        fovy = fovy_deg * math.pi / 180

        self.proj_mtx = get_projection_matrix(fovy, self.render_W * 1.0 / self.render_H, 0.001, 1000.0).to(device)

    def initialize_context(
            self, context_type: str, device: torch.device
    ) -> Union[dr.RasterizeGLContext, dr.RasterizeCudaContext]:
        if context_type == "gl":
            return dr.RasterizeGLContext(device=device)
        elif context_type == "cuda":
            return dr.RasterizeCudaContext(device=device)
        else:
            raise ValueError(f"Unknown rasterizer context type: {context_type}")

    def vertex_transform(self, verts, mvp_mtx):
        verts_homo = torch.cat([verts, torch.ones([verts.shape[0], 1]).to(verts)], dim=-1)
        return torch.matmul(verts_homo, mvp_mtx.permute(0, 2, 1))

    def rasterize(self, pos, tri, resolution):
        # rasterize in instance mode (single topology)
        return dr.rasterize(self.ctx, pos.float(), tri.int(), resolution, grad_db=True)

    def rasterize_one(self, pos, tri, resolution):
        # rasterize one single mesh under a single viewpoint
        rast, rast_db = self.rasterize(pos[None, ...], tri, resolution)
        return rast[0], rast_db[0]

    def antialias(
            self,
            color,
            rast,
            pos,
            tri, ):
        return dr.antialias(color.float(), rast, pos.float(), tri.int())

    def interpolate(
            self,
            attr,
            rast,
            tri,
            rast_db=None,
            diff_attrs=None, ):
        return dr.interpolate(attr.float(), rast, tri.int(), rast_db=rast_db, diff_attrs=diff_attrs)

    def interpolate_one(
            self,
            attr,
            rast,
            tri,
            rast_db=None,
            diff_attrs=None,
    ):
        return self.interpolate(attr[None, ...], rast, tri, rast_db, diff_attrs)

    def render_scene_mesh(self, camera_pose, vertices, faces, return_depth=False):

        if isinstance(camera_pose, dict):
            cur_c2w = camera_pose['transform_matrix']
        else:
            cur_c2w = camera_pose

        if not isinstance(cur_c2w, np.ndarray):
            cur_c2w = np.array(cur_c2w)

        cur_c2w = torch.from_numpy(cur_c2w).to(vertices.device).reshape((1, 4, 4)).to(torch.float32)
        cur_mvp_mtx = get_mvp_matrix(cur_c2w, self.proj_mtx)

        cur_v_pos_clip = self.vertex_transform(vertices, cur_mvp_mtx)

        try:
            cur_rast, _ = self.rasterize(cur_v_pos_clip, faces, (self.render_H, self.render_W))
        except Exception as e:
            print('Render Error:{}'.format(e))
            if return_depth:
                return None, None
            else:
                return None

        if return_depth:
            depth = cur_v_pos_clip[..., 2:3].contiguous()  # nhw1
            depth, _ = self.interpolate(depth, cur_rast, faces)
            return cur_rast, depth
        # cur_pix_to_face = cur_rast[..., 3:4].to(torch.long) - 1
        return cur_rast

    def render_mesh_depth(self, camera_pose, vertices, faces):

        if isinstance(camera_pose, dict):
            cur_c2w = camera_pose['transform_matrix']
        else:
            cur_c2w = camera_pose

        if not isinstance(cur_c2w, np.ndarray):
            cur_c2w = np.array(cur_c2w)

        cur_c2w = torch.from_numpy(cur_c2w).to(vertices.device).reshape((1, 4, 4)).to(torch.float32)
        cur_mvp_mtx = get_mvp_matrix(cur_c2w.clone(), self.proj_mtx)

        cur_v_pos_clip = self.vertex_transform(vertices, cur_mvp_mtx)

        try:
            cur_rast, _ = self.rasterize(cur_v_pos_clip, faces, (self.render_H, self.render_W))
        except Exception as e:
            print('Render Depth Error:{}'.format(e))
            return None, None

        depth = cur_v_pos_clip[..., 2:3].contiguous() #nhw1
        depth, _ = self.interpolate(depth, cur_rast, faces)
        return depth.squeeze(), cur_c2w[0]


if __name__ == '__main__':
    import cv2
    import json
    import math
    import trimesh
    import numpy as np

    mesh_path = '/root/data/real_city/video_results/landmark_l1_0001_idx657_-74.17778801715494_40.915976993138585_-74.17185252978027_40.92047937512454/scene_mesh_512.ply'
    pose_path = '/root/data/real_city/video_results/landmark_l1_0001_idx657_-74.17778801715494_40.915976993138585_-74.17185252978027_40.92047937512454/'
    save_dir = './temp/nv_render_test'
    os.makedirs(save_dir, exist_ok=True)

    device = 'cuda'
    with open(os.path.join(pose_path, 'transforms.json'), "rb") as f:
        json_data = json.load(f)

    mesh = trimesh.load(mesh_path)
    # mesh.vertices, mesh.faces
    vertices = torch.from_numpy(np.array(mesh.vertices)).to(torch.float32).to(device)

    scene_offset = json_data['scene_offset']
    scene_scale = json_data['scene_scale']
    vertices[:, 0] -= scene_offset[0]
    vertices[:, 1] -= scene_offset[1]
    vertices[:, 2] -= scene_offset[2]
    vertices /= scene_scale
    # vertices = vertices[:, [1, 2, 0]]

    faces = torch.from_numpy(np.array(mesh.faces)).to(device)
    colors = mesh.visual.vertex_colors[:, [2, 1, 0]]
    colors = torch.from_numpy(colors).contiguous().to(device).to(torch.float32) / 255

    fovy = json_data['fovy']
    fovy_deg = torch.tensor(fovy).view(-1).to(device)
    fovy = fovy_deg * math.pi / 180

    render_W, render_H = json_data['w'], json_data['h']  # 1280.0, 720.0
    proj_mtx = get_projection_matrix(fovy, render_W * 1.0 / render_H, 0.001, 100.0).to(device)
    nv_ctx = NVDiffRasterizerContext('cuda', device)

    for cur_frame in json_data['frames']:
        cur_c2w = cur_frame['transform_matrix']
        if not isinstance(cur_c2w, np.ndarray):
            cur_c2w = np.array(cur_c2w)

        cur_c2w = torch.from_numpy(cur_c2w).to(device).reshape((1, 4, 4)).to(torch.float32)
        cur_mvp_mtx = get_mvp_matrix(cur_c2w, proj_mtx)

        cur_v_pos_clip = nv_ctx.vertex_transform(vertices, cur_mvp_mtx)

        cur_rast, _ = nv_ctx.rasterize(cur_v_pos_clip, faces, (render_H, render_W))

        # bary_coords12 = cur_rast[..., 0:2]
        # bary_coords3 = torch.sum(bary_coords12, dim=-1, keepdim=True)
        # bary_coords3 = 1 - bary_coords3
        # bary_coords3[bary_coords3 < 0] = 0
        # bary_coords = torch.cat([bary_coords12, bary_coords3], dim=-1)
        # pix_to_face = cur_rast[..., 3:4].to(torch.long) - 1

        # depth = cur_v_pos_clip[..., 2:3].contiguous() #nhw1
        # depth, _ = nv_ctx.interpolate(depth, cur_rast, faces)

        cur_color, _ = nv_ctx.interpolate_one(colors, cur_rast, faces)  # nhw3
        cur_color = cur_color.detach().cpu().numpy().squeeze() * 255
        cur_color = np.clip(cur_color, 0, 255).astype(np.uint8)
        print(cur_color.shape, cur_color[0, 0, :])

        cur_src_image_path = cur_frame['file_path']
        cur_file_name = get_filename(cur_src_image_path)
        cur_image_path = os.path.join(save_dir, cur_file_name + '.jpg')

        cur_src_image = cv2.imread(os.path.join(pose_path, cur_src_image_path))
        cur_image = np.concatenate([cur_src_image, cur_color], axis=1)
        cv2.imwrite(cur_image_path, cur_image)
        print('Save Path: {}'.format(cur_image_path))


