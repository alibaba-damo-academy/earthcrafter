import os

import torch
import argparse
import numpy as np

pick_list = [
    'visuals_pick_renders/landmark_l1_0001_idx66_-73.64512703287546_40.65693358846137_-73.63921456606646_40.661436173232055_scene_r0.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx29_-73.74155108451116_40.631063100435526_-73.735640900291_40.63556570544324_scene_r6.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx516_-73.98692734029216_40.84634050602074_-73.98099807091904_40.85084294254591_scene_r4.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx424_-73.85409314602816_40.804156173787746_-73.84816763278424_40.80865864334233_scene_r3.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx552_-74.11421382986737_40.86215064757403_-74.10828315068609_40.86665307171838_scene_r0.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx331_-74.08832555435566_40.761864045138594_-74.08240379882956_40.76636654779986_scene_r3.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx892_-73.87191269178928_41.07672445898807_-73.86596276719695_41.081226715005634_scene_r8.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx542_-73.88514680221557_40.86166556368545_-73.8792161663065_40.86616798820968_scene_r5.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx522_-73.92122254517665_40.852377105522855_-73.9152927376458_40.856879537320914_scene_r5.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx953_-73.9483779437192_41.129238398065276_-73.9424232772389_41.1337406129097_scene_r3.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx705_-74.20040228049629_40.94907049398575_-74.19446383046149_40.953572850046356_scene_r2.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx445_-74.16299268677082_40.81331886945986_-74.15706635835159_40.81782133184087_scene_r0.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx542_-73.88514680221557_40.86166556368545_-73.8792161663065_40.86616798820968_scene_r0.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx440_-73.92055690687272_40.80857582699429_-73.91463100047359_40.813078293088715_scene_r0.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx406_-73.9564429005176_40.796466695851294_-73.95051807109105_40.80096917142579_scene_r0.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx138_-73.93830534965758_40.69138315275446_-73.93238983869561_40.695885710572874_scene_r5.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx136_-73.95411525102182_40.68949671541065_-73.94819990689257_40.693999274705064_scene_r6.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx127_-74.11377942258973_40.68762824413679_-74.10786424368868_40.692130804893154_scene_r0.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx87_-73.99412511547064_40.66660794230623_-73.9882117943158_40.671110519508474_scene_r5.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx41_-74.08277378852046_40.64357544064334_-74.07686250069055_40.64807803586368_scene_r3.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx23_-74.10759057906897_40.63491579493261_-74.10168005510867_40.63941839692675_scene_r0.jpg',
    'visuals_pick_renders/landmark_l1_0001_idx2_-73.67112817779044_40.58234034799059_-73.6652222843818_40.58684299110385_scene_r0.jpg']


if __name__ == '__main__':
    save_dir = './pick_drawing_scenes/'
    voxel_dir = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/video_results/'

    os.makedirs(save_dir, exist_ok=True)

    for cur_path in pick_list:
        cur_render_path = cur_path

        cur_file_name = os.path.split(cur_path)[-1]
        cur_splits = cur_file_name.split('_')
        cur_scene_name = '_'.join(cur_splits[:8])
        cur_voxel_name = '_'.join(cur_splits[8:])
        cur_file_name = '{}/{}'.format(cur_scene_name, cur_voxel_name)
        print(cur_file_name)

        cur_voxel_path = os.path.join(voxel_dir, cur_file_name.replace('jpg', 'pkl'))
        cur_voxel_save_path = os.path.join(save_dir, '{}_{}.pkl'.format(cur_scene_name, cur_voxel_name))

        os.popen('cp {} {}'.format(cur_render_path, save_dir))
        os.popen('cp {} {}'.format(cur_voxel_path, cur_voxel_save_path))

