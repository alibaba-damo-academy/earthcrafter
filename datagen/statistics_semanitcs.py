import os
import multiprocessing as mp
from functools import partial
import json

import numpy as np
import torch


def process_line(input_line):

    voxel_path = input_line.strip().split(',')[0]
    try:
        input_data = torch.load(voxel_path, weights_only=False, map_location='cpu')
        # save_dict = dict(vertices=vertices, faces=faces, colors=colors, semantic_ids=semantic_ids)
    except Exception as e:
        print('Error:Scene Mesh load failed!! {} \n {}'.format(voxel_path, e))
        return None

    src_semantics = input_data['semantics']
    if src_semantics is None:
        return None
    count_vec = np.zeros((28,), dtype=np.int32)
    unique_semanitcs, unique_counts = np.unique(src_semantics, return_counts=True)
    count_vec[unique_semanitcs] = unique_counts
    return count_vec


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

    save_dir = './stastistics_results/'
    os.makedirs(save_dir, exist_ok=True)

    all_txt = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/train_height_group20_minval8.lst'
#    all_txt = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/val_height.lst'

    scene_list = open(all_txt, 'r').readlines()[::3]
    print('TotalSceneNum:{}'.format(len(scene_list)))

    total_count = len(scene_list)
    # Create a pool of workers
    num_processes = 15  # mp.cpu_count()  # Use all available CPU cores
    pool = mp.Pool(processes=num_processes)

    # Create partial function with fixed parameters
    process_line_partial = partial(process_line)

    # Process lines in parallel
    semantic_counts = pool.map(process_line_partial, scene_list)

    # Close the pool and wait for all processes to complete
    pool.close()
    pool.join()

    count_vec = np.zeros((28,), dtype=np.int64)
    for cur_vec in semantic_counts:
        if cur_vec is None:
            continue
        count_vec += cur_vec
    save_path = os.path.join(save_dir, 'semantics_stat.npy')
    np.save(save_path, count_vec)

    print('Stastistics save to: {}'.format(save_path))

    print('TotalScene:{}  SemantcCounts:{}'.format(total_count, count_vec))

