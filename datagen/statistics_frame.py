import os
import multiprocessing as mp
from functools import partial
import json


def process_line(input_pose_path):

    if not os.path.isfile(input_pose_path):
        input_pose_path = input_pose_path.replace('transforms.json', 'transforms_train.json')

    try:
        with open(input_pose_path, "rb") as f:
            json_data = json.load(f)
    except Exception as e:
        print(e)
        return 0
    frame_num = len(json_data['frames'])
    return frame_num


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

    all_txt = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/all_height.lst'
    #all_txt = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/val.lst'
    scene_list = []
    scene_set = set()
    for cur_line in open(all_txt, 'r').readlines():
        cur_splits = cur_line.split('/')

        cur_scene_name = cur_splits[-2]
        if cur_scene_name in scene_set:
            continue

        scene_set.add(cur_scene_name)
        cur_dir_key = cur_splits[9]
        cur_region_key = cur_splits[10]

        cur_base_dir = base_dir_dict[cur_dir_key]

        cur_scene_path = os.path.join(cur_base_dir, cur_region_key, 'transforms.json')
        scene_list.append(cur_scene_path)

    print('TotalSceneNum:{}'.format(len(scene_list)))

    total_count = len(scene_list)
    # Create a pool of workers
    num_processes = 30  # mp.cpu_count()  # Use all available CPU cores
    pool = mp.Pool(processes=num_processes)

    # Create partial function with fixed parameters
    process_line_partial = partial(process_line)

    # Process lines in parallel
    frame_counts = pool.map(process_line_partial, scene_list)

    # Close the pool and wait for all processes to complete
    pool.close()
    pool.join()

    total_frame = sum(frame_counts)

    print('TotalScene:{}  TotalFrame:{}'.format(total_count, total_frame))

