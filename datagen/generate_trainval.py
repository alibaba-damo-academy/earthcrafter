import os
import point_cloud_utils as pcu
import numpy as np
from tqdm import tqdm
import torch
import argparse
from functools import partial
from pathlib import Path
import random
import torch
from multiprocessing import Pool
from typing import List, Tuple
import os
import random
from typing import List, Tuple
import os


def write_list(input_path, input_list):
    line_count = 0
    with open(input_path, 'w') as f:
        for cur_line_data in input_list:
            if not isinstance(cur_line_data, str):
                continue
            f.write(cur_line_data + '\n')
            line_count += 1
    print('Write List Lines:{}       PTAH:{}'.format(line_count, input_path))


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


def read_files_into_list(file1, file2):
    # Open and read the first file
    with open(file1, 'r') as f1:
        lines1 = f1.readlines()

    # Open and read the second file
    with open(file2, 'r') as f2:
        lines2 = f2.readlines()

    merge_list = lines1
    merge_list.extend(lines2)
    return merge_list


def process_single_file(file_path: str):
    """
    Process a single file: load it and find its maximum value
    """

    try:
        file_path = file_path.strip()
        input_data = torch.load(file_path, weights_only=False, map_location='cpu')
        max_z = np.max(input_data['grid_idxs'][:, 2])
        return '{},{}'.format(file_path, max_z)
    except Exception as e:
        print(f"Error processing file {file_path}: {str(e)}")
        return None


def parallel_process_files(data_paths: List[str], num_workers: int = None) -> List[Tuple[float, str]]:
    """
    Process multiple files in parallel using multiprocessing.Pool

    Args:
        data_paths: List of file paths to process
        num_workers: Number of parallel workers (default: number of CPU cores)

    Returns:
        List of tuples containing (max_value, file_path)
    """
    if num_workers is None:
        num_workers = min(64, int(os.cpu_count() * 0.8))

    with Pool(processes=num_workers) as pool:
        # Process all files in parallel
        results = pool.map(process_single_file, data_paths)

    # Convert results to list and sort by max value
    results = list(results)

    final_list = []
    for cur_line in results:
        if cur_line is None:
            continue
        final_list.append(cur_line)
    return final_list


def split_data(line_datas: List[str], n_groups: int = 100, val_rate: float = 1.0/150, min_group_val_num:int=10):
    """
    Split data into n groups and select validation/training data from each group.

    Args:
        line_datas: List of strings, each string is "file_path height_value"
        n_groups: Number of groups to divide the data into
        val_size: Number of validation samples per group
    """
    # 按高度值排序
    # 解析数据并获取所有高度值
    parsed_data = []
    heights = []
    for line in line_datas:
        file_path, height = line.strip().split(',')
        height = float(height)
        parsed_data.append((file_path, height))
        heights.append(height)

    # 计算高度范围
    min_height = min(heights)
    max_height = max(heights)
    height_range = max_height - min_height
    interval = height_range / n_groups
    print('MaxHeight:{}  MinHeight:{}'.format(max_height, min_height))

    # 创建分组
    groups = [[] for _ in range(n_groups)]

    # 将数据分配到相应的组
    for file_path, height in parsed_data:
        # 计算该高度属于哪个组
        group_idx = int((height - min_height) / interval)
        # 处理边界情况
        if group_idx == n_groups:
            group_idx = n_groups - 1
        groups[group_idx].append('{},{}'.format(file_path, int(height)))

    # 从每组中选择验证集和训练集
    all_val_data = []
    all_train_data = []

    for group_idx, group in enumerate(groups):
        # 随机选择验证集
        sample_num = int(len(group) * val_rate + 0.5)
        sample_num = max(min_group_val_num, sample_num)

        random.shuffle(group)
        val_data = group[:sample_num]
        # 剩余的作为训练集
        train_data = group[sample_num:]

        all_val_data.extend(val_data)
        all_train_data.extend(train_data)

        print('[GroupIdx]:{}  Train:{}   Val:{}'.format(group_idx, len(train_data), len(val_data)))

    return all_train_data, all_val_data


def arg_parser():
    args = argparse.ArgumentParser()
    # args.add_argument('--num_vox', type=int, required=True)
    args.add_argument('--num_split', type=int, default=130)
    args.add_argument('--re_split', type=int, default=0)
    args.add_argument('--compute_height', type=int, default=0)
    args = args.parse_args()
    return args


if __name__ == '__main__':
    debug = False
    args = arg_parser()
    val_rate = 1.0 / 150
    min_group_val_num = 8
    group_num = 20
    re_split = args.re_split > 0

    if debug:
        save_dir = 'your_dataset_base_dir/trellis/train/grid_dinosmall/len200_vox200'
        base_dirs = [
            'video_results',
        ]

    else:
        save_dir = 'your_dataset_base_dir/trellis/train/fivecolor_hierflux/tex_scene500_region200_vox360/'
        base_dirs = [
            'video_results',
            # 'gaxis_task2',
            # 'gaxis_task3',
            # 'gaxis_task4',
            # 'gaxis_task5',
            # 'gaxis_task6',
            # 'gaxis_task7',
            # 'gaxis_task8',
            # 'gaxis_task9',
        ]

    num_split = args.num_split

    train_txt_path = os.path.join(save_dir, 'train_height.lst')
    val_txt_path = os.path.join(save_dir, 'val_height.lst')
    test_txt_path = os.path.join(save_dir, 'test_height.lst')
    all_txt_path = os.path.join(save_dir, 'all_height.lst')

    if os.path.isfile(train_txt_path) and os.path.isfile(val_txt_path):
        with open(train_txt_path, 'r') as f1:
            train_list = f1.readlines()

        with open(val_txt_path, 'r') as f1:
            val_list = f1.readlines()

        if re_split:
            all_list = train_list
            all_list.extend(val_list)
            train_list, val_list = split_data(all_list, group_num, val_rate=val_rate, min_group_val_num=min_group_val_num)
            # val_list = []
            # train_list = []
            # for cur_sub_idx, cur_pkl_path in enumerate(all_list):
            #     if cur_sub_idx % num_split == 0:
            #         val_list.append(cur_pkl_path)
            #     else:
            #         train_list.append(cur_pkl_path)
    else:

        val_list = []
        train_list = []
        for cur_idx, cur_task_name in enumerate(base_dirs):
            print('CurIdx:{}   Total:{} Process: {}'.format(cur_idx, len(base_dirs), cur_task_name))
            cur_save_dir = os.path.join(save_dir, cur_task_name)
            if not os.path.isdir(cur_save_dir):
                continue

            print('Collecting pkl from: {}'.format(save_dir))
            cur_pkl_list = []
            collect_dir_path_recurisive_to_list(cur_save_dir, cur_pkl_list, suffixs=['pkl'])
            print('Load num:{}  from dir:{}'.format(len(cur_pkl_list), cur_save_dir))
            random.shuffle(cur_pkl_list)
            for cur_sub_idx, cur_pkl_path in enumerate(cur_pkl_list):

                if cur_sub_idx % args.num_split == 0:
                    val_list.append(cur_pkl_path)
                else:
                    train_list.append(cur_pkl_path)

    if debug:
        val_list = val_list[:50]
        train_list = train_list[:50]

    if args.compute_height > 0:
        print('Val get max height...., Num:{}'.format(len(val_list)))
        val_list = parallel_process_files(val_list)
    write_list(val_txt_path.replace('.lst', '_group{}_minval{}.lst'.format(group_num, min_group_val_num)), val_list)
    write_list(test_txt_path.replace('.lst', '_group{}_minval{}.lst'.format(group_num, min_group_val_num)), val_list)

    if args.compute_height > 0:
        print('Train get max height...., Num:{}'.format(len(train_list)))
        train_list = parallel_process_files(train_list)
    write_list(train_txt_path.replace('.lst', '_group{}_minval{}.lst'.format(group_num, min_group_val_num)), train_list)

    train_list.extend(val_list)
    write_list(all_txt_path, train_list)
    print('[TrainVal]Save Path:{}  TrainNum:{}   ValNum:{}'.format(save_dir, len(train_list), len(val_list)))

