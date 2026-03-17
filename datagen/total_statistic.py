import os


def load_dir_to_List(dir_dir):
    dir_num = 0
    valid_num = 0
    for cur_scene_name in os.listdir(dir_dir):
        cur_scene_dir = os.path.join(dir_dir, cur_scene_name)

        cur_mesh_path = os.path.join(cur_scene_dir, 'training_mesh.pkl')
        if os.path.isfile(cur_mesh_path):
            valid_num += 1
            dir_num += 1
            continue
        
        if os.path.isdir(cur_scene_dir):
            dir_num += 1
            
    return dir_num, valid_num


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

    total_dir_num = 0
    total_valid_num = 0
    for cur_idx, cur_task_dir in enumerate(base_dirs):
        cur_splits = cur_task_dir.split('/')
        if cur_splits[-1] == '/':
            cur_task_name = cur_splits[-2]
        else:
            cur_task_name = cur_splits[-1]

        cur_dir_num, cur_valid_num = load_dir_to_List(cur_task_dir)
        total_dir_num += cur_dir_num
        total_valid_num += cur_valid_num
        print('Process: {}  TotalNum:{}   ValidNum:{}'.format(cur_task_dir, cur_dir_num, cur_valid_num))
    print('TotalNum:{}  ValidNum:{}'.format(total_dir_num, total_valid_num))
