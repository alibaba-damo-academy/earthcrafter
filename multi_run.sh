#!/bin/bash

# 设置目标文件数量
TARGET_FILE_COUNT=$1
NAME=$2
SCRIPT=$3
CONFIG_FILE=$4

sleep_time=$(( $RANDOM % 5 ))  # 0-10的随机数
echo "Sleeping for $sleep_time seconds..."
sleep $sleep_time

# 获取当前日期和时间
current_date=$(date +"%Y%m%d")  # 格式化为 YYYYMMDD
current_time=$(date +"%H%M%S")  # 格式化为 HHMMSS

# 创建以当前日期命名的文件夹
mkdir -p "logs/sync_$current_date-$NAME"  # -p 选项可以确保不报错已存在的文件夹

# 创建以当前时间命名的文件
file_name="logs/sync_$current_date-$NAME/$current_time_$RANK.sync"
touch "$file_name"
echo "File '$file_name' created."

# 主逻辑
while true; do
    # 调用检查文件数量的函数
    current_file_count=$(ls -1 "logs/sync_$current_date-$NAME" | wc -l)

    echo "Current file count: $current_file_count"

    if [ "$current_file_count" -ge "$TARGET_FILE_COUNT" ]; then
        # 文件数量符合要求，执行命令
        echo "File count meets the requirement. Running command..."
        echo "using '$NUM_PROCESSES' GPUs"

        accelerate launch \
            --num_machines $WORLD_SIZE \
            --num_processes $((WORLD_SIZE * 8)) \
            --machine_rank $RANK \
            --main_process_ip $MASTER_ADDR \
            --main_process_port $MASTER_PORT \
            --deepspeed_multinode_launcher standard \
            --mixed_precision="bf16" --multi_gpu \
            $SCRIPT \
            $CONFIG_FILE
            #> logs/output_$NAME.txt 2>&1 
                
        break
    else
        echo "File count does not meet the requirement. Waiting..."
        sleep 2  # 等待10秒后再次检查
    fi
done

rm -rf "logs/sync_$current_date-$NAME"
echo "folder 'logs/sync_$current_date-$NAME' deleted."