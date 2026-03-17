#!/bin/bash

# Check that the argument is an integer
# Get the number of times to run the command from the first argument
n=$1
# conda deactivate
# source activate /usr/local/conda/envs/xcube
# Loop and run the command n times
for ((i=0; i<$n; i++)); do
    echo "Running generate_latent_texture iteration $i"
    
    # Replace `your_command_here` with the command you want to execute
    CUDA_VISIBLE_DEVICES=`expr 0 + ${i}` nohup python -u datagen/mesh_to_voxel.py --num_vox ${2} --region_len ${3} --process_num 16 --use_five_color 1 --scene_len 500 > ./logs/flux_latent$i.log 2>&1 &
    sleep 1
    # Check the exit status of the command
    if [ $? -ne 0 ]; then
        echo "Command generate_latent_texture failed on iteration $i"
        # Uncomment below line if you want the script to exit upon failure
        # exit 1
    fi
done

echo "Command generate_latent_texture executed $n times."
