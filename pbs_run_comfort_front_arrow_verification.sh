#!/bin/bash
#PBS -N lmms-comfort-front-arrow-8
#PBS -l select=1:ncpus=6:ngpus=1:mem=32gb:host=cvml01

source /home/ramanathan/miniconda3/etc/profile.d/conda.sh
cd /home/ramanathan/VLM/lmms-eval
nvidia-smi
conda activate /home/ramanathan/.conda/envs/lmms

python -m lmms_eval \
  --model qwen3_vl_experiments \
  --model_args max_num_frames=32,pretrained="Qwen/Qwen3-VL-8B-Instruct" \
  --tasks comfort_fixed_camera_ref_front_arrow_verification \
  --batch_size 1 \
  --limit -1 \
  --output_path /home/ramanathan/VLM/lmms-eval/outputs/comfort_fixed_camera_ref_front_arrow_verification_8
