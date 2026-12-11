#!/bin/bash
#PBS -N lmms-ref-arrow
#PBS -l select=1:ncpus=6:ngpus=1:mem=32gb:host=cvml01

source /home/ramanathan/miniconda3/etc/profile.d/conda.sh
cd /home/ramanathan/VLM/lmms-eval
nvidia-smi
conda activate /home/ramanathan/.conda/envs/lmms

task=${TASK:?Submit this script with TASK set to one reference-arrow task}
output_path=${OUTPUT_PATH:-/home/ramanathan/VLM/lmms-eval/outputs/comfort_ref_arrow_semantics_8/${task}}

python -m lmms_eval \
  --model qwen3_vl_experiments \
  --model_args max_num_frames=32,pretrained="Qwen/Qwen3-VL-8B-Instruct" \
  --tasks "$task" \
  --batch_size 1 \
  --limit -1 \
  --output_path "$output_path"
