#!/bin/bash
#PBS -N comfort-gt-ladder
#PBS -l select=1:ncpus=4:ngpus=1:mem=24gb:host=cvml06

source /home/ramanathan/miniconda3/etc/profile.d/conda.sh
cd /home/ramanathan/VLM/lmms-eval
nvidia-smi
conda activate /home/ramanathan/.conda/envs/lmms

# Edit these two lines, then: qsub pbs_run_comfort_gt_ladder.sh
# PIPELINE: sympl | overlay      LEVELS: any of L0 L1 L2 L3 L4 L5 L6 (L0 is shared, run it once)
PIPELINE=overlay
LEVELS="L0 L1 L2 L3 L4 L5 L6"

for LEVEL in ${LEVELS}; do
  OUT=/home/ramanathan/VLM/lmms-eval/outputs/comfort_gt_ladder_8/${PIPELINE}/${LEVEL}
  rm -f ${OUT}/first_token_probs/comfort_gt_ladder_${PIPELINE}.jsonl

  COMFORT_LADDER_LEVEL=${LEVEL} \
  COMFORT_LADDER_IMAGE_DIR=${OUT}/images \
  LMMS_FIRST_TOKEN_PROBS_DIR=${OUT}/first_token_probs \
  python -m lmms_eval \
    --model qwen3_vl_experiments \
    --model_args max_num_frames=32,pretrained="Qwen/Qwen3-VL-8B-Instruct" \
    --tasks comfort_gt_ladder_${PIPELINE} \
    --batch_size 1 \
    --limit -1 \
    --log_samples \
    --output_path ${OUT}/evaluation
done
