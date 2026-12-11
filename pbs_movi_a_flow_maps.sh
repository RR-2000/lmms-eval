#!/bin/bash
#PBS -N lmms-movi-a-flow
#PBS -J 0-4
#PBS -l select=1:ncpus=8:ngpus=1:mem=32gb:host=cvml06

set -euo pipefail

source /home/ramanathan/miniconda3/etc/profile.d/conda.sh
cd /home/ramanathan/VLM/lmms-eval
conda activate /home/ramanathan/.conda/envs/lmms

DATASET=/home/ramanathan/data/movi_a_flow/qa.parquet
if [[ ! -f "${DATASET}" ]]; then
  echo "Missing ${DATASET}. Build it with:" >&2
  echo "  python tools/build_movi_a_flow_tasks.py --samples-per-task 500" >&2
  exit 2
fi

PART_INDEX="${FLOW_PART_INDEX:-${PBS_ARRAY_INDEX:-}}"
if [[ -z "${PART_INDEX}" ]]; then
  echo "No flow-map part selected; use the PBS array or set FLOW_PART_INDEX=0..4" >&2
  exit 2
fi

case "${PART_INDEX}" in
  0) FLOW_TARGET=cross_frame ;;
  1) FLOW_TARGET=video_to_question ;;
  2) FLOW_TARGET=video_to_options ;;
  3) FLOW_TARGET=question_to_answer ;;
  4) FLOW_TARGET=options_to_answer ;;
  *) echo "Unexpected FLOW_PART_INDEX=${PART_INDEX}" >&2; exit 2 ;;
esac

SAMPLES_PER_TASK="${FLOW_SAMPLES_PER_TASK:-400}"
WINDOWS="${FLOW_WINDOWS:-0-8,5-13,10-18,15-23,20-28,27-35}"
TASKS="${FLOW_TASKS:-kubric_movi_a_flow}"
RUN_NAME="${FLOW_RUN_NAME:-movi_a_flow_12f_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="/home/ramanathan/VLM/lmms-eval/outputs/${RUN_NAME}"
OUTPUT_DIR="${RUN_ROOT}/part_${PART_INDEX}_${FLOW_TARGET}"
mkdir -p "${OUTPUT_DIR}"

export MOVI_FLOW_SAMPLES_PER_TASK="${SAMPLES_PER_TASK}"
export QWEN3_VL_FLOW_TARGET="${FLOW_TARGET}"
export QWEN3_VL_FLOW_WINDOWS="${WINDOWS}"
export QWEN3_VL_FLOW_OUTPUT="${OUTPUT_DIR}/flow_maps.jsonl"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "Flow target: ${FLOW_TARGET}"
echo "Layer windows: ${WINDOWS}"
echo "Samples per task: ${SAMPLES_PER_TASK} (seven tasks)"
echo "Tasks: ${TASKS}"
echo "Output: ${OUTPUT_DIR}"
nvidia-smi

python -m lmms_eval \
  --model qwen3_vl_flow \
  --model_args max_num_frames=12,pretrained="Qwen/Qwen3-VL-8B-Instruct" \
  --tasks "${TASKS}" \
  --batch_size 1 \
  --limit -1 \
  --log_samples \
  --log_samples_suffix "${FLOW_TARGET}" \
  --output_path "${OUTPUT_DIR}"
