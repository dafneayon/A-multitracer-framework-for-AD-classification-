#!/bin/bash
# The 150 training runs (6 models × 25 splits) in a single array, with at most 6 GPUs at a time.
# Priority order: indices 0–99 = late_fusion, pooled, fdg, amy; 100–149 = feature_fusion, film.
# Task k -> model MODELS[k / 25], split k % 25. If the summary already exists, the task does nothing.
# Usage: sbatch --array=0-149%6 train_v2_all.slurm
#SBATCH --job-name=train_v2_all
#SBATCH --partition=gpu-a100,gpu-l40,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

MODELS=(late_fusion pooled fdg amy feature_fusion film)
INTENSITY=${INTENSITY:-suvr}
K=${SLURM_ARRAY_TASK_ID}
MODEL=${MODELS[$((K / 25))]}
SPLIT=$((K % 25))
OUT=${DATA_ROOT}/training/runs/${MODEL}_${INTENSITY}/split$(printf %02d ${SPLIT})/summary.json
echo "task ${K}: model ${MODEL}, split ${SPLIT}, intensity ${INTENSITY}"
if [ -f "${OUT}" ]; then echo "${OUT} already exists; nothing to do"; exit 0; fi

# activate your Python environment (see requirements.txt)
# conda activate <env>
python -u ${DATA_ROOT}/training/train_v2.py --model "${MODEL}" --split_id "${SPLIT}" --intensity "${INTENSITY}"
