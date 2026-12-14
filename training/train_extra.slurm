#!/bin/bash
# Additional (exploratory) experiments: one line of tareas_extra.txt per array task.
#   0–26    leave-one-manufacturer-out (pooled, fdg, amy × 3 manufacturers × 3 seeds)  -> runs_lomo/
#   27–86   learning curve (single-tracer and pooled × 6 configurations × 5 folds)     -> runs_lc/
#   87–161  ScaleIntensity (pooled, fdg, amy × 25 splits)                              -> runs/*_scaleintensity/
# Usage: sbatch --array=0-161%6 train_extra.slurm   (tasks already completed do nothing)
#SBATCH --job-name=train_extra
#SBATCH --partition=gpu-a100,gpu-l40,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${DATA_ROOT}/training/tareas_extra.txt)
echo "tarea ${SLURM_ARRAY_TASK_ID}: ${ARGS}"
# activate your Python environment (see requirements.txt)
# conda activate <env>
cd ${DATA_ROOT}/training
python -u train_v2.py ${ARGS}
