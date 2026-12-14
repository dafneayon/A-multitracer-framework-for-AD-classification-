#!/bin/bash
# Learning curve with fixed-step epochs (single-tracer models): one line of tasks_lc_steps.txt per task.
# Usage: sbatch --array=0-39%6 train_lc_steps.slurm   (tasks already completed do nothing)
#SBATCH --job-name=train_lc_steps
#SBATCH --partition=gpu-a100,gpu-l40,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${DATA_ROOT}/training/tasks_lc_steps.txt)
echo "task ${SLURM_ARRAY_TASK_ID}: ${ARGS}"
# activate your Python environment (see requirements.txt)
# conda activate <env>
cd ${DATA_ROOT}/training
python -u train_v2.py ${ARGS}
