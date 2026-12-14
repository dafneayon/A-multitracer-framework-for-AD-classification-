#!/bin/bash
# Curva de aprendizaje con épocas de pasos fijos (especialistas): una línea de tareas_lc_pasos.txt por tarea.
# Uso: sbatch --array=0-39%6 train_lc_pasos.slurm   (las tareas ya terminadas no hacen nada)
#SBATCH --job-name=train_lc_pasos
#SBATCH --partition=gpu-a100,gpu-l40,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err
ARGS=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" ${DATA_ROOT}/training/tareas_lc_pasos.txt)
echo "tarea ${SLURM_ARRAY_TASK_ID}: ${ARGS}"
# activate your Python environment (see requirements.txt)
# conda activate <env>
cd ${DATA_ROOT}/training
python -u train_v2.py ${ARGS}
