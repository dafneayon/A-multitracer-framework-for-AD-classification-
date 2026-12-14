#!/bin/bash
# Experimentos adicionales (exploratorios): una línea de tareas_extra.txt por tarea del array.
#   0–26    fabricante dejado fuera (pooled, fdg, amy × 3 fabricantes × 3 semillas)  -> runs_lomo/
#   27–86   curva de aprendizaje (especialista y pooled × 6 configuraciones × 5 folds) -> runs_lc/
#   87–161  ScaleIntensity (pooled, fdg, amy × 25 splits)                              -> runs/*_scaleintensity/
# Uso: sbatch --array=0-161%6 train_extra.slurm   (las tareas ya terminadas no hacen nada)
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
