#!/bin/bash
# Los 150 entrenamientos (6 modelos × 25 splits) en un solo array, con 6 GPUs simultáneas como máximo.
# Orden por prioridad: índices 0–99 = late_fusion, pooled, fdg, amy; 100–149 = feature_fusion, film.
# Tarea k -> modelo MODELS[k / 25], split k % 25. Si el resumen ya existe, la tarea no hace nada.
# Uso: sbatch --array=0-149%6 train_v2_all.slurm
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
echo "tarea ${K}: modelo ${MODEL}, split ${SPLIT}, intensidad ${INTENSITY}"
if [ -f "${OUT}" ]; then echo "ya existe ${OUT}; nada que hacer"; exit 0; fi

# activate your Python environment (see requirements.txt)
# conda activate <env>
python -u ${DATA_ROOT}/training/train_v2.py --model "${MODEL}" --split_id "${SPLIT}" --intensity "${INTENSITY}"
