#!/bin/bash
# Un modelo, un split por tarea del array.
# Prueba:      sbatch --array=0 --export=ALL,MODEL=late_fusion train_v2.slurm
# Completo:    sbatch --array=0-24 --export=ALL,MODEL=<modelo>,INTENSITY=suvr train_v2.slurm
#SBATCH --job-name=train_v2
#SBATCH --partition=gpu-a100,gpu-l40,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --time=08:00:00
#SBATCH --mem=48G
#SBATCH --cpus-per-task=6
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# activate your Python environment (see requirements.txt)
# conda activate <env>
python -c "import torch; print('cuda:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
python -u ${DATA_ROOT}/training/train_v2.py \
    --model "${MODEL:-late_fusion}" --split_id "${SLURM_ARRAY_TASK_ID}" --intensity "${INTENSITY:-suvr}"
