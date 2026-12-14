#!/bin/bash
#SBATCH --job-name=explain_pooled
#SBATCH --partition=gpu-a100,gpu-l40,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%j.out
# activate your Python environment (see requirements.txt); conda activate venv
cd ${DATA_ROOT}/explain
python -u smoke.py || exit 1
python -u explain_pooled.py --repeats 0 1 2 3 4 --steps 32
python -u explain_summary.py
