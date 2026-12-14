#!/bin/bash
#SBATCH --job-name=explain_spec
#SBATCH --partition=gpu-a100,gpu-l40,gpu-h100
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=48G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%j.out
# activate your Python environment (see requirements.txt); conda activate venv
cd ${DATA_ROOT}/explain
python -u explain_specialists.py && python -u explain_compare.py
