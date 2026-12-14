#!/bin/bash
#SBATCH --job-name=analysis_baselines
#SBATCH --partition=cpu2019
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%j.out
# activate your Python environment (see requirements.txt); conda activate venv
python -u ${DATA_ROOT}/baselines/analysis_baselines.py
