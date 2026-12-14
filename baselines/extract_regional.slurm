#!/bin/bash
#SBATCH --job-name=regional_suvr
#SBATCH --partition=cpu2019
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
# activate your Python environment (see requirements.txt); conda activate venv
cd ${DATA_ROOT}/baselines && python extract_regional.py
