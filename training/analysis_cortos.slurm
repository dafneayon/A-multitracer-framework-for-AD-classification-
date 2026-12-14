#!/bin/bash
#SBATCH --job-name=analysis_cortos
#SBATCH --partition=cpu2019
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# activate your Python environment (see requirements.txt); conda activate venv
cd ${DATA_ROOT} && python -u cohort/adquisicion_dicom.py
cd ${DATA_ROOT}/training && python -u analysis_cortos.py
