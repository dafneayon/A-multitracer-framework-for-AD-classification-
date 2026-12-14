#!/bin/bash
#SBATCH --job-name=analysis_short
#SBATCH --partition=cpu2019
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
# activate your Python environment (see requirements.txt)
cd ${DATA_ROOT} && python -u cohort/acquisition_dicom.py
cd ${DATA_ROOT}/training && python -u analysis_short.py
