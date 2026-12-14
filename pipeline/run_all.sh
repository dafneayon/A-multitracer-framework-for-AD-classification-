#!/bin/bash
# Preprocessing v2.2 of the 858 scans (FDG and AV45 with the same PET template).
# Usage: bash pipeline/run_all.sh
#
# The experiment with the study-specific AV45 template (rejected; see PREPROCESSING.md) is reproduced with:
#   1) build_av45_template.py  (requires the AV45 outputs registered to the PET template in processed/AV45)
#   2) sbatch --array=0-386%40 --export=ALL,AV45_EXP=1 preprocess_array.slurm
#   3) sbatch --array=0-241%20 paired_consistency.slurm  and  python paired_consistency_summary.py
set -e
cd "${DATA_ROOT:-$HOME/data_v2}/pipeline"
J=$(sbatch --parsable --array=0-857%40 preprocess_array.slurm)
echo "Preprocessing: $J"
echo "$J" > logs/last_run_all.txt
