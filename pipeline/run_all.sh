#!/bin/bash
# Preprocesamiento v2.2 de los 858 scans (FDG y AV45 con la misma plantilla PET).
# Uso: bash ~/data_v2/pipeline/run_all.sh
#
# El experimento de plantilla AV45 propia (descartado; ver PREPROCESAMIENTO.md) se reproduce con:
#   1) build_av45_template.py  (requiere las salidas AV45 con plantilla PET en processed/AV45)
#   2) sbatch --array=0-386%40 --export=ALL,AV45_EXP=1 preprocess_array.slurm
#   3) sbatch --array=0-241%20 paired_consistency.slurm  y  python paired_consistency_summary.py
set -e
cd ~/data_v2/pipeline
J=$(sbatch --parsable --array=0-857%40 preprocess_array.slurm)
echo "Preprocesamiento: $J"
echo "$J" > logs/ultimo_run_all.txt
