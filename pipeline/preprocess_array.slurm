#!/bin/bash
# Preprocessing v2.2: one array task = one scan (row of the master list, sorted: AV45 0-386, FDG 387-857).
# Both tracers with the PET template:     sbatch --array=0-857%40 preprocess_array.slurm
# Rejected experiment (AV45 registered to the study-specific AV45 template):
#                                          sbatch --array=0-386%40 --export=ALL,AV45_EXP=1 preprocess_array.slurm
#SBATCH --job-name=pet_preproc
#SBATCH --partition=cpu2019
#SBATCH --time=01:00:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# activate your Python environment (see requirements.txt)
# conda activate <env>
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=${SLURM_CPUS_PER_TASK}
export PATH="$(dirname "$(which python)"):$PATH"   # dcm2niix from the venv

python -u ${DATA_ROOT}/pipeline/preprocess_pet.py --index ${SLURM_ARRAY_TASK_ID} ${AV45_EXP:+--av45_template_study}
