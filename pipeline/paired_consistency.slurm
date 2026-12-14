#!/bin/bash
# FDG–AV45 consistency per pair from the same visit (242 pairs): sbatch --array=0-241%20 paired_consistency.slurm
#SBATCH --job-name=paired_cons
#SBATCH --partition=cpu2019
#SBATCH --time=00:45:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

# activate your Python environment (see requirements.txt)
# conda activate <env>
export ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS=${SLURM_CPUS_PER_TASK}
export PATH="$(dirname "$(which python)"):$PATH"
python -u ${DATA_ROOT}/pipeline/paired_consistency.py --index ${SLURM_ARRAY_TASK_ID}
