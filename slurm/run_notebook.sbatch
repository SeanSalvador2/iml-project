#!/bin/bash
# Run one notebook top to bottom without a browser and save it with its outputs.
#   CPU:  sbatch slurm/run_notebook.sbatch notebooks/02_baselines.ipynb
#   GPU:  sbatch --partition=gpu --gpus=1 slurm/run_notebook.sbatch notebooks/04_cnn_and_sequence_models.ipynb
#         (course account: --partition=education_gpu)
#SBATCH --job-name=fma-nb
#SBATCH --partition=day          # course account: education
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
module load miniconda; eval "$(conda shell.bash hook)"; conda activate iml
set -euo pipefail
NB="$1"

cd "$(dirname "$NB")"
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output "$(basename "${NB%.ipynb}").executed.ipynb" "$(basename "$NB")"
