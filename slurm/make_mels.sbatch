#!/bin/bash
# Build the 128 x 1292 log-mel spectrograms once (about 2.6 GB) from fma_small. CPU only.
#SBATCH --job-name=fma-mels
#SBATCH --partition=day          # course account: education
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
module load miniconda; eval "$(conda shell.bash hook)"; conda activate iml
set -euo pipefail
python src/make_melspecs.py --meta-dir data/fma_metadata --audio-dir data/fma_small --out data/mels \
    --workers "$SLURM_CPUS_PER_TASK"
