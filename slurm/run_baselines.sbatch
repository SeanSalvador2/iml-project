#!/bin/bash
#SBATCH --job-name=fma-baselines
#SBATCH --partition=day        # Bouchet CPU; course account: education
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only. Script version of notebook 02's main models (no notebook needed).
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
module load miniconda; eval "$(conda shell.bash hook)"; conda activate iml
set -euo pipefail
# Data must already be in data/ (run scripts/download_data.sh on a login node first).
for fs in all mfcc+contrast mfcc contrast chroma tonnetz; do
  python src/baselines.py --meta-dir data/fma_metadata --feature-set "$fs" --out "results/small_${fs}"
done
