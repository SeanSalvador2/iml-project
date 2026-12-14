#!/bin/bash
#SBATCH --job-name=fma-baselines
#SBATCH --partition=day        # Yale McCleary/Grace CPU partition; change for your cluster
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out
# CPU only. Adjust --partition / module lines for Yale (McCleary/Grace) or BU SCC.
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)" && conda activate iml
set -euo pipefail
# Data must already be in data/ (run scripts/download_data.sh on a login node first).
for fs in all mfcc+contrast mfcc contrast chroma tonnetz; do
  python src/baselines.py --meta-dir data/fma_metadata --feature-set "$fs" --out "results/small_${fs}"
done
