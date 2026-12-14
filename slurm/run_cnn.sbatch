#!/bin/bash
#SBATCH --job-name=fma-cnn
#SBATCH --partition=gpu        # Yale McCleary/Grace GPU partition; change for your cluster
#SBATCH --gpus=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x-%j.out
# 1 GPU. On Yale clusters add e.g. --partition=gpu; on BU SCC use qsub equivalents.
cd "$SLURM_SUBMIT_DIR"; mkdir -p logs
module load miniconda 2>/dev/null || true
eval "$(conda shell.bash hook)" && conda activate iml
set -euo pipefail
# Audio must already be in data/fma_small (run scripts/download_data.sh data --audio on a login node first).
[ -f data/mels/test_X.npy ] || python src/make_melspecs.py --meta-dir data/fma_metadata \
    --audio-dir data/fma_small --out data/mels --workers "$SLURM_CPUS_PER_TASK"
SEED=${SEED:-0}
python src/cnn.py --mels data/mels --out results/cnn_seed${SEED} --epochs 40 --workers 8 --seed ${SEED}
