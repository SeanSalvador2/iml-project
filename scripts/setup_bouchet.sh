#!/usr/bin/env bash
# One-time setup on Yale's Bouchet cluster: conda env "iml" that also shows up in the Open OnDemand Jupyter app.
# Run from the repo folder on a login node or in an OnDemand shell:  bash scripts/setup_bouchet.sh
set -euo pipefail
module load miniconda
conda create -y -n iml python=3.11 notebook jupyterlab
eval "$(conda shell.bash hook)"; conda activate iml
pip install -r requirements.txt          # torch from PyPI ships with CUDA, so the GPU works in jobs
ycrc_conda_env.sh update                 # YCRC tool that lists conda envs in OnDemand Jupyter
echo "Done. In OnDemand: Develop > Restart Web Server, then pick the 'iml' environment in the Jupyter form."
