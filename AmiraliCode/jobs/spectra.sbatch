#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=spectra
#SBATCH --time=2:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=../data/logs/%x-%j.out
# The key's NTK spectra (top N/30 eigenpairs of every sample and half) and tails on one H100: about 1 min per sample.
# A file that exists is skipped, so the job can be submitted again after a failure. Submit from this folder.
set -euo pipefail
source rorqual_gpu_env.sh; source key.sh
cd .. && python pipeline.py --steps spectra tails $KEY
