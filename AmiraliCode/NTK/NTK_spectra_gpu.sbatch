#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=ntkL4gpu_efpV3D20_Zqq_mZ_M3
#SBATCH --time=1:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=../data/logs/%x-%j.out
# On one H100: for the 10 samples and their halves at every size, the top N/30 eigenvalues and eigenvectors (files
# ending in _gpu) and their tails, the random target's and thrust's. About 1 min per sample (80k: 20 s). A file that
# exists is skipped, so the job can be submitted again after a failure.
set -euo pipefail
source ../rorqual_gpu_env.sh
python NTK_spectrum_gpu.py --features ../data/features/efpV3D20/Zqq_mZ_M3.npy --N 1000 3000 10000 80000 \
    --s 0 1 2 3 4 5 6 7 8 9 --targets ../data/targets/thrust/Zqq_mZ_M3.npy
