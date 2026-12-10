#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=krrL4gpu_efpV3D20_Zqq_mZ_krr_M3
#SBATCH --time=1:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=../data/logs/%x-%j.out
# The 10 KRR runs on one H100, one after the other (about 2 min each). Output: KRR.py's save_krr. A failed assert
# stops the job; when it is submitted again, the runs whose file exists are skipped.
set -euo pipefail
source ../rorqual_gpu_env.sh
python KRR.py --gpu --r 0 1 2 3 4 5 6 7 8 9 \
    --features ../data/features/efpV3D20/Zqq_mZ_krr_M3.npy --std-features ../data/features/efpV3D20/Zqq_mZ_M3.npy \
    --targets ../data/targets/thrust/Zqq_mZ_krr_M3.npy --std-targets ../data/targets/thrust/Zqq_mZ_M3.npy
