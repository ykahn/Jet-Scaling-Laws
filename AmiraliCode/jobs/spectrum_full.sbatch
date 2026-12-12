#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=spectrum_full
#SBATCH --time=8:00:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=160G
#SBATCH --output=../data/logs/%x-%j.out
# On request: all eigenvalues of every sample and half (files ending in _full_cpu): K built on the GPU, diagonalized on
# the 16 cores (about 26 min at N = 80,000; the full matrix needs 8 N^2 bytes of CPU memory). Submit from this folder.
set -euo pipefail
source rorqual_gpu_env.sh; source key.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK FLEXIBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
cd .. && python pipeline.py --steps spectrum_full $KEY
