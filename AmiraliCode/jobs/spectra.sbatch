#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=spectra
#SBATCH --array=0-9
#SBATCH --time=1:30:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --output=../data/logs/%x-%A_%a.out
# The key's NTK spectra (all N eigenvalues of every sample and half) and the targets' tails on one H100 per task: task
# i of 10 does sample i of every size (K-random only: about 19 min for the 1e5 pair, a few for the rest; with labelled
# targets too, about 35 min for the 1e5 pair: the eigenvectors of the tridiagonal form in 15 dstemr ranges on 12
# threads, one pass for all the labelled targets, so then ask 16 cores and 120G; host memory 96 GB = 12 dstemr threads
# x 8 GB). A sample or half whose
# spectrum and tail files exist is skipped, so the job can be submitted again after a failure (--array=<the tasks>).
# Submit from this folder.
set -euo pipefail
export PYTHONUNBUFFERED=1  # the log fills while the job runs
: "${KEY:?the job needs KEY in its environment (run_key.sh exports it)}"
source ${CC_CLUSTER}_gpu_env.sh; source key.sh
cd .. && python pipeline.py --steps spectra --part $SLURM_ARRAY_TASK_ID 10 $KEY
