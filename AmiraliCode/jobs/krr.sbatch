#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=krr
#SBATCH --time=1:30:00
#SBATCH --gpus-per-node=h100:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=../data/logs/%x-%j.out
# The key's KRR draws (KRR_DRAWS in keys.py: 2000 draws at p_max = 1e4, 200 at 1e5, 1e4 test events each) on one H100,
# one set after the other: about 5 and 35 min. Submit from this folder.
set -euo pipefail
source rorqual_gpu_env.sh; source key.sh
cd .. && python pipeline.py --steps krr $KEY
