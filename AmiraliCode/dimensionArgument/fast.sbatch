#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=dimArgFast
#SBATCH --time=0:20:00
#SBATCH --cpus-per-task=16
#SBATCH --mem=32G
#SBATCH --output=%x-%j.out
# What reconstruct.sbatch and reconstruct_tent.sbatch (with and without sij) make, for one sample size N and the two
# event sets, with fast_run.py: from the rows and momenta in IN (save_rows.py, save_momenta.py), the files D_*,
# reconstruction_*, tent_* and tent_sij_* in OUT (IN if not given):
# sbatch --export=ALL,N=30000,IN=<in>,OUT=<out> fast.sbatch, from this folder.
set -euo pipefail
export PYTHONUNBUFFERED=1
module load StdEnv/2023 python/3.12 flint/3.6.0
source $HOME/MotherFolder/efp/envs/4c2ae3355e54/.venv/bin/activate
python fast_run.py ${N:?} ${IN:?} ${OUT:-$IN}
