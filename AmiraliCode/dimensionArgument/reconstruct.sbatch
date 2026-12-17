#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=dimArg
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --output=%x-%j.out
# The rows, the distance matrices and the reconstruction of one sample size N for the two event sets, where the
# features are: sbatch --export=ALL,N=30000,DATA=<data folder with features/>,OUT=<out> reconstruct.sbatch, from this folder.
set -euo pipefail
export PYTHONUNBUFFERED=1
module load StdEnv/2023 python/3.12 flint/3.6.0
source $HOME/MotherFolder/efp/envs/4c2ae3355e54/.venv/bin/activate
python save_rows.py ${DATA:?} ${OUT:?} ${N:?}
python reconstruct.py $N $OUT
