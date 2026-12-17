#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=dimArgBig
#SBATCH --time=2:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=240G
#SBATCH --output=%x-%j.out
# One large sample size N for the two event sets, from the features to every result: the rows and the momenta
# (save_rows.py, save_momenta.py), then fast_run.py (D, the local sphere count, the tent rule on the EFP distances and
# on the momenta), then the tent rule's mean radius (tent_radius.py), for n = N and N/2:
# sbatch --export=ALL,N=100000,DATA=<data folder with features/ and events/>,OUT=<out> big.sbatch, from this folder.
set -euo pipefail
export PYTHONUNBUFFERED=1
module load StdEnv/2023 python/3.12 flint/3.6.0
source $HOME/MotherFolder/efp/envs/4c2ae3355e54/.venv/bin/activate
python save_rows.py ${DATA:?} ${OUT:?} ${N:?}
python save_momenta.py $DATA $OUT $N
python fast_run.py $N $OUT
python tent_radius.py $OUT $N $((N / 2))
