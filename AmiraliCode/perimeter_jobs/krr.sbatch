#!/bin/bash
#SBATCH --job-name=krr
#SBATCH --time=1-00:00:00
#SBATCH --output=../data/logs/%x-%j.out
# One key's KRR on one GPU (site.sh: GPU_OPTS), from this folder:
#   sbatch $GPU_OPTS krr.sbatch <ecm> <features>        1000 or 10000; efpV3D20 or Q2048; submit.sh does it
# the two sets of draws of keys.KRR_DRAWS (2000 draws with 10^4 training events, then 200 with 10^5) for the targets
# thrust, C-parameter, sphericity and K-random, then check_krr.py. A set is saved when all its draws are done, and
# a saved set is not computed again: a job that was cut is submitted again as it is and redoes the unfinished set.
set -euo pipefail
ECM=${1:?the energy in GeV: 1000 or 10000}; FEATURES=${2:?efpV3D20 or Q2048}
cd "$SLURM_SUBMIT_DIR"
set +u; source site.sh; env_krr; set -u
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd ..
python pipeline.py --steps krr --process Zuu --ecm $ECM --alpha-s 0.1365 --alpha-s-running --massive --M 3 \
    --features $FEATURES --depth 4 --normalize 1 --sb2 0 --targets thrust C-parameter sphericity K-random
python perimeter_jobs/check_krr.py $ECM $FEATURES
