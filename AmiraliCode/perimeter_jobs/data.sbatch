#!/bin/bash
#SBATCH --job-name=data
#SBATCH --time=8:00:00
#SBATCH --output=../data/logs/%x-%j.out
# One energy's data, on one whole CPU node (site.sh: CPU_OPTS), from this folder:
#   sbatch $CPU_OPTS data.sbatch <ecm>            1000 or 10000 (GeV); submit.sh does it
# for Z -> u ubar with Pythia's quark masses and a running alpha_s, M = 3:
#   1. the events: seed files of 1e5 events until the row table (keys.layout: 65,160,000 events) is full;
#   2. the efpV3D20 features and the labels of thrust, C-parameter and sphericity;
#   3. the Q2048 features;
#   4. the networks' event files of both feature sets (nn_pipeline.py --steps events);
#   5. check_data.py, whose failure fails the job.
# Every step skips the files that exist, so a job that was cut is submitted again as it is.
set -euo pipefail
ECM=${1:?the energy in GeV: 1000 or 10000}
cd "$SLURM_SUBMIT_DIR"
set +u; source site.sh; env_cpu; set -u   # a cluster's module command reads unset variables
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1   # one core per process in steps 1 to 3
KEY="--process Zuu --ecm $ECM --alpha-s 0.1365 --alpha-s-running --massive --M 3 --depth 4 --normalize 1 --sb2 0"
TARGETS="--targets thrust C-parameter sphericity K-random"
cd ..
echo "$(date '+%F %T') events"
python pipeline.py --steps events --workers $WORKERS $KEY --features efpV3D20 $TARGETS
echo "$(date '+%F %T') efpV3D20 features and the labels"
python pipeline.py --steps features targets --workers $WORKERS $KEY --features efpV3D20 $TARGETS
echo "$(date '+%F %T') Q2048 features"
python pipeline.py --steps features targets --workers $WORKERS_Q $KEY --features Q2048 $TARGETS
echo "$(date '+%F %T') the networks' event files"
export OMP_NUM_THREADS=16 MKL_NUM_THREADS=16 OPENBLAS_NUM_THREADS=16
python nn_pipeline.py --steps events $KEY --features efpV3D20 &
python nn_pipeline.py --steps events $KEY --features Q2048 &
wait -n; wait -n   # each one's failure fails the job (set -e)
echo "$(date '+%F %T') check"
python perimeter_jobs/check_data.py $ECM
echo "$(date '+%F %T') done"
