#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=nn-events
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --output=../data/logs/%x-%j.out
# The events of a key's networks (nn_pipeline.save_events): one file per network draw, cut from the key's features
# and targets, which must be there (so before the key's clean step, which removes the features). The standardization
# reads the key's 1e6 standardization rows at once (11 GB for 1365 features: --mem). From this folder (../data/logs
# must exist), with the arguments of `python nn_pipeline.py --steps events`:
#   sbatch nn_events.sbatch <key flags> [--draws 0 1 2] [--p-max 100000]
# the key's flags as pipeline.py's, without --targets (the events hold the three labelled targets).
set -uo pipefail
export PYTHONUNBUFFERED=1
[ $# -gt 0 ] || { echo "nn_events.sbatch: no key flags" >&2; exit 2; }
set +u  # a cluster's module command reads unset variables
source "${CC_CLUSTER:?CC_CLUSTER is not set: which <cluster>_nn_env.sh?}_nn_env.sh" || exit 1
set -eu
cd .. && python nn_pipeline.py --steps events "$@"
