#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=events
#SBATCH --time=1:30:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --output=../data/logs/%x-%j.out
# The key's Pythia events: seed files of 1e5 events, 64 at a time, until the row table is full (about 645 files, 11
# batches of 1.5 min). Submit from this folder. The events go to data/events, a link into /scratch.
set -euo pipefail
source rorqual_env.sh; source key.sh
cd .. && python pipeline.py --steps events --workers $SLURM_CPUS_PER_TASK $KEY
