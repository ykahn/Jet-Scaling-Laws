#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=krr_draws_events
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=64
#SBATCH --mem=128G
#SBATCH --output=../data/logs/%x-%j.out
# The events of KRR_draws.py: 660 files of 1e5 Zqq events, seeds 2001, ..., 2660 (55 groups of 12 seeds), by
# gen_Zqq.py with its default settings, as for the production events. One seed per core, 64 at a time (about 1.5 min
# and 1.5 GB each); a seed whose file exists is skipped. Output: $SCRATCH/AmiraliCode/draws/events/, in /scratch
# since the events are needed only to make the features (KRR_draws_features.sbatch). Submit from this folder.
set -euo pipefail
source ../rorqual_env.sh
export EVENTS=$SCRATCH/AmiraliCode/draws/events
mkdir -p $EVENTS
seq 2001 2660 | xargs -P $SLURM_CPUS_PER_TASK -I{} sh -c \
    'f="$EVENTS/Zqq_E91.188_as0.1365_run_n100000_seed{}.npz"; [ -e "$f" ] || python ../EventGeneration/gen_Zqq.py -n 100000 --seed {} --out "$f" > /dev/null'
ls $EVENTS | wc -l
