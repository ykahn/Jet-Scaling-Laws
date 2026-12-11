#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=krr_sem_draws_events
#SBATCH --time=1:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --output=../../data/logs/%x-%j.out
# UNREVIEWED DRAFT (2026-12-10): only the plots in figures/ have been looked at; this code has not been reviewed.
# The new events of sem_draws.py: 480 files of 1e5 Zqq events, seeds 1001, ..., 1480 (= 40 groups of 12 seeds), by
# gen_Zqq.py with its default settings, as for the production events. 32 seeds at a time, one per core (about 1.5 min
# and 1.5 GB each); a seed whose file exists is skipped. One job rather than an array of 480 one-core tasks: on a busy
# Rorqual the array's tasks started a few at a time (about 140 an hour). Output: data/sem_draws/events/.
# Submit from this folder.
set -euo pipefail
source ../../rorqual_env.sh
mkdir -p ../../data/sem_draws/events
seq 1001 1480 | xargs -P $SLURM_CPUS_PER_TASK -I{} sh -c \
    'f=../../data/sem_draws/events/Zqq_E91.188_as0.1365_run_n100000_seed{}.npz; [ -e "$f" ] || python ../../EventGeneration/gen_Zqq.py -n 100000 --seed {} --out "$f" > /dev/null'
ls ../../data/sem_draws/events | wc -l
