#!/bin/bash
# run_key.sh [options] -- <key flags>: submits one key's chain of jobs from this folder and prints their IDs:
#   events -> features (and targets) -> spectra and krr -> clean
# each step waiting for the one before to end well (afterok), so a failed step stops the chain and leaves the key's
# features for a rerun. Example:
#   ./run_key.sh --no-events --features-tasks 32 --features-time 2:00:00 -- --process Zqq --ecm 91.188 --alpha-s 0.1365 \
#       --alpha-s-running --massless --M 4 --features efpV3D20 --depth 4 --normalize none --sb2 0.1
# Options (defaults in brackets); a time is h:mm:ss, a memory is Slurm's (32G):
#   --no-events                the event set is complete already: the chain starts at the features
#   --events-only              submit the events job alone (an event set shared by several keys; their chains then
#                              use --no-events --after its ID)
#   --after ID                 the first job waits for job ID to end well (a chain after its event set's events job)
#   --after-any ID             the first job waits for job ID to end, well or not (a uniform shower's events job after
#                              its Z shower's: it needs only the first seed files, and checks them itself)
#   --events-time T [3:00:00]
#   --features-tasks N [16]  --features-time T [1:00:00]  --features-mem M [8G]
#   --spectra-time T [1:30:00]  --spectra-mem M [32G]  --spectra-array A [0-9]  (the tasks: 3,7 to redo two)
#   --krr-time T [3:00:00]  --krr-mem M [32G]
#   --cpus N [8]               cores of each GPU job (K-random only needs 1; 16 with a labelled target's dstemr)
#   --targets "T ..." [K-random]   the targets of the run, any of thrust, C-parameter, sphericity and K-random
#                              ("thrust C-parameter sphericity K-random" for all four): the labels of the labelled
#                              ones, and the tails and the KRR losses of each
#   --tag NAME                 appended to the job names (the log files are named after them)
#   --sbatch "OPTS"            extra sbatch options for every job of the chain (--exclude=fc10611, ...)
# Prints one line: events=<ID or -> features=<ID> spectra=<ID> krr=<ID> clean=<ID> (events=<ID> alone with --events-only).
set -euo pipefail
cd "$(dirname "$0")"
EVENTS=1; EVENTS_ONLY=0; AFTER=""; AFTER_ANY=""; EVENTS_TIME=3:00:00; FEATURES_TASKS=16; FEATURES_TIME=1:00:00; FEATURES_MEM=8G
SPECTRA_TIME=1:30:00; SPECTRA_MEM=32G; SPECTRA_ARRAY=0-9; KRR_TIME=3:00:00; KRR_MEM=32G; CPUS=8; TARGETS="K-random"; TAG=""; SBATCH_OPTS=""
while [ $# -gt 0 ]; do
    case "$1" in
        --no-events) EVENTS=0; shift ;;
        --events-only) EVENTS_ONLY=1; shift ;;
        --after) AFTER=$2; shift 2 ;;
        --after-any) AFTER_ANY=$2; shift 2 ;;
        --events-time) EVENTS_TIME=$2; shift 2 ;;
        --features-tasks) FEATURES_TASKS=$2; shift 2 ;;
        --features-time) FEATURES_TIME=$2; shift 2 ;;
        --features-mem) FEATURES_MEM=$2; shift 2 ;;
        --spectra-time) SPECTRA_TIME=$2; shift 2 ;;
        --spectra-mem) SPECTRA_MEM=$2; shift 2 ;;
        --spectra-array) SPECTRA_ARRAY=$2; shift 2 ;;
        --krr-time) KRR_TIME=$2; shift 2 ;;
        --krr-mem) KRR_MEM=$2; shift 2 ;;
        --cpus) CPUS=$2; shift 2 ;;
        --targets) TARGETS=$2; shift 2 ;;
        --tag) TAG=$2; shift 2 ;;
        --sbatch) SBATCH_OPTS=$2; shift 2 ;;
        --) shift; break ;;
        *) echo "run_key.sh: unknown option $1" >&2; exit 2 ;;
    esac
done
[ $# -gt 0 ] || { echo "run_key.sh: no key flags after --" >&2; exit 2; }
export KEY="$* --targets $TARGETS"  # key.sh passes it to every job
export FEATURES_TASKS  # features.sbatch: each task's share of the seed files
export CC_CLUSTER="${CC_CLUSTER:?CC_CLUSTER is not set: not on an Alliance cluster?}"
SUFFIX=${TAG:+-$TAG}
mkdir -p ../data/logs

SUBMITTED=""
submit() {  # submit VAR <sbatch options...> <file>: VAR gets the job ID (SBATCH_OPTS, the --sbatch options, go to every
    # job); if sbatch fails, the chain's jobs submitted before it (they would wait for nothing, or run alone) are
    # cancelled and the script stops
    local var=$1 id
    shift
    if ! id=$(sbatch --parsable $SBATCH_OPTS "$@" | tail -n1 | cut -d';' -f1) || ! [[ $id =~ ^[0-9]+$ ]]; then
        [ -n "$SUBMITTED" ] && scancel $SUBMITTED
        echo "run_key.sh: sbatch failed ($*); cancelled the chain's jobs submitted before it: ${SUBMITTED:-none}" >&2
        exit 1
    fi
    SUBMITTED="$SUBMITTED $id"
    printf -v "$var" '%s' "$id"
}
[ -z "$AFTER" ] || [ -z "$AFTER_ANY" ] || { echo "run_key.sh: --after and --after-any together" >&2; exit 2; }
DEP=${AFTER:+--dependency=afterok:$AFTER}${AFTER_ANY:+--dependency=afterany:$AFTER_ANY}
if [ $EVENTS = 1 ]; then
    submit EV $DEP --job-name=events$SUFFIX --time=$EVENTS_TIME events.sbatch
    DEP=--dependency=afterok:$EV
    if [ $EVENTS_ONLY = 1 ]; then
        echo "events=$EV"
        exit 0
    fi
else
    EV=-
fi
submit FT $DEP --job-name=features$SUFFIX --array=0-$((FEATURES_TASKS - 1)) --time=$FEATURES_TIME --mem=$FEATURES_MEM features.sbatch
submit SP --dependency=afterok:$FT --job-name=spectra$SUFFIX --array=$SPECTRA_ARRAY --time=$SPECTRA_TIME --mem=$SPECTRA_MEM --cpus-per-task=$CPUS spectra.sbatch
submit KR --dependency=afterok:$FT --job-name=krr$SUFFIX --time=$KRR_TIME --mem=$KRR_MEM --cpus-per-task=$CPUS krr.sbatch
submit CL --dependency=afterok:$SP:$KR --job-name=clean$SUFFIX clean.sbatch
echo "events=$EV features=$FT spectra=$SP krr=$KR clean=$CL"
