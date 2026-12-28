#!/bin/bash
# The jobs of this folder, submitted with site.sh's options. From anywhere:
#   ./submit.sh test                   the test of the environments on one GPU (test_gpu.sbatch)
#   ./submit.sh all                    everything: the data of both energies, then, once both have passed their
#                                      check, the networks and the KRR
#   ./submit.sh data <ecm>             one energy's data job alone (1000 or 10000), e.g. after one was cut
#   ./submit.sh train                  the networks and the KRR alone, when the data of both energies is there
#   ./submit.sh workers <n>            n more network workers, each on one GPU (after workers died, were cut or
#                                      stopped at a failed line); each takes the next free line of the task file
#   ./submit.sh krr <ecm> <features>   one KRR job alone, e.g. after one was cut
# "The networks and the KRR" on N_GPUS GPUs: N_GPUS - 1 workers on tasks_C_sphericity.txt; on the last GPU the four
# KRR jobs one after another (1 TeV efpV3D20 first: its result is compared with the reference), and after them one
# more worker. Prints the job IDs.
set -euo pipefail
cd "$(dirname "$0")"
set +u; source site.sh; set -u
mkdir -p ../data/logs

SUBMITTED=""
job() {   # job <sbatch options and file>: submits, prints the job ID. If sbatch refuses, the jobs this call of
    # submit.sh has submitted before are cancelled (they would wait for nothing, or run alone) and the script stops
    local id
    if ! id=$(sbatch --parsable "$@" | tail -n1 | cut -d';' -f1) || ! [[ $id =~ ^[0-9]+$ ]]; then
        [ -n "$SUBMITTED" ] && scancel $SUBMITTED
        echo "submit.sh: sbatch refused ($*); cancelled the jobs submitted before it: ${SUBMITTED:-none}" >&2
        exit 1
    fi
    SUBMITTED="$SUBMITTED $id"
    LAST=$id
}

train() {   # train [dependency]: the workers and the KRR chain; every job waits for `dependency` (the data jobs,
    # ended well), and each job of the last GPU also for the one before it on that GPU, ended well or not
    local base=${1:-} k last=""
    if [ $N_GPUS -gt 1 ]; then
        job $GPU_OPTS ${base:+--dependency=$base} --array=1-$((N_GPUS - 1)) nn_worker.sbatch
        echo "workers: job array $LAST (1-$((N_GPUS - 1)))"
    fi
    for k in "1000 efpV3D20" "10000 efpV3D20" "1000 Q2048" "10000 Q2048"; do
        job $GPU_OPTS $(dependency "$base" "$last") krr.sbatch $k
        last=$LAST
        echo "krr $k: job $last"
    done
    job $GPU_OPTS $(dependency "$base" "$last") nn_worker.sbatch
    echo "the worker after the KRR jobs: job $LAST"
}

dependency() {   # dependency <base> <job>: the --dependency option for "base, and after job has ended"; nothing if both are empty
    local d=$1${1:+${2:+,}}${2:+afterany:$2}
    echo ${d:+--dependency=$d}
}

case "${1:-}" in
    test)
        job $GPU_OPTS test_gpu.sbatch
        echo "test: job $LAST; its log, ../data/logs/test-gpu-$LAST.out, must end with ALL TESTS PASSED" ;;
    all)
        job $CPU_OPTS data.sbatch 1000; d1=$LAST
        job $CPU_OPTS data.sbatch 10000; d2=$LAST
        echo "data: jobs $d1 (1 TeV) and $d2 (10 TeV)"
        train afterok:$d1:$d2 ;;
    data)
        job $CPU_OPTS data.sbatch ${2:?the energy}
        echo "data $2: job $LAST" ;;
    train)
        train ;;
    workers)
        job $GPU_OPTS --array=1-${2:?how many} nn_worker.sbatch
        echo "workers: job array $LAST" ;;
    krr)
        job $GPU_OPTS krr.sbatch ${2:?the energy} ${3:?the features}
        echo "krr $2 $3: job $LAST" ;;
    *)
        sed -n '2,13p' "$0"; exit 2 ;;
esac
