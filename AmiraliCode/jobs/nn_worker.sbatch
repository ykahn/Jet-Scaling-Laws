#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=nn-worker
#SBATCH --gpus-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --time=3:00:00
#SBATCH --signal=B:TERM@240
#SBATCH --output=../data/logs/%x-%j.out
# One worker of the network runs: a job with one GPU that takes tasks from a task file (nn_tasks.py; each line the
# arguments of `python nn_pipeline.py --steps train`) until none is left or its time is up. Each of its K trainers
# takes the first line that nobody has taken or finished, trains that line's networks, and takes the next. The jobs
# are all alike: however many of them start, and whenever, the lines are done in the file's order.
#   sbatch --array=1-<jobs> [--time=...] nn_worker.sbatch <task file> [K]        from this folder (../data/logs must exist)
# K: the trainers that share the job's GPU, 1 if absent (more than one only where one trainer leaves the GPU idle).
# The queue of a task file tasks.txt is the folder ../data/NN/queue/tasks/, in which a line is known by its number:
#   tasks            the task file as the first job found it: a job stops if its task file is not this one, so a
#                    task file whose lines changed needs another name
#   claims/<line>/   a line somebody is training (job: the Slurm job; pid: the trainer)
#   done/<line>      a finished line
#   failed/<line>    a line whose trainer ended with an error: nobody takes it again until this file is deleted. Its
#                    log, like every line's: ../data/logs/nn/tasks/line<line>.out. A trainer takes no more lines
#                    after a failure of its own: a broken node or environment costs a line per trainer, not the file
# Four minutes before the time limit Slurm sends TERM: the job stops its trainers and gives its lines back (removes
# its claims). A network that was cut resumes from its checkpoint (nn_gpu.CKPT_EVERY) when a later job takes its
# line, and finished networks are skipped, so short jobs lose little. A job that dies without the signal leaves its
# claims: nn_release_stale.sh removes them. The GPU request, the cores and the account above are one cluster's; give
# another's on the command line (sbatch options come before the file name), with --mem=32G where a job does not get
# its memory with its GPU. A cut network that has a linearized model (up to 1e4 events) resumes only on the kind of
# GPU it started on (nn_gpu.py): on a cluster with several kinds, ask for one.
set -uo pipefail
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2
set +u  # a cluster's module command reads unset variables
source "${CC_CLUSTER:?CC_CLUSTER is not set: which <cluster>_nn_env.sh?}_nn_env.sh" || exit 1
set -u
python -c "import torch, numpy" || { echo "no torch in the environment of ${CC_CLUSTER}_nn_env.sh" >&2; exit 1; }
TASKS=$(realpath "${1:?the task file}"); K=${2:-1}
cd ..
NAME=$(basename "$TASKS" .txt)
Q=data/NN/queue/$NAME; LOGS=data/logs/nn/$NAME
ME=$SLURM_JOB_ID; STOP=$Q/stop.$ME
mkdir -p $Q/claims $Q/done $Q/failed $LOGS
if [ ! -e $Q/tasks ]; then cp "$TASKS" $Q/tasks.$ME && mv -n $Q/tasks.$ME $Q/tasks; rm -f $Q/tasks.$ME; fi  # the first job's copy stays
cmp -s "$TASKS" $Q/tasks || { echo "$TASKS is not the task file of $Q (its copy: $Q/tasks): give a changed file another name" >&2; exit 1; }
echo "$(date '+%F %T') job $ME on $(hostname): $TASKS, $K trainers"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader

worker() {
    local n=0 line log rc args
    while read -r line <&3 || [ -n "$line" ]; do  # the last line too, if it ends without a newline
        n=$((n + 1))
        [ -e $STOP ] && return
        [ -z "$line" ] && continue
        if [ -e $Q/done/$n ] || [ -e $Q/failed/$n ]; then continue; fi
        mkdir $Q/claims/$n 2>/dev/null || continue
        echo $ME > $Q/claims/$n/job
        if [ -e $Q/done/$n ] || [ -e $Q/failed/$n ]; then rm -rf $Q/claims/$n; continue; fi  # ended between the two looks
        log=$LOGS/line$n.out
        echo "$(date '+%F %T') job $ME on $(hostname): line $n: $line" >> $log
        read -r -a args <<< "$line"  # the line's words, as they are
        python nn_pipeline.py --steps train "${args[@]}" >> $log 2>&1 &
        echo $! > $Q/claims/$n/pid
        [ -e $STOP ] && kill $! 2>/dev/null  # the job began to end while this trainer started: finish may have missed it
        wait $!
        rc=$?
        [ -e $STOP ] && return  # the job is ending: finish gives the line back
        if [ $rc -eq 0 ]; then touch $Q/done/$n; else echo "job $ME rc=$rc" > $Q/failed/$n; fi
        echo "$(date '+%F %T') line $n ended, rc=$rc"
        rm -rf $Q/claims/$n
        [ $rc -eq 0 ] || return  # after a failure this trainer takes no more lines
    done 3< $Q/tasks
}

finish() {  # stop this job's trainers, then give their lines back
    touch $STOP
    local c
    for c in $Q/claims/*/; do
        [ "$(cat $c/job 2>/dev/null)" = "$ME" ] && kill "$(cat $c/pid 2>/dev/null)" 2>/dev/null
    done
    sleep 10
    for c in $Q/claims/*/; do
        [ "$(cat $c/job 2>/dev/null)" = "$ME" ] && rm -rf $c && echo "$(date '+%F %T') gave back $(basename $c)"
    done
}
trap finish TERM

for k in $(seq $K); do worker & sleep 3; done  # the trainers start apart, so that their first lines are in order
wait  # ends when every trainer has found no line left, or at the signal (then finish runs)
wait  # after the signal: until the trainers have returned
rm -f $STOP
echo "$(date '+%F %T') job $ME ends"
