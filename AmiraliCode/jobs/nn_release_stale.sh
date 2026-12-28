#!/bin/bash
# bash nn_release_stale.sh <task file> [--none-running]: removes, from the task file's queue folder, the claims of
# jobs that are no longer in Slurm's queue. A worker (nn_worker.sbatch) that died without Slurm's signal leaves its
# claims, and their lines would never be taken again. Run it where squeue lists the workers' jobs: a claim whose job
# squeue does not show is taken for dead, and a second trainer on a line that is still being trained would write
# into the same files. If squeue shows no job of yours at all, nothing is removed unless --none-running is given.
cd "$(dirname "$0")/.." || exit 1
Q=data/NN/queue/$(basename "${1:?the task file}" .txt)
queued=$(squeue -h -u "$USER" -o %A) || exit 1
if [ -z "$queued" ] && [ "${2:-}" != "--none-running" ]; then
    echo "squeue shows no job of $USER here: the wrong node? (--none-running to remove every claim)" >&2; exit 1
fi
for c in $Q/claims/*/; do
    [ -d "$c" ] || continue
    [ -n "$(find "$c" -maxdepth 0 -mmin +5)" ] || continue  # a claim just made may not have its job written yet
    job=$(cat $c/job 2>/dev/null)
    echo "$queued" | grep -qx "${job:-none}" || { rm -rf $c; echo "released $(basename $c) (job ${job:-not written})"; }
done
