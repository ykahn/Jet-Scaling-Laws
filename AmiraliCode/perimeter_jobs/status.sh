#!/bin/bash
# ./status.sh: where the run stands. Our jobs in Slurm's queue; the network tasks done, being trained and failed, of
# the 1,440 of tasks_C_sphericity.txt; the failed lines with the end of their logs; the KRR files of each key (8 when
# complete: 4 targets x 2 sets); the last line of each data and KRR log; and as its last line the verdict: COMPLETE
# when every task is done, none has failed or is being trained, and the four keys have their 8 KRR files each;
# NOT COMPLETE with what is missing otherwise.
cd "$(dirname "$0")/.." || exit 1
Q=data/NN/queue/tasks_C_sphericity
ALL=$(grep -c . perimeter_jobs/tasks_C_sphericity.txt)
DONE=$(ls $Q/done 2>/dev/null | wc -l); CLAIMS=$(ls $Q/claims 2>/dev/null | wc -l); FAILED=$(ls $Q/failed 2>/dev/null | wc -l)
KRR=$(ls data/krr/Zuu_E1000*/M3/*/norm1_sb0/*/*.npz 2>/dev/null | wc -l)
echo "== jobs"; squeue -u "$USER" -o "%.12i %.12j %.3t %.11M %.11l %R"
echo "== network tasks: $DONE done of $ALL, $CLAIMS being trained, $FAILED failed"
for f in $Q/failed/*; do
    [ -e "$f" ] || continue
    n=$(basename "$f"); echo "-- failed line $n ($(cat "$f")): $(sed -n "${n}p" perimeter_jobs/tasks_C_sphericity.txt)"
    tail -n 5 data/logs/nn/tasks_C_sphericity/line$n.out
done
echo "== KRR files"
for d in data/krr/Zuu_E1000*/M3/*/norm1_sb0; do
    [ -d "$d" ] && echo "$d: $(ls $d/*/*.npz 2>/dev/null | wc -l) of 8"
done
echo "== logs"
for f in data/logs/data-*.out data/logs/krr-*.out; do
    [ -e "$f" ] && echo "$f: $(grep . "$f" | tail -n 1)"
done
if [ $DONE -eq $ALL ] && [ $CLAIMS -eq 0 ] && [ $FAILED -eq 0 ] && [ $KRR -eq 32 ]; then
    echo "== COMPLETE"
else
    echo "== NOT COMPLETE: $((ALL - DONE)) network tasks not done ($CLAIMS being trained, $FAILED failed), $KRR of 32 KRR files"
fi
exit 0
