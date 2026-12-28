#!/bin/bash
# bash pack.sh [--networks]: the results to send back, from what is there now (also while jobs run).
# Writes the networks' summaries (nn_pipeline.py --steps summary, a few minutes on one core, in the CPU environment),
# then ../perimeter_results.tar.gz: the KRR files, the networks' summaries and optimization schedules, the lists of
# finished and failed tasks, status.sh's output, and the logs of the test, data, KRR and worker jobs and of the
# failed lines. About 60 MB when the run is complete. What is not there yet is left out.
# --networks: also ../perimeter_networks.tar, every network's own file (its curves and test predictions; not the
# checkpoints of networks still training); a few GB.
set -euo pipefail
cd "$(dirname "$0")"
set +u; source site.sh; env_cpu; set -u
bash status.sh > ../data/logs/status.txt 2>&1 || true
cd ..
for ecm in 1000 10000; do
    for features in efpV3D20 Q2048; do
        python nn_pipeline.py --steps summary --process Zuu --ecm $ecm --alpha-s 0.1365 --alpha-s-running --massive \
            --M 3 --features $features --depth 4 --normalize 1 --sb2 0 --targets C-parameter sphericity
    done
done
Q=data/NN/queue/tasks_C_sphericity
ls $Q/done > data/logs/done_lines.txt 2>/dev/null || true
shopt -s nullglob   # a pattern that matches nothing gives nothing
for f in data/krr/Zuu_E1000* data/NN/Zuu_E1000*/M3/*/*/optimizationSchedule.txt data/NN/Zuu_E1000*/M3/*/*/*/summary.npz \
         data/logs/*.out data/logs/*.txt; do
    echo "$f"
done > data/logs/packed_files.txt
if [ -d $Q/failed ]; then echo $Q/failed >> data/logs/packed_files.txt; fi
for f in $Q/failed/*; do echo data/logs/nn/tasks_C_sphericity/line$(basename "$f").out; done >> data/logs/packed_files.txt
tar czf perimeter_results.tar.gz -T data/logs/packed_files.txt
echo "$(pwd)/perimeter_results.tar.gz: $(du -h perimeter_results.tar.gz | cut -f1)"
if [ "${1:-}" = "--networks" ]; then
    tar cf perimeter_networks.tar --exclude='*.ckpt' --exclude='*.tmp' \
        data/NN/Zuu_E1000*/M3/*/*/C-parameter/networks data/NN/Zuu_E1000*/M3/*/*/sphericity/networks
    echo "$(pwd)/perimeter_networks.tar: $(du -h perimeter_networks.tar | cut -f1)"
fi
