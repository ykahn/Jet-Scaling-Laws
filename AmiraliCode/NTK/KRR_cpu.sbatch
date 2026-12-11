#!/bin/bash
#SBATCH --account=def-yfkahn
#SBATCH --job-name=krrL4cpu_efpV3D20_Zqq_mZ_krr_M3
#SBATCH --array=0
#SBATCH --time=3:00:00
#SBATCH --cpus-per-task=32
#SBATCH --mem=160G
#SBATCH --output=../data/logs/%x-%A_%a.out
# KRR run r on the CPU, r = the array index (about 1.5 h). --array=0 does run 0 only, to check the GPU's run 0
# against it; sbatch --array=0-9 KRR_cpu.sbatch does all 10. Output: KRR.py's save_krr.
set -euo pipefail
source ../rorqual_env.sh
export OMP_NUM_THREADS=$SLURM_CPUS_PER_TASK FLEXIBLAS_NUM_THREADS=$SLURM_CPUS_PER_TASK
# numpy asks Linux for huge memory pages for every array of 4 MB or more; on a busy node, finding them made the
# kernel values 4 times slower (our timing tests, 2026-12). 0 turns this off; the results are the same.
export NUMPY_MADVISE_HUGEPAGE=0
python KRR.py --r $SLURM_ARRAY_TASK_ID \
    --features ../data/features/efpV3D20/Zqq_mZ_krr_M3.npy --std-features ../data/features/efpV3D20/Zqq_mZ_M3.npy \
    --targets ../data/targets/thrust/Zqq_mZ_krr_M3.npy --std-targets ../data/targets/thrust/Zqq_mZ_M3.npy
