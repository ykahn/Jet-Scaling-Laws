#!/bin/bash
#SBATCH --job-name=test-gpu
#SBATCH --time=0:45:00
#SBATCH --output=../data/logs/%x-%j.out
# The test of the three environments on one GPU (site.sh: GPU_OPTS), from this folder; about 10 minutes:
#   sbatch $GPU_OPTS test_gpu.sbatch          submit.sh test does it
# Its log must end with "ALL TESTS PASSED"; a failed step stops it there.
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
set +u; source site.sh; set -u
export PYTHONUNBUFFERED=1
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
cd ..
echo "== the CPU environment: Pythia"
( set +u; env_cpu; set -u; python perimeter_jobs/check_cpu.py )
echo "== the KRR environment: cupy on the GPU"
( set +u; env_krr; set -u; python -c "
import cupy as cp, numpy as np
a = cp.random.default_rng(0).standard_normal((3000, 3000)); k = a @ a.T + 3000 * cp.eye(3000)
c = cp.linalg.cholesky(k); err = float(cp.abs(c @ c.T - k).max() / cp.abs(k).max())
assert err < 1e-12, err
print('cupy', cp.__version__, 'numpy', np.__version__, 'Cholesky on the GPU ok')
import krr_gpu, ntk_gpu   # the KRR's own imports of cupy's parts
print('krr_gpu imports')" )
echo "== the networks' environment: the code's selftests"
set +u; env_nn; set -u
python -c "
import torch
assert torch.cuda.is_available(), 'torch finds no GPU: the wrong torch build for this driver?'
print('torch', torch.__version__, 'CUDA', torch.version.cuda, torch.cuda.get_device_name(0))"
python nn_stop.py selftest
python nn_gpu.py selftest
echo "== two networks with known results"
python perimeter_jobs/check_trainer.py
echo "ALL TESTS PASSED"
