# This cluster's settings: the one file of this folder to edit. submit.sh and every job file read it.
# The values below are guesses for Symmetry; readmeForClaude.md, "Setting up", says how to find the right ones.
# An option's value cannot hold a space or a quote: the options are split at spaces.

# What a job asks Slurm for (sbatch options)
CPU_OPTS="--partition=defq --nodes=1 --exclusive --mem=0"            # the data job: one whole CPU node with all its memory
GPU_OPTS="--partition=defq --gres=gpu:1 --cpus-per-task=8 --mem=64G"   # a GPU job: one GPU, 8 cores, 64 GB of host memory
N_GPUS=8         # the GPUs our jobs may hold at once

# The data job's processes, one core each
WORKERS=64       # for the events and the EFP features: 2.5 GB of memory each
WORKERS_Q=40     # for the Q-vector features: 4 GB each

# The three Python environments (setup_envs.sh builds them in ENVS)
ENVS=$HOME/jsl_envs
modules() { :; }   # the cluster's modules, if the environments need any: modules() { module load python/3.12 cuda; }
env_cpu() { modules; source "$ENVS/cpu/bin/activate"; }   # events, features, labels, the networks' event files
env_krr() { modules; source "$ENVS/krr/bin/activate"; }   # KRR (cupy)
env_nn()  { modules; source "$ENVS/nn/bin/activate"; }    # the networks (torch)
