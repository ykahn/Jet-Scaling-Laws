# The environment of the CPU jobs (events, features, targets) on Killarney: efp's environment with Pythia, numpy and
# scipy (push-project's, the same as on Rorqual, Fir and Nibi)
module load StdEnv/2023 python/3.12 flint/3.6.0
source $HOME/MotherFolder/efp/envs/4c2ae3355e54/.venv/bin/activate
export FLEXIBLAS=imkl
