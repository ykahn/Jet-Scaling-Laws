# The environment of the GPU jobs (spectra, krr, spectrum_full): CUDA 12.6 and a Python environment with cupy 14.1.0, numpy
# and scipy, kept in /project (the home folder is near its quota of files)
module load StdEnv/2023 python/3.12 cuda/12.6
source /project/def-yfkahn/amira7/envs/cupy-env/bin/activate
