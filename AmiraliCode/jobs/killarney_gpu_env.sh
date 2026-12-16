# The environment of the GPU jobs (spectra, krr) on Killarney: CUDA 12.6 and a Python environment with cupy 14.1.0, numpy
# and scipy from the Alliance's wheelhouse (as on Rorqual, Fir and Nibi), kept in the group's /project
module load StdEnv/2023 python/3.12 cuda/12.6
source /project/aip-yfkahn/amira7/envs/cupy-env/bin/activate
