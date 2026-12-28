#!/bin/bash
# bash setup_envs.sh: builds the three Python environments of site.sh (ENVS/cpu, ENVS/krr, ENVS/nn) from the
# requirements files, and makes ../data/logs. Run it once, on a node with internet access, after site.sh is filled
# in. An environment that exists is left alone: delete its folder to rebuild it. One that fails to build is removed.
set -euo pipefail
cd "$(dirname "$0")"
set +u; source site.sh; modules; set -u
PYTHON=${PYTHON:-python3.12}   # a Python 3.12: PYTHON=/path/to/python3.12 bash setup_envs.sh to name another
mkdir -p "$ENVS" ../data/logs
for e in cpu krr nn; do
    [ -d "$ENVS/$e" ] && { echo "$ENVS/$e exists, left alone"; continue; }
    if ! { "$PYTHON" -m venv "$ENVS/$e" && "$ENVS/$e/bin/pip" install --upgrade pip \
            && "$ENVS/$e/bin/pip" install -r requirements_$e.txt; }; then
        rm -rf "$ENVS/$e"   # no half-built environment is left for the next run to take for a whole one
        echo "setup_envs.sh: the $e environment could not be built (requirements_$e.txt)" >&2
        exit 1
    fi
done
"$ENVS/cpu/bin/python" -c "import numpy, scipy, pythia8mc; print('cpu: numpy', numpy.__version__, 'pythia8mc ok')"
echo "built; the GPU environments are tested by: ./submit.sh test"
