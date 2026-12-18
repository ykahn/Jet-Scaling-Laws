# The key every job passes to pipeline.py: KEY from the environment (run_key.sh exports it; the sbatch files refuse to
# run without it, so a job never computes the default key by accident), else the default below for `source key.sh`
# by hand: Zqq at the Z mass with massless quarks, M = 3, efpV3D20, depth 4, standardized features (not normalized),
# bias variance 0.1, the setting of every plot from 2026-12-13 on (the paper's); the runs from 2026-12-13 on compute
# the K-random target only (--targets; the code does any of thrust, C-parameter, sphericity and K-random in one run,
# as --targets thrust C-parameter sphericity K-random). KEY_EXTRA adds to either:
# KEY_EXTRA="--gauss 3" KEY="..." sbatch ...
KEY="${KEY:---process Zqq --ecm 91.188 --alpha-s 0.1365 --alpha-s-running --massless --M 3 --features efpV3D20 --depth 4 --normalize none --sb2 0.1 --targets K-random}"
KEY="$KEY ${KEY_EXTRA:-}"
