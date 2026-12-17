"""The two event sets of the dimension argument, as keys (keys.py). Every figure of the dimension argument draws
ZQQ on the left and UNIFORM on the right; a figure made on any other event set is a deviation and says so in its name.

ZQQ: Pythia's Z -> q qbar at the Z mass with the running alpha_s = 0.1365 and massless quarks, the 3-parton snapshot,
the EFPs of the connected multigraphs without leaves with at most 3 vertices and 20 edges (efpV3D20), standardized,
the NTK of depth 4 with sigma_b^2 = 0.1.
UNIFORM: the same with 3-particle events uniform in phase space (gen_uniform.py) in place of Pythia's.
"""

ZQQ = dict(process="Zqq", ecm=91.188, alpha_s=0.1365, alpha_s_running=True, massless=True, M=3, features="efpV3D20",
           depth=4, normalize="none", sb2=0.1, gauss=None)
UNIFORM = {**ZQQ, "process": "uniform"}
EVENT_SETS = (ZQQ, UNIFORM)  # left, right

# Deviations from the two event sets, for the test pages of the slides. Each is a group of keys; a script run with
# EVENT_GROUP=<name> in its environment works on that group instead of EVENT_SETS (selected).
ALPHAS = (0.05, 0.1365, 0.25)
SHOWERS = tuple({**base, "ecm": 151.0, "alpha_s": a, "M": "shower"}  # the full showers at 151 GeV:
                for a in ALPHAS for base in (ZQQ, UNIFORM))            # (Zqq, uniform) for each alpha_s
PARTONS = ({**ZQQ, "M": 4}, {**ZQQ, "M": 5}, {**ZQQ, "M": 6}, {**UNIFORM, "M": 4})  # more partons at the Z mass
QVECTORS = ({**ZQQ, "features": "Q2048"},)  # ZQQ with Q-vectors (qvectors.py) in place of the EFPs
QNORM = ({**QVECTORS[0], "normalize": "1", "sb2": 0.0},)  # the same with each row scaled to norm 1 and no bias
# Q-vector features for more event sets: the alpha_s = 0.1365 showers (Zqq, uniform), then PARTONS
QMORE = tuple({**key, "features": "Q2048"} for key in SHOWERS[2:4] + PARTONS)
V2 = tuple({**key, "features": "efpV2D10"} for key in EVENT_SETS)  # the two sets with EFPs of at most 2 vertices, 10 edges
GROUPS = {"v2": V2, "main": EVENT_SETS, "showers": SHOWERS, "partons": PARTONS, "qvectors": QVECTORS, "qnorm": QNORM, "qmore": QMORE,
          **{f"qmore{i}": (key,) for i, key in enumerate(QMORE)}}  # qmore<i>: one key at a time


def selected():
    """The keys a script works on: the group named by EVENT_GROUP in the environment, EVENT_SETS without it."""
    import os

    return GROUPS[os.environ.get("EVENT_GROUP", "main")]
