"""pure_rl — 10 Hz closed-loop SAC for the SO-101 Advanced pick-and-place task.

The policy outputs a 6D delta command (dx, dy, dz, dpitch, dq4, dgrip) every 0.10 s.
No scripted motion sequence is used at inference time.
Design reference: docs/pure_rl_10hz_design.md
"""

ENV_VERSION = "pure_rl_10hz_v1"
OBS_VERSION = "obs66_priv25_v1"
REWARD_VERSION = "v1.0"

ACTOR_DIM = 66
PRIV_DIM = 25
ACTION_DIM = 6
