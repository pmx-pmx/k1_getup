from mjlab.tasks.registry import register_mjlab_task

from .env_cfgs import booster_k1_getup_env_cfg, booster_k1_getup_push_env_cfg
from .recovery_env_cfg import booster_k1_recovery_env_cfg
from .rl_cfg import (
  booster_k1_getup_ppo_runner_cfg,
  booster_k1_getup_push_ppo_runner_cfg,
  booster_k1_recovery_ppo_runner_cfg,
)

register_mjlab_task(
  task_id="Mjlab-Getup-Flat-Booster-K1",
  env_cfg=booster_k1_getup_env_cfg(),
  play_env_cfg=booster_k1_getup_env_cfg(play=True),
  rl_cfg=booster_k1_getup_ppo_runner_cfg(),
)

# Getup + push episodes (one policy for balance after a push and getup after a fall).
register_mjlab_task(
  task_id="Mjlab-Getup-Push-Flat-Booster-K1",
  env_cfg=booster_k1_getup_push_env_cfg(),
  play_env_cfg=booster_k1_getup_push_env_cfg(play=True),
  rl_cfg=booster_k1_getup_push_ppo_runner_cfg(),
)

# Route B: unified recovery policy (balance -> safe fall -> getup) taking over from the walking /
# running / kicking controller at the fall detector's trigger (see recovery_env_cfg.py).
register_mjlab_task(
  task_id="Mjlab-Recovery-Flat-Booster-K1",
  env_cfg=booster_k1_recovery_env_cfg(),
  play_env_cfg=booster_k1_recovery_env_cfg(play=True),
  rl_cfg=booster_k1_recovery_ppo_runner_cfg(),
)

# Robust, handoff-ready recovery (fall-state replay, handoff objectives, heading command, soccer
# clutter, wider DR, mirror augmentation); see robust_env_cfg.py. Ablations for the paper: one
# component switched off each (same seed / iterations as the full task).
from .rl_cfg import booster_k1_robust_ppo_runner_cfg  # noqa: E402
from .robust_env_cfg import RobustOptions, booster_k1_robust_env_cfg  # noqa: E402

register_mjlab_task(
  task_id="Mjlab-Recovery-Robust-Flat-Booster-K1",
  env_cfg=booster_k1_robust_env_cfg(),
  play_env_cfg=booster_k1_robust_env_cfg(play=True),
  rl_cfg=booster_k1_robust_ppo_runner_cfg(),
)
for _suffix, _opt in (("NoReplay", "replay"), ("NoHandoff", "handoff"), ("NoHeading", "heading"),
                      ("NoClutter", "clutter"), ("NoDRPlus", "dr_plus"), ("NoPrivileged", "privileged")):
  register_mjlab_task(
    task_id=f"Mjlab-Recovery-Robust-{_suffix}-Flat-Booster-K1",
    env_cfg=booster_k1_robust_env_cfg(opts=RobustOptions(**{_opt: False})),
    play_env_cfg=booster_k1_robust_env_cfg(play=True, opts=RobustOptions(**{_opt: False})),
    rl_cfg=booster_k1_robust_ppo_runner_cfg(),
  )
register_mjlab_task(
  task_id="Mjlab-Recovery-Robust-NoSym-Flat-Booster-K1",
  env_cfg=booster_k1_robust_env_cfg(),
  play_env_cfg=booster_k1_robust_env_cfg(play=True),
  rl_cfg=booster_k1_robust_ppo_runner_cfg(symmetry=False),
)
