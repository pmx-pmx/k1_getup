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
