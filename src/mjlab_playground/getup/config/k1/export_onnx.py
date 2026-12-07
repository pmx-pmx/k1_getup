"""Export a trained K1 getup checkpoint to ONNX and print the I/O contract for deployment.

Usage (from the repo root):
  uv run python -m mjlab_playground.getup.config.k1.export_onnx \
      --checkpoint logs/rsl_rl/k1_getup/<run>/model_2999.pt [--output k1_getup.onnx]

Deployment contract (50 Hz, joints in K1_JOINT_ORDER):
  input  (72) = gyro[3] (rad/s, body frame), projected gravity[3] (body frame),
                joint_pos - standing_pose [22], joint_vel * 0.1 [22], last raw action [22]
  output (22) = raw action a;   a_c = clip(a, -3, 3);   joint target = measured joint pos + a_c
  (the ONNX model does not clip; feed a_c back as "last action" in the next input)
  motor gains during getup: B-Human "low" set (head 10/1.2, arms 10/1.0, hips+knees 50/4,
  ankles 25/2)
Run the policy only after the robot has come to rest on the ground (training uses a 1 s
settle window in which the action is ignored and the targets hold the current position).
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from mjlab_playground.asset_zoo.robots.booster_k1.k1_constants import (
  HOME_KEYFRAME,
  K1_JOINT_ORDER,
)
from mjlab_playground.getup.config.k1.env_cfgs import booster_k1_getup_env_cfg
from mjlab_playground.getup.config.k1.rl_cfg import booster_k1_getup_ppo_runner_cfg


def main() -> None:
  cli = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  cli.add_argument("--checkpoint", type=Path, required=True)
  cli.add_argument("--output", type=Path, default=None)
  cli.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = cli.parse_args()

  env_cfg = booster_k1_getup_env_cfg(play=True)
  env_cfg.scene.num_envs = 1
  agent_cfg = booster_k1_getup_ppo_runner_cfg()
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=args.device),
    clip_actions=agent_cfg.clip_actions,
  )
  try:
    actor_dim = env.unwrapped.observation_manager.group_obs_dim["actor"]
    print(
      f"actor input dim: {actor_dim}  terms: {env.unwrapped.observation_manager.active_terms['actor']}"
    )
    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=args.device)
    runner.load(
      str(args.checkpoint),
      load_cfg={"actor": True},
      strict=True,
      map_location=args.device,
    )
    output = args.output or args.checkpoint.with_suffix(".onnx")
    runner.export_policy_to_onnx(str(output.parent), output.name)
    print(f"exported: {output}")
    print("joint order:", ", ".join(K1_JOINT_ORDER))
    standing = {name: 0.0 for name in K1_JOINT_ORDER}
    import re

    assert HOME_KEYFRAME.joint_pos is not None
    for pattern, value in HOME_KEYFRAME.joint_pos.items():
      for name in K1_JOINT_ORDER:
        if re.fullmatch(pattern, name):
          standing[name] = value
    print(
      "standing pose (subtract from measured joint pos):",
      [standing[n] for n in K1_JOINT_ORDER],
    )
  finally:
    env.close()


if __name__ == "__main__":
  main()
