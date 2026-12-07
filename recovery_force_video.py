"""Record a 60-second physical-disturbance montage for a trained K1 policy.

The disturbances use the same DisturbanceSampler as training: a force is held
briefly at a random point on the selected body, including the foot trip/sweep.
"""

from __future__ import annotations

import argparse
import math
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.wrappers import VideoRecorder

from mjlab_playground.getup.config.k1.env_cfgs import booster_k1_getup_env_cfg
from mjlab_playground.getup.config.k1.push import (
  DISTURBANCES,
  MAX_FORCE_N,
  DisturbanceSampler,
)
from mjlab_playground.getup.config.k1.rl_cfg import booster_k1_getup_ppo_runner_cfg


# Two in-distribution tests per disturbance type.  Each segment is six seconds,
# so the ten segments make an exact 60-second video at the environment step rate.
SEGMENTS = (
  ("foot", 0.75, 0.0),
  ("foot", 1.50, 90.0),
  ("leg", 0.75, 180.0),
  ("leg", 1.50, -90.0),
  ("body", 0.75, 45.0),
  ("body", 1.50, -135.0),
  ("arm", 0.75, 135.0),
  ("arm", 1.50, -45.0),
  ("head", 0.75, 0.0),
  ("head", 1.50, 180.0),
)


def main() -> None:
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("--checkpoint", type=Path, required=True)
  cli.add_argument("--output", type=Path, required=True)
  cli.add_argument("--push-time", type=float, default=1.0)
  cli.add_argument("--segment-seconds", type=float, default=6.0)
  cli.add_argument("--max-force", type=float, default=MAX_FORCE_N)
  cli.add_argument("--seed", type=int, default=4998)
  cli.add_argument("--height", type=int, default=720)
  cli.add_argument("--width", type=int, default=1280)
  cli.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = cli.parse_args()

  output = args.output.resolve()
  generated = output.with_name(f"{output.stem}-step-0.mp4")
  if output.exists() or generated.exists():
    raise FileExistsError(f"Refusing to overwrite {output} or {generated}")
  output.parent.mkdir(parents=True, exist_ok=True)

  torch.manual_seed(args.seed)
  env_cfg = booster_k1_getup_env_cfg(play=True)
  env_cfg.seed = args.seed
  env_cfg.scene.num_envs = 1
  env_cfg.viewer.height = args.height
  env_cfg.viewer.width = args.width
  env_cfg.events["reset_fallen_or_standing"].params["fall_probability"] = 0.0
  env_cfg.curriculum = {}
  env_cfg.episode_length_s = len(SEGMENTS) * args.segment_seconds + 10.0
  env_cfg.terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True)
  }

  agent_cfg = booster_k1_getup_ppo_runner_cfg()
  base_env = ManagerBasedRlEnv(
    cfg=env_cfg, device=args.device, render_mode="rgb_array"
  )
  dt = base_env.step_dt
  segment_steps = int(round(args.segment_seconds / dt))
  push_step = int(round(args.push_time / dt))
  total_steps = segment_steps * len(SEGMENTS)
  recorded_env = VideoRecorder(
    base_env,
    video_folder=output.parent,
    step_trigger=lambda step: step == 0,
    video_length=total_steps,
    name_prefix=output.stem,
  )
  env = RslRlVecEnvWrapper(recorded_env, clip_actions=agent_cfg.clip_actions)
  raw = env.unwrapped

  try:
    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=args.device)
    runner.load(
      str(args.checkpoint),
      load_cfg={"actor": True},
      strict=True,
      map_location=args.device,
    )
    policy = runner.get_inference_policy(device=args.device)
    robot = raw.scene["robot"]
    sampler = DisturbanceSampler(
      raw, robot, list(DISTURBANCES), max_force_n=args.max_force
    )
    env_id = torch.tensor([0], dtype=torch.long, device=raw.device)

    with torch.no_grad():
      for index, (kind, size, direction_deg) in enumerate(SEGMENTS, start=1):
        print(
          f"[INFO] Segment {index:02d}/{len(SEGMENTS)}: "
          f"{kind}, size={size:.2f} m/s, direction={direction_deg:.0f} deg"
        )
        obs, _ = env.reset()
        disturbance = None
        remaining = torch.zeros(1, dtype=torch.long, device=raw.device)
        wrench_on = False

        for step in range(segment_steps):
          if step == push_step:
            kind_index = sampler.types.index(kind)
            disturbance = sampler.sample(
              env_id,
              torch.tensor([size], device=raw.device),
              type_idx=torch.tensor([kind_index], dtype=torch.long, device=raw.device),
              rel_az=torch.tensor(
                [math.radians(direction_deg)], device=raw.device
              ),
            )
            remaining = disturbance["steps"].clone()
            target = sampler.target_names[int(disturbance["target"][0])]
            force = float(disturbance["force"][0].norm())
            duration = int(disturbance["steps"][0]) * dt
            print(
              f"[INFO]   target={target}, force={force:.1f} N, "
              f"duration={duration:.3f} s"
            )

          if disturbance is not None:
            active = remaining > 0
            if bool(active.any()) or wrench_on:
              active_ids = active.nonzero().squeeze(-1)
              forces, torques = sampler.wrench(
                active_ids,
                disturbance["body"][active_ids],
                disturbance["local"][active_ids],
                disturbance["force"][active_ids],
              )
              robot.write_external_wrench_to_sim(forces, torques)
              wrench_on = bool(active.any())
              remaining = (remaining - 1).clamp(min=0)

          obs, _, _, _ = env.step(policy(obs))
  finally:
    env.close()

  if not generated.exists():
    raise FileNotFoundError(f"Expected recorder output was not created: {generated}")
  generated.rename(output)
  print(
    f"[INFO] Saved {total_steps} frames "
    f"({total_steps * dt:.2f} s) to {output}"
  )


if __name__ == "__main__":
  main()
