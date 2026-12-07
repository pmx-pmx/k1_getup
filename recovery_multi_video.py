"""Record one section of a multi-robot K1 recovery demonstration."""

from __future__ import annotations

import argparse
import math
from collections import Counter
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
from mjlab_playground.getup.config.k1.recovery import START_TYPES
from mjlab_playground.getup.config.k1.recovery_env_cfg import (
  booster_k1_recovery_env_cfg,
)
from mjlab_playground.getup.config.k1.rl_cfg import booster_k1_getup_ppo_runner_cfg


HANDOVER_TYPES = ("walk", "run", "kick", "fall")


def configure_camera(env_cfg, num_envs: int, width: int, height: int) -> None:
  """Use a fixed world camera that contains the complete environment grid."""
  viewer = env_cfg.viewer
  viewer.origin_type = viewer.OriginType.WORLD
  viewer.entity_name = None
  viewer.body_name = None
  # Aim at the grid on the ground.  A torso-height target shifts the near
  # corner below the frame when viewing all 16 environments.
  viewer.lookat = (0.0, 0.0, 0.0)
  viewer.distance = 12.0
  viewer.fovy = 45.0
  viewer.elevation = -35.0
  viewer.azimuth = 135.0
  viewer.max_extra_envs = max(0, num_envs - 1)
  viewer.width = width
  viewer.height = height


def main() -> None:
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("--section", choices=("drop", "force", "handover"), required=True)
  cli.add_argument("--checkpoint", type=Path, required=True)
  cli.add_argument("--output", type=Path, required=True)
  cli.add_argument("--num-envs", type=int, default=16)
  cli.add_argument("--section-seconds", type=float, default=60.0)
  cli.add_argument("--segment-seconds", type=float, default=6.0)
  cli.add_argument("--push-time", type=float, default=1.0)
  cli.add_argument("--max-force", type=float, default=MAX_FORCE_N)
  cli.add_argument("--seed", type=int, default=4998)
  cli.add_argument("--height", type=int, default=1080)
  cli.add_argument("--width", type=int, default=1920)
  cli.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = cli.parse_args()

  output = args.output.resolve()
  generated = output.with_name(f"{output.stem}-step-0.mp4")
  if output.exists() or generated.exists():
    raise FileExistsError(f"Refusing to overwrite {output} or {generated}")
  output.parent.mkdir(parents=True, exist_ok=True)

  num_segments = int(round(args.section_seconds / args.segment_seconds))
  if abs(num_segments * args.segment_seconds - args.section_seconds) > 1e-6:
    raise ValueError("section-seconds must be divisible by segment-seconds")
  if args.num_envs < 4:
    raise ValueError("num-envs must be at least 4 for the multi-robot video")

  torch.manual_seed(args.seed)
  if args.section == "handover":
    env_cfg = booster_k1_recovery_env_cfg(play=True)
  else:
    env_cfg = booster_k1_getup_env_cfg(play=True)
    env_cfg.events["reset_fallen_or_standing"].params["fall_probability"] = (
      1.0 if args.section == "drop" else 0.0
    )

  env_cfg.seed = args.seed
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.scene.env_spacing = 2.0
  env_cfg.curriculum = {}
  env_cfg.episode_length_s = args.section_seconds + 10.0
  env_cfg.terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True)
  }
  configure_camera(env_cfg, args.num_envs, args.width, args.height)

  agent_cfg = booster_k1_getup_ppo_runner_cfg()
  base_env = ManagerBasedRlEnv(
    cfg=env_cfg, device=args.device, render_mode="rgb_array"
  )
  dt = base_env.step_dt
  segment_steps = int(round(args.segment_seconds / dt))
  push_step = int(round(args.push_time / dt))
  total_steps = segment_steps * num_segments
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
    env_ids = torch.arange(args.num_envs, device=raw.device)

    reset_cfg = None
    sampler = None
    robot = raw.scene["robot"]
    if args.section == "handover":
      reset_cfg = raw.event_manager.get_term_cfg("reset_recovery_start")
    elif args.section == "force":
      sampler = DisturbanceSampler(
        raw, robot, list(DISTURBANCES), max_force_n=args.max_force
      )

    with torch.no_grad():
      for segment in range(num_segments):
        obs, _ = env.reset()

        if reset_cfg is not None:
          # Exactly four robots per start type for a 16-environment recording.
          for mode_index, mode in enumerate(HANDOVER_TYPES):
            ids = env_ids[mode_index::len(HANDOVER_TYPES)]
            reset_cfg.params["start_weights"] = {mode: 1.0}
            raw.event_manager.apply(
              "reset",
              env_ids=ids,
              global_env_step_count=raw.common_step_counter,
            )
          obs = env.get_observations()
          names = [START_TYPES[int(i)] for i in raw.extras["start_type"].tolist()]
          counts = dict(sorted(Counter(names).items()))
          print(
            f"[INFO] Segment {segment + 1:02d}/{num_segments}: "
            f"section=handover, starts={counts}"
          )
        else:
          print(
            f"[INFO] Segment {segment + 1:02d}/{num_segments}: "
            f"section={args.section}, robots={args.num_envs}"
          )

        disturbance = None
        remaining = torch.zeros(args.num_envs, dtype=torch.long, device=raw.device)
        wrench_on = False

        for step in range(segment_steps):
          if sampler is not None and step == push_step:
            num_types = len(sampler.types)
            type_idx = (env_ids + segment) % num_types
            # Balanced strengths in the final training range [0.5, 1.5] m/s.
            size = 0.5 + ((env_ids + 2 * segment) % 5).float() * 0.25
            # Eight evenly spaced horizontal directions, rotated each segment.
            rel_az = (
              ((env_ids + segment) % 8).float() * (2.0 * math.pi / 8.0)
              - math.pi
            )
            disturbance = sampler.sample(
              env_ids, size, type_idx=type_idx, rel_az=rel_az
            )
            remaining = disturbance["steps"].clone()
            counts = Counter(sampler.types[int(i)] for i in type_idx.tolist())
            print(
              f"[INFO]   physical disturbances={dict(sorted(counts.items()))}, "
              f"size={float(size.min()):.2f}..{float(size.max()):.2f} m/s"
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
