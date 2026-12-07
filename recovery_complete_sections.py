"""Record deterministic 60-second sections for the final K1 recovery video."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.utils.wrappers import VideoRecorder

from mjlab_playground.getup.config.k1.env_cfgs import booster_k1_getup_env_cfg
from mjlab_playground.getup.config.k1.recovery import START_TYPES
from mjlab_playground.getup.config.k1.recovery_env_cfg import (
  booster_k1_recovery_env_cfg,
)
from mjlab_playground.getup.config.k1.rl_cfg import booster_k1_getup_ppo_runner_cfg


HANDOVER_SEQUENCE = (
  "walk",
  "run",
  "kick",
  "fall",
  "walk",
  "run",
  "kick",
  "fall",
  "run",
  "fall",
)


def main() -> None:
  cli = argparse.ArgumentParser(description=__doc__)
  cli.add_argument("--section", choices=("drop", "handover"), required=True)
  cli.add_argument("--checkpoint", type=Path, required=True)
  cli.add_argument("--output", type=Path, required=True)
  cli.add_argument("--section-seconds", type=float, default=60.0)
  cli.add_argument("--segment-seconds", type=float, default=6.0)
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

  num_segments = int(round(args.section_seconds / args.segment_seconds))
  if abs(num_segments * args.segment_seconds - args.section_seconds) > 1e-6:
    raise ValueError("section-seconds must be divisible by segment-seconds")
  if args.section == "handover" and num_segments != len(HANDOVER_SEQUENCE):
    raise ValueError(
      f"handover section expects {len(HANDOVER_SEQUENCE)} segments, got {num_segments}"
    )

  torch.manual_seed(args.seed)
  if args.section == "drop":
    env_cfg = booster_k1_getup_env_cfg(play=True)
    env_cfg.events["reset_fallen_or_standing"].params["fall_probability"] = 1.0
  else:
    env_cfg = booster_k1_recovery_env_cfg(play=True)

  env_cfg.seed = args.seed
  env_cfg.scene.num_envs = 1
  env_cfg.viewer.height = args.height
  env_cfg.viewer.width = args.width
  env_cfg.curriculum = {}
  env_cfg.episode_length_s = args.section_seconds + 10.0
  env_cfg.terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True)
  }

  agent_cfg = booster_k1_getup_ppo_runner_cfg()
  base_env = ManagerBasedRlEnv(
    cfg=env_cfg, device=args.device, render_mode="rgb_array"
  )
  dt = base_env.step_dt
  segment_steps = int(round(args.segment_seconds / dt))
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
    reset_cfg = (
      raw.event_manager.get_term_cfg("reset_recovery_start")
      if args.section == "handover"
      else None
    )

    with torch.no_grad():
      for index in range(num_segments):
        if reset_cfg is not None:
          requested = HANDOVER_SEQUENCE[index]
          reset_cfg.params["start_weights"] = {requested: 1.0}
        else:
          requested = "drop"

        obs, _ = env.reset()
        actual = requested
        if args.section == "handover":
          actual = START_TYPES[int(raw.extras["start_type"][0])]
          if actual != requested:
            raise RuntimeError(f"requested {requested}, reset produced {actual}")
        print(
          f"[INFO] Segment {index + 1:02d}/{num_segments}: "
          f"section={args.section}, start={actual}"
        )

        for _ in range(segment_steps):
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
