"""Capture minimum/maximum fall-severity states from the K1 handover bank.

This script deliberately renders each state before the policy or simulator advances.  It builds
the same deterministic procedural bank used by recovery training: 20,000 states for each of
walk, run, kick, and fall with seed 0.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul
from mjlab_playground.getup.config.k1.handover_kin import MODES
from mjlab_playground.getup.config.k1.recovery import (
  START_TYPES,
  tilt_and_rate_torch,
)
from mjlab_playground.getup.config.k1.recovery_env_cfg import (
  booster_k1_recovery_env_cfg,
)
from mjlab_playground.getup.config.k1.recovery_switch import SwitchConfig
from PIL import Image, ImageDraw, ImageFont


def _frame_to_image(frame: np.ndarray) -> Image.Image:
  frame = np.asarray(frame)
  if np.issubdtype(frame.dtype, np.floating):
    frame = np.clip(frame * 255.0, 0, 255).astype(np.uint8)
  elif frame.dtype != np.uint8:
    frame = np.clip(frame, 0, 255).astype(np.uint8)
  if frame.shape[-1] == 4:
    frame = frame[..., :3]
  return Image.fromarray(frame, mode="RGB")


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont:
  name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
  return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)


def _annotate_pair(
  left: Image.Image,
  right: Image.Image,
  mode: str,
  level: str,
  metrics: dict[str, float | int],
) -> Image.Image:
  canvas = Image.new("RGB", (left.width + right.width, left.height), "black")
  canvas.paste(left, (0, 0))
  canvas.paste(right, (left.width, 0))
  draw = ImageDraw.Draw(canvas, "RGBA")
  color = (75, 225, 125, 255) if level == "MIN" else (255, 95, 95, 255)
  draw.rectangle((0, 0, canvas.width, 104), fill=(0, 0, 0, 185))
  title = f"{mode.upper()}  |  {level} FALL-SEVERITY STATE"
  details = (
    f"difficulty={metrics['difficulty']:.4f}   tilt={metrics['tilt_deg']:.2f} deg   "
    f"fall-rate={metrics['fall_rate_rad_s']:.2f} rad/s   "
    f"predicted-tilt={metrics['predicted_tilt_deg']:.2f} deg   "
    f"speed={metrics['root_speed_m_s']:.2f} m/s"
  )
  draw.text((22, 12), title, font=_font(29, bold=True), fill=color)
  draw.text((22, 57), details, font=_font(20), fill=(255, 255, 255, 255))
  draw.rectangle((14, canvas.height - 52, 185, canvas.height - 12), fill=(0, 0, 0, 165))
  draw.rectangle(
    (left.width + 14, canvas.height - 52, left.width + 235, canvas.height - 12),
    fill=(0, 0, 0, 165),
  )
  draw.text(
    (27, canvas.height - 43), "VIEW A (yaw 0)", font=_font(18, bold=True), fill="white"
  )
  draw.text(
    (left.width + 27, canvas.height - 43),
    "VIEW B (yaw +90)",
    font=_font(18, bold=True),
    fill="white",
  )
  return canvas


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--output", type=Path, required=True)
  parser.add_argument("--device", default="cuda:2")
  parser.add_argument("--per-mode", type=int, default=20_000)
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--width", type=int, default=720)
  parser.add_argument("--height", type=int, default=720)
  args = parser.parse_args()

  output = args.output.resolve()
  output.mkdir(parents=True, exist_ok=True)

  env_cfg = booster_k1_recovery_env_cfg(play=False)
  env_cfg.seed = args.seed
  env_cfg.scene.num_envs = 1
  env_cfg.curriculum = {}
  env_cfg.observations["actor"].enable_corruption = False
  env_cfg.events["reset_recovery_start"].params.update(
    start_weights={"walk": 1.0},
    difficulty=1.0,
    procedural_per_mode=args.per_mode,
    seed=args.seed,
    bank_paths=(),
  )
  env_cfg.events["push"].params["push_probability"] = 0.0

  viewer = env_cfg.viewer
  viewer.origin_type = viewer.OriginType.WORLD
  viewer.entity_name = None
  viewer.body_name = None
  viewer.env_idx = 0
  viewer.max_extra_envs = 0
  viewer.lookat = (0.0, 0.0, 0.42)
  viewer.distance = 1.75
  viewer.fovy = 42.0
  viewer.elevation = -7.0
  viewer.azimuth = 90.0
  viewer.width = args.width
  viewer.height = args.height

  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device, render_mode="rgb_array")
  try:
    # The procedural bank is lazily created by the first reset event.
    env.reset()
    reset_cfg = env.event_manager.get_term_cfg("reset_recovery_start")
    term = reset_cfg.func
    if not hasattr(term, "_bank") or term._bank is None:
      raise RuntimeError("reset_recovery_start did not expose the generated state bank")
    bank = term._bank
    if len(bank["mode"]) != 4 * args.per_mode:
      raise RuntimeError(
        f"expected {4 * args.per_mode} procedural states, got {len(bank['mode'])}"
      )

    q = bank["root_quat"]
    gravity_w = torch.zeros((len(q), 3), device=env.device)
    gravity_w[:, 2] = -1.0
    gravity_b = quat_apply(quat_inv(q), gravity_w)
    gyro_b = quat_apply(quat_inv(q), bank["root_ang_vel"])
    tilt, rate = tilt_and_rate_torch(gravity_b, gyro_b)
    detector = SwitchConfig()
    predicted = tilt + torch.clamp(rate, min=0.0) * detector.lookahead_s
    root_speed = torch.linalg.vector_norm(bank["root_lin_vel"][:, :2], dim=-1)
    root_omega = torch.linalg.vector_norm(bank["root_ang_vel"], dim=-1)

    selected: list[dict[str, object]] = []
    images: dict[tuple[str, str], Image.Image] = {}
    robot = env.scene["robot"]
    env_id = torch.tensor([0], device=env.device, dtype=torch.long)

    def render_state(index: int, yaw_deg: float) -> Image.Image:
      yaw = math.radians(yaw_deg)
      yaw_q = torch.tensor(
        [[math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]],
        dtype=bank["root_quat"].dtype,
        device=env.device,
      )
      state_q = quat_mul(yaw_q, bank["root_quat"][index : index + 1])
      state_v = quat_apply(yaw_q, bank["root_lin_vel"][index : index + 1])
      state_w = quat_apply(yaw_q, bank["root_ang_vel"][index : index + 1])
      pos = env.scene.env_origins[env_id].clone()
      pos[:, 2] += bank["root_z"][index]
      root = torch.cat((pos, state_q, state_v, state_w), dim=-1)
      robot.write_root_state_to_sim(root, env_ids=env_id)
      robot.write_joint_state_to_sim(
        bank["joint_pos"][index : index + 1],
        bank["joint_vel"][index : index + 1],
        env_ids=env_id,
      )
      env.scene.update(0.0)
      frame = env.render()
      if frame is None:
        raise RuntimeError("The RGB renderer returned no frame")
      return _frame_to_image(frame)

    for mode_id, mode in enumerate(MODES):
      indices = torch.nonzero(bank["mode"] == mode_id).squeeze(-1)
      if len(indices) != args.per_mode:
        raise RuntimeError(
          f"{mode}: expected {args.per_mode} states, got {len(indices)}"
        )
      mode_score = predicted[indices]
      choices = {
        "MIN": int(indices[torch.argmin(mode_score)].item()),
        "MAX": int(indices[torch.argmax(mode_score)].item()),
      }
      threshold_deg = float(
        detector.trigger_deg.get(mode, detector.default_trigger_deg)
      )

      for level, index in choices.items():
        metrics: dict[str, float | int] = {
          "bank_index": index,
          "mode_id": mode_id,
          "start_type_id": START_TYPES.index(mode),
          "difficulty": float(bank["difficulty"][index].item()),
          "tilt_deg": math.degrees(float(tilt[index].item())),
          "fall_rate_rad_s": float(rate[index].item()),
          "predicted_tilt_deg": math.degrees(float(predicted[index].item())),
          "trigger_threshold_deg": threshold_deg,
          "predicted_trigger_ratio": math.degrees(float(predicted[index].item()))
          / threshold_deg,
          "root_speed_m_s": float(root_speed[index].item()),
          "root_omega_rad_s": float(root_omega[index].item()),
          "root_height_m": float(bank["root_z"][index].item()),
          "max_abs_joint_velocity_rad_s": float(
            bank["joint_vel"][index].abs().max().item()
          ),
        }
        left = render_state(index, 0.0)
        right = render_state(index, 90.0)
        combined = _annotate_pair(left, right, mode, level, metrics)
        filename = f"{mode}_{level.lower()}_fall_severity.png"
        combined.save(output / filename, optimize=True)
        images[(mode, level)] = combined
        selected.append(
          {
            "mode": mode,
            "level": level.lower(),
            "selection_metric": "predicted_tilt_deg",
            "file": filename,
            **metrics,
          }
        )
        print(
          f"[capture] {mode:4s} {level}: index={index}, "
          f"d={metrics['difficulty']:.4f}, tilt={metrics['tilt_deg']:.2f} deg, "
          f"rate={metrics['fall_rate_rad_s']:.2f} rad/s, "
          f"pred={metrics['predicted_tilt_deg']:.2f} deg"
        )

    thumb_w, thumb_h = 900, 450
    sheet = Image.new("RGB", (2 * thumb_w, 4 * thumb_h), (16, 22, 30))
    for row, mode in enumerate(MODES):
      for col, level in enumerate(("MIN", "MAX")):
        image = images[(mode, level)].resize(
          (thumb_w, thumb_h), Image.Resampling.LANCZOS
        )
        sheet.paste(image, (col * thumb_w, row * thumb_h))
    sheet.save(output / "k1_handover_min_max_contact_sheet.png", optimize=True)

    metadata = {
      "source": {
        "task": "Mjlab-Recovery-Flat-Booster-K1",
        "generator": "handover_kin.generate_procedural_bank",
        "reset_event": "recovery.reset_recovery_start",
        "procedural_per_mode": args.per_mode,
        "total_states": 4 * args.per_mode,
        "seed": args.seed,
        "policy_steps_before_capture": 0,
        "simulator_steps_before_capture": 0,
      },
      "selection": {
        "definition": (
          "minimum/maximum predicted fall severity within all 20,000 states of each mode"
        ),
        "formula": "tilt + max(fall_rate, 0) * 0.15 seconds",
        "note": (
          "difficulty is a generation/curriculum parameter; because other quantities are "
          "randomized, the physically smallest/largest state need not have exactly d=0 or d=1"
        ),
      },
      "states": selected,
    }
    (output / "k1_handover_min_max_metadata.json").write_text(
      json.dumps(metadata, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
  finally:
    env.close()


if __name__ == "__main__":
  main()
