"""Stratified fall-recovery benchmark (evaluation only): the paper's main evaluation protocol.

Every robot gets one scenario; scenarios are spread evenly over the robots:

  lying     prone, supine, side_left, side_right, sitting, kneeling, tangled (random drop):
            placed on the ground in that posture (+-0.3 rad joint noise), 1 s to come to rest
            with the policy off, then the policy acts. Times from the first policy step.
  handover  walk, run, kick, fall (procedural detector-handover states at difficulty 1.0).
            Times from the handover; a fall during recovery is timed from fall detection.

under one field CONDITION (one run per condition, --conditions to choose):

  nominal     flat, rigid, nominal motors
  ball        ball next to / under the robot          obstacle    capsule (robot leg / post) nearby
  bumps       up to 2 shoves while down               low_friction  friction 0.3-0.4
  soft_turf   contact time constant 0.03-0.04 s       weak_motors   kp x0.8, torque limit x0.8
  latency     maximum command delay (20 ms)

Metrics per scenario: success (standing at the end / never fell), time to stand (TTS) median /
P90, time to handoff-ready (TTR, handoff.handoff_ready) median / P90, ready fraction, heading
error at readiness (heading-command policies), fall fraction (handover), peak positive power
(W), peak head/trunk ground force (N). Results -> JSON next to the checkpoint.

Legacy 72-input policies (getup / route B checkpoints) are evaluated with --legacy (no heading
input) on exactly the same scenarios, which gives the baseline rows of the comparison table.

  uv run python -m mjlab_playground.getup.config.k1.robust_benchmark \
      --checkpoint logs/rsl_rl/k1_getup/<run>_robust/model_7999.pt --num-envs 4096
  uv run python -m mjlab_playground.getup.config.k1.robust_benchmark --legacy \
      --checkpoint logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/model_4998.pt
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from mjlab_playground.getup.config.k1.clutter import geom_solref_timeconst
from mjlab_playground.getup.config.k1.env_cfgs import _SETTLE_STEPS, _TORSO_HEIGHT, positive_mechanical_power
from mjlab_playground.getup.config.k1.handoff import _Feet, handoff_ready, heading_error
from mjlab_playground.getup.config.k1.push import robot_state
from mjlab_playground.getup.config.k1.recovery import START_TYPES
from mjlab_playground.getup.config.k1.rl_cfg import booster_k1_robust_ppo_runner_cfg
from mjlab_playground.getup.config.k1.robust_env_cfg import RobustOptions, booster_k1_robust_env_cfg

LYING = ("prone", "supine", "side_left", "side_right", "sitting", "kneeling", "tangled")
HANDOVER = ("walk", "run", "kick", "fall")
CONDITIONS = ("nominal", "ball", "obstacle", "bumps", "low_friction", "soft_turf", "weak_motors", "latency")


def _rot(axis: str, angle: np.ndarray) -> np.ndarray:
  c, s = np.cos(angle), np.sin(angle)
  o, z = np.ones_like(c), np.zeros_like(c)
  if axis == "x":
    m = [[o, z, z], [z, c, -s], [z, s, c]]
  elif axis == "y":
    m = [[c, z, s], [z, o, z], [-s, z, c]]
  else:
    m = [[c, -s, z], [s, c, z], [z, z, o]]
  return np.moveaxis(np.array(m), (0, 1), (-2, -1))


def lying_states(category: str, n: int, joint_names: list[str], q_home: np.ndarray, limits: np.ndarray,
                 rng: np.random.Generator) -> dict[str, np.ndarray]:
  """Root height / rotation and joint angles of a lying posture, lowest point 1 cm above ground."""
  from mjlab_playground.asset_zoo.robots.booster_k1.k1_constants import K1_XML
  from mjlab_playground.getup.config.k1.handover_kin import K1Kinematics, mat_to_quat

  col = {name: i for i, name in enumerate(joint_names)}
  q = np.tile(q_home, (n, 1)) + rng.uniform(-0.3, 0.3, (n, len(q_home)))
  jitter = np.radians(rng.uniform(-15, 15, n))
  if category == "prone":
    rot = _rot("y", np.pi / 2 + jitter)
  elif category == "supine":
    rot = _rot("y", -np.pi / 2 + jitter)
  elif category == "side_left":
    rot = _rot("x", -np.pi / 2 + jitter)
  elif category == "side_right":
    rot = _rot("x", np.pi / 2 + jitter)
  elif category == "sitting":
    rot = _rot("y", np.radians(-25) + jitter)
    for s in ("Left", "Right"):
      q[:, col[f"{s}_Hip_Pitch"]] = rng.uniform(-1.7, -1.3, n)
      q[:, col[f"{s}_Knee_Pitch"]] = rng.uniform(0.2, 0.8, n)
  elif category == "kneeling":
    rot = _rot("y", np.radians(10) + jitter)
    for s in ("Left", "Right"):
      q[:, col[f"{s}_Hip_Pitch"]] = rng.uniform(-0.3, 0.1, n)
      q[:, col[f"{s}_Knee_Pitch"]] = rng.uniform(1.8, 2.1, n)
      q[:, col[f"{s}_Ankle_Pitch"]] = rng.uniform(0.3, 0.6, n)
  else:
    raise ValueError(category)
  q = np.clip(q, limits[:, 0], limits[:, 1])
  kin = K1Kinematics(K1_XML)
  f = kin.fk(np.zeros((n, 3)), rot, {name: q[:, i] for i, name in enumerate(joint_names)})
  pts, _ = kin.collision_points(f)
  return {"root_z": 0.01 - pts[..., 2].min(1), "root_quat": mat_to_quat(rot), "joint_pos": q}


def quantiles(x: torch.Tensor) -> dict:
  if x.numel() == 0:
    return {"n": 0, "median": None, "p90": None}
  return {"n": int(x.numel()), "median": round(float(x.median()), 3), "p90": round(float(torch.quantile(x, 0.9)), 3)}


def apply_condition(cfg, condition: str, opts: RobustOptions) -> None:
  ev = cfg.events
  ev["push"].params.update(push_probability=0.0, bump_rate_hz=0.0, max_bumps=0)
  if "place_props" in ev:
    ev["place_props"].params.update(ball_prob=0.0, obstacle_prob=0.0)
  if "turf_softness" in ev:
    ev["turf_softness"].params["ranges"] = (0.01, 0.01)
  for key in ("pd_gains", "effort_limits", "link_inertia"):
    ev.pop(key, None)  # nominal robot unless the condition says otherwise
  if condition == "nominal":
    return
  if condition in ("ball", "obstacle"):
    if "place_props" not in ev:
      raise ValueError(f"condition {condition} needs the clutter component")
    ev["place_props"].params[f"{condition}_prob"] = 1.0
  elif condition == "bumps":
    ev["push"].params.update(bump_rate_hz=1.0, max_bumps=2, bump_size=(0.2, 0.5))
  elif condition == "low_friction":
    ev["geom_friction_slide"].params["ranges"] = (0.3, 0.4)
  elif condition == "soft_turf":
    ev["turf_softness"] = EventTermCfg(func=geom_solref_timeconst, mode="startup", params={"ranges": (0.03, 0.04)})
  elif condition == "weak_motors":
    ev["pd_gains"] = EventTermCfg(func=envs_mdp.dr.pd_gains, mode="startup",
                                  params={"kp_range": (0.8, 0.8), "kd_range": (1.0, 1.0),
                                          "asset_cfg": SceneEntityCfg("robot")})
    ev["effort_limits"] = EventTermCfg(func=envs_mdp.dr.effort_limits, mode="startup",
                                       params={"effort_limit_range": (0.8, 0.8), "asset_cfg": SceneEntityCfg("robot")})
  elif condition == "latency":
    art = cfg.scene.entities["robot"].articulation
    art.actuators = tuple(dataclasses.replace(a, delay_min_lag=4, delay_max_lag=4, delay_hold_prob=0.0)
                          for a in art.actuators)
  else:
    raise ValueError(condition)
  del opts


def run_condition(args, condition: str, opts: RobustOptions) -> dict:
  cfg = booster_k1_robust_env_cfg(play=True, opts=opts)
  cfg.seed = args.seed
  cfg.scene.num_envs = args.num_envs
  cfg.curriculum = {}
  cfg.episode_length_s = args.duration + 3.0
  cfg.terminations = {"time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True)}
  if "heading_command" in cfg.events:
    cfg.events["heading_command"].params["active_prob"] = 1.0
  apply_condition(cfg, condition, opts)

  agent_cfg = booster_k1_robust_ppo_runner_cfg(symmetry=False)
  env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=cfg, device=args.device), clip_actions=agent_cfg.clip_actions)
  raw = env.unwrapped
  out = {}
  try:
    runner = MjlabOnPolicyRunner(env, asdict(agent_cfg), device=args.device)
    runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=args.device)
    policy = runner.get_inference_policy(device=args.device)
    robot = raw.scene["robot"]
    feet = _Feet(raw)
    reset_term = raw.event_manager.get_term_cfg("reset_recovery_start")
    rng = np.random.default_rng(args.seed)
    n, dev, dt = raw.num_envs, raw.device, raw.step_dt
    for group, cats in (("lying", LYING), ("handover", HANDOVER)):
      if group == "handover":
        reset_term.params["start_weights"] = {c: 1.0 for c in HANDOVER}
      else:
        reset_term.params["start_weights"] = {"drop": 1.0}
      env.reset()
      if group == "lying":
        cat = torch.arange(n, device=dev) % len(cats)
        names = list(robot.joint_names)
        q_home = robot.data.default_joint_pos[0].cpu().numpy()
        limits = robot.data.soft_joint_pos_limits[0].cpu().numpy()
        for k, c in enumerate(cats):
          ids = (cat == k).nonzero().squeeze(-1)
          if c == "tangled" or len(ids) == 0:
            continue  # tangled = the drop state written by the reset
          st = lying_states(c, len(ids), names, q_home, limits, rng)
          pos = raw.scene.env_origins[ids].clone()
          pos[:, 2] += torch.as_tensor(st["root_z"], device=dev, dtype=torch.float32)
          quat = torch.as_tensor(st["root_quat"], device=dev, dtype=torch.float32)
          robot.write_root_state_to_sim(torch.cat([pos, quat, torch.zeros(len(ids), 6, device=dev)], -1), env_ids=ids)
          robot.write_joint_state_to_sim(torch.as_tensor(st["joint_pos"], device=dev, dtype=torch.float32),
                                         torch.zeros(len(ids), len(names), device=dev), env_ids=ids)
        raw.extras["settle_mask"][:] = True
        t0 = _SETTLE_STEPS
      else:
        cat = raw.extras["start_type"].clone() - START_TYPES.index("walk")
        t0 = 0
      obs = env.get_observations()
      origin = torch.full((n,), -1, dtype=torch.long, device=dev)
      stand = torch.full((n,), -1, dtype=torch.long, device=dev)
      ready = torch.full((n,), -1, dtype=torch.long, device=dev)
      head_err = torch.zeros(n, device=dev)
      peak_p = torch.zeros(n, device=dev)
      peak_f = torch.zeros(n, device=dev)
      fell = torch.zeros(n, dtype=torch.bool, device=dev)
      sensor = raw.scene["head_trunk_ground"] if "head_trunk_ground" in raw.scene.sensors else None
      with torch.no_grad():
        for t in range(1, t0 + int(round(args.duration / dt)) + 1):
          obs, _, _, _ = env.step(policy(obs))
          if t <= t0:
            continue
          standing, fallen, _ = robot_state(robot, _TORSO_HEIGHT)
          new = fallen & (origin < 0)
          origin[new] = t
          fell |= new
          up = standing & (origin >= 0) & (stand < 0) & (t > origin)
          stand[up] = t
          rd = handoff_ready(raw, feet, _TORSO_HEIGHT) & (ready < 0) & ((origin < 0) | (stand >= 0))
          ready[rd] = t
          head_err = torch.where(rd, heading_error(raw), head_err)
          peak_p = torch.maximum(peak_p, positive_mechanical_power(raw))
          if sensor is not None:
            fh = sensor.data.force_history
            f = torch.norm(fh, dim=-1).amax(dim=-1) if fh is not None else torch.norm(sensor.data.force, dim=-1)
            peak_f = torch.maximum(peak_f, f.amax(dim=-1))
        standing_end = standing.clone()
      base = torch.where(origin >= 0, origin, torch.full_like(origin, t0))
      tts = (stand - base).float() * dt
      ttr = (ready - base).float() * dt
      for k, c in enumerate(cats):
        sel = cat == k
        if not bool(sel.any()):
          continue
        ok_stand = sel & (stand >= 0)
        ok_ready = sel & (ready >= 0)
        row = {
          "n": int(sel.sum()),
          "success": float((standing_end[sel] & ((~fell[sel]) | (stand[sel] >= 0))).float().mean()),
          "fell_frac": float(fell[sel].float().mean()),
          "tts_s": quantiles(tts[ok_stand]),
          "within_1s": float((ok_stand & (tts <= 1.0)).float().sum() / max(1, int((sel & fell).sum()))),
          "ready_frac": float(ok_ready.float().sum() / sel.sum()),
          "ttr_s": quantiles(ttr[ok_ready]),
          "peak_power_w": quantiles(peak_p[sel]),
          "peak_head_trunk_force_n": quantiles(peak_f[sel]),
        }
        if "heading_command" in cfg.events and bool(ok_ready.any()):
          row["heading_err_deg"] = quantiles(torch.rad2deg(head_err[ok_ready].abs()))
        out[c] = row
  finally:
    env.close()
  return out


def main() -> None:
  cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  cli.add_argument("--checkpoint", type=Path, required=True)
  cli.add_argument("--num-envs", type=int, default=4096)
  cli.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS))
  cli.add_argument("--duration", type=float, default=5.0, help="s observed after the policy starts")
  cli.add_argument("--legacy", action="store_true", help="72-input policy (no heading command)")
  cli.add_argument("--seed", type=int, default=0)
  cli.add_argument("--output", type=Path, default=None)
  cli.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = cli.parse_args()
  torch.manual_seed(args.seed)
  opts = RobustOptions(heading=not args.legacy)
  results = {}
  for cond in args.conditions:
    if cond in ("ball", "obstacle") and not opts.clutter:
      continue
    results[cond] = run_condition(args, cond, opts)
    print(f"\n== {cond} ==")
    print(f"{'scenario':<11}| {'n':>5} | {'success':>7} | {'fell':>5} | {'TTS med/P90':>11} | {'<=1s':>5} | "
          f"{'ready':>5} | {'TTR med/P90':>11} | {'peak W':>7} | {'peak N':>7}")
    for name, r in results[cond].items():
      def mp(q):
        return "-" if q["median"] is None else f"{q['median']:.2f}/{q['p90']:.2f}"
      print(f"{name:<11}| {r['n']:5d} | {100 * r['success']:6.1f}% | {100 * r['fell_frac']:4.0f}% | "
            f"{mp(r['tts_s']):>11} | {100 * r['within_1s']:4.0f}% | {100 * r['ready_frac']:4.0f}% | "
            f"{mp(r['ttr_s']):>11} | {r['peak_power_w']['median'] or 0:7.0f} | "
            f"{r['peak_head_trunk_force_n']['median'] or 0:7.0f}")
  output = args.output or args.checkpoint.with_name(f"robust_benchmark_{args.checkpoint.stem}.json")
  output.write_text(json.dumps({"checkpoint": str(args.checkpoint), "num_envs": args.num_envs, "seed": args.seed,
                                "legacy": args.legacy, "duration_s": args.duration, "results": results},
                               indent=1), encoding="utf-8")
  print(f"saved: {output}")


if __name__ == "__main__":
  main()
