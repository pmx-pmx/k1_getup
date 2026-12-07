"""Push test for a trained K1 policy (evaluation only, no training).

Every robot starts standing (no drop), the policy runs from t = 0, and at --push-time each robot
gets ONE disturbance drawn exactly as in push training (push.DISTURBANCES, soccer-like):

  foot  trip / sweep on one foot near the ground (impulse x 0.5)
  leg   bump on a thigh or shank
  body  shove / collision on the trunk, chest to hip, front / back / sides
  arm   hit on an upper arm or forearm
  head  hit on the head

Contact point random on the body, horizontal direction random (relative to the robot heading:
0 deg = pushes it forward, 90 deg = to its left), up/down angle and duration random within each
type's range. Types and push sizes are balanced over the robots (each robot: one type, one size).

Push size is an "equivalent velocity change" in m/s: impulse = robot mass x size x type scale,
force = impulse / duration (capped at --max-force by stretching the duration). K1 ~19.7 kg:
size 1.0 on the body = 19.7 N*s, e.g. 197 N for 0.1 s.

--push-type velocity reproduces the first test (instant velocity change of the whole robot);
use it with --elevation-deg 0 to compare with those results.

Reported per push size (all types together), fall rates per type and per direction, and
per-type recovery / getup times:
  - fell:            trunk height < 0.30 m or tilt > 60 deg
  - no fall:         recovery time FROM THE PUSH until upright at standing height and calm
                     (|omega| < 1 rad/s, |v_xy| < 0.3 m/s) for 0.2 s.  Target: median <= 1 s, P90 <= 2 s
  - fell:            getup time FROM FALL DETECTION until upright at standing height again.
                     Target: median <= 1 s, P90 <= 2.5 s

The power limit is removed and nothing resets during the test, so each robot gives exactly one
push trial. Deterministic policy (actor mean), no observation noise; startup randomization
(friction, COM offset, encoder bias) and command delay stay as in training.

Usage (repo root):
  uv run python -m mjlab_playground.getup.config.k1.push_test \
      --checkpoint logs/rsl_rl/k1_getup/<run>/model_2999.pt --num-envs 4096 --seed 0
Options: --types foot leg body arm head   --push-sizes 0.25 0.5 0.75 1.0 1.25 1.5 2.0
         --elevation-deg <+- range for all types; default: per type>   --push-duration <fixed s>
         --direction-deg <fixed direction>   --max-force 400   --push-time 1.0   --duration 6.0
         --push-type force|velocity   --output push_test.json
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from mjlab_playground.getup.config.k1.env_cfgs import (
  _TORSO_HEIGHT,
  booster_k1_getup_env_cfg,
)
from mjlab_playground.getup.config.k1.push import (
  CALM_HOLD_S,
  CALM_OMEGA,
  CALM_SPEED,
  DISTURBANCES,
  FALL_HEIGHT,
  MAX_FORCE_N,
  DisturbanceSampler,
  robot_state,
)
from mjlab_playground.getup.config.k1.rl_cfg import booster_k1_getup_ppo_runner_cfg

SECTORS = ("front", "left", "back", "right")  # direction the robot is pushed toward


def quantiles(values: list[float]) -> dict:
  if not values:
    return {"n": 0, "median": None, "p90": None}
  t = torch.tensor(values)
  return {
    "n": len(values),
    "median": round(float(t.median()), 3),
    "p90": round(float(torch.quantile(t, 0.9)), 3),
  }


def main() -> None:
  cli = argparse.ArgumentParser(
    description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
  )
  cli.add_argument("--checkpoint", type=Path, required=True)
  cli.add_argument("--num-envs", type=int, default=4096)
  cli.add_argument("--push-type", choices=("force", "velocity"), default="force")
  cli.add_argument(
    "--types", nargs="+", choices=tuple(DISTURBANCES), default=list(DISTURBANCES)
  )
  cli.add_argument(
    "--push-sizes",
    type=float,
    nargs="+",
    default=[0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0],
    help="equivalent velocity change in m/s (impulse = robot mass x size x type scale)",
  )
  cli.add_argument(
    "--elevation-deg",
    type=float,
    default=None,
    help="up/down angle within +- this for all types; default: each type's own range",
  )
  cli.add_argument(
    "--push-duration",
    type=float,
    default=None,
    help="fixed duration (s); default: per type",
  )
  cli.add_argument(
    "--direction-deg",
    type=float,
    default=None,
    help="fixed horizontal direction relative to the robot heading; default random",
  )
  cli.add_argument("--max-force", type=float, default=MAX_FORCE_N)
  cli.add_argument(
    "--push-time", type=float, default=1.0, help="s after start (robot standing)"
  )
  cli.add_argument(
    "--duration", type=float, default=6.0, help="s observed after the push starts"
  )
  cli.add_argument("--seed", type=int, default=0)
  cli.add_argument("--output", type=Path, default=None)
  cli.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = cli.parse_args()
  types = list(args.types) if args.push_type == "force" else ["whole_body"]

  torch.manual_seed(args.seed)
  env_cfg = booster_k1_getup_env_cfg(play=True)
  env_cfg.seed = args.seed
  env_cfg.scene.num_envs = args.num_envs
  env_cfg.events["reset_fallen_or_standing"].params["fall_probability"] = (
    0.0  # all standing
  )
  env_cfg.curriculum = {}  # no power limit / weight schedules
  env_cfg.episode_length_s = (
    args.push_time + args.duration + 2.0
  )  # never times out in the test
  env_cfg.terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True)
  }

  agent_cfg = booster_k1_getup_ppo_runner_cfg()
  env = RslRlVecEnvWrapper(
    ManagerBasedRlEnv(cfg=env_cfg, device=args.device),
    clip_actions=agent_cfg.clip_actions,
  )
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
    dt = raw.step_dt
    n = args.num_envs
    dev = raw.device
    ar = torch.arange(n, device=dev)
    sampler = DisturbanceSampler(
      raw,
      robot,
      list(DISTURBANCES) if args.push_type == "velocity" else types,
      max_force_n=args.max_force,
    )
    mass = sampler.mass

    # --- who gets what (sizes and types balanced, everything else random) ---
    sizes = torch.tensor(args.push_sizes, device=dev)
    level = ar % len(args.push_sizes)
    type_idx = (ar // len(args.push_sizes)) % len(types)
    if args.direction_deg is None:
      rel_az = (torch.rand(n, device=dev) * 2 - 1) * math.pi
    else:
      rel_az = torch.full(
        (n,), math.radians((args.direction_deg + 180.0) % 360.0 - 180.0), device=dev
      )

    push_step = int(round(args.push_time / dt))
    total_steps = push_step + int(round(args.duration / dt))
    hold_steps = int(round(CALM_HOLD_S / dt))
    d = None  # the drawn disturbances, at the push start
    remaining = torch.zeros(n, dtype=torch.long, device=dev)

    fell_before_push = torch.zeros(n, dtype=torch.bool, device=dev)
    fall_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    getup_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    calm_run = torch.zeros(n, dtype=torch.long, device=dev)
    recover_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    peak_tilt = torch.zeros(n, device=dev)

    env.reset()
    obs = env.get_observations()
    standing, _, _ = robot_state(robot, _TORSO_HEIGHT)
    with torch.no_grad():
      for step in range(total_steps):
        if step == push_step:
          d = sampler.sample(
            ar,
            sizes[level],
            type_idx=None if args.push_type == "velocity" else type_idx,
            rel_az=rel_az,
            elevation_deg=args.elevation_deg,
            duration_s=args.push_duration,
          )
          if args.push_type == "velocity":
            vel = robot.data.root_link_vel_w.clone()
            vel[:, 0:3] += sizes[level][:, None] * d["direction"]
            robot.write_root_link_velocity_to_sim(vel)
          else:
            remaining = d["steps"].clone()
        if args.push_type == "force" and d is not None and (step >= push_step):
          active = remaining > 0
          if bool(active.any()) or step < push_step + int(d["steps"].max()) + 1:
            a = active.nonzero().squeeze(-1)
            forces, torques = sampler.wrench(
              a, d["body"][a], d["local"][a], d["force"][a]
            )
            robot.write_external_wrench_to_sim(forces, torques)
            remaining = (remaining - 1).clamp(min=0)
        obs, _, _, _ = env.step(policy(obs))

        upright = -robot.data.projected_gravity_b[:, 2]
        standing, fallen, calm = robot_state(robot, _TORSO_HEIGHT)
        if step < push_step:
          fell_before_push |= fallen
          continue
        peak_tilt = torch.maximum(
          peak_tilt, torch.rad2deg(torch.acos(upright.clamp(-1, 1)))
        )
        new_fall = fallen & (fall_step < 0)
        fall_step[new_fall] = step
        has_fallen = fall_step >= 0
        new_getup = has_fallen & standing & (getup_step < 0) & (step > fall_step)
        getup_step[new_getup] = step
        calm = calm & (remaining == 0)  # not calm while still being pushed
        calm_run = torch.where(
          calm & ~has_fallen, calm_run + 1, torch.zeros_like(calm_run)
        )
        new_recover = (calm_run >= hold_steps) & (recover_step < 0) & ~has_fallen
        recover_step[new_recover] = step - hold_steps + 1
      upright_end = standing.clone()

    # --- per-robot outcomes ---
    if d is None:
      raise RuntimeError("No disturbance was applied; check the push time and duration")
    valid = ~fell_before_push
    fell_all = fall_step >= 0
    neg = torch.full_like(peak_tilt, -1.0)
    rec_time = torch.where(recover_step >= 0, (recover_step - push_step + 1) * dt, neg)
    get_time = torch.where(getup_step >= 0, (getup_step - fall_step) * dt, neg)
    rel_deg = torch.rad2deg(rel_az)
    sector = torch.zeros(
      n, dtype=torch.long, device=dev
    )  # 0 front, 1 left, 2 back, 3 right
    sector[(rel_deg > 45) & (rel_deg <= 135)] = 1
    sector[(rel_deg > 135) | (rel_deg <= -135)] = 2
    sector[(rel_deg > -135) & (rel_deg < -45)] = 3
    force_n = d["force"].norm(dim=-1)
    push_s = (
      d["steps"].float() * dt
      if args.push_type == "force"
      else torch.zeros(n, device=dev)
    )

    def summarize(sel: torch.Tensor) -> dict | None:
      sel = sel & valid
      m = int(sel.sum())
      if m == 0:
        return None
      fell = sel & fell_all
      stay = sel & ~fell_all
      rec_t = rec_time[stay & (rec_time >= 0)].tolist()
      get_t = get_time[fell & (get_time >= 0)].tolist()
      n_fell, n_stay = int(fell.sum()), int(stay.sum())
      return {
        "n": m,
        "fell_frac": n_fell / m,
        "no_fall_recovered_frac": (len(rec_t) / n_stay) if n_stay else None,
        "recovery_time_s": quantiles(rec_t),
        "fell_got_up_frac": (len(get_t) / n_fell) if n_fell else None,
        "getup_time_from_fall_s": quantiles(get_t),
        "fell_got_up_within_1s_frac": (sum(t <= 1.0 for t in get_t) / n_fell)
        if n_fell
        else None,
        "fell_got_up_within_2_5s_frac": (sum(t <= 2.5 for t in get_t) / n_fell)
        if n_fell
        else None,
        "upright_at_end_frac": float(upright_end[sel].float().mean()),
        "peak_tilt_deg_median": round(float(peak_tilt[sel].median()), 1),
        "force_N_median": round(float(force_n[sel].median()), 1)
        if args.push_type == "force"
        else None,
      }

    def by_size(extra: torch.Tensor) -> list[dict]:
      rows = []
      for i, size in enumerate(args.push_sizes):
        row = summarize(extra & (level == i))
        if row is not None:
          rows.append({"push_mps": size, "impulse_Ns": round(mass * size, 2), **row})
      return rows

    everyone = torch.ones(n, dtype=torch.bool, device=dev)
    results = by_size(everyone)
    by_type = {t: by_size(type_idx == k) for k, t in enumerate(types)}
    by_direction = {name: by_size(sector == k) for k, name in enumerate(SECTORS)}
    type_overall = {t: summarize(type_idx == k) for k, t in enumerate(types)}

    # --- console report ---
    def pct(x):
      return "    -" if x is None else f"{100 * x:5.1f}%"

    def mp(q):
      return "      -" if q["median"] is None else f"{q['median']:.2f}/{q['p90']:.2f}"

    print(f"\ncheckpoint: {args.checkpoint}")
    if args.push_type == "force":
      print(
        f"robots: {n}, disturbance at {args.push_time:.2f} s, robot mass {mass:.1f} kg, types: {', '.join(types)}, "
        f"force cap {args.max_force:.0f} N"
      )
    else:
      print(
        f"robots: {n}, instant whole-body velocity change at {args.push_time:.2f} s"
      )
    print(
      f"direction: {'random' if args.direction_deg is None else f'{args.direction_deg:.0f} deg'} horizontal, "
      f"tilt: {'per type' if args.elevation_deg is None else f'+/-{args.elevation_deg:.0f} deg'}; "
      f"observed {args.duration:.1f} s after the push"
    )
    if fell_before_push.any():
      print(
        f"note: {int(fell_before_push.sum())} robots fell before the push and are excluded"
      )

    header = (
      f"{'push m/s':>8} | {'N*s':>5} | {'n':>4} | {'fell':>6} | {'no-fall recovered':>17} | "
      f"{'rec med/P90 s':>13} | {'fell: got up':>12} | {'getup med/P90 s':>15} | {'<=1s':>5} | "
      f"{'<=2.5s':>6} | {'upright end':>11}"
    )
    print("\n[all types]\n" + header + "\n" + "-" * len(header))
    for row in results:
      print(
        f"{row['push_mps']:8.2f} | {row['impulse_Ns']:5.1f} | {row['n']:4d} | "
        f"{pct(row['fell_frac']):>6} | {pct(row['no_fall_recovered_frac']):>17} | "
        f"{mp(row['recovery_time_s']):>13} | {pct(row['fell_got_up_frac']):>12} | "
        f"{mp(row['getup_time_from_fall_s']):>15} | {pct(row['fell_got_up_within_1s_frac']):>5} | "
        f"{pct(row['fell_got_up_within_2_5s_frac']):>6} | {pct(row['upright_at_end_frac']):>11}"
      )

    def fall_matrix(title: str, groups: dict[str, list[dict]]) -> None:
      cols = "".join(f"{s:>8.2f}" for s in args.push_sizes)
      line = f"{title:<10}|{cols}"
      print(
        "\n[fall rate by "
        + title
        + ", columns = push m/s]\n"
        + line
        + "\n"
        + "-" * len(line)
      )
      for name, rows in groups.items():
        cell = {r["push_mps"]: r["fell_frac"] for r in rows}
        print(
          f"{name:<10}|" + "".join(f"{pct(cell.get(s)):>8}" for s in args.push_sizes)
        )

    if args.push_type == "force":
      fall_matrix("type", by_type)
    fall_matrix("direction", by_direction)

    if args.push_type == "force":
      head = (
        f"{'type':<10}| {'n':>4} | {'fell':>6} | {'rec med/P90 s':>13} | {'got up':>6} | "
        f"{'getup med/P90 s':>15} | {'<=1s':>5} | {'force N med':>11}"
      )
      print("\n[per type, all push sizes together]\n" + head + "\n" + "-" * len(head))
      for t, row in type_overall.items():
        if row is None:
          continue
        print(
          f"{t:<10}| {row['n']:4d} | {pct(row['fell_frac']):>6} | {mp(row['recovery_time_s']):>13} | "
          f"{pct(row['fell_got_up_frac']):>6} | {mp(row['getup_time_from_fall_s']):>15} | "
          f"{pct(row['fell_got_up_within_1s_frac']):>5} | {row['force_N_median']:11.0f}"
        )
    print(
      "\nTargets: no fall -> recovery median <= 1 s, P90 <= 2 s; fell -> getup median <= 1 s, P90 <= 2.5 s"
    )
    print("direction = where the robot is pushed TO (front = pushed from behind)")

    cpu = {
      k: v.cpu().tolist()
      for k, v in {
        "level": level,
        "type": type_idx,
        "target": d["target"],
        "local": d["local"],
        "dir": rel_deg,
        "elev": torch.rad2deg(d["elevation"]),
        "force": force_n,
        "push_s": push_s,
        "pre": fell_before_push,
        "fell": fell_all,
        "rec": rec_time,
        "get": get_time,
        "up": upright_end,
        "tilt": peak_tilt,
      }.items()
    }
    trials = [
      {
        "size_mps": args.push_sizes[cpu["level"][i]],
        "type": types[cpu["type"][i]],
        "body": sampler.target_names[cpu["target"][i]]
        if args.push_type == "force"
        else None,
        "point_body_frame_m": [round(v, 3) for v in cpu["local"][i]]
        if args.push_type == "force"
        else None,
        "direction_deg": round(cpu["dir"][i], 1),
        "elevation_deg": round(cpu["elev"][i], 1),
        "force_N": round(cpu["force"][i], 1) if args.push_type == "force" else None,
        "push_s": round(cpu["push_s"][i], 3) if args.push_type == "force" else None,
        "fell_before_push": cpu["pre"][i],
        "fell": cpu["fell"][i],
        "recovery_time_s": round(cpu["rec"][i], 3) if cpu["rec"][i] >= 0 else None,
        "getup_time_s": round(cpu["get"][i], 3) if cpu["get"][i] >= 0 else None,
        "upright_at_end": cpu["up"][i],
        "peak_tilt_deg": round(cpu["tilt"][i], 1),
      }
      for i in range(n)
    ]

    output = args.output or args.checkpoint.with_name(
      f"push_test_{args.checkpoint.stem}.json"
    )
    output.write_text(
      json.dumps(
        {
          "checkpoint": str(args.checkpoint),
          "num_envs": n,
          "seed": args.seed,
          "push_type": args.push_type,
          "types": types,
          "push_time_s": args.push_time,
          "elevation_deg": args.elevation_deg,
          "push_duration_s": args.push_duration,
          "direction_deg": args.direction_deg,
          "max_force_n": args.max_force,
          "duration_s": args.duration,
          "robot_mass_kg": round(mass, 2),
          "excluded_fell_before_push": int(fell_before_push.sum()),
          "definitions": {
            "push_size": "equivalent velocity change, impulse = robot mass x size x type scale",
            "type_scale": {t: DISTURBANCES[t].impulse_scale for t in DISTURBANCES},
            "direction": "horizontal angle relative to robot heading, 0 = pushed forward, 90 = pushed left",
            "fall": f"trunk height < {FALL_HEIGHT} m or tilt > 60 deg",
            "standing": f"tilt < ~13 deg and trunk height >= {_TORSO_HEIGHT - 0.02:.2f} m",
            "recovered": f"standing, |omega| < {CALM_OMEGA} rad/s, |v_xy| < {CALM_SPEED} m/s "
            f"for {CALM_HOLD_S} s, time from push start",
            "getup_time": "from first fall detection to first standing",
          },
          "results": results,
          "by_type": by_type,
          "by_direction": by_direction,
          "type_overall": type_overall,
          "trials": trials,
        },
        indent=1,
      ),
      encoding="utf-8",
    )
    print(f"saved: {output}")
  finally:
    env.close()


if __name__ == "__main__":
  main()
