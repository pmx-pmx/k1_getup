"""Handover test for a trained recovery policy (evaluation only, no training).

Every robot starts from a handover state (= the moment the fall detector hands control to the
recovery policy): walk / run / kick / fall (procedural, handover_kin.py) and, with --bank, states
recorded from your own controller. No pushes, no curriculum. Times are counted from the start:

  no fall: recovery time until standing + calm for 0.2 s   (target median <= 1 s, P90 <= 2 s)
  fell:    getup time from fall detection to standing         (target median <= 1 s, P90 <= 2.5 s)

Usage (repo root):
  uv run python -m mjlab_playground.getup.config.k1.handover_test \
      --checkpoint logs/rsl_rl/k1_getup/<run>/model_4999.pt --num-envs 4096
Options: --types walk run kick fall [bank]   --difficulty 1.0   --bank file.npz ...
         --duration 4.0   --seed 0   --output handover_test.json
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.termination_manager import TerminationTermCfg
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

from mjlab_playground.getup.config.k1.env_cfgs import _TORSO_HEIGHT
from mjlab_playground.getup.config.k1.push import CALM_HOLD_S, robot_state
from mjlab_playground.getup.config.k1.recovery import (
  FIRST_HANDOVER,
  HANDOVER_TYPES,
  START_TYPES,
)
from mjlab_playground.getup.config.k1.recovery_env_cfg import (
  booster_k1_recovery_env_cfg,
)
from mjlab_playground.getup.config.k1.rl_cfg import booster_k1_recovery_ppo_runner_cfg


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
  cli.add_argument(
    "--types",
    nargs="+",
    choices=HANDOVER_TYPES,
    default=["walk", "run", "kick", "fall"],
  )
  cli.add_argument("--difficulty", type=float, default=1.0)
  cli.add_argument(
    "--bank", type=Path, nargs="*", default=[], help="recorded handover states (npz)"
  )
  cli.add_argument(
    "--duration", type=float, default=4.0, help="s observed after the handover"
  )
  cli.add_argument("--seed", type=int, default=0)
  cli.add_argument("--output", type=Path, default=None)
  cli.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = cli.parse_args()

  torch.manual_seed(args.seed)
  env_cfg = booster_k1_recovery_env_cfg(play=True)
  env_cfg.seed = args.seed
  env_cfg.scene.num_envs = args.num_envs
  reset = env_cfg.events["reset_recovery_start"].params
  reset.update(
    start_weights={t: 1.0 for t in args.types},
    difficulty=args.difficulty,
    bank_paths=tuple(str(p) for p in args.bank),
    procedural_per_mode=20000,
    seed=args.seed,
  )
  env_cfg.curriculum = {}
  env_cfg.episode_length_s = args.duration + 2.0  # never times out in the test
  env_cfg.terminations = {
    "time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True)
  }

  agent_cfg = booster_k1_recovery_ppo_runner_cfg()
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
    dt, n, dev = raw.step_dt, args.num_envs, raw.device
    hold = int(round(CALM_HOLD_S / dt))
    fall = torch.full((n,), -1, dtype=torch.long, device=dev)
    getup = torch.full((n,), -1, dtype=torch.long, device=dev)
    recover = torch.full((n,), -1, dtype=torch.long, device=dev)
    calm_run = torch.zeros(n, dtype=torch.long, device=dev)

    env.reset()
    start_type = raw.extras["start_type"].clone()
    obs = env.get_observations()
    standing, _, _ = robot_state(robot, _TORSO_HEIGHT)
    with torch.no_grad():
      for t in range(1, int(round(args.duration / dt)) + 1):
        obs, _, _, _ = env.step(policy(obs))
        standing, fallen, calm = robot_state(robot, _TORSO_HEIGHT)
        recovered = recover >= 0
        new_fall = fallen & (fall < 0) & ~recovered
        fall[new_fall] = t
        has_fallen = fall >= 0
        new_up = has_fallen & standing & (getup < 0) & (t > fall)
        getup[new_up] = t
        calm_run = torch.where(
          calm & ~has_fallen & ~recovered, calm_run + 1, torch.zeros_like(calm_run)
        )
        new_rec = (calm_run >= hold) & ~recovered
        recover[new_rec] = t - hold + 1
      upright_end = standing.clone()

    def summarize(sel: torch.Tensor) -> dict | None:
      m = int(sel.sum())
      if m == 0:
        return None
      fell, stay = sel & (fall >= 0), sel & (fall < 0)
      rec_t = (recover[stay & (recover >= 0)].float() * dt).tolist()
      get_t = ((getup - fall)[fell & (getup >= 0)].float() * dt).tolist()
      n_fell, n_stay = int(fell.sum()), int(stay.sum())
      return {
        "n": m,
        "fell_frac": n_fell / m,
        "no_fall_recovered_frac": len(rec_t) / n_stay if n_stay else None,
        "recovery_time_s": quantiles(rec_t),
        "fell_got_up_frac": len(get_t) / n_fell if n_fell else None,
        "getup_time_from_fall_s": quantiles(get_t),
        "fell_got_up_within_1s_frac": sum(x <= 1.0 for x in get_t) / n_fell
        if n_fell
        else None,
        "fell_got_up_within_2_5s_frac": sum(x <= 2.5 for x in get_t) / n_fell
        if n_fell
        else None,
        "upright_at_end_frac": float(upright_end[sel].float().mean()),
      }

    rows: dict[str, dict | None] = {
      name: summarize(start_type == FIRST_HANDOVER + k)
      for k, name in enumerate(HANDOVER_TYPES)
    }
    rows = {k: v for k, v in rows.items() if v is not None}
    rows["all"] = summarize(start_type >= FIRST_HANDOVER)

    def pct(x):
      return "    -" if x is None else f"{100 * x:5.1f}%"

    def mp(q):
      return "      -" if q["median"] is None else f"{q['median']:.2f}/{q['p90']:.2f}"

    print(
      f"\ncheckpoint: {args.checkpoint}\nrobots: {n}, difficulty {args.difficulty}, "
      f"observed {args.duration:.1f} s after the handover"
    )
    header = (
      f"{'start':<6}| {'n':>5} | {'fell':>6} | {'no-fall recovered':>17} | {'rec med/P90 s':>13} | "
      f"{'fell: got up':>12} | {'getup med/P90 s':>15} | {'<=1s':>5} | {'<=2.5s':>6} | {'upright end':>11}"
    )
    print(header + "\n" + "-" * len(header))
    for name, r in rows.items():
      if r is None:
        continue
      print(
        f"{name:<6}| {r['n']:5d} | {pct(r['fell_frac']):>6} | {pct(r['no_fall_recovered_frac']):>17} | "
        f"{mp(r['recovery_time_s']):>13} | {pct(r['fell_got_up_frac']):>12} | {mp(r['getup_time_from_fall_s']):>15} | "
        f"{pct(r['fell_got_up_within_1s_frac']):>5} | {pct(r['fell_got_up_within_2_5s_frac']):>6} | "
        f"{pct(r['upright_at_end_frac']):>11}"
      )
    print(
      "\nTargets: no fall -> recovery median <= 1 s, P90 <= 2 s; fell -> getup median <= 1 s, P90 <= 2.5 s"
    )
    print(
      f"start types in this run: {sorted({START_TYPES[i] for i in start_type.unique().tolist()})}"
    )

    output = args.output or args.checkpoint.with_name(
      f"handover_test_{args.checkpoint.stem}.json"
    )
    output.write_text(
      json.dumps(
        {
          "checkpoint": str(args.checkpoint),
          "num_envs": n,
          "seed": args.seed,
          "difficulty": args.difficulty,
          "duration_s": args.duration,
          "bank": [str(p) for p in args.bank],
          "results": rows,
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
