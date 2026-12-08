"""Record REAL handover states from your own walking / kicking controller (evaluation only).

What it does
  Your controller drives the K1 in simulation (walking, kicking, ...). Random soccer-like shoves
  (push.DisturbanceSampler) knock robots off balance. Whenever the fall detector fires (same rule
  and thresholds as recovery_switch.SwitchConfig, i.e. the moment the recovery policy would take
  over on the real robot), recovery.HandoverRecorder saves the robot's full state at that moment and
  0.1 s earlier. Robots that fell are reset and keep walking. The result is a bank file:

    uv run python -m mjlab_playground.getup.config.k1.record_handover --num-envs 1024 \
        --steps 15000 --out handover_bank.npz

  and is used in training with
    K1_HANDOVER_BANK=handover_bank.npz uv run train Mjlab-Recovery-Robust-Flat-Booster-K1 ...

How to plug in your controller
  Implement a class like StandController below (reset / act) and select it with --controller
  module:Class. act() returns, per robot, ABSOLUTE joint position targets (radians, joint order
  K1_JOINT_ORDER) and the mode index (into mode_names: what the robot is doing now). If your
  controller runs with other PD gains than the recovery policy, give them with --kp / --kd scale
  factors or edit GAINS below: the walking motion (and therefore the handover states) depends on them.

  The default StandController only holds the standing pose (so the script runs out of the box);
  it records "stand" states, which are useful only as a smoke test.
"""

from __future__ import annotations

import argparse
import dataclasses
import importlib
import math

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.termination_manager import TerminationTermCfg

from mjlab_playground.getup.config.k1.env_cfgs import _TORSO_HEIGHT, booster_k1_getup_env_cfg
from mjlab_playground.getup.config.k1.push import DEFAULT_TYPE_WEIGHTS, DisturbanceSampler, robot_state
from mjlab_playground.getup.config.k1.recovery import HandoverRecorder


class StandController:
  """Example controller: holds the standing pose. Replace with yours (same two methods).

  Your controller gets the raw mjlab env, so it can read everything it needs, e.g.
    robot = env.scene["robot"]
    robot.data.joint_pos, robot.data.joint_vel          (num_envs, 22), order K1_JOINT_ORDER
    robot.data.projected_gravity_b, robot.data.root_link_ang_vel_b   IMU-like signals
  and keep its own state (gait phase, last action, commands) per robot.
  """

  mode_names = ("stand",)

  def __init__(self, env: ManagerBasedRlEnv):
    self.robot = env.scene["robot"]

  def reset(self, env_ids: torch.Tensor) -> None:
    """Robots env_ids were reset to the standing pose: reset their gait phase, filters, ..."""
    del env_ids

  def act(self, env: ManagerBasedRlEnv) -> tuple[torch.Tensor, torch.Tensor]:
    """-> (joint targets (num_envs, 22) absolute rad, mode index (num_envs,) long)."""
    targets = self.robot.data.default_joint_pos.clone()
    modes = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    return targets, modes


def _load_controller(spec: str, env):
  if ":" not in spec:
    return StandController(env)
  module, name = spec.split(":")
  return getattr(importlib.import_module(module), name)(env)


def main() -> None:
  cli = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  cli.add_argument("--controller", default="", help="module:Class of your controller (default: stand)")
  cli.add_argument("--num-envs", type=int, default=1024)
  cli.add_argument("--steps", type=int, default=15000, help="control steps (50 Hz)")
  cli.add_argument("--push-rate-hz", type=float, default=0.5, help="shoves per robot per second")
  cli.add_argument("--push-size", type=float, nargs=2, default=(0.3, 1.5), help="m/s equivalent")
  cli.add_argument("--kp", type=float, default=1.0, help="scale of the PD stiffness (your controller's gains)")
  cli.add_argument("--kd", type=float, default=1.0, help="scale of the PD damping")
  cli.add_argument("--reset-after-fall-s", type=float, default=1.0)
  cli.add_argument("--out", default="handover_bank.npz")
  cli.add_argument("--seed", type=int, default=0)
  cli.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
  args = cli.parse_args()
  torch.manual_seed(args.seed)

  # Standing starts only, no settle window, no curriculum / terminations except a long timeout.
  cfg = booster_k1_getup_env_cfg(play=False)
  cfg.seed = args.seed
  cfg.scene.num_envs = args.num_envs
  cfg.events["reset_fallen_or_standing"].params["fall_probability"] = 0.0
  cfg.curriculum = {}
  cfg.episode_length_s = 3600.0
  cfg.terminations = {"time_out": TerminationTermCfg(func=envs_mdp.time_out, time_out=True)}
  cfg.actions["joint_pos"].settle_steps = 0
  if args.kp != 1.0 or args.kd != 1.0:
    art = cfg.scene.entities["robot"].articulation
    art.actuators = tuple(dataclasses.replace(a, stiffness=a.stiffness * args.kp, damping=a.damping * args.kd)
                          for a in art.actuators)

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device)
  env.reset()
  robot = env.scene["robot"]
  ctrl = _load_controller(args.controller, env)
  rec = HandoverRecorder(env, mode_names=ctrl.mode_names)
  sampler = DisturbanceSampler(env, robot, tuple(DEFAULT_TYPE_WEIGHTS), DEFAULT_TYPE_WEIGHTS)
  n, dev, dt = env.num_envs, env.device, env.step_dt
  remaining = torch.zeros(n, dtype=torch.long, device=dev)
  body = torch.zeros(n, dtype=torch.long, device=dev)
  local = torch.zeros(n, 3, device=dev)
  force = torch.zeros(n, 3, device=dev)
  fallen_for = torch.zeros(n, dtype=torch.long, device=dev)
  calm_for = torch.zeros(n, dtype=torch.long, device=dev)
  total = 0
  ctrl.reset(torch.arange(n, device=dev))
  with torch.no_grad():
    for step in range(args.steps):
      targets, modes = ctrl.act(env)
      # action term: joint target = measured pos + action - encoder bias
      action = targets - robot.data.joint_pos + robot.data.encoder_bias
      env.step(action)

      # shoves
      start = (remaining == 0) & (torch.rand(n, device=dev) < args.push_rate_hz * dt)
      if bool(start.any()):
        ids = start.nonzero().squeeze(-1)
        lo, hi = args.push_size
        d = sampler.sample(ids, torch.rand(len(ids), device=dev) * (hi - lo) + lo)
        body[ids], local[ids], force[ids], remaining[ids] = d["body"], d["local"], d["force"], d["steps"]
      a = (remaining > 0).nonzero().squeeze(-1)
      f, t = sampler.wrench(a, body[a], local[a], force[a])
      robot.write_external_wrench_to_sim(f, t)
      remaining = (remaining - 1).clamp(min=0)

      total += rec.step(modes)

      # robots that lie for a while: reset to standing, controller restarts
      standing, fallen, calm = robot_state(robot, _TORSO_HEIGHT)
      # caught itself without falling and calm for 1 s: may trigger (and be recorded) again
      calm_for = torch.where(calm, calm_for + 1, torch.zeros_like(calm_for))
      rearm = calm_for == int(round(1.0 / dt))
      if bool(rearm.any()):
        rec.reset_env(rearm.nonzero().squeeze(-1))
      fallen_for = torch.where(fallen, fallen_for + 1, torch.zeros_like(fallen_for))
      done = fallen_for >= int(math.ceil(args.reset_after_fall_s / dt))
      if bool(done.any()):
        ids = done.nonzero().squeeze(-1)
        env.reset(env_ids=ids)
        remaining[ids] = 0
        fallen_for[ids] = 0
        calm_for[ids] = 0
        rec.reset_env(ids)
        ctrl.reset(ids)
      if step % 500 == 0:
        print(f"step {step}/{args.steps}: {total} handovers recorded")
  saved = rec.save(args.out)
  print(f"saved {saved} states ({total} handovers x 2: at trigger and 0.1 s before) -> {args.out}")
  env.close()


if __name__ == "__main__":
  main()
