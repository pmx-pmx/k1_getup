"""Disturbances for the K1 getup task, modelled on soccer contacts: one policy for balance and getup.

Disturbance types (DISTURBANCES), each an external force held briefly on one body:

  foot  trip / sweep: hits the side, front, back or top of one foot, close to the ground,
        horizontal to slightly upward. Short (0.05-0.15 s). Impulse x 0.5 (a foot pushed
        harder than the ground friction slides out from under the robot).
  leg   bump on the thigh or shank, any horizontal direction, +-30 deg.
  body  shove or collision on the trunk (chest to hip, front / back / sides), from slightly
        above (an opponent falling onto it, -60 deg) to slightly below (+30 deg).
  arm   hit on the upper arm or forearm, -60..+30 deg.
  head  hit on the head, -60..+30 deg.

For every disturbance the contact point is random on the chosen body (box in the body frame,
from the mesh bounds), the horizontal direction is random (360 deg), the up/down angle is
random within the type's range (uniform on the sphere), and the duration is random within the
type's range. Size is an "equivalent velocity change" in m/s: impulse = robot mass x size x
type scale; force = impulse / duration, capped at max_force_n by stretching the duration
(K1 ~19.7 kg: size 1.0 on the body = 19.7 N*s, e.g. 197 N for 0.1 s).

push_robot (step event) pushes each robot at most once per episode and logs, per ended episode
that was pushed (Episode_Metrics/...):
  push_rate                 fraction of ended episodes that got a push
  push_fell                 fell after the push (trunk height < 0.30 m or tilt > 60 deg)
  push_recovered            not fallen and calm again (upright at standing height,
                            |omega| < 1 rad/s, |v_xy| < 0.3 m/s for 0.2 s)
  push_recover_within_1s    ... within 1 s of the push  (target >= 0.5, i.e. median <= 1 s)
  push_recover_within_2s    ... within 2 s of the push  (target >= 0.9, i.e. P90 <= 2 s)
  push_getup_within_1s      fallen ones standing again within 1 s of fall detection (>= 0.5)
  push_getup_within_2_5s    ... within 2.5 s                                     (>= 0.9)
  push_fell_<type>          fall rate per disturbance type (foot / leg / body / arm / head)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply

from mjlab_playground.getup.mdp.rewards import _is_at_desired_height, _is_upright

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.curriculum_manager import CurriculumTermCfg
  from mjlab.managers.event_manager import EventTermCfg

FALL_HEIGHT = 0.30  # m, ~0.55 x standing trunk height
FALL_UPRIGHT = 0.5  # cos(60 deg)
CALM_OMEGA = 1.0  # rad/s
CALM_SPEED = 0.3  # m/s
CALM_HOLD_S = 0.2


@dataclass(frozen=True)
class Target:
  """A body that can be hit, with the box (body frame, m) the contact point is drawn from."""

  body: str
  box_min: tuple[float, float, float]
  box_max: tuple[float, float, float]


@dataclass(frozen=True)
class DisturbanceType:
  targets: tuple[Target, ...]  # one picked uniformly
  elevation_deg: tuple[float, float]  # up/down angle range (+ = upward)
  duration_s: tuple[float, float]
  impulse_scale: float = 1.0


def _mirror(t: Target, name: str) -> Target:
  (x0, y0, z0), (x1, y1, z1) = t.box_min, t.box_max
  return Target(name, (x0, -y1, z0), (x1, -y0, z1))


# Boxes from the K1 mesh / collision geometry bounds (body frames, standing pose ~ zero pose).
_FOOT = Target(
  "left_foot_link", (-0.06, -0.035, -0.03), (0.11, 0.035, 0.02)
)  # sole at z = -0.038
_SHANK = Target(
  "Left_Shank", (-0.03, -0.03, -0.22), (0.035, 0.03, -0.02)
)  # knee -> ankle
_THIGH = Target("Left_Hip_Yaw", (-0.04, -0.04, -0.11), (0.04, 0.04, 0.0))
_UPPER_ARM = Target("Left_Arm_3", (-0.03, 0.01, -0.03), (0.03, 0.12, 0.03))
_FOREARM = Target("left_hand_link", (-0.02, 0.03, -0.02), (0.02, 0.2, 0.03))

DISTURBANCES: dict[str, DisturbanceType] = {
  "foot": DisturbanceType(
    targets=(_FOOT, _mirror(_FOOT, "right_foot_link")),
    elevation_deg=(-10.0, 30.0),
    duration_s=(0.05, 0.15),
    impulse_scale=0.5,
  ),
  "leg": DisturbanceType(
    targets=(
      _SHANK,
      _mirror(_SHANK, "Right_Shank"),
      _THIGH,
      _mirror(_THIGH, "Right_Hip_Yaw"),
    ),
    elevation_deg=(-30.0, 30.0),
    duration_s=(0.05, 0.3),
  ),
  "body": DisturbanceType(
    targets=(
      Target("Trunk", (-0.06, -0.09, -0.08), (0.07, 0.09, 0.22)),
    ),  # hip -> shoulders
    elevation_deg=(-60.0, 30.0),
    duration_s=(0.05, 0.4),
  ),
  "arm": DisturbanceType(
    targets=(
      _UPPER_ARM,
      _mirror(_UPPER_ARM, "Right_Arm_3"),
      _FOREARM,
      _mirror(_FOREARM, "right_hand_link"),
    ),
    elevation_deg=(-60.0, 30.0),
    duration_s=(0.05, 0.3),
  ),
  "head": DisturbanceType(
    targets=(Target("Head_2", (-0.05, -0.06, 0.0), (0.05, 0.06, 0.14)),),
    elevation_deg=(-60.0, 30.0),
    duration_s=(0.05, 0.3),
  ),
}
DEFAULT_TYPE_WEIGHTS: dict[str, float] = {
  "foot": 0.3,
  "leg": 0.2,
  "body": 0.3,
  "arm": 0.1,
  "head": 0.1,
}
MAX_FORCE_N = 400.0


def yaw_of(quat_wxyz: torch.Tensor) -> torch.Tensor:
  w, x, y, z = quat_wxyz.unbind(-1)
  return torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def robot_state(
  robot, desired_height: float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """(standing, fallen, calm) booleans, shared by training statistics and push_test.py."""
  upright = -robot.data.projected_gravity_b[:, 2]
  standing = (
    _is_upright(robot, 0.05) * _is_at_desired_height(robot, desired_height, 0.02)
  ).bool()
  fallen = (robot.data.root_link_pos_w[:, 2] < FALL_HEIGHT) | (upright < FALL_UPRIGHT)
  calm = (
    standing
    & (robot.data.root_link_ang_vel_b.norm(dim=-1) < CALM_OMEGA)
    & (robot.data.root_link_lin_vel_w[:, :2].norm(dim=-1) < CALM_SPEED)
  )
  return standing, fallen, calm


def robot_mass(env: ManagerBasedRlEnv, robot) -> float:
  return float(env.sim.mj_model.body_mass[robot.indexing.body_ids.cpu().numpy()].sum())


class DisturbanceSampler:
  """Draws disturbances (body, contact point, force, duration) on the GPU; shared by training
  (push_robot) and evaluation (push_test.py) so both see the same distribution."""

  def __init__(
    self, env: ManagerBasedRlEnv, robot, types, weights=None, max_force_n=MAX_FORCE_N
  ):
    self.robot, self.dev, self.dt = robot, env.device, env.step_dt
    self.mass = robot_mass(env, robot)
    self.max_force_n = float(max_force_n)
    self.types = list(types)
    weights = weights or DEFAULT_TYPE_WEIGHTS
    self.weights = torch.tensor(
      [float(weights[t]) for t in self.types], device=self.dev
    )
    bodies, lo, hi, start, count, el, dur, scale = [], [], [], [], [], [], [], []
    for t in self.types:
      spec = DISTURBANCES[t]
      start.append(len(bodies))
      count.append(len(spec.targets))
      for target in spec.targets:
        bodies.append(robot.find_bodies([target.body], preserve_order=True)[0][0])
        lo.append(target.box_min)
        hi.append(target.box_max)
      el.append([math.radians(a) for a in spec.elevation_deg])
      dur.append(list(spec.duration_s))
      scale.append(spec.impulse_scale)
    self.target_names = [tg.body for t in self.types for tg in DISTURBANCES[t].targets]
    self.target_body = torch.tensor(bodies, dtype=torch.long, device=self.dev)
    self.target_lo = torch.tensor(lo, dtype=torch.float32, device=self.dev)
    self.target_hi = torch.tensor(hi, dtype=torch.float32, device=self.dev)
    self.type_start = torch.tensor(start, dtype=torch.long, device=self.dev)
    self.type_count = torch.tensor(count, dtype=torch.long, device=self.dev)
    self.type_el = torch.tensor(el, dtype=torch.float32, device=self.dev)
    self.type_dur = torch.tensor(dur, dtype=torch.float32, device=self.dev)
    self.type_scale = torch.tensor(scale, dtype=torch.float32, device=self.dev)

  def sample(
    self, ids, size, type_idx=None, rel_az=None, elevation_deg=None, duration_s=None
  ) -> dict:
    """ids: env indices (k,); size: (k,) m/s. Optional overrides: type_idx (k,), rel_az (k,)
    rad relative to robot heading, elevation_deg (+- range for all types), duration_s (fixed)."""
    k, dev = len(ids), self.dev
    if type_idx is None:
      type_idx = torch.multinomial(self.weights, k, replacement=True)
    pick = (torch.rand(k, device=dev) * self.type_count[type_idx]).long()
    target = self.type_start[type_idx] + torch.minimum(
      pick, self.type_count[type_idx] - 1
    )
    local = self.target_lo[target] + torch.rand(k, 3, device=dev) * (
      self.target_hi[target] - self.target_lo[target]
    )
    if rel_az is None:
      rel_az = (torch.rand(k, device=dev) * 2 - 1) * math.pi
    if elevation_deg is None:
      el_lo, el_hi = self.type_el[type_idx, 0], self.type_el[type_idx, 1]
    else:
      el_lo = torch.full((k,), -math.radians(elevation_deg), device=dev)
      el_hi = -el_lo
    # uniform on the sphere between el_lo and el_hi
    s = torch.sin(el_lo) + torch.rand(k, device=dev) * (
      torch.sin(el_hi) - torch.sin(el_lo)
    )
    el = torch.asin(s.clamp(-1, 1))
    az = yaw_of(self.robot.data.root_link_quat_w[ids]) + rel_az
    direction = torch.stack(
      [torch.cos(el) * torch.cos(az), torch.cos(el) * torch.sin(az), torch.sin(el)],
      dim=-1,
    )
    impulse = self.mass * size * self.type_scale[type_idx]
    if duration_s is None:
      d = self.type_dur[type_idx, 0] + torch.rand(k, device=dev) * (
        self.type_dur[type_idx, 1] - self.type_dur[type_idx, 0]
      )
    else:
      d = torch.full((k,), float(duration_s), device=dev)
    steps = torch.round(d / self.dt).long().clamp(min=1)
    steps = torch.maximum(
      steps, torch.ceil(impulse / (self.max_force_n * self.dt)).long()
    )  # force cap
    force = (impulse / (steps.float() * self.dt))[:, None] * direction
    return {
      "type": type_idx,
      "target": target,
      "body": self.target_body[target],
      "local": local,
      "rel_az": rel_az,
      "elevation": el,
      "direction": direction,
      "impulse": impulse,
      "steps": steps,
      "force": force,
    }

  def wrench(self, ids, body, local, force) -> tuple[torch.Tensor, torch.Tensor]:
    """Full (num_envs, num_bodies, 3) force/torque arrays with the given forces at the given
    points. MuJoCo applies xfrc_applied at the body COM, so the off-COM point adds a torque."""
    robot = self.robot
    n, nb = robot.data.body_com_pos_w.shape[:2]
    forces = torch.zeros(n, nb, 3, device=self.dev)
    torques = torch.zeros(n, nb, 3, device=self.dev)
    if len(ids) > 0:
      com = robot.data.body_com_pos_w[ids, body]
      point = robot.data.body_link_pos_w[ids, body] + quat_apply(
        robot.data.body_link_quat_w[ids, body], local
      )
      forces[ids, body] = force
      torques[ids, body] = torch.cross(point - com, force, dim=-1)
    return forces, torques

  def point_w(self, i: int, body: int, local: torch.Tensor) -> torch.Tensor:
    robot = self.robot
    return robot.data.body_link_pos_w[i, body] + quat_apply(
      robot.data.body_link_quat_w[i, body], local
    )


class push_robot:
  """Step event: at most one disturbance per episode, plus statistics (see module docstring).

  Params (push_probability and size_range are changed by the curriculum):
    push_probability  chance that an episode gets a push
    size_range        (min, max) equivalent velocity change, m/s
    types             disturbance types (keys of DISTURBANCES)
    type_weights      relative frequency per type
    max_force_n       force cap, N (longer push instead of a larger force)
    earliest_s        (min, max): the push comes at the first moment after a random time in
                      this range at which the robot has been standing for `stable_s`
    stable_s          required standing time before a push, s
    min_time_left_s   no push later than episode end minus this, s (time to recover / get up)
    push_type         "force" (DISTURBANCES) or "velocity" (instant whole-body velocity change)
    desired_height    standing trunk height, m
    allowed_start_types  optional: push only episodes whose env.extras["start_type"] is one of
                      these (recovery task: "drop", "stand"); None = every episode
  """

  _KEYS = (
    "push_rate",
    "push_fell",
    "push_recovered",
    "push_recover_within_1s",
    "push_recover_within_2s",
    "push_getup_within_1s",
    "push_getup_within_2_5s",
  )

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    self._cfg = cfg
    self._env = env
    asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
    self._robot = env.scene[asset_cfg.name]
    self._n, self._dev, self._dt = env.num_envs, env.device, env.step_dt
    p = cfg.params
    self._sampler = DisturbanceSampler(
      env, self._robot, p["types"], p["type_weights"], p["max_force_n"]
    )

    n, dev = self._n, self._dev
    self._will_push = torch.zeros(n, dtype=torch.bool, device=dev)
    self._earliest = torch.zeros(n, dtype=torch.long, device=dev)
    self._stand_run = torch.zeros(n, dtype=torch.long, device=dev)
    self._push_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    self._type = torch.zeros(n, dtype=torch.long, device=dev)
    self._remaining = torch.zeros(n, dtype=torch.long, device=dev)
    self._body = torch.zeros(n, dtype=torch.long, device=dev)
    self._local = torch.zeros(n, 3, device=dev)
    self._force = torch.zeros(n, 3, device=dev)
    self._fall_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    self._getup_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    self._calm_run = torch.zeros(n, dtype=torch.long, device=dev)
    self._recover_step = torch.full((n,), -1, dtype=torch.long, device=dev)
    self._wrench_on = False
    keys = list(self._KEYS) + [f"push_fell_{t}" for t in self._sampler.types]
    # Always log every key (latest value) so the logger never sees missing keys.
    self._last = {f"Episode_Metrics/{k}": torch.tensor(0.0, device=dev) for k in keys}

  # --- episode bookkeeping ---

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    if env_ids is None or isinstance(env_ids, slice):
      ids = torch.arange(self._n, device=self._dev)[
        slice(None) if env_ids is None else env_ids
      ]
    else:
      ids = env_ids.long()
    if len(ids) == 0:
      return
    log = (getattr(self._env, "extras", None) or {}).get("log")
    if log is not None:
      self._log_ended(ids, log)

    if bool((self._remaining[ids] > 0).any()):
      zero = torch.zeros(len(ids), self._robot.num_bodies, 3, device=self._dev)
      self._robot.write_external_wrench_to_sim(zero, zero, env_ids=ids)

    p = self._cfg.params
    k = len(ids)
    self._will_push[ids] = torch.rand(k, device=self._dev) < float(
      p["push_probability"]
    )
    allowed = p.get("allowed_start_types")
    start = (getattr(self._env, "extras", None) or {}).get("start_type")
    if (
      allowed is not None and start is not None
    ):  # extras already hold the NEW episode's type
      from mjlab_playground.getup.config.k1.recovery import START_TYPES

      ok = torch.tensor([START_TYPES.index(t) for t in allowed], device=self._dev)
      self._will_push[ids] &= torch.isin(start[ids], ok)
    lo, hi = p["earliest_s"]
    self._earliest[ids] = (
      (torch.rand(k, device=self._dev) * (hi - lo) + lo) / self._dt
    ).long()
    self._stand_run[ids] = 0
    self._push_step[ids] = -1
    self._remaining[ids] = 0
    self._fall_step[ids] = -1
    self._getup_step[ids] = -1
    self._calm_run[ids] = 0
    self._recover_step[ids] = -1

  def _log_ended(self, ids: torch.Tensor, log: dict) -> None:
    dt = self._dt
    pushed = self._push_step[ids] >= 0
    self._last["Episode_Metrics/push_rate"] = pushed.float().mean()
    if bool(pushed.any()):
      ps = self._push_step[ids][pushed]
      fs = self._fall_step[ids][pushed]
      gs = self._getup_step[ids][pushed]
      rs = self._recover_step[ids][pushed]
      ty = self._type[ids][pushed]
      fell = fs >= 0
      self._last["Episode_Metrics/push_fell"] = fell.float().mean()
      for t, name in enumerate(self._sampler.types):
        sel = ty == t
        if bool(sel.any()):
          self._last[f"Episode_Metrics/push_fell_{name}"] = fell[sel].float().mean()
      stay = ~fell
      if bool(stay.any()):
        ok = rs[stay] >= 0
        t = (rs[stay] - ps[stay]).float() * dt
        self._last["Episode_Metrics/push_recovered"] = ok.float().mean()
        self._last["Episode_Metrics/push_recover_within_1s"] = (
          (ok & (t <= 1.0)).float().mean()
        )
        self._last["Episode_Metrics/push_recover_within_2s"] = (
          (ok & (t <= 2.0)).float().mean()
        )
      if bool(fell.any()):
        ok = gs[fell] >= 0
        t = (gs[fell] - fs[fell]).float() * dt
        self._last["Episode_Metrics/push_getup_within_1s"] = (
          (ok & (t <= 1.0)).float().mean()
        )
        self._last["Episode_Metrics/push_getup_within_2_5s"] = (
          (ok & (t <= 2.5)).float().mean()
        )
    log.update(self._last)

  # --- every env step ---

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    push_probability: float,
    size_range: tuple[float, float],
    types: tuple[str, ...],
    type_weights: dict[str, float],
    max_force_n: float,
    earliest_s: tuple[float, float],
    stable_s: float,
    min_time_left_s: float,
    push_type: str,
    desired_height: float,
    asset_cfg: SceneEntityCfg | None = None,
    allowed_start_types: tuple[str, ...] | None = None,
  ) -> None:
    del (
      env_ids,
      push_probability,
      types,
      type_weights,
      max_force_n,
      earliest_s,
      asset_cfg,
    )  # see __init__/reset
    del allowed_start_types
    robot, dt = self._robot, self._dt
    ep = env.episode_length_buf.long()
    standing, fallen, calm = robot_state(robot, desired_height)
    self._stand_run = torch.where(
      standing, self._stand_run + 1, torch.zeros_like(self._stand_run)
    )

    # Start new pushes.
    latest = int(env.max_episode_length) - int(round(min_time_left_s / dt))
    trigger = (
      self._will_push
      & (self._push_step < 0)
      & (ep >= self._earliest)
      & (ep <= latest)
      & (self._stand_run >= max(1, int(round(stable_s / dt))))
    )
    if bool(trigger.any()):
      ids = trigger.nonzero().squeeze(-1)
      lo, hi = size_range
      size = torch.rand(len(ids), device=self._dev) * (hi - lo) + lo
      d = self._sampler.sample(ids, size)
      self._push_step[ids] = ep[ids]
      self._type[ids] = d["type"]
      if push_type == "velocity":
        vel = robot.data.root_link_vel_w[ids].clone()
        vel[:, 0:3] += size[:, None] * d["direction"]
        robot.write_root_link_velocity_to_sim(vel, env_ids=ids)
      else:
        self._body[ids] = d["body"]
        self._local[ids] = d["local"]
        self._force[ids] = d["force"]
        self._remaining[ids] = d["steps"]

    # Hold the forces.
    active = self._remaining > 0
    if bool(active.any()) or self._wrench_on:
      a = active.nonzero().squeeze(-1)
      forces, torques = self._sampler.wrench(
        a, self._body[a], self._local[a], self._force[a]
      )
      robot.write_external_wrench_to_sim(forces, torques)
      self._wrench_on = bool(active.any())
      self._remaining = (self._remaining - 1).clamp(min=0)

    # Outcome after the push.
    after = (self._push_step >= 0) & (ep > self._push_step)
    new_fall = after & fallen & (self._fall_step < 0)
    self._fall_step[new_fall] = ep[new_fall]
    has_fallen = self._fall_step >= 0
    new_up = has_fallen & standing & (self._getup_step < 0) & (ep > self._fall_step)
    self._getup_step[new_up] = ep[new_up]
    calm_ok = after & calm & ~has_fallen & (self._remaining == 0)
    self._calm_run = torch.where(
      calm_ok, self._calm_run + 1, torch.zeros_like(self._calm_run)
    )
    hold = int(round(CALM_HOLD_S / dt))
    new_rec = (self._calm_run >= hold) & (self._recover_step < 0)
    self._recover_step[new_rec] = ep[new_rec] - hold + 1

  def debug_vis(self, visualizer) -> None:
    """Arrow at the contact point while a push force is held (play / viewer)."""
    for i in visualizer.get_env_indices(self._n):
      if int(self._remaining[i]) <= 0:
        continue
      start = self._sampler.point_w(i, int(self._body[i]), self._local[i]).cpu().numpy()
      visualizer.add_arrow(
        start=start,
        end=start + self._force[i].cpu().numpy() * 0.004,
        color=(0.9, 0.2, 0.8, 0.9),
        width=0.015,
      )


class event_param_curriculum:
  """Set event-term params by training step (same staging as mjlab's reward_curriculum).

  stages: [{"step": int, "params": {...}}, ...] in nondecreasing step order; later stages win.
  Numeric params are logged as Curriculum/<term>/<param>, (min, max) pairs as <param>_min/_max.
  """

  def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRlEnv):
    self._term_cfg = env.event_manager.get_term_cfg(cfg.params["event_name"])
    self._stages = cfg.params["stages"]
    for i in range(1, len(self._stages)):
      assert self._stages[i]["step"] >= self._stages[i - 1]["step"], (
        "stages must be in step order"
      )
    for stage in self._stages:
      unknown = stage["params"].keys() - self._term_cfg.params.keys()
      assert not unknown, f"unknown event params {unknown}"
    self._keys = sorted({key for stage in self._stages for key in stage["params"]})

  def __call__(
    self, env: ManagerBasedRlEnv, env_ids, event_name: str, stages: list
  ) -> dict:
    del env_ids, event_name, stages
    for stage in self._stages:
      if env.common_step_counter >= stage["step"]:
        self._term_cfg.params.update(stage["params"])
    out = {}
    for key in self._keys:
      value = self._term_cfg.params[key]
      if isinstance(value, (int, float)):
        out[key] = torch.tensor(float(value))
      elif isinstance(value, (tuple, list)) and len(value) == 2:
        out[f"{key}_min"] = torch.tensor(float(value[0]))
        out[f"{key}_max"] = torch.tensor(float(value[1]))
    return out
