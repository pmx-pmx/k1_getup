"""Route B: unified recovery policy (keep balance -> fall safely -> get up), training terms.

The recovery policy takes over from the walking / running / kicking controller when the fall
detector (recovery_switch.py) triggers. Training episodes therefore start at such a handover
moment. Each episode draws a start type (reset_recovery_start):

  drop   dropped from 0.6 m with random pose (getup skill)           \\ as in the getup task,
  stand  standing still; may be pushed later (push.push_robot)       /  1 s settle for drops
  walk / run / kick / fall   procedural handover states (handover_kin.py)
  bank   handover states recorded from YOUR controller (HandoverRecorder -> npz files)

Handover episodes count from the start = the moment the detector fired (the user's targets are
measured from imbalance / fall detection):
  no fall: recovery time = until standing + calm for 0.2 s   (target median <= 1 s, P90 <= 2 s)
  fell:    getup time = from fall detection to standing        (target median <= 1 s, P90 <= 2.5 s)

Extra rewards on top of the getup task: a one-time fall penalty, a head/trunk impact penalty,
a calm-standing bonus, and the posture term only when calm (so stepping is allowed).
"""

from __future__ import annotations

import math
from collections import deque
from typing import TYPE_CHECKING

import numpy as np
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul, yaw_quat

from mjlab_playground.getup import mdp
from mjlab_playground.getup.config.k1.push import CALM_HOLD_S, robot_state
from mjlab_playground.getup.config.k1.recovery_switch import SwitchConfig
from mjlab_playground.getup.mdp.rewards import _is_at_desired_height, _is_upright, gated_posture_reward

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg
  from mjlab.managers.metrics_manager import MetricsTermCfg
  from mjlab.managers.reward_manager import RewardTermCfg

START_TYPES = ("drop", "stand", "walk", "run", "kick", "fall", "bank", "replay")
HANDOVER_TYPES = START_TYPES[2:7]  # walk / run / kick / fall / bank (detector handover starts)
FIRST_HANDOVER = 2  # start type id of "walk"; bank mode m -> start type FIRST_HANDOVER + m
REPLAY = START_TYPES.index("replay")  # fall states harvested online (fall_replay.py); lying starts
DEFAULT_START_WEIGHTS = {"drop": 0.25, "stand": 0.15, "walk": 0.12, "run": 0.08, "kick": 0.12,
                         "fall": 0.18, "bank": 0.10}  # bank weight is used only if bank files are given


def _ids(env_ids, n: int, device) -> torch.Tensor:
  if env_ids is None:
    return torch.arange(n, device=device)
  if isinstance(env_ids, slice):
    return torch.arange(n, device=device)[env_ids]
  return env_ids.long()


# --- start states ---

class reset_recovery_start:
  """Reset event: choose each episode's start type and write the start state.

  Params:
    start_weights        relative frequency of each START_TYPES entry (types without states -> 0)
    difficulty           max difficulty of handover states (0..1, raised by the curriculum)
    fall_height, velocity_range   for "drop" (as reset_fallen_or_standing)
    bank_paths           npz files from HandoverRecorder (rows with a walk/run/kick mode join
                         those pools, rows without one form the "bank" pool)
    procedural_per_mode  number of generated states per mode (walk / run / kick / fall)
    seed                 seed of the generated states
  Writes env.extras["start_type"] (index into START_TYPES) and env.extras["settle_mask"].
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    self._cfg = cfg
    self._env = env
    asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
    self._asset_cfg = asset_cfg
    self._robot = env.scene[asset_cfg.name]
    self._bank: dict[str, torch.Tensor] | None = None
    self._pools: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

  def _build(self, procedural_per_mode: int, bank_paths, seed: int) -> None:
    from mjlab_playground.asset_zoo.robots.booster_k1.k1_constants import K1_XML
    from mjlab_playground.getup.config.k1.handover_kin import (
      BANK_KEYS,
      K1Kinematics,
      generate_procedural_bank,
      load_bank,
    )

    robot = self._robot
    names = list(robot.joint_names)
    q_home = robot.data.default_joint_pos[0].detach().cpu().numpy().astype(np.float64)
    limits = robot.data.soft_joint_pos_limits[0].detach().cpu().numpy().astype(np.float64)
    parts = []
    if procedural_per_mode > 0:
      kin = K1Kinematics(K1_XML)
      parts.append(generate_procedural_bank(kin, names, q_home, limits, int(procedural_per_mode), int(seed)))
    for path in bank_paths or ():
      parts.append(load_bank(path, names))
    if not parts:
      self._bank = {}
      return
    dev = self._env.device
    self._bank = {k: torch.as_tensor(np.concatenate([p[k] for p in parts], 0), device=dev) for k in BANK_KEYS}
    self._bank["mode"] = self._bank["mode"].long()
    for k in BANK_KEYS[1:]:
      self._bank[k] = self._bank[k].float()
    start_type = FIRST_HANDOVER + self._bank["mode"]
    for t in range(FIRST_HANDOVER, REPLAY):
      idx = (start_type == t).nonzero().squeeze(-1)
      if len(idx):
        diff, order = torch.sort(self._bank["difficulty"][idx])
        self._pools[t] = (idx[order], diff)
    print("[reset_recovery_start] handover states: "
          + ", ".join(f"{START_TYPES[t]} {len(p[0])}" for t, p in self._pools.items()))

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    env_ids: torch.Tensor | None,
    start_weights: dict[str, float],
    difficulty: float = 1.0,
    fall_height: float = 0.6,
    velocity_range: float = 0.5,
    bank_paths: tuple[str, ...] = (),
    procedural_per_mode: int = 20000,
    seed: int = 0,
    asset_cfg: SceneEntityCfg | None = None,
  ) -> None:
    if self._bank is None:
      self._build(procedural_per_mode, bank_paths, seed)
    dev = env.device
    ids = _ids(env_ids, env.num_envs, dev)
    if len(ids) == 0:
      return
    weights = torch.tensor([float(start_weights.get(t, 0.0)) for t in START_TYPES], device=dev)
    for t in range(FIRST_HANDOVER, len(START_TYPES)):
      if not self._available(t):
        weights[t] = 0.0
    if float(weights.sum()) <= 0.0:
      raise ValueError(f"no start type available for start_weights={start_weights} "
                       f"(handover pools: {[START_TYPES[t] for t in self._pools]})")
    types = torch.multinomial(weights, len(ids), replacement=True)
    if "start_type" not in env.extras:
      env.extras["start_type"] = torch.zeros(env.num_envs, dtype=torch.long, device=dev)
    if "settle_mask" not in env.extras:
      env.extras["settle_mask"] = torch.zeros(env.num_envs, dtype=torch.bool, device=dev)
    env.extras["start_type"][ids] = types

    for t, prob in ((0, 1.0), (1, 0.0)):  # drop / stand: the getup task's reset
      sel = ids[types == t]
      if len(sel):
        mdp.reset_fallen_or_standing(env, sel.int(), fall_probability=prob, fall_height=fall_height,
                                     velocity_range=velocity_range, asset_cfg=self._asset_cfg)
    ho = (types >= FIRST_HANDOVER) & (types < REPLAY)
    if bool(ho.any()):
      self._write_handover(env, ids[ho], types[ho], float(difficulty))
    self._write_extra(env, ids, types)

  # Hooks for subclasses that add start types (fall_replay.reset_robust_start adds "replay").
  def _available(self, t: int) -> bool:
    return t in self._pools

  def _write_extra(self, env, ids: torch.Tensor, types: torch.Tensor) -> None:
    del env, ids, types

  def _write_handover(self, env, ids: torch.Tensor, types: torch.Tensor, difficulty: float) -> None:
    dev, k = env.device, len(ids)
    pick = torch.zeros(k, dtype=torch.long, device=dev)
    for t in types.unique().tolist():
      sel = types == t
      idx, diff = self._pools[t]
      count = torch.searchsorted(diff, torch.tensor([difficulty], device=dev), right=True).clamp(min=1)
      r = (torch.rand(int(sel.sum()), device=dev) * count).long().clamp(max=len(idx) - 1)
      pick[sel] = idx[r]
    b = {key: val[pick] for key, val in self._bank.items()}
    yaw = (torch.rand(k, device=dev) * 2 - 1) * math.pi
    q_yaw = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
    pos = env.scene.env_origins[ids].clone()
    pos[:, 2] += b["root_z"]
    root = torch.cat([pos, quat_mul(q_yaw, b["root_quat"]), quat_apply(q_yaw, b["root_lin_vel"]),
                      quat_apply(q_yaw, b["root_ang_vel"])], -1)
    self._robot.write_root_state_to_sim(root, env_ids=ids)
    self._robot.write_joint_state_to_sim(b["joint_pos"], b["joint_vel"], env_ids=ids)
    env.extras["settle_mask"][ids] = False  # the policy acts from the first step


# --- rewards ---

class fall_event_penalty:
  """1 in the step a robot falls (trunk < 0.30 m or tilt > 60 deg) after having been up.

  Armed at the start of non-drop episodes that do not start fallen; re-armed after standing
  (upright at standing height) for `rearm_s`. Drops are armed only once they have stood up.
  """

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    n, dev = env.num_envs, env.device
    self._armed = torch.zeros(n, dtype=torch.bool, device=dev)
    self._fresh = torch.ones(n, dtype=torch.bool, device=dev)
    self._stand_run = torch.zeros(n, dtype=torch.long, device=dev)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._fresh[ids] = True
    self._armed[ids] = False
    self._stand_run[ids] = 0

  def __call__(self, env: ManagerBasedRlEnv, desired_height: float, rearm_s: float = 0.5,
               exempt_start_types: tuple[str, ...] = (),
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """exempt_start_types: start types armed only after standing (like drops), e.g. "fall",
    whose episodes start already past the point of no return (the penalty would be unavoidable
    noise there; the impact penalty still shapes how they land)."""
    robot = env.scene[asset_cfg.name]
    standing, fallen, _ = robot_state(robot, desired_height)
    if bool(self._fresh.any()):  # first step of an episode: state is the new start state
      arm = ~fallen
      start = env.extras.get("start_type")
      if start is not None:
        arm = arm & (start != 0)
        for name in exempt_start_types:
          arm = arm & (start != START_TYPES.index(name))
      self._armed = torch.where(self._fresh, arm, self._armed)
      self._fresh[:] = False
    self._stand_run = torch.where(standing, self._stand_run + 1, torch.zeros_like(self._stand_run))
    hit = self._armed & fallen
    rearm = self._stand_run >= max(1, int(round(rearm_s / env.step_dt)))
    self._armed = (self._armed | rearm) & ~fallen
    return hit.float()


def ground_impact_penalty(env: ManagerBasedRlEnv, sensor_name: str, threshold_n: float = 300.0,
                          scale_n: float = 1000.0, settle_steps: int = 50) -> torch.Tensor:
  """Sum over the sensor's bodies (head, trunk) of (peak ground force in the step - threshold)
  / scale, i.e. per kN above the threshold. Not counted during a drop's settle second."""
  data = env.scene[sensor_name].data
  if data.force_history is not None:  # [B, N, H, 3]: all physics substeps of this step
    force = torch.norm(data.force_history, dim=-1).amax(dim=-1)
  else:
    force = torch.norm(data.force, dim=-1)
  penalty = torch.clamp(force - threshold_n, min=0.0).sum(dim=-1) / scale_n
  settle = env.extras.get("settle_mask")
  if settle is not None:
    penalty = torch.where(settle & (env.episode_length_buf <= settle_steps), torch.zeros_like(penalty), penalty)
  return penalty


def calm_standing_reward(env: ManagerBasedRlEnv, desired_height: float, speed_scale: float = 0.3,
                         omega_scale: float = 1.0,
                         asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """Upright at standing height AND still: exp(-(v_xy/0.3)^2) * exp(-(|omega|/1)^2)."""
  robot = env.scene[asset_cfg.name]
  standing = _is_upright(robot, 0.05) * _is_at_desired_height(robot, desired_height, 0.02)
  v = torch.norm(robot.data.root_link_lin_vel_w[:, :2], dim=-1)
  w = torch.norm(robot.data.root_link_ang_vel_b, dim=-1)
  return standing * torch.exp(-torch.square(v / speed_scale)) * torch.exp(-torch.square(w / omega_scale))


class calm_gated_posture_reward(gated_posture_reward):
  """Getup posture reward, but only when the robot is also calm (|v_xy| < max_speed and
  |omega| < max_omega), so it does not hold the legs still while the robot needs to step."""

  def __call__(self, env: ManagerBasedRlEnv, std: dict[str, float], orientation_threshold: float = 0.01,
               max_speed: float = 0.3, max_omega: float = 1.0,
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    reward = super().__call__(env, std, orientation_threshold, asset_cfg)
    robot = env.scene[asset_cfg.name]
    calm = (torch.norm(robot.data.root_link_lin_vel_w[:, :2], dim=-1) < max_speed) & (
      torch.norm(robot.data.root_link_ang_vel_b, dim=-1) < max_omega)
    return reward * calm.float()


# --- statistics ---

class recovery_stats:
  """Handover episodes (start types walk / run / kick / fall / bank), timed from the start =
  the moment the detector fired. Written into the log at episode end (Episode_Metrics/...):

    rec_fell                 fell before regaining balance (trunk < 0.30 m or tilt > 60 deg)
    rec_recovered            did not fall and became standing + calm for 0.2 s
    rec_recover_within_1s    ... within 1 s of the start, over episodes without a fall (>= 0.5)
    rec_recover_within_2s    ... within 2 s                                       (>= 0.9)
    rec_getup_within_1s      fell and stood again within 1 s of fall detection   (>= 0.5)
    rec_getup_within_2_5s    ... within 2.5 s                                    (>= 0.9)
    rec_fell_<type>          fall rate per start type
  The term's own value (Episode_Metrics/recovery_tracker) is not meaningful.
  """

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    n, dev = env.num_envs, env.device
    self._env = env
    self._type = torch.zeros(n, dtype=torch.long, device=dev)  # snapshot of this episode's type
    self._t = torch.zeros(n, dtype=torch.long, device=dev)
    self._fall = torch.full((n,), -1, dtype=torch.long, device=dev)
    self._getup = torch.full((n,), -1, dtype=torch.long, device=dev)
    self._recover = torch.full((n,), -1, dtype=torch.long, device=dev)
    self._calm_run = torch.zeros(n, dtype=torch.long, device=dev)
    keys = ["rec_fell", "rec_recovered", "rec_recover_within_1s", "rec_recover_within_2s",
            "rec_getup_within_1s", "rec_getup_within_2_5s"] + [f"rec_fell_{t}" for t in HANDOVER_TYPES]
    self._last = {f"Episode_Metrics/{k}": torch.tensor(0.0, device=dev) for k in keys}

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    log = (getattr(self._env, "extras", None) or {}).get("log")
    if log is not None:
      self._log(ids, log)
    self._t[ids] = 0
    self._fall[ids] = -1
    self._getup[ids] = -1
    self._recover[ids] = -1
    self._calm_run[ids] = 0

  def _log(self, ids, log: dict) -> None:
    dt = self._env.step_dt
    ty = self._type[ids]
    ho = (ty >= FIRST_HANDOVER) & (ty < REPLAY)
    if bool(ho.any()):
      fs, gs, rs, ty = self._fall[ids][ho], self._getup[ids][ho], self._recover[ids][ho], ty[ho]
      fell = fs >= 0
      self._last["Episode_Metrics/rec_fell"] = fell.float().mean()
      for k, name in enumerate(HANDOVER_TYPES):
        sel = ty == FIRST_HANDOVER + k
        if bool(sel.any()):
          self._last[f"Episode_Metrics/rec_fell_{name}"] = fell[sel].float().mean()
      if bool((~fell).any()):
        ok = rs[~fell] >= 0
        t = rs[~fell].float() * dt
        self._last["Episode_Metrics/rec_recovered"] = ok.float().mean()
        self._last["Episode_Metrics/rec_recover_within_1s"] = (ok & (t <= 1.0)).float().mean()
        self._last["Episode_Metrics/rec_recover_within_2s"] = (ok & (t <= 2.0)).float().mean()
      if bool(fell.any()):
        ok = gs[fell] >= 0
        t = (gs[fell] - fs[fell]).float() * dt
        self._last["Episode_Metrics/rec_getup_within_1s"] = (ok & (t <= 1.0)).float().mean()
        self._last["Episode_Metrics/rec_getup_within_2_5s"] = (ok & (t <= 2.5)).float().mean()
    log.update(self._last)

  def __call__(self, env: ManagerBasedRlEnv, desired_height: float,
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    start = env.extras.get("start_type")
    if start is not None:
      self._type.copy_(start)
    standing, fallen, calm = robot_state(env.scene[asset_cfg.name], desired_height)
    self._t += 1
    t = self._t
    recovered = self._recover >= 0
    new_fall = fallen & (self._fall < 0) & ~recovered
    self._fall[new_fall] = t[new_fall]
    has_fallen = self._fall >= 0
    new_up = has_fallen & standing & (self._getup < 0) & (t > self._fall)
    self._getup[new_up] = t[new_up]
    self._calm_run = torch.where(calm & ~has_fallen & ~recovered, self._calm_run + 1,
                                 torch.zeros_like(self._calm_run))
    hold = int(round(CALM_HOLD_S / env.step_dt))
    new_rec = (self._calm_run >= hold) & ~recovered
    self._recover[new_rec] = t[new_rec] - hold + 1  # step at which the calm stretch began
    return (self._recover >= 0).float()


# --- detector (batched, same rule as recovery_switch) and recorder for real handover states ---

def tilt_and_rate_torch(gravity_b: torch.Tensor, gyro_b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
  u = -gravity_b / torch.norm(gravity_b, dim=-1, keepdim=True).clamp(min=1e-9)
  tilt = torch.acos(u[:, 2].clamp(-1.0, 1.0))
  s = torch.sqrt(u[:, 0] ** 2 + u[:, 1] ** 2)
  rate = (gyro_b[:, 0] * u[:, 1] - gyro_b[:, 1] * u[:, 0]) / s.clamp(min=1e-9)
  near_up = s < math.sin(math.radians(3.0))
  return tilt, torch.where(near_up, torch.norm(gyro_b[:, :2], dim=-1), rate)


class HandoverRecorder:
  """Record real handover states while YOUR walking / running / kicking controller runs in mjlab.

      rec = HandoverRecorder(env, mode_names=("walk", "run", "kick"))
      for step in range(...):
          ...your controller computes and applies its actions, env.step(...)...
          rec.step(mode_ids)          # (num_envs,) int: what each robot is doing (index into mode_names)
          rec.reset_env(reset_ids)    # robots your loop resets (they can trigger again)
      rec.save("handover_bank.npz")   # then: K1_HANDOVER_BANK=handover_bank.npz uv run train ...

  Add disturbances (push.DisturbanceSampler) to make robots lose balance. When the detector
  (same rule and thresholds as recovery_switch.SwitchConfig) fires for a robot, its state now and
  `pre_s` earlier are saved (covers an early / late detector), once until reset_env().
  Modes named walk / run / kick join those pools in training; other names go to "bank".
  """

  def __init__(self, env, mode_names=("walk", "run", "kick"), cfg: SwitchConfig | None = None,
               pre_s: float = 0.1, asset_name: str = "robot"):
    from mjlab_playground.getup.config.k1.handover_kin import MODES

    self.env = env.unwrapped if hasattr(env, "unwrapped") else env
    self.robot = self.env.scene[asset_name]
    self.cfg = cfg or SwitchConfig()
    n, dev = self.env.num_envs, self.env.device
    self.mode_names = list(mode_names)
    self._limit = torch.tensor([math.radians(self.cfg.trigger_deg.get(m, self.cfg.default_trigger_deg))
                                for m in self.mode_names], device=dev)
    self._bank_mode = torch.tensor([MODES.index(m) if m in MODES else len(MODES) for m in self.mode_names],
                                   device=dev)
    self._ring = deque(maxlen=max(1, int(round(pre_s / self.env.step_dt))) + 1)
    self._done = torch.zeros(n, dtype=torch.bool, device=dev)
    self._rows: list[torch.Tensor] = []
    self._modes: list[torch.Tensor] = []

  def _state(self) -> torch.Tensor:
    d = self.robot.data
    q_inv = quat_inv(yaw_quat(d.root_link_quat_w))
    z = d.root_link_pos_w[:, 2:3] - self.env.scene.env_origins[:, 2:3]
    return torch.cat([z, quat_mul(q_inv, d.root_link_quat_w), quat_apply(q_inv, d.root_link_lin_vel_w),
                      quat_apply(q_inv, d.root_link_ang_vel_w), d.joint_pos, d.joint_vel], -1)

  def step(self, mode_ids: torch.Tensor) -> int:
    """Call once per control step. Returns the number of robots that triggered now."""
    mode_ids = torch.as_tensor(mode_ids, device=self.env.device).long()
    st = self._state()
    self._ring.append(st)
    d = self.robot.data
    tilt, rate = tilt_and_rate_torch(d.projected_gravity_b, d.root_link_ang_vel_b)
    c = self.cfg
    trig = ((tilt + rate.clamp(min=0) * c.lookahead_s >= self._limit[mode_ids])
            | (tilt >= math.radians(c.hard_deg)) | (tilt >= math.radians(c.fallen_deg))
            | (d.root_link_pos_w[:, 2] - self.env.scene.env_origins[:, 2] < c.fallen_height_m))
    new = trig & ~self._done
    if bool(new.any()):
      m = self._bank_mode[mode_ids][new]
      self._rows += [st[new], self._ring[0][new]]
      self._modes += [m, m]
      self._done |= new
    return int(new.sum())

  def reset_env(self, env_ids) -> None:
    self._done[env_ids] = False

  def save(self, path: str) -> int:
    from mjlab_playground.getup.config.k1.handover_kin import save_bank

    if not self._rows:
      raise RuntimeError("no handover states recorded")
    rows = torch.cat(self._rows, 0).cpu().numpy()
    nj = len(self.robot.joint_names)
    bank = {
      "mode": torch.cat(self._modes, 0).cpu().numpy().astype(np.int8),
      "difficulty": np.full(len(rows), 0.5, np.float32),
      "root_z": rows[:, 0], "root_quat": rows[:, 1:5], "root_lin_vel": rows[:, 5:8],
      "root_ang_vel": rows[:, 8:11], "joint_pos": rows[:, 11:11 + nj], "joint_vel": rows[:, 11 + nj:11 + 2 * nj],
      "joint_names": np.array(self.robot.joint_names),
    }
    save_bank(path, bank)
    return len(rows)
