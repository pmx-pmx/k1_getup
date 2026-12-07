"""Handoff-ready getup (HRG): end every recovery in a state the next skill can take over from.

"Standing" (upright within ~13 deg at standing height) is not enough for a soccer robot. After a
getup the walking / kicking controller expects
  - the nominal stance: feet side by side at the nominal width, parallel, flat on the ground,
  - the nominal leg joint configuration (its own start posture),
  - no residual motion,
  - ideally the robot already facing the ball / the direction it has to go next.
A policy rewarded only for height and uprightness often stands with a staggered or twisted
stance, one foot on its edge or the knees locked differently; the handover then starts with a
corrective step or a stumble. This module turns the handoff into an explicit objective:

  stance_reward          feet at nominal width / zero fore-aft offset / parallel to the trunk,
                         gated on standing (Cartesian, so it also asks for corrective steps)
  feet_flat_reward       both soles flat and loaded (foot frame z ~ world z, foot at sole height)
  heading_alignment      face the commanded heading once standing and calm (task-aware getup)
  rise_time_bonus        one-off bonus exp(-t / tau) at the first standing moment after a fall
                         (direct proxy of time-to-stand, sparse; the dense height terms remain)
  handoff_ready(...)     the readiness predicate (standing & calm & leg posture & stance & flat)
  robust_stats           metrics per start type: success, time to stand (TTS), time to
                         handoff-ready (TTR), heading error at readiness; feeds the replay scores

Heading command (GetupHeadingCommand + heading_command_obs): at every reset a target heading is
drawn (world frame) with probability `active_prob`; the actor observes (cos e, sin e, active)
with e = target - robot heading (robot heading = getup_heading(), see below). On the robot,
e = bearing of the ball (or of the point to walk to) from the world model; active = 0 when there
is no preference. Mirror-symmetric (symmetry.py negates sin e).

Robot heading while lying. The usual yaw (atan2 of the rotation matrix) is undefined when the
trunk x axis is vertical (lying flat on the back or the face). getup_heading() uses the trunk x
axis projected on the ground when it is long enough and blends to the trunk z axis (head
direction) otherwise, so the observation is continuous through the whole getup. The same
function in numpy is in recovery_switch.getup_heading (deployment).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_playground.getup.config.k1.push import robot_state
from mjlab_playground.getup.config.k1.recovery import REPLAY, START_TYPES
from mjlab_playground.getup.mdp.rewards import _is_at_desired_height, _is_upright

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg
  from mjlab.managers.metrics_manager import MetricsTermCfg
  from mjlab.managers.reward_manager import RewardTermCfg

# Nominal stance of the K1 standing pose (forward kinematics of HOME_KEYFRAME, trunk frame):
# foot link origins at (-0.0124, +-0.0962, -0.5054) m.
NOMINAL_FOOT_WIDTH = 0.1924  # m, lateral distance between the foot link origins
NOMINAL_FOOT_Z = 0.0386  # m, foot link origin above the ground when standing flat
FOOT_BODIES = ("left_foot_link", "right_foot_link")
LEG_JOINTS = r".*_(Hip|Knee|Ankle)_.*"

# Readiness tolerances (handoff_ready).
READY_LEG_RMS = 0.12  # rad
READY_WIDTH_TOL = 0.03  # m
READY_FORE_AFT_TOL = 0.04  # m
READY_YAW_TOL = 0.15  # rad, foot yaw relative to the trunk heading
READY_FLAT_COS = math.cos(math.radians(10.0))
READY_LOADED_TOL = 0.015  # m above the nominal foot height


def _wrap(a: torch.Tensor) -> torch.Tensor:
  return torch.atan2(torch.sin(a), torch.cos(a))


def getup_heading(quat_wxyz: torch.Tensor) -> torch.Tensor:
  """Heading (rad) of a possibly lying trunk: x axis on the ground, blended to the z axis (head
  direction) when x is near vertical. Continuous except exactly upside-down-and-vertical."""
  w, x, y, z = quat_wxyz.unbind(-1)
  # rotation matrix columns: x axis (r00, r10), z axis (r02, r12) projected on the ground
  r00, r10 = 1 - 2 * (y * y + z * z), 2 * (x * y + w * z)
  r02, r12 = 2 * (x * z + w * y), 2 * (y * z - w * x)
  nx = torch.sqrt(r00 ** 2 + r10 ** 2)
  blend = torch.clamp((nx - 0.2) / 0.3, 0.0, 1.0)  # 1 above |x_xy| = 0.5, 0 below 0.2
  # Lying on the back (x axis up, r20 > 0) the robot ends a sit-up facing its feet (-z); lying
  # on the face (x down) it pushes up facing its head (+z). Both continue the x-axis heading of a
  # robot tilting backwards / forwards, so the blend is continuous.
  r20 = 2 * (x * z - w * y)
  sign = torch.where(r20 > 0, -1.0, 1.0)
  hx = blend * r00 + (1 - blend) * sign * r02
  hy = blend * r10 + (1 - blend) * sign * r12
  return torch.atan2(hy, hx)


# --- heading command ---

class GetupHeadingCommand:
  """Per-env target heading (world frame) + active flag, drawn at reset (see module docstring).
  Stored in env.extras["heading_cmd"] = (yaw, active)."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    n, dev = env.num_envs, env.device
    env.extras["heading_cmd"] = torch.zeros(n, 2, device=dev)

  def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, active_prob: float = 0.7,
               asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> None:
    del asset_cfg
    dev = env.device
    ids = torch.arange(env.num_envs, device=dev) if env_ids is None else env_ids.long()
    k = len(ids)
    if k == 0:
      return
    cmd = env.extras["heading_cmd"]
    cmd[ids, 0] = (torch.rand(k, device=dev) * 2 - 1) * math.pi
    cmd[ids, 1] = (torch.rand(k, device=dev) < active_prob).float()


def heading_error(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  cmd = env.extras.get("heading_cmd")
  robot = env.scene[asset_cfg.name]
  if cmd is None:
    return torch.zeros(env.num_envs, device=env.device)
  return _wrap(cmd[:, 0] - getup_heading(robot.data.root_link_quat_w))


def heading_command_obs(env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """(cos e, sin e, active), zeros (with active 0) when inactive."""
  cmd = env.extras.get("heading_cmd")
  if cmd is None:
    return torch.zeros(env.num_envs, 3, device=env.device)
  e = heading_error(env, asset_cfg)
  a = cmd[:, 1]
  return torch.stack([torch.cos(e) * a, torch.sin(e) * a, a], dim=-1)


# --- geometry helpers ---

class _Feet:
  def __init__(self, env: ManagerBasedRlEnv, asset_name: str = "robot"):
    robot = env.scene[asset_name]
    self.robot = robot
    self.ids = [robot.find_bodies([b], preserve_order=True)[0][0] for b in FOOT_BODIES]
    self.leg_ids, _ = robot.find_joints(LEG_JOINTS)

  def stance_errors(self, env) -> dict[str, torch.Tensor]:
    d = self.robot.data
    heading = getup_heading(d.root_link_quat_w)
    c, s = torch.cos(heading), torch.sin(heading)
    lf, rf = d.body_link_pos_w[:, self.ids[0]], d.body_link_pos_w[:, self.ids[1]]
    delta = lf - rf
    fore = c * delta[:, 0] + s * delta[:, 1]  # in the heading frame
    lat = -s * delta[:, 0] + c * delta[:, 1]
    yaws = [getup_heading(d.body_link_quat_w[:, i]) for i in self.ids]
    yaw_err = torch.maximum(_wrap(yaws[0] - heading).abs(), _wrap(yaws[1] - heading).abs())
    # foot z axis vs world z (cos of the tilt) and foot height
    flat, height = [], []
    for i in self.ids:
      w, x, y, z = d.body_link_quat_w[:, i].unbind(-1)
      flat.append(1 - 2 * (x * x + y * y))
      height.append(d.body_link_pos_w[:, i, 2] - env.scene.env_origins[:, 2])
    return {"width": lat - NOMINAL_FOOT_WIDTH, "fore": fore, "yaw": yaw_err,
            "flat": torch.minimum(flat[0], flat[1]),
            "lift": torch.maximum(height[0], height[1]) - NOMINAL_FOOT_Z}

  def leg_rms(self) -> torch.Tensor:
    d = self.robot.data
    err = d.joint_pos[:, self.leg_ids] - d.default_joint_pos[:, self.leg_ids]
    return torch.sqrt(torch.mean(err ** 2, dim=-1))


def _standing(robot, desired_height: float) -> torch.Tensor:
  return _is_upright(robot, 0.05) * _is_at_desired_height(robot, desired_height, 0.02)


def handoff_ready(env, feet: _Feet, desired_height: float) -> torch.Tensor:
  standing, _, calm = robot_state(feet.robot, desired_height)
  e = feet.stance_errors(env)
  return (standing & calm & (feet.leg_rms() < READY_LEG_RMS) & (e["width"].abs() < READY_WIDTH_TOL)
          & (e["fore"].abs() < READY_FORE_AFT_TOL) & (e["yaw"] < READY_YAW_TOL)
          & (e["flat"] > READY_FLAT_COS) & (e["lift"] < READY_LOADED_TOL))


# --- rewards ---

class stance_reward:
  """exp(-(dw/sw)^2 - (dx/sx)^2 - (dyaw/syaw)^2), gated on standing."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self._feet = _Feet(env)

  def __call__(self, env: ManagerBasedRlEnv, desired_height: float, width_std: float = 0.04,
               fore_std: float = 0.05, yaw_std: float = 0.2) -> torch.Tensor:
    e = self._feet.stance_errors(env)
    val = torch.exp(-(e["width"] / width_std) ** 2 - (e["fore"] / fore_std) ** 2 - (e["yaw"] / yaw_std) ** 2)
    return _standing(self._feet.robot, desired_height) * val


class feet_flat_reward:
  """Both soles flat (foot z axis ~ world z) and loaded (foot at the nominal height), gated on
  standing: exp(-((1 - cos)/0.02)) * exp(-(lift/0.02)^2)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self._feet = _Feet(env)

  def __call__(self, env: ManagerBasedRlEnv, desired_height: float) -> torch.Tensor:
    e = self._feet.stance_errors(env)
    val = torch.exp(-(1.0 - e["flat"]) / 0.02) * torch.exp(-(e["lift"].clamp(min=0.0) / 0.02) ** 2)
    return _standing(self._feet.robot, desired_height) * val


def heading_alignment_reward(env: ManagerBasedRlEnv, desired_height: float, std: float = 0.5,
                             asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
  """exp(-(e/std)^2) while standing, only for episodes with an active heading command."""
  robot = env.scene[asset_cfg.name]
  cmd = env.extras.get("heading_cmd")
  if cmd is None:
    return torch.zeros(env.num_envs, device=env.device)
  e = heading_error(env, asset_cfg)
  return cmd[:, 1] * _standing(robot, desired_height) * torch.exp(-(e / std) ** 2)


class handoff_ready_reward:
  """1 while handoff_ready (the full predicate, a sparse "finish line" on top of the shaped terms)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    self._feet = _Feet(env)

  def __call__(self, env: ManagerBasedRlEnv, desired_height: float) -> torch.Tensor:
    return handoff_ready(env, self._feet, desired_height).float()


class rise_time_bonus:
  """One-off exp(-t / tau) at the first standing moment after being fallen, t = time since the
  robot was first seen fallen in this episode (drops: since the end of the settle window)."""

  def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRlEnv):
    n, dev = env.num_envs, env.device
    asset_cfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
    self._robot = env.scene[asset_cfg.name]
    self._fallen_at = torch.full((n,), -1, dtype=torch.long, device=dev)
    self._t = torch.zeros(n, dtype=torch.long, device=dev)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._fallen_at[ids] = -1
    self._t[ids] = 0

  def __call__(self, env: ManagerBasedRlEnv, desired_height: float, tau_s: float = 1.0,
               settle_steps: int = 50, asset_cfg: SceneEntityCfg | None = None) -> torch.Tensor:
    del asset_cfg
    standing, fallen, _ = robot_state(self._robot, desired_height)
    self._t += 1
    settle = env.extras.get("settle_mask")
    acting = torch.ones_like(fallen) if settle is None else ~(settle & (env.episode_length_buf <= settle_steps))
    new = fallen & acting & (self._fallen_at < 0)
    self._fallen_at[new] = self._t[new]
    hit = standing & (self._fallen_at >= 0)
    t = (self._t - self._fallen_at).float() * env.step_dt
    out = torch.where(hit, torch.exp(-t / tau_s), torch.zeros_like(t))
    self._fallen_at[hit] = -1  # re-armed: the next fall counts again
    return out


# --- privileged critic observations ---

class privileged_body_heights:
  """Heights above the ground of trunk, head, hands and feet (critic only)."""

  _BODIES = ("Trunk", "Head_2", "left_hand_link", "right_hand_link", "left_foot_link", "right_foot_link")

  def __init__(self, cfg, env: ManagerBasedRlEnv):
    robot = env.scene["robot"]
    self._robot = robot
    self._ids = [robot.find_bodies([b], preserve_order=True)[0][0] for b in self._BODIES]

  def __call__(self, env: ManagerBasedRlEnv) -> torch.Tensor:
    return self._robot.data.body_link_pos_w[:, self._ids, 2] - env.scene.env_origins[:, 2:3]


# --- statistics ---

class robust_stats:
  """Per ended episode, for every start type and for "lying" starts (drop after settle + replay):

    Episode_Metrics/rb_<type>_success     stood up / never fell (handover) by the end
    Episode_Metrics/rb_<type>_tts_s       mean time to stand of the successful fallen episodes,
                                          from the first fallen + acting step
    Episode_Metrics/rb_<type>_ttr_s       mean time to handoff-ready, same origin (all episodes)
    Episode_Metrics/rb_<type>_ready       reached handoff-ready
    Episode_Metrics/rb_lying_within_1s / _2_5s   lying starts standing within 1 / 2.5 s
    Episode_Metrics/rb_heading_err_deg    |heading error| at the first ready step (active cmds)
    Episode_Metrics/replay_*              fall-state bank size, mean score, rest fraction
  Also writes the replay scores back to the FallStateBank (time to stand of replayed slots).
  """

  _TYPES = START_TYPES

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    n, dev = env.num_envs, env.device
    self._env = env
    self._feet = _Feet(env)
    self._type = torch.zeros(n, dtype=torch.long, device=dev)
    self._slot = torch.full((n,), -1, dtype=torch.long, device=dev)
    self._t = torch.zeros(n, dtype=torch.long, device=dev)
    self._origin = torch.full((n,), -1, dtype=torch.long, device=dev)  # first fallen + acting step
    self._stand = torch.full((n,), -1, dtype=torch.long, device=dev)
    self._ready = torch.full((n,), -1, dtype=torch.long, device=dev)
    self._fell = torch.zeros(n, dtype=torch.bool, device=dev)
    self._head_err = torch.zeros(n, device=dev)
    self._settle_steps = int(cfg.params.get("settle_steps", 50))
    keys = []
    for t in self._TYPES:
      keys += [f"rb_{t}_success", f"rb_{t}_tts_s", f"rb_{t}_ttr_s", f"rb_{t}_ready"]
    keys += ["rb_lying_within_1s", "rb_lying_within_2_5s", "rb_lying_ttr_s", "rb_heading_err_deg",
             "replay_size", "replay_score_mean", "replay_rest_frac"]
    self._last = {f"Episode_Metrics/{k}": torch.tensor(0.0, device=dev) for k in keys}

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    log = (getattr(self._env, "extras", None) or {}).get("log")
    self._feed_bank(ids)
    if log is not None:
      self._log(ids, log)
    self._t[ids] = 0
    self._origin[ids] = -1
    self._stand[ids] = -1
    self._ready[ids] = -1
    self._fell[ids] = False
    self._head_err[ids] = 0.0

  def _tts(self, ids) -> torch.Tensor:
    ok = (self._stand[ids] >= 0) & (self._origin[ids] >= 0)
    return torch.where(ok, (self._stand[ids] - self._origin[ids]).float() * self._env.step_dt,
                       torch.full_like(self._stand[ids], -1.0, dtype=torch.float32))

  def _feed_bank(self, ids) -> None:
    bank = self._env.extras.get("fall_state_bank")
    if bank is None:
      return
    slot = self._slot[ids]
    used = slot >= 0
    if bool(used.any()):
      bank.update_scores(slot[used], self._tts(ids)[used])

  def _log(self, ids, log: dict) -> None:
    dt = self._env.step_dt
    ty, tts = self._type[ids], self._tts(ids)
    origin, ready, fell = self._origin[ids], self._ready[ids], self._fell[ids]
    t_ready = torch.where((ready >= 0) & (origin >= 0), (ready - origin).float() * dt,
                          torch.where(ready >= 0, ready.float() * dt, torch.full_like(tts, -1.0)))
    is_up_start = ~fell & (origin < 0)  # never fell: success = still up
    success = torch.where(is_up_start, torch.ones_like(tts, dtype=torch.bool), tts >= 0)
    for k, name in enumerate(self._TYPES):
      sel = ty == k
      if not bool(sel.any()):
        continue
      self._last[f"Episode_Metrics/rb_{name}_success"] = success[sel].float().mean()
      self._last[f"Episode_Metrics/rb_{name}_ready"] = (ready[sel] >= 0).float().mean()
      ok = sel & (tts >= 0)
      if bool(ok.any()):
        self._last[f"Episode_Metrics/rb_{name}_tts_s"] = tts[ok].mean()
      okr = sel & (t_ready >= 0)
      if bool(okr.any()):
        self._last[f"Episode_Metrics/rb_{name}_ttr_s"] = t_ready[okr].mean()
    lying = (ty == START_TYPES.index("drop")) | (ty == REPLAY)
    lying &= origin >= 0
    if bool(lying.any()):
      t = tts[lying]
      self._last["Episode_Metrics/rb_lying_within_1s"] = ((t >= 0) & (t <= 1.0)).float().mean()
      self._last["Episode_Metrics/rb_lying_within_2_5s"] = ((t >= 0) & (t <= 2.5)).float().mean()
      okr = t_ready[lying] >= 0
      if bool(okr.any()):
        self._last["Episode_Metrics/rb_lying_ttr_s"] = t_ready[lying][okr].mean()
    cmd = self._env.extras.get("heading_cmd")
    if cmd is not None:
      sel = (cmd[ids, 1] > 0) & (ready >= 0)
      if bool(sel.any()):
        self._last["Episode_Metrics/rb_heading_err_deg"] = torch.rad2deg(self._head_err[ids][sel].abs()).mean()
    bank = self._env.extras.get("fall_state_bank")
    if bank is not None:
      st = bank.stats()
      self._last["Episode_Metrics/replay_size"] = torch.tensor(st["size"])
      self._last["Episode_Metrics/replay_score_mean"] = torch.tensor(st["score_mean"])
      self._last["Episode_Metrics/replay_rest_frac"] = torch.tensor(st["rest_frac"])
    log.update(self._last)

  def __call__(self, env: ManagerBasedRlEnv, desired_height: float, settle_steps: int = 50) -> torch.Tensor:
    start = env.extras.get("start_type")
    if start is not None:
      self._type.copy_(start)
    slot = env.extras.get("replay_slot")
    if slot is not None:
      self._slot.copy_(slot)
    robot = self._feet.robot
    standing, fallen, _ = robot_state(robot, desired_height)
    self._t += 1
    t = self._t
    settle = env.extras.get("settle_mask")
    acting = torch.ones_like(fallen) if settle is None else ~(settle & (env.episode_length_buf <= settle_steps))
    new_fall = fallen & acting & (self._origin < 0)
    self._origin[new_fall] = t[new_fall]
    self._fell |= new_fall
    up = standing & (self._origin >= 0) & (self._stand < 0) & (t > self._origin)
    self._stand[up] = t[up]
    ready = handoff_ready(env, self._feet, desired_height) & (self._ready < 0) & acting
    ready &= (self._origin < 0) | (self._stand >= 0)
    self._ready[ready] = t[ready]
    self._head_err = torch.where(ready, heading_error(env), self._head_err)
    return (self._ready >= 0).float()
