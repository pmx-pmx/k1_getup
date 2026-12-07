"""Fall detector + controller switch for route B (runs on the robot; numpy only).

The normal controller (walk / run / kick) drives the robot. Every control step (50 Hz) call
`RecoverySwitch.update()` with the IMU data; it says which controller is in charge:

  NORMAL    normal controller. Hand over to the recovery policy when ANY of these holds:
              predicted tilt = tilt + max(tilt rate, 0) * lookahead > trigger_deg[mode]
              tilt > hard_deg
              fallen: tilt > fallen_deg (or trunk height < fallen_height_m, if given)
              alarm from the normal controller (foot slip, aborted kick, ...)
            In the cooldown right after a handback only hard / fallen / alarm count.
  RECOVERY  recovery policy. When it is standing (tilt < handback_tilt_deg, |gyro| <
            handback_omega, and height / speed if given) for handback_hold_s -> BLEND.
            `timed_out` is set after max_recovery_s (e.g. switch to a slow getup / damping).
  BLEND     both controllers run; joint targets (and gains) are mixed with `alpha` going
            0 -> 1 over blend_s, then NORMAL. A new trigger during the blend returns to RECOVERY.

When `reset_policy` is True the recovery policy must start fresh: last action = 0 (as at the
start of every training episode).

The defaults are starting values. Tune trigger_deg per mode from logs of normal play: take the
largest predicted tilt seen while walking / running / kicking WITHOUT falling and add a margin.
A false trigger costs ~0.5-1 s of play; a missed one costs a fall + getup (the fallen check
still catches it).

Inputs: gravity_b = gravity direction in the trunk (IMU) frame, (0, 0, -1) when upright (the
same vector the policy observes); gyro_b = trunk angular velocity in the same frame (rad/s).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

NORMAL, RECOVERY, BLEND = "normal", "recovery", "blend"


@dataclass
class SwitchConfig:
  lookahead_s: float = 0.15
  trigger_deg: dict[str, float] = field(
    default_factory=lambda: {"stand": 20.0, "walk": 25.0, "run": 32.0, "kick": 32.0})
  default_trigger_deg: float = 25.0  # modes not listed above
  hard_deg: float = 40.0
  fallen_deg: float = 60.0
  fallen_height_m: float = 0.30  # used only if the trunk height is passed
  # Handback = the "standing + calm" definition used in training and in the push test.
  handback_tilt_deg: float = 12.8
  handback_omega: float = 1.0  # rad/s
  handback_height_m: float = 0.52  # used only if the trunk height is passed
  handback_speed: float = 0.3  # m/s, used only if the base speed is passed
  handback_hold_s: float = 0.2
  # Handoff readiness (robust policy): leg joint RMS error to the standing pose, used only if
  # `leg_rms` is passed to update(). Same tolerance as handoff.READY_LEG_RMS in training.
  handback_leg_rms: float = 0.12
  blend_s: float = 0.15
  cooldown_s: float = 0.3
  max_recovery_s: float = 5.0


@dataclass
class SwitchOutput:
  state: str  # NORMAL / RECOVERY / BLEND
  alpha: float  # weight of the normal controller: 0 in RECOVERY, 0 -> 1 in BLEND, 1 in NORMAL
  triggered: bool  # handed over to the recovery policy in this step
  reset_policy: bool  # start the recovery policy fresh (last action = 0)
  reason: str  # "pred_tilt" / "hard_tilt" / "fallen" / "alarm" / "" (why it triggered)
  timed_out: bool  # RECOVERY has lasted longer than max_recovery_s
  tilt_deg: float
  tilt_rate_deg_s: float


def tilt_and_rate(gravity_b, gyro_b) -> tuple[float, float]:
  """Tilt from vertical (rad) and its rate (rad/s, > 0 = tilting further)."""
  g = np.asarray(gravity_b, dtype=float)
  w = np.asarray(gyro_b, dtype=float)
  u = -g / max(np.linalg.norm(g), 1e-9)  # world "up" seen from the trunk
  tilt = math.acos(min(max(u[2], -1.0), 1.0))
  s = math.hypot(u[0], u[1])  # = sin(tilt)
  if s < math.sin(math.radians(3.0)):  # near upright the direction is undefined: worst case
    return tilt, math.hypot(w[0], w[1])
  # d(tilt)/dt = (w x u)_z / sin(tilt)   (u is fixed in the world: du/dt = -w x u in the body)
  return tilt, (w[0] * u[1] - w[1] * u[0]) / s


def getup_heading(rot) -> float:
  """Heading (rad) of a possibly lying trunk from its world rotation matrix (3x3); numpy twin of
  handoff.getup_heading (the robust policy's heading command input uses it):
  trunk x axis on the ground, blended to -/+ the z axis (feet / head direction) when lying on the
  back / face."""
  r = np.asarray(rot, dtype=float)
  nx = math.hypot(r[0, 0], r[1, 0])
  blend = min(max((nx - 0.2) / 0.3, 0.0), 1.0)
  sign = -1.0 if r[2, 0] > 0 else 1.0
  hx = blend * r[0, 0] + (1 - blend) * sign * r[0, 2]
  hy = blend * r[1, 0] + (1 - blend) * sign * r[1, 2]
  return math.atan2(hy, hx)


def heading_command(target_heading: float | None, rot) -> np.ndarray:
  """Robust-policy input (cos e, sin e, active); e = target - getup_heading(rot), world frame
  (target from the world model: bearing of the ball / of the next walk target). None = inactive."""
  if target_heading is None:
    return np.zeros(3)
  e = math.atan2(math.sin(target_heading - getup_heading(rot)), math.cos(target_heading - getup_heading(rot)))
  return np.array([math.cos(e), math.sin(e), 1.0])


class RecoverySwitch:
  """State machine NORMAL -> RECOVERY -> BLEND -> NORMAL (see module docstring)."""

  def __init__(self, cfg: SwitchConfig | None = None, control_dt: float = 0.02):
    self.cfg = cfg or SwitchConfig()
    self.dt = control_dt
    self.reset()

  def reset(self) -> None:
    self.state = NORMAL
    self.t_state = 0.0  # time in the current state
    self.hold = 0.0  # time standing during RECOVERY
    self.cooldown = 0.0  # time left in the cooldown after a handback

  def _trigger(self, tilt, rate, mode, trunk_height, alarm, allow_pred) -> str:
    c = self.cfg
    if tilt >= math.radians(c.fallen_deg) or (trunk_height is not None and trunk_height < c.fallen_height_m):
      return "fallen"
    if tilt >= math.radians(c.hard_deg):
      return "hard_tilt"
    if alarm:
      return "alarm"
    limit = math.radians(c.trigger_deg.get(mode, c.default_trigger_deg))
    if allow_pred and tilt + max(rate, 0.0) * c.lookahead_s >= limit:
      return "pred_tilt"
    return ""

  def update(self, gravity_b, gyro_b, mode: str = "walk", trunk_height: float | None = None,
             base_speed: float | None = None, alarm: bool = False,
             leg_rms: float | None = None) -> SwitchOutput:
    c, dt = self.cfg, self.dt
    tilt, rate = tilt_and_rate(gravity_b, gyro_b)
    omega = float(np.linalg.norm(np.asarray(gyro_b, dtype=float)))
    triggered, reset_policy, reason = False, False, ""
    self.t_state += dt
    self.cooldown = max(0.0, self.cooldown - dt)

    if self.state == NORMAL:
      reason = self._trigger(tilt, rate, mode, trunk_height, alarm, allow_pred=self.cooldown <= 0.0)
      if reason:
        self.state, self.t_state, self.hold = RECOVERY, 0.0, 0.0
        triggered = reset_policy = True
    elif self.state == RECOVERY:
      standing = (tilt <= math.radians(c.handback_tilt_deg) and omega <= c.handback_omega
                  and (trunk_height is None or trunk_height >= c.handback_height_m)
                  and (base_speed is None or base_speed <= c.handback_speed)
                  and (leg_rms is None or leg_rms <= c.handback_leg_rms))
      self.hold = self.hold + dt if standing else 0.0
      if self.hold >= c.handback_hold_s - 1e-9:
        self.state, self.t_state = BLEND, 0.0
    elif self.state == BLEND:
      reason = self._trigger(tilt, rate, mode, trunk_height, alarm, allow_pred=True)
      if reason:  # lost it again while blending: the recovery policy keeps going
        self.state, self.t_state, self.hold = RECOVERY, 0.0, 0.0
        triggered = True
      elif self.t_state >= c.blend_s - 1e-9:
        self.state, self.t_state, self.cooldown = NORMAL, 0.0, c.cooldown_s

    if self.state == RECOVERY:
      alpha = 0.0
    elif self.state == BLEND:
      alpha = min(1.0, self.t_state / max(c.blend_s, 1e-9))
    else:
      alpha = 1.0
    return SwitchOutput(
      state=self.state, alpha=alpha, triggered=triggered, reset_policy=reset_policy, reason=reason,
      timed_out=self.state == RECOVERY and self.t_state > c.max_recovery_s,
      tilt_deg=math.degrees(tilt), tilt_rate_deg_s=math.degrees(rate))

  @staticmethod
  def blend(recovery_value, normal_value, alpha: float):
    """Mix joint targets (or kp / kd) of the two controllers: alpha = weight of normal."""
    return (1.0 - alpha) * np.asarray(recovery_value) + alpha * np.asarray(normal_value)
