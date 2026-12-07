"""Soccer-field conditions for the robust recovery task (RoboCup 3v3 and similar).

What a fall on a soccer field has that a fall on an empty plane does not:

  ball            a free sphere near the robot: the robot may fall onto it, lie next to it,
                  step on it while standing up, or kick it away (ball_entity_cfg + place_props)
  obstacle        another robot's legs / a goal post: a static vertical capsule close to the
                  robot that blocks some getup motions (obstacle_entity_cfg + place_props)
  bumps           opponents keep playing while the robot gets up: short shoves on trunk, legs
                  or arms while it is NOT standing (push_robot_robust, at most `max_bumps`)
  turf            artificial turf is softer than the rigid plane: contact time constant of
                  the robot geoms randomized (geom_solref_timeconst); friction is already
                  randomized in the getup task

The ball size / mass defaults are those of a size-1 to size-3 soccer ball (r = 0.075-0.11 m,
0.15-0.45 kg); set them to your league's ball. The props live in every env's world; when they
are not used in an episode they are parked out of reach.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import mujoco
import torch
from mjlab.entity import EntityCfg
from mjlab.envs.mdp.dr._core import _randomize_model_field
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_playground.getup.config.k1.push import DisturbanceSampler, push_robot

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg

BALL_RADIUS = 0.09
BALL_MASS = 0.3
OBSTACLE_RADIUS = 0.05
OBSTACLE_HALF_LEN = 0.30
_PARK = 3.0  # m from the robot (ball) / below the floor (obstacle)


def _ball_spec(radius: float = BALL_RADIUS, mass: float = BALL_MASS) -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="ball")
  body.add_freejoint(name="ball_joint")
  body.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=(radius, 0, 0), mass=mass,
                rgba=(0.95, 0.95, 0.95, 1.0), friction=(0.6, 0.01, 0.005), condim=6, solref=(0.02, 1.0))
  return spec


def _obstacle_spec(radius: float = OBSTACLE_RADIUS, half_len: float = OBSTACLE_HALF_LEN) -> mujoco.MjSpec:
  spec = mujoco.MjSpec()
  body = spec.worldbody.add_body(name="obstacle", mocap=True)
  body.add_geom(name="obstacle_geom", type=mujoco.mjtGeom.mjGEOM_CAPSULE, size=(radius, half_len, 0),
                rgba=(0.2, 0.3, 0.8, 1.0), friction=(0.6, 0.005, 0.0001))
  return spec


def ball_entity_cfg(radius: float = BALL_RADIUS, mass: float = BALL_MASS) -> EntityCfg:
  return EntityCfg(spec_fn=lambda: _ball_spec(radius, mass),
                   init_state=EntityCfg.InitialStateCfg(pos=(_PARK, 0.0, radius), joint_pos=None))


def obstacle_entity_cfg() -> EntityCfg:
  return EntityCfg(spec_fn=_obstacle_spec,
                   init_state=EntityCfg.InitialStateCfg(pos=(0.0, 0.0, -_PARK), joint_pos=None))


class place_props:
  """Reset event (after the start-state event): put the ball and the obstacle near the robot
  with the given probabilities, else park them. The ball is put 0-0.45 m from the trunk for
  drops (they may land on it) and 0.3-0.7 m for the other starts; the obstacle 0.25-0.6 m away."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    self._has_ball = "ball" in env.scene.entities
    self._has_obstacle = "obstacle" in env.scene.entities

  def __call__(self, env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, ball_prob: float = 0.5,
               obstacle_prob: float = 0.3, ball_radius: float = BALL_RADIUS) -> None:
    dev = env.device
    ids = torch.arange(env.num_envs, device=dev) if env_ids is None else env_ids.long()
    k = len(ids)
    if k == 0:
      return
    robot = env.scene["robot"]
    base = robot.data.root_link_pos_w[ids].clone()
    start = env.extras.get("start_type")
    is_drop = (start[ids] == 0) if start is not None else torch.zeros(k, dtype=torch.bool, device=dev)

    def ring(lo, hi):
      r = lo + torch.rand(k, device=dev) * (hi - lo)
      a = (torch.rand(k, device=dev) * 2 - 1) * math.pi
      return torch.stack([r * torch.cos(a), r * torch.sin(a)], -1)

    if self._has_ball:
      ball = env.scene["ball"]
      use = torch.rand(k, device=dev) < ball_prob
      off = torch.where(is_drop[:, None], ring(0.0, 0.45), ring(0.3, 0.7))
      off = torch.where(use[:, None], off, torch.tensor([_PARK, 0.0], device=dev).expand(k, 2))
      pos = torch.cat([base[:, :2] + off, env.scene.env_origins[ids, 2:3] + ball_radius], -1)
      quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(k, 4)
      vel = torch.zeros(k, 6, device=dev)
      vel[:, :2] = torch.where(use[:, None], (torch.rand(k, 2, device=dev) * 2 - 1) * 0.5, 0.0)
      ball.write_root_state_to_sim(torch.cat([pos, quat, vel], -1), env_ids=ids)
    if self._has_obstacle:
      obs = env.scene["obstacle"]
      use = torch.rand(k, device=dev) < obstacle_prob
      off = ring(0.25, 0.6)
      z = torch.where(use, OBSTACLE_HALF_LEN + OBSTACLE_RADIUS, -_PARK)
      pos = torch.cat([base[:, :2] + off, (env.scene.env_origins[ids, 2] + z)[:, None]], -1)
      quat = torch.tensor([1.0, 0.0, 0.0, 0.0], device=dev).expand(k, 4)
      obs.write_mocap_pose_to_sim(torch.cat([pos, quat], -1), env_ids=ids)


class push_robot_robust(push_robot):
  """push_robot + "bumps" while the robot is down or getting up (not standing): at most
  `max_bumps` per episode, hazard `bump_rate_hz` per second, sizes `bump_size` (m/s equivalent,
  same scale as the pushes), types body / leg / arm. Starts only after the drop settle window."""

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    n, dev = env.num_envs, env.device
    self._bump_sampler = DisturbanceSampler(env, self._robot, ("body", "leg", "arm"),
                                            {"body": 0.5, "leg": 0.3, "arm": 0.2}, cfg.params["max_force_n"])
    self._bumps = torch.zeros(n, dtype=torch.long, device=dev)
    self._b_remaining = torch.zeros(n, dtype=torch.long, device=dev)
    self._b_body = torch.zeros(n, dtype=torch.long, device=dev)
    self._b_local = torch.zeros(n, 3, device=dev)
    self._b_force = torch.zeros(n, 3, device=dev)
    self._b_on = False

  def reset(self, env_ids=None) -> None:
    super().reset(env_ids)
    ids = slice(None) if env_ids is None else env_ids
    self._bumps[ids] = 0
    self._b_remaining[ids] = 0

  def _extra_wrench(self, env, standing, fallen):
    p = self._cfg.params
    rate, max_bumps = float(p.get("bump_rate_hz", 0.0)), int(p.get("max_bumps", 0))
    if rate > 0 and max_bumps > 0:
      settle = env.extras.get("settle_mask")
      acting = torch.ones_like(standing) if settle is None else ~(settle & (env.episode_length_buf <= 50))
      cand = (~standing & acting & (self._b_remaining == 0) & (self._bumps < max_bumps)
              & (torch.rand(self._n, device=self._dev) < rate * self._dt))
      if bool(cand.any()):
        ids = cand.nonzero().squeeze(-1)
        lo, hi = p.get("bump_size", (0.1, 0.4))
        size = torch.rand(len(ids), device=self._dev) * (hi - lo) + lo
        d = self._bump_sampler.sample(ids, size)
        self._b_body[ids], self._b_local[ids], self._b_force[ids] = d["body"], d["local"], d["force"]
        self._b_remaining[ids] = d["steps"]
        self._bumps[ids] += 1
    active = self._b_remaining > 0
    if not bool(active.any()):
      if self._b_on:  # clear the last bump once
        self._b_on = False
        z = torch.zeros(self._n, self._robot.num_bodies, 3, device=self._dev)
        return z, z.clone()
      return None
    a = active.nonzero().squeeze(-1)
    out = self._bump_sampler.wrench(a, self._b_body[a], self._b_local[a], self._b_force[a])
    self._b_remaining = (self._b_remaining - 1).clamp(min=0)
    self._b_on = True
    return out

  def __call__(self, env, env_ids, *args, bump_rate_hz: float = 0.0, max_bumps: int = 0,
               bump_size: tuple[float, float] = (0.1, 0.4), **kwargs) -> None:
    del bump_rate_hz, max_bumps, bump_size  # read from cfg.params in _extra_wrench
    super().__call__(env, env_ids, *args, **kwargs)


@requires_model_fields("geom_solref")
def geom_solref_timeconst(env: ManagerBasedRlEnv, env_ids: torch.Tensor | None, ranges: tuple[float, float],
                          asset_cfg: SceneEntityCfg = SceneEntityCfg("robot", geom_names=(".*_collision",))) -> None:
  """Contact softness: time constant (solref[0]) of the robot's collision geoms (they have
  priority over the floor, so this sets the robot-floor contact). Rigid floor ~0.01 s; turf softer."""
  _randomize_model_field(env, env_ids, "geom_solref", entity_type="geom", ranges=ranges, distribution="uniform",
                         operation="abs", asset_cfg=asset_cfg, axes=[0], shared_random=True,
                         default_axes=[0], valid_axes=[0, 1])
