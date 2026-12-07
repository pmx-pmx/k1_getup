"""Booster K1 getup environment configuration.

Port of the Booster T1 getup task (mjlab_playground) to the K1, following the setup B-Human
used for their fast K1 getup policy (trained with an adjusted mjlab playground):
  - actor inputs: gyro(3), projected gravity(3), joint pos - standing pose(22),
    joint vel * 0.1(22), last action(22) = 72
  - action: clipped to +-3 (rl_cfg.clip_actions), joint target = current joint position + action
    (scale 1.0, no 0.6 as in the T1 task; B-Human's GetUpEngine.cpp adds the clipped output
    directly to the measured joint angles), 50 Hz
  - motor gains: B-Human's "low" set used for the fast getup (see k1_constants)
  - standing pose = B-Human's fast-getup offset (see k1_constants.HOME_KEYFRAME)

Power handling (v3, after run 2026-11-18_20-08-53): the T1-style power termination curriculum
(1900 W -> 450 W from iteration 900) ended every getup attempt at the first policy step, so
success dropped from ~100 % to only the standing starts. It is replaced by a soft penalty on
positive mechanical power (B-Human's slow-getup style), ramped up from iteration 900. A fixed
10 kW termination stays as a guard against simulation blow-ups only.
Power is computed in joint space (qfrc_actuator * joint_vel). The base task's energy
termination multiplies actuator_force (actuator order) by joint_vel (joint order), which do not
line up for the K1, whose actuators are grouped by joint type.
"""

from __future__ import annotations

import torch
from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_playground.asset_zoo.robots.booster_k1.k1_constants import (
  STANDING_HEAD_HEIGHT,
  STANDING_TRUNK_HEIGHT,
  get_k1_robot_cfg,
)
from mjlab_playground.getup import mdp
from mjlab_playground.getup.config.k1.push import (
  DEFAULT_TYPE_WEIGHTS,
  DISTURBANCES,
  MAX_FORCE_N,
  event_param_curriculum,
  push_robot,
)
from mjlab_playground.getup.getup_env_cfg import make_getup_env_cfg
from mjlab_playground.getup.mdp.actions import SettleRelativeJointPositionActionCfg
from mjlab_playground.getup.mdp.rewards import _is_at_desired_height, _is_upright

# Slightly below the computed standing heights so the targets are reachable.
_TORSO_HEIGHT = round(STANDING_TRUNK_HEIGHT - 0.004, 3)  # 0.540
_HEAD_HEIGHT = round(STANDING_HEAD_HEIGHT - 0.004, 3)  # 0.788
_DEFAULT_ASSET_CFG = SceneEntityCfg("robot")

_SETTLE_STEPS = (
  50  # 1 s at 50 Hz: robot lands and comes to rest before the policy acts.
)


def positive_mechanical_power(
  env: ManagerBasedRlEnv, asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG
) -> torch.Tensor:
  """Sum over joints of max(tau * qdot, 0) in W (only positive work; braking is free)."""
  asset = env.scene[asset_cfg.name]
  power = asset.data.qfrc_actuator * asset.data.joint_vel
  return torch.sum(torch.clamp(power, min=0.0), dim=-1)


def mechanical_power_termination(
  env: ManagerBasedRlEnv,
  threshold: float = float("inf"),
  settle_steps: int = 0,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
) -> torch.Tensor:
  """Safety guard: terminate when sum |tau * qdot| (joint space) exceeds `threshold` W."""
  asset = env.scene[asset_cfg.name]
  power = torch.sum(torch.abs(asset.data.qfrc_actuator * asset.data.joint_vel), dim=-1)
  past_settle = env.episode_length_buf > settle_steps
  return past_settle & (power > threshold)


class peak_positive_power:
  """Per-episode peak of positive mechanical power (W), reported at episode end."""

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    self._peak = torch.zeros(env.num_envs, device=env.device)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    self._peak[slice(None) if env_ids is None else env_ids] = 0.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    settle_steps: int = _SETTLE_STEPS,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    power = positive_mechanical_power(env, asset_cfg)
    active = env.episode_length_buf >= settle_steps
    self._peak = torch.where(active, torch.maximum(self._peak, power), self._peak)
    return self._peak


class fallen_getup_stats:
  """Getup statistics over episodes that START FALLEN only.

  The training config starts 40 % of episodes standing; those count as "stood up" at t = 0
  in getup_success and hide the real getup rate. This term tracks, per episode, the time from
  the end of the settle window (policy takes over = "fall detected" on the robot) to the first
  moment the robot is upright at standing height, and at episode end writes into the log:

    Episode_Metrics/fallen_success          stood up at all (fallen starts only)
    Episode_Metrics/fallen_within_1s        stood up within 1 s
    Episode_Metrics/fallen_within_2_5s      stood up within 2.5 s
    Episode_Metrics/fallen_time_to_stand_s  mean time to stand of the successful ones

  Targets: within_1s >= 0.5 (median <= 1 s), within_2_5s >= 0.9 (P90 <= 2.5 s).
  The term's own value (Episode_Metrics/fallen_tracker) is not meaningful; ignore it.
  """

  _KEYS = (
    "fallen_success",
    "fallen_within_1s",
    "fallen_within_2_5s",
    "fallen_time_to_stand_s",
  )

  def __init__(self, cfg: MetricsTermCfg, env: ManagerBasedRlEnv):
    self._env = env
    self._settle_steps = int(cfg.params.get("settle_steps", _SETTLE_STEPS))
    self._stood_at = torch.full((env.num_envs,), -1.0, device=env.device)
    # Copy of this episode's "started fallen" flag, refreshed every step. At reset time
    # extras["settle_mask"] already holds the NEW episode's flag (mjlab runs the reset events
    # before the metrics reset), so the ended episode's flag must come from this copy.
    self._started_fallen = torch.zeros(
      env.num_envs, dtype=torch.bool, device=env.device
    )
    # Always log every key (with the latest value) so the logger never sees missing keys.
    self._last = {
      f"Episode_Metrics/{k}": torch.tensor(0.0, device=env.device) for k in self._KEYS
    }

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    extras = getattr(self._env, "extras", None) or {}
    log = extras.get("log")
    if log is not None:
      reached_policy = self._env.episode_length_buf[ids] > self._settle_steps
      fallen = self._started_fallen[ids] & reached_policy
      stood_at = self._stood_at[ids][fallen]
      if stood_at.numel() > 0:
        stood = stood_at >= 0
        self._last["Episode_Metrics/fallen_success"] = stood.float().mean()
        self._last["Episode_Metrics/fallen_within_1s"] = (
          (stood & (stood_at <= 1.0)).float().mean()
        )
        self._last["Episode_Metrics/fallen_within_2_5s"] = (
          (stood & (stood_at <= 2.5)).float().mean()
        )
        if stood.any():
          self._last["Episode_Metrics/fallen_time_to_stand_s"] = stood_at[stood].mean()
      log.update(self._last)
    self._stood_at[ids] = -1.0

  def __call__(
    self,
    env: ManagerBasedRlEnv,
    desired_height: float,
    height_tolerance: float = 0.02,
    orientation_threshold: float = 0.05,
    settle_steps: int = _SETTLE_STEPS,
    asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  ) -> torch.Tensor:
    asset = env.scene[asset_cfg.name]
    mask = env.extras.get("settle_mask")
    if mask is not None:
      self._started_fallen.copy_(mask)
    standing = (
      _is_upright(asset, orientation_threshold)
      * _is_at_desired_height(asset, desired_height, height_tolerance)
    ).bool()
    elapsed = (env.episode_length_buf - settle_steps).clamp(min=0).float() * env.step_dt
    first = standing & (self._stood_at < 0)
    self._stood_at[first] = elapsed[first]
    return (self._stood_at >= 0).float()


def booster_k1_getup_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Create Booster K1 getup task configuration."""
  cfg = make_getup_env_cfg()

  cfg.scene.entities = {"robot": get_k1_robot_cfg()}

  # Joint velocity scaled by 0.1 in the actor/critic input (as in B-Human's deployment code).
  # Noise (+-1.5 rad/s) is applied before the scale.
  cfg.observations["actor"].terms["joint_vel"].scale = 0.1
  cfg.observations["critic"].terms["joint_vel"].scale = 0.1

  # Self-collision sensor.
  self_collision_cfg = ContactSensorCfg(
    name="self_collision",
    primary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
    secondary=ContactMatch(mode="subtree", pattern="Trunk", entity="robot"),
    fields=("found", "force"),
    reduce="none",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (self_collision_cfg,)

  cfg.rewards["self_collisions"] = RewardTermCfg(
    func=mdp.self_collision_cost,
    weight=-0.1,
    params={"sensor_name": self_collision_cfg.name},
  )

  # Trunk (pelvis) height + head height. The K1 has no separate waist body (T1 uses its
  # waist); the head term plays the same role: it prevents the "sitting / kneeling with an
  # upright trunk" local minimum where the trunk is raised but the robot never stands.
  cfg.rewards["torso_height"].params["desired_height"] = _TORSO_HEIGHT
  cfg.rewards["torso_height"].params["asset_cfg"] = SceneEntityCfg(
    "robot", body_names=("Trunk",)
  )
  cfg.rewards["head_height"] = RewardTermCfg(
    func=mdp.height_reward,
    weight=1.0,
    params={
      "desired_height": _HEAD_HEIGHT,
      "asset_cfg": SceneEntityCfg("robot", body_names=("Head_2",)),
    },
  )

  # Per-joint posture std (all 22 joints must be covered): tight hips, medium knees and
  # ankles, loose arms.
  cfg.rewards["posture"].params["std"] = {
    r".*_Hip_Roll": 0.08,
    r".*_Hip_Yaw": 0.08,
    r".*_Hip_Pitch": 0.12,
    r".*_Knee_Pitch": 0.15,
    r".*_Ankle_Pitch": 0.2,
    r".*_Ankle_Roll": 0.2,
    r"Head_(Yaw|Pitch)": 0.15,
    r".*_(Shoulder|Elbow)_.*": 0.5,
  }

  # Success metrics (root = Trunk).
  # getup_success counts the 40 % standing starts too; read the fallen_* keys instead.
  cfg.metrics["getup_success"].params["desired_height"] = _TORSO_HEIGHT
  cfg.metrics["fallen_tracker"] = MetricsTermCfg(
    func=fallen_getup_stats,
    reduce="last",
    params={"desired_height": _TORSO_HEIGHT, "settle_steps": _SETTLE_STEPS},
  )
  # Power monitoring (W): mean and per-episode peak of positive mechanical power.
  cfg.metrics["positive_power_mean_w"] = MetricsTermCfg(func=positive_mechanical_power)
  cfg.metrics["positive_power_peak_w"] = MetricsTermCfg(
    func=peak_positive_power, reduce="last", params={"settle_steps": _SETTLE_STEPS}
  )

  # Soft power penalty (weight ramped by the curriculum below; 0 while learning to get up).
  cfg.rewards["positive_power"] = RewardTermCfg(
    func=positive_mechanical_power, weight=0.0
  )

  cfg.viewer.body_name = "Trunk"

  cfg.events["base_com"].params["asset_cfg"] = SceneEntityCfg(
    "robot", body_names=("Trunk",)
  )

  # Sliding friction randomization for all collision geoms. (The T1 task also randomizes
  # spin/roll friction of its condim-6 foot spheres; the K1 foot is a single condim-3 mesh.)
  cfg.events["geom_friction_slide"] = EventTermCfg(
    mode="startup",
    func=envs_mdp.dr.geom_friction,
    params={
      "asset_cfg": SceneEntityCfg("robot", geom_names=(".*_collision",)),
      "operation": "abs",
      "axes": [0],
      "ranges": (0.3, 1.5),
      "shared_random": True,
    },
  )

  # Dropped from 0.6 m with random orientation / joint angles (K1 standing trunk ~0.54 m).
  cfg.events["reset_fallen_or_standing"].params["fall_height"] = 0.6

  assert isinstance(cfg.actions["joint_pos"], SettleRelativeJointPositionActionCfg)
  cfg.actions["joint_pos"].settle_steps = _SETTLE_STEPS
  # B-Human fast getup: target = measured joint pos + clip(action, -3, 3); clipping is done by
  # the RL wrapper (rl_cfg.clip_actions = 3.0), so the last-action observation is the clipped value.
  cfg.actions["joint_pos"].scale = 1.0
  # Power is no longer a hard limit: only a 10 kW guard against simulation blow-ups remains
  # (a normal getup stays far below it). No curriculum touches this threshold.
  cfg.terminations["energy"].func = mechanical_power_termination
  cfg.terminations["energy"].params = {
    "threshold": 10_000.0,
    "settle_steps": _SETTLE_STEPS,
  }

  # Smoothness schedule as in the T1. Power: soft penalty ramped from iteration 900 instead of
  # the T1's termination thresholds. At -1e-3, 1000 W of positive power costs 1 reward/s
  # (a standing robot earns up to ~4 reward/s), so standing up stays clearly worth it.
  cfg.curriculum = {
    "action_rate_weight": CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": "action_rate_l2",
        "stages": [
          {"step": 0, "weight": -0.01},
          {"step": 600 * 24, "weight": -0.05},
          {"step": 900 * 24, "weight": -0.08},
          {"step": 1200 * 24, "weight": -0.1},
        ],
      },
    ),
    "joint_vel_weight": CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": "joint_vel_l2",
        "stages": [
          {"step": 0, "weight": 0.0},
          {"step": 900 * 24, "weight": -0.005},
          {"step": 1200 * 24, "weight": -0.008},
          {"step": 1500 * 24, "weight": -0.01},
        ],
      },
    ),
    "power_weight": CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={
        "reward_name": "positive_power",
        "stages": [
          {"step": 0, "weight": 0.0},
          {"step": 900 * 24, "weight": -5e-4},
          {"step": 1200 * 24, "weight": -1e-3},
          {"step": 1500 * 24, "weight": -1.5e-3},
        ],
      },
    ),
  }

  if play:
    cfg.observations["actor"].enable_corruption = False
    cfg.events["reset_fallen_or_standing"].params["fall_probability"] = 1.0

  return cfg


# Push training (approach A). Pushes start at iteration 3000, i.e. right away when resuming
# from a model_2999 of the getup run (the step counter is restored from the checkpoint), or
# after 3000 getup-only iterations when training from scratch.
_PUSH_START_ITER = 3000


def booster_k1_getup_push_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  """Getup task + push episodes: one policy keeps balance after a push or gets up after a fall."""
  cfg = booster_k1_getup_env_cfg(play=False)

  # 8 s episodes (getup task: 6 s) so a push late in the episode still leaves >= 2.5 s to
  # recover or get up. Drop starts stay at 60 %, so the getup skill keeps being trained.
  # Disturbances modelled on soccer contacts (push.DISTURBANCES): foot trips 30 %, leg 20 %,
  # body 30 %, arm 10 %, head 10 %; random contact point, direction and duration.
  cfg.episode_length_s = 8.0
  cfg.events["push"] = EventTermCfg(
    func=push_robot,
    mode="step",
    params={
      "push_probability": 0.0,  # set by the curriculum
      "size_range": (0.2, 0.6),  # m/s equivalent, set by the curriculum
      "types": tuple(DISTURBANCES),
      "type_weights": dict(DEFAULT_TYPE_WEIGHTS),
      "max_force_n": MAX_FORCE_N,
      "earliest_s": (1.5, 4.5),
      "stable_s": 0.3,
      "min_time_left_s": 2.5,
      "push_type": "force",
      "desired_height": _TORSO_HEIGHT,
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )
  it = 24  # env steps per iteration (rl_cfg.num_steps_per_env)
  s0 = _PUSH_START_ITER
  cfg.curriculum["push_strength"] = CurriculumTermCfg(
    func=event_param_curriculum,
    params={
      "event_name": "push",
      "stages": [
        {"step": 0, "params": {"push_probability": 0.0, "size_range": (0.2, 0.6)}},
        {
          "step": s0 * it,
          "params": {"push_probability": 0.6, "size_range": (0.2, 0.6)},
        },
        {"step": (s0 + 300) * it, "params": {"size_range": (0.2, 0.9)}},
        {"step": (s0 + 700) * it, "params": {"size_range": (0.2, 1.2)}},
        {"step": (s0 + 1100) * it, "params": {"size_range": (0.2, 1.5)}},
      ],
    },
  )

  if play:
    # Every robot starts standing and is pushed once, 1.5-2 s in, at a fixed size.
    # (No push curriculum in play: the restored step counter would override these values.)
    cfg.observations["actor"].enable_corruption = False
    cfg.events["reset_fallen_or_standing"].params["fall_probability"] = 0.0
    cfg.events["push"].params.update(
      push_probability=1.0, size_range=(1.0, 1.0), earliest_s=(1.5, 2.0)
    )
    cfg.curriculum.pop("push_strength")

  return cfg
