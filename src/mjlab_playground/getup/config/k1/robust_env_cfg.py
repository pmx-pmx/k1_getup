"""Robust, handoff-ready recovery task for the K1 (Mjlab-Recovery-Robust-Flat-Booster-K1).

= route B recovery task (recovery_env_cfg) + the components below, each switchable for ablations
(RobustOptions; separate task ids are registered for the main ablations, see __init__.py):

  replay     Fall-State Replay (fall_replay.py): falls produced during training are harvested on
             the GPU (at impact and at rest) and replayed as "replay" starts, drawn with
             failure-prioritized level replay (hard states come back until solved)
  handoff    Handoff-ready getup (handoff.py): stance, flat/loaded feet, readiness bonus,
             rise-time bonus; posture reward of the getup task kept (calm-gated)
  heading    Task-aware getup: heading command observation (cos e, sin e, active) + alignment
             reward once standing (face the ball). Changes the actor input 72 -> 75: warm-start
             from a 72-input checkpoint with expand_checkpoint.py
  clutter    Soccer field: ball and obstacle props near the robot, bumps while getting up,
             turf-like contact softness (clutter.py)
  dr_plus    Wider sim-to-real randomization: PD gains +-15 % / +-20 %, torque limits -15..+5 %,
             link mass/inertia (pseudo-inertia) and COM
  privileged Critic also sees body heights (trunk, head, hands, feet) and the heading command
  fall_exempt  no fall penalty for "fall" starts (they begin past the point of no return; the
             penalty there was unavoidable reward noise: rec_fell_fall = 1.0 in the route B run)

Curriculum (iterations; resume from the route B model_4998 -> starts at 5000):
  heading weight 0 -> 0.25 (5000) -> 0.5 (5300); clutter probabilities and bumps ramp 5000 -> 5600.
Same action space and gains as the getup / route B policies.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, fields

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.observation_manager import ObservationTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg

from mjlab_playground.getup import mdp
from mjlab_playground.getup.config.k1.clutter import (
  ball_entity_cfg,
  geom_solref_timeconst,
  obstacle_entity_cfg,
  place_props,
  push_robot_robust,
)
from mjlab_playground.getup.config.k1.env_cfgs import _SETTLE_STEPS, _TORSO_HEIGHT
from mjlab_playground.getup.config.k1.fall_replay import harvest_fall_states, reset_robust_start
from mjlab_playground.getup.config.k1.handoff import (
  GetupHeadingCommand,
  feet_flat_reward,
  handoff_ready_reward,
  heading_alignment_reward,
  heading_command_obs,
  privileged_body_heights,
  rise_time_bonus,
  robust_stats,
  stance_reward,
)
from mjlab_playground.getup.config.k1.push import event_param_curriculum
from mjlab_playground.getup.config.k1.recovery_env_cfg import booster_k1_recovery_env_cfg

ROBUST_START_ITER = 5000  # route B run ended at 4998
_IT = 24  # env steps per iteration

ROBUST_START_WEIGHTS = {"drop": 0.15, "stand": 0.10, "walk": 0.10, "run": 0.07, "kick": 0.10,
                        "fall": 0.13, "bank": 0.10, "replay": 0.25}


@dataclass
class RobustOptions:
  replay: bool = True
  handoff: bool = True
  heading: bool = True
  clutter: bool = True
  dr_plus: bool = True
  privileged: bool = True
  fall_exempt: bool = True

  @classmethod
  def from_env(cls, **overrides) -> RobustOptions:
    """Defaults, then K1_ROBUST_ABLATE="replay,clutter" (comma separated) switches parts off."""
    opts = cls(**overrides)
    for name in filter(None, os.environ.get("K1_ROBUST_ABLATE", "").split(",")):
      if name.strip() not in {f.name for f in fields(cls)}:
        raise ValueError(f"K1_ROBUST_ABLATE: unknown component {name!r}")
      setattr(opts, name.strip(), False)
    return opts


def booster_k1_robust_env_cfg(play: bool = False, opts: RobustOptions | None = None) -> ManagerBasedRlEnvCfg:
  opts = opts or RobustOptions.from_env()
  cfg = booster_k1_recovery_env_cfg(play=False)
  s0 = ROBUST_START_ITER

  # --- start states: route B starts (+ replay) ---
  ev = cfg.events.pop("reset_recovery_start")
  weights = dict(ROBUST_START_WEIGHTS)
  if not opts.replay:
    weights.pop("replay")
  ev.func = reset_robust_start
  ev.params.update(start_weights=weights, difficulty=1.0, replay_capacity=16384, replay_min_fill=2048,
                   replay_temperature=0.3, replay_staleness=0.2)
  # Reset events run in insertion order: start state first, then heading and props.
  events = {"reset_recovery_start": ev}
  events.update(cfg.events)
  cfg.events = events
  cfg.curriculum.pop("handover_difficulty")  # stays at 1.0 (reached at iteration 4100)
  if opts.replay:
    cfg.events["harvest_fall_states"] = EventTermCfg(
      func=harvest_fall_states, mode="step",
      params={"desired_height": _TORSO_HEIGHT, "keep_prob": 0.5, "rest_s": 0.3, "include_drops": False})

  if opts.fall_exempt:
    cfg.rewards["fall_event"].params["exempt_start_types"] = ("fall",)

  # --- handoff-ready getup ---
  if opts.handoff:
    h = {"desired_height": _TORSO_HEIGHT}
    cfg.rewards["stance"] = RewardTermCfg(func=stance_reward, weight=0.5, params=dict(h))
    cfg.rewards["feet_flat"] = RewardTermCfg(func=feet_flat_reward, weight=0.3, params=dict(h))
    cfg.rewards["handoff_ready"] = RewardTermCfg(func=handoff_ready_reward, weight=1.0, params=dict(h))
    cfg.rewards["rise_time_bonus"] = RewardTermCfg(
      func=rise_time_bonus, weight=10.0, params={**h, "tau_s": 1.0, "settle_steps": _SETTLE_STEPS})
  cfg.metrics["robust_tracker"] = MetricsTermCfg(
    func=robust_stats, reduce="last", params={"desired_height": _TORSO_HEIGHT, "settle_steps": _SETTLE_STEPS})

  # --- heading command (task-aware getup) ---
  if opts.heading:
    cfg.events["heading_command"] = EventTermCfg(func=GetupHeadingCommand, mode="reset", params={"active_prob": 0.7})
    cfg.observations["actor"].terms["heading_cmd"] = ObservationTermCfg(func=heading_command_obs)
    cfg.observations["critic"].terms["heading_cmd"] = ObservationTermCfg(func=heading_command_obs)
    cfg.rewards["heading_alignment"] = RewardTermCfg(
      func=heading_alignment_reward, weight=0.0, params={"desired_height": _TORSO_HEIGHT, "std": 0.5})
    cfg.curriculum["heading_weight"] = CurriculumTermCfg(
      func=mdp.reward_curriculum,
      params={"reward_name": "heading_alignment", "stages": [
        {"step": 0, "weight": 0.0}, {"step": s0 * _IT, "weight": 0.25}, {"step": (s0 + 300) * _IT, "weight": 0.5}]})

  # --- privileged critic ---
  if opts.privileged:
    cfg.observations["critic"].terms["body_heights"] = ObservationTermCfg(func=privileged_body_heights)

  # --- soccer field ---
  push = cfg.events["push"]
  push.func = push_robot_robust
  push.params.update(bump_rate_hz=0.0, max_bumps=0, bump_size=(0.1, 0.4))
  if opts.clutter:
    cfg.scene.entities["ball"] = ball_entity_cfg()
    cfg.scene.entities["obstacle"] = obstacle_entity_cfg()
    cfg.events["place_props"] = EventTermCfg(
      func=place_props, mode="reset", params={"ball_prob": 0.0, "obstacle_prob": 0.0})
    cfg.events["turf_softness"] = EventTermCfg(
      func=geom_solref_timeconst, mode="startup", params={"ranges": (0.01, 0.03)})
    cfg.curriculum["clutter"] = CurriculumTermCfg(
      func=event_param_curriculum,
      params={"event_name": "place_props", "stages": [
        {"step": 0, "params": {"ball_prob": 0.0, "obstacle_prob": 0.0}},
        {"step": s0 * _IT, "params": {"ball_prob": 0.25, "obstacle_prob": 0.15}},
        {"step": (s0 + 600) * _IT, "params": {"ball_prob": 0.5, "obstacle_prob": 0.3}}]})
    cfg.curriculum["bumps"] = CurriculumTermCfg(
      func=event_param_curriculum,
      params={"event_name": "push", "stages": [
        {"step": 0, "params": {"bump_rate_hz": 0.0, "max_bumps": 0}},
        {"step": s0 * _IT, "params": {"bump_rate_hz": 0.15, "max_bumps": 1, "bump_size": (0.1, 0.3)}},
        {"step": (s0 + 600) * _IT, "params": {"bump_rate_hz": 0.3, "max_bumps": 2, "bump_size": (0.1, 0.5)}}]})

  # --- wider sim-to-real randomization ---
  if opts.dr_plus:
    cfg.events["pd_gains"] = EventTermCfg(
      func=envs_mdp.dr.pd_gains, mode="startup",
      params={"kp_range": (0.85, 1.15), "kd_range": (0.8, 1.2), "asset_cfg": SceneEntityCfg("robot")})
    cfg.events["effort_limits"] = EventTermCfg(
      func=envs_mdp.dr.effort_limits, mode="startup",
      params={"effort_limit_range": (0.85, 1.05), "asset_cfg": SceneEntityCfg("robot")})
    cfg.events["link_inertia"] = EventTermCfg(
      func=envs_mdp.dr.pseudo_inertia, mode="startup",
      params={"alpha_range": (-0.05, 0.05), "asset_cfg": SceneEntityCfg("robot", body_names=(".*",))})

  if play:
    cfg.observations["actor"].enable_corruption = False
    for key in [k for k in cfg.curriculum if k not in ("action_rate_weight", "joint_vel_weight", "power_weight")]:
      cfg.curriculum.pop(key)
    cfg.events["push"].params["push_probability"] = 0.0
    if opts.clutter:
      cfg.events["place_props"].params.update(ball_prob=0.5, obstacle_prob=0.3)
    if opts.heading:
      cfg.rewards["heading_alignment"].weight = 0.5
    cfg.events["reset_recovery_start"].params["procedural_per_mode"] = 2000

  return cfg
