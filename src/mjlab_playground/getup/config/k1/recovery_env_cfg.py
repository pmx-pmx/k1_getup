"""Route B task: unified recovery policy for the K1 (Mjlab-Recovery-Flat-Booster-K1).

= getup + push task (env_cfgs.booster_k1_getup_push_env_cfg) with handover start states:

  start types   drop 25 %, stand 15 %, walk 12 %, run 8 %, kick 12 %, fall 18 %, bank 10 %
                (bank = states recorded from your own controller; its share goes to the other
                types while no bank file is given). Set K1_HANDOVER_BANK=<file.npz>[:<file2.npz>]
                to add recorded states (recovery.HandoverRecorder).
  pushes        only in drop / stand episodes (handover episodes are already disturbed)
  rewards       getup rewards + fall_event (-100 once per fall, ~ -2 reward), head_trunk_impact
                (-30 per kN above 300 N on head / trunk), calm_standing (+1), posture only when calm
  curriculum    handover difficulty 0.3 (iteration 3000) -> 0.5 (3300) -> 0.75 (3700) -> 1.0 (4100);
                push curriculum as in the push task
  statistics    Episode_Metrics/rec_* (recovery.recovery_stats)

Same observations / actions / gains as the getup policy (72 inputs, +-3 relative targets, low
gains), so training can resume from the getup model_2999.
"""

from __future__ import annotations

import os

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.metrics_manager import MetricsTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg

from mjlab_playground.getup.config.k1.env_cfgs import (
  _PUSH_START_ITER,
  _SETTLE_STEPS,
  _TORSO_HEIGHT,
  booster_k1_getup_push_env_cfg,
)
from mjlab_playground.getup.config.k1.push import event_param_curriculum
from mjlab_playground.getup.config.k1.recovery import (
  DEFAULT_START_WEIGHTS,
  calm_gated_posture_reward,
  calm_standing_reward,
  fall_event_penalty,
  ground_impact_penalty,
  recovery_stats,
  reset_recovery_start,
)


def _bank_paths() -> tuple[str, ...]:
  return tuple(p for p in os.environ.get("K1_HANDOVER_BANK", "").split(os.pathsep) if p)


def booster_k1_recovery_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = booster_k1_getup_push_env_cfg(play=False)

  # Start states: getup starts + handover states (procedural + recorded).
  del cfg.events["reset_fallen_or_standing"]
  cfg.events["reset_recovery_start"] = EventTermCfg(
    func=reset_recovery_start,
    mode="reset",
    params={
      "start_weights": dict(DEFAULT_START_WEIGHTS),
      "difficulty": 0.3,  # raised by the curriculum
      "fall_height": 0.6,
      "velocity_range": 0.5,
      "bank_paths": _bank_paths(),
      "procedural_per_mode": 20000,
      "seed": 0,
      "asset_cfg": SceneEntityCfg("robot"),
    },
  )
  cfg.events["push"].params["allowed_start_types"] = ("drop", "stand")

  # Ground contact of head and trunk (all physics substeps of a step) for the impact penalty.
  impact = ContactSensorCfg(
    name="head_trunk_ground",
    primary=ContactMatch(mode="body", pattern=("Head_2", "Trunk"), entity="robot"),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found", "force"),
    reduce="netforce",
    num_slots=1,
    history_length=4,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (impact,)

  cfg.rewards["fall_event"] = RewardTermCfg(
    func=fall_event_penalty, weight=-100.0, params={"desired_height": _TORSO_HEIGHT}
  )
  cfg.rewards["head_trunk_impact"] = RewardTermCfg(
    func=ground_impact_penalty,
    weight=-30.0,
    params={
      "sensor_name": impact.name,
      "threshold_n": 300.0,
      "scale_n": 1000.0,
      "settle_steps": _SETTLE_STEPS,
    },
  )
  cfg.rewards["calm_standing"] = RewardTermCfg(
    func=calm_standing_reward, weight=1.0, params={"desired_height": _TORSO_HEIGHT}
  )
  cfg.rewards["posture"].func = calm_gated_posture_reward
  cfg.rewards["posture"].params.update(max_speed=0.3, max_omega=1.0)

  cfg.metrics["recovery_tracker"] = MetricsTermCfg(
    func=recovery_stats, reduce="last", params={"desired_height": _TORSO_HEIGHT}
  )

  it, s0 = 24, _PUSH_START_ITER
  cfg.curriculum["handover_difficulty"] = CurriculumTermCfg(
    func=event_param_curriculum,
    params={
      "event_name": "reset_recovery_start",
      "stages": [
        {"step": 0, "params": {"difficulty": 0.3}},
        {"step": (s0 + 300) * it, "params": {"difficulty": 0.5}},
        {"step": (s0 + 700) * it, "params": {"difficulty": 0.75}},
        {"step": (s0 + 1100) * it, "params": {"difficulty": 1.0}},
      ],
    },
  )

  if play:
    # Every robot starts from a handover state (walk / run / kick / fall), no pushes.
    # (No curricula in play: the restored step counter would override these values.)
    cfg.observations["actor"].enable_corruption = False
    cfg.events["reset_recovery_start"].params["start_weights"] = {
      "walk": 1.0,
      "run": 1.0,
      "kick": 1.0,
      "fall": 1.0,
    }
    cfg.events["reset_recovery_start"].params["difficulty"] = 0.8
    cfg.events["reset_recovery_start"].params["procedural_per_mode"] = 2000
    cfg.events["push"].params["push_probability"] = 0.0
    cfg.curriculum.pop("push_strength")
    cfg.curriculum.pop("handover_difficulty")

  return cfg
