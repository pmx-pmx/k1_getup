"""Fall-State Replay with failure-prioritized sampling (FSR), the robust task's start-state engine.

Problem. The getup skill is normally trained from "drops": a random orientation and uniformly
random joint angles at 0.6 m, left to settle for 1 s. Those lying states are physically valid
but are NOT the states a soccer robot actually ends up in: a real fall happens while walking,
kicking or being shoved, with the policy's own protective reaction (arms out, knees bent), and
ends prone / supine / on the side / sitting / kneeling, often still rolling. The getup policy is
then evaluated on a state distribution it has rarely seen.

Idea. Let the simulator produce the real distribution. Every fall that happens during training
(pushes, walk / run / kick handovers, falling starts, falls during a getup) is a sample of the
deployment distribution of fallen states under the CURRENT policy. Harvest them on the GPU at two
moments of each fall:

  impact   the step the fall is detected (trunk < 0.30 m or tilt > 60 deg): still moving,
           trains the "react while still falling" part of the getup
  rest     the robot has lain still for `rest_s` (|omega| < 1.5 rad/s, |v| < 0.4 m/s):
           the classic getup start, but with realistic limb configurations

and replay them as a start type ("replay") of the next episodes. Replay starts are timed from
the first step, without the drop's 1 s settle (the robot acts immediately, as on the real robot
right after fall detection).

Prioritization (failure-prioritized level replay). Each slot keeps a score = how badly the
policy did the last time it started from it:
    score = 1                               never stood up in the episode
    score = min(1, time_to_stand / t_ref)   stood up (t_ref = 2.5 s, the P90 target)
Slots are drawn with probability  (1 - mix) * rank_priority(score) + mix * staleness,
rank priority h_i = 1 / rank_i ** (1 / temperature) (Jiang et al., "Prioritized Level Replay",
2021) so hard fall states come back until they are solved, while staleness (steps since last
drawn) keeps easy ones from being forgotten. New slots enter with score 1 (unseen = hard).

The buffer is a fixed-size ring on the GPU (no host round trips). States are stored with the
heading removed and replayed with a random heading (yaw invariance of flat ground).

Scores are updated from the robust task's statistics term (robust_stats), which calls
`FallStateBank.update_scores` at each episode end.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.utils.lab_api.math import quat_apply, quat_inv, quat_mul, yaw_quat

from mjlab_playground.getup.config.k1.push import robot_state
from mjlab_playground.getup.config.k1.recovery import REPLAY, START_TYPES, _ids, reset_recovery_start

if TYPE_CHECKING:
  from mjlab.envs import ManagerBasedRlEnv
  from mjlab.managers.event_manager import EventTermCfg

REST_OMEGA = 1.5  # rad/s
REST_SPEED = 0.4  # m/s
KIND_IMPACT, KIND_REST = 0, 1


class FallStateBank:
  """GPU ring buffer of fallen robot states with per-slot scores (see module docstring)."""

  def __init__(self, capacity: int, num_joints: int, device, temperature: float = 0.3,
               staleness_mix: float = 0.2, t_ref: float = 2.5):
    self.capacity, self.device = int(capacity), device
    self.temperature, self.staleness_mix, self.t_ref = float(temperature), float(staleness_mix), float(t_ref)
    c, j = self.capacity, num_joints
    self.root_z = torch.zeros(c, device=device)
    self.root_quat = torch.zeros(c, 4, device=device)
    self.root_lin_vel = torch.zeros(c, 3, device=device)
    self.root_ang_vel = torch.zeros(c, 3, device=device)
    self.joint_pos = torch.zeros(c, j, device=device)
    self.joint_vel = torch.zeros(c, j, device=device)
    self.kind = torch.zeros(c, dtype=torch.long, device=device)
    self.source = torch.zeros(c, dtype=torch.long, device=device)  # START_TYPES index it came from
    self.score = torch.ones(c, device=device)
    self.last_drawn = torch.zeros(c, device=device)
    self.size = 0
    self._head = 0
    self._clock = 0.0

  def add(self, state: dict[str, torch.Tensor], kind: torch.Tensor, source: torch.Tensor) -> None:
    k = state["root_z"].shape[0]
    if k == 0:
      return
    if k > self.capacity:  # keep the newest
      state = {key: v[-self.capacity:] for key, v in state.items()}
      kind, source, k = kind[-self.capacity:], source[-self.capacity:], self.capacity
    slots = (torch.arange(k, device=self.device) + self._head) % self.capacity
    self._head = (self._head + k) % self.capacity
    self.size = min(self.capacity, self.size + k)
    for key in ("root_z", "root_quat", "root_lin_vel", "root_ang_vel", "joint_pos", "joint_vel"):
      getattr(self, key)[slots] = state[key]
    self.kind[slots] = kind
    self.source[slots] = source
    self.score[slots] = 1.0  # unseen = hard
    self.last_drawn[slots] = self._clock

  def probabilities(self) -> torch.Tensor:
    n = self.size
    score = self.score[:n]
    rank = torch.empty(n, device=self.device)
    rank[torch.argsort(score, descending=True)] = torch.arange(1, n + 1, device=self.device, dtype=torch.float32)
    h = rank.pow(-1.0 / max(self.temperature, 1e-3))
    p_rank = h / h.sum()
    stale = (self._clock - self.last_drawn[:n]).clamp(min=0.0) + 1e-6
    p_stale = stale / stale.sum()
    return (1.0 - self.staleness_mix) * p_rank + self.staleness_mix * p_stale

  def sample(self, k: int) -> torch.Tensor:
    self._clock += 1.0
    slots = torch.multinomial(self.probabilities(), k, replacement=True)
    self.last_drawn[slots] = self._clock
    return slots

  def update_scores(self, slots: torch.Tensor, time_to_stand: torch.Tensor, ema: float = 0.5) -> None:
    """slots (k,) long; time_to_stand (k,) seconds, < 0 = never stood up."""
    if slots.numel() == 0:
      return
    new = torch.where(time_to_stand < 0, torch.ones_like(time_to_stand),
                      (time_to_stand / self.t_ref).clamp(0.0, 1.0))
    self.score[slots] = ema * self.score[slots] + (1.0 - ema) * new

  def stats(self) -> dict[str, float]:
    n = max(self.size, 1)
    return {"size": float(self.size), "score_mean": float(self.score[: self.size].mean()) if self.size else 0.0,
            "rest_frac": float((self.kind[: self.size] == KIND_REST).float().mean()) if self.size else 0.0,
            "fill": self.size / float(self.capacity) if n else 0.0}


def _state_heading_free(env, robot) -> dict[str, torch.Tensor]:
  d = robot.data
  q_inv = quat_inv(yaw_quat(d.root_link_quat_w))
  return {
    "root_z": d.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2],
    "root_quat": quat_mul(q_inv, d.root_link_quat_w),
    "root_lin_vel": quat_apply(q_inv, d.root_link_lin_vel_w),
    "root_ang_vel": quat_apply(q_inv, d.root_link_ang_vel_w),
    "joint_pos": d.joint_pos.clone(),
    "joint_vel": d.joint_vel.clone(),
  }


class reset_robust_start(reset_recovery_start):
  """reset_recovery_start + the "replay" start type drawn from a FallStateBank.

  Extra params:
    replay_capacity      ring size (states)
    replay_min_fill      replay starts are used only once the bank holds this many states
    replay_temperature   rank-priority temperature (lower = greedier on hard states)
    replay_staleness     staleness mixing weight
    replay_rest_frac     fraction of replay draws restricted to "rest" states (rest the rest = any)
  Writes env.extras["replay_slot"] (-1 when the episode did not start from the bank).
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    super().__init__(cfg, env)
    p = cfg.params
    self.bank = FallStateBank(
      p.get("replay_capacity", 16384), self._robot.num_joints, env.device,
      temperature=p.get("replay_temperature", 0.3), staleness_mix=p.get("replay_staleness", 0.2))
    self._min_fill = int(p.get("replay_min_fill", 2048))
    env.extras["replay_slot"] = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
    env.extras["fall_state_bank"] = self.bank

  def _available(self, t: int) -> bool:
    if t == REPLAY:
      return self.bank.size >= self._min_fill
    return super()._available(t)

  def __call__(self, env, env_ids, start_weights, difficulty=1.0, fall_height=0.6, velocity_range=0.5,
               bank_paths=(), procedural_per_mode=20000, seed=0, asset_cfg=None, replay_capacity=16384,
               replay_min_fill=2048, replay_temperature=0.3, replay_staleness=0.2) -> None:
    del replay_capacity, replay_temperature, replay_staleness  # used in __init__
    self._min_fill = int(replay_min_fill)
    ids = _ids(env_ids, env.num_envs, env.device)
    env.extras["replay_slot"][ids] = -1
    super().__call__(env, env_ids, start_weights, difficulty, fall_height, velocity_range, bank_paths,
                     procedural_per_mode, seed, asset_cfg)

  def _write_extra(self, env, ids: torch.Tensor, types: torch.Tensor) -> None:
    sel = types == REPLAY
    if not bool(sel.any()):
      return
    rid = ids[sel]
    k, dev, b = len(rid), env.device, self.bank
    slots = b.sample(k)
    yaw = (torch.rand(k, device=dev) * 2 - 1) * math.pi
    q_yaw = torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(yaw / 2)], -1)
    pos = env.scene.env_origins[rid].clone()
    pos[:, 2] += b.root_z[slots] + 0.002
    root = torch.cat([pos, quat_mul(q_yaw, b.root_quat[slots]), quat_apply(q_yaw, b.root_lin_vel[slots]),
                      quat_apply(q_yaw, b.root_ang_vel[slots])], -1)
    self._robot.write_root_state_to_sim(root, env_ids=rid)
    self._robot.write_joint_state_to_sim(b.joint_pos[slots], b.joint_vel[slots], env_ids=rid)
    env.extras["settle_mask"][rid] = False  # policy acts from the first step
    env.extras["replay_slot"][rid] = slots


class harvest_fall_states:
  """Step event: copy fallen states of the running episodes into the FallStateBank.

  For every fall (transition not-fallen -> fallen, or the start of a lying replay episode is NOT
  counted) the state at detection (impact) and after lying still for `rest_s` (rest) are added,
  each with probability `keep_prob` (limits the share of any single episode). Drops are not
  harvested (their limb configuration is random, not the product of a real fall), unless
  `include_drops` is set.
  """

  def __init__(self, cfg: EventTermCfg, env: ManagerBasedRlEnv):
    asset_cfg: SceneEntityCfg = cfg.params.get("asset_cfg", SceneEntityCfg("robot"))
    self._robot = env.scene[asset_cfg.name]
    n, dev = env.num_envs, env.device
    self._was_fallen = torch.ones(n, dtype=torch.bool, device=dev)
    self._rest_run = torch.zeros(n, dtype=torch.long, device=dev)
    self._rest_done = torch.ones(n, dtype=torch.bool, device=dev)
    self._fresh = torch.ones(n, dtype=torch.bool, device=dev)

  def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
    ids = slice(None) if env_ids is None else env_ids
    self._fresh[ids] = True
    self._rest_run[ids] = 0
    self._rest_done[ids] = True

  def __call__(self, env: ManagerBasedRlEnv, env_ids, desired_height: float, keep_prob: float = 0.5,
               rest_s: float = 0.3, include_drops: bool = False, asset_cfg: SceneEntityCfg | None = None) -> None:
    del env_ids, asset_cfg
    bank: FallStateBank | None = env.extras.get("fall_state_bank")
    if bank is None:
      return
    robot = self._robot
    _, fallen, _ = robot_state(robot, desired_height)
    start = env.extras.get("start_type")
    source = start if start is not None else torch.zeros_like(self._rest_run)
    eligible = torch.ones_like(fallen) if include_drops else (source != START_TYPES.index("drop"))
    # Fresh episodes: take the current state as "previous" (a lying start is not a new fall).
    self._was_fallen = torch.where(self._fresh, fallen, self._was_fallen)
    self._fresh[:] = False

    new_fall = fallen & ~self._was_fallen & eligible
    d = robot.data
    still = (d.root_link_ang_vel_b.norm(dim=-1) < REST_OMEGA) & (d.root_link_lin_vel_w.norm(dim=-1) < REST_SPEED)
    self._rest_done = torch.where(new_fall, torch.zeros_like(self._rest_done), self._rest_done)
    self._rest_run = torch.where(fallen & still & ~self._rest_done, self._rest_run + 1, torch.zeros_like(self._rest_run))
    rest = (self._rest_run >= max(1, int(round(rest_s / env.step_dt)))) & ~self._rest_done
    self._rest_done |= rest
    self._was_fallen = fallen

    keep = torch.rand_like(fallen, dtype=torch.float32) < keep_prob
    take_impact, take_rest = new_fall & keep, rest & keep
    if bool((take_impact | take_rest).any()):
      st = _state_heading_free(env, robot)
      for mask, kind in ((take_impact, KIND_IMPACT), (take_rest, KIND_REST)):
        if bool(mask.any()):
          bank.add({k: v[mask] for k, v in st.items()}, torch.full((int(mask.sum()),), kind, device=env.device),
                   source[mask])
