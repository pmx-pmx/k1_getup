"""Tests for the robust K1 recovery task (run: uv run pytest tests/test_robust_k1.py -q).

Fast unit tests (no simulation) first, then one small environment built and stepped on CPU.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest
import torch

from mjlab_playground.asset_zoo.robots.booster_k1.k1_constants import K1_JOINT_ORDER, K1_XML


# --- unit tests ---

def test_mirror_map_matches_kinematics():
  """Mirroring the joint angles mirrors every body position through the x-z plane (FK)."""
  from mjlab_playground.getup.config.k1.symmetry import joint_mirror

  model = mujoco.MjModel.from_xml_path(str(K1_XML))
  data = mujoco.MjData(model)
  names = list(K1_JOINT_ORDER)
  perm, sign = joint_mirror(names)
  qadr = [model.jnt_qposadr[model.joint(n).id] for n in names]
  rng = np.random.default_rng(0)
  for _ in range(5):
    q = rng.uniform(-0.4, 0.4, len(names))
    qm = np.array(sign) * q[perm]
    pos = []
    for qq in (q, qm):
      data.qpos[:] = 0
      data.qpos[3] = 1.0
      data.qpos[qadr] = qq
      mujoco.mj_kinematics(model, data)
      pos.append(data.xpos.copy())
    for b in range(1, model.nbody):
      name = model.body(b).name
      partner = name.replace("Left", "#").replace("Right", "Left").replace("#", "Right")
      partner = partner.replace("left", "#").replace("right", "left").replace("#", "right")
      mirrored = pos[1][model.body(partner).id] * np.array([1, -1, 1])
      np.testing.assert_allclose(pos[0][b], mirrored, atol=2e-3, err_msg=name)


def test_mirror_is_involution():
  from mjlab_playground.getup.config.k1.symmetry import joint_mirror

  perm, sign = joint_mirror(list(K1_JOINT_ORDER))
  x = torch.randn(4, len(perm))
  p, s = torch.tensor(perm), torch.tensor(sign)
  m = x[:, p] * s
  torch.testing.assert_close(m[:, p] * s, x)


def test_fall_state_bank_priorities():
  from mjlab_playground.getup.config.k1.fall_replay import FallStateBank

  bank = FallStateBank(8, 3, "cpu", temperature=0.3, staleness_mix=0.0)
  st = {"root_z": torch.zeros(6), "root_quat": torch.tensor([[1.0, 0, 0, 0]]).repeat(6, 1),
        "root_lin_vel": torch.zeros(6, 3), "root_ang_vel": torch.zeros(6, 3),
        "joint_pos": torch.zeros(6, 3), "joint_vel": torch.zeros(6, 3)}
  bank.add(st, torch.zeros(6, dtype=torch.long), torch.zeros(6, dtype=torch.long))
  assert bank.size == 6
  # slots 0..4 solved fast, slot 5 never stood up -> slot 5 most likely
  bank.update_scores(torch.arange(6), torch.tensor([0.3, 0.3, 0.3, 0.3, 0.3, -1.0]), ema=0.0)
  p = bank.probabilities()
  assert int(p.argmax()) == 5 and float(p.sum()) == pytest.approx(1.0)
  bank.add({k: v[:4] for k, v in st.items()}, torch.ones(4, dtype=torch.long), torch.zeros(4, dtype=torch.long))
  assert bank.size == 8  # ring wrapped
  s = bank.sample(1000)
  assert int(s.max()) < 8


def test_getup_heading_continuous_and_matches_numpy():
  from mjlab_playground.getup.config.k1.handoff import getup_heading
  from mjlab_playground.getup.config.k1.handover_kin import mat_to_quat
  from mjlab_playground.getup.config.k1.recovery_switch import getup_heading as getup_heading_np

  yaw = 0.7
  prev = None
  for pitch in np.linspace(-math.pi / 2, math.pi / 2, 61):  # supine -> standing -> prone
    cz, sz, cy, sy = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    r = rz @ ry
    h = float(getup_heading(torch.tensor(mat_to_quat(r[None]), dtype=torch.float32))[0])
    assert h == pytest.approx(getup_heading_np(r), abs=1e-4)
    assert abs(math.atan2(math.sin(h - yaw), math.cos(h - yaw))) < 1e-3  # always faces yaw
    if prev is not None:
      assert abs(h - prev) < 0.05
    prev = h


def test_expand_checkpoint_preserves_function():
  from mjlab_playground.getup.config.k1.expand_checkpoint import expand

  torch.manual_seed(0)
  actor = torch.nn.Sequential(torch.nn.Linear(72, 16), torch.nn.ELU(), torch.nn.Linear(16, 22))
  sd = {"distribution.log_std_param": torch.zeros(22), **{f"mlp.{k}": v for k, v in actor.state_dict().items()}}
  critic_sd = {"obs_normalizer._mean": torch.zeros(1, 75), "obs_normalizer._var": torch.ones(1, 75),
               "obs_normalizer._std": torch.ones(1, 75), "obs_normalizer.count": torch.tensor(1),
               "mlp.0.weight": torch.randn(16, 75), "mlp.0.bias": torch.zeros(16)}
  opt = {"state": {1: {"step": torch.tensor(1.0), "exp_avg": torch.zeros(16, 72), "exp_avg_sq": torch.zeros(16, 72)},
                   5: {"step": torch.tensor(1.0), "exp_avg": torch.zeros(16, 75), "exp_avg_sq": torch.zeros(16, 75)}},
         "param_groups": []}
  new = expand({"actor_state_dict": sd, "critic_state_dict": critic_sd, "optimizer_state_dict": opt, "iter": 1,
                "infos": None}, 75, 84)
  w = new["actor_state_dict"]["mlp.0.weight"]
  assert w.shape == (16, 75) and torch.all(w[:, 72:] == 0)
  assert new["critic_state_dict"]["obs_normalizer._var"].shape == (1, 84)
  assert new["optimizer_state_dict"]["state"][1]["exp_avg"].shape == (16, 75)
  assert new["optimizer_state_dict"]["state"][5]["exp_avg"].shape == (16, 84)
  x = torch.randn(3, 72)
  big = torch.nn.Sequential(torch.nn.Linear(75, 16), torch.nn.ELU(), torch.nn.Linear(16, 22))
  big.load_state_dict({k[4:]: v for k, v in new["actor_state_dict"].items() if k.startswith("mlp.")})
  torch.testing.assert_close(big(torch.cat([x, torch.randn(3, 3)], -1)), actor(x))


def test_switch_waits_for_leg_posture():
  from mjlab_playground.getup.config.k1.recovery_switch import RecoverySwitch

  sw = RecoverySwitch()
  sw.update((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), mode="walk", alarm=True)
  for _ in range(30):
    out = sw.update((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), leg_rms=0.3)
  assert out.state == "recovery"
  for _ in range(15):
    out = sw.update((0.0, 0.0, -1.0), (0.0, 0.0, 0.0), leg_rms=0.05)
  assert out.state in ("blend", "normal")


# --- environment (CPU, small) ---

_N = 4


@pytest.fixture(scope="module")
def robust_env():
  from mjlab.envs import ManagerBasedRlEnv

  from mjlab_playground.getup.config.k1.robust_env_cfg import booster_k1_robust_env_cfg

  cfg = booster_k1_robust_env_cfg()
  cfg.scene.num_envs = _N
  cfg.events["reset_recovery_start"].params.update(procedural_per_mode=64, replay_min_fill=1)
  cfg.events["place_props"].params.update(ball_prob=1.0, obstacle_prob=1.0)
  cfg.events["push"].params.update(bump_rate_hz=50.0, max_bumps=2)
  env = ManagerBasedRlEnv(cfg, device="cpu")
  env.reset()
  return env


def test_robust_observation_dims(robust_env):
  dims = robust_env.observation_manager.group_obs_dim
  assert dims["actor"] == (75,)
  assert dims["critic"] == (84,)


def test_robust_env_steps_harvests_and_mirrors(robust_env):
  from mjlab_playground.getup.config.k1.symmetry import k1_mirror_augmentation
  from tensordict import TensorDict

  env = robust_env
  for _ in range(120):
    action = 2 * torch.rand(_N, env.action_manager.total_action_dim) - 1
    obs, reward, *_ = env.step(action)
    assert torch.isfinite(reward).all()
    for v in obs.values():
      assert torch.isfinite(v).all()
  bank = env.extras["fall_state_bank"]
  assert bank.size > 0, "random actions should make robots fall and be harvested"
  td = TensorDict({k: v for k, v in obs.items()}, batch_size=[_N])
  aug, act = k1_mirror_augmentation(env, td, torch.zeros(_N, 22))
  assert aug["actor"].shape == (2 * _N, 75) and act.shape == (2 * _N, 22)
  # mirroring twice returns the original
  twice, _ = k1_mirror_augmentation(env, TensorDict({k: v[_N:] for k, v in aug.items()}, batch_size=[_N]), None)
  torch.testing.assert_close(twice["actor"][_N:], td["actor"])
  env.reset()
  log = env.extras["log"]
  assert "Episode_Metrics/rb_lying_within_1s" in log and "Episode_Metrics/replay_size" in log
