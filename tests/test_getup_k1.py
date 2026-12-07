"""Sanity tests for the Booster K1 getup task (run: uv run pytest tests/test_getup_k1.py -q)."""

from __future__ import annotations

import mujoco
import pytest
import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.scene import Scene
from mjlab.tasks.registry import list_tasks
from mjlab_playground.asset_zoo.robots.booster_k1.k1_constants import K1_JOINT_ORDER
from mjlab_playground.getup.config.k1.env_cfgs import booster_k1_getup_env_cfg

_NUM_ENVS = 4


@pytest.fixture(scope="module")
def k1_model() -> mujoco.MjModel:
  cfg = booster_k1_getup_env_cfg()
  cfg.scene.num_envs = 1
  return Scene(cfg.scene, "cpu").compile()


@pytest.fixture(scope="module")
def k1_env() -> ManagerBasedRlEnv:
  cfg = booster_k1_getup_env_cfg()
  cfg.scene.num_envs = _NUM_ENVS
  env = ManagerBasedRlEnv(cfg, device="cpu")
  env.reset()
  return env


def test_task_registered():
  import mjlab_playground  # noqa: F401  (registers the tasks)

  assert "Mjlab-Getup-Flat-Booster-K1" in list_tasks()


def test_model_has_22_actuated_joints_in_order(k1_model):
  assert k1_model.nu == 22
  names = [
    k1_model.joint(k1_model.actuator(i).trnid[0]).name.split("/")[-1]
    for i in range(k1_model.nu)
  ]
  assert sorted(names) == sorted(K1_JOINT_ORDER)


def test_bhuman_low_gains(k1_model):
  gains = {}
  for i in range(k1_model.nu):
    joint = k1_model.joint(k1_model.actuator(i).trnid[0]).name.split("/")[-1]
    gains[joint] = float(k1_model.actuator_gainprm[i, 0])
  # B-Human "low" set (fast getup).
  assert gains["Left_Knee_Pitch"] == pytest.approx(50.0)
  assert gains["Left_Hip_Pitch"] == pytest.approx(50.0)
  assert gains["Left_Ankle_Pitch"] == pytest.approx(25.0)
  assert gains["Left_Ankle_Roll"] == pytest.approx(25.0)
  assert gains["Left_Shoulder_Pitch"] == pytest.approx(10.0)
  assert gains["Head_Yaw"] == pytest.approx(10.0)


def test_actor_observation_is_72(k1_env):
  dim = k1_env.observation_manager.group_obs_dim["actor"]
  assert sum(dim) == 72 if isinstance(dim, (tuple, list)) else dim == 72


def test_steps_are_finite(k1_env):
  for _ in range(60):  # past the 1 s settle window
    action = 2 * torch.rand(_NUM_ENVS, k1_env.action_manager.total_action_dim) - 1
    obs, reward, *_ = k1_env.step(action)
    assert torch.isfinite(reward).all()
    for value in obs.values():
      assert torch.isfinite(value).all()


def test_fallen_stats_logged_on_reset(k1_env):
  """After stepping past the settle window, a reset logs the fallen-only getup stats."""
  for _ in range(5):  # make sure every env is past the 50-step settle window
    k1_env.step(torch.zeros(_NUM_ENVS, k1_env.action_manager.total_action_dim))
  k1_env.reset()
  log = k1_env.extras["log"]
  for key in (
    "fallen_success",
    "fallen_within_1s",
    "fallen_within_2_5s",
    "fallen_time_to_stand_s",
  ):
    assert f"Episode_Metrics/{key}" in log
    assert torch.isfinite(torch.as_tensor(log[f"Episode_Metrics/{key}"])).all()


def test_power_is_soft_penalty_not_termination():
  from mjlab_playground.getup.config.k1.env_cfgs import (
    mechanical_power_termination,
    positive_mechanical_power,
  )

  cfg = booster_k1_getup_env_cfg()
  assert "energy_threshold" not in cfg.curriculum  # no shrinking power limit any more
  assert cfg.terminations["energy"].func is mechanical_power_termination
  assert cfg.terminations["energy"].params["threshold"] == 10_000.0
  assert cfg.rewards["positive_power"].func is positive_mechanical_power
  assert cfg.rewards["positive_power"].weight == 0.0
  stages = cfg.curriculum["power_weight"].params["stages"]
  assert [s["weight"] for s in stages] == [0.0, -5e-4, -1e-3, -1.5e-3]
  assert stages[1]["step"] == 900 * 24


def test_positive_power_is_finite_and_nonnegative(k1_env):
  from mjlab_playground.getup.config.k1.env_cfgs import positive_mechanical_power

  k1_env.step(2 * torch.rand(_NUM_ENVS, k1_env.action_manager.total_action_dim) - 1)
  power = positive_mechanical_power(k1_env)
  assert power.shape == (_NUM_ENVS,)
  assert torch.isfinite(power).all() and (power >= 0).all()


def test_action_scale_and_clip():
  from mjlab_playground.getup.config.k1.rl_cfg import booster_k1_getup_ppo_runner_cfg

  cfg = booster_k1_getup_env_cfg()
  from mjlab_playground.getup.mdp.actions import SettleRelativeJointPositionActionCfg

  assert isinstance(cfg.actions["joint_pos"], SettleRelativeJointPositionActionCfg)
  assert cfg.actions["joint_pos"].scale == 1.0
  assert booster_k1_getup_ppo_runner_cfg().clip_actions == 3.0


def test_disturbance_targets_exist_and_wrench_writes(k1_env):
  from mjlab_playground.getup.config.k1.push import DISTURBANCES, DisturbanceSampler

  robot = k1_env.scene["robot"]
  for spec in DISTURBANCES.values():
    for target in spec.targets:
      ids, _ = robot.find_bodies([target.body], preserve_order=True)
      assert len(ids) == 1, target.body
      assert all(a <= b for a, b in zip(target.box_min, target.box_max, strict=True)), (
        target.body
      )
  # The sampler draws every type, respects the force cap and gives unit directions.
  sampler = DisturbanceSampler(k1_env, robot, list(DISTURBANCES))
  ids = torch.arange(_NUM_ENVS)
  for t in range(len(DISTURBANCES)):
    d = sampler.sample(
      ids, torch.full((_NUM_ENVS,), 2.0), type_idx=torch.full((_NUM_ENVS,), t)
    )
    assert torch.allclose(d["direction"].norm(dim=-1), torch.ones(_NUM_ENVS), atol=1e-5)
    assert float(d["force"].norm(dim=-1).max()) <= sampler.max_force_n + 1e-3
    forces, torques = sampler.wrench(ids, d["body"], d["local"], d["force"])
    assert torch.allclose(forces.sum(dim=1), d["force"], atol=1e-4)
  head = robot.find_bodies(["Head_2"], preserve_order=True)[0][0]
  forces = torch.zeros(_NUM_ENVS, robot.num_bodies, 3)
  forces[:, head, 0] = 50.0
  robot.write_external_wrench_to_sim(forces, torch.zeros_like(forces))
  assert torch.allclose(
    robot.data.body_external_wrench[:, head, 0], torch.full((_NUM_ENVS,), 50.0)
  )
  zeros = torch.zeros_like(forces)
  robot.write_external_wrench_to_sim(zeros, zeros)
  assert float(robot.data.body_external_wrench.abs().sum()) == 0.0


def test_push_env_pushes_and_logs():
  import mjlab_playground  # noqa: F401  (registers the tasks)
  from mjlab_playground.getup.config.k1.env_cfgs import booster_k1_getup_push_env_cfg

  assert "Mjlab-Getup-Push-Flat-Booster-K1" in list_tasks()
  cfg = booster_k1_getup_push_env_cfg()
  cfg.scene.num_envs = _NUM_ENVS
  cfg.curriculum.pop("push_strength")
  cfg.events["reset_fallen_or_standing"].params["fall_probability"] = 0.0
  cfg.events["push"].params.update(
    push_probability=1.0,
    size_range=(0.5, 0.5),
    type_weights={"foot": 0.0, "leg": 0.0, "body": 1.0, "arm": 0.0, "head": 0.0},
    earliest_s=(0.0, 0.0),
    stable_s=0.02,
  )
  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    env.reset()
    push = env.event_manager.get_term_cfg("push").func
    robot = env.scene["robot"]
    zero_action = torch.zeros(_NUM_ENVS, env.action_manager.total_action_dim)
    saw_force = False
    for _ in range(10):
      env.step(zero_action)
      saw_force |= float(robot.data.body_external_wrench.abs().sum()) > 0.0
    assert saw_force
    assert bool((push._push_step >= 0).all())  # every standing robot was pushed
    for _ in range(25):  # body pushes last at most 0.4 s = 20 steps
      env.step(zero_action)
    assert float(robot.data.body_external_wrench.abs().sum()) == 0.0  # force released
    env.extras["log"] = {}
    push.reset(torch.arange(_NUM_ENVS))
    assert "Episode_Metrics/push_fell" in env.extras["log"]
    assert float(env.extras["log"]["Episode_Metrics/push_rate"]) == 1.0
  finally:
    env.close()


# --- Route B: recovery policy ---


def test_numpy_kinematics_matches_mujoco(k1_model):
  """handover_kin's numpy forward kinematics must agree with MuJoCo on body poses."""
  import numpy as np
  from mjlab_playground.asset_zoo.robots.booster_k1.k1_constants import K1_XML
  from mjlab_playground.getup.config.k1.handover_kin import K1Kinematics, quat_to_mat

  kin = K1Kinematics(K1_XML)
  m, d = k1_model, mujoco.MjData(k1_model)
  short = lambda name: name.split("/")[-1]  # noqa: E731
  joint_id = {short(m.joint(i).name): i for i in range(m.njnt)}
  body_id = {short(m.body(i).name): i for i in range(m.nbody)}
  free = next(i for i in range(m.njnt) if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE)
  rng = np.random.default_rng(0)
  for _ in range(5):
    q = {name: rng.uniform(lo, hi) for name, (lo, hi) in kin.joint_range.items()}
    pos = np.array([0.1, -0.2, 0.6]) + rng.uniform(-0.1, 0.1, 3)
    quat = rng.normal(size=4)
    quat /= np.linalg.norm(quat)
    a = m.jnt_qposadr[free]
    d.qpos[a : a + 7] = np.concatenate([pos, quat])
    for name, val in q.items():
      d.qpos[m.jnt_qposadr[joint_id[name]]] = val
    mujoco.mj_kinematics(m, d)
    f = kin.fk(
      pos[None], quat_to_mat(quat)[None], {k: np.array([v]) for k, v in q.items()}
    )
    for i, b in enumerate(kin.bodies):
      np.testing.assert_allclose(
        f["pos"][i, 0], d.xpos[body_id[b.name]], atol=1e-6, err_msg=b.name
      )
      np.testing.assert_allclose(
        f["rot"][i, 0], d.xmat[body_id[b.name]].reshape(3, 3), atol=1e-6, err_msg=b.name
      )


def test_procedural_handover_states_are_physical():
  import numpy as np
  from mjlab_playground.asset_zoo.robots.booster_k1.k1_constants import K1_XML
  from mjlab_playground.getup.config.k1 import handover_kin as hk

  kin = hk.K1Kinematics(K1_XML)
  names = list(K1_JOINT_ORDER)
  home = {
    "Left_Shoulder_Roll": -1.4,
    "Left_Elbow_Yaw": -0.4,
    "Right_Shoulder_Roll": 1.4,
    "Right_Elbow_Yaw": 0.4,
  }
  for s in ("Left", "Right"):
    home.update(
      {f"{s}_Hip_Pitch": -0.2, f"{s}_Knee_Pitch": 0.4, f"{s}_Ankle_Pitch": -0.2}
    )
  q_home = np.array([home.get(n, 0.0) for n in names])
  lo = np.array([kin.joint_range[n][0] for n in names])
  hi = np.array([kin.joint_range[n][1] for n in names])
  mid, half = (lo + hi) / 2, (hi - lo) / 2 * 0.9
  limits = np.stack([mid - half, mid + half], -1)
  bank = hk.generate_procedural_bank(kin, names, q_home, limits, n_per_mode=300, seed=1)
  assert set(np.unique(bank["mode"])) == {0, 1, 2, 3}
  assert np.allclose(np.linalg.norm(bank["root_quat"], axis=1), 1.0, atol=1e-5)
  assert (bank["joint_pos"] >= limits[:, 0] - 1e-5).all() and (
    bank["joint_pos"] <= limits[:, 1] + 1e-5
  ).all()
  assert np.abs(bank["joint_vel"]).max() <= hk.MAX_JOINT_VEL + 1e-4
  R = hk.quat_to_mat(bank["root_quat"])
  P = np.zeros((len(R), 3))
  P[:, 2] = bank["root_z"]
  qmap = {nm: bank["joint_pos"][:, i].astype(np.float64) for i, nm in enumerate(names)}
  f0 = kin.fk(P, R, qmap)
  pts, _ = kin.collision_points(f0)
  assert pts[..., 2].min(1).min() > hk.CLEARANCE - 1e-4  # nothing in the ground
  # planted feet do not move (finite difference over 1e-5 s)
  eps = 1e-5
  f1 = kin.fk(
    P + bank["root_lin_vel"] * eps,
    hk.rotvec_to_mat(bank["root_ang_vel"] * eps) @ R,
    {nm: qmap[nm] + bank["joint_vel"][:, i] * eps for i, nm in enumerate(names)},
  )
  for k, side in enumerate(hk.SIDES):
    foot = kin.index[hk.FOOT_BODY[side]]
    speed = np.linalg.norm(f1["pos"][foot] - f0["pos"][foot], axis=1) / eps
    assert np.percentile(speed[bank["planted"][:, k]], 99) < 0.08


def test_recovery_switch_transitions():
  import math

  import numpy as np
  from mjlab_playground.getup.config.k1 import recovery_switch as rs

  def gravity(pitch):
    return np.array(
      [math.sin(pitch), 0.0, -math.cos(pitch)]
    )  # trunk pitched forward by `pitch`

  tilt, rate = rs.tilt_and_rate(gravity(0.3), [0.0, 1.5, 0.0])
  assert abs(tilt - 0.3) < 1e-6 and abs(rate - 1.5) < 1e-6
  sw = rs.RecoverySwitch()
  assert (
    sw.update(gravity(math.radians(10)), [0, 0.5, 0], mode="walk").state == rs.NORMAL
  )
  out = sw.update(
    gravity(math.radians(12)), [0, 2.0, 0], mode="walk"
  )  # 12 + 0.15 * 115 > 25 deg
  assert (
    out.triggered
    and out.reset_policy
    and out.reason == "pred_tilt"
    and out.state == rs.RECOVERY
  )
  for _ in range(10):  # standing + calm for 0.2 s
    out = sw.update(gravity(0.0), [0, 0, 0])
  assert out.state == rs.BLEND
  for _ in range(8):
    out = sw.update(gravity(0.0), [0, 0, 0])
  assert out.state == rs.NORMAL and out.alpha == 1.0
  assert (
    sw.update(gravity(math.radians(20)), [0, 3.0, 0]).state == rs.NORMAL
  )  # cooldown
  assert sw.update(gravity(math.radians(45)), [0, 0, 0]).reason == "hard_tilt"


def test_recovery_env_runs_and_logs():
  import mjlab_playground  # noqa: F401  (registers the tasks)
  from mjlab_playground.getup.config.k1.recovery import FIRST_HANDOVER
  from mjlab_playground.getup.config.k1.recovery_env_cfg import (
    booster_k1_recovery_env_cfg,
  )

  assert "Mjlab-Recovery-Flat-Booster-K1" in list_tasks()
  cfg = booster_k1_recovery_env_cfg()
  cfg.scene.num_envs = 8
  cfg.events["reset_recovery_start"].params.update(
    procedural_per_mode=200,
    start_weights={"walk": 1.0, "run": 1.0, "kick": 1.0, "fall": 1.0},
  )
  env = ManagerBasedRlEnv(cfg, device="cpu")
  try:
    env.reset()
    assert bool((env.extras["start_type"] >= FIRST_HANDOVER).all())
    assert not bool(env.extras["settle_mask"].any())
    robot = env.scene["robot"]
    assert (
      float(robot.data.root_link_lin_vel_w.abs().sum()) > 0.0
    )  # moving handover states
    zero = torch.zeros(8, env.action_manager.total_action_dim)
    for _ in range(20):
      _, reward, _, _, _ = env.step(zero)
      assert torch.isfinite(reward).all()
    env.reset()
    for key in (
      "Episode_Metrics/rec_fell",
      "Episode_Metrics/rec_recover_within_1s",
      "Episode_Reward/fall_event",
      "Episode_Reward/head_trunk_impact",
      "Episode_Reward/calm_standing",
    ):
      assert key in env.extras["log"], key
  finally:
    env.close()
