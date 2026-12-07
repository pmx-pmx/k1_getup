"""Left-right (sagittal) mirror symmetry of the K1 for PPO data augmentation / mirror loss.

Falls are not symmetric in the data the policy sees (a run can get more left falls than right
ones), but the robot and the physics are. Mirroring every PPO mini-batch (rsl_rl symmetry
extension) doubles the effective data, removes left/right bias and makes the getup equally good
for mirrored fall states, which is a robustness property in its own right.

Mirror through the trunk x-z plane (y -> -y):
  vectors (lin vel, gravity):  (x, y, z) -> (x, -y, z)
  axial vectors (ang vel):     (x, y, z) -> (-x, y, -z)
  joints: Left <-> Right; joints about x (Roll) or z (Yaw) change sign, about y (Pitch) keep it
          (all K1 joint axes are identical on both sides; verified by FK in tests/test_robust_k1.py)
  heading command (cos e, sin e, active) -> (cos e, -sin e, active)
  body heights: hands and feet swap

Configure with rl_cfg.K1SymmetryCfg (data_augmentation_func =
"mjlab_playground.getup.config.k1.symmetry:k1_mirror_augmentation").
"""

from __future__ import annotations

import torch
from tensordict import TensorDict


def joint_mirror(joint_names: list[str]) -> tuple[list[int], list[float]]:
  """Permutation and signs: mirrored[i] = sign[i] * x[perm[i]]."""
  perm, sign = [], []
  for name in joint_names:
    if name.startswith("Left_"):
      partner = "Right_" + name[len("Left_"):]
    elif name.startswith("Right_"):
      partner = "Left_" + name[len("Right_"):]
    else:
      partner = name
    perm.append(joint_names.index(partner))
    sign.append(-1.0 if ("Roll" in name or "Yaw" in name) else 1.0)
  return perm, sign


_VEC = (1.0, -1.0, 1.0)
_AXIAL = (-1.0, 1.0, -1.0)


class _Mirror:
  def __init__(self, env):
    raw = env.unwrapped if hasattr(env, "unwrapped") else env
    robot = raw.scene["robot"]
    perm, sign = joint_mirror(list(robot.joint_names))
    dev = raw.device
    self.jperm = torch.tensor(perm, device=dev)
    self.jsign = torch.tensor(sign, device=dev)
    self.groups = {}
    om = raw.observation_manager
    for group, names in om.active_terms.items():
      dims = om.group_obs_term_dim[group]
      self.groups[group] = [(n, int(torch.tensor(d).prod())) for n, d in zip(names, dims, strict=True)]
    self.dev = dev

  def _term(self, name: str, x: torch.Tensor) -> torch.Tensor:
    if name in ("base_ang_vel",):
      return x * torch.tensor(_AXIAL, device=x.device)
    if name in ("projected_gravity", "base_lin_vel"):
      return x * torch.tensor(_VEC, device=x.device)
    if name in ("joint_pos", "joint_vel", "actions"):
      return x[:, self.jperm] * self.jsign
    if name == "heading_cmd":
      return x * torch.tensor((1.0, -1.0, 1.0), device=x.device)
    if name == "body_heights":  # trunk, head, l_hand, r_hand, l_foot, r_foot
      return x[:, [0, 1, 3, 2, 5, 4]]
    raise KeyError(f"no mirror rule for observation term '{name}'")

  def obs(self, group: str, x: torch.Tensor) -> torch.Tensor:
    out, i = [], 0
    for name, d in self.groups[group]:
      out.append(self._term(name, x[:, i:i + d]))
      i += d
    assert i == x.shape[-1], f"group {group}: layout {i} != {x.shape[-1]}"
    return torch.cat(out, dim=-1)

  def actions(self, a: torch.Tensor) -> torch.Tensor:
    return a[:, self.jperm] * self.jsign


_CACHE: dict[int, _Mirror] = {}


def _mirror_for(env) -> _Mirror:
  key = id(env)
  if key not in _CACHE:
    _CACHE[key] = _Mirror(env)
  return _CACHE[key]


def k1_mirror_augmentation(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
  """rsl_rl data_augmentation_func: returns [original; mirrored] along the batch dimension."""
  m = _mirror_for(env)
  obs_aug = None
  if obs is not None:
    b = obs.batch_size[0]
    obs_aug = TensorDict({k: torch.cat([v, m.obs(k, v)], dim=0) for k, v in obs.items()}, batch_size=[2 * b],
                         device=obs.device)
  act_aug = None
  if actions is not None:
    act_aug = torch.cat([actions, m.actions(actions)], dim=0)
  return obs_aug, act_aug
