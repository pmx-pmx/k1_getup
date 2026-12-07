"""Warm-start a checkpoint on a task with MORE observation inputs (function-preserving).

The robust task appends inputs (actor: heading command 3; critic: heading command 3 + body
heights 6) to the observation groups of the getup / route B policy. This tool widens the first
layer of actor and critic with ZERO columns for the new inputs (and identity statistics in the
critic's observation normalizer), so the widened networks compute exactly the old function at the
start of training: the new inputs are learned on top of an already working policy.

New inputs must be APPENDED (existing terms keep their order and position), which is how
robust_env_cfg adds them.

    uv run python -m mjlab_playground.getup.config.k1.expand_checkpoint \
      --checkpoint logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/model_4998.pt \
      --actor-dim 75 --critic-dim 84 \
      --out logs/rsl_rl/k1_getup/2026-11-20_09-48-47_recovery/model_4998_robust.pt

Then resume as usual (`--agent.load-checkpoint model_4998_robust.pt`). The Adam moments of the
widened weights get zero columns too, so the optimizer state stays loadable.
"""

from __future__ import annotations

import argparse

import torch


def _widen_first(sd: dict, new_dim: int, prefix: str = "mlp.0.weight") -> int:
  w = sd[prefix]
  old = w.shape[1]
  if new_dim < old:
    raise ValueError(f"{prefix}: new input dim {new_dim} < old {old}")
  if new_dim > old:
    sd[prefix] = torch.cat([w, torch.zeros(w.shape[0], new_dim - old, dtype=w.dtype)], dim=1)
  return old


def _widen_normalizer(sd: dict, new_dim: int) -> None:
  for key, fill in (("obs_normalizer._mean", 0.0), ("obs_normalizer._var", 1.0), ("obs_normalizer._std", 1.0)):
    if key in sd:
      t = sd[key]
      if t.shape[-1] < new_dim:
        pad = torch.full((*t.shape[:-1], new_dim - t.shape[-1]), fill, dtype=t.dtype)
        sd[key] = torch.cat([t, pad], dim=-1)


def _param_keys(sd: dict) -> list[str]:
  """Parameter names in registration order (= optimizer order); normalizer entries are buffers."""
  return [k for k in sd if not k.startswith("obs_normalizer")]


def _widen_optimizer(opt: dict, index: int, new_dim: int) -> None:
  st = opt["state"].get(index)
  if not st:
    return
  for key in ("exp_avg", "exp_avg_sq"):
    t = st.get(key)
    if t is not None and t.dim() == 2 and t.shape[1] < new_dim:
      st[key] = torch.cat([t, torch.zeros(t.shape[0], new_dim - t.shape[1], dtype=t.dtype)], dim=1)


def expand(ckpt: dict, actor_dim: int, critic_dim: int) -> dict:
  out = dict(ckpt)
  actor = dict(ckpt["actor_state_dict"])
  critic = dict(ckpt["critic_state_dict"])
  a_old = _widen_first(actor, actor_dim)
  c_old = _widen_first(critic, critic_dim)
  _widen_normalizer(actor, actor_dim)
  _widen_normalizer(critic, critic_dim)
  out["actor_state_dict"], out["critic_state_dict"] = actor, critic
  if "optimizer_state_dict" in ckpt:  # Adam moments of the widened weights: zeros for new columns
    import copy

    opt = copy.deepcopy(ckpt["optimizer_state_dict"])
    a_keys, c_keys = _param_keys(actor), _param_keys(critic)
    _widen_optimizer(opt, a_keys.index("mlp.0.weight"), actor_dim)
    _widen_optimizer(opt, len(a_keys) + c_keys.index("mlp.0.weight"), critic_dim)
    out["optimizer_state_dict"] = opt
  out.setdefault("infos", {})
  out["infos"] = {**(out["infos"] or {}), "expanded_from": {"actor": a_old, "critic": c_old}}
  return out


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  p.add_argument("--checkpoint", required=True)
  p.add_argument("--actor-dim", type=int, required=True)
  p.add_argument("--critic-dim", type=int, required=True)
  p.add_argument("--out", required=True)
  a = p.parse_args()
  ckpt = torch.load(a.checkpoint, map_location="cpu", weights_only=False)
  new = expand(ckpt, a.actor_dim, a.critic_dim)
  torch.save(new, a.out)
  print(f"actor {new['infos']['expanded_from']['actor']} -> {a.actor_dim}, "
        f"critic {new['infos']['expanded_from']['critic']} -> {a.critic_dim}; saved {a.out}")


if __name__ == "__main__":
  main()
