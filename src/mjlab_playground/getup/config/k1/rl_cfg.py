"""RL configuration for Booster K1 getup task."""

from dataclasses import dataclass, fields

from mjlab.rl import (
  RslRlModelCfg,
  RslRlOnPolicyRunnerCfg,
  RslRlPpoAlgorithmCfg,
)


def booster_k1_getup_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Create RL runner configuration for Booster K1 getup task."""
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=False,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "log",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(512, 256, 128),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="k1_getup",
    wandb_project="mjlab_playground",
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=3_000,
    # B-Human fast getup clips the policy output to [-3, 3] before use.
    clip_actions=3.0,
  )


def booster_k1_getup_push_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Push training: same network and PPO settings, logged next to the getup runs.

  experiment_name stays "k1_getup" so `--agent.resume True --agent.load-run <getup run>` finds
  the getup checkpoint; run directories get a "_push" suffix. max_iterations is the total for a
  run from scratch (3000 getup-only + 2000 with pushes); when resuming from model_2999 pass
  `--agent.max-iterations 2000` (additional iterations).
  """
  cfg = booster_k1_getup_ppo_runner_cfg()
  cfg.run_name = "push"
  cfg.max_iterations = 5_000
  return cfg


@dataclass
class K1SymmetryCfg:
  """rsl_rl symmetry extension (left-right mirror, see symmetry.py)."""

  use_data_augmentation: bool = True
  use_mirror_loss: bool = False
  mirror_loss_coeff: float = 0.0
  data_augmentation_func: str = "mjlab_playground.getup.config.k1.symmetry:k1_mirror_augmentation"


@dataclass
class RslRlPpoSymmetryAlgorithmCfg(RslRlPpoAlgorithmCfg):
  symmetry_cfg: K1SymmetryCfg | None = None


def booster_k1_robust_ppo_runner_cfg(symmetry: bool = True) -> RslRlOnPolicyRunnerCfg:
  """Robust recovery task: same network, PPO + mirror data augmentation (doubles each mini-batch).

  Resume from the route B model_4998 after expanding it to the new inputs (expand_checkpoint.py);
  `--agent.max-iterations 3000` additional iterations. Logged as "<date>_robust".
  """
  cfg = booster_k1_getup_ppo_runner_cfg()
  alg = cfg.algorithm
  cfg.algorithm = RslRlPpoSymmetryAlgorithmCfg(
    **{f.name: getattr(alg, f.name) for f in fields(RslRlPpoAlgorithmCfg)},
    symmetry_cfg=K1SymmetryCfg() if symmetry else None,
  )
  cfg.run_name = "robust" if symmetry else "robust_nosym"
  cfg.max_iterations = 8_000
  return cfg


def booster_k1_recovery_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  """Route B recovery policy: same network / PPO, logged next to the getup runs ("_recovery").

  Resume from the getup model_2999 with `--agent.max-iterations 2000` (additional iterations);
  max_iterations below is the total for a run from scratch.
  """
  cfg = booster_k1_getup_ppo_runner_cfg()
  cfg.run_name = "recovery"
  cfg.max_iterations = 5_000
  return cfg
