from __future__ import annotations

from copy import deepcopy

from atari.config.atari_env_cfg import AtariEnvCfg


def _resolve_activation_alias(name: str) -> str:
    alias_map = {
        "glu": "gelu",
    }
    normalized = name.lower()
    return alias_map.get(normalized, normalized)


_FIXED_PPO_BASELINE_CFG = {
    "num_steps_per_env": 24,
    "save_interval": 1000,
    "logger": "tensorboard",
    "check_for_nan": True,
    "obs_groups": {
        "actor": ["policy", "image"],
        "critic": ["policy", "image"],
    },
    "algorithm": {
        "class_name": "rsl_rl.algorithms.PPO",
        "num_learning_epochs": 4,
        "num_mini_batches": 4,
        "clip_param": 0.1,
        "gamma": 0.99,
        "lam": 0.95,
        "value_loss_coef": 1.0,
        "entropy_coef": 0.01,
        "learning_rate": 2.5e-4,
        "max_grad_norm": 0.5,
        "schedule": "adaptive",
        "desired_kl": 0.01,
        "use_clipped_value_loss": True,
        "normalize_advantage_per_mini_batch": True,
        "share_cnn_encoders": True,
        "rnd_cfg": None,
        "symmetry_cfg": None,
    },
    "actor": {
        "class_name": "rsl_rl.models.CNNModel",
        "hidden_dims": [512],
        "activation": _resolve_activation_alias("glu"),
        "obs_normalization": True,
        "distribution_cfg": {
            "class_name": "rsl_rl.modules.distribution.CategoricalDistribution",
            "temperature": 1.0,
        },
    },
    "critic": {
        "class_name": "rsl_rl.models.CNNModel",
        "hidden_dims": [512],
        "activation": "relu",
        "obs_normalization": True,
    },
}


def build_train_cfg(env_cfg: AtariEnvCfg, run_name: str | None = None) -> dict:
    """Build a fixed-parameter PPO baseline config for Atari experiments."""
    cnn_cfg = {
        "output_channels": [32, 64, 64],
        "kernel_size": [8, 4, 3],
        "stride": [4, 2, 1],
        "activation": "relu",
        "padding": "none",
    }
    cfg = deepcopy(_FIXED_PPO_BASELINE_CFG)
    cfg["run_name"] = run_name or f"{env_cfg.task}_ppo_fixed"
    cfg["actor"]["cnn_cfg"] = {"image": cnn_cfg}
    cfg["critic"]["cnn_cfg"] = {"image": cnn_cfg}
    return cfg
