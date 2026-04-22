from __future__ import annotations

from dataclasses import dataclass


@dataclass
class AtariEnvCfg:
    """Configuration for vectorized Atari environments."""

    task: str = "pong"
    env_id: str = "ALE/Pong-v5"
    num_envs: int = 16
    seed: int = 42
    device: str = "cpu"
    render_mode: str | None = None

    noop_max: int = 30
    frame_skip: int = 4
    screen_size: int = 84
    stack_size: int = 4
    terminal_on_life_loss: bool = False
    grayscale_obs: bool = True
    grayscale_newaxis: bool = False
    scale_obs: bool = False

    clip_reward: bool = True
    normalize_obs: bool = True
    debug_obs: bool = False
    debug_obs_steps: int = 20
    debug_obs_log_path: str | None = None
    debug_obs_image_dir: str | None = None

    repeat_action_probability: float = 0.25
    full_action_space: bool = False
    max_episode_length: int = 27000
