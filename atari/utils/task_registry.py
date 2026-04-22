from __future__ import annotations

from atari.config.atari_env_cfg import AtariEnvCfg
from atari.config.atari_ppo_cfg import build_train_cfg
from atari.config.task_catalog import TASK_CATALOG
from atari.envs.atari_vec_env import AtariVecEnv


class TaskRegistry:
    """Leggedgym-style task registry for Atari training tasks."""

    def __init__(self) -> None:
        self._task_to_env_id = dict(TASK_CATALOG)

    @property
    def tasks(self) -> tuple[str, ...]:
        return tuple(self._task_to_env_id.keys())

    def make_cfgs(
        self,
        task: str,
        num_envs: int,
        seed: int,
        device: str,
        render_mode: str | None = None,
        debug_obs: bool = False,
        debug_obs_steps: int = 20,
        debug_obs_log_path: str | None = None,
        debug_obs_image_dir: str | None = None,
        run_name: str | None = None,
    ) -> tuple[AtariEnvCfg, dict]:
        env_cfg = AtariEnvCfg(
            task=task,
            env_id=self._task_to_env_id[task],
            num_envs=num_envs,
            seed=seed,
            device=device,
            render_mode=render_mode,
            debug_obs=debug_obs,
            debug_obs_steps=debug_obs_steps,
            debug_obs_log_path=debug_obs_log_path,
            debug_obs_image_dir=debug_obs_image_dir,
        )
        train_cfg = build_train_cfg(env_cfg, run_name=run_name)
        return env_cfg, train_cfg

    def make_env(self, env_cfg: AtariEnvCfg) -> AtariVecEnv:
        return AtariVecEnv(env_cfg, device=env_cfg.device)


# Global singleton, same style as leggedgym's task registry usage.
task_registry = TaskRegistry()
