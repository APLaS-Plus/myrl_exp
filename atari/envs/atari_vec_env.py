from __future__ import annotations

import numpy as np
import torch
import gymnasium as gym
import ale_py
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from tensordict import TensorDict

from atari.config.atari_env_cfg import AtariEnvCfg
from rsl_rl.env import VecEnv


class AtariVecEnv(VecEnv):
    """Gymnasium Atari vector env adapter compatible with rsl_rl VecEnv."""

    def __init__(self, cfg: AtariEnvCfg, device: str = "cpu") -> None:
        gym.register_envs(ale_py)

        self.cfg = cfg
        self.device = device
        self.num_envs = cfg.num_envs

        env_fns = [self._make_env_fn(i) for i in range(cfg.num_envs)]
        self._envs = gym.vector.AsyncVectorEnv(env_fns)

        self.num_actions = int(self._envs.single_action_space.n)
        self.max_episode_length = cfg.max_episode_length
        self.episode_length_buf = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )

        self._obs_np, _ = self._envs.reset(seed=cfg.seed)
        self._policy_obs = torch.zeros(
            self.num_envs, 1, dtype=torch.float32, device=self.device
        )

    def _make_env_fn(self, env_index: int):
        seed = self.cfg.seed + env_index

        def _factory():
            env = gym.make(
                self.cfg.env_id,
                frameskip=1,
                render_mode=self.cfg.render_mode,
                repeat_action_probability=self.cfg.repeat_action_probability,
                full_action_space=self.cfg.full_action_space,
            )
            env = AtariPreprocessing(
                env,
                noop_max=self.cfg.noop_max,
                frame_skip=self.cfg.frame_skip,
                screen_size=self.cfg.screen_size,
                terminal_on_life_loss=self.cfg.terminal_on_life_loss,
                grayscale_obs=self.cfg.grayscale_obs,
                grayscale_newaxis=self.cfg.grayscale_newaxis,
                scale_obs=self.cfg.scale_obs,
            )
            env = FrameStackObservation(env, stack_size=self.cfg.stack_size)
            env = gym.wrappers.RecordEpisodeStatistics(env)
            if self.cfg.clip_reward:
                env = gym.wrappers.TransformReward(
                    env, lambda reward: float(np.sign(reward))
                )
            env.reset(seed=seed)
            return env

        return _factory

    def get_observations(self) -> TensorDict:
        return self._to_tensordict(self._obs_np)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        action_indices = self._to_action_indices(actions)
        obs_np, rewards_np, terminated_np, truncated_np, infos = self._envs.step(
            action_indices
        )

        self._obs_np = obs_np

        dones_np = np.logical_or(terminated_np, truncated_np)
        rewards = torch.as_tensor(rewards_np, dtype=torch.float32, device=self.device)
        dones = torch.as_tensor(
            dones_np.astype(np.float32), dtype=torch.float32, device=self.device
        )
        time_outs = torch.as_tensor(
            truncated_np.astype(np.float32), dtype=torch.float32, device=self.device
        )

        self.episode_length_buf += 1
        self.episode_length_buf[dones.bool()] = 0

        extras: dict = {
            "time_outs": time_outs,
        }

        if "final_info" in infos:
            final_returns = []
            final_lengths = []
            for final_info in infos["final_info"]:
                if final_info is not None and "episode" in final_info:
                    final_returns.append(float(np.asarray(final_info["episode"]["r"])))
                    final_lengths.append(float(np.asarray(final_info["episode"]["l"])))
            if final_returns:
                extras["log"] = {
                    "/ep_return": torch.as_tensor(
                        final_returns, dtype=torch.float32, device=self.device
                    ),
                    "/ep_length": torch.as_tensor(
                        final_lengths, dtype=torch.float32, device=self.device
                    ),
                }

        return self._to_tensordict(self._obs_np), rewards, dones, extras

    def close(self) -> None:
        self._envs.close()

    def _to_tensordict(self, obs_np: np.ndarray) -> TensorDict:
        image = torch.as_tensor(obs_np, dtype=torch.float32, device=self.device)

        # Handle grayscale_newaxis=True where observation shape can be [N, S, H, W, 1].
        if image.ndim == 5 and image.shape[-1] == 1:
            image = image.squeeze(-1)
        elif image.ndim == 5:
            image = image.permute(0, 1, 4, 2, 3).reshape(
                image.shape[0],
                image.shape[1] * image.shape[4],
                image.shape[2],
                image.shape[3],
            )

        if self.cfg.normalize_obs:
            image = image / 255.0

        return TensorDict(
            {
                "policy": self._policy_obs,
                "image": image,
            },
            batch_size=[self.num_envs],
            device=self.device,
        )

    def _to_action_indices(self, actions: torch.Tensor) -> np.ndarray:
        if actions.ndim == 2 and actions.shape[-1] == self.num_actions:
            actions = actions.argmax(dim=-1)
        elif actions.ndim == 2 and actions.shape[-1] == 1:
            actions = actions.squeeze(-1)

        return actions.to(dtype=torch.long).detach().cpu().numpy()
