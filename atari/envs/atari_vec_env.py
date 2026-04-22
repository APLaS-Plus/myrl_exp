from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import gymnasium as gym
import ale_py
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from tensordict import TensorDict
from matplotlib import colormaps
from PIL import Image, ImageDraw, ImageFont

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
        self._debug_obs_calls = 0
        self._last_action_env0: int | None = None
        self._debug_obs_image_dir = (
            Path(cfg.debug_obs_image_dir) if cfg.debug_obs_image_dir else None
        )
        if self._debug_obs_image_dir is not None:
            self._debug_obs_image_dir.mkdir(parents=True, exist_ok=True)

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
        self._last_action_env0 = int(action_indices[0]) if action_indices.size > 0 else None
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

        if self.cfg.debug_obs and self._debug_obs_calls < self.cfg.debug_obs_steps:
            raw_obs = np.asarray(obs_np[0])
            processed_obs = image[0].detach().cpu()
            raw_nonzero = float(np.count_nonzero(raw_obs) / raw_obs.size)
            processed_nonzero = float(
                torch.count_nonzero(processed_obs).item() / processed_obs.numel()
            )
            raw_preview_path = None
            processed_preview_path = None
            data_path = None
            if self._debug_obs_image_dir is not None:
                data_path = self._debug_obs_image_dir / f"step_{self._debug_obs_calls:04d}_data.npz"
                raw_preview_path = self._debug_obs_image_dir / f"step_{self._debug_obs_calls:04d}_raw_preview.png"
                processed_preview_path = self._debug_obs_image_dir / f"step_{self._debug_obs_calls:04d}_processed_preview.png"
                np.savez_compressed(
                    data_path,
                    raw_obs=raw_obs,
                    processed_obs=processed_obs.numpy(),
                )
                self._save_stack_preview(raw_obs, raw_preview_path, colorize=False, title="raw stack")
                self._save_stack_preview(
                    processed_obs.numpy(),
                    processed_preview_path,
                    colorize=True,
                    title="normalized stack",
                )
            debug_record = {
                "step": self._debug_obs_calls,
                "env0_action": self._last_action_env0,
                "raw_shape": list(raw_obs.shape),
                "raw_dtype": str(raw_obs.dtype),
                "raw_min": int(raw_obs.min()),
                "raw_max": int(raw_obs.max()),
                "raw_mean": float(raw_obs.mean()),
                "raw_nonzero": raw_nonzero,
                "proc_min": float(processed_obs.min().item()),
                "proc_max": float(processed_obs.max().item()),
                "proc_mean": float(processed_obs.mean().item()),
                "proc_nonzero": processed_nonzero,
                "data_path": str(data_path) if data_path else None,
                "raw_preview_path": str(raw_preview_path)
                if raw_preview_path
                else None,
                "processed_preview_path": str(processed_preview_path)
                if processed_preview_path
                else None,
            }
            if self.cfg.debug_obs_log_path:
                with open(self.cfg.debug_obs_log_path, "a", encoding="utf-8") as file:
                    file.write(json.dumps(debug_record, ensure_ascii=True) + "\n")
            self._debug_obs_calls += 1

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

    def _save_stack_preview(
        self, obs: np.ndarray | torch.Tensor, path: Path, colorize: bool, title: str
    ) -> None:
        array = np.asarray(obs)
        frames = self._split_debug_frames(array)
        if not frames:
            return

        tile_scale = 3
        tile_width = frames[0].shape[-1] * tile_scale
        tile_height = frames[0].shape[-2] * tile_scale
        columns = 2 if len(frames) > 1 else 1
        rows = math.ceil(len(frames) / columns)
        header_height = 28
        padding = 12
        label_height = 16
        canvas_width = padding * (columns + 1) + columns * tile_width
        canvas_height = (
            padding * (rows + 1)
            + header_height
            + rows * (tile_height + label_height)
        )

        canvas = Image.new("RGB", (canvas_width, canvas_height), color=(248, 248, 248))
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.load_default()
        draw.text((padding, padding), title, fill=(0, 0, 0), font=font)

        for index, frame in enumerate(frames):
            row = index // columns
            column = index % columns
            x = padding + column * (tile_width + padding)
            y = padding + header_height + row * (tile_height + label_height + padding)
            preview = self._frame_to_preview(frame, colorize=colorize, tile_width=tile_width, tile_height=tile_height)
            canvas.paste(preview, (x, y))
            label = f"f{index} min={int(np.min(frame))} max={int(np.max(frame))}"
            text_y = y + tile_height + 2
            draw.text((x, text_y), label, fill=(0, 0, 0), font=font)

        canvas.save(path)

    def _split_debug_frames(self, array: np.ndarray) -> list[np.ndarray]:
        if array.ndim == 2:
            return [array]
        if array.ndim == 3 and array.shape[0] <= 8 and array.shape[1] == array.shape[2]:
            return [array[index] for index in range(array.shape[0])]
        if array.ndim == 3 and array.shape[-1] == 1:
            return [array.squeeze(-1)]
        if array.ndim == 3 and array.shape[-1] == 3:
            return [array]
        if array.ndim == 4 and array.shape[-1] == 1:
            return [array[index].squeeze(-1) for index in range(array.shape[0])]
        return [np.squeeze(array)]

    def _frame_to_preview(
        self,
        frame: np.ndarray,
        colorize: bool,
        tile_width: int,
        tile_height: int,
    ) -> Image.Image:
        array = np.asarray(frame)
        if array.ndim == 3 and array.shape[-1] == 1:
            array = array.squeeze(-1)

        if np.issubdtype(array.dtype, np.floating):
            normalized = np.clip(array, 0.0, 1.0)
            grayscale = (normalized * 255.0).astype(np.uint8)
        else:
            grayscale = np.clip(array, 0, 255).astype(np.uint8)
            normalized = grayscale.astype(np.float32) / 255.0

        if colorize:
            rgba = colormaps["viridis"](normalized)[..., :3]
            preview_array = (rgba * 255.0).astype(np.uint8)
            image = Image.fromarray(preview_array, mode="RGB")
        else:
            image = Image.fromarray(grayscale, mode="L").convert("RGB")

        return image.resize((tile_width, tile_height), resample=Image.Resampling.NEAREST)
