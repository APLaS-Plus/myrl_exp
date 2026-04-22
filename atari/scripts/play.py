from __future__ import annotations

import argparse
import sys
import torch
from pathlib import Path


def _prepare_python_path() -> Path:
    project_root = Path(__file__).resolve().parents[2]
    rsl_root = project_root / "rsl_rl"

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    if str(rsl_root) not in sys.path:
        sys.path.insert(0, str(rsl_root))

    return project_root


_prepare_python_path()

from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from atari.utils.runtime import resolve_device, set_global_seed  # noqa: E402
from atari.utils.task_registry import task_registry  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Play Atari policy checkpoint")
    parser.add_argument("--task", type=str, default="pong", choices=task_registry.tasks)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--debug-obs", action="store_true")
    parser.add_argument("--debug-obs-steps", type=int, default=20)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)

    env_cfg, train_cfg = task_registry.make_cfgs(
        task=args.task,
        num_envs=1,
        seed=args.seed,
        device=device,
        render_mode="human",
        debug_obs=args.debug_obs,
        debug_obs_steps=args.debug_obs_steps,
        debug_obs_log_path=(
            str(Path(args.checkpoint).resolve().parent / "obs_debug.jsonl")
            if args.debug_obs
            else None
        ),
        debug_obs_image_dir=(
            str(Path(args.checkpoint).resolve().parent / "obs_debug_images")
            if args.debug_obs
            else None
        ),
    )
    env = task_registry.make_env(env_cfg)

    runner = OnPolicyRunner(env=env, train_cfg=train_cfg, log_dir=None, device=device)
    runner.load(args.checkpoint, map_location=device)
    policy = runner.get_inference_policy(device=device)

    episodes_done = 0
    episode_return = torch.zeros(1, dtype=torch.float32, device=device)
    obs = env.get_observations()

    while episodes_done < args.episodes:
        actions = policy(obs)
        obs, rewards, dones, _extras = env.step(actions.to(env.device))
        episode_return += rewards

        if dones[0] > 0:
            episodes_done += 1
            print(f"episode={episodes_done}, return={episode_return.item():.2f}")
            episode_return.zero_()

    env.close()


if __name__ == "__main__":
    main()
