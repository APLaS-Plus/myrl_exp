from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path


def _prepare_python_path() -> Path:
    project_root = Path(__file__).resolve().parents[2]
    rsl_root = project_root / "rsl_rl"

    if str(project_root) not in sys.path:
        sys.path.insert(0, str(project_root))
    if str(rsl_root) not in sys.path:
        sys.path.insert(0, str(rsl_root))

    return project_root


PROJECT_ROOT = _prepare_python_path()

from rsl_rl.runners import OnPolicyRunner  # noqa: E402
from atari.utils.runtime import resolve_device, set_global_seed  # noqa: E402
from atari.utils.task_registry import task_registry  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("Train Atari policy with rsl_rl")
    parser.add_argument("--task", type=str, default="pong", choices=task_registry.tasks)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--log-root", type=str, default="runs/atari")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--checkpoint", type=str, default=None)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_global_seed(args.seed)
    device = resolve_device(args.device)

    timestamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = args.run_name or f"{args.task}_{timestamp}"
    log_dir = PROJECT_ROOT / args.log_root / run_name

    env_cfg, train_cfg = task_registry.make_cfgs(
        task=args.task,
        num_envs=args.num_envs,
        seed=args.seed,
        device=device,
        run_name=run_name,
    )
    env = task_registry.make_env(env_cfg)

    runner = OnPolicyRunner(
        env=env, train_cfg=train_cfg, log_dir=str(log_dir), device=device
    )
    if args.checkpoint:
        runner.load(args.checkpoint, map_location=device)

    runner.learn(num_learning_iterations=args.iterations)
    env.close()


if __name__ == "__main__":
    main()
