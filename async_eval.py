from __future__ import annotations

import argparse
import json
import shutil
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from torch.utils.tensorboard import SummaryWriter

from custom_policy import CustomAntPolicy  # noqa: F401
from model_runtime import (
    BEST_ASYNC_MODEL_FILENAME,
    CHECKPOINT_METADATA_FILENAME,
    CHECKPOINT_MODEL_FILENAME,
    VECNORMALIZE_FILENAME,
    make_eval_env,
    resolve_env_config,
    resolve_env_config_path,
    resolve_model_path,
    resolve_vecnormalize_path,
)
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy


DEFAULT_EVAL_SEED = 123


@dataclass(frozen=True)
class CheckpointBundle:
    name: str
    path: Path
    num_timesteps: int
    is_final: bool


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Asynchronously evaluate checkpoint bundles for a training run.")
    parser.add_argument("--run-dir", required=True, help="Run directory created by train_ant.py.")
    parser.add_argument("--episodes", type=int, default=5, help="Episodes per checkpoint evaluation.")
    parser.add_argument("--poll-interval", type=float, default=10.0, help="Seconds between checkpoint scans.")
    parser.add_argument("--device", default="cpu", help="Torch device used for evaluation.")
    return parser.parse_args()


def load_existing_results(results_path: Path) -> tuple[set[str], float, bool]:
    processed_checkpoints: set[str] = set()
    best_mean_reward = float("-inf")
    final_processed = False
    if not results_path.is_file():
        return processed_checkpoints, best_mean_reward, final_processed

    for raw_line in results_path.read_text(encoding="utf-8").splitlines():
        if not raw_line.strip():
            continue
        try:
            record = json.loads(raw_line)
        except json.JSONDecodeError:
            continue
        checkpoint_name = record.get("checkpoint_name")
        if isinstance(checkpoint_name, str):
            processed_checkpoints.add(checkpoint_name)
        mean_reward = record.get("mean_reward")
        if isinstance(mean_reward, (int, float)):
            best_mean_reward = max(best_mean_reward, float(mean_reward))
        if bool(record.get("is_final", False)):
            final_processed = True

    return processed_checkpoints, best_mean_reward, final_processed


def list_checkpoint_bundles(checkpoints_dir: Path) -> list[CheckpointBundle]:
    if not checkpoints_dir.is_dir():
        return []

    bundles: list[CheckpointBundle] = []
    for candidate in checkpoints_dir.iterdir():
        if not candidate.is_dir():
            continue
        metadata_path = candidate / CHECKPOINT_METADATA_FILENAME
        if not metadata_path.is_file():
            continue
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue

        if not (candidate / CHECKPOINT_MODEL_FILENAME).is_file():
            continue
        if not (candidate / VECNORMALIZE_FILENAME).is_file():
            continue
        if not (candidate / "env_config.json").is_file():
            continue

        num_timesteps = metadata.get("num_timesteps")
        if not isinstance(num_timesteps, int):
            continue
        is_final = bool(metadata.get("is_final", False))
        bundles.append(
            CheckpointBundle(
                name=candidate.name,
                path=candidate.resolve(),
                num_timesteps=num_timesteps,
                is_final=is_final,
            )
        )

    bundles.sort(key=lambda bundle: (bundle.num_timesteps, 1 if bundle.is_final else 0, bundle.name))
    return bundles


def evaluate_checkpoint_bundle(
    bundle: CheckpointBundle,
    episodes: int,
    device: str,
) -> dict[str, object]:
    model_path = resolve_model_path(str(bundle.path / CHECKPOINT_MODEL_FILENAME))
    vecnormalize_path = resolve_vecnormalize_path(model_path, None, disable_vecnormalize=False)
    env_config_path = resolve_env_config_path(model_path, None)
    env_config = resolve_env_config(env_config_path)
    vec_env = make_eval_env(
        config=env_config,
        render_mode="none",
        seed=DEFAULT_EVAL_SEED,
        vecnormalize_path=vecnormalize_path,
    )
    model = PPO.load(str(model_path), env=vec_env, device=device)
    success_buffer: list[bool] = []

    def log_success(locals_: dict[str, object], globals_: dict[str, object]) -> None:
        del globals_
        info = locals_.get("info")
        done = locals_.get("done")
        if not done or not isinstance(info, dict):
            return
        maybe_success = info.get("is_success")
        if maybe_success is not None:
            success_buffer.append(bool(maybe_success))

    try:
        episode_rewards, episode_lengths = evaluate_policy(
            model,
            vec_env,
            n_eval_episodes=episodes,
            deterministic=True,
            return_episode_rewards=True,
            callback=log_success,
        )
    finally:
        vec_env.close()

    mean_reward = float(np.mean(episode_rewards))
    std_reward = float(np.std(episode_rewards))
    mean_ep_length = float(np.mean(episode_lengths))
    std_ep_length = float(np.std(episode_lengths))
    success_rate = float(np.mean(success_buffer)) if success_buffer else None
    return {
        "checkpoint_name": bundle.name,
        "checkpoint_dir": str(bundle.path),
        "num_timesteps": bundle.num_timesteps,
        "is_final": bundle.is_final,
        "episodes": episodes,
        "mean_reward": mean_reward,
        "std_reward": std_reward,
        "mean_ep_length": mean_ep_length,
        "std_ep_length": std_ep_length,
        "success_rate": success_rate,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
    }


def append_result(results_path: Path, result: dict[str, object]) -> None:
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with results_path.open("a", encoding="utf-8") as file_handle:
        file_handle.write(json.dumps(result, ensure_ascii=False) + "\n")


def replace_directory(temp_dir: Path, destination_dir: Path) -> None:
    backup_dir: Path | None = None
    if destination_dir.exists():
        backup_dir = destination_dir.with_name(f".old-{destination_dir.name}-{uuid.uuid4().hex}")
        destination_dir.rename(backup_dir)
    try:
        temp_dir.rename(destination_dir)
    except Exception:
        if backup_dir is not None and backup_dir.exists() and not destination_dir.exists():
            backup_dir.rename(destination_dir)
        raise
    else:
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)


def update_best_async_artifacts(
    run_dir: Path,
    bundle: CheckpointBundle,
    result: dict[str, object],
) -> Path:
    best_dir = run_dir / "models" / "best_async"
    temp_dir = run_dir / "models" / f".tmp-best_async-{uuid.uuid4().hex}"
    temp_dir.mkdir(parents=True, exist_ok=False)
    try:
        shutil.copy2(bundle.path / CHECKPOINT_MODEL_FILENAME, temp_dir / BEST_ASYNC_MODEL_FILENAME)
        shutil.copy2(bundle.path / VECNORMALIZE_FILENAME, temp_dir / VECNORMALIZE_FILENAME)
        shutil.copy2(bundle.path / "env_config.json", temp_dir / "env_config.json")
        (temp_dir / "metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
        replace_directory(temp_dir, best_dir)
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return best_dir


def write_tensorboard_metrics(writer: SummaryWriter, result: dict[str, object]) -> None:
    step = int(result["num_timesteps"])
    writer.add_scalar("async_eval/mean_reward", float(result["mean_reward"]), step)
    writer.add_scalar("async_eval/std_reward", float(result["std_reward"]), step)
    writer.add_scalar("async_eval/mean_ep_length", float(result["mean_ep_length"]), step)
    writer.add_scalar("async_eval/std_ep_length", float(result["std_ep_length"]), step)
    success_rate = result.get("success_rate")
    if isinstance(success_rate, (int, float)):
        writer.add_scalar("async_eval/success_rate", float(success_rate), step)
    writer.flush()


def main() -> None:
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    checkpoints_dir = run_dir / "models" / "checkpoints"
    results_path = run_dir / "logs" / "async_eval" / "results.jsonl"
    tensorboard_dir = run_dir / "logs" / "tensorboard"
    processed_checkpoints, best_mean_reward, final_processed = load_existing_results(results_path)

    print(f"run_dir={run_dir}")
    print(f"checkpoints_dir={checkpoints_dir}")
    print(f"results_path={results_path}")
    print(f"tensorboard_dir={tensorboard_dir}")
    print(f"episodes={args.episodes}")
    print(f"poll_interval={args.poll_interval}")
    print(f"device={args.device}")

    if final_processed:
        print("final checkpoint already processed; exiting.")
        return

    writer = SummaryWriter(log_dir=str(tensorboard_dir))
    try:
        while True:
            bundles = list_checkpoint_bundles(checkpoints_dir)
            pending_bundles = [bundle for bundle in bundles if bundle.name not in processed_checkpoints]
            if not pending_bundles:
                time.sleep(args.poll_interval)
                continue

            for bundle in pending_bundles:
                print(f"evaluating checkpoint={bundle.name} timesteps={bundle.num_timesteps}")
                result = evaluate_checkpoint_bundle(
                    bundle=bundle,
                    episodes=args.episodes,
                    device=args.device,
                )
                append_result(results_path, result)
                write_tensorboard_metrics(writer, result)
                processed_checkpoints.add(bundle.name)
                print(
                    "mean_reward="
                    f"{float(result['mean_reward']):.2f} std_reward={float(result['std_reward']):.2f} "
                    f"success_rate={result.get('success_rate')}"
                )

                if float(result["mean_reward"]) > best_mean_reward:
                    best_mean_reward = float(result["mean_reward"])
                    best_dir = update_best_async_artifacts(run_dir, bundle, result)
                    print(f"new_best_async={best_dir}")

                if bundle.is_final:
                    print("final checkpoint processed; exiting.")
                    return
    finally:
        writer.close()


if __name__ == "__main__":
    main()
