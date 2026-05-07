from __future__ import annotations

import argparse
import json
import shutil
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from torch import nn

from custom_policy import CustomAntPolicy
from goal_ant_env import (
    ANT_V5_TASK_MODE,
    ENV_CONFIG_FILENAME,
    GOAL_TASK_MODE,
    build_goal_ant_config,
    load_env_config,
    make_ant_env,
    parse_bool_choice,
    save_env_config,
)
from model_runtime import (
    CHECKPOINT_METADATA_FILENAME,
    CHECKPOINT_MODEL_FILENAME,
    VECNORMALIZE_FILENAME,
    resolve_env_config_path,
    resolve_model_path,
    resolve_required_vecnormalize_path,
)
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback, CallbackList, EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize


ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
}

VEC_ENV_TYPES = {
    "dummy": DummyVecEnv,
    "subproc": SubprocVecEnv,
}

EVAL_MODES = ("sync", "async", "off")


def build_learning_rate_schedule(
    initial_learning_rate: float,
    schedule_name: str,
    final_learning_rate: float,
):
    if schedule_name == "constant":
        return initial_learning_rate

    if schedule_name == "linear":
        if final_learning_rate > initial_learning_rate:
            raise ValueError("Final learning rate must be <= initial learning rate for linear annealing.")

        def linear_schedule(progress_remaining: float) -> float:
            progress_done = 1.0 - progress_remaining
            return initial_learning_rate + (final_learning_rate - initial_learning_rate) * progress_done

        return linear_schedule

    raise ValueError(f"Unsupported learning-rate schedule: {schedule_name}")


def parse_hidden_dims(raw_value: str) -> tuple[int, ...]:
    hidden_dims = tuple(int(piece.strip()) for piece in raw_value.split(",") if piece.strip())
    if not hidden_dims:
        raise argparse.ArgumentTypeError("Hidden dimensions must contain at least one integer.")
    return hidden_dims


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on Ant-v5 or the local goal-navigation Ant task.")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Total environment steps to train.")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel env instances.")
    parser.add_argument(
        "--vec-env-type",
        choices=tuple(VEC_ENV_TYPES),
        default="dummy",
        help="Vectorized environment backend. Use 'subproc' for true multi-process environment stepping.",
    )
    parser.add_argument("--n-steps", type=int, default=2048, help="PPO rollout length per env.")
    parser.add_argument("--batch-size", type=int, default=256, help="PPO minibatch size.")
    parser.add_argument("--learning-rate", type=float, default=3e-4, help="Optimizer learning rate.")
    parser.add_argument(
        "--lr-schedule",
        choices=("constant", "linear"),
        default="linear",
        help="Learning-rate schedule. 'linear' anneals from --learning-rate to --learning-rate-final.",
    )
    parser.add_argument(
        "--learning-rate-final",
        type=float,
        default=0.0,
        help="Final learning rate used by the annealing schedule.",
    )
    parser.add_argument(
        "--ent-coef",
        type=float,
        default=0.001,
        help="Entropy bonus coefficient. Higher values encourage more exploration.",
    )
    parser.add_argument(
        "--target-kl",
        type=float,
        default=0.02,
        help="Optional PPO target KL for early stopping within an update. Disabled when omitted.",
    )
    parser.add_argument("--eval-freq", type=int, default=20_000, help="Evaluate every N environment steps.")
    parser.add_argument("--eval-episodes", type=int, default=5, help="Episodes per evaluation run.")
    parser.add_argument(
        "--eval-mode",
        choices=EVAL_MODES,
        default="sync",
        help="Evaluation mode. 'sync' uses EvalCallback, 'async' relies on checkpoint bundles, 'off' disables eval.",
    )
    parser.add_argument(
        "--checkpoint-freq",
        type=int,
        default=100_000,
        help="Write a checkpoint bundle every N environment steps. Use 0 to disable periodic bundles.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        default="cpu",
        help="Torch device, for example: cpu, cuda, auto. PPO with an MLP policy is often faster on cpu.",
    )
    parser.add_argument(
        "--actor-hidden-dims",
        type=parse_hidden_dims,
        default=(64, 64),
        help="Comma-separated hidden dimensions for the actor MLP, for example: 64,64 or 256,256.",
    )
    parser.add_argument(
        "--critic-hidden-dims",
        type=parse_hidden_dims,
        default=(64, 64),
        help="Comma-separated hidden dimensions for the critic MLP, for example: 64,64 or 256,256.",
    )
    parser.add_argument(
        "--activation",
        choices=sorted(ACTIVATIONS),
        default="tanh",
        help="Hidden-layer activation function for the custom policy.",
    )
    parser.add_argument(
        "--resume-model",
        default=None,
        help="Optional trained SB3 model to continue training from.",
    )
    parser.add_argument(
        "--resume-vecnormalize",
        default=None,
        help="Optional VecNormalize statistics to resume from. Defaults to the nearest vecnormalize.pkl near --resume-model.",
    )
    parser.add_argument(
        "--resume-env-config",
        default=None,
        help="Optional env_config.json to resume from. Defaults to the nearest env_config.json near --resume-model.",
    )
    parser.add_argument(
        "--task-mode",
        choices=(GOAL_TASK_MODE, ANT_V5_TASK_MODE),
        default=GOAL_TASK_MODE,
        help="Environment task mode. The default is the local goal-navigation task.",
    )
    parser.add_argument(
        "--spawn-range",
        type=float,
        default=5.0,
        help="Goal mode only. Spawn x/y is sampled uniformly from [-spawn-range, spawn-range].",
    )
    parser.add_argument(
        "--target-range",
        type=float,
        default=5.0,
        help="Goal mode only. Target x/y is sampled uniformly from [-target-range, target-range].",
    )
    parser.add_argument(
        "--min-spawn-target-distance",
        type=float,
        default=2.0,
        help="Goal mode only. Minimum initial distance between spawn and target.",
    )
    parser.add_argument(
        "--success-distance",
        type=float,
        default=0.2,
        help="Goal mode only. Episode succeeds when the torso is within this distance of the target.",
    )
    parser.add_argument(
        "--success-reward",
        type=float,
        default=100.0,
        help="Goal mode only. One-time bonus reward applied when the target is reached.",
    )
    parser.add_argument(
        "--approach-reward-scale",
        type=float,
        default=10.0,
        help="Goal mode only. Scale applied to distance improvement each step.",
    )
    parser.add_argument(
        "--step-penalty",
        type=float,
        default=0.1,
        help="Goal mode only. Fixed reward penalty applied every step.",
    )
    parser.add_argument(
        "--torso-angular-velocity-penalty-weight",
        type=float,
        default=0.05,
        help="Goal mode only. Weight for the squared torso angular-velocity penalty.",
    )
    parser.add_argument(
        "--torso-z-velocity-penalty-weight",
        type=float,
        default=0.5,
        help="Goal mode only. Weight for the squared torso z-velocity penalty.",
    )
    parser.add_argument(
        "--render-target",
        type=parse_bool_choice,
        default=True,
        help="Goal mode only. Whether runtime rendering shows a target marker. Use true or false.",
    )
    parser.add_argument(
        "--run-name",
        default=None,
        help="Optional run folder name. Defaults to ant-goal-<timestamp> or ant-v5-<timestamp>.",
    )
    parser.add_argument(
        "--no-final-eval",
        action="store_true",
        help="Skip the final evaluate_policy() pass after training.",
    )
    return parser.parse_args()


def make_output_dirs(run_name: str) -> tuple[Path, Path, Path]:
    run_dir = Path("runs") / run_name
    model_dir = run_dir / "models"
    log_dir = run_dir / "logs"
    for path in (run_dir, model_dir, log_dir):
        path.mkdir(parents=True, exist_ok=True)
    return run_dir, model_dir, log_dir


def write_tensorboard_launcher(run_dir: Path, log_dir: Path) -> Path:
    project_root = Path(__file__).resolve().parent
    python_exe = (project_root / ".venv" / "Scripts" / "python.exe").resolve()
    tensorboard_log_dir = (log_dir / "tensorboard").resolve()
    launcher_path = run_dir / "start_tensorboard.cmd"
    launcher_path.write_text(
        "\n".join(
            [
                "@echo off",
                "setlocal",
                f'set "PYTHON_EXE={python_exe}"',
                f'set "LOGDIR={tensorboard_log_dir}"',
                'if not exist "%PYTHON_EXE%" (',
                '  echo Python executable not found: %PYTHON_EXE%',
                "  exit /b 1",
                ")",
                'echo Starting TensorBoard for "%LOGDIR%"',
                'start "TensorBoard" "%PYTHON_EXE%" -m tensorboard.main --logdir "%LOGDIR%"',
                "timeout /t 3 /nobreak >nul",
                'start "" "http://localhost:6006"',
                "endlocal",
                "",
            ]
        ),
        encoding="ascii",
    )
    return launcher_path


def write_async_eval_launcher(run_dir: Path) -> Path:
    project_root = Path(__file__).resolve().parent
    python_exe = (project_root / ".venv" / "Scripts" / "python.exe").resolve()
    evaluator_script = (project_root / "async_eval.py").resolve()
    launcher_path = run_dir / "start_async_eval.cmd"
    launcher_path.write_text(
        "\n".join(
            [
                "@echo off",
                "setlocal",
                f'set "PYTHON_EXE={python_exe}"',
                f'set "ASYNC_EVAL_SCRIPT={evaluator_script}"',
                f'set "RUN_DIR={run_dir.resolve()}"',
                'if not exist "%PYTHON_EXE%" (',
                '  echo Python executable not found: %PYTHON_EXE%',
                "  exit /b 1",
                ")",
                'if not exist "%ASYNC_EVAL_SCRIPT%" (',
                '  echo Async evaluator not found: %ASYNC_EVAL_SCRIPT%',
                "  exit /b 1",
                ")",
                'echo Evaluating checkpoints under "%RUN_DIR%"',
                'start "Async Eval" "%PYTHON_EXE%" "%ASYNC_EVAL_SCRIPT%" --run-dir "%RUN_DIR%" %*',
                "endlocal",
                "",
            ]
        ),
        encoding="ascii",
    )
    return launcher_path


def write_model_launcher(run_dir: Path, model_dir: Path, env_config_path: Path) -> Path:
    project_root = Path(__file__).resolve().parent
    python_exe = (project_root / ".venv" / "Scripts" / "python.exe").resolve()
    runner_script = (project_root / "run_ant_model.py").resolve()
    model_path = (model_dir / "ppo_ant_v5_final.zip").resolve()
    vecnormalize_path = (model_dir / VECNORMALIZE_FILENAME).resolve()
    env_config_path = env_config_path.resolve()
    launcher_path = run_dir / "run_model.bat"
    launcher_path.write_text(
        "\n".join(
            [
                "@echo off",
                "setlocal",
                f'set "PYTHON_EXE={python_exe}"',
                f'set "RUNNER_SCRIPT={runner_script}"',
                f'set "MODEL_PATH={model_path}"',
                f'set "VECNORMALIZE_PATH={vecnormalize_path}"',
                f'set "ENV_CONFIG_PATH={env_config_path}"',
                'if not exist "%PYTHON_EXE%" (',
                '  echo Python executable not found: %PYTHON_EXE%',
                "  exit /b 1",
                ")",
                'if not exist "%RUNNER_SCRIPT%" (',
                '  echo Runner script not found: %RUNNER_SCRIPT%',
                "  exit /b 1",
                ")",
                'if not exist "%MODEL_PATH%" (',
                '  echo Model file not found yet: %MODEL_PATH%',
                '  echo Finish training first, then run this launcher again.',
                "  exit /b 1",
                ")",
                'echo Running model: "%MODEL_PATH%"',
                'if exist "%ENV_CONFIG_PATH%" (',
                '  if exist "%VECNORMALIZE_PATH%" (',
                '    "%PYTHON_EXE%" "%RUNNER_SCRIPT%" --model "%MODEL_PATH%" --vecnormalize "%VECNORMALIZE_PATH%" --env-config "%ENV_CONFIG_PATH%" --render-mode human %*',
                "  ) else (",
                '    "%PYTHON_EXE%" "%RUNNER_SCRIPT%" --model "%MODEL_PATH%" --env-config "%ENV_CONFIG_PATH%" --render-mode human %*',
                "  )",
                ") else (",
                '  if exist "%VECNORMALIZE_PATH%" (',
                '    "%PYTHON_EXE%" "%RUNNER_SCRIPT%" --model "%MODEL_PATH%" --vecnormalize "%VECNORMALIZE_PATH%" --render-mode human %*',
                "  ) else (",
                '    "%PYTHON_EXE%" "%RUNNER_SCRIPT%" --model "%MODEL_PATH%" --render-mode human %*',
                "  )",
                ")",
                "set EXIT_CODE=%ERRORLEVEL%",
                'if "%~1"=="" pause',
                "endlocal & exit /b %EXIT_CODE%",
                "",
            ]
        ),
        encoding="ascii",
    )
    return launcher_path


def build_base_vec_env(config, seed: int, n_envs: int, monitor_dir: Path, vec_env_type: str):
    return make_vec_env(
        make_ant_env,
        n_envs=n_envs,
        seed=seed,
        monitor_dir=str(monitor_dir),
        vec_env_cls=VEC_ENV_TYPES[vec_env_type],
        env_kwargs={
            "config": config,
            "render_mode": None,
        },
    )


def build_train_env(
    config,
    seed: int,
    n_envs: int,
    monitor_dir: Path,
    vec_env_type: str,
    resume_vecnormalize_path: Path | None = None,
) -> VecNormalize:
    vec_env = build_base_vec_env(config, seed, n_envs, monitor_dir, vec_env_type)
    if resume_vecnormalize_path is None:
        return VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    normalized_env = VecNormalize.load(str(resume_vecnormalize_path), vec_env)
    normalized_env.training = True
    normalized_env.norm_reward = True
    return normalized_env


def build_eval_env(
    config,
    seed: int,
    monitor_dir: Path,
    vec_env_type: str,
    resume_vecnormalize_path: Path | None = None,
) -> VecNormalize:
    vec_env = build_base_vec_env(config, seed, 1, monitor_dir, vec_env_type)
    if resume_vecnormalize_path is None:
        return VecNormalize(vec_env, norm_obs=True, norm_reward=False, training=False, clip_obs=10.0)

    normalized_env = VecNormalize.load(str(resume_vecnormalize_path), vec_env)
    normalized_env.training = False
    normalized_env.norm_reward = False
    return normalized_env


def format_checkpoint_name(num_timesteps: int, is_final: bool) -> str:
    prefix = "final" if is_final else "step"
    return f"{prefix}_{num_timesteps:012d}"


def write_checkpoint_bundle(
    model: PPO,
    train_env: VecNormalize,
    checkpoints_dir: Path,
    env_config_path: Path,
    num_timesteps: int,
    is_final: bool,
) -> Path:
    checkpoints_dir.mkdir(parents=True, exist_ok=True)
    bundle_name = format_checkpoint_name(num_timesteps, is_final=is_final)
    final_dir = checkpoints_dir / bundle_name
    if final_dir.exists():
        return final_dir

    temp_dir = checkpoints_dir / f".tmp-{bundle_name}-{uuid.uuid4().hex}"
    temp_dir.mkdir(parents=True, exist_ok=False)
    try:
        model.save(str(temp_dir / CHECKPOINT_MODEL_FILENAME))
        train_env.save(str(temp_dir / VECNORMALIZE_FILENAME))
        shutil.copy2(env_config_path, temp_dir / ENV_CONFIG_FILENAME)
        metadata = {
            "bundle_name": bundle_name,
            "num_timesteps": int(num_timesteps),
            "is_final": bool(is_final),
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_filename": CHECKPOINT_MODEL_FILENAME,
            "vecnormalize_filename": VECNORMALIZE_FILENAME,
            "env_config_filename": ENV_CONFIG_FILENAME,
        }
        (temp_dir / CHECKPOINT_METADATA_FILENAME).write_text(
            json.dumps(metadata, indent=2),
            encoding="utf-8",
        )
        temp_dir.rename(final_dir)
    except Exception:
        if temp_dir.exists():
            shutil.rmtree(temp_dir, ignore_errors=True)
        raise
    return final_dir


class CheckpointBundleCallback(BaseCallback):
    def __init__(
        self,
        checkpoint_freq: int,
        checkpoints_dir: Path,
        env_config_path: Path,
        train_env: VecNormalize,
    ) -> None:
        super().__init__(verbose=0)
        self.checkpoint_freq = checkpoint_freq
        self.checkpoints_dir = checkpoints_dir
        self.env_config_path = env_config_path
        self.train_env = train_env
        self.next_checkpoint_step: int | None = None

    def _init_callback(self) -> None:
        if self.checkpoint_freq <= 0:
            self.next_checkpoint_step = None
            return
        current_step = int(self.model.num_timesteps)
        self.next_checkpoint_step = ((current_step // self.checkpoint_freq) + 1) * self.checkpoint_freq

    def _on_step(self) -> bool:
        if self.next_checkpoint_step is None:
            return True

        current_step = int(self.model.num_timesteps)
        if current_step >= self.next_checkpoint_step:
            write_checkpoint_bundle(
                model=self.model,
                train_env=self.train_env,
                checkpoints_dir=self.checkpoints_dir,
                env_config_path=self.env_config_path,
                num_timesteps=current_step,
                is_final=False,
            )
            self.next_checkpoint_step = ((current_step // self.checkpoint_freq) + 1) * self.checkpoint_freq
        return True


def build_callbacks(
    args: argparse.Namespace,
    model_dir: Path,
    log_dir: Path,
    env_config_path: Path,
    train_env: VecNormalize,
    eval_env: VecNormalize | None,
) -> BaseCallback | None:
    callbacks: list[BaseCallback] = []
    if args.checkpoint_freq > 0:
        callbacks.append(
            CheckpointBundleCallback(
                checkpoint_freq=args.checkpoint_freq,
                checkpoints_dir=model_dir / "checkpoints",
                env_config_path=env_config_path,
                train_env=train_env,
            )
        )

    if args.eval_mode == "sync":
        if eval_env is None:
            raise ValueError("eval_env must be provided when eval_mode=sync")
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path=str(model_dir / "best"),
                log_path=str(log_dir / "eval"),
                eval_freq=max(args.eval_freq // args.n_envs, 1),
                n_eval_episodes=args.eval_episodes,
                deterministic=True,
                render=False,
            )
        )

    if not callbacks:
        return None
    if len(callbacks) == 1:
        return callbacks[0]
    return CallbackList(callbacks)


def print_sync_eval_ignored(eval_mode: str) -> None:
    print(
        f"sync-only, ignored for eval_mode={eval_mode}: "
        "--eval-freq --eval-episodes --no-final-eval"
    )


def main() -> None:
    args = parse_args()
    resume_model_path = resolve_model_path(args.resume_model) if args.resume_model is not None else None
    resume_vecnormalize_path = None
    resume_env_config_path = None
    if resume_model_path is not None:
        resume_vecnormalize_path = resolve_required_vecnormalize_path(
            resume_model_path,
            args.resume_vecnormalize,
        )
        resume_env_config_path = resolve_env_config_path(
            resume_model_path,
            args.resume_env_config,
        )

    if resume_env_config_path is not None:
        env_config = load_env_config(resume_env_config_path)
    else:
        env_config = build_goal_ant_config(
            task_mode=args.task_mode,
            spawn_range=args.spawn_range,
            target_range=args.target_range,
            min_spawn_target_distance=args.min_spawn_target_distance,
            success_distance=args.success_distance,
            success_reward=args.success_reward,
            approach_reward_scale=args.approach_reward_scale,
            step_penalty=args.step_penalty,
            torso_angular_velocity_penalty_weight=args.torso_angular_velocity_penalty_weight,
            torso_z_velocity_penalty_weight=args.torso_z_velocity_penalty_weight,
            render_target=args.render_target,
        )

    timestamp = time.strftime("%Y%m%d-%H%M%S")
    default_run_prefix = "ant-goal" if env_config.task_mode == GOAL_TASK_MODE else "ant-v5"
    run_name = args.run_name or f"{default_run_prefix}-{timestamp}"
    run_dir, model_dir, log_dir = make_output_dirs(run_name)
    env_config_path = run_dir / ENV_CONFIG_FILENAME
    save_env_config(env_config_path, env_config)
    tensorboard_launcher = write_tensorboard_launcher(run_dir, log_dir)
    async_eval_launcher = write_async_eval_launcher(run_dir)
    model_launcher = write_model_launcher(run_dir, model_dir, env_config_path)
    activation_fn = ACTIVATIONS[args.activation]
    learning_rate = build_learning_rate_schedule(
        args.learning_rate,
        args.lr_schedule,
        args.learning_rate_final,
    )
    policy_kwargs = dict(
        actor_hidden_dims=args.actor_hidden_dims,
        critic_hidden_dims=args.critic_hidden_dims,
        activation_fn=activation_fn,
    )

    train_env = build_train_env(
        env_config,
        args.seed,
        args.n_envs,
        log_dir / "train_monitor",
        args.vec_env_type,
        resume_vecnormalize_path=resume_vecnormalize_path,
    )
    eval_env: VecNormalize | None = None
    if args.eval_mode == "sync":
        eval_env = build_eval_env(
            env_config,
            args.seed + 10_000,
            log_dir / "eval_monitor",
            args.vec_env_type,
            resume_vecnormalize_path=resume_vecnormalize_path,
        )
    else:
        print_sync_eval_ignored(args.eval_mode)

    callbacks = build_callbacks(
        args=args,
        model_dir=model_dir,
        log_dir=log_dir,
        env_config_path=env_config_path,
        train_env=train_env,
        eval_env=eval_env,
    )

    if resume_model_path is None:
        model = PPO(
            CustomAntPolicy,
            train_env,
            device=args.device,
            verbose=1,
            tensorboard_log=str(log_dir / "tensorboard"),
            seed=args.seed,
            n_steps=args.n_steps,
            batch_size=args.batch_size,
            learning_rate=learning_rate,
            ent_coef=args.ent_coef,
            target_kl=args.target_kl,
            policy_kwargs=policy_kwargs,
        )
    else:
        model = PPO.load(str(resume_model_path), env=train_env, device=args.device)
        model.verbose = 1
        model.tensorboard_log = str(log_dir / "tensorboard")

    try:
        print(f"resume_model={resume_model_path if resume_model_path is not None else 'none'}")
        print(
            "resume_vecnormalize="
            f"{resume_vecnormalize_path if resume_vecnormalize_path is not None else 'none'}"
        )
        print(
            "resume_env_config="
            f"{resume_env_config_path if resume_env_config_path is not None else 'none'}"
        )
        print(f"policy_class={model.policy.__class__.__name__}")
        print(f"actor_hidden_dims={args.actor_hidden_dims}")
        print(f"critic_hidden_dims={args.critic_hidden_dims}")
        print(f"activation={args.activation}")
        print(f"lr_schedule={args.lr_schedule}")
        print(f"learning_rate_initial={args.learning_rate}")
        print(f"learning_rate_final={args.learning_rate_final}")
        print(f"ent_coef={args.ent_coef}")
        print(f"target_kl={args.target_kl}")
        print(f"vec_env_type={args.vec_env_type}")
        print(f"eval_mode={args.eval_mode}")
        print(f"checkpoint_freq={args.checkpoint_freq}")
        print(f"task_mode={env_config.task_mode}")
        print(f"spawn_range={env_config.spawn_range}")
        print(f"target_range={env_config.target_range}")
        print(f"min_spawn_target_distance={env_config.min_spawn_target_distance}")
        print(f"success_distance={env_config.success_distance}")
        print(f"success_reward={env_config.success_reward}")
        print(f"approach_reward_scale={env_config.approach_reward_scale}")
        print(f"step_penalty={env_config.step_penalty}")
        print(
            "torso_angular_velocity_penalty_weight="
            f"{env_config.torso_angular_velocity_penalty_weight}"
        )
        print(f"torso_z_velocity_penalty_weight={env_config.torso_z_velocity_penalty_weight}")
        print(f"render_target={env_config.render_target}")
        print(model.policy)

        model.learn(
            total_timesteps=args.timesteps,
            callback=callbacks,
            progress_bar=True,
            reset_num_timesteps=resume_model_path is None,
        )

        final_model_path = model_dir / "ppo_ant_v5_final"
        vecnorm_path = model_dir / VECNORMALIZE_FILENAME
        model.save(final_model_path)
        train_env.save(str(vecnorm_path))
        final_checkpoint_path = write_checkpoint_bundle(
            model=model,
            train_env=train_env,
            checkpoints_dir=model_dir / "checkpoints",
            env_config_path=env_config_path,
            num_timesteps=int(model.num_timesteps),
            is_final=True,
        )

        print(f"saved_model={final_model_path.resolve()}")
        print(f"saved_vecnormalize={vecnorm_path.resolve()}")
        print(f"saved_env_config={env_config_path.resolve()}")
        print(f"saved_final_checkpoint={final_checkpoint_path.resolve()}")
        print(f"tensorboard_dir={(log_dir / 'tensorboard').resolve()}")
        print(f"tensorboard_launcher={tensorboard_launcher.resolve()}")
        print(f"async_eval_launcher={async_eval_launcher.resolve()}")
        print(f"model_launcher={model_launcher.resolve()}")

        if args.eval_mode == "sync" and not args.no_final_eval:
            if eval_env is None:
                raise ValueError("eval_env must be available for final sync evaluation")
            mean_reward, std_reward = evaluate_policy(
                model,
                eval_env,
                n_eval_episodes=args.eval_episodes,
                deterministic=True,
            )
            print(f"final_eval_reward_mean={mean_reward:.2f}")
            print(f"final_eval_reward_std={std_reward:.2f}")
    finally:
        if eval_env is not None:
            eval_env.close()
        train_env.close()


if __name__ == "__main__":
    main()
