from __future__ import annotations

import argparse
import time
from pathlib import Path

from torch import nn

from custom_policy import CustomAntPolicy
from goal_ant_env import (
    ANT_V5_TASK_MODE,
    ENV_CONFIG_FILENAME,
    GOAL_TASK_MODE,
    build_goal_ant_config,
    infer_env_config_path_from_model,
    load_env_config,
    make_ant_env,
    parse_bool_choice,
    save_env_config,
)
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.vec_env import VecNormalize


ACTIVATIONS = {
    "tanh": nn.Tanh,
    "relu": nn.ReLU,
}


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


def resolve_model_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_file():
        return path.resolve()

    if path.suffix != ".zip" and path.with_suffix(".zip").is_file():
        return path.with_suffix(".zip").resolve()

    raise FileNotFoundError(f"Model file not found: {raw_path}")


def resolve_resume_vecnormalize_path(
    model_path: Path,
    raw_vecnormalize_path: str | None,
) -> Path:
    if raw_vecnormalize_path is not None:
        path = Path(raw_vecnormalize_path)
        if not path.is_file():
            raise FileNotFoundError(f"VecNormalize file not found: {raw_vecnormalize_path}")
        return path.resolve()

    candidate = model_path.parent / "vecnormalize.pkl"
    if candidate.is_file():
        return candidate.resolve()

    raise FileNotFoundError(
        "VecNormalize statistics not found next to the resume model. "
        "Pass --resume-vecnormalize explicitly."
    )


def resolve_resume_env_config_path(
    model_path: Path,
    raw_env_config_path: str | None,
) -> Path | None:
    if raw_env_config_path is not None:
        path = Path(raw_env_config_path)
        if not path.is_file():
            raise FileNotFoundError(f"Environment config file not found: {raw_env_config_path}")
        return path.resolve()

    candidate = infer_env_config_path_from_model(model_path)
    if candidate.is_file():
        return candidate.resolve()

    return None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO on Ant-v5 or the local goal-navigation Ant task.")
    parser.add_argument("--timesteps", type=int, default=1_000_000, help="Total environment steps to train.")
    parser.add_argument("--n-envs", type=int, default=4, help="Number of parallel env instances.")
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
        help="Optional VecNormalize statistics to resume from. Defaults to vecnormalize.pkl next to --resume-model.",
    )
    parser.add_argument(
        "--resume-env-config",
        default=None,
        help="Optional env_config.json to resume from. Defaults to the run-level env_config.json next to --resume-model.",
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


def write_model_launcher(run_dir: Path, model_dir: Path, env_config_path: Path) -> Path:
    project_root = Path(__file__).resolve().parent
    python_exe = (project_root / ".venv" / "Scripts" / "python.exe").resolve()
    runner_script = (project_root / "run_ant_model.py").resolve()
    model_path = (model_dir / "ppo_ant_v5_final.zip").resolve()
    vecnormalize_path = (model_dir / "vecnormalize.pkl").resolve()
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


def build_base_vec_env(config, seed: int, n_envs: int, monitor_dir: Path):
    return make_vec_env(
        make_ant_env,
        n_envs=n_envs,
        seed=seed,
        monitor_dir=str(monitor_dir),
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
    resume_vecnormalize_path: Path | None = None,
) -> VecNormalize:
    vec_env = build_base_vec_env(config, seed, n_envs, monitor_dir)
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
    resume_vecnormalize_path: Path | None = None,
) -> VecNormalize:
    vec_env = build_base_vec_env(config, seed, 1, monitor_dir)
    if resume_vecnormalize_path is None:
        return VecNormalize(vec_env, norm_obs=True, norm_reward=False, training=False, clip_obs=10.0)

    normalized_env = VecNormalize.load(str(resume_vecnormalize_path), vec_env)
    normalized_env.training = False
    normalized_env.norm_reward = False
    return normalized_env


def main() -> None:
    args = parse_args()
    resume_model_path = resolve_model_path(args.resume_model) if args.resume_model is not None else None
    resume_vecnormalize_path = None
    resume_env_config_path = None
    if resume_model_path is not None:
        resume_vecnormalize_path = resolve_resume_vecnormalize_path(
            resume_model_path,
            args.resume_vecnormalize,
        )
        resume_env_config_path = resolve_resume_env_config_path(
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
        resume_vecnormalize_path=resume_vecnormalize_path,
    )
    eval_env = build_eval_env(
        env_config,
        args.seed + 10_000,
        log_dir / "eval_monitor",
        resume_vecnormalize_path=resume_vecnormalize_path,
    )

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(model_dir / "best"),
        log_path=str(log_dir / "eval"),
        eval_freq=max(args.eval_freq // args.n_envs, 1),
        n_eval_episodes=args.eval_episodes,
        deterministic=True,
        render=False,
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
            callback=eval_callback,
            progress_bar=True,
            reset_num_timesteps=resume_model_path is None,
        )

        final_model_path = model_dir / "ppo_ant_v5_final"
        vecnorm_path = model_dir / "vecnormalize.pkl"
        model.save(final_model_path)
        train_env.save(str(vecnorm_path))

        print(f"saved_model={final_model_path.resolve()}")
        print(f"saved_vecnormalize={vecnorm_path.resolve()}")
        print(f"saved_env_config={env_config_path.resolve()}")
        print(f"tensorboard_dir={(log_dir / 'tensorboard').resolve()}")
        print(f"tensorboard_launcher={tensorboard_launcher.resolve()}")
        print(f"model_launcher={model_launcher.resolve()}")

        if not args.no_final_eval:
            mean_reward, std_reward = evaluate_policy(
                model,
                eval_env,
                n_eval_episodes=args.eval_episodes,
                deterministic=True,
            )
            print(f"final_eval_reward_mean={mean_reward:.2f}")
            print(f"final_eval_reward_std={std_reward:.2f}")
    finally:
        eval_env.close()
        train_env.close()


if __name__ == "__main__":
    main()
