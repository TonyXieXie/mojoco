from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from custom_policy import CustomAntPolicy  # noqa: F401
from goal_ant_env import (
    ANT_V5_TASK_MODE,
    GOAL_TASK_MODE,
    GoalAntConfig,
    build_goal_ant_config,
    infer_env_config_path_from_model,
    load_env_config,
    make_ant_env,
    parse_bool_choice,
)
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run a trained PPO model for Ant-v5 or the local goal-navigation Ant task.")
    parser.add_argument(
        "--model",
        required=True,
        help="Path to the trained SB3 model. Both ppo_ant_v5_final and ppo_ant_v5_final.zip are accepted.",
    )
    parser.add_argument(
        "--vecnormalize",
        default=None,
        help="Optional path to vecnormalize.pkl. Defaults to a sibling vecnormalize.pkl next to the model.",
    )
    parser.add_argument(
        "--env-config",
        default=None,
        help="Optional path to env_config.json. Defaults to <run-dir>/env_config.json next to the model when present.",
    )
    parser.add_argument(
        "--task-mode",
        choices=(GOAL_TASK_MODE, ANT_V5_TASK_MODE),
        default=None,
        help="Optional task-mode override. Defaults to the saved env config or plain ant_v5 when no config exists.",
    )
    parser.add_argument(
        "--spawn-range",
        type=float,
        default=None,
        help="Optional override for goal mode spawn range. Uses [-spawn-range, spawn-range].",
    )
    parser.add_argument(
        "--target-range",
        type=float,
        default=None,
        help="Optional override for goal mode target range. Uses [-target-range, target-range].",
    )
    parser.add_argument(
        "--min-spawn-target-distance",
        type=float,
        default=None,
        help="Optional override for goal mode minimum spawn-target distance.",
    )
    parser.add_argument(
        "--success-distance",
        type=float,
        default=None,
        help="Optional override for goal mode success distance.",
    )
    parser.add_argument(
        "--success-reward",
        type=float,
        default=None,
        help="Optional override for goal mode one-time success bonus reward.",
    )
    parser.add_argument(
        "--approach-reward-scale",
        type=float,
        default=None,
        help="Optional override for goal mode approach reward scale.",
    )
    parser.add_argument(
        "--step-penalty",
        type=float,
        default=None,
        help="Optional override for goal mode fixed per-step reward penalty.",
    )
    parser.add_argument(
        "--torso-angular-velocity-penalty-weight",
        type=float,
        default=None,
        help="Optional override for goal mode squared torso angular-velocity penalty weight.",
    )
    parser.add_argument(
        "--torso-z-velocity-penalty-weight",
        type=float,
        default=None,
        help="Optional override for goal mode squared torso z-velocity penalty weight.",
    )
    parser.add_argument(
        "--render-target",
        type=parse_bool_choice,
        default=None,
        help="Optional override for goal mode target marker rendering. Use true or false.",
    )
    parser.add_argument("--episodes", type=int, default=3, help="Number of episodes to run.")
    parser.add_argument(
        "--render-mode",
        choices=("human", "rgb_array", "none"),
        default="human",
        help="Render mode to use while running the model.",
    )
    parser.add_argument("--device", default="cpu", help="Torch device used by SB3 for inference.")
    parser.add_argument("--seed", type=int, default=123, help="Random seed used for env resets.")
    parser.add_argument(
        "--playback-speed",
        type=float,
        default=1.0,
        help="Playback speed relative to simulated time. 1.0 is real-time, 2.0 is 2x speed, 0 disables throttling.",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Optional hard cap for each episode. Useful for quick smoke tests.",
    )
    parser.add_argument(
        "--sleep",
        type=float,
        default=0.0,
        help="Optional delay in seconds after each step. Useful with render_mode=human.",
    )
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Sample actions from the policy instead of using deterministic inference.",
    )
    parser.add_argument(
        "--disable-vecnormalize",
        action="store_true",
        help="Do not load VecNormalize statistics, even if a vecnormalize.pkl file is found.",
    )
    return parser.parse_args()


def resolve_model_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_file():
        return path.resolve()

    if path.suffix != ".zip" and path.with_suffix(".zip").is_file():
        return path.with_suffix(".zip").resolve()

    raise FileNotFoundError(f"Model file not found: {raw_path}")


def resolve_vecnormalize_path(
    model_path: Path,
    raw_vecnormalize_path: str | None,
    disable_vecnormalize: bool,
) -> Path | None:
    if disable_vecnormalize:
        return None

    if raw_vecnormalize_path is not None:
        path = Path(raw_vecnormalize_path)
        if not path.is_file():
            raise FileNotFoundError(f"VecNormalize file not found: {raw_vecnormalize_path}")
        return path.resolve()

    candidate = model_path.parent / "vecnormalize.pkl"
    if candidate.is_file():
        return candidate.resolve()

    return None


def resolve_env_config_path(model_path: Path, raw_env_config_path: str | None) -> Path | None:
    if raw_env_config_path is not None:
        config_path = Path(raw_env_config_path)
        if not config_path.is_file():
            raise FileNotFoundError(f"Environment config file not found: {raw_env_config_path}")
        return config_path.resolve()

    candidate = infer_env_config_path_from_model(model_path)
    if candidate.is_file():
        return candidate.resolve()

    return None


def resolve_env_config(
    config_path: Path | None,
    args: argparse.Namespace,
) -> GoalAntConfig:
    if config_path is None:
        base_config = GoalAntConfig(
            task_mode=ANT_V5_TASK_MODE,
            success_reward=0.0,
            step_penalty=0.0,
            torso_angular_velocity_penalty_weight=0.0,
            torso_z_velocity_penalty_weight=0.0,
        )
    else:
        base_config = load_env_config(config_path)

    task_mode = args.task_mode or base_config.task_mode
    spawn_range = args.spawn_range if args.spawn_range is not None else base_config.spawn_range
    target_range = args.target_range if args.target_range is not None else base_config.target_range
    min_spawn_target_distance = (
        args.min_spawn_target_distance
        if args.min_spawn_target_distance is not None
        else base_config.min_spawn_target_distance
    )
    success_distance = args.success_distance if args.success_distance is not None else base_config.success_distance
    success_reward = args.success_reward if args.success_reward is not None else base_config.success_reward
    approach_reward_scale = (
        args.approach_reward_scale
        if args.approach_reward_scale is not None
        else base_config.approach_reward_scale
    )
    step_penalty = args.step_penalty if args.step_penalty is not None else base_config.step_penalty
    torso_angular_velocity_penalty_weight = (
        args.torso_angular_velocity_penalty_weight
        if args.torso_angular_velocity_penalty_weight is not None
        else base_config.torso_angular_velocity_penalty_weight
    )
    torso_z_velocity_penalty_weight = (
        args.torso_z_velocity_penalty_weight
        if args.torso_z_velocity_penalty_weight is not None
        else base_config.torso_z_velocity_penalty_weight
    )
    render_target = args.render_target if args.render_target is not None else base_config.render_target
    return build_goal_ant_config(
        task_mode=task_mode,
        spawn_range=spawn_range,
        target_range=target_range,
        min_spawn_target_distance=min_spawn_target_distance,
        success_distance=success_distance,
        success_reward=success_reward,
        approach_reward_scale=approach_reward_scale,
        step_penalty=step_penalty,
        torso_angular_velocity_penalty_weight=torso_angular_velocity_penalty_weight,
        torso_z_velocity_penalty_weight=torso_z_velocity_penalty_weight,
        render_target=render_target,
    )


def make_eval_env(config: GoalAntConfig, render_mode: str, seed: int, vecnormalize_path: Path | None):
    resolved_render_mode = None if render_mode == "none" else render_mode

    def _make_env():
        return make_ant_env(config=config, render_mode=resolved_render_mode)

    vec_env = DummyVecEnv([_make_env])
    vec_env.seed(seed)

    if vecnormalize_path is None:
        return vec_env

    normalized_env = VecNormalize.load(str(vecnormalize_path), vec_env)
    normalized_env.training = False
    normalized_env.norm_reward = False
    return normalized_env


def get_simulation_dt(vec_env) -> float | None:
    try:
        values = vec_env.get_attr("dt")
    except Exception:
        return None

    if not values:
        return None

    value = values[0]
    if value is None:
        return None

    return float(value)


def unwrap_vec_env(vec_env):
    current = vec_env
    while hasattr(current, "venv"):
        current = current.venv
    return current


def get_latest_reset_info(vec_env) -> dict[str, Any]:
    base_vec_env = unwrap_vec_env(vec_env)
    reset_infos = getattr(base_vec_env, "reset_infos", None)
    if not reset_infos:
        return {}
    return dict(reset_infos[0])


def print_goal_episode_start(episode_index: int, reset_info: dict[str, Any]) -> None:
    if not reset_info:
        return
    print(
        f"episode={episode_index} spawn=({reset_info.get('spawn_x', 0.0):.3f}, {reset_info.get('spawn_y', 0.0):.3f}) "
        f"target=({reset_info.get('target_x', 0.0):.3f}, {reset_info.get('target_y', 0.0):.3f}) "
        f"initial_distance={reset_info.get('initial_distance_to_target', reset_info.get('distance_to_target', 0.0)):.3f}"
    )


def print_goal_episode_end(
    episode_index: int,
    info: dict[str, Any],
    done: bool,
    capped: bool,
) -> None:
    truncated = bool(info.get("TimeLimit.truncated", False))
    terminated = bool(done and not truncated)
    print(
        f"episode={episode_index} success={bool(info.get('is_success', False))} "
        f"terminated={terminated} truncated={truncated} capped={capped} "
        f"final_distance={float(info.get('distance_to_target', float('nan'))):.3f}"
    )


def main() -> None:
    args = parse_args()
    model_path = resolve_model_path(args.model)
    vecnormalize_path = resolve_vecnormalize_path(
        model_path,
        args.vecnormalize,
        args.disable_vecnormalize,
    )
    env_config_path = resolve_env_config_path(model_path, args.env_config)
    env_config = resolve_env_config(env_config_path, args)
    vec_env = make_eval_env(env_config, args.render_mode, args.seed, vecnormalize_path)
    model = PPO.load(str(model_path), env=vec_env, device=args.device)
    simulation_dt = get_simulation_dt(vec_env)
    step_deadline = time.perf_counter()

    print(f"model={model_path}")
    print(f"vecnormalize={vecnormalize_path if vecnormalize_path is not None else 'disabled'}")
    print(f"env_config={env_config_path if env_config_path is not None else 'default-ant_v5'}")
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
    print(f"policy_class={model.policy.__class__.__name__}")
    print(f"deterministic={not args.stochastic}")
    print(f"playback_speed={args.playback_speed}")
    print(f"simulation_dt={simulation_dt}")

    episode_rewards: list[float] = []
    obs = vec_env.reset()
    if env_config.task_mode == GOAL_TASK_MODE:
        print_goal_episode_start(1, get_latest_reset_info(vec_env))
    current_reward = 0.0
    current_length = 0
    episode_index = 1
    printed_rgb_shape = False

    try:
        while episode_index <= args.episodes:
            action, _ = model.predict(obs, deterministic=not args.stochastic)
            obs, rewards, dones, infos = vec_env.step(action)
            info = dict(infos[0])

            current_reward += float(rewards[0])
            current_length += 1

            if args.render_mode == "rgb_array" and not printed_rgb_shape:
                frame = vec_env.render()
                print(f"rgb_array_shape={getattr(frame, 'shape', None)}")
                printed_rgb_shape = True

            if args.playback_speed > 0 and simulation_dt is not None:
                step_deadline += simulation_dt / args.playback_speed
                remaining = step_deadline - time.perf_counter()
                if remaining > 0:
                    time.sleep(remaining)
                else:
                    step_deadline = time.perf_counter()

            if args.sleep > 0:
                time.sleep(args.sleep)

            reached_max_steps = args.max_steps is not None and current_length >= args.max_steps
            if reached_max_steps or bool(dones[0]):
                print(
                    f"episode={episode_index} reward={current_reward:.2f} length={current_length} "
                    f"done={bool(dones[0])} capped={reached_max_steps}"
                )
                if env_config.task_mode == GOAL_TASK_MODE:
                    print_goal_episode_end(
                        episode_index=episode_index,
                        info=info,
                        done=bool(dones[0]),
                        capped=reached_max_steps,
                    )
                episode_rewards.append(current_reward)
                episode_index += 1
                current_reward = 0.0
                current_length = 0

                if episode_index <= args.episodes:
                    obs = vec_env.reset()
                    step_deadline = time.perf_counter()
                    if env_config.task_mode == GOAL_TASK_MODE:
                        print_goal_episode_start(episode_index, get_latest_reset_info(vec_env))

        mean_reward = sum(episode_rewards) / len(episode_rewards)
        print(f"mean_reward={mean_reward:.2f}")
    finally:
        vec_env.close()


if __name__ == "__main__":
    main()
