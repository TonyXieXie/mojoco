from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from goal_ant_env import (
    ANT_V5_TASK_MODE,
    ENV_CONFIG_FILENAME,
    GOAL_TASK_MODE,
    GoalAntConfig,
    build_goal_ant_config,
    load_env_config,
    make_ant_env,
)
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize


VECNORMALIZE_FILENAME = "vecnormalize.pkl"
CHECKPOINT_MODEL_FILENAME = "model.zip"
BEST_ASYNC_MODEL_FILENAME = "best_model.zip"
CHECKPOINT_METADATA_FILENAME = "metadata.json"


@dataclass(frozen=True)
class EvalConfigOverrides:
    task_mode: str | None = None
    spawn_range: float | None = None
    target_range: float | None = None
    min_spawn_target_distance: float | None = None
    success_distance: float | None = None
    success_reward: float | None = None
    approach_reward_scale: float | None = None
    step_penalty: float | None = None
    torso_angular_velocity_penalty_weight: float | None = None
    torso_z_velocity_penalty_weight: float | None = None
    render_target: bool | None = None


def resolve_model_path(raw_path: str) -> Path:
    path = Path(raw_path)
    if path.is_file():
        return path.resolve()

    if path.suffix != ".zip" and path.with_suffix(".zip").is_file():
        return path.with_suffix(".zip").resolve()

    raise FileNotFoundError(f"Model file not found: {raw_path}")


def find_nearest_artifact(start_dir: Path, filename: str) -> Path | None:
    current = start_dir.resolve()
    while True:
        candidate = current / filename
        if candidate.is_file():
            return candidate.resolve()
        if current.parent == current:
            return None
        current = current.parent


def resolve_vecnormalize_path(
    model_path: Path,
    raw_vecnormalize_path: str | None,
    disable_vecnormalize: bool = False,
) -> Path | None:
    if disable_vecnormalize:
        return None

    if raw_vecnormalize_path is not None:
        path = Path(raw_vecnormalize_path)
        if not path.is_file():
            raise FileNotFoundError(f"VecNormalize file not found: {raw_vecnormalize_path}")
        return path.resolve()

    return find_nearest_artifact(model_path.parent, VECNORMALIZE_FILENAME)


def resolve_required_vecnormalize_path(
    model_path: Path,
    raw_vecnormalize_path: str | None,
) -> Path:
    path = resolve_vecnormalize_path(
        model_path,
        raw_vecnormalize_path,
        disable_vecnormalize=False,
    )
    if path is None:
        raise FileNotFoundError(
            "VecNormalize statistics not found near the model. "
            "Pass --resume-vecnormalize explicitly."
        )
    return path


def resolve_env_config_path(model_path: Path, raw_env_config_path: str | None) -> Path | None:
    if raw_env_config_path is not None:
        config_path = Path(raw_env_config_path)
        if not config_path.is_file():
            raise FileNotFoundError(f"Environment config file not found: {raw_env_config_path}")
        return config_path.resolve()

    return find_nearest_artifact(model_path.parent, ENV_CONFIG_FILENAME)


def resolve_env_config(
    config_path: Path | None,
    overrides: EvalConfigOverrides | None = None,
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

    resolved_overrides = overrides or EvalConfigOverrides()
    task_mode = resolved_overrides.task_mode or base_config.task_mode
    spawn_range = (
        resolved_overrides.spawn_range
        if resolved_overrides.spawn_range is not None
        else base_config.spawn_range
    )
    target_range = (
        resolved_overrides.target_range
        if resolved_overrides.target_range is not None
        else base_config.target_range
    )
    min_spawn_target_distance = (
        resolved_overrides.min_spawn_target_distance
        if resolved_overrides.min_spawn_target_distance is not None
        else base_config.min_spawn_target_distance
    )
    success_distance = (
        resolved_overrides.success_distance
        if resolved_overrides.success_distance is not None
        else base_config.success_distance
    )
    success_reward = (
        resolved_overrides.success_reward
        if resolved_overrides.success_reward is not None
        else base_config.success_reward
    )
    approach_reward_scale = (
        resolved_overrides.approach_reward_scale
        if resolved_overrides.approach_reward_scale is not None
        else base_config.approach_reward_scale
    )
    step_penalty = (
        resolved_overrides.step_penalty
        if resolved_overrides.step_penalty is not None
        else base_config.step_penalty
    )
    torso_angular_velocity_penalty_weight = (
        resolved_overrides.torso_angular_velocity_penalty_weight
        if resolved_overrides.torso_angular_velocity_penalty_weight is not None
        else base_config.torso_angular_velocity_penalty_weight
    )
    torso_z_velocity_penalty_weight = (
        resolved_overrides.torso_z_velocity_penalty_weight
        if resolved_overrides.torso_z_velocity_penalty_weight is not None
        else base_config.torso_z_velocity_penalty_weight
    )
    render_target = (
        resolved_overrides.render_target
        if resolved_overrides.render_target is not None
        else base_config.render_target
    )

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


def make_eval_env(
    config: GoalAntConfig,
    render_mode: str,
    seed: int,
    vecnormalize_path: Path | None,
):
    resolved_render_mode = None if render_mode == "none" else render_mode

    def _make_env():
        return Monitor(make_ant_env(config=config, render_mode=resolved_render_mode))

    vec_env = DummyVecEnv([_make_env])
    vec_env.seed(seed)

    if vecnormalize_path is None:
        return vec_env

    normalized_env = VecNormalize.load(str(vecnormalize_path), vec_env)
    normalized_env.training = False
    normalized_env.norm_reward = False
    return normalized_env
