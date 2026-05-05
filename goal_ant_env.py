from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces


ANT_V5_TASK_MODE = "ant_v5"
GOAL_TASK_MODE = "goal"
ENV_CONFIG_FILENAME = "env_config.json"


def parse_bool_choice(raw_value: str) -> bool:
    normalized = raw_value.strip().lower()
    if normalized == "true":
        return True
    if normalized == "false":
        return False
    raise ValueError(f"Expected 'true' or 'false', got: {raw_value!r}")


@dataclass(frozen=True)
class GoalAntConfig:
    task_mode: str = GOAL_TASK_MODE
    spawn_low: float = -5.0
    spawn_high: float = 5.0
    target_low: float = -5.0
    target_high: float = 5.0
    min_spawn_target_distance: float = 2.0
    success_distance: float = 0.2
    success_reward: float = 100.0
    approach_reward_scale: float = 10.0
    step_penalty: float = 0.1
    torso_angular_velocity_penalty_weight: float = 0.05
    torso_z_velocity_penalty_weight: float = 0.5
    render_target: bool = True

    def validate(self) -> None:
        if self.task_mode not in {GOAL_TASK_MODE, ANT_V5_TASK_MODE}:
            raise ValueError(f"Unsupported task mode: {self.task_mode}")
        if self.spawn_low > self.spawn_high:
            raise ValueError("spawn_low must be <= spawn_high")
        if self.target_low > self.target_high:
            raise ValueError("target_low must be <= target_high")
        if self.min_spawn_target_distance < 0:
            raise ValueError("min_spawn_target_distance must be >= 0")
        if self.success_distance <= 0:
            raise ValueError("success_distance must be > 0")
        if self.success_reward < 0:
            raise ValueError("success_reward must be >= 0")
        if self.step_penalty < 0:
            raise ValueError("step_penalty must be >= 0")
        if self.torso_angular_velocity_penalty_weight < 0:
            raise ValueError("torso_angular_velocity_penalty_weight must be >= 0")
        if self.torso_z_velocity_penalty_weight < 0:
            raise ValueError("torso_z_velocity_penalty_weight must be >= 0")

        max_axis_delta = max(
            abs(self.target_high - self.spawn_low),
            abs(self.spawn_high - self.target_low),
        )
        max_possible_distance = float(np.hypot(max_axis_delta, max_axis_delta))
        if self.min_spawn_target_distance > max_possible_distance:
            raise ValueError(
                "min_spawn_target_distance is larger than the maximum possible spawn-target distance."
            )

    @property
    def spawn_range(self) -> float:
        return max(abs(self.spawn_low), abs(self.spawn_high))

    @property
    def target_range(self) -> float:
        return max(abs(self.target_low), abs(self.target_high))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw_data: dict[str, Any]) -> "GoalAntConfig":
        valid_keys = {field.name for field in fields(cls)}
        filtered_data = {key: value for key, value in raw_data.items() if key in valid_keys}
        if "success_reward" not in filtered_data:
            # Older goal-task runs did not persist success_reward. Keep their original no-bonus behavior.
            filtered_data["success_reward"] = 0.0
        if "step_penalty" not in filtered_data:
            # Older goal-task runs did not persist step_penalty. Keep their original no-penalty behavior.
            filtered_data["step_penalty"] = 0.0
        if "torso_angular_velocity_penalty_weight" not in filtered_data:
            filtered_data["torso_angular_velocity_penalty_weight"] = 0.0
        if "torso_z_velocity_penalty_weight" not in filtered_data:
            filtered_data["torso_z_velocity_penalty_weight"] = 0.0
        config = cls(**filtered_data)
        config.validate()
        return config


def build_goal_ant_config(
    task_mode: str,
    spawn_range: float,
    target_range: float,
    min_spawn_target_distance: float,
    success_distance: float,
    success_reward: float,
    approach_reward_scale: float,
    step_penalty: float,
    torso_angular_velocity_penalty_weight: float,
    torso_z_velocity_penalty_weight: float,
    render_target: bool,
) -> GoalAntConfig:
    if spawn_range < 0:
        raise ValueError("spawn_range must be >= 0")
    if target_range < 0:
        raise ValueError("target_range must be >= 0")

    config = GoalAntConfig(
        task_mode=task_mode,
        spawn_low=-spawn_range,
        spawn_high=spawn_range,
        target_low=-target_range,
        target_high=target_range,
        min_spawn_target_distance=min_spawn_target_distance,
        success_distance=success_distance,
        success_reward=success_reward,
        approach_reward_scale=approach_reward_scale,
        step_penalty=step_penalty,
        torso_angular_velocity_penalty_weight=torso_angular_velocity_penalty_weight,
        torso_z_velocity_penalty_weight=torso_z_velocity_penalty_weight,
        render_target=render_target,
    )
    config.validate()
    return config


def save_env_config(config_path: Path, config: GoalAntConfig) -> None:
    config_path.write_text(json.dumps(config.to_dict(), indent=2), encoding="utf-8")


def load_env_config(config_path: Path) -> GoalAntConfig:
    raw_data = json.loads(config_path.read_text(encoding="utf-8"))
    if not isinstance(raw_data, dict):
        raise ValueError(f"Environment config must be a JSON object: {config_path}")
    return GoalAntConfig.from_dict(raw_data)


def infer_env_config_path_from_model(model_path: Path) -> Path:
    return model_path.resolve().parent.parent / ENV_CONFIG_FILENAME


def make_ant_env(
    config: GoalAntConfig,
    render_mode: str | None = None,
    seed: int | None = None,
):
    config.validate()
    if config.task_mode == ANT_V5_TASK_MODE:
        env_kwargs: dict[str, Any] = {}
        if render_mode is not None:
            env_kwargs["render_mode"] = render_mode
        env = gym.make("Ant-v5", **env_kwargs)
    else:
        env = GoalAntWrapper(gym.make("Ant-v5"), config=config, render_mode=render_mode)

    if seed is not None:
        env.reset(seed=seed)
    return env


class GoalAntWrapper(gym.Wrapper):
    def __init__(
        self,
        env: gym.Env,
        config: GoalAntConfig,
        render_mode: str | None = None,
    ) -> None:
        super().__init__(env)
        if not isinstance(env.observation_space, spaces.Box):
            raise TypeError("GoalAntWrapper only supports Box observation spaces.")

        self.config = config
        self._render_mode = render_mode
        self.metadata = dict(env.metadata)
        self.spawn_position = np.zeros(2, dtype=np.float64)
        self.target_position = np.zeros(2, dtype=np.float64)
        self.previous_distance = 0.0

        obs_shape = env.observation_space.shape
        if obs_shape is None or len(obs_shape) != 1:
            raise ValueError("GoalAntWrapper expects a flat 1D observation space.")

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(obs_shape[0] + 2,),
            dtype=env.observation_space.dtype,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ):
        observation, info = self.env.reset(seed=seed, options=options)
        self.spawn_position = self._sample_xy(self.config.spawn_low, self.config.spawn_high)
        self.target_position = self._sample_target_position(self.spawn_position)
        self._set_spawn_position(self.spawn_position)

        observation = self.unwrapped._get_obs()
        self.previous_distance = self._distance_to_target()
        info = self._build_info(
            info=info,
            previous_distance=self.previous_distance,
            current_distance=self.previous_distance,
            reward_approach=0.0,
            reward_success=0.0,
            reward_step_penalty=0.0,
            reward_torso_angular_velocity=0.0,
            reward_torso_z_velocity=0.0,
            is_success=False,
        )
        info["initial_distance_to_target"] = self.previous_distance

        if self.render_mode == "human":
            self.render()

        return self._augment_observation(observation), info

    def step(self, action):
        observation, _, terminated, truncated, info = self.env.step(action)
        previous_distance = self.previous_distance
        current_distance = self._distance_to_target()
        is_success = current_distance <= self.config.success_distance
        torso_linear_velocity = self._torso_linear_velocity()
        torso_angular_velocity = self._torso_angular_velocity()
        reward_approach = (previous_distance - current_distance) * self.config.approach_reward_scale
        reward_success = self.config.success_reward if is_success else 0.0
        torso_angular_velocity_penalty = (
            self.config.torso_angular_velocity_penalty_weight
            * float(np.sum(np.square(torso_angular_velocity)))
        )
        torso_z_velocity_penalty = (
            self.config.torso_z_velocity_penalty_weight
            * float(np.square(torso_linear_velocity[2]))
        )
        reward = (
            float(info.get("reward_survive", 0.0))
            + reward_approach
            + reward_success
            + float(info.get("reward_ctrl", 0.0))
            + float(info.get("reward_contact", 0.0))
            - self.config.step_penalty
            - torso_angular_velocity_penalty
            - torso_z_velocity_penalty
        )

        terminated = bool(terminated or is_success)
        info = self._build_info(
            info=info,
            previous_distance=previous_distance,
            current_distance=current_distance,
            reward_approach=reward_approach,
            reward_success=reward_success,
            reward_step_penalty=-self.config.step_penalty,
            reward_torso_angular_velocity=-torso_angular_velocity_penalty,
            reward_torso_z_velocity=-torso_z_velocity_penalty,
            is_success=is_success,
        )
        self.previous_distance = current_distance

        if self.render_mode == "human":
            self.render()

        return self._augment_observation(observation), reward, terminated, truncated, info

    def render(self):
        if self.render_mode is None:
            return None

        if self.config.render_target:
            self._add_target_marker()
        return self.unwrapped.mujoco_renderer.render(self.render_mode)

    @property
    def render_mode(self) -> str | None:
        return self._render_mode

    def _augment_observation(self, observation: np.ndarray) -> np.ndarray:
        target_delta = self.target_position - self._current_xy()
        augmented_observation = np.concatenate((observation, target_delta))
        return augmented_observation.astype(self.observation_space.dtype, copy=False)

    def _build_info(
        self,
        info: dict[str, Any],
        previous_distance: float,
        current_distance: float,
        reward_approach: float,
        reward_success: float,
        reward_step_penalty: float,
        reward_torso_angular_velocity: float,
        reward_torso_z_velocity: float,
        is_success: bool,
    ) -> dict[str, Any]:
        current_xy = self._current_xy()
        torso_linear_velocity = self._torso_linear_velocity()
        torso_angular_velocity = self._torso_angular_velocity()
        target_delta = self.target_position - current_xy
        updated_info = dict(info)
        updated_info.update(
            x_position=float(current_xy[0]),
            y_position=float(current_xy[1]),
            distance_from_origin=float(np.linalg.norm(current_xy, ord=2)),
            spawn_x=float(self.spawn_position[0]),
            spawn_y=float(self.spawn_position[1]),
            target_x=float(self.target_position[0]),
            target_y=float(self.target_position[1]),
            target_dx=float(target_delta[0]),
            target_dy=float(target_delta[1]),
            torso_linear_velocity_x=float(torso_linear_velocity[0]),
            torso_linear_velocity_y=float(torso_linear_velocity[1]),
            torso_linear_velocity_z=float(torso_linear_velocity[2]),
            torso_angular_velocity_x=float(torso_angular_velocity[0]),
            torso_angular_velocity_y=float(torso_angular_velocity[1]),
            torso_angular_velocity_z=float(torso_angular_velocity[2]),
            torso_angular_speed=float(np.linalg.norm(torso_angular_velocity, ord=2)),
            distance_to_target=float(current_distance),
            previous_distance_to_target=float(previous_distance),
            reward_approach=float(reward_approach),
            reward_success=float(reward_success),
            reward_step_penalty=float(reward_step_penalty),
            reward_torso_angular_velocity=float(reward_torso_angular_velocity),
            reward_torso_z_velocity=float(reward_torso_z_velocity),
            is_success=bool(is_success),
        )
        return updated_info

    def _sample_xy(self, low: float, high: float) -> np.ndarray:
        return self.unwrapped.np_random.uniform(low=low, high=high, size=2).astype(np.float64)

    def _sample_target_position(self, spawn_position: np.ndarray) -> np.ndarray:
        for _ in range(10_000):
            target_position = self._sample_xy(self.config.target_low, self.config.target_high)
            if np.linalg.norm(target_position - spawn_position, ord=2) >= self.config.min_spawn_target_distance:
                return target_position

        raise RuntimeError("Failed to sample a valid target position within 10,000 attempts.")

    def _set_spawn_position(self, spawn_position: np.ndarray) -> None:
        qpos = self.unwrapped.data.qpos.ravel().copy()
        qvel = self.unwrapped.data.qvel.ravel().copy()
        qpos[0:2] = spawn_position
        self.unwrapped.set_state(qpos, qvel)

    def _current_xy(self) -> np.ndarray:
        return self.unwrapped.data.qpos[0:2].astype(np.float64, copy=True)

    def _torso_linear_velocity(self) -> np.ndarray:
        return self.unwrapped.data.qvel[0:3].astype(np.float64, copy=True)

    def _torso_angular_velocity(self) -> np.ndarray:
        return self.unwrapped.data.qvel[3:6].astype(np.float64, copy=True)

    def _distance_to_target(self) -> float:
        return float(np.linalg.norm(self.target_position - self._current_xy(), ord=2))

    def _add_target_marker(self) -> None:
        viewer = self.unwrapped.mujoco_renderer._get_viewer(self.render_mode)
        viewer.add_marker(
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=np.array([0.25, 0.25, 0.25], dtype=np.float64),
            pos=np.array(
                [self.target_position[0], self.target_position[1], 0.25],
                dtype=np.float64,
            ),
            rgba=np.array([0.1, 0.85, 0.2, 0.8], dtype=np.float64),
        )
