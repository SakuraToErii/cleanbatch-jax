"""Subset reset and step adapters for CleanBatch and Gymnasium."""

import os
import warnings
from collections.abc import Sequence
from typing import NamedTuple, Protocol

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
from gymnasium.spaces import Box
from jax import Array, Device
from numpy.typing import NDArray

import cleanbatch

type StepBatch = tuple[np.ndarray, np.ndarray, NDArray[np.bool_], NDArray[np.bool_], dict[str, np.ndarray]]


class VectorEnvBackend(Protocol):
    name: str
    num_envs: int
    obs_dim: int
    action_dim: int
    action_low: np.ndarray
    action_high: np.ndarray
    single_action_space: Box
    max_episode_steps: int | None

    def reset_sims(
        self,
        ids: NDArray[np.intp],
        rngs: list[np.random.Generator] | None = None,
        *,
        seeds: Sequence[int] | None = None,
    ) -> np.ndarray:
        """Pass one persistent training RNG or one fixed evaluation seed per selected lane."""
        ...

    def step_subset(self, ids: NDArray[np.intp], actions: np.ndarray) -> StepBatch: ...

    def close(self) -> None: ...


def _validate_reset_sources(
    ids: NDArray[np.intp], rngs: list[np.random.Generator] | None, seeds: Sequence[int] | None
) -> None:
    sources = rngs if rngs is not None else seeds
    if sources is None or (rngs is not None and seeds is not None):
        raise ValueError("Pass exactly one of rngs or seeds")
    if len(sources) != len(ids):
        raise ValueError("Reset requires one RNG or seed per selected lane")


class CleanBatchBackend:
    def __init__(
        self,
        env_id: str,
        *,
        num_envs: int,
        num_threads: int = 0,
        max_episode_steps: int | None = None,
        dtype: type[np.floating] = np.float64,
    ) -> None:
        self.environment = cleanbatch.make(
            env_id, num_envs=num_envs, num_threads=num_threads, max_episode_steps=max_episode_steps, dtype=dtype
        )
        self.name = env_id
        self.num_envs = self.environment.num_envs
        self.obs_dim = self.environment.task.obs_dim
        self.single_action_space = self.environment.single_action_space
        self.action_dim = self.single_action_space.shape[0]
        self.action_low = self.single_action_space.low
        self.action_high = self.single_action_space.high
        self.max_episode_steps = self.environment.max_episode_steps

    def reset_sims(
        self,
        ids: NDArray[np.intp],
        rngs: list[np.random.Generator] | None = None,
        *,
        seeds: Sequence[int] | None = None,
    ) -> np.ndarray:
        _validate_reset_sources(ids, rngs, seeds)
        if rngs is None:
            assert seeds is not None
            rngs = [np.random.default_rng(seed) for seed in seeds]
        return self.environment.reset_sims(ids, rngs)

    def step_subset(self, ids: NDArray[np.intp], actions: np.ndarray) -> StepBatch:
        return self.environment.step_subset(ids, actions.astype(self.single_action_space.dtype, copy=False))

    def close(self) -> None:
        self.environment.close()


class GymnasiumBackend:
    def __init__(
        self,
        env_id: str,
        *,
        num_envs: int,
        num_threads: int = 0,
        max_episode_steps: int | None = None,
        dtype: type[np.floating] = np.float64,
    ) -> None:
        self.name = env_id
        self.num_envs = num_envs
        self.dtype = dtype
        self.environments: list[gym.Env] = []
        # num_threads is a backend factory argument; Gymnasium lanes run serially.
        time_limit = -1 if max_episode_steps == 0 else max_episode_steps
        try:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore", message=".*is out of date.*")
                for _ in range(num_envs):
                    self.environments.append(gym.make(env_id, max_episode_steps=time_limit))
            first_environment = self.environments[0]
            action_space = first_environment.action_space
            if not isinstance(action_space, Box) or not np.issubdtype(action_space.dtype, np.floating):
                raise ValueError(f"{env_id} must have a floating-point Box action space")
            self.action_low = action_space.low.reshape(-1)
            self.action_high = action_space.high.reshape(-1)
            self.single_action_space = Box(self.action_low, self.action_high, dtype=action_space.dtype)
            self.action_dim = self.action_low.size
            self.obs_dim = gym.spaces.flatdim(first_environment.observation_space)
            self.max_episode_steps = first_environment.spec.max_episode_steps
        except BaseException:
            self.close()
            raise

    def reset_sims(
        self,
        ids: NDArray[np.intp],
        rngs: list[np.random.Generator] | None = None,
        *,
        seeds: Sequence[int] | None = None,
    ) -> np.ndarray:
        _validate_reset_sources(ids, rngs, seeds)
        observations = np.empty((len(ids), self.obs_dim), dtype=self.dtype)
        for position, lane_id in enumerate(ids):
            environment = self.environments[lane_id]
            if seeds is None:
                assert rngs is not None
                environment.unwrapped.np_random = rngs[position]
                observation, _ = environment.reset()
            else:
                observation, _ = environment.reset(seed=int(seeds[position]))
            observations[position] = gym.spaces.flatten(environment.observation_space, observation)
        return observations

    def step_subset(self, ids: NDArray[np.intp], actions: np.ndarray) -> StepBatch:
        if actions.shape != (len(ids), self.action_dim):
            raise ValueError(f"Expected actions of shape {(len(ids), self.action_dim)}, got {actions.shape}")
        observations = np.empty((len(ids), self.obs_dim), dtype=self.dtype)
        rewards = np.empty(len(ids), dtype=self.dtype)
        terminated = np.empty(len(ids), dtype=np.bool_)
        truncated = np.empty_like(terminated)
        lane_infos = []
        for position, (lane_id, action) in enumerate(zip(ids, actions, strict=True)):
            environment = self.environments[lane_id]
            bounded_action = np.clip(action, self.action_low, self.action_high)
            action = bounded_action.astype(self.single_action_space.dtype, copy=False).reshape(environment.action_space.shape)
            observation, rewards[position], terminated[position], truncated[position], info = environment.step(action)
            observations[position] = gym.spaces.flatten(environment.observation_space, observation)
            lane_infos.append(info)
        infos: dict[str, np.ndarray] = {}
        for name in dict.fromkeys(name for info in lane_infos for name in info):
            values = [info.get(name) for info in lane_infos]
            try:
                infos[name] = np.asarray(values)
            except ValueError:
                infos[name] = np.empty(len(ids), dtype=object)
                infos[name][:] = values
        return observations, rewards, terminated, truncated, infos

    def close(self) -> None:
        for environment in self.environments:
            environment.close()


class BackendFactory(Protocol):
    def __call__(
        self,
        env_id: str,
        *,
        num_envs: int,
        num_threads: int,
        max_episode_steps: int | None,
        dtype: type[np.floating],
    ) -> VectorEnvBackend: ...


BACKENDS: dict[str, BackendFactory] = {"cleanbatch": CleanBatchBackend, "gym": GymnasiumBackend}


def register_backend(name: str, factory: BackendFactory) -> None:
    if not name or name == "auto" or name in BACKENDS:
        raise ValueError(f"Backend name is reserved, empty, or already registered: {name!r}")
    BACKENDS[name] = factory


def make_vector_env(
    env_id: str,
    *,
    num_envs: int,
    backend: str = "auto",
    num_threads: int = 0,
    max_episode_steps: int | None = None,
    dtype: type[np.floating] = np.float64,
) -> VectorEnvBackend:
    if num_envs < 1 or num_threads < 0 or (max_episode_steps is not None and max_episode_steps < 0):
        raise ValueError("Expected positive num_envs, nonnegative num_threads and nonnegative max_episode_steps")
    if backend == "auto":
        backend = "cleanbatch" if env_id in cleanbatch.TASKS else "gym"
    if backend not in BACKENDS:
        raise ValueError(f"Unknown backend {backend!r}; available: {sorted(BACKENDS)}")
    return BACKENDS[backend](
        env_id, num_envs=num_envs, num_threads=num_threads, max_episode_steps=max_episode_steps, dtype=dtype
    )


class ActionBounds(NamedTuple):
    center: Array
    half_range: Array
    low: Array
    high: Array

    @classmethod
    def from_backend(cls, backend: VectorEnvBackend, device: Device) -> "ActionBounds":
        low = np.asarray(backend.action_low, dtype=np.float64)
        high = np.asarray(backend.action_high, dtype=np.float64)
        if low.shape != (backend.action_dim,) or high.shape != low.shape:
            raise ValueError("Action bounds must match the flattened action dimension")
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            low_f32 = low.astype(np.float32)
            high_f32 = high.astype(np.float32)
            center = (low * 0.5 + high * 0.5).astype(np.float32)
            half_range = (high * 0.5 - low * 0.5).astype(np.float32)
        if (
            not np.isfinite([low_f32, high_f32, center, half_range]).all()
            or np.any(low_f32 >= high_f32)
            or np.any(half_range < np.finfo(np.float32).tiny)
        ):
            raise ValueError("Action bounds must be finite, ordered and resolvable in FP32")
        return cls(*jax.device_put((center, half_range, low_f32, high_f32), device))

    def normalize(self, actions: Array) -> Array:
        normalized = (actions - self.center) / self.half_range
        return jnp.where(actions == self.low, -1.0, jnp.where(actions == self.high, 1.0, normalized))

    def denormalize(self, actions: Array) -> Array:
        scaled = self.center + self.half_range * actions
        return jnp.where(actions == -1.0, self.low, jnp.where(actions == 1.0, self.high, scaled))

    def clip(self, actions: Array) -> Array:
        return jnp.clip(actions, self.low, self.high)


def lane_reset_generators(seed: int, num_envs: int) -> list[np.random.Generator]:
    return [np.random.default_rng(child) for child in np.random.SeedSequence(seed).spawn(num_envs)]


def available_cpu_count() -> int:
    process_cpu_count = getattr(os, "process_cpu_count", None)
    if process_cpu_count is not None:
        return process_cpu_count() or 1
    sched_getaffinity = getattr(os, "sched_getaffinity", None)
    if sched_getaffinity is not None:
        return len(sched_getaffinity(0)) or 1
    return os.cpu_count() or 1


def resolve_env_threads(num_threads: int, *, async_eval: bool) -> int:
    if num_threads < 0:
        raise ValueError("env_threads must be nonnegative")
    if num_threads:
        return num_threads
    cpu_count = available_cpu_count()
    omp_threads = os.environ.get("OMP_NUM_THREADS", "")
    if omp_threads.isdecimal() and int(omp_threads) > 0:
        cpu_count = min(cpu_count, int(omp_threads))
    return max(1, cpu_count - int(async_eval))
