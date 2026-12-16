"""Configure the XLA test cache and provide deterministic environment fixtures."""

import csv
import json
import os
import tomllib
from pathlib import Path
from typing import Protocol

CACHE_DIRECTORY = Path(__file__).resolve().parents[1] / ".pytest_cache" / "jax_cache"
CACHE_DIRECTORY.mkdir(parents=True, exist_ok=True)
os.environ.update(
    JAX_PLATFORMS="cpu",
    JAX_COMPILATION_CACHE_DIR=str(CACHE_DIRECTORY),
    JAX_PERSISTENT_CACHE_MIN_COMPILE_TIME_SECS="0",
    JAX_PERSISTENT_CACHE_MIN_ENTRY_SIZE_BYTES="0",
    XLA_FLAGS="--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1",
    OMP_NUM_THREADS="1",
    OPENBLAS_NUM_THREADS="1",
    MKL_NUM_THREADS="1",
    VECLIB_MAXIMUM_THREADS="1",
)

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.spaces import Box, Dict
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


class AsymmetricEnv(gym.Env):
    """A shaped Box environment that checks exactly what the policy sends."""

    observation_space = Dict({"state": Box(-np.inf, np.inf, (2,), dtype=np.float64)})
    action_space = Box(
        np.array([[-1.7, 0.1], [3.2, -4.3]]), np.array([[-0.2, 1.3], [4.9, 2.7]]), dtype=np.float64
    )

    def reset(
        self, *, seed: int | None = None, options: dict[str, int] | None = None
    ) -> tuple[dict[str, np.ndarray], dict[str, int]]:
        super().reset(seed=seed)
        self.state = self.np_random.normal(size=2)
        self.elapsed = 0
        self.horizon = int(self.np_random.integers(2, 6))
        return {"state": self.state.copy()}, {}

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, bool, dict[str, int]]:
        assert self.action_space.contains(action)
        assert self.elapsed < self.horizon
        self.elapsed += 1
        self.state = 0.7 * self.state + 0.1 * action.mean(axis=0)
        target = np.array([[-0.5, 0.6], [4.1, -1.0]])
        reward = 1.0 - float(np.square(action - target).sum())
        return {"state": self.state.copy()}, reward, self.elapsed == self.horizon, False, {}


@pytest.fixture
def asymmetric_env(monkeypatch: pytest.MonkeyPatch) -> str:
    env_id = "CleanBatchAsymmetricTest-v0"
    monkeypatch.setitem(
        gym.registry, env_id, gym.envs.registration.EnvSpec(env_id, entry_point=AsymmetricEnv, max_episode_steps=4)
    )
    return env_id


class CheckArtifacts(Protocol):
    def __call__(
        self, directory: Path, *, steps: list[int], tags: set[str], seed: int,
    ) -> tuple[list[float], list[float]]: ...


def check_performance(directory: Path, *, seed_count: int, phases: set[str]) -> None:
    events = EventAccumulator(str(directory)).Reload()
    per_seed = events.Scalars("perf/steps_per_second")
    aggregate = events.Scalars("perf/aggregate_steps_per_second")
    assert per_seed
    for one, all_seeds in zip(per_seed, aggregate, strict=True):
        assert one.step == all_seeds.step
        assert one.value > 0 and all_seeds.value == pytest.approx(seed_count * one.value)
    if phases:
        for phase in phases | {"env_step", "action", "eval_wait", "compile", "setup_compile"}:
            values = events.Scalars(f"perf/{phase}_ms")
            assert values and all(np.isfinite(event.value) and event.value >= 0 for event in values)
        assert [e.step for e in events.Scalars("perf/eval_wait_ms")] == [
            e.step for e in events.Scalars("eval/return_mean")
        ]
        assert [e.step for e in events.Scalars("perf/setup_compile_ms")] == [0]
    else:
        assert not any(tag.startswith("perf/") and tag.endswith("_ms") for tag in events.Tags()["scalars"])


@pytest.fixture
def check_artifacts() -> CheckArtifacts:
    def check(
        directory: Path, *, steps: list[int], tags: set[str], seed: int
    ) -> tuple[list[float], list[float]]:
        config = tomllib.loads((directory / "config.toml").read_text())
        assert config["seed"] == seed
        assert (directory / "best.npz").is_file()
        assert (directory / "final.npz").is_file()
        with (directory / "eval.csv").open(newline="") as eval_file:
            evaluations = list(csv.DictReader(eval_file))
        assert [int(row["step"]) for row in evaluations] == steps
        events = EventAccumulator(str(directory)).Reload()
        assert tags <= set(events.Tags()["scalars"])
        assert "hyperparameters" in events.Tags()["tensors"]
        for row, event in zip(evaluations, events.Scalars("eval/return_mean"), strict=True):
            assert event.step == int(row["step"])
            assert event.value == pytest.approx(float(row["mean"]), abs=1e-5)
        results = json.loads((directory / "eval.json").read_text())
        assert results["final"]["step"] == steps[-1]
        assert results["best"]["step"] in steps
        assert results["best"]["validation"]["mean"] == max(float(row["mean"]) for row in evaluations)
        return results["final"]["test"]["returns"], results["best"]["test"]["returns"]

    return check
