"""Deterministic episode evaluation with compacted environment steps."""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter
from types import TracebackType
from typing import Protocol, Self

import numpy as np
from jax import Array

from rl.envs import VectorEnvBackend, make_vector_env
from rl.jax_utils import finite_actions

DEFAULT_EVAL_MAX_STEPS = 1000


class EvaluationPolicy(Protocol):
    def __call__(self, observations: np.ndarray, /) -> np.ndarray | Array: ...


@dataclass(frozen=True)
class EvaluationResult:
    mean: float
    std: float
    returns: tuple[float, ...]

    def __post_init__(self) -> None:
        if not np.isfinite((self.mean, self.std, *self.returns)).all():
            raise FloatingPointError("Nonfinite evaluation statistics")


def resolve_eval_horizon(backend: VectorEnvBackend, max_episode_steps: int | None = None) -> int:
    if max_episode_steps is not None:
        if max_episode_steps < 1:
            raise ValueError("Evaluation max_episode_steps must be positive")
        return max_episode_steps
    if backend.max_episode_steps is not None and backend.max_episode_steps > 0:
        return backend.max_episode_steps
    return DEFAULT_EVAL_MAX_STEPS


def evaluate_batch(
    backend: VectorEnvBackend,
    policy_fn: EvaluationPolicy,
    *,
    num_seeds: int,
    seed: int,
    episodes: int,
    max_episode_steps: int | None = None,
) -> list[EvaluationResult]:
    """Evaluate each policy on the same seeds. Policies accept (seeds, lanes, obs_dim)."""
    if num_seeds < 1 or backend.num_envs % num_seeds != 0 or episodes < 1:
        raise ValueError("Evaluation requires positive episodes and equal lane counts per seed")
    # Share the environment pool but compile one fixed policy shape per phase.
    lanes_per_seed = min(episodes, backend.num_envs // num_seeds)
    if lanes_per_seed < 1:
        raise ValueError("Evaluation requires at least one lane per seed")
    horizon = resolve_eval_horizon(backend, max_episode_steps)
    reset_seeds = np.random.SeedSequence(seed).generate_state(episodes).tolist()
    returns = np.empty((num_seeds, episodes), dtype=np.float64)
    lane_count = num_seeds * lanes_per_seed
    observations = np.zeros((lane_count, backend.obs_dim), dtype=np.float32)
    lane_ids = np.arange(lane_count, dtype=np.intp).reshape(num_seeds, lanes_per_seed)

    for start in range(0, episodes, lanes_per_seed):
        wave_seeds = reset_seeds[start : start + lanes_per_seed]
        active_ids = lane_ids[:, : len(wave_seeds)].reshape(-1)
        initial_seeds = wave_seeds * num_seeds
        observations[active_ids] = backend.reset_sims(
            active_ids, [np.random.default_rng(reset_seed) for reset_seed in initial_seeds], seeds=initial_seeds
        )
        episode_returns = np.zeros(lane_count, dtype=np.float64)
        episode_steps = 0
        while active_ids.size:
            # A fixed observation batch avoids recompiling the policy as episodes finish.
            actions = finite_actions(policy_fn(observations.reshape(num_seeds, lanes_per_seed, backend.obs_dim)))
            if actions.shape != (num_seeds, lanes_per_seed, backend.action_dim):
                raise ValueError("Evaluation policy must return (seeds, lanes, action_dim)")
            next_observations, rewards, terminated, truncated, _ = backend.step_subset(
                active_ids, actions.reshape(-1, backend.action_dim)[active_ids]
            )
            episode_steps += 1
            with np.errstate(over="ignore", invalid="ignore"):
                episode_returns[active_ids] += rewards
            if not np.isfinite(episode_returns).all():
                lane = int(np.flatnonzero(~np.isfinite(episode_returns))[0])
                policy_index, offset = divmod(lane, lanes_per_seed)
                raise FloatingPointError(
                    f"Nonfinite evaluation return at seed={seed}, policy_index={policy_index}, "
                    f"episode={start + offset + 1}, reset_seed={wave_seeds[offset]}, step={episode_steps}"
                )
            observations[active_ids] = next_observations
            if episode_steps >= horizon:
                break
            active_ids = active_ids[~(terminated | truncated)]
        returns[:, start : start + len(wave_seeds)] = episode_returns[lane_ids[:, : len(wave_seeds)]]
    # EvaluationResult rejects overflow in the aggregate even when every episode is finite.
    with np.errstate(over="ignore", invalid="ignore"):
        return [
            EvaluationResult(float(seed_returns.mean()), float(seed_returns.std()), tuple(seed_returns.tolist()))
            for seed_returns in returns
        ]


class AsyncEvaluator:
    """Own one evaluation environment and at most one pending validation."""

    def __init__(
        self,
        env_id: str,
        *,
        backend: str,
        num_seeds: int,
        eval_seed: int,
        eval_episodes: int,
        test_seed: int,
        test_episodes: int,
        max_episode_steps: int | None,
        eval_max_episode_steps: int | None = None,
        num_threads: int,
        asynchronous: bool,
    ) -> None:
        if min(num_seeds, eval_episodes, test_episodes) < 1 or min(eval_seed, test_seed) < 0:
            raise ValueError("Evaluation requires positive seed/episode counts and nonnegative reset seeds")
        if eval_max_episode_steps is not None and eval_max_episode_steps < 1:
            raise ValueError("Evaluation max_episode_steps must be positive")
        env_horizon = (
            eval_max_episode_steps
            if eval_max_episode_steps is not None
            else (max_episode_steps if max_episode_steps and max_episode_steps > 0 else None)
        )
        self.backend = make_vector_env(
            env_id,
            backend=backend,
            num_envs=num_seeds * max(eval_episodes, test_episodes),
            max_episode_steps=env_horizon,
            num_threads=1 if asynchronous else num_threads,
        )
        self.horizon = resolve_eval_horizon(self.backend, eval_max_episode_steps)
        self.num_seeds = num_seeds
        self.eval_seed = eval_seed
        self.eval_episodes = eval_episodes
        self.test_seed = test_seed
        self.test_episodes = test_episodes
        self.executor = ThreadPoolExecutor(max_workers=1) if asynchronous else None
        self.pending: tuple[int, Future[list[EvaluationResult]]] | None = None
        self.wait_seconds = 0.0

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self, exc_type: type[BaseException] | None, exc: BaseException | None, traceback: TracebackType | None
    ) -> None:
        self.close()

    def _run_batch(self, policy_fn: EvaluationPolicy, *, seed: int, episodes: int) -> list[EvaluationResult]:
        return evaluate_batch(
            self.backend,
            policy_fn,
            num_seeds=self.num_seeds,
            seed=seed,
            episodes=episodes,
            max_episode_steps=self.horizon,
        )

    def validate(self, step: int, policy_fn: EvaluationPolicy) -> None:
        if self.pending is not None:
            raise RuntimeError("Collect the previous validation before scheduling another")
        started = perf_counter()
        if self.executor is None:
            future: Future[list[EvaluationResult]] = Future()
            future.set_result(self._run_batch(policy_fn, seed=self.eval_seed, episodes=self.eval_episodes))
        else:
            future = self.executor.submit(self._run_batch, policy_fn, seed=self.eval_seed, episodes=self.eval_episodes)
        self.wait_seconds = perf_counter() - started
        self.pending = step, future

    def collect(self, *, wait: bool = False) -> tuple[int, list[EvaluationResult]] | None:
        if self.pending is None:
            return None
        step, future = self.pending
        if not wait and not future.done():
            return None
        self.pending = None
        started = perf_counter()
        results = future.result()
        self.wait_seconds += perf_counter() - started
        return step, results

    def finish(
        self, policy_fn: EvaluationPolicy, *, best_policy: EvaluationPolicy | None = None
    ) -> tuple[list[EvaluationResult], list[EvaluationResult]]:
        if self.pending is not None:
            raise RuntimeError("Collect the final validation before testing")
        final = self._run_batch(policy_fn, seed=self.test_seed, episodes=self.test_episodes)
        best = final if best_policy is None else self._run_batch(best_policy, seed=self.test_seed, episodes=self.test_episodes)
        return final, best

    def close(self) -> None:
        if self.executor is not None:
            self.executor.shutdown(wait=True)
        self.backend.close()
