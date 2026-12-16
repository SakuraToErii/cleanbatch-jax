"""Template for a standalone single-file JAX algorithm using the thin `rl/` library.

Copy to `algos/<name>.py`, fill in the network/loss/update sections, add `configs/<name>.toml`,
and pair with `tests/test_<name>.py`. See `algos/td3.py` and `algos/ppo.py` for complete examples.
"""

from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, Device
from numpy.typing import NDArray

from rl.checkpoint import load_checkpoint, validate_actor_shapes
from rl.config import ConfigError, load_config, parse_cli, parse_seed_spec
from rl.envs import (
    ActionBounds,
    lane_reset_generators,
    make_vector_env,
    resolve_env_threads,
)
from rl.eval import AsyncEvaluator, EvaluationPolicy
from rl.jax_utils import (
    AdamMoments,
    Weights,
    finite_actions,
    init_adam,
    init_linear_kaiming,
    init_mlp_params,
    mlp_forward,
    resolve_jax_device,
    split_seed_keys,
    stack_pytrees,
    unstack_seed,
)
from rl.logging import RunLogger, TrainingTimer, create_run_loggers


@dataclass(kw_only=True)
class Args:
    env_id: str = "HalfCheetah-v4"
    backend: str = "auto"
    seed: int = 0
    seeds: str = ""
    vmap_seeds: bool = False
    total_timesteps: int = 1_000_000
    num_envs: int = 16
    hidden: int = 256
    learning_rate: float = 3e-4
    gamma: float = 0.99
    eval_freq: int = 10_000
    eval_episodes: int = 5
    eval_seed: int = 0
    test_episodes: int = 20
    test_seed: int = 1
    output_dir: str = "runs"
    exp_name: str = "algo"
    device: str = "auto"
    strict_fp32: bool = True
    async_eval: bool = True
    profile: bool = False
    env_threads: int = 0
    max_episode_steps: int | None = None
    eval_max_episode_steps: int | None = None


class LearnerState(NamedTuple):
    actor: Weights
    actor_moments: AdamMoments[Weights]
    step: Array
    rng: Array


def initialize_actor(random_key: Array, obs_dim: int, action_dim: int, hidden: int) -> Weights:
    return init_mlp_params(random_key, (obs_dim, hidden, hidden, action_dim), init_linear_kaiming)


def actor_actions(weights: Weights, observations: Array, bounds: ActionBounds, *, strict_fp32: bool) -> Array:
    unit_actions = jnp.tanh(mlp_forward(weights, observations, jax.nn.relu, strict_fp32=strict_fp32))
    return bounds.clip(bounds.denormalize(unit_actions))


def initialize_state(
    init_key: Array, update_key: Array, *, obs_dim: int, action_dim: int, hidden: int
) -> LearnerState:
    actor = initialize_actor(init_key, obs_dim, action_dim, hidden)
    return LearnerState(actor, init_adam(actor), jnp.zeros((), jnp.int32), update_key)


def validate_args(config: Args) -> tuple[int, ...]:
    if min(config.total_timesteps, config.num_envs, config.hidden) < 1:
        raise ConfigError("total_timesteps, num_envs and hidden must be positive")
    if config.learning_rate <= 0 or not 0 <= config.gamma <= 1 or config.eval_freq < 0:
        raise ConfigError("Expected positive learning_rate, gamma in [0, 1] and nonnegative eval_freq")
    if config.eval_max_episode_steps is not None and config.eval_max_episode_steps < 1:
        raise ConfigError("eval_max_episode_steps must be positive")
    seeds = parse_seed_spec(config.seeds) if config.seeds else (config.seed,)
    if any(not 0 <= seed < 2**32 for seed in seeds):
        raise ConfigError("Training seeds must be in [0, 2**32)")
    return seeds


def train_group(config: Args, seeds: tuple[int, ...], loggers: list[RunLogger], device: Device) -> None:
    seed_count = len(seeds)
    env_threads = resolve_env_threads(config.env_threads, async_eval=config.async_eval)
    lane_count = seed_count * config.num_envs
    with (
        jax.default_device(device),
        closing(
            make_vector_env(
                config.env_id,
                num_envs=lane_count,
                backend=config.backend,
                num_threads=env_threads,
                max_episode_steps=config.max_episode_steps,
            )
        ) as environment,
        TrainingTimer(loggers, profile=config.profile) as timer,
        AsyncEvaluator(
            config.env_id,
            backend=config.backend,
            num_seeds=seed_count,
            eval_seed=config.eval_seed,
            eval_episodes=config.eval_episodes,
            test_seed=config.test_seed,
            test_episodes=config.test_episodes,
            max_episode_steps=config.max_episode_steps,
            eval_max_episode_steps=config.eval_max_episode_steps,
            num_threads=env_threads,
            asynchronous=config.async_eval,
        ) as evaluator,
    ):
        bounds = ActionBounds.from_backend(environment, device)
        init_keys, update_keys, action_keys = stack_pytrees([split_seed_keys(seed) for seed in seeds])
        state = jax.jit(
            jax.vmap(
                lambda init_key, update_key: initialize_state(
                    init_key,
                    update_key,
                    obs_dim=environment.obs_dim,
                    action_dim=environment.action_dim,
                    hidden=config.hidden,
                )
            )
        )(init_keys, update_keys)
        evaluate_actions = jax.jit(
            jax.vmap(
                lambda actor, observations: actor_actions(
                    actor, observations, bounds, strict_fp32=config.strict_fp32
                )
            )
        )

        def evaluation_policy(actor: Weights) -> EvaluationPolicy:
            def policy(observations: np.ndarray) -> Array:
                return evaluate_actions(actor, jax.device_put(observations, device))

            return policy

        def collect_validation(actor: Weights) -> None:
            validation = evaluator.collect(wait=True)
            assert validation is not None
            step, results = validation
            for seed_index, (logger, result) in enumerate(zip(loggers, results, strict=True)):
                if config.profile:
                    logger.scalar("perf/eval_wait_ms", evaluator.wait_seconds * 1000, step)
                logger.validation(step, result, unstack_seed(actor, seed_index))

        lane_ids = np.arange(lane_count, dtype=np.intp).reshape(seed_count, config.num_envs)
        reset_generators = [
            generator for seed in seeds for generator in lane_reset_generators(seed, config.num_envs)
        ]
        observations = environment.reset_sims(lane_ids.ravel(), reset_generators).astype(np.float32)
        observations = observations.reshape(seed_count, config.num_envs, environment.obs_dim)
        device_observations = jax.device_put(observations, device)
        episode_returns = np.zeros(lane_ids.shape, dtype=np.float64)
        episode_lengths = np.zeros(lane_ids.shape, dtype=np.int64)
        next_eval_step = config.eval_freq
        validation_actor: Weights | None = None
        timer.start((state, device_observations))

        for previous_step in range(0, config.total_timesteps, config.num_envs):
            active_count = min(config.num_envs, config.total_timesteps - previous_step)
            step = previous_step + active_count
            active_ids = lane_ids[:, :active_count].ravel()

            # Replace with algorithm exploration and device-resident buffer/rollout updates.
            timer.begin()
            actions = evaluate_actions(state.actor, device_observations)
            host_actions = finite_actions(actions, config.exp_name)[:, :active_count]
            timer.lap("action")

            next_obs, rewards, terminated, truncated, _ = environment.step_subset(
                active_ids, host_actions.reshape(-1, environment.action_dim)
            )
            timer.lap("env_step")
            next_observations = next_obs.astype(np.float32).reshape(seed_count, active_count, environment.obs_dim)
            device_next_obs = jax.device_put(next_observations, device)

            episode_returns[:, :active_count] += rewards.reshape(seed_count, active_count)
            episode_lengths[:, :active_count] += 1
            ended = np.flatnonzero(terminated | truncated)
            if ended.size:
                reset_ids = active_ids[ended]
                reset_obs = environment.reset_sims(reset_ids, [reset_generators[lane_id] for lane_id in reset_ids])
                for position in ended:
                    seed_index, lane_index = divmod(int(position), active_count)
                    logger = loggers[seed_index]
                    logger.scalar("train/episodic_return", episode_returns[seed_index, lane_index], previous_step + lane_index + 1)
                    logger.scalar("train/episodic_length", episode_lengths[seed_index, lane_index], previous_step + lane_index + 1)
                    episode_returns[seed_index, lane_index] = 0
                    episode_lengths[seed_index, lane_index] = 0
                if step < config.total_timesteps:
                    observations = next_observations.copy()
                    observations.reshape(-1, environment.obs_dim)[ended] = reset_obs
                    device_observations = jax.device_put(observations, device)
            elif active_count == config.num_envs and step < config.total_timesteps:
                device_observations = device_next_obs
            timer.lap("collection", device_observations)

            # Insert algorithm JIT update here (`donate_argnums=(0,)`).
            _ = action_keys

            validation_due = step == config.total_timesteps or (config.eval_freq > 0 and step >= next_eval_step)
            if validation_due:
                # Enable steady throughput once the learner has completed its first update.
                timer.report(step, learning=False)
                if validation_actor is not None:
                    collect_validation(validation_actor)
                validation_actor = jax.tree.map(jnp.copy, state.actor)
                evaluator.validate(step, evaluation_policy(validation_actor))
                if config.eval_freq:
                    next_eval_step = (step // config.eval_freq + 1) * config.eval_freq

        assert validation_actor is not None
        collect_validation(validation_actor)
        best_policy = None
        if any(logger.best_validation[0] != config.total_timesteps for logger in loggers):
            best_actor = stack_pytrees([load_checkpoint(logger.best_path, device).actor for logger in loggers])
            best_policy = evaluation_policy(best_actor)
        final_test, best_test = evaluator.finish(evaluation_policy(validation_actor), best_policy=best_policy)
        for seed_index, logger in enumerate(loggers):
            logger.finish(final_test[seed_index], best_test[seed_index], unstack_seed(validation_actor, seed_index))


def train(config: Args) -> list[Path]:
    seeds = validate_args(config)
    device = resolve_jax_device(config.device, strict_fp32=config.strict_fp32)
    with ExitStack() as resources:
        loggers = create_run_loggers(
            resources,
            config,
            seeds,
            run_name=f"{config.env_id}__{config.exp_name}",
            output_dir=config.output_dir,
        )
        if config.vmap_seeds:
            train_group(config, seeds, loggers, device)
        else:
            for seed, logger in zip(seeds, loggers, strict=True):
                train_group(config, (seed,), [logger], device)
        return [logger.directory for logger in loggers]


def load_policy(
    checkpoint_path: str | Path, *, env_id: str | None = None, device: str = "auto"
) -> EvaluationPolicy:
    """Load a deterministic actor accepting observations with arbitrary batch axes."""
    resolved_device = resolve_jax_device(device, strict_fp32=False)
    checkpoint = load_checkpoint(checkpoint_path, resolved_device)
    config = load_config(Args, overrides=checkpoint.config)
    resolved_device = resolve_jax_device(device, strict_fp32=config.strict_fp32)
    with closing(
        make_vector_env(env_id or config.env_id, num_envs=1, backend=config.backend, num_threads=1)
    ) as environment:
        bounds = ActionBounds.from_backend(environment, resolved_device)
        expected_actor = jax.eval_shape(
            lambda random_key: initialize_actor(
                random_key, environment.obs_dim, environment.action_dim, config.hidden
            ),
            split_seed_keys(config.seed)[0],
        )
    validate_actor_shapes(checkpoint.actor, expected_actor)

    @jax.jit
    def forward(observations: Array) -> Array:
        return actor_actions(checkpoint.actor, observations, bounds, strict_fp32=config.strict_fp32)

    def policy(observations: np.ndarray) -> NDArray[np.float32]:
        return finite_actions(
            forward(jax.device_put(np.asarray(observations, dtype=np.float32), resolved_device)),
            config.exp_name,
        )

    return policy


if __name__ == "__main__":
    for run_directory in train(parse_cli(Args)):
        print(run_directory)
