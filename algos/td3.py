"""Train vanilla TD3 with twin critics, delayed actor updates and target smoothing."""

from contextlib import ExitStack, closing
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, Device, lax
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
    adam_step,
    finite_actions,
    init_adam,
    init_linear_kaiming,
    init_mlp_params,
    mlp_forward,
    polyak_update,
    resolve_jax_device,
    split_seed_keys,
    stack_pytrees,
    unstack_seed,
)
from rl.logging import RunLogger, TrainingTimer, create_run_loggers
from rl.replay import ReplayState, init_replay, sample_batch, write_batch

METRIC_INTERVAL = 1_000
REWARD_COL, BOOTSTRAP_COL, NEXT_OBS_START = range(3)


@dataclass(kw_only=True)
class Args:
    env_id: str = "HalfCheetah-v4"
    backend: str = "auto"
    seed: int = 0
    seeds: str = ""
    vmap_seeds: bool = False
    total_timesteps: int = 1_000_000
    num_envs: int = 1
    learning_starts: int = 25_000
    buffer_size: int = 1_000_000
    batch_size: int = 256
    gamma: float = 0.99
    tau: float = 0.005
    lr_actor: float = 3e-4
    lr_critic: float = 3e-4
    policy_freq: int = 2
    utd: float = 1.0
    hidden: int = 256
    exp_noise: float = 0.1
    target_policy_noise: float = 0.2
    noise_clip: float = 0.5
    eval_freq: int = 10_000
    eval_episodes: int = 5
    eval_seed: int = 0
    test_episodes: int = 20
    test_seed: int = 1
    output_dir: str = "runs"
    exp_name: str = "td3"
    device: str = "auto"
    strict_fp32: bool = True
    async_eval: bool = True
    profile: bool = False
    env_threads: int = 0
    max_episode_steps: int | None = None
    eval_max_episode_steps: int | None = None


class TD3State(NamedTuple):
    actor: Weights
    actor_target: Weights
    actor_moments: AdamMoments[Weights]
    critics: Weights
    critic_targets: Weights
    critic_moments: AdamMoments[Weights]
    step: Array
    rng: Array


class UpdateMetrics(NamedTuple):
    critic_loss: Array
    actor_loss: Array
    q1: Array
    actor_updates: Array


class UpdateFunction(Protocol):
    def __call__(
        self, state: TD3State, replay: ReplayState, num_updates: int, /
    ) -> tuple[TD3State, UpdateMetrics]: ...


def actor_actions(weights: Weights, observations: Array, bounds: ActionBounds, *, strict_fp32: bool) -> Array:
    unit_actions = jnp.tanh(mlp_forward(weights, observations, jax.nn.relu, strict_fp32=strict_fp32))
    return bounds.clip(bounds.denormalize(unit_actions))


def initialize_actor(random_key: Array, obs_dim: int, action_dim: int, hidden: int) -> Weights:
    return init_mlp_params(random_key, (obs_dim, hidden, hidden, action_dim), init_linear_kaiming)


def initialize_state(
    init_key: Array, update_key: Array, *, obs_dim: int, action_dim: int, hidden: int
) -> TD3State:
    actor_key, critic_key = jax.random.split(init_key)
    actor = initialize_actor(actor_key, obs_dim, action_dim, hidden)
    critics = jax.vmap(
        lambda head_key: init_mlp_params(head_key, (obs_dim + action_dim, hidden, hidden, 1), init_linear_kaiming)
    )(jax.random.split(critic_key))
    return TD3State(
        actor, jax.tree.map(jnp.copy, actor), init_adam(actor),
        critics, jax.tree.map(jnp.copy, critics), init_adam(critics),
        jnp.zeros((), jnp.int32), update_key,
    )


def make_update_function(config: Args, bounds: ActionBounds) -> UpdateFunction:
    def critic_value(weights: Weights, observations: Array, actions: Array) -> Array:
        inputs = jnp.concatenate((observations, actions), axis=-1)
        return mlp_forward(weights, inputs, jax.nn.relu, strict_fp32=config.strict_fp32)[..., 0]

    def run_updates(state: TD3State, replay: ReplayState, num_updates: int) -> tuple[TD3State, UpdateMetrics]:
        def gradient_step(
            update_index: int, carry: tuple[TD3State, UpdateMetrics]
        ) -> tuple[TD3State, UpdateMetrics]:
            current, totals = carry
            next_key, replay_key, smoothing_key = jax.random.split(current.rng, 3)
            batch = sample_batch(replay, replay_key, config.batch_size)
            target_actions = actor_actions(
                current.actor_target, batch.next_obs, bounds, strict_fp32=config.strict_fp32
            )
            smoothing_noise = config.target_policy_noise * jax.random.normal(
                smoothing_key, target_actions.shape, dtype=jnp.float32
            )
            smoothing_noise = jnp.clip(smoothing_noise, -config.noise_clip, config.noise_clip)
            target_actions = bounds.clip(target_actions + bounds.half_range * smoothing_noise)
            target_values = jax.vmap(critic_value, in_axes=(0, None, None))(
                current.critic_targets, batch.next_obs, target_actions
            )
            targets = batch.rewards + config.gamma * batch.not_done * jnp.min(target_values, axis=0)

            def critic_loss(critics: Weights) -> tuple[Array, Array]:
                values = jax.vmap(critic_value, in_axes=(0, None, None))(critics, batch.obs, batch.actions)
                loss = jnp.sum(jnp.mean(jnp.square(values - targets), axis=1))
                return loss, jnp.mean(values[0])

            (loss, q1), gradients = jax.value_and_grad(critic_loss, has_aux=True)(current.critics)
            step = current.step + 1
            critics, critic_moments = adam_step(
                current.critics, current.critic_moments, gradients, config.lr_critic, step
            )
            updated = current._replace(critics=critics, critic_moments=critic_moments, step=step, rng=next_key)

            def update_actor(learner: TD3State) -> tuple[TD3State, Array]:
                first_critic = jax.tree.map(lambda heads: heads[0], learner.critics)

                def actor_loss(actor: Weights) -> Array:
                    actions = actor_actions(actor, batch.obs, bounds, strict_fp32=config.strict_fp32)
                    return -jnp.mean(critic_value(first_critic, batch.obs, actions))

                policy_loss, policy_gradients = jax.value_and_grad(actor_loss)(learner.actor)
                actor, actor_moments = adam_step(
                    learner.actor, learner.actor_moments, policy_gradients, config.lr_actor, step // config.policy_freq
                )
                return learner._replace(
                    actor=actor,
                    actor_moments=actor_moments,
                    actor_target=polyak_update(learner.actor_target, actor, config.tau),
                    critic_targets=polyak_update(learner.critic_targets, learner.critics, config.tau),
                ), policy_loss

            def keep_actor(learner: TD3State) -> tuple[TD3State, Array]:
                return learner, jnp.float32(0)

            actor_due = step % config.policy_freq == 0
            # The shared predicate keeps XLA from evaluating actor gradients on critic-only steps.
            any_actor_due = lax.psum(actor_due.astype(jnp.int32), "seeds") > 0
            updated, actor_loss = lax.cond(
                any_actor_due, lambda learner: lax.cond(actor_due, update_actor, keep_actor, learner), keep_actor, updated
            )
            return updated, UpdateMetrics(
                totals.critic_loss + loss, totals.actor_loss + actor_loss, totals.q1 + q1,
                totals.actor_updates + actor_due.astype(jnp.int32),
            )

        zero = jnp.float32(0)
        updated, totals = lax.fori_loop(
            0, num_updates, gradient_step, (state, UpdateMetrics(zero, zero, zero, jnp.int32(0)))
        )
        return updated, UpdateMetrics(
            totals.critic_loss / jnp.maximum(num_updates, 1),
            totals.actor_loss / jnp.maximum(totals.actor_updates, 1),
            totals.q1 / jnp.maximum(num_updates, 1),
            totals.actor_updates,
        )

    return jax.jit(jax.vmap(run_updates, in_axes=(0, 0, None), axis_name="seeds"), donate_argnums=(0,))


def train_group(config: Args, seeds: tuple[int, ...], loggers: list[RunLogger], device: Device) -> None:
    seed_count = len(seeds)
    env_threads = resolve_env_threads(config.env_threads, async_eval=config.async_eval)
    lane_count = seed_count * config.num_envs
    with (
        jax.default_device(device),
        closing(make_vector_env(
            config.env_id, num_envs=lane_count, backend=config.backend, num_threads=env_threads,
            max_episode_steps=config.max_episode_steps,
        )) as environment,
        TrainingTimer(loggers, profile=config.profile, steady_interval=METRIC_INTERVAL) as timer,
        AsyncEvaluator(
            config.env_id, backend=config.backend, num_seeds=seed_count, eval_seed=config.eval_seed,
            eval_episodes=config.eval_episodes, test_seed=config.test_seed, test_episodes=config.test_episodes,
            max_episode_steps=config.max_episode_steps,
            eval_max_episode_steps=config.eval_max_episode_steps,
            num_threads=env_threads,
            asynchronous=config.async_eval,
        ) as evaluator,
    ):
        bounds = ActionBounds.from_backend(environment, device)
        init_keys, update_keys, action_keys = stack_pytrees([split_seed_keys(seed) for seed in seeds])
        init_states = jax.jit(jax.vmap(
            lambda init_key, update_key: initialize_state(
                init_key, update_key, obs_dim=environment.obs_dim, action_dim=environment.action_dim, hidden=config.hidden
            )
        ))
        state = init_states(init_keys, update_keys)
        replay = jax.jit(jax.vmap(
            lambda: init_replay(config.buffer_size, environment.obs_dim, environment.action_dim, device),
            axis_size=seed_count,
        ))()

        def store_transitions(
            buffer: ReplayState, obs: Array, actions: Array, rows: Array,
        ) -> tuple[ReplayState, Array]:
            count = len(rows)
            rewards, not_done = rows[:, REWARD_COL], rows[:, BOOTSTRAP_COL]
            successors = rows[:, NEXT_OBS_START:]
            buffer = write_batch(buffer, obs[:count], actions[:count], rewards, not_done, successors)
            return buffer, successors

        write_replay = jax.jit(jax.vmap(store_transitions), donate_argnums=(0,))
        run_updates = make_update_function(config, bounds)
        action_shape = (config.num_envs, environment.action_dim)

        def warmup_actions(action_key: Array) -> tuple[Array, Array]:
            next_key, uniform_key = jax.random.split(action_key)
            random_actions = bounds.denormalize(
                jax.random.uniform(uniform_key, action_shape, dtype=jnp.float32, minval=-1.0, maxval=1.0)
            )
            return bounds.clip(random_actions), next_key

        def policy_explore(actor: Weights, observations: Array, action_key: Array) -> tuple[Array, Array]:
            next_key, noise_key = jax.random.split(action_key)
            planned_actions = actor_actions(actor, observations, bounds, strict_fp32=config.strict_fp32)
            noise = jax.random.normal(noise_key, action_shape, dtype=jnp.float32)
            return bounds.clip(planned_actions + config.exp_noise * bounds.half_range * noise), next_key

        def mixed_explore(
            actor: Weights, observations: Array, action_key: Array, training_mask: Array
        ) -> tuple[Array, Array]:
            next_key, noise_key, uniform_key = jax.random.split(action_key, 3)
            planned_actions = actor_actions(actor, observations, bounds, strict_fp32=config.strict_fp32)
            noise = jax.random.normal(noise_key, action_shape, dtype=jnp.float32)
            policy_actions = planned_actions + config.exp_noise * bounds.half_range * noise
            random_actions = bounds.denormalize(
                jax.random.uniform(uniform_key, action_shape, dtype=jnp.float32, minval=-1.0, maxval=1.0)
            )
            return bounds.clip(jnp.where(training_mask[:, None], policy_actions, random_actions)), next_key

        sample_warmup = jax.jit(jax.vmap(warmup_actions))
        explore_policy = jax.jit(jax.vmap(policy_explore))
        explore_mixed = jax.jit(jax.vmap(mixed_explore, in_axes=(0, 0, 0, None)))
        evaluate_actions = jax.jit(jax.vmap(
            lambda actor, observations: actor_actions(actor, observations, bounds, strict_fp32=config.strict_fp32)
        ))

        def evaluation_policy(actor: Weights) -> EvaluationPolicy:
            def policy(observations: np.ndarray) -> Array:
                return evaluate_actions(actor, jax.device_put(observations, device))
            return policy

        def collect_validation(actor: Weights) -> None:
            validation = evaluator.collect(wait=True)
            assert validation is not None
            step, results = validation
            timer.report_eval(step, evaluator.wait_seconds)
            for seed_index, (logger, result) in enumerate(zip(loggers, results, strict=True)):
                logger.validation(step, result, unstack_seed(actor, seed_index))

        lane_ids = np.arange(lane_count, dtype=np.intp).reshape(seed_count, config.num_envs)
        reset_generators = [generator for seed in seeds for generator in lane_reset_generators(seed, config.num_envs)]
        observations = environment.reset_sims(lane_ids.ravel(), reset_generators).astype(np.float32)
        observations = observations.reshape(seed_count, config.num_envs, environment.obs_dim)
        device_observations = jax.device_put(observations, device)
        episode_returns = np.zeros(lane_ids.shape, dtype=np.float64)
        episode_lengths = np.zeros(lane_ids.shape, dtype=np.int64)
        utd = Fraction(str(config.utd))
        update_credit = 0
        updates_total = 0
        next_metric_step = 0
        next_eval_step = config.eval_freq
        validation_actor: Weights | None = None
        timer.start((state, replay, device_observations))

        for previous_step in range(0, config.total_timesteps, config.num_envs):
            active_count = min(config.num_envs, config.total_timesteps - previous_step)
            step = previous_step + active_count
            active_ids = lane_ids[:, :active_count].ravel()
            timer.begin()
            if step <= config.learning_starts:
                actions, action_keys = sample_warmup(action_keys)
            elif previous_step >= config.learning_starts:
                actions, action_keys = explore_policy(state.actor, device_observations, action_keys)
            else:
                training_mask = previous_step + np.arange(config.num_envs) >= config.learning_starts
                actions, action_keys = explore_mixed(
                    state.actor, device_observations, action_keys, jax.device_put(training_mask, device)
                )
            host_actions = finite_actions(actions, "TD3")[:, :active_count]
            timer.lap("action")
            next_obs, rewards, terminated, truncated, _ = environment.step_subset(
                active_ids, host_actions.reshape(-1, environment.action_dim)
            )
            timer.lap("env_step")
            # Upload one FP32 block and unpack inside the replay JIT before any lane resets.
            rows = np.empty((len(rewards), NEXT_OBS_START + environment.obs_dim), dtype=np.float32)
            rows[:, REWARD_COL] = rewards
            rows[:, BOOTSTRAP_COL] = ~terminated
            rows[:, NEXT_OBS_START:] = next_obs
            replay, device_next_obs = write_replay(
                replay, device_observations, actions, jax.device_put(rows.reshape(seed_count, active_count, -1), device)
            )
            timer.lap("replay", (replay, device_next_obs))
            episode_returns[:, :active_count] += rewards.reshape(seed_count, active_count)
            episode_lengths[:, :active_count] += 1
            ended = np.flatnonzero(terminated | truncated)
            if ended.size:
                for position in ended:
                    seed_index, lane_index = divmod(int(position), active_count)
                    logger = loggers[seed_index]
                    logger.scalar("train/episodic_return", episode_returns[seed_index, lane_index], previous_step + lane_index + 1)
                    logger.scalar("train/episodic_length", episode_lengths[seed_index, lane_index], previous_step + lane_index + 1)
                    episode_returns[seed_index, lane_index] = 0
                    episode_lengths[seed_index, lane_index] = 0
                if step < config.total_timesteps:
                    reset_ids = active_ids[ended]
                    reset_obs = environment.reset_sims(
                        reset_ids, [reset_generators[lane_id] for lane_id in reset_ids]
                    )
                    observations = rows[:, NEXT_OBS_START:].copy()
                    observations[ended] = reset_obs
                    device_observations = jax.device_put(observations.reshape(seed_count, config.num_envs, -1), device)
            elif step < config.total_timesteps:
                device_observations = device_next_obs

            training_transitions = max(0, step - max(previous_step, config.learning_starts))
            num_updates, update_credit = divmod(update_credit + training_transitions * utd.numerator, utd.denominator)
            validation_due = step == config.total_timesteps or (config.eval_freq > 0 and step >= next_eval_step)
            report_due = validation_due
            if num_updates:
                timer.begin()
                state, metrics = run_updates(state, replay, num_updates)
                timer.lap("update", (state, metrics))
                first_actor_update = updates_total < config.policy_freq <= updates_total + num_updates
                updates_total += num_updates
                report_due = validation_due or step >= next_metric_step or first_actor_update
                if report_due:
                    host_metrics = jax.device_get(metrics)
                    for seed_index, logger in enumerate(loggers):
                        logger.scalar("train/critic_loss", host_metrics.critic_loss[seed_index], step)
                        logger.scalar("train/q1", host_metrics.q1[seed_index], step)
                        if host_metrics.actor_updates[seed_index]:
                            logger.scalar("train/actor_loss", host_metrics.actor_loss[seed_index], step)
                    next_metric_step = step + METRIC_INTERVAL

            if report_due:
                timer.report(step, learning=updates_total >= config.policy_freq)
            if validation_due:
                if validation_actor is not None:
                    collect_validation(validation_actor)
                # The learner donates its buffers while the evaluator reads this snapshot.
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
    if min(config.total_timesteps, config.num_envs, config.buffer_size, config.batch_size, config.policy_freq, config.hidden) < 1:
        raise ConfigError("Training timesteps, dimensions, buffer sizes and policy frequency must be positive")
    if min(config.learning_starts, config.eval_freq, config.utd, config.exp_noise, config.target_policy_noise, config.noise_clip) < 0:
        raise ConfigError("Warmup, evaluation frequency, UTD and noise settings must be nonnegative")
    if not 0 <= config.gamma <= 1 or not 0 < config.tau <= 1 or min(config.lr_actor, config.lr_critic) <= 0:
        raise ConfigError("Expected gamma in [0, 1], tau in (0, 1], and positive learning rates")
    if config.eval_max_episode_steps is not None and config.eval_max_episode_steps < 1:
        raise ConfigError("eval_max_episode_steps must be positive")
    seeds = parse_seed_spec(config.seeds) if config.seeds else (config.seed,)
    if any(not 0 <= seed < 2**32 for seed in seeds):
        raise ConfigError("Training seeds must be in [0, 2**32)")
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
    """Load a deterministic TD3 actor accepting observations with arbitrary batch axes."""
    resolved_device = resolve_jax_device(device, strict_fp32=False)
    checkpoint = load_checkpoint(checkpoint_path, resolved_device)
    config = load_config(Args, overrides=checkpoint.config)
    resolved_device = resolve_jax_device(device, strict_fp32=config.strict_fp32)
    with closing(make_vector_env(env_id or config.env_id, num_envs=1, backend=config.backend, num_threads=1)) as environment:
        bounds = ActionBounds.from_backend(environment, resolved_device)
        expected_actor = jax.eval_shape(
            lambda random_key: initialize_actor(random_key, environment.obs_dim, environment.action_dim, config.hidden),
            split_seed_keys(config.seed)[0],
        )
    validate_actor_shapes(checkpoint.actor, expected_actor)

    @jax.jit
    def forward(observations: Array) -> Array:
        return actor_actions(checkpoint.actor, observations, bounds, strict_fp32=config.strict_fp32)

    def policy(observations: np.ndarray) -> NDArray[np.float32]:
        return finite_actions(forward(jax.device_put(np.asarray(observations, dtype=np.float32), resolved_device)), "TD3")

    return policy


if __name__ == "__main__":
    for run_directory in train(parse_cli(Args)):
        print(run_directory)
