"""Train vanilla continuous-action PPO with GAE and clipped policy updates."""

import logging
import math
from contextlib import ExitStack, closing
from dataclasses import dataclass
from functools import partial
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
    ObsNormState,
    RunningReturnNorm,
    Weights,
    WelfordNorm,
    adam_step,
    clip_by_global_norm,
    finite_actions,
    init_adam,
    init_linear_orthogonal,
    init_mlp_params,
    mlp_forward,
    preprocess_observations,
    resolve_jax_device,
    split_seed_keys,
    stack_pytrees,
    unstack_seed,
)
from rl.logging import RunLogger, TrainingTimer, create_run_loggers

LOG = logging.getLogger(__name__)


@dataclass(kw_only=True)
class Args:
    env_id: str = "HalfCheetah-v4"
    backend: str = "auto"
    seed: int = 0
    seeds: str = ""
    vmap_seeds: bool = False
    total_timesteps: int = 1_000_000
    num_envs: int = 64
    num_steps: int = 32
    learning_rate: float = 3e-4
    anneal_lr: bool = True
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 10
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    adam_eps: float = 1e-5
    target_kl: float = 0.0
    hidden: int = 64
    norm_obs: bool = True
    norm_reward: bool = True
    obs_clip: float = 10.0
    reward_clip: float = 10.0
    eval_freq: int = 10_000
    eval_episodes: int = 5
    eval_seed: int = 0
    test_episodes: int = 20
    test_seed: int = 1
    output_dir: str = "runs"
    exp_name: str = "ppo"
    device: str = "auto"
    strict_fp32: bool = True
    async_eval: bool = True
    profile: bool = False
    env_threads: int = 0
    max_episode_steps: int | None = None
    eval_max_episode_steps: int | None = None


class PPOParameters(NamedTuple):
    actor: Weights
    critic: Weights


class PPOState(NamedTuple):
    params: PPOParameters
    moments: AdamMoments[PPOParameters]
    opt_step: Array
    rng: Array


class RolloutBuffer(NamedTuple):
    observations: Array
    actions: Array
    log_probs: Array
    values: Array

    @classmethod
    def allocate(
        cls,
        seed_count: int,
        num_steps: int,
        num_envs: int,
        obs_dim: int,
        action_dim: int,
        device: Device,
    ) -> "RolloutBuffer":
        batch_shape = (seed_count, num_steps, num_envs)
        return cls(
            jnp.zeros((*batch_shape, obs_dim), jnp.float32, device=device),
            jnp.zeros((*batch_shape, action_dim), jnp.float32, device=device),
            jnp.zeros(batch_shape, jnp.float32, device=device),
            jnp.zeros(batch_shape, jnp.float32, device=device),
        )


class UpdateFunction(Protocol):
    def __call__(
        self,
        state: PPOState,
        rollout: RolloutBuffer,
        rewards: Array,
        dones: Array,
        last_observations: Array,
        learning_rate: np.float32,
        /,
    ) -> tuple[PPOState, dict[str, Array]]: ...


def initialize_actor(random_key: Array, obs_dim: int, action_dim: int, hidden: int) -> Weights:
    actor = init_mlp_params(
        random_key, (obs_dim, hidden, hidden, action_dim), init_linear_orthogonal,
        final_initializer=partial(init_linear_orthogonal, gain=0.01),
    )
    actor["log_std"] = jnp.zeros(action_dim, jnp.float32)
    return actor


def initialize_state(
    init_key: Array, update_key: Array, *, obs_dim: int, action_dim: int, hidden: int
) -> PPOState:
    actor_key, critic_key = jax.random.split(init_key)
    params = PPOParameters(
        initialize_actor(actor_key, obs_dim, action_dim, hidden),
        init_mlp_params(
            critic_key, (obs_dim, hidden, hidden, 1), init_linear_orthogonal,
            final_initializer=partial(init_linear_orthogonal, gain=1.0),
        ),
    )
    return PPOState(params, init_adam(params), jnp.zeros((), jnp.int32), update_key)


def actor_mean(weights: Weights, observations: Array, *, strict_fp32: bool) -> Array:
    return mlp_forward(weights, observations, jnp.tanh, strict_fp32=strict_fp32)


def critic_value(weights: Weights, observations: Array, *, strict_fp32: bool) -> Array:
    return mlp_forward(weights, observations, jnp.tanh, strict_fp32=strict_fp32)[..., 0]


def gaussian_log_prob(mean: Array, log_std: Array, actions: Array) -> Array:
    residual = (actions - mean) * jnp.exp(-log_std)
    return -jnp.sum(0.5 * jnp.square(residual) + log_std + 0.5 * math.log(2 * math.pi), axis=-1)


def environment_actions(actions: Array, bounds: ActionBounds) -> Array:
    return bounds.clip(bounds.denormalize(jnp.clip(actions, -1.0, 1.0)))


def compute_gae(
    rewards: Array, values: Array, dones: Array, last_values: Array, *, gamma: float, gae_lambda: float
) -> tuple[Array, Array]:
    next_values = jnp.concatenate((values[1:], last_values[None, :]), axis=0)
    deltas = rewards + gamma * jnp.where(dones, 0.0, next_values) - values
    continues = ~dones

    def step(next_advantage: Array, current: tuple[Array, Array]) -> tuple[Array, Array]:
        delta, continuation = current
        advantage = delta + gamma * gae_lambda * continuation * next_advantage
        return advantage, advantage

    _, advantages = lax.scan(step, jnp.zeros_like(last_values), (deltas, continues), reverse=True)
    return advantages, advantages + values


def make_update_function(config: Args) -> UpdateFunction:
    batch_size = config.num_steps * config.num_envs
    minibatch_size = batch_size // config.num_minibatches

    def run_update(
        state: PPOState,
        rollout: RolloutBuffer,
        rewards: Array,
        dones: Array,
        last_observations: Array,
        learning_rate: Array,
    ) -> tuple[PPOState, dict[str, Array]]:
        last_values = critic_value(state.params.critic, last_observations, strict_fp32=config.strict_fp32)
        advantages, returns = compute_gae(
            rewards, rollout.values, dones, last_values, gamma=config.gamma, gae_lambda=config.gae_lambda
        )
        observations = rollout.observations.reshape(batch_size, -1)
        actions = rollout.actions.reshape(batch_size, -1)
        old_log_probs = rollout.log_probs.reshape(batch_size)
        old_values = rollout.values.reshape(batch_size)
        advantages = advantages.reshape(batch_size)
        returns = returns.reshape(batch_size)

        def minibatch_step(learner: PPOState, indices: Array) -> tuple[PPOState, dict[str, Array]]:
            minibatch_observations = observations[indices]
            minibatch_advantages = advantages[indices]
            if config.norm_adv:
                deviation = jnp.std(minibatch_advantages, ddof=int(minibatch_size > 1))
                minibatch_advantages = (minibatch_advantages - jnp.mean(minibatch_advantages)) / (deviation + 1e-8)

            def loss(params: PPOParameters) -> tuple[Array, dict[str, Array]]:
                mean = actor_mean(params.actor, minibatch_observations, strict_fp32=config.strict_fp32)
                log_std = params.actor["log_std"]
                log_ratio = gaussian_log_prob(mean, log_std, actions[indices]) - old_log_probs[indices]
                ratio = jnp.exp(log_ratio)
                clipped_ratio = jnp.clip(ratio, 1.0 - config.clip_coef, 1.0 + config.clip_coef)
                policy_loss = -jnp.mean(jnp.minimum(ratio * minibatch_advantages, clipped_ratio * minibatch_advantages))
                values = critic_value(params.critic, minibatch_observations, strict_fp32=config.strict_fp32)
                squared_value_error = jnp.square(values - returns[indices])
                if config.clip_vloss:
                    clipped_value = old_values[indices] + jnp.clip(
                        values - old_values[indices], -config.clip_coef, config.clip_coef
                    )
                    squared_value_error = jnp.maximum(squared_value_error, jnp.square(clipped_value - returns[indices]))
                value_loss = 0.5 * jnp.mean(squared_value_error)
                entropy = jnp.sum(log_std + 0.5 * (1.0 + math.log(2 * math.pi)))
                total_loss = policy_loss + config.vf_coef * value_loss - config.ent_coef * entropy
                return total_loss, {
                    "policy_loss": policy_loss,
                    "value_loss": value_loss,
                    "entropy": entropy,
                    "approx_kl": jnp.mean(jnp.expm1(log_ratio) - log_ratio),
                    "clipfrac": jnp.mean(jnp.abs(ratio - 1.0) > config.clip_coef),
                }

            (_, metrics), gradients = jax.value_and_grad(loss, has_aux=True)(learner.params)
            gradients, _ = clip_by_global_norm(gradients, config.max_grad_norm)
            opt_step = learner.opt_step + 1
            params, moments = adam_step(
                learner.params, learner.moments, gradients, learning_rate, opt_step, eps=config.adam_eps
            )
            return learner._replace(params=params, moments=moments, opt_step=opt_step), metrics

        metric_totals = {
            name: jnp.float32(0) for name in ("policy_loss", "value_loss", "entropy", "approx_kl", "clipfrac")
        }

        def epoch(
            carry: tuple[PPOState, dict[str, Array], Array, Array], _: None
        ) -> tuple[tuple[PPOState, dict[str, Array], Array, Array], None]:
            def update(
                current: tuple[PPOState, dict[str, Array], Array, Array]
            ) -> tuple[PPOState, dict[str, Array], Array, Array]:
                learner, totals, epoch_count, _ = current
                next_key, permutation_key = jax.random.split(learner.rng)
                indices = jax.random.permutation(permutation_key, batch_size).reshape(config.num_minibatches, -1)
                learner, metrics = lax.scan(minibatch_step, learner._replace(rng=next_key), indices)
                totals = jax.tree.map(lambda total, values: total + jnp.mean(values), totals, metrics)
                stopped = metrics["approx_kl"][-1] > config.target_kl
                return learner, totals, epoch_count + 1, stopped

            if config.target_kl > 0:
                # Skip the whole epoch once every seed has crossed its KL threshold.
                active_count = lax.psum((~carry[3]).astype(jnp.int32), "seeds")
                return lax.cond(
                    active_count > 0,
                    lambda current: lax.cond(current[3], lambda stopped: stopped, update, current),
                    lambda stopped: stopped,
                    carry,
                ), None
            return update(carry), None

        (updated, totals, epoch_count, _), _ = lax.scan(
            epoch, (state, metric_totals, jnp.int32(0), jnp.bool_(False)), None, length=config.update_epochs
        )
        metrics = jax.tree.map(lambda total: total / epoch_count, totals)
        return_variance = jnp.var(returns)
        metrics["explained_variance"] = jnp.where(
            return_variance > 0, 1.0 - jnp.var(returns - old_values) / return_variance, 0.0
        )
        return updated, metrics

    return jax.jit(jax.vmap(run_update, in_axes=(0, 0, 0, 0, 0, None), axis_name="seeds"), donate_argnums=(0,))


def train_group(config: Args, seeds: tuple[int, ...], loggers: list[RunLogger], device: Device) -> None:
    seed_count = len(seeds)
    env_threads = resolve_env_threads(config.env_threads, async_eval=config.async_eval)
    lane_count = seed_count * config.num_envs
    rollout_steps = config.num_envs * config.num_steps
    num_rollouts, discarded = divmod(config.total_timesteps, rollout_steps)
    final_step = num_rollouts * rollout_steps
    if discarded:
        LOG.warning(
            "PPO requested %d timesteps, using %d in %d whole rollouts and discarding %d",
            config.total_timesteps, final_step, num_rollouts, discarded,
        )
    for logger in loggers:
        logger.scalar("budget/requested_timesteps", config.total_timesteps, 0)
        logger.scalar("budget/effective_timesteps", final_step, 0)
        logger.scalar("budget/discarded_timesteps", discarded, 0)
        logger.scalar("budget/num_rollouts", num_rollouts, 0)
    obs_clip = config.obs_clip if config.norm_obs else None

    with (
        jax.default_device(device),
        closing(make_vector_env(
            config.env_id, num_envs=lane_count, backend=config.backend, num_threads=env_threads,
            max_episode_steps=config.max_episode_steps,
        )) as environment,
        TrainingTimer(loggers, profile=config.profile) as timer,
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
        update_ppo = make_update_function(config)

        def sample_step(
            params: PPOParameters,
            buffer: RolloutBuffer,
            observations: Array,
            action_key: Array,
            step_index: Array,
        ) -> tuple[RolloutBuffer, Array, Array, Array]:
            next_key, sample_key = jax.random.split(action_key)
            mean = actor_mean(params.actor, observations, strict_fp32=config.strict_fp32)
            log_std = params.actor["log_std"]
            raw_actions = mean + jnp.exp(log_std) * jax.random.normal(sample_key, mean.shape, dtype=jnp.float32)
            log_probs = gaussian_log_prob(mean, log_std, raw_actions)
            values = critic_value(params.critic, observations, strict_fp32=config.strict_fp32)
            updated = RolloutBuffer(
                lax.dynamic_update_slice_in_dim(buffer.observations, observations[None], step_index, axis=0),
                lax.dynamic_update_slice_in_dim(buffer.actions, raw_actions[None], step_index, axis=0),
                lax.dynamic_update_slice_in_dim(buffer.log_probs, log_probs[None], step_index, axis=0),
                lax.dynamic_update_slice_in_dim(buffer.values, values[None], step_index, axis=0),
            )
            return updated, environment_actions(raw_actions, bounds), next_key, step_index + 1

        def evaluate_actor(actor: Weights, statistics: Array, observations: Array) -> Array:
            normalized = preprocess_observations(observations, statistics, obs_clip)
            return environment_actions(actor_mean(actor, normalized, strict_fp32=config.strict_fp32), bounds)

        sample_and_store = jax.jit(
            jax.vmap(sample_step, in_axes=(0, 0, 0, 0, None), out_axes=(0, 0, 0, None)),
            donate_argnums=(1,),
        )
        bootstrap_values = jax.jit(
            jax.vmap(lambda critic, observations: critic_value(critic, observations, strict_fp32=config.strict_fp32))
        )
        evaluate_actions = jax.jit(jax.vmap(evaluate_actor))

        def evaluation_policy(actor: Weights, statistics: np.ndarray) -> EvaluationPolicy:
            device_statistics = jax.device_put(statistics, device)

            def policy(observations: np.ndarray) -> Array:
                return evaluate_actions(actor, device_statistics, jax.device_put(observations, device))
            return policy

        def collect_validation(actor: Weights, norm_states: list[ObsNormState | None]) -> None:
            validation = evaluator.collect(wait=True)
            assert validation is not None
            step, results = validation
            for seed_index, (logger, result) in enumerate(zip(loggers, results, strict=True)):
                if config.profile:
                    logger.scalar("perf/eval_wait_ms", evaluator.wait_seconds * 1000, step)
                logger.validation(
                    step, result, unstack_seed(actor, seed_index), obs_norm_state=norm_states[seed_index]
                )

        norm_observations = WelfordNorm(environment.obs_dim, seed_count=seed_count) if config.norm_obs else None
        norm_rewards = RunningReturnNorm(
            config.num_envs, config.gamma, seed_count=seed_count, clip=config.reward_clip
        ) if config.norm_reward else None
        empty_statistics = np.zeros((seed_count, 2, environment.obs_dim), dtype=np.float32)

        observation_shape = (seed_count, config.num_envs, environment.obs_dim)
        lane_ids = np.arange(lane_count, dtype=np.intp)
        reset_generators = [generator for seed in seeds for generator in lane_reset_generators(seed, config.num_envs)]
        initial_observations = environment.reset_sims(lane_ids, reset_generators).reshape(observation_shape)
        statistics = empty_statistics
        if norm_observations is not None:
            norm_observations.update_batch(initial_observations)
            statistics = norm_observations.statistics()
        observations = preprocess_observations(
            initial_observations.astype(np.float32), statistics.swapaxes(0, 1)[:, :, None, :], obs_clip
        )
        device_observations = jax.device_put(observations, device)
        rollout = RolloutBuffer.allocate(
            seed_count, config.num_steps, config.num_envs, environment.obs_dim, environment.action_dim, device
        )
        rollout_rewards = np.empty((seed_count, config.num_steps, config.num_envs), dtype=np.float32)
        rollout_dones = np.empty((seed_count, config.num_steps, config.num_envs), dtype=np.bool_)
        first_index = jax.device_put(np.int32(0), device)
        episode_returns = np.zeros((seed_count, config.num_envs), dtype=np.float64)
        episode_lengths = np.zeros_like(episode_returns, dtype=np.int64)
        next_eval_step = config.eval_freq
        validation_actor: Weights | None = None
        validation_norm: list[ObsNormState | None] = [None] * seed_count
        timer.start((state, rollout, device_observations))

        for rollout_index in range(num_rollouts):
            step_index = first_index
            for rollout_step in range(config.num_steps):
                timer.begin()
                rollout, bounded, action_keys, step_index = sample_and_store(
                    state.params, rollout, device_observations, action_keys, step_index
                )
                host_actions = finite_actions(bounded, "PPO")
                timer.lap("action")
                next_obs, step_rewards, terminated, truncated, _ = environment.step_subset(
                    lane_ids, host_actions.reshape(lane_count, environment.action_dim)
                )
                timer.lap("env_step")
                step_rewards = step_rewards.reshape(seed_count, config.num_envs)
                terminated = terminated.reshape(step_rewards.shape)
                truncated = truncated.reshape(step_rewards.shape)
                step_dones = terminated | truncated
                rollout_dones[:, rollout_step] = step_dones
                rollout_rewards[:, rollout_step] = (
                    norm_rewards.normalize(step_rewards, step_dones) if norm_rewards is not None else step_rewards
                )

                episode_returns += step_rewards
                episode_lengths += 1
                raw_next_observations = next_obs.reshape(observation_shape)
                ended = np.flatnonzero(step_dones)
                if ended.size:
                    observations_after_reset = raw_next_observations.copy()
                    reset_observations = environment.reset_sims(ended, [reset_generators[lane_id] for lane_id in ended])
                    observations_after_reset.reshape(lane_count, environment.obs_dim)[ended] = reset_observations
                    for position in ended:
                        seed_index, lane_index = divmod(int(position), config.num_envs)
                        step = rollout_index * rollout_steps + rollout_step * config.num_envs + lane_index + 1
                        logger = loggers[seed_index]
                        logger.scalar("train/episodic_return", episode_returns[seed_index, lane_index], step)
                        logger.scalar("train/episodic_length", episode_lengths[seed_index, lane_index], step)
                        episode_returns[seed_index, lane_index] = 0
                        episode_lengths[seed_index, lane_index] = 0
                else:
                    observations_after_reset = raw_next_observations

                if norm_observations is not None:
                    norm_observations.update_batch(raw_next_observations)
                    if ended.size:
                        norm_observations.update_batch(observations_after_reset, mask=step_dones)
                    statistics = norm_observations.statistics()
                broadcast_statistics = statistics.swapaxes(0, 1)[:, :, None, :]
                observations = preprocess_observations(
                    observations_after_reset.astype(np.float32), broadcast_statistics, obs_clip
                )
                device_observations = jax.device_put(observations, device)
                timeouts = truncated & ~terminated
                if timeouts.any():
                    norm_terminal = preprocess_observations(
                        raw_next_observations.astype(np.float32), broadcast_statistics, obs_clip
                    )
                    terminal_values = np.asarray(
                        bootstrap_values(state.params.critic, jax.device_put(norm_terminal, device)),
                        dtype=np.float32,
                    )
                    step_target_rewards = rollout_rewards[:, rollout_step]
                    step_target_rewards[timeouts] += np.float32(config.gamma) * terminal_values[timeouts]

                timer.lap("collection", device_observations)

            step = (rollout_index + 1) * rollout_steps
            learning_rate = config.learning_rate
            if config.anneal_lr:
                learning_rate *= 1.0 - rollout_index / num_rollouts
            timer.begin()
            state, metrics = update_ppo(
                state,
                rollout,
                jax.device_put(rollout_rewards, device),
                jax.device_put(rollout_dones, device),
                device_observations,
                np.float32(learning_rate),
            )
            host_metrics = jax.device_get(metrics)
            timer.lap("update", state)
            timer.report(step, learning=True)
            for seed_index, logger in enumerate(loggers):
                for name, values in host_metrics.items():
                    logger.scalar(f"train/{name}", values[seed_index], step)
                logger.scalar("train/learning_rate", learning_rate, step)

            if step == final_step or (config.eval_freq > 0 and step >= next_eval_step):
                if validation_actor is not None:
                    collect_validation(validation_actor, validation_norm)
                validation_actor = jax.tree.map(jnp.copy, state.params.actor)
                if norm_observations is not None:
                    validation_norm = [norm_observations.state_dict(index) for index in range(seed_count)]
                evaluator.validate(step, evaluation_policy(validation_actor, statistics))
                if config.eval_freq:
                    next_eval_step = (step // config.eval_freq + 1) * config.eval_freq

        assert validation_actor is not None
        collect_validation(validation_actor, validation_norm)
        best_policy = None
        if any(logger.best_validation[0] != final_step for logger in loggers):
            checkpoints = [load_checkpoint(logger.best_path, device) for logger in loggers]
            best_actor = stack_pytrees([checkpoint.actor for checkpoint in checkpoints])
            best_statistics = np.stack([
                np.stack((checkpoint.obs_norm["mean_f32"], checkpoint.obs_norm["inv_std_f32"]))
                for checkpoint in checkpoints
            ]) if config.norm_obs else empty_statistics
            best_policy = evaluation_policy(best_actor, best_statistics)
        final_test, best_test = evaluator.finish(evaluation_policy(validation_actor, statistics), best_policy=best_policy)
        for seed_index, logger in enumerate(loggers):
            logger.finish(
                final_test[seed_index], best_test[seed_index], unstack_seed(validation_actor, seed_index),
                obs_norm_state=validation_norm[seed_index],
            )


def train(config: Args) -> list[Path]:
    if min(config.num_envs, config.num_steps, config.num_minibatches, config.update_epochs, config.hidden) < 1:
        raise ConfigError("Environment, rollout, minibatch, epoch and network dimensions must be positive")
    rollout_steps = config.num_envs * config.num_steps
    if config.total_timesteps < rollout_steps or rollout_steps % config.num_minibatches:
        raise ConfigError("PPO needs a whole rollout and a rollout size divisible by num_minibatches")
    if config.norm_adv and rollout_steps // config.num_minibatches < 2:
        raise ConfigError("norm_adv requires at least 2 samples per minibatch")
    if min(config.learning_rate, config.adam_eps, config.max_grad_norm, config.obs_clip, config.reward_clip) <= 0:
        raise ConfigError("Learning rate, Adam epsilon, gradient norm limit and normalization clips must be positive")
    if not 0 <= config.gamma <= 1 or not 0 <= config.gae_lambda <= 1:
        raise ConfigError("Expected gamma and gae_lambda in [0, 1]")
    if min(config.clip_coef, config.ent_coef, config.vf_coef, config.target_kl, config.eval_freq) < 0:
        raise ConfigError("Loss coefficients, target KL and evaluation frequency must be nonnegative")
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


def load_policy(checkpoint_path: str | Path, *, device: str = "auto") -> EvaluationPolicy:
    """Load a deterministic PPO actor with its frozen observation statistics."""
    resolved_device = resolve_jax_device(device, strict_fp32=False)
    checkpoint = load_checkpoint(checkpoint_path, resolved_device)
    config = load_config(Args, overrides=checkpoint.config)
    resolved_device = resolve_jax_device(device, strict_fp32=config.strict_fp32)
    with closing(make_vector_env(config.env_id, num_envs=1, backend=config.backend, num_threads=1)) as environment:
        bounds = ActionBounds.from_backend(environment, resolved_device)
        obs_dim = environment.obs_dim
        expected_actor = jax.eval_shape(
            lambda random_key: initialize_actor(random_key, obs_dim, environment.action_dim, config.hidden),
            split_seed_keys(config.seed)[0],
        )
    validate_actor_shapes(checkpoint.actor, expected_actor)
    normalizer = WelfordNorm(obs_dim)
    if config.norm_obs:
        if checkpoint.obs_norm is None:
            raise ValueError("PPO checkpoint is missing observation normalization")
        normalizer.load_state_dict(checkpoint.obs_norm)
    statistics = jax.device_put(normalizer.statistics(), resolved_device)
    clip = config.obs_clip if config.norm_obs else None

    @jax.jit
    def forward(observations: Array) -> Array:
        normalized = preprocess_observations(observations, statistics, clip)
        return environment_actions(actor_mean(checkpoint.actor, normalized, strict_fp32=config.strict_fp32), bounds)

    def policy(observations: np.ndarray) -> NDArray[np.float32]:
        return finite_actions(forward(jax.device_put(np.asarray(observations, dtype=np.float32), resolved_device)), "PPO")

    return policy


if __name__ == "__main__":
    for run_directory in train(parse_cli(Args)):
        print(run_directory)
