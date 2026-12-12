"""Fit on expert transitions and label an offline pool with frozen ReLOAD rewards."""

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, lax

from rl.config import ConfigError, parse_cli
from rl.data import file_hash, load_dataset, load_expert_transitions
from rl.jax_utils import PRNG_IMPL, resolve_jax_device
from rl.rnd import (
    RNDState,
    RNDType,
    familiarity_reward,
    init_rnd,
    rnd_error,
    rnd_targets,
    rnd_update,
    validate_rnd,
)


@dataclass(kw_only=True)
class Args:
    expert_path: str
    dataset_path: str
    output_path: str
    label_seed: int = 42
    rnd_type: RNDType = "standard"
    rnd_hidden: int = 256
    rnd_embedding_dim: int = 32
    rnd_lr: float = 1e-3
    rnd_batch_size: int = 32
    rnd_updates: int = 200
    normalize_inputs: bool = True
    reward_transform: Literal["exponential", "negative"] = "exponential"
    reward_alpha: float = 10.0
    reward_beta: float = 5.0
    chunk_size: int = 16384
    device: str = "auto"


def fit_experts(config: Args, features: Array) -> tuple[RNDState, Array]:
    """Compute the frozen teacher once per expert pair, including the Bayesian JVP."""
    model_key, sampling_key = jax.random.split(jax.random.key(config.label_seed, impl=PRNG_IMPL))
    initial = init_rnd(model_key, features.shape[1], config.rnd_hidden, config.rnd_embedding_dim, config.rnd_type)
    targets = rnd_targets(initial.target, features)

    def step(index: int, state: RNDState) -> RNDState:
        rows = jax.random.randint(
            jax.random.fold_in(sampling_key, index), (config.rnd_batch_size,), 0, features.shape[0]
        )
        updated, _ = rnd_update(state, features[rows], config.rnd_lr, targets=targets[rows])
        return updated

    trained = lax.fori_loop(0, config.rnd_updates, step, initial)
    return trained, rnd_error(trained, features).mean()


def relabel(config: Args) -> Path:
    """Write labels in source transition order, leaving the original dataset intact."""
    validate_rnd(config.rnd_type, config.rnd_hidden, config.rnd_embedding_dim, config.rnd_lr, config.rnd_batch_size)
    if min(config.rnd_updates, config.chunk_size) < 1 or not 0 <= config.label_seed < 2**32:
        raise ConfigError("Require positive rnd_updates and chunk_size, and a uint32 label_seed")
    if config.reward_transform not in ("exponential", "negative"):
        raise ConfigError(f"Unknown reward_transform {config.reward_transform!r}")
    if not all(math.isfinite(value) and value > 0 for value in (config.reward_alpha, config.reward_beta)):
        raise ConfigError("reward_alpha and reward_beta must be finite and positive")
    output = Path(config.output_path)
    if output.resolve() in (Path(config.dataset_path).resolve(), Path(config.expert_path).resolve()):
        raise ConfigError("Choose an output_path distinct from both input files")
    if Path(config.expert_path).samefile(config.dataset_path):
        raise ConfigError("expert_path and dataset_path must refer to different files")

    device = resolve_jax_device(config.device, strict_fp32=True)
    expert = load_expert_transitions(config.expert_path)
    dataset = load_dataset(config.dataset_path)
    if expert.shape[1] != 2 * dataset.observations.shape[1]:
        raise ValueError("Expert and dataset observation dimensions differ")
    count = len(dataset.observations)
    errors = np.empty(count, dtype=np.float32)
    rewards = np.empty_like(errors)
    chunk_size = min(count, config.chunk_size)
    mean = np.zeros(expert.shape[1], dtype=np.float32)
    scale = np.ones_like(mean)
    if config.normalize_inputs:
        mean = expert.mean(axis=0, dtype=np.float64).astype(np.float32)
        deviation = expert.std(axis=0, dtype=np.float64)
        # Constant expert coordinates still carry information outside the demonstrations.
        scale = np.where(deviation > 1e-6, deviation, 1.0).astype(np.float32)

    def normalized(features: Array) -> Array:
        if not config.normalize_inputs:
            return features
        return jnp.clip((features - mean) / scale, -5.0, 5.0)

    @jax.jit
    def score(state: RNDState, observations: Array, next_observations: Array) -> tuple[Array, Array]:
        errors = rnd_error(state, normalized(jnp.concatenate((observations, next_observations), axis=-1)))
        if config.reward_transform == "negative":
            return errors, -errors
        return errors, familiarity_reward(errors, config.reward_alpha, config.reward_beta)

    with jax.default_device(device):
        fit = jax.jit(lambda pairs: fit_experts(config, normalized(pairs)))
        state, expert_error = fit(jax.device_put(expert, device))
        for start in range(0, count, chunk_size):
            stop = min(start + chunk_size, count)
            # Overlap the last window to keep a single compiled shape.
            window = slice(stop - chunk_size, stop)
            batch_errors, batch_rewards = jax.device_get(score(
                state, jax.device_put(dataset.observations[window], device),
                jax.device_put(dataset.next_observations[window], device),
            ))
            errors[start:stop] = batch_errors[-(stop - start):]
            rewards[start:stop] = batch_rewards[-(stop - start):]

    if not np.isfinite(float(expert_error)) or not np.isfinite(errors).all() or not np.isfinite(rewards).all():
        raise FloatingPointError("Nonfinite RND scores or rewards")
    if config.reward_transform == "exponential" and not rewards.any():
        raise FloatingPointError("All rewards underflowed. Normalize inputs or reduce reward_beta.")
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        pending = Path(temporary) / "labels.npz"
        np.savez(
            pending, allow_pickle=False, rewards=rewards, prediction_error=errors,
            dataset_hash=file_hash(config.dataset_path), expert_hash=file_hash(config.expert_path),
            transition_hash=dataset.transition_hash(), label_seed=config.label_seed,
            expert_transition_count=len(expert), expert_mean_error=float(expert_error),
            input_mean=mean, input_scale=scale,
            config_json=json.dumps(asdict(config), sort_keys=True, allow_nan=False),
        )
        pending.replace(output)
    return output


if __name__ == "__main__":
    print(relabel(parse_cli(Args)))
