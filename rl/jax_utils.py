"""JAX network, optimizer and normalization primitives."""

import math
import os
from itertools import pairwise
from typing import NamedTuple, Protocol

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, Device, lax
from numpy.typing import NDArray

from rl.config import ConfigError

type Weights = dict[str, Array]
type ObsNormState = dict[str, np.ndarray]

PRNG_IMPL = "threefry2x32"
LOG_ADAM_BETA1 = math.log(0.9)
LOG_ADAM_BETA2 = math.log(0.999)


class Activation(Protocol):
    def __call__(self, inputs: Array, /) -> Array: ...


class LinearInitializer(Protocol):
    def __call__(self, random_key: Array, input_width: int, output_width: int, /) -> tuple[Array, Array]: ...


class AdamMoments[WeightsTree](NamedTuple):
    first: WeightsTree
    second: WeightsTree


def matmul(left: Array, right: Array, *, strict_fp32: bool = True) -> Array:
    precision = lax.DotAlgorithmPreset.F32_F32_F32 if strict_fp32 else None
    return jnp.matmul(left, right, precision=precision)


def linear(weights: Weights, name: str, inputs: Array, *, strict_fp32: bool = True) -> Array:
    return matmul(inputs, weights[name + ".weight"], strict_fp32=strict_fp32) + weights[name + ".bias"]


def mlp_forward(
    weights: Weights, inputs: Array, activation: Activation, num_layers: int = 3, *, strict_fp32: bool = True
) -> Array:
    for layer_index in range(1, num_layers):
        inputs = activation(linear(weights, f"l{layer_index}", inputs, strict_fp32=strict_fp32))
    return linear(weights, f"l{num_layers}", inputs, strict_fp32=strict_fp32)


def init_linear_kaiming(random_key: Array, input_width: int, output_width: int) -> tuple[Array, Array]:
    bound = 1.0 / math.sqrt(input_width)
    weight_key, bias_key = jax.random.split(random_key)
    weight = jax.random.uniform(
        weight_key, (input_width, output_width), jnp.float32, minval=-bound, maxval=bound
    )
    bias = jax.random.uniform(bias_key, (output_width,), jnp.float32, minval=-bound, maxval=bound)
    return weight, bias


def init_linear_orthogonal(
    random_key: Array, input_width: int, output_width: int, gain: float = math.sqrt(2.0)
) -> tuple[Array, Array]:
    weight = jax.nn.initializers.orthogonal(gain)(random_key, (input_width, output_width), jnp.float32)
    return weight, jnp.zeros(output_width, dtype=jnp.float32)


def init_mlp_params(
    random_key: Array,
    widths: tuple[int, ...],
    initializer: LinearInitializer,
    *,
    final_initializer: LinearInitializer | None = None,
) -> Weights:
    weights: Weights = {}
    layer_keys = jax.random.split(random_key, len(widths) - 1)
    for index, (input_width, output_width) in enumerate(pairwise(widths), start=1):
        initialize = final_initializer if index == len(widths) - 1 and final_initializer else initializer
        weight, bias = initialize(layer_keys[index - 1], input_width, output_width)
        weights[f"l{index}.weight"] = weight
        weights[f"l{index}.bias"] = bias
    return weights


def split_seed_keys(seed: int) -> tuple[Array, Array, Array]:
    if not 0 <= seed < 2**32:
        raise ConfigError("Seed must be in [0, 2**32)")
    init_key, update_key, action_key = jax.random.split(jax.random.key(np.uint32(seed), impl=PRNG_IMPL), 3)
    return init_key, update_key, action_key


def init_adam[Tree](weights: Tree) -> AdamMoments[Tree]:
    return AdamMoments(jax.tree.map(jnp.zeros_like, weights), jax.tree.map(jnp.zeros_like, weights))


def adam_step[Tree](
    weights: Tree,
    moments: AdamMoments[Tree],
    gradients: Tree,
    learning_rate: float | Array,
    step: Array,
    *,
    eps: float = 1e-8,
) -> tuple[Tree, AdamMoments[Tree]]:
    step_float = step.astype(jnp.float32)
    step_size = learning_rate / (-jnp.expm1(step_float * LOG_ADAM_BETA1))
    second_correction = jnp.sqrt(-jnp.expm1(step_float * LOG_ADAM_BETA2))
    first = jax.tree.map(lambda moment, grad: moment + 0.1 * (grad - moment), moments.first, gradients)
    second = jax.tree.map(
        lambda moment, grad: 0.999 * moment + 0.001 * jnp.square(grad), moments.second, gradients
    )
    updated = jax.tree.map(
        lambda weight, mean, variance: weight - step_size * mean / (jnp.sqrt(variance) / second_correction + eps),
        weights, first, second,
    )
    return updated, AdamMoments(first, second)


def clip_by_global_norm[Tree](gradients: Tree, max_norm: float) -> tuple[Tree, Array]:
    norm = jnp.sqrt(sum(jnp.sum(jnp.square(gradient)) for gradient in jax.tree.leaves(gradients)))
    scale = jnp.minimum(1.0, max_norm / (norm + 1e-6))
    return jax.tree.map(lambda gradient: gradient * scale, gradients), norm


def polyak_update[Tree](target: Tree, weights: Tree, tau: float) -> Tree:
    return jax.tree.map(lambda old, new: (1.0 - tau) * old + tau * new, target, weights)


def stack_pytrees[Tree](trees: list[Tree]) -> Tree:
    return jax.tree.map(lambda *leaves: jnp.stack(leaves), *trees)


def unstack_seed[Tree](stacked: Tree, seed_index: int) -> Tree:
    return jax.tree.map(lambda leaf: leaf[seed_index], stacked)


def finite_actions(actions: Array | np.ndarray, algorithm_name: str = "Policy") -> NDArray[np.float32]:
    host_actions = np.asarray(actions, dtype=np.float32)
    if not np.isfinite(host_actions).all():
        raise FloatingPointError(f"{algorithm_name} produced nonfinite actions")
    return host_actions


def parse_device_spec(device_spec: str) -> tuple[str, int]:
    platform, separator, index_text = device_spec.lower().partition(":")
    if platform == "auto" and not separator:
        return platform, 0
    if platform not in ("cpu", "cuda", "gpu"):
        raise ConfigError(f"Expected auto, cpu[:index] or cuda[:index], got {device_spec!r}")
    if separator and (not index_text.isascii() or not index_text.isdecimal()):
        raise ConfigError(f"Invalid device index in {device_spec!r}")
    return ("cuda" if platform == "gpu" else platform), int(index_text or 0)


def resolve_jax_device(device_spec: str, *, strict_fp32: bool = True) -> Device:
    platform, index = parse_device_spec(device_spec)
    if platform == "auto":
        devices = jax.devices()
    else:
        try:
            devices = jax.devices(platform)
        except RuntimeError as error:
            raise ConfigError(f"Requested JAX device {device_spec!r} is unavailable") from error
    if index >= len(devices):
        raise ConfigError(f"Requested JAX device {device_spec!r} exceeds {len(devices)} available devices")
    device = devices[index]
    if device.platform in ("gpu", "cuda") and strict_fp32 and os.environ.get("NVIDIA_TF32_OVERRIDE") not in (None, "0"):
        raise ConfigError("Strict FP32 CUDA requires NVIDIA_TF32_OVERRIDE to be unset or 0")
    return device


class WelfordNorm:
    """Merge FP64 observation batches and cache FP32 inference statistics."""

    def __init__(self, observation_dimension: int, *, seed_count: int | None = None, eps: float = 1e-8) -> None:
        if observation_dimension < 1 or (seed_count is not None and seed_count < 1) or not math.isfinite(eps) or eps <= 0:
            raise ValueError("Observation dimension, seed count and normalization epsilon must be positive")
        prefix = () if seed_count is None else (seed_count,)
        self.count = np.zeros(prefix, dtype=np.float64)
        self.mean = np.zeros((*prefix, observation_dimension), dtype=np.float64)
        self.m2 = np.zeros_like(self.mean)
        self.eps = eps
        self.cached_statistics = np.empty((*prefix, 2, observation_dimension), dtype=np.float32)
        self.cached_statistics[..., 0, :] = 0
        self.cached_statistics[..., 1, :] = 1

    def update(self, observation: np.ndarray) -> None:
        if observation.shape != self.mean.shape:
            raise ValueError(f"Expected observation shape {self.mean.shape}, got {observation.shape}")
        self.update_batch(observation[..., None, :])

    def update_batch(self, observations: np.ndarray, *, mask: NDArray[np.bool_] | None = None) -> None:
        """Merge (..., lanes, features) over lanes only. Resets can differ across seeds."""
        batch = np.asarray(observations, dtype=np.float64)
        if (
            batch.ndim != self.mean.ndim + 1
            or batch.shape[:-2] != self.count.shape
            or batch.shape[-1] != self.mean.shape[-1]
        ):
            raise ValueError(f"Unexpected observation batch shape {batch.shape} for mean {self.mean.shape}")
        if mask is not None:
            if mask.shape != batch.shape[:-1] or mask.dtype != np.bool_:
                raise ValueError("Expected one boolean observation mask per lane")
            if mask.ndim == 1:
                batch, mask = batch[mask], None
        if batch.shape[-2] == 0:
            return
        if mask is None or mask.all():
            batch_count = batch.shape[-2]
            batch_mean = batch.mean(axis=-2)
            batch_m2 = np.square(batch - batch_mean[..., None, :]).sum(axis=-2)
        else:
            # nonzero groups selected lanes by seed. Skip empty groups when finding each sum's start.
            seeds, lanes = np.nonzero(mask)
            if not seeds.size:
                return
            selected = batch[seeds, lanes]
            counts = np.bincount(seeds, minlength=len(batch))
            active = counts > 0
            starts = (counts.cumsum() - counts)[active]
            batch_count = counts[:, None]
            batch_mean = self.mean.copy()
            batch_mean[active] = np.add.reduceat(selected, starts, axis=0) / batch_count[active]
            batch_m2 = np.zeros_like(self.m2)
            deviations = selected - batch_mean[seeds]
            batch_m2[active] = np.add.reduceat(np.square(deviations), starts, axis=0)

        previous = self.count[..., None]
        total = previous + batch_count
        delta = batch_mean - self.mean
        denominator = np.maximum(total, 1)
        self.mean += delta * (batch_count / denominator)
        self.m2 += batch_m2 + np.square(delta) * (previous * batch_count / denominator)
        self.count[...] = total[..., 0]
        variance = np.divide(self.m2, total - 1, where=total > 1, out=np.ones_like(self.m2))
        updated = batch_count > 0
        np.copyto(self.cached_statistics[..., 0, :], self.mean, where=updated)
        np.copyto(self.cached_statistics[..., 1, :], 1.0 / np.sqrt(variance + self.eps), where=updated)

    def statistics(self) -> NDArray[np.float32]:
        return self.cached_statistics.copy()

    def state_dict(self, seed_index: int | None = None) -> ObsNormState:
        fields = {
            "count": self.count,
            "mean": self.mean,
            "m2": self.m2,
            "mean_f32": self.cached_statistics[..., 0, :],
            "inv_std_f32": self.cached_statistics[..., 1, :],
        }
        if seed_index is None:
            return {name: field.copy() for name, field in fields.items()}
        return {name: np.array(field[seed_index], copy=True) for name, field in fields.items()}

    def load_state_dict(self, state: ObsNormState) -> None:
        expected_state = self.state_dict()
        if state.keys() != expected_state.keys():
            raise ValueError(f"Expected observation normalization keys {sorted(expected_state)}")
        validated: ObsNormState = {}
        for name, expected in expected_state.items():
            values = np.asarray(state[name], dtype=expected.dtype)
            if values.shape != expected.shape or not np.isfinite(values).all():
                raise ValueError(f"obs_norm.{name} must be finite with shape {expected.shape}")
            validated[name] = values
        if np.any(validated["count"] < 0) or np.any(validated["m2"] < 0) or np.any(validated["inv_std_f32"] <= 0):
            raise ValueError("Invalid observation count, second moment or inverse standard deviation")
        self.count[...] = validated["count"]
        self.mean[:] = validated["mean"]
        self.m2[:] = validated["m2"]
        self.cached_statistics[:] = np.stack((validated["mean_f32"], validated["inv_std_f32"]), axis=-2)


def preprocess_observations[Tensor: (Array, np.ndarray)](
    observations: Tensor, stats: Tensor, clip: float | None
) -> Tensor:
    if clip is None:
        return observations
    return ((observations - stats[0]) * stats[1]).clip(-clip, clip)


class RunningReturnNorm:
    """Normalize rewards by the running population deviation of discounted returns."""

    def __init__(
        self, num_envs: int, gamma: float, *, seed_count: int | None = None, clip: float = 10.0, eps: float = 1e-8
    ) -> None:
        if num_envs < 1 or (seed_count is not None and seed_count < 1):
            raise ValueError("Environment and seed counts must be positive")
        self.gamma = gamma
        self.clip = clip
        self.eps = eps
        prefix = () if seed_count is None else (seed_count,)
        self.returns = np.zeros((*prefix, num_envs), dtype=np.float64)
        # All seeds advance the same number of lanes, even on an episode boundary.
        self.count = 1e-4
        self.mean = np.zeros((*prefix, 1), dtype=np.float64)
        self.m2 = np.full_like(self.mean, self.count)

    def normalize(self, rewards: np.ndarray, dones: NDArray[np.bool_]) -> NDArray[np.float32]:
        if rewards.shape != self.returns.shape or dones.shape != self.returns.shape or dones.dtype != np.bool_:
            raise ValueError(f"Expected rewards and boolean dones with shape {self.returns.shape}")
        self.returns *= self.gamma
        self.returns += rewards
        batch_count = self.returns.shape[-1]
        batch_mean = self.returns.mean(axis=-1, keepdims=True)
        total_count = self.count + batch_count
        delta = batch_mean - self.mean
        self.mean += delta * (batch_count / total_count)
        batch_m2 = np.square(self.returns - batch_mean).sum(axis=-1, keepdims=True)
        self.m2 += batch_m2 + delta**2 * self.count * batch_count / total_count
        self.count = total_count
        self.returns[dones] = 0.0
        return np.clip(rewards / np.sqrt(self.m2 / self.count + self.eps), -self.clip, self.clip).astype(np.float32)
