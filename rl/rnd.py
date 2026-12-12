"""Single-seed RND with fixed random or Bayesian tangent targets."""

import math
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax

from rl.config import ConfigError
from rl.jax_utils import (
    AdamMoments,
    Weights,
    adam_step,
    init_adam,
    init_mlp_params,
    matmul,
)

RNDType = Literal["standard", "bayesian"]
BIAS_SCALE = 0.1


class RNDTarget(NamedTuple):
    base: Weights
    tangent: Weights | None


class RNDState(NamedTuple):
    target: RNDTarget
    predictor: Weights
    moments: AdamMoments[Weights]
    step: Array


def validate_rnd(rnd_type: RNDType, hidden: int, embedding_dim: int, learning_rate: float, batch_size: int) -> None:
    if rnd_type not in ("standard", "bayesian"):
        raise ConfigError(f"Unknown rnd_type {rnd_type!r}")
    if min(hidden, embedding_dim, batch_size) < 1:
        raise ConfigError("rnd_hidden, rnd_embedding_dim and rnd_batch_size must be positive")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ConfigError("rnd_lr must be finite and positive")


def init_rnd(random_key: Array, input_dim: int, hidden: int, embedding_dim: int, rnd_type: RNDType) -> RNDState:
    """Use the same predictor initialization for both choices of target."""
    def normal_layer(key: Array, input_width: int, output_width: int) -> tuple[Array, Array]:
        weight_key, bias_key = jax.random.split(key)
        return (
            jax.random.normal(weight_key, (input_width, output_width), dtype=jnp.float32),
            jax.random.normal(bias_key, (output_width,), dtype=jnp.float32),
        )

    widths = (input_dim, hidden, hidden, embedding_dim)
    predictor_key, target_key = jax.random.split(random_key)
    predictor = init_mlp_params(predictor_key, widths, normal_layer)
    random_weights = init_mlp_params(target_key, widths, normal_layer)
    if rnd_type == "standard":
        target = RNDTarget(random_weights, None)
    elif rnd_type == "bayesian":
        # The initial predictor supplies the last-layer kernel (Zanger et al., Prop. 4.1).
        for name in ("l3.weight", "l3.bias"):
            random_weights[name] = jnp.zeros_like(random_weights[name])
        target = RNDTarget(jax.tree.map(jnp.copy, predictor), random_weights)
    else:
        raise ConfigError(f"Unknown rnd_type {rnd_type!r}")
    return RNDState(target, predictor, init_adam(predictor), jnp.int32(0))


def rnd_forward(weights: Weights, features: Array) -> Array:
    """Keep fan-in scaling inside the function differentiated by the JVP."""
    for layer in ("l1", "l2", "l3"):
        kernel = weights[f"{layer}.weight"]
        gain = math.sqrt((1.0 if layer == "l3" else 2.0) / kernel.shape[0])
        features = matmul(features, kernel * gain) + BIAS_SCALE * weights[f"{layer}.bias"]
        if layer != "l3":
            features = jax.nn.gelu(features)
    return features


def rnd_targets(target: RNDTarget, features: Array) -> Array:
    """Evaluate the frozen target at initialization, even after predictor updates."""
    if target.tangent is None:
        values = rnd_forward(target.base, features)
    else:
        _, values = jax.jvp(lambda weights: rnd_forward(weights, features), (target.base,), (target.tangent,))
    return lax.stop_gradient(values)


def prediction_error(predictor: Weights, features: Array, targets: Array) -> Array:
    return jnp.mean(jnp.square(rnd_forward(predictor, features) - targets), axis=-1)


def rnd_error(state: RNDState, features: Array) -> Array:
    """Return one nonnegative score per input row, detached from policy gradients."""
    return lax.stop_gradient(prediction_error(state.predictor, features, rnd_targets(state.target, features)))


def rnd_update(
    state: RNDState, features: Array, learning_rate: float, *, targets: Array | None = None,
) -> tuple[RNDState, Array]:
    """Train only the predictor. Offline callers can reuse fixed expert targets."""
    if targets is None:
        targets = rnd_targets(state.target, features)

    def loss(predictor: Weights) -> Array:
        return prediction_error(predictor, features, targets).mean()

    prediction_loss, gradients = jax.value_and_grad(loss)(state.predictor)
    step = state.step + 1
    predictor, moments = adam_step(state.predictor, state.moments, gradients, learning_rate, step)
    return RNDState(state.target, predictor, moments, step), prediction_loss


def familiarity_reward(error: Array, alpha: float, beta: float) -> Array:
    """ReLOAD's exponential transform of per-transition prediction errors."""
    return alpha * jnp.exp(-beta * error)
