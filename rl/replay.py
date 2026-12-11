"""Device-resident replay ring, with one independent state per training seed."""

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, Device, lax


class ReplayState(NamedTuple):
    obs: Array
    actions: Array
    rewards: Array
    not_done: Array
    next_obs: Array
    size: Array
    pos: Array


class ReplayBatch(NamedTuple):
    obs: Array
    actions: Array
    rewards: Array
    not_done: Array
    next_obs: Array


def init_replay(capacity: int, obs_dim: int, act_dim: int, device: Device) -> ReplayState:
    if min(capacity, obs_dim, act_dim) < 1:
        raise ValueError("Replay capacity and dimensions must be positive")
    return ReplayState(
        jnp.zeros((capacity, obs_dim), jnp.float32, device=device),
        jnp.zeros((capacity, act_dim), jnp.float32, device=device),
        jnp.zeros(capacity, jnp.float32, device=device),
        jnp.zeros(capacity, jnp.float32, device=device),
        jnp.zeros((capacity, obs_dim), jnp.float32, device=device),
        jnp.zeros((), jnp.int32, device=device),
        jnp.zeros((), jnp.int32, device=device),
    )


def write_batch(
    buf: ReplayState, obs: Array, actions: Array, rewards: Array, not_done: Array, next_obs: Array
) -> ReplayState:
    capacity = buf.obs.shape[0]
    batch_size = obs.shape[0]
    if batch_size < 1:
        raise ValueError("Replay writes require at least one transition")
    batch = ReplayBatch(obs, actions, rewards, not_done, next_obs)
    fields = buf[:5]
    if batch_size == 1:
        written = [
            lax.dynamic_update_slice_in_dim(field, values, buf.pos, axis=0)
            for field, values in zip(fields, batch, strict=True)
        ]
    else:
        retained_size = min(batch_size, capacity)
        first_offset = batch_size - retained_size
        slots = (buf.pos + first_offset + jnp.arange(retained_size, dtype=jnp.int32)) % capacity
        written = [
            field.at[slots].set(values[first_offset:], unique_indices=True)
            for field, values in zip(fields, batch, strict=True)
        ]
    return ReplayState(
        *written, jnp.minimum(buf.size + batch_size, capacity), (buf.pos + batch_size) % capacity
    )


def sample_batch(buf: ReplayState, key: Array, batch_size: int) -> ReplayBatch:
    indices = jax.random.randint(key, (batch_size,), 0, buf.size)
    return ReplayBatch(*(field[indices] for field in buf[:5]))
