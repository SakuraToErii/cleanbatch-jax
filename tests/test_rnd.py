"""RND targets, expert supervision, transition alignment and frozen reward labels."""

import json
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from rl.config import ConfigError, load_config
from rl.data import file_hash, load_dataset, load_expert_transitions
from rl.rnd import (
    RNDState,
    RNDType,
    init_rnd,
    rnd_error,
    rnd_forward,
    rnd_targets,
    rnd_update,
)
from tools.relabel_reload import Args, relabel


@pytest.mark.parametrize("mode", ["standard", "bayesian"])
def test_frozen_targets_and_distillation(mode: RNDType) -> None:
    inputs = jnp.array([[1, 0], [0, 1], [-1, 0], [0, -1]], dtype=jnp.float32)
    initial = init_rnd(jax.random.key(42), 2, 32, 8, mode)
    targets = rnd_targets(initial.target, inputs)
    if mode == "bayesian":
        # Check the directional derivative independently with symmetric finite differences.
        direction = initial.target.tangent
        assert direction is not None
        assert not np.any(direction["l3.weight"]) and not np.any(direction["l3.bias"])

        def shifted(amount: float) -> jax.Array:
            perturbed = jax.tree.map(lambda p, v: p + amount * v, initial.predictor, direction)
            return rnd_forward(perturbed, inputs)

        estimate = (shifted(0.001) - shifted(-0.001)) / 0.002
        np.testing.assert_allclose(targets, estimate, rtol=2e-3, atol=5e-4)
    else:
        np.testing.assert_array_equal(targets, rnd_forward(initial.target.base, inputs))

    @jax.jit
    def fit(state: RNDState) -> RNDState:
        return jax.lax.fori_loop(0, 128, lambda _, model: rnd_update(model, inputs, 0.01)[0], state)

    updated = fit(initial)
    np.testing.assert_array_equal(rnd_targets(updated.target, inputs), targets)
    assert int(updated.step) == 128
    assert float(rnd_error(updated, inputs).mean()) < float(rnd_error(initial, inputs).mean()) * 0.1
    gradient = jax.grad(lambda x: rnd_error(updated, x).sum())(inputs)
    np.testing.assert_array_equal(gradient, 0)


@pytest.mark.parametrize("compact_api", [False, True])
def test_compact_transitions_and_successful_demonstrations(tmp_path: Path, compact_api: bool) -> None:
    path = tmp_path / "pool.npz"
    states = np.array([0, 1, 2, 9, 10, 11, 12], dtype=np.float32)[:, None]
    markers = (
        {"terminals": [0, 1, 1, 0, 0, 1, 1], "valids": [1, 1, 0, 1, 1, 1, 0]}
        if compact_api else {"terminals": [0, 0, 1, 0, 0, 0, 1]}
    )
    np.savez(path, observations=states, actions=states * 2, **markers)
    dataset = load_dataset(path)
    np.testing.assert_array_equal(dataset.observations[:, 0], [0, 1, 9, 10, 11])
    np.testing.assert_array_equal(dataset.next_observations[:, 0], [1, 2, 10, 11, 12])
    np.testing.assert_array_equal(dataset.actions[:, 0], [0, 2, 18, 20, 22])
    np.testing.assert_array_equal(dataset.episode_offsets, [0, 2, 5])
    assert dataset.rewards is None and dataset.terminated is None and dataset.truncated is None
    np.testing.assert_array_equal(load_expert_transitions(path), [[0, 1], [1, 2], [9, 10], [10, 11], [11, 12]])

    demos = tmp_path / "expert.npz"
    np.savez(demos, observations=states, **markers, success=[0, 1], split="train")
    np.testing.assert_array_equal(load_expert_transitions(demos), [[9, 10], [10, 11], [11, 12]])
    np.savez(demos, states=states, trajectory_offsets=[0, 3, 5, 7], success=[1, 0, 1], split="train")
    np.testing.assert_array_equal(load_expert_transitions(demos), [[0, 1], [1, 2], [11, 12]])


def test_paired_experts_require_valid_successful_transitions(tmp_path: Path) -> None:
    """A cross-episode pair marked invalid used to enter the expert fit."""
    path = tmp_path / "expert.npz"
    states = np.array([0, 1, 9, 10, 11])[:, None]
    pairs = {"observations": states[:-1], "next_observations": states[1:], "valids": [1, 0, 1, 1]}
    np.savez(path, **pairs, success=[1, 1, 0, 1])
    np.testing.assert_array_equal(load_expert_transitions(path), [[0, 1], [10, 11]])
    np.savez(path, **pairs, success=[0, 1, 0, 0])
    with pytest.raises(ValueError, match="successful"):
        load_expert_transitions(path)
    np.savez(path, **pairs)
    np.testing.assert_array_equal(load_expert_transitions(path), [[0, 1], [9, 10], [10, 11]])


def test_relabel_rejects_pool_as_expert_source(tmp_path: Path) -> None:
    """Two names for the same pool used to train the predictor on the entire pool."""
    pool = tmp_path / "pool.npz"
    demos = tmp_path / "demos.npz"
    output = tmp_path / "labels.npz"
    states = np.arange(3)[:, None]
    np.savez(pool, observations=states, actions=states, next_observations=states + 1)
    demos.hardlink_to(pool)
    with pytest.raises(ConfigError, match="expert_path"):
        relabel(Args(dataset_path=str(pool), expert_path=str(demos), output_path=str(output), device="cpu"))
    assert not output.exists()


def test_reject_bad_boundaries_and_held_out_demos(tmp_path: Path) -> None:
    path = tmp_path / "expert.npz"
    states = np.arange(4)[:, None]
    np.savez(path, states=states, trajectory_offsets=[0, 4], split="eval")
    with pytest.raises(ValueError, match="training split"):
        load_expert_transitions(path)
    np.savez(path, states=states, trajectory_offsets=[0, 4], success=[0])
    with pytest.raises(ValueError, match="successful"):
        load_expert_transitions(path)
    np.savez(path, states=states, trajectory_offsets=[0, 3, 2, 4])
    with pytest.raises(ValueError, match="Offsets"):
        load_expert_transitions(path)
    np.savez(path, observations=states, terminals=[0, 0, 0, 1], valids=[1, 0, 1, 0])
    with pytest.raises(ValueError, match="valids"):
        load_expert_transitions(path)
    np.savez(path, observations=states, terminals=[0, 1, 0, 1], success=[1])
    with pytest.raises(ValueError, match="success"):
        load_expert_transitions(path)
    np.savez(path, observations=states, next_observations=states + 1, actions=states,
             truncated=[0, 1, 0, 0], episode_offsets=[0, 4])
    with pytest.raises(ValueError, match="cross"):
        load_dataset(path)


@pytest.mark.parametrize("preset", ["reload", "reload_bayesian"])
def test_frozen_labels_ignore_source_rewards_and_bind_to_order(tmp_path: Path, preset: str) -> None:
    sources = np.array([[0, 0], [1, -1], [2, 2], [1, -1], [-1, 1]], dtype=np.float32)
    pool = tmp_path / "pool.npz"
    demos = tmp_path / "demos.npz"
    output = tmp_path / "scores.npz"
    transitions = {
        "observations": sources, "next_observations": sources + 1, "actions": sources[:, :1],
        "terminated": [0, 1, 0, 0, 0], "truncated": [0, 0, 0, 0, 1],
    }
    np.savez(pool, **transitions)
    np.savez(demos, observations=sources[:2], next_observations=sources[:2] + 1)
    config = load_config(Args, [f"configs/{preset}.toml"], {
        "dataset_path": str(pool), "expert_path": str(demos), "output_path": str(output),
        "device": "cpu", "chunk_size": 3, "rnd_hidden": 16, "rnd_embedding_dim": 4,
        "rnd_updates": 12, "rnd_batch_size": 4, "reward_alpha": 2.0, "reward_beta": 0.5,
    })
    with pytest.raises(ConfigError, match="output_path"):
        relabel(replace(config, output_path=str(demos)))
    original_hash = file_hash(pool)
    relabel(config)
    assert file_hash(pool) == original_hash
    with np.load(output, allow_pickle=False) as labels:
        assert labels["dataset_hash"] == original_hash and labels["expert_hash"] == file_hash(demos)
        assert labels["expert_transition_count"] == 2
        assert json.loads(labels["config_json"].item())["rnd_type"] == config.rnd_type
        errors = labels["prediction_error"]
        assert errors.shape == (5,) and np.all(errors >= 0)
        assert errors[1] == pytest.approx(errors[3])
        assert np.ptp(errors) > 0
    labeled = load_dataset(pool, reward_path=output)
    np.testing.assert_allclose(labeled.rewards, 2 * np.exp(-0.5 * errors), rtol=1e-5, atol=1e-7)
    np.testing.assert_array_equal(labeled.episode_offsets, [0, 2, 5])
    np.testing.assert_array_equal(labeled.terminated, transitions["terminated"])
    np.testing.assert_array_equal(labeled.truncated, transitions["truncated"])

    np.savez(pool, **transitions, rewards=np.arange(5) * 100)
    with pytest.raises(ValueError, match="different dataset"):
        load_dataset(pool, reward_path=output)
    # The same expert pairs stored as two OGBench episodes must produce identical scores.
    np.savez(demos, observations=[[0, 0], [1, 1], [1, -1], [2, 0]],
             actions=np.zeros((4, 1)), terminals=[0, 1, 0, 1])
    relabel(replace(config, chunk_size=5, reward_transform="negative"))
    np.testing.assert_allclose(load_dataset(pool, reward_path=output).rewards, -errors, rtol=1e-5, atol=1e-6)
    np.savez(pool, **{name: values[::-1] for name, values in transitions.items()})
    with pytest.raises(ValueError, match="transition order"):
        load_dataset(pool, reward_path=output)
