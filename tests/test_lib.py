"""Check the shared APIs against environment, file format and numerical contracts."""

import json
import os
import runpy
import shlex
import shutil
import tomllib
import warnings
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, closing
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import jax
import jax.numpy as jnp
import mjbatch._bindings
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

import cleanbatch
from rl import envs
from rl import eval as eval_module
from rl.checkpoint import load_checkpoint, save_checkpoint
from rl.config import (
    ConfigError,
    load_config,
    load_toml_file,
    parse_cli,
    parse_seed_spec,
    to_toml,
)
from rl.envs import (
    ActionBounds,
    GymnasiumBackend,
    make_vector_env,
    register_backend,
    resolve_env_threads,
)
from rl.eval import AsyncEvaluator, EvaluationResult, evaluate_batch
from rl.jax_utils import PRNG_IMPL, RunningReturnNorm, WelfordNorm
from rl.logging import (
    EventWriter,
    RunLogger,
    TrainingTimer,
    create_run_loggers,
    write_exp_seeds_manifest,
)
from rl.replay import init_replay, sample_batch, write_batch


@dataclass
class ExampleConfig:
    total_steps: int = 4
    reward_scale: float = 1.0
    mode: Literal["fast", "reference"] = "reference"
    normalize: bool = False
    label: str = "default"
    horizon: int | None = None


@dataclass
class SeededConfig:
    seed: int = 0


def test_config_inheritance_cli_and_round_trip(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    first_base = tmp_path / "first.toml"
    second_base = tmp_path / "second.toml"
    derived = tmp_path / "derived.toml"
    overlay = tmp_path / "overlay.toml"
    first_base.write_text('total_steps = 8\nnormalize = true\nlabel = "base 一"\n')
    second_base.write_text('total_steps = 12\nmode = "fast"\nhorizon = 7\n')
    derived.write_text('base = ["first.toml", "second.toml"]\nreward_scale = 0.5\n')
    overlay.write_text('mode = "reference"\n')
    config = parse_cli(
        ExampleConfig,
        ["--config", str(derived), "--overlay", str(overlay), "--total-steps", "27", "--reward_scale=2e-1",
         "--horizon", "none"],
    )
    assert config == ExampleConfig(27, 0.2, "reference", True, "base 一")
    encoded = to_toml(config)
    assert tomllib.loads(encoded) == {
        "total_steps": 27, "reward_scale": 0.2, "mode": "reference", "normalize": True, "label": "base 一"
    }
    overlay.write_text(encoded)
    assert load_config(ExampleConfig, (overlay,)) == config
    with pytest.raises(SystemExit) as exit_info:
        parse_cli(ExampleConfig, ["--config", str(overlay), "--print-config"])
    assert exit_info.value.code == 0
    assert capsys.readouterr().out == encoded

    with pytest.raises(ConfigError, match="did you mean 'total_steps'"):
        load_config(ExampleConfig, overrides={"total_step": 2})
    assert load_config(ExampleConfig, overrides={"total_steps": "1e6"}).total_steps == 1_000_000
    for overrides in ({"mode": "turbo"}, {"total_steps": True}, {"total_steps": "1.5"}, {"normalize": "maybe"}, {"reward_scale": "inf"}):
        with pytest.raises(ConfigError):
            load_config(ExampleConfig, overrides=overrides)
    first_base.write_text('base = "derived.toml"\n')
    with pytest.raises(ConfigError, match="inheritance cycle"):
        load_toml_file(derived)


@pytest.mark.parametrize(("spec", "expected"), [
    ("7", (7,)), ("0-4", (0, 1, 2, 3, 4)), ("1,3,5-7", (1, 3, 5, 6, 7)), ("2,1-3", (2, 1, 3)),
])
def test_parse_seed_spec(spec: str, expected: tuple[int, ...]) -> None:
    assert parse_seed_spec(spec) == expected


@pytest.mark.parametrize("spec", ["", "1,,2", "4-2", "-1", "4294967296"])
def test_reject_invalid_seed_spec(spec: str) -> None:
    with pytest.raises(ConfigError):
        parse_seed_spec(spec)


def test_extension_warning_only_checks_vendored_sources(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An installed package used to mistake the working directory's csrc for mjbatch."""
    monkeypatch.chdir(tmp_path)
    package = tmp_path / "installed" / "cleanbatch"
    package.mkdir(parents=True)
    entry = str(shutil.copy(cleanbatch.__file__, package))
    source = tmp_path / "csrc" / "batch.h"
    source.parent.mkdir()
    source.touch()
    newer = Path(mjbatch._bindings.__file__).stat().st_mtime + 60
    os.utime(source, (newer, newer))
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        runpy.run_path(entry)

    vendored = package.parent / "vendor" / "mjbatch" / "src" / "mjbatch" / "csrc"
    vendored.mkdir(parents=True)
    source.rename(vendored / source.name)
    with pytest.warns(RuntimeWarning, match="batch.h"):
        runpy.run_path(entry)


def test_set_const_recomputes_subtree_mass_without_resetting_simulations() -> None:
    with closing(cleanbatch.make("Humanoid-v4", num_envs=3, num_threads=2, seed=7)) as env:
        torso = env.model.body("torso").id
        mass = env.expand_field("body_mass")[:, torso]
        subtree = env.expand_field("body_subtreemass")[:, torso]
        initial = subtree.copy()
        qpos, qvel = env.qpos.copy(), env.qvel.copy()

        mass += 1.0
        env.set_const()
        np.testing.assert_allclose(subtree, initial + 1.0)

        mass += 1.0
        env.set_const(np.arange(env.num_envs, dtype=np.int32)[::2])
        np.testing.assert_allclose(subtree, initial + [2.0, 1.0, 2.0])

        mass[0] += 1.0
        env.set_const(np.array([False, True, False]))
        np.testing.assert_allclose(subtree, initial + 2.0)
        np.testing.assert_array_equal(env.qpos, qpos)
        np.testing.assert_array_equal(env.qvel, qvel)


@pytest.mark.parametrize("backend", ["cleanbatch", "gym"])
def test_reset_sims_advances_training_rngs_and_replays_evaluation_seeds(backend: str) -> None:
    with closing(make_vector_env("HalfCheetah-v4", backend=backend, num_envs=3, num_threads=1)) as env:
        ids = np.array([0, 2], dtype=np.intp)
        seeds = [11, 23]
        rngs = [np.random.default_rng(seed) for seed in seeds]
        first = env.reset_sims(ids, rngs)
        np.testing.assert_array_equal(env.reset_sims(ids, seeds=seeds), first)
        second = env.reset_sims(ids, rngs)
        assert np.all(np.any(second != first, axis=1))
        np.testing.assert_array_equal(env.reset_sims(ids, seeds=seeds), first)


@pytest.mark.parametrize("backend", ["cleanbatch", "gym"])
def test_reset_sims_rejects_missing_ambiguous_or_misaligned_sources(backend: str) -> None:
    with closing(make_vector_env("HalfCheetah-v4", backend=backend, num_envs=2, num_threads=1)) as env:
        ids = np.arange(2, dtype=np.intp)
        rngs = envs.lane_reset_generators(7, 2)
        with pytest.raises(ValueError):
            env.reset_sims(ids)
        with pytest.raises(ValueError):
            env.reset_sims(ids, rngs, seeds=[11, 23])
        with pytest.raises(ValueError):
            env.reset_sims(ids, rngs[:1])
        with pytest.raises(ValueError):
            env.reset_sims(ids, seeds=[11])


@pytest.mark.parametrize("env_id", ["HalfCheetah-v4", "Hopper-v4", "Humanoid-v4"])
def test_cleanbatch_matches_gymnasium(env_id: str) -> None:
    with (
        closing(make_vector_env(env_id, num_envs=3, num_threads=2, max_episode_steps=7)) as batch,
        closing(make_vector_env(env_id, num_envs=3, backend="gym", max_episode_steps=7)) as gym,
    ):
        ids = np.arange(3, dtype=np.intp)
        reset_seeds = [10, 17, 33]
        np.testing.assert_allclose(
            batch.reset_sims(ids, seeds=reset_seeds),
            gym.reset_sims(ids, seeds=reset_seeds), rtol=0, atol=1e-11,
        )
        generator = np.random.default_rng(101)
        for step in range(17):
            active_ids = ids[::2] if step % 3 == 0 else ids
            actions = generator.uniform(batch.action_low, batch.action_high, (len(active_ids), batch.action_dim))
            if step % 2:
                actions = actions.astype(np.float32)
            batch_step = batch.step_subset(active_ids, actions)
            gym_step = gym.step_subset(active_ids, actions)
            for actual, expected in zip(batch_step[:4], gym_step[:4], strict=True):
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-11)
            done_ids = active_ids[batch_step[2] | batch_step[3]]
            if done_ids.size:
                reset_seeds = generator.integers(1000, size=len(done_ids)).tolist()
                np.testing.assert_allclose(
                    batch.reset_sims(done_ids, seeds=reset_seeds),
                    gym.reset_sims(done_ids, seeds=reset_seeds),
                    rtol=0, atol=1e-11,
                )


def test_gym_fallback_custom_backend_and_action_bounds(monkeypatch: pytest.MonkeyPatch, asymmetric_env: str) -> None:
    with closing(make_vector_env("Pendulum-v1", num_envs=2)) as pendulum:
        assert isinstance(pendulum, GymnasiumBackend)
        ids = np.array([1], dtype=np.intp)
        assert pendulum.reset_sims(ids, envs.lane_reset_generators(0, 1)).shape == (1, 3)
        assert pendulum.step_subset(ids, np.zeros((1, 1), dtype=np.float32))[0].shape == (1, 3)

    monkeypatch.setattr(envs, "BACKENDS", envs.BACKENDS.copy())
    register_backend("custom", GymnasiumBackend)
    device = jax.devices("cpu")[0]
    with closing(make_vector_env(asymmetric_env, num_envs=2, backend="custom", max_episode_steps=8)) as backend:
        assert backend.obs_dim == 2
        assert backend.action_dim == 4
        assert backend.max_episode_steps == 8
        bounds = ActionBounds.from_backend(backend, device)

        @jax.jit
        def transform(unit_actions: jax.Array) -> tuple[jax.Array, jax.Array, jax.Array]:
            actions = bounds.denormalize(unit_actions)
            return actions, bounds.normalize(actions), bounds.clip(actions + 10.0)

        unit_actions = np.array([[-1, 1, 0.5, -0.5], [0, -1, 1, -1]], dtype=np.float32)
        actions, recovered, clipped = transform(unit_actions)
        np.testing.assert_allclose(actions[0], [-1.7, 1.3, 4.475, -2.55], rtol=0, atol=5e-7)
        np.testing.assert_allclose(recovered, unit_actions, rtol=0, atol=3e-7)
        np.testing.assert_array_equal(clipped, np.tile(backend.action_high.astype(np.float32), (2, 1)))
        monkeypatch.setattr(backend, "action_low", np.full((4,), 100_000_000.0))
        monkeypatch.setattr(backend, "action_high", np.full((4,), 100_000_001.0))
        with pytest.raises(ValueError, match="resolvable in FP32"):
            ActionBounds.from_backend(backend, device)


def test_evaluation_seed_order_survives_wave_and_lane_compaction(asymmetric_env: str) -> None:
    def policy(observations: np.ndarray) -> np.ndarray:
        return np.broadcast_to(np.array([-1, 0.9, 4, 0], dtype=np.float32), (*observations.shape[:-1], 4))

    with (
        closing(make_vector_env(asymmetric_env, num_envs=2)) as one_lane_per_seed,
        closing(make_vector_env(asymmetric_env, num_envs=6)) as three_lanes_per_seed,
    ):
        serial = evaluate_batch(one_lane_per_seed, policy, num_seeds=2, seed=12, episodes=7)
        compacted = evaluate_batch(three_lanes_per_seed, policy, num_seeds=2, seed=12, episodes=7)
    assert compacted == serial
    assert compacted[0] == compacted[1]
    assert len(set(compacted[0].returns)) > 1


def test_validation_and_test_use_separate_fixed_policy_shapes(asymmetric_env: str) -> None:
    shapes: set[tuple[int, ...]] = set()

    def policy(observations: np.ndarray) -> np.ndarray:
        shapes.add(observations.shape)
        return np.broadcast_to(np.array([-1, 0.9, 4, 0], dtype=np.float32), (*observations.shape[:-1], 4))

    with AsyncEvaluator(
        asymmetric_env, backend="gym", num_seeds=2, eval_seed=12, test_seed=12,
        eval_episodes=2, test_episodes=5, max_episode_steps=None, num_threads=1, asynchronous=True,
    ) as evaluator:
        evaluator.validate(10, policy)
        _, validation = evaluator.collect(wait=True)
        assert shapes == {(2, 2, 2)}
        shapes.clear()
        final, _ = evaluator.finish(policy)
        assert shapes == {(2, 5, 2)}
    for small, large in zip(validation, final, strict=True):
        assert small.returns == large.returns[:2]


@pytest.mark.parametrize("reward", [np.nan, np.inf, np.finfo(np.float64).max])
def test_evaluation_rejects_nonfinite_returns_before_selection(
    monkeypatch: pytest.MonkeyPatch, reward: float,
) -> None:
    """A nonfinite first validation used to stay best until JSON serialization failed."""
    with closing(make_vector_env("Pendulum-v1", num_envs=4, max_episode_steps=3)) as env:
        step = env.step_subset

        def inject(ids: np.ndarray, actions: np.ndarray) -> envs.StepBatch:
            result = step(ids, actions)
            result[1][3] = reward
            return result

        monkeypatch.setattr(env, "step_subset", inject)
        expected_step = 2 if np.isfinite(reward) else 1
        with pytest.raises(FloatingPointError, match=rf"seed=12.*policy_index=1.*episode=2.*step={expected_step}"):
            evaluate_batch(env, lambda obs: np.zeros((*obs.shape[:-1], 1)), num_seeds=2, seed=12, episodes=2)


@pytest.mark.parametrize("asynchronous", [False, True])
def test_evaluation_wait_covers_submission_and_collection_per_validation(
    monkeypatch: pytest.MonkeyPatch, asynchronous: bool,
) -> None:
    # Give submission and collection distinct durations, then run a fresh validation.
    clock = iter([0.0, 2.0, 10.0, 13.0, 20.0, 21.0, 22.0, 22.0])
    monkeypatch.setattr(eval_module, "perf_counter", clock.__next__)
    with AsyncEvaluator(
        "Pendulum-v1", backend="gym", num_seeds=1, eval_seed=0, test_seed=1, eval_episodes=1,
        test_episodes=1, max_episode_steps=1, num_threads=1, asynchronous=asynchronous,
    ) as evaluator:
        for step, expected in ((1, 5.0), (2, 1.0)):
            evaluator.validate(step, lambda obs: np.zeros((*obs.shape[:-1], 1)))
            assert evaluator.collect(wait=True)[0] == step
            assert evaluator.wait_seconds == expected


def test_failed_async_validation_allows_the_next_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    def policy(observations: np.ndarray) -> np.ndarray:
        return np.zeros((*observations.shape[:-1], 1))

    with AsyncEvaluator(
        "Pendulum-v1", backend="gym", num_seeds=1, eval_seed=0, test_seed=1, eval_episodes=2,
        test_episodes=1, max_episode_steps=1, num_threads=1, asynchronous=True,
    ) as evaluator:
        step = evaluator.backend.step_subset

        def huge_rewards(ids: np.ndarray, actions: np.ndarray) -> envs.StepBatch:
            result = step(ids, actions)
            result[1][:] = np.finfo(np.float64).max
            return result

        with monkeypatch.context() as patcher:
            patcher.setattr(evaluator.backend, "step_subset", huge_rewards)
            evaluator.validate(1, policy)
            with pytest.raises(FloatingPointError, match="statistics"):
                evaluator.collect(wait=True)
        evaluator.validate(2, policy)
        step_number, results = evaluator.collect(wait=True)
        assert step_number == 2 and np.isfinite(results[0].mean)


def test_replay_ring_wrap_and_sample() -> None:
    device = jax.devices("cpu")[0]

    @jax.jit
    def exercise() -> tuple[jax.Array, ...]:
        initial = init_replay(5, 1, 1, device)
        small_batch = jnp.arange(3, dtype=jnp.float32)
        first = write_batch(
            initial, small_batch[:, None], (small_batch + 1)[:, None], small_batch + 2,
            jnp.ones_like(small_batch), (small_batch + 3)[:, None],
        )
        samples = sample_batch(first, jax.random.key(1, impl=PRNG_IMPL), 32)
        large_batch = jnp.arange(3, 11, dtype=jnp.float32)
        wrapped = write_batch(
            first, large_batch[:, None], (large_batch + 1)[:, None], large_batch + 2,
            jnp.zeros_like(large_batch), (large_batch + 3)[:, None],
        )
        final = write_batch(
            wrapped, jnp.array([[11.0]]), jnp.array([[12.0]]), jnp.array([13.0]),
            jnp.array([1.0]), jnp.array([[14.0]]),
        )
        return final.obs, final.actions, final.rewards, final.not_done, final.next_obs, final.pos, final.size, samples.obs

    observations, actions, rewards, not_done, next_observations, position, size, samples = exercise()
    np.testing.assert_array_equal(observations[:, 0], [10, 11, 7, 8, 9])
    np.testing.assert_array_equal(actions[:, 0], [11, 12, 8, 9, 10])
    np.testing.assert_array_equal(rewards, [12, 13, 9, 10, 11])
    np.testing.assert_array_equal(not_done, [0, 1, 0, 0, 0])
    np.testing.assert_array_equal(next_observations[:, 0], [13, 14, 10, 11, 12])
    assert (int(position), int(size)) == (2, 5)
    assert set(np.asarray(samples).ravel()) == {0, 1, 2}


def test_normalization_fp64_merge_and_state_validation() -> None:
    normalizer = WelfordNorm(1)
    observations = 1e9 + np.array([[1.0], [2.0], [3.0], [4.0], [5.0]])
    normalizer.update_batch(observations[:2])
    normalizer.update_batch(observations[2:])
    assert normalizer.mean[0] == 1_000_000_003
    assert normalizer.statistics()[1, 0] == pytest.approx(0.632455532, abs=1e-7)
    restored = WelfordNorm(1)
    state = normalizer.state_dict()
    restored.load_state_dict(state)
    np.testing.assert_array_equal(restored.statistics(), normalizer.statistics())
    with pytest.raises(ValueError, match="finite with shape"):
        restored.load_state_dict(state | {"mean": np.array([np.inf])})
    with pytest.raises(ValueError, match="finite with shape"):
        restored.load_state_dict(state | {"mean": np.zeros(2)})
    np.testing.assert_array_equal(restored.statistics(), normalizer.statistics())

    rewards = RunningReturnNorm(2, gamma=0.5)
    rewards.normalize(np.array([2.0, 4.0]), np.array([True, False]))
    rewards.normalize(np.array([1.0, 2.0]), np.array([False, False]))
    np.testing.assert_array_equal(rewards.returns, [1.0, 4.0])


def test_batched_normalization_isolates_seeds_and_sparse_resets() -> None:
    observations = np.arange(18, dtype=np.float64).reshape(3, 3, 2) + 1e6
    done = np.array([[True, False, True], [False, False, False], [False, True, False]])
    resets = observations + 50.0
    obs_norm = WelfordNorm(2, seed_count=3)
    obs_norm.update_batch(observations)
    obs_norm.update_batch(resets, mask=done)
    reward_norm = RunningReturnNorm(3, gamma=0.5, seed_count=3)
    rewards = observations[..., 0] - 1e6
    reward_norm.normalize(rewards, done)
    normalized = reward_norm.normalize(rewards + 1, ~done)
    for index, mask in enumerate(done):
        samples = np.concatenate((observations[index], resets[index, mask]))
        snapshot = obs_norm.state_dict(index)
        assert snapshot["count"] == len(samples)
        restored = WelfordNorm(2)
        restored.load_state_dict(snapshot)
        np.testing.assert_array_equal(restored.statistics(), obs_norm.statistics()[index])
        np.testing.assert_allclose(restored.mean, samples.mean(axis=0), rtol=0, atol=1e-9)
        np.testing.assert_allclose(restored.statistics()[1], 1 / samples.std(axis=0, ddof=1), rtol=1e-6)
        serial = RunningReturnNorm(3, gamma=0.5)
        serial.normalize(rewards[index], mask)
        np.testing.assert_array_equal(normalized[index], serial.normalize(rewards[index] + 1, ~mask))


def test_masked_seed_without_observations_keeps_identity_transform() -> None:
    """An empty reset mask changed the initial scale for a seed with no samples."""
    normalizer = WelfordNorm(1, seed_count=2, eps=0.01)
    normalizer.update_batch(np.ones((2, 2, 1)), mask=np.array([[True, True], [False, False]]))
    np.testing.assert_array_equal(normalizer.statistics()[1], [[0.0], [1.0]])
    assert normalizer.state_dict(0)["count"] == 2


@pytest.mark.parametrize("batched", [False, True])
def test_masked_observations_are_excluded_before_squaring(batched: bool) -> None:
    """Squaring excluded observations used to overflow during sparse resets."""
    normalizer = WelfordNorm(1, seed_count=1 if batched else None)
    observations = np.array([[1.0], [1e200], [3.0]])
    mask = np.array([True, False, True])
    if batched:
        observations, mask = observations[None], mask[None]
    with np.errstate(over="raise"):
        normalizer.update_batch(observations, mask=mask)
    np.testing.assert_array_equal(normalizer.mean, 2.0)
    np.testing.assert_array_equal(normalizer.m2, 2.0)


def test_invalid_return_shapes_leave_all_seeds_untouched() -> None:
    """One-dimensional inputs could broadcast rewards or clear whole seeds."""
    normalizer = RunningReturnNorm(2, gamma=0.5, seed_count=2)
    rewards = np.array([[1.0, 2.0], [3.0, 4.0]])
    dones = np.array([[True, False], [False, True]])
    for bad_rewards, bad_dones in ((rewards[0], dones), (rewards, dones[0]), (rewards, dones.astype(int))):
        with pytest.raises(ValueError):
            normalizer.normalize(bad_rewards, bad_dones)
    reference = RunningReturnNorm(2, gamma=0.5, seed_count=2)
    np.testing.assert_array_equal(normalizer.normalize(rewards, dones), reference.normalize(rewards, dones))


def test_atomic_checkpoint_load_and_failure_paths(tmp_path: Path) -> None:
    path = tmp_path / "actor.npz"
    weights = {"weight": np.arange(6, dtype=np.float32).reshape(2, 3)}
    obs_norm = WelfordNorm(2).state_dict()
    save_checkpoint(path, {"seed": 3}, weights, obs_norm_state=obs_norm)
    device = jax.devices("cpu")[0]
    loaded = load_checkpoint(path, device, expected_actor={"weight": (2, 3)})
    np.testing.assert_array_equal(loaded.actor["weight"], weights["weight"])
    np.testing.assert_array_equal(loaded.obs_norm["mean"], obs_norm["mean"])
    assert loaded.config == {"seed": 3}
    original = path.read_bytes()
    with pytest.raises(ValueError, match="pickle"):
        save_checkpoint(path, {"seed": 4}, {"weight": np.asarray(["bad"], dtype=object)})
    assert path.read_bytes() == original
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(ValueError, match="has shape"):
        load_checkpoint(path, device, expected_actor={"weight": (3, 2)})
    with pytest.raises(ValueError, match="keys differ"):
        load_checkpoint(path, device, expected_actor={"wrong": (2, 3)})
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="Invalid checkpoint"):
        load_checkpoint(path, device)


def test_tensorboard_logger_and_packed_seed_manifest(tmp_path: Path) -> None:
    standalone = tmp_path / "standalone"
    with closing(EventWriter(standalone)) as writer:
        writer.add_scalar("test/scalar", 0.125, 8)
        writer.add_text("test/text", "hello")
    events = EventAccumulator(str(standalone)).Reload()
    assert events.Scalars("test/scalar")[0].value == 0.125
    assert events.Tensors("test/text")[0].tensor_proto.string_val == [b"hello"]

    actor = {"weight": np.ones((1, 1), dtype=np.float32)}
    result = EvaluationResult(4.5, 0.5, (4.0, 5.0))
    with (
        RunLogger(ExampleConfig(), seed=0, run_name="example", output_dir=tmp_path) as first,
        RunLogger(ExampleConfig(), seed=4, run_name="example", output_dir=tmp_path) as second,
    ):
        first.validation(10, result, actor)
        first.finish(result, result, actor)
        write_exp_seeds_manifest(tmp_path, [first, second])
    assert json.loads((tmp_path / "exp_seeds.json").read_text()) == {
        "schema": 1, "seeds": [{"seed": 0, "dir": first.directory.name}, {"seed": 4, "dir": second.directory.name}]
    }
    assert EventAccumulator(str(first.directory)).Reload().Scalars("eval/return_mean")[0].value == 4.5
    assert next(first.directory.glob("events.out.tfevents.*")).is_file()


@pytest.mark.parametrize("profile", [False, True])
def test_steady_throughput_excludes_warmup_and_trainer_compilation(tmp_path: Path, profile: bool) -> None:
    record = jax.monitoring.record_event_duration_secs
    event = "/jax/core/compile/backend_compile_duration"
    with (
        RunLogger(ExampleConfig(), seed=0, run_name="timing", output_dir=tmp_path) as logger,
        TrainingTimer([logger], profile=profile, steady_interval=2) as timer,
        ThreadPoolExecutor(max_workers=1) as worker,
        patch.object(jax, "block_until_ready", wraps=jax.block_until_ready) as synchronize,
    ):
        record(event, 0.25)
        timer.start(())
        timer.report(1, learning=False)
        timer.report(2, learning=True)
        record(event, 0.5)
        timer.report(3, learning=True)
        worker.submit(record, event, 1.0).result()
        timer.begin()
        timer.lap("update", ())
        timer.report(4, learning=True)
        timer.report_eval(4, 0.125)
        timer.report(5, learning=True)
        timer.report(6, learning=True)
    events = EventAccumulator(str(logger.directory)).Reload()
    if profile:
        assert [e.value for e in events.Scalars("perf/setup_compile_ms")] == [250]
        assert [(e.step, e.value) for e in events.Scalars("perf/eval_wait_ms")] == [(4, 125)]
        assert [e.value for e in events.Scalars("perf/compile_ms")] == [0, 0, 500, 0, 0, 0]
    else:
        synchronize.assert_not_called()
        assert not any(tag.endswith("_ms") for tag in events.Tags()["scalars"])
    assert [e.step for e in events.Scalars("perf/steady_steps_per_second")] == [5]


def test_exp_config_schema() -> None:
    root = Path(__file__).resolve().parents[1]
    cluster = tomllib.loads((root / "exp.toml").read_text())
    command = shlex.split(cluster["run"]["train"])
    assert cluster["project"] == {"name": "cleanbatch-jax", "template": "uv"}
    assert cluster["run"]["outputs"] == "runs"
    assert cluster["run"]["progress"] == {"arg": "--total-timesteps", "metric": "eval/return_mean"}
    assert command[-2:] == ["--seed", "{seed}"]
    assert (root / command[3]).is_file() and (root / command[5]).is_file()
    assert cluster["resources"] == {"cpu": 4, "memory": "8Gi", "gpu": "slice"}
    assert set(cluster["report"]["tags"]) == {"eval/return_mean", "train/episodic_return", "perf/steps_per_second"}
    assert {"vendor/mjbatch/build", ".pytest_cache", "runs"} <= set(cluster["snapshot"]["exclude"])


def test_resolve_env_threads_supports_python_312_without_process_cpu_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(os, "process_cpu_count", raising=False)
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    if hasattr(os, "sched_getaffinity"):
        monkeypatch.setattr(os, "sched_getaffinity", lambda _pid: {0, 1, 2, 3})
    else:
        monkeypatch.setattr(os, "cpu_count", lambda: 4)
    assert resolve_env_threads(0, async_eval=True) == 3
    assert resolve_env_threads(0, async_eval=False) == 4
    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    assert resolve_env_threads(0, async_eval=True) == 1


def test_two_multiseed_groups_sharing_output_dir_keep_distinct_manifests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for variable in ("EXP_SEEDS", "EXP_RUN_DIR", "EXP_OUTPUTS"):
        monkeypatch.delenv(variable, raising=False)
    with ExitStack() as resources:
        first_group = create_run_loggers(resources, SeededConfig(), (0, 1), run_name="ppo", output_dir=tmp_path)
        second_group = create_run_loggers(resources, SeededConfig(), (2, 3), run_name="td3", output_dir=tmp_path)
    first_dir = first_group[0].directory.parent
    second_dir = second_group[0].directory.parent
    assert first_dir != second_dir
    assert first_dir.parent == tmp_path and second_dir.parent == tmp_path
    assert not (tmp_path / "exp_seeds.json").exists()
    assert tomllib.loads((first_group[1].directory / "config.toml").read_text()) == {"seed": 1}
    assert json.loads((first_dir / "exp_seeds.json").read_text()) == {
        "schema": 1, "seeds": [{"seed": 0, "dir": "s0"}, {"seed": 1, "dir": "s1"}]
    }
    assert json.loads((second_dir / "exp_seeds.json").read_text()) == {
        "schema": 1, "seeds": [{"seed": 2, "dir": "s2"}, {"seed": 3, "dir": "s3"}]
    }


@pytest.mark.parametrize(
    ("exp_outputs", "uses_out_subdirectory"),
    [
        pytest.param("runs", False, id="pod-outputs"),
        pytest.param("", False, id="pod-empty-outputs"),
        pytest.param(None, True, id="exp-local"),
    ],
)
def test_packed_expctl_multiseed_writes_root_manifest_and_isolates_jobs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exp_outputs: str | None,
    uses_out_subdirectory: bool,
) -> None:
    """Packed expctl runs must publish one root seed manifest under the job output root."""
    standalone_output_root = tmp_path / "standalone"
    if exp_outputs is None:
        monkeypatch.delenv("EXP_OUTPUTS", raising=False)
    else:
        monkeypatch.setenv("EXP_OUTPUTS", exp_outputs)

    run_manifests = []
    for seeds in ((0, 4), (2, 3)):
        run_directory = tmp_path / f"job_{seeds[0]}"
        output_root = run_directory / "out" if uses_out_subdirectory else run_directory
        monkeypatch.setenv("EXP_SEEDS", ",".join(map(str, seeds)))
        monkeypatch.setenv("EXP_RUN_DIR", str(run_directory))
        with ExitStack() as resources:
            create_run_loggers(resources, SeededConfig(), seeds, run_name="ppo", output_dir=standalone_output_root)
        run_manifests.append((output_root, seeds))

    for output_root, seeds in run_manifests:
        manifest = json.loads((output_root / "exp_seeds.json").read_text(encoding="utf-8"))
        assert manifest["schema"] == 1
        assert [entry["seed"] for entry in manifest["seeds"]] == list(seeds)
        for entry in manifest["seeds"]:
            seed_directory = output_root / entry["dir"]
            assert not Path(entry["dir"]).is_absolute() and seed_directory.resolve().is_relative_to(output_root)
            assert tomllib.loads((seed_directory / "config.toml").read_text(encoding="utf-8")) == {"seed": entry["seed"]}
            assert list(seed_directory.glob("events.out.tfevents.*"))
    assert not standalone_output_root.exists()


def test_evaluation_caps_episodes_when_training_disables_time_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    zero_policy = lambda observations: np.zeros((*observations.shape[:-1], 1), dtype=np.float32)
    with closing(make_vector_env("Pendulum-v1", num_envs=1, max_episode_steps=0)) as unlimited:
        assert unlimited.max_episode_steps is None
        with pytest.raises(ValueError, match="must be positive"):
            evaluate_batch(unlimited, zero_policy, num_seeds=1, seed=0, episodes=1, max_episode_steps=0)
        explicit = evaluate_batch(unlimited, zero_policy, num_seeds=1, seed=0, episodes=1, max_episode_steps=5)
        monkeypatch.setattr(eval_module, "DEFAULT_EVAL_MAX_STEPS", 5)
        fallback = evaluate_batch(unlimited, zero_policy, num_seeds=1, seed=0, episodes=1)
        assert explicit == fallback

    with AsyncEvaluator(
        "Pendulum-v1",
        backend="gym",
        num_seeds=1,
        eval_seed=0,
        eval_episodes=1,
        test_seed=1,
        test_episodes=1,
        max_episode_steps=0,
        num_threads=1,
        asynchronous=False,
    ) as default_eval:
        assert default_eval.horizon == 200
        assert default_eval.backend.max_episode_steps == 200

    with AsyncEvaluator(
        "Pendulum-v1",
        backend="gym",
        num_seeds=1,
        eval_seed=0,
        eval_episodes=1,
        test_seed=1,
        test_episodes=1,
        max_episode_steps=0,
        eval_max_episode_steps=6,
        num_threads=1,
        asynchronous=False,
    ) as bounded_eval:
        assert bounded_eval.horizon == 6
        assert bounded_eval.backend.max_episode_steps == 6
        bounded_eval.validate(10, zero_policy)
        step, results = bounded_eval.collect(wait=True)
        assert step == 10 and np.isfinite(results[0].mean)
