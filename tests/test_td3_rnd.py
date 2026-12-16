"""Online RND regression tests on the actual vectorized TD3 path."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from algos import td3, td3_rnd
from rl.checkpoint import load_checkpoint
from rl.config import ConfigError, load_config
from rl.envs import ActionBounds, make_vector_env
from rl.eval import evaluate_batch
from rl.jax_utils import split_seed_keys, stack_pytrees
from rl.replay import init_replay, write_batch
from rl.rnd import rnd_forward, rnd_targets
from tests.conftest import CheckArtifacts, check_performance


@pytest.fixture
def settings(tmp_path: Path) -> td3_rnd.Args:
    return td3_rnd.Args(
        env_id="Pendulum-v1", seed=7, num_envs=3, total_timesteps=13, learning_starts=4,
        batch_size=4, buffer_size=9, hidden=8, rnd_batch_size=4, rnd_hidden=8, rnd_embedding_dim=4,
        max_episode_steps=4, eval_freq=7, eval_episodes=2, test_episodes=2, env_threads=1,
        output_dir=str(tmp_path), device="cpu",
    )


@pytest.mark.parametrize("preset", ["td3_rnd", "td3_brnd"])
def test_vmap_and_deployed_policies_use_native_rewards(
    settings: td3_rnd.Args, preset: str, asymmetric_env: str, check_artifacts: CheckArtifacts,
) -> None:
    mode = load_config(td3_rnd.Args, [f"configs/{preset}.toml"]).rnd_type
    config = replace(settings, env_id=asymmetric_env, rnd_type=mode, seeds="7,9", utd=1.5)
    packed = td3_rnd.train(replace(config, vmap_seeds=True, profile=True))
    serial = td3_rnd.train(config)
    check_performance(serial[0], seed_count=1, phases=set())
    device = jax.devices("cpu")[0]
    tags = {"rnd/prediction_error", "rnd/intrinsic_reward", "rnd/predictor_updates", "train/episodic_return"}
    for seed, directory, reference in zip((7, 9), packed, serial, strict=True):
        check_performance(directory, seed_count=2, phases={"replay", "update", "rnd"})
        final, best = check_artifacts(directory, steps=[9, 13], tags=tags, seed=seed)
        events = EventAccumulator(str(directory)).Reload()
        assert [event.value for event in events.Scalars("rnd/predictor_updates")] == [2, 3]
        assert all(0 < event.value <= 1.0 for event in events.Scalars("rnd/intrinsic_reward"))
        reference_returns = json.loads((reference / "eval.json").read_text())["final"]["test"]["returns"]
        np.testing.assert_allclose(final, reference_returns, atol=1e-4, rtol=0)
        packed_weights = load_checkpoint(directory / "final.npz", device).actor
        serial_weights = load_checkpoint(reference / "final.npz", device).actor
        for name in packed_weights:
            np.testing.assert_allclose(packed_weights[name], serial_weights[name], atol=1e-4, rtol=0)
        with closing(make_vector_env(asymmetric_env, num_envs=2)) as backend:
            for filename, returns in (("best.npz", best), ("final.npz", final)):
                policy = td3_rnd.load_policy(directory / filename, device="cpu")
                result, = evaluate_batch(backend, policy, num_seeds=1, seed=config.test_seed, episodes=2)
                np.testing.assert_allclose(result.returns, returns, atol=1e-5, rtol=0)


def test_zero_coefficient_recovers_td3_and_positive_bonus_changes_critic(settings: td3_rnd.Args) -> None:
    overrides = {name: value for name, value in vars(settings).items() if not name.startswith("rnd_")}
    baseline, = td3.train(td3.Args(**overrides))
    disabled, = td3_rnd.train(replace(settings, rnd_coef=0.0, profile=True))
    check_performance(disabled, seed_count=1, phases={"replay", "update"})
    disabled_tags = EventAccumulator(str(disabled)).Reload().Tags()["scalars"]
    assert "perf/rnd_ms" not in disabled_tags and "perf/steady_steps_per_second" not in disabled_tags
    enabled, = td3_rnd.train(settings)
    for filename in ("best.npz", "final.npz"):
        expected = load_checkpoint(baseline / filename, jax.devices("cpu")[0]).actor
        actual = load_checkpoint(disabled / filename, jax.devices("cpu")[0]).actor
        for name in expected:
            np.testing.assert_array_equal(actual[name], expected[name])
    assert (baseline / "eval.json").read_bytes() == (disabled / "eval.json").read_bytes()
    original = EventAccumulator(str(baseline)).Reload()
    augmented = EventAccumulator(str(enabled)).Reload()
    assert augmented.Scalars("train/critic_loss")[0].value != original.Scalars("train/critic_loss")[0].value
    assert [event.value for event in augmented.Scalars("rnd/predictor_updates")] == [2, 3]


def test_single_sample_updates_past_float32_integer_limit() -> None:
    """Single-environment counts froze at 2**24 and distorted normalization."""
    moments = td3_rnd.RunningMoments.initial(())
    moments = moments._replace(count=moments.count * 2**24, m2=jnp.float32(2**24))

    @jax.jit
    def add_zeros(state: td3_rnd.RunningMoments) -> td3_rnd.RunningMoments:
        return jax.lax.fori_loop(0, 1024, lambda _, current: current.update(jnp.zeros(1, jnp.float32)), state)

    updated = add_zeros(moments)
    assert int(updated.count) == 16_778_240
    assert float(updated.inverse_std()) == pytest.approx(1.00003052)


def test_distillation_clock_and_terminal_reset_during_warmup(settings: td3_rnd.Args) -> None:
    config = replace(settings, num_envs=5, rnd_batch_size=2, utd=0.0, learning_starts=13)
    directory, = td3_rnd.train(config)
    events = EventAccumulator(str(directory)).Reload()
    assert [(event.step, event.value) for event in events.Scalars("rnd/predictor_updates")] == [(10, 5), (13, 6)]
    assert "train/critic_loss" not in events.Tags()["scalars"]

    @jax.jit
    def discounted_errors(key: jax.Array) -> jax.Array:
        state = td3_rnd.initialize_novelty(key, 2, config)
        ended = jnp.array([True, False, False, True, False])
        updated, _ = td3_rnd.observe_transitions(state, jnp.ones((5, 2)), ended, jnp.int32(0), config=config)
        return updated.discounted

    discounted = np.asarray(discounted_errors(jax.random.key(7)))
    np.testing.assert_array_equal(discounted[[0, 3]], 0.0)
    assert np.all(discounted[[1, 2, 4]] > 0.0)


def test_invalid_rnd_settings_fail_before_training(settings: td3_rnd.Args) -> None:
    with pytest.raises(ConfigError, match="rnd_coef"):
        td3_rnd.train(replace(settings, rnd_coef=-1))
    with pytest.raises(ConfigError, match="rnd_batch_size"):
        td3_rnd.train(replace(settings, rnd_batch_size=0))
    with pytest.raises(ConfigError, match="rnd_type"):
        load_config(td3_rnd.Args, overrides={"rnd_type": "unknown"})


def test_critic_recomputes_bonus_on_the_same_raw_replay_row(settings: td3_rnd.Args) -> None:
    """With zero Q values and no bootstrap, twin loss is twice the squared augmented reward."""
    device = jax.devices("cpu")[0]
    config = replace(settings, gamma=0.0, batch_size=1, rnd_coef=0.5)
    with closing(make_vector_env(config.env_id, num_envs=1)) as env:
        update = td3_rnd.make_update_function(config, ActionBounds.from_backend(env, device))
    init_key, update_key, rnd_key = split_seed_keys(17)
    novelty = td3_rnd.initialize_novelty(rnd_key, 3, config)
    successor = jnp.array([[1.0, -0.5, 0.3]], dtype=jnp.float32)
    replay = write_batch(
        init_replay(1, 3, 1, device), jnp.zeros((1, 3)), jnp.zeros((1, 1)),
        jnp.array([2.0]), jnp.zeros(1), successor,
    )
    replay = stack_pytrees([replay, replay])
    model = novelty.model
    targets = rnd_targets(model.target, successor)
    error = float(jnp.square(rnd_forward(model.predictor, successor) - targets).mean())
    assert 0 < error < 10
    matched = model._replace(predictor=model.target.base)
    learner = td3_rnd.initialize_state(init_key, update_key, obs_dim=3, action_dim=1, hidden=config.hidden)
    learner = learner._replace(critics=jax.tree.map(jnp.zeros_like, learner.critics))
    scores = stack_pytrees([novelty, novelty._replace(model=matched)])
    _, metrics = update(stack_pytrees([learner, learner]), replay, 1, scores)
    np.testing.assert_allclose(metrics.critic_loss, [2 * (2 + 0.5 * error) ** 2, 8.0], rtol=1e-5)
    np.testing.assert_array_equal(replay.rewards, [[2.0], [2.0]])
