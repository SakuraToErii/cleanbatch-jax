"""PPO regression checks for action sampling, GAE and fused minibatch learning."""

import json
from contextlib import closing
from dataclasses import replace
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from algos import ppo
from rl.checkpoint import load_checkpoint
from rl.config import ConfigError
from rl.envs import ActionBounds, lane_reset_generators, make_vector_env
from rl.eval import evaluate_batch
from rl.jax_utils import split_seed_keys, stack_pytrees
from tests.conftest import CheckArtifacts, check_performance

PPO_TAGS = {
    "eval/return_mean", "eval/return_std", "train/episodic_return", "train/episodic_length",
    "train/policy_loss", "train/value_loss", "train/entropy", "train/approx_kl", "train/clipfrac",
    "train/explained_variance", "train/learning_rate", "perf/steps_per_second",
}


@pytest.fixture
def ppo_config(tmp_path: Path) -> ppo.Args:
    return ppo.Args(
        env_id="Pendulum-v1", seed=7, total_timesteps=16, num_envs=2, num_steps=4,
        num_minibatches=2, update_epochs=2, hidden=8, max_episode_steps=4, eval_freq=8,
        eval_episodes=2, test_episodes=3, output_dir=str(tmp_path), device="cpu", env_threads=1,
    )


def test_single_sample_minibatches_require_disabled_advantage_normalization(
    ppo_config: ppo.Args, check_artifacts: CheckArtifacts
) -> None:
    """Normalizing a single advantage silently froze the actor."""
    config = replace(ppo_config, num_envs=1, num_steps=4, num_minibatches=4)
    with pytest.raises(ConfigError, match="norm_adv"):
        ppo.train(config)
    (directory,) = ppo.train(replace(config, norm_adv=False))
    check_artifacts(directory, steps=[8, 16], tags=PPO_TAGS, seed=config.seed)


@pytest.mark.parametrize("use_asymmetric_bounds", [False, True])
def test_ppo_train_and_reload(
    ppo_config: ppo.Args, asymmetric_env: str, check_artifacts: CheckArtifacts, use_asymmetric_bounds: bool,
) -> None:
    config = replace(ppo_config, env_id=asymmetric_env) if use_asymmetric_bounds else ppo_config
    (directory,) = ppo.train(config)
    reported_final, reported_best = check_artifacts(directory, steps=[8, 16], tags=PPO_TAGS, seed=config.seed)
    final_checkpoint = load_checkpoint(directory / "final.npz", jax.devices("cpu")[0])
    assert final_checkpoint.obs_norm is not None
    assert float(final_checkpoint.obs_norm["count"]) > config.total_timesteps
    with closing(make_vector_env(
        config.env_id, num_envs=config.test_episodes, max_episode_steps=config.max_episode_steps
    )) as backend:
        for checkpoint_name, reported in [("final.npz", reported_final), ("best.npz", reported_best)]:
            loaded = ppo.load_policy(directory / checkpoint_name, device="cpu")
            (tested,) = evaluate_batch(
                backend, loaded, num_seeds=1, seed=config.test_seed, episodes=config.test_episodes
            )
            np.testing.assert_allclose(tested.returns, reported, atol=1e-5, rtol=0)


def test_ppo_reports_incomplete_rollout_budget(ppo_config: ppo.Args, caplog: pytest.LogCaptureFixture) -> None:
    """A partial rollout used to disappear silently from the requested training budget."""
    directory, = ppo.train(replace(ppo_config, total_timesteps=17, profile=True))
    check_performance(directory, seed_count=1, phases={"collection", "update"})
    assert "17" in caplog.text and "16" in caplog.text
    events = EventAccumulator(str(directory)).Reload()
    for name, value in (
        ("requested_timesteps", 17), ("effective_timesteps", 16), ("discarded_timesteps", 1), ("num_rollouts", 2)
    ):
        assert [(e.step, e.value) for e in events.Scalars(f"budget/{name}")] == [(0, value)]
    assert json.loads((directory / "eval.json").read_text())["final"]["step"] == 16


def test_ppo_vmap_matches_single_seed(ppo_config: ppo.Args, tmp_path: Path) -> None:
    config = replace(ppo_config, async_eval=False, eval_freq=0)
    packed = ppo.train(replace(config, seeds="7,9", vmap_seeds=True, output_dir=str(tmp_path / "packed")))
    check_performance(packed[0], seed_count=2, phases=set())
    serial = ppo.train(replace(config, seeds="7,9", output_dir=str(tmp_path / "serial")))
    device = jax.devices("cpu")[0]
    actors = [load_checkpoint(path / "final.npz", device) for path in packed]
    assert not np.array_equal(actors[0].actor["l1.weight"], actors[1].actor["l1.weight"])
    for packed_checkpoint, packed_directory, serial_directory in zip(actors, packed, serial, strict=True):
        serial_checkpoint = load_checkpoint(serial_directory / "final.npz", device)
        for name in packed_checkpoint.actor:
            np.testing.assert_allclose(packed_checkpoint.actor[name], serial_checkpoint.actor[name], atol=1e-4, rtol=0)
        for name in packed_checkpoint.obs_norm:
            np.testing.assert_allclose(
                packed_checkpoint.obs_norm[name], serial_checkpoint.obs_norm[name], atol=1e-4, rtol=0
            )
        packed_scores = json.loads((packed_directory / "eval.json").read_text())
        serial_scores = json.loads((serial_directory / "eval.json").read_text())
        np.testing.assert_allclose(
            packed_scores["final"]["test"]["returns"], serial_scores["final"]["test"]["returns"], atol=1e-4, rtol=0
        )


def test_gae_bootstraps_truncation_without_crossing_episode_boundaries() -> None:
    gamma = 0.5
    raw_rewards = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    values = np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32)
    terminated = np.array([[False], [False], [True], [False]], dtype=np.bool_)
    truncated = np.array([[False], [True], [True], [False]], dtype=np.bool_)
    truncation_values = np.array([[0.0], [20.0], [99.0], [0.0]], dtype=np.float32)
    timeouts = truncated & ~terminated
    rewards = raw_rewards.copy()
    rewards[timeouts] += np.float32(gamma) * truncation_values[timeouts]
    dones = terminated | truncated
    compute = jax.jit(partial(ppo.compute_gae, gamma=gamma, gae_lambda=1.0))
    advantages, returns = compute(
        jnp.asarray(rewards), jnp.asarray(values), jnp.asarray(dones), jnp.array([10.0], dtype=jnp.float32)
    )
    np.testing.assert_array_equal(advantages[:, 0], [6, 10, 0, 5])
    np.testing.assert_array_equal(returns[:, 0], [7, 12, 3, 9])


def test_ppo_sparse_truncation_bootstrap_folds_terminal_value(
    ppo_config: ppo.Args, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    original = ppo.make_update_function
    captured: list[dict[str, object]] = []

    def track_update(config: ppo.Args) -> ppo.UpdateFunction:
        run_update = original(config)

        def tracked(
            state: ppo.PPOState,
            rollout: ppo.RolloutBuffer,
            rewards: jax.Array,
            dones: jax.Array,
            last_observations: jax.Array,
            learning_rate: np.float32,
        ) -> tuple[ppo.PPOState, dict[str, jax.Array]]:
            captured.append({
                "critic": jax.tree.map(lambda leaf: np.asarray(leaf[0]).copy(), state.params.critic),
                "actions": np.asarray(rollout.actions[0]).copy(),
                "rewards": np.asarray(rewards[0]).copy(),
                "dones": np.asarray(dones[0]).copy(),
                "last_observations": np.asarray(last_observations[0]).copy(),
            })
            return run_update(state, rollout, rewards, dones, last_observations, learning_rate)

        return tracked

    monkeypatch.setattr(ppo, "make_update_function", track_update)
    base_config = replace(
        ppo_config, total_timesteps=8, num_envs=2, num_steps=4, max_episode_steps=4,
        norm_obs=False, norm_reward=False, eval_freq=0, async_eval=False,
    )
    ppo.train(replace(base_config, gamma=0.99, output_dir=str(tmp_path / "gamma")))
    ppo.train(replace(base_config, gamma=0.0, output_dir=str(tmp_path / "zero")))
    gamma_run, zero_run = captured

    dones = gamma_run["dones"]
    assert isinstance(dones, np.ndarray)
    np.testing.assert_array_equal(dones[:3], False)
    np.testing.assert_array_equal(dones[3], True)
    rewards_gamma = gamma_run["rewards"]
    rewards_zero = zero_run["rewards"]
    assert isinstance(rewards_gamma, np.ndarray) and isinstance(rewards_zero, np.ndarray)
    np.testing.assert_array_equal(rewards_gamma[:3], rewards_zero[:3])

    device = jax.devices("cpu")[0]
    raw_actions = gamma_run["actions"]
    assert isinstance(raw_actions, np.ndarray)
    with closing(make_vector_env(base_config.env_id, num_envs=2, max_episode_steps=4)) as env:
        bounds = ActionBounds.from_backend(env, device)
        lane_ids = np.arange(2, dtype=np.intp)
        env.reset_sims(lane_ids, lane_reset_generators(base_config.seed, 2))
        for rollout_step in range(4):
            bounded = np.asarray(ppo.environment_actions(jnp.asarray(raw_actions[rollout_step]), bounds))
            terminal_obs, _, terminated, truncated, _ = env.step_subset(lane_ids, bounded)
        assert not terminated.any() and truncated.all()

    critic = jax.tree.map(jnp.asarray, gamma_run["critic"])
    expected_terminal_v = np.asarray(
        ppo.critic_value(critic, jnp.asarray(terminal_obs, dtype=jnp.float32), strict_fp32=base_config.strict_fp32),
        dtype=np.float32,
    )
    assert not np.allclose(terminal_obs, gamma_run["last_observations"])
    np.testing.assert_allclose(rewards_gamma[3] - rewards_zero[3], 0.99 * expected_terminal_v, atol=1e-6, rtol=0)


def test_rollout_2048_has_fixed_jit_input_count_and_stops_on_kl() -> None:
    device = jax.devices("cpu")[0]
    config = ppo.Args(num_steps=2048, num_envs=1, num_minibatches=32, update_epochs=3, target_kl=0.001, hidden=4)
    rollout = ppo.RolloutBuffer.allocate(1, config.num_steps, config.num_envs, 3, 1, device)
    assert len(jax.tree.leaves(rollout)) == len(jax.tree.leaves(ppo.RolloutBuffer.allocate(1, 4, 1, 3, 1, device))) == 4
    assert all(isinstance(leaf, jax.Array) and leaf.device == device for leaf in jax.tree.leaves(rollout))
    rollout = rollout._replace(log_probs=jnp.full_like(rollout.log_probs, 100.0))
    rewards = jax.device_put(np.linspace(-1, 1, config.num_steps, dtype=np.float32).reshape(1, config.num_steps, 1), device)
    dones = jnp.zeros((1, config.num_steps, 1), dtype=jnp.bool_, device=device)
    last_observations = jnp.zeros((1, 1, 3), dtype=jnp.float32, device=device)
    init_keys, update_keys, _ = stack_pytrees([split_seed_keys(11)])
    initialize = jax.jit(jax.vmap(partial(ppo.initialize_state, obs_dim=3, action_dim=1, hidden=config.hidden)))
    update = ppo.make_update_function(config)
    state, metrics = update(
        initialize(init_keys, update_keys), rollout, rewards, dones, last_observations, np.float32(3e-4)
    )
    np.testing.assert_array_equal(state.opt_step, [32])
    assert float(np.asarray(metrics["approx_kl"])[0]) > config.target_kl
    assert all(np.isfinite(np.asarray(value)).all() for value in metrics.values())
