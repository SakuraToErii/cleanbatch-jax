"""TD3 trains, updates and reloads with the same environment contracts."""

import json
from contextlib import closing
from dataclasses import replace
from pathlib import Path

import jax
import numpy as np
import pytest

from algos import td3
from rl.checkpoint import load_checkpoint
from rl.envs import ActionBounds, make_vector_env
from rl.eval import evaluate_batch
from rl.replay import ReplayState
from tests.conftest import CheckArtifacts

TD3_TAGS = {
    "eval/return_mean", "eval/return_std", "train/episodic_return", "train/episodic_length",
    "train/critic_loss", "train/actor_loss", "train/q1", "perf/steps_per_second",
}


@pytest.fixture
def td3_config(tmp_path: Path) -> td3.Args:
    return td3.Args(
        env_id="Pendulum-v1", seed=7, total_timesteps=12, num_envs=1, learning_starts=2,
        buffer_size=16, batch_size=4, hidden=8, max_episode_steps=4, eval_freq=6,
        eval_episodes=2, test_episodes=3, output_dir=str(tmp_path), device="cpu", env_threads=1,
    )


def test_td3_train_and_reload(
    td3_config: td3.Args, check_artifacts: CheckArtifacts
) -> None:
    config = replace(td3_config, env_id="HalfCheetah-v4")
    (directory,) = td3.train(config)
    reported_final, reported_best = check_artifacts(directory, steps=[6, 12], tags=TD3_TAGS, seed=config.seed)
    with closing(make_vector_env(
        config.env_id, num_envs=config.test_episodes, num_threads=1, max_episode_steps=config.max_episode_steps
    )) as backend:
        for checkpoint_name, reported in [("final.npz", reported_final), ("best.npz", reported_best)]:
            loaded = td3.load_policy(directory / checkpoint_name, env_id=config.env_id, device="cpu")
            (tested,) = evaluate_batch(
                backend, loaded, num_seeds=1, seed=config.test_seed, episodes=config.test_episodes
            )
            np.testing.assert_allclose(tested.returns, reported, atol=1e-5, rtol=0)


def test_td3_vmap_matches_single_seed(td3_config: td3.Args, tmp_path: Path) -> None:
    config = replace(td3_config, async_eval=False, eval_freq=0)
    packed = td3.train(replace(config, seeds="7,9", vmap_seeds=True, output_dir=str(tmp_path / "packed")))
    serial = td3.train(replace(config, seeds="7,9", output_dir=str(tmp_path / "serial")))
    manifest = json.loads((tmp_path / "packed" / "exp_seeds.json").read_text())
    assert manifest == {"schema": 1, "seeds": [
        {"seed": seed, "dir": directory.name} for seed, directory in zip((7, 9), packed, strict=True)
    ]}
    device = jax.devices("cpu")[0]
    actors = [load_checkpoint(path / "final.npz", device).actor for path in packed]
    assert not np.array_equal(actors[0]["l1.weight"], actors[1]["l1.weight"])
    for packed_actor, packed_directory, serial_directory in zip(actors, packed, serial, strict=True):
        serial_actor = load_checkpoint(serial_directory / "final.npz", device).actor
        for name in packed_actor:
            np.testing.assert_allclose(packed_actor[name], serial_actor[name], atol=1e-4, rtol=0)
        packed_scores = json.loads((packed_directory / "eval.json").read_text())
        serial_scores = json.loads((serial_directory / "eval.json").read_text())
        np.testing.assert_allclose(
            packed_scores["final"]["test"]["returns"], serial_scores["final"]["test"]["returns"], atol=1e-4, rtol=0
        )


def test_td3_parallel_fractional_utd_and_asymmetric_actions(
    td3_config: td3.Args, asymmetric_env: str, monkeypatch: pytest.MonkeyPatch, check_artifacts: CheckArtifacts
) -> None:
    original = td3.make_update_function
    updates: list[tuple[int, int]] = []

    def track_update(config: td3.Args, bounds: ActionBounds) -> td3.UpdateFunction:
        run_updates = original(config, bounds)

        def tracked(
            state: td3.TD3State, replay: ReplayState, num_updates: int
        ) -> tuple[td3.TD3State, td3.UpdateMetrics]:
            state, metrics = run_updates(state, replay, num_updates)
            updates.append((num_updates, int(np.asarray(state.step)[0])))
            return state, metrics

        return tracked

    monkeypatch.setattr(td3, "make_update_function", track_update)
    config = replace(td3_config, env_id=asymmetric_env, total_timesteps=11, num_envs=3, utd=1.5)
    (directory,) = td3.train(config)
    assert updates == [(1, 1), (5, 6), (4, 10), (3, 13)]
    final_returns, _ = check_artifacts(directory, steps=[6, 11], tags=TD3_TAGS, seed=config.seed)
    policy = td3.load_policy(directory / "final.npz", device="cpu")
    with closing(make_vector_env(
        config.env_id, num_envs=config.test_episodes, max_episode_steps=config.max_episode_steps
    )) as backend:
        (tested,) = evaluate_batch(backend, policy, num_seeds=1, seed=config.test_seed, episodes=config.test_episodes)
    np.testing.assert_allclose(tested.returns, final_returns, atol=1e-6, rtol=0)
