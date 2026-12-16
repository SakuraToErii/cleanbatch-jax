# Training metrics

PPO, TD3 and TD3-RND write TensorBoard scalars to each seed's run directory. For a short CPU profile, run

```sh
uv run python algos/ppo.py --config configs/ppo.toml --profile true \
  --device cpu --seeds 7,9 --vmap-seeds true --env-threads 2 \
  --total-timesteps 16384 --eval-freq 8192 --eval-max-episode-steps 100
```

## Throughput

| Tag | Meaning |
| --- | --- |
| `perf/steps_per_second` | Cumulative environment transitions per seed divided by elapsed training time. |
| `perf/aggregate_steps_per_second` | Total rate for the concurrently trained group. Each seed logs the same group rate. Serial runs have a group size of one. |
| `perf/steady_steps_per_second` | Per-seed rate over a window of complete training work. Trainer-thread JAX backend compilation restarts the window at the next report. |

PPO starts measuring steady throughput after the first rollout update and reports it per rollout. TD3 variants start after the first delayed actor update and accumulate at least 1,000 transitions per seed across intervening reports. Short runs may have no qualifying window.

Timing begins at the training loop and includes collection, updates, logging and any evaluation waits between reports. PPO reports after each rollout. TD3 variants report with learner metrics and at validation boundaries. The last report precedes final validation and testing. Measure total process time separately for end-to-end comparisons.

PPO trains on complete rollouts. At step zero, `budget/requested_timesteps`, `budget/effective_timesteps`, `budget/discarded_timesteps` and `budget/num_rollouts` record the per-seed budget. A warning reports any discarded remainder.

## Detailed timings

Use `--profile true` to synchronize JAX outputs at phase boundaries. Use the default `--profile false` for throughput comparisons. Synchronization changes the overlap between CPU and device work.

The following `perf/` metrics are mean milliseconds per call in each reporting window.

| Tag | Timed work |
| --- | --- |
| `action_ms` | Action selection through host availability, including PPO rollout writes. |
| `env_step_ms` | One vector environment step. |
| `collection_ms` | PPO post-step processing, resets, normalization, transfers and timeout bootstrap. |
| `replay_ms` | TD3 transition packing, upload and replay write. |
| `rnd_ms` | Online novelty scoring, statistics and any predictor updates. |
| `update_ms` | One PPO rollout update or one TD3 call covering all gradient steps due. |

`perf/eval_wait_ms` records the trainer time spent submitting and collecting each validation, including synchronous evaluation. `perf/setup_compile_ms` records JAX backend compilation time during setup. `perf/compile_ms` totals the same JAX events per training window on the trainer thread. These events can include cache retrieval and overlap with phase measurements. Background evaluation runs on a separate thread.
