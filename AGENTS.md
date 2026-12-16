# AGENTS.md

`cleanbatch-jax` uses a "single-file algorithms + thin shared library" layout in pure JAX.
Do not add PyTorch dependencies, inversion-of-control `Engine` classes, or algorithm registries.

## Hard invariants

- **Runtime:** Python `>= 3.12`, JAX `0.12.1`, MuJoCo `4.1.0`, vendored `mjbatch` (`vendor/mjbatch`). Never use Python 3.13-only APIs such as `os.process_cpu_count()`.
- **Library direction:** Algorithms in `algos/` call helpers in `rl/`. Nothing in `rl/` imports `algos/`.
- **Telemetry:** Write TensorBoard `tfevents` into `runs/` through `RunLogger`. On `expctl`, `outputs = "runs"` syncs `tfevents` to MLflow automatically. Never add `mlflow` or `torch` to `pyproject.toml`.
- **Multi-seed manifests:** Always create loggers with `create_run_loggers()`. It writes `exp_seeds.json` into `$EXP_RUN_DIR` (or `$EXP_RUN_DIR/out`) when `EXP_RUN_DIR` and `EXP_SEEDS` are set, and into a unique per-group directory for local runs.
- **Evaluation bounds:** Always evaluate through `AsyncEvaluator` or `evaluate_batch()`. Training may disable truncation with `max_episode_steps = 0`, while evaluation keeps a positive horizon via `eval_max_episode_steps` or `resolve_eval_horizon()`.

## Minimal function map

| File | Public symbols | Responsibility |
| --- | --- | --- |
| `rl/config.py` | `ConfigError`, `parse_seed_spec`, `load_toml_file`, `load_config`, `to_toml`, `parse_cli` | Flat dataclass TOML loading with `base` inheritance, strict unknown-key errors, and `--flag` CLI overrides. |
| `rl/envs.py` | `VectorEnvBackend`, `CleanBatchBackend`, `GymnasiumBackend`, `register_backend`, `make_vector_env`, `ActionBounds`, `lane_reset_generators`, `available_cpu_count`, `resolve_env_threads` | CPU-parallel `mjbatch` and Gymnasium Box adapters, backend registry, FP32 affine action bounds, and Python 3.12-safe thread budgeting. |
| `rl/jax_utils.py` | `matmul`, `linear`, `mlp_forward`, `init_linear_kaiming`, `init_linear_orthogonal`, `init_mlp_params`, `split_seed_keys`, `AdamMoments`, `init_adam`, `adam_step`, `clip_by_global_norm`, `polyak_update`, `stack_pytrees`, `unstack_seed`, `finite_actions`, `resolve_jax_device`, `WelfordNorm`, `preprocess_observations`, `RunningReturnNorm` | Strict-FP32 network layers, Threefry PRNG splits, optimizer steps, pytree seed stacking, and online obs/return normalizers. |
| `rl/replay.py` | `ReplayState`, `ReplayBatch`, `init_replay`, `write_batch`, `sample_batch` | Pure JAX device-resident ring buffer with in-place batch writes and on-device uniform sampling. |
| `rl/eval.py` | `EvaluationPolicy`, `EvaluationResult`, `resolve_eval_horizon`, `evaluate_batch`, `AsyncEvaluator` | Fixed-seed compacted-lane evaluation, positive horizon resolution, and optional 1-worker background evaluation. |
| `rl/logging.py` | `EventWriter`, `RunLogger`, `TrainingTimer`, `create_run_loggers`, `write_exp_seeds_manifest` | [Throughput and profiling](PERFORMANCE.md), per-seed `tfevents`, `config.toml`, `eval.csv`, `eval.json`, `best.npz`, `final.npz`, and `expctl`-compatible `exp_seeds.json`. |
| `rl/checkpoint.py` | `CheckpointData`, `save_checkpoint`, `load_checkpoint`, `validate_actor_shapes` | Atomic `allow_pickle=False` `.npz` actor checkpoints with JSON config metadata and optional `obs_norm`. |
| `algos/td3.py` | `Args`, `TD3State`, `train`, `load_policy` | Standalone vanilla JAX TD3 with fused `lax.fori_loop` UTD updates, device obs reuse, and `vmap_seeds`. |
| `algos/ppo.py` | `Args`, `PPOState`, `RolloutBuffer`, `train`, `load_policy` | Standalone vanilla JAX PPO with 4-leaf device `RolloutBuffer`, sparse truncation bootstrap, and `lax.scan` minibatch epochs. |
| `cleanbatch/` | `make`, `register`, `BatchEnv`, `TASKS` | Vendored CPU-batched MuJoCo `VectorEnv` on `mjbatch` with `reset_sims`, `step_subset`, and `expand_field`. |
| `templates/algo_template.py` | `Args`, `LearnerState`, `train`, `load_policy` | Starting skeleton for porting or creating a new algorithm. |
| `configs/` | `ppo.toml`, `ppo_cleanrl.toml`, `td3.toml`, `td3_fast.toml` | Flat hyperparameter presets loaded via `--config`. |
| `exp.toml` | `[project]`, `[run]`, `[resources]`, `[report]` | `expctl` cluster job definition (`template = "uv"`, `outputs = "runs"`). |
| `tests/conftest.py` | `AsymmetricEnv`, `asymmetric_env`, `check_artifacts` | Persistent XLA CPU cache, single-thread BLAS/OMP/Eigen guards, and shared artifact assertions. |

## Porting or adding an algorithm

Start from `templates/algo_template.py`. Keep the entire algorithm in one file under `algos/<name>.py`.

1. **Copy the skeleton.** Copy `templates/algo_template.py` to `algos/<name>.py` and add a default preset in `configs/<name>.toml`.
2. **Define the data shapes first.** Write the flat `@dataclass(kw_only=True) class Args` (keep `seed`, `seeds`, `vmap_seeds`, `max_episode_steps`, `eval_max_episode_steps`, `output_dir`, `exp_name`, `device`, `strict_fp32`, `async_eval`, `env_threads`) and the `NamedTuple` learner state before writing any loop logic.
3. **Write pure single-seed JAX math.** Implement network init/forward, loss, and update as pure single-seed functions. Push multi-seed execution to the boundary via `jax.vmap(..., axis_name="seeds")` and `donate_argnums=(0,)`.
4. **Follow JAX hot-path rules.**
   - Keep replay buffers and rollout buffers on device. Never pull training-only tensors (`raw_actions`, `log_probs`, `values`) to host per step.
   - Pass fixed-leaf `NamedTuple` buffers to `jax.jit`. Never pass a Python `tuple` of `num_steps` arrays.
   - Fuse multi-step updates (`utd`, epochs, minibatches) with `lax.fori_loop` or `lax.scan`.
   - Keep action-selection shapes fixed at `(seed_count, num_envs, obs_dim)` and slice tail actions on host to avoid tail-step XLA recompilation.
   - Skip actor forward passes during warmup when `step <= learning_starts`.
5. **Wire shared boundaries.** Use `create_run_loggers()`, `AsyncEvaluator`, `ActionBounds.from_backend()`, and `load_policy()` with `validate_actor_shapes()`. Emit standard scalar tags (`eval/return_mean`, `eval/return_std`, `train/episodic_return`, `train/episodic_length`, `perf/steps_per_second`) so `exp.toml` reports work without changes.
6. **Add behavior tests in `tests/test_<name>.py`.** Cover:
   - End-to-end training and artifact check (`check_artifacts`) plus `load_policy()` eval parity on both `best.npz` and `final.npz`.
   - `vmap_seeds=True` numerical equivalence against serial single-seed runs (`atol=1e-4`).
   - Asymmetric action bounds (`asymmetric_env` fixture) and non-divisible tail steps (`total_timesteps % num_envs != 0`).
   - Algorithm-specific invariants (for example: truncation bootstrap, warmup skipping actor forward, fixed JIT leaf count at large `num_steps`).
   - Zero eager-mode JAX loops inside tests. Compile multi-step JAX test helpers with `jax.jit`.
7. **Keep `rl/` thin.** Extract a helper into `rl/` only after at least two algorithms share the exact same mechanism.

## Coding and verification principles

Load the local `poteto` skills from `~/.gemini/config/skills/` (mirrored in `~/.claude/skills/`) when their trigger applies:

- **Before writing logic:** `principle-foundational-thinking` (lock core types and buffer layouts first), `principle-model-the-domain` (encode state in typed structures and tables instead of scattered flags), `principle-type-system-discipline` (reject invalid configs at the boundary, make invalid states unrepresentable).
- **While shaping code and abstractions:** `principle-minimize-reader-load` (collapse one-caller wrappers, shrink mutable scope), `principle-laziness-protocol` (consolidate repeated decisions, smallest diff), `principle-boundary-discipline` (validate once at CLI/config/checkpoint boundaries, trust internal types), `principle-separate-before-serializing-shared-state` (isolate per-run/per-seed outputs instead of sharing mutable files).
- **While debugging and optimizing:** `principle-fix-root-causes` (reproduce first, fix the pattern across the repo), `principle-explain-the-number` (measure before and after, separate compile time from steady-state SPS, name the actual limiter).
- **While testing and shipping:** `principle-test-behavior-not-implementation` (assert observable outputs, artifacts, and numerical contracts), `principle-sequence-verifiable-units` (small verified commits), `principle-prove-it-works` (run real checks on the real artifact, including Python 3.12 compatibility).
- **For docs and replies:** `unslop` and `technical-writing`.

## Common commands

```bash
uv run pytest -q
uv run python algos/ppo.py --config configs/ppo.toml --print-config
uv run python algos/td3.py --config configs/td3.toml --print-config
uv run python algos/ppo.py --config configs/ppo.toml --seed 0
uv run python algos/td3.py --config configs/td3_fast.toml --seeds 0-2 --vmap-seeds true
exp submit --dry-run
```
