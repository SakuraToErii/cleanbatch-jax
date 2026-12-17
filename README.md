# cleanbatch-jax

**English** | [简体中文](README.zh-CN.md)

Single-file implementations of **PPO**, **TD3**, and **TD3 with Random Network Distillation (RND)** for continuous control in JAX.

[CleanBatch](cleanbatch/) steps MuJoCo environments in parallel on the CPU. JAX runs the policy and optimizer on a CPU or GPU. Use `jax.vmap` to train independent policies for several random seeds on one device.

Each algorithm file contains the networks, data collection loop, update rules, and evaluation code. [TD3](algos/td3.py) and [TD3-RND](algos/td3_rnd.py) are independent, so you can modify either one and keep the other as a baseline.

## Run PPO on HalfCheetah

You need [uv](https://docs.astral.sh/uv/) and a C++ compiler. The project requires Python 3.12 or later and pins JAX 0.12.1 and MuJoCo 4.1.0. The first sync builds the [vendored mjbatch extension](vendor/mjbatch/VENDORED.md).

```sh
git clone https://github.com/SakuraToErii/cleanbatch-jax.git
cd cleanbatch-jax
uv sync --locked --python 3.12
```

Run four PPO rollouts on the CPU. This short run checks that training, evaluation, and checkpointing work together.

```sh
run_dir=$(
  uv run python algos/ppo.py --config configs/ppo.toml \
    --device cpu --seed 0 --env-threads 4 \
    --total-timesteps 8192 --eval-freq 4096 \
    --eval-episodes 2 --test-episodes 3
)
echo "$run_dir"
cat "$run_dir/eval.csv"
```

The [PPO preset](configs/ppo.toml) collects 32 steps from each of 64 environments per rollout. Expect validation rows at steps **4,096** and **8,192**. PPO uses complete rollouts and logs any unused steps as `budget/discarded_timesteps`. For a longer run, omit `--total-timesteps` to use the preset's one-million-step budget.

## Choose an algorithm

| Entry point | Presets | What to expect |
| --- | --- | --- |
| [PPO](algos/ppo.py) | [64 environments](configs/ppo.toml) · [Single environment](configs/ppo_cleanrl.toml) | On-device rollouts, generalized advantage estimation, and minibatch updates with `lax.scan`. |
| [TD3](algos/td3.py) | [Single environment](configs/td3.toml) · [16 environments](configs/td3_fast.toml) | Twin critics, delayed policy updates, and an on-device replay buffer. |
| [TD3-RND](algos/td3_rnd.py) | [Standard RND](configs/td3_rnd.toml) · [Bayesian RND](configs/td3_brnd.toml) | A novelty bonus for critic updates. Evaluation and checkpoint selection use the environment reward. |

For offline reward labeling, [the ReLOAD tool](tools/relabel_reload.py) fits a predictor on expert demonstrations and scores an unlabeled dataset. See [RND exploration and offline reward labeling](RND.md) for commands, input formats, and reward definitions.

## Configure a run

Each script defines its defaults in `Args`. A TOML preset can inherit another file with `base`. Command-line flags take precedence. Use `--print-config` to inspect the resolved settings before training.

```sh
uv run python algos/td3_rnd.py --config configs/td3_brnd.toml \
  --env-id Hopper-v4 --rnd-coef 0.05 --print-config
```

- **Device.** `--device auto` selects the first device JAX reports. Use `--device cpu` or `--device cuda:0` to choose explicitly. The project requests JAX's CUDA 13 dependencies on x86-64 Linux.
- **Environments.** `--backend auto` selects CleanBatch for [registered tasks](cleanbatch/__init__.py). Other environments use the Gymnasium adapter, which steps environments serially and requires a floating-point `Box` action space.
- **CPU threads.** With `--env-threads 0`, the trainer uses the available CPU count, capped by `OMP_NUM_THREADS` when set. It reserves one thread for asynchronous evaluation when possible. Set `--env-threads` to a positive integer to choose the training pool size directly.

## Train multiple seeds on one device

This example runs three TD3 learners on Reacher. Each seed collects 4,096 transitions across 16 environments, for **48 concurrent environments** and **12,288 transitions** in total.

```sh
uv run python algos/td3.py --config configs/td3_fast.toml \
  --env-id Reacher-v4 --seeds 0-2 --vmap-seeds true \
  --total-timesteps 4096 --learning-starts 1024 --buffer-size 4096
```

`--seeds` accepts inclusive ranges and comma-separated lists such as `0-2,7`. Seeds run sequentially by default. With `--vmap-seeds true`, each learner keeps its own parameters, optimizer state, and random keys. TD3 also allocates `--buffer-size` replay slots **per seed**. Reduce that value or run fewer seeds together if device memory is tight.

For matched experiments, keep the seed grouping and execution mode fixed. Changing the batch shape can change floating-point results and subsequent trajectories.

## Change MuJoCo parameters per environment

`expand_field()` returns a writable array with one row per simulation. This example doubles the torso mass in the second Humanoid and calls `set_const()` to update derived quantities such as subtree mass. The simulation keeps its current positions and velocities.

```python
from contextlib import closing

import cleanbatch

with closing(cleanbatch.make("Humanoid-v4", num_envs=2)) as env:
    torso = env.model.body("torso").id
    env.expand_field("body_mass")[1, torso] *= 2
    env.set_const()
    print(env.expand_field("body_subtreemass")[:, torso])
```

`env.set_const()` updates the whole batch. For a subset, pass sorted, unique indices as a NumPy `int32` or `int64` array, or a boolean mask of length `num_envs`. When mjbatch first allocates a derived field per simulation, it can recompute the whole batch. Before calling `set_const(ids)`, edit only the rows you want to change.

## Inspect a run

Training prints one output directory per seed under `runs/`. Use `--output-dir` to change the root. The three-seed example creates a group with `s0/`, `s1/`, `s2/`, and an `exp_seeds.json` manifest.

| File | Contents |
| --- | --- |
| `config.toml` | Resolved settings for this seed. |
| `eval.csv` | Validation step, mean return, and standard deviation. |
| `eval.json` | Validation and test returns for the best and final policies, including individual episodes. |
| `best.npz` | Actor with the highest mean validation return. |
| `final.npz` | Actor at the end of training. |
| `events.out.tfevents.*` | TensorBoard scalars for training, evaluation, and throughput. |

Both checkpoints are for inference. They contain the actor, configuration, and any PPO observation statistics. The optimizer, training buffers, and simulator state stay in memory.

### Replay the saved policy

In the same shell, use the `run_dir` from the HalfCheetah example. This repeats the three test episodes with the default test seed of 1. The PPO loader restores the observation normalization statistics.

```sh
uv run python - "$run_dir" <<'PY'
import json
import sys
from contextlib import closing
from pathlib import Path

from algos.ppo import load_policy
from rl.envs import make_vector_env
from rl.eval import evaluate_batch

run = Path(sys.argv[1])
policy = load_policy(run / "final.npz", device="cpu")
with closing(make_vector_env("HalfCheetah-v4", num_envs=3)) as env:
    result, = evaluate_batch(env, policy, num_seeds=1, seed=1, episodes=3)

print("Recorded", json.loads((run / "eval.json").read_text())["final"]["test"]["mean"])
print("Replayed", result.mean)
PY
```

### Measure throughput

```sh
uv run tensorboard --logdir runs
```

Use `perf/steady_steps_per_second` for per-seed throughput after warmup and `perf/aggregate_steps_per_second` for the cumulative rate across concurrent seeds. Enable `--profile true` to time individual phases. Profiling adds device synchronization, so use the default `--profile false` for throughput comparisons. See [Training metrics](PERFORMANCE.md) for timing boundaries.

## Development

Start a new algorithm from [the template](templates/algo_template.py). The [shared library](rl/) handles configuration, environments, replay, evaluation, logging, and checkpoints.

Custom [environment backends](rl/envs.py) must support both reset calls. Training calls `reset_sims(ids, rngs)` with persistent generators. Evaluation calls `reset_sims(ids, seeds=seeds)` with fixed episode seeds. Each call supplies exactly one source per selected environment, in `ids` order.

Run the CPU tests from the repository root.

```sh
uv run pytest -q
```
