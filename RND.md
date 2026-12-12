# RND exploration and offline reward labeling

Use `algos/td3_rnd.py` for online exploration and `tools/relabel_reload.py` to label an offline dataset. Both use `rl/rnd.py`. The original TD3 entry point remains the baseline.

## Run TD3 with a novelty bonus

Run these commands from the project root. The presets inherit the same TD3 settings.

```sh
uv run python algos/td3_rnd.py --config configs/td3_rnd.toml --seed 7
uv run python algos/td3_rnd.py --config configs/td3_brnd.toml --seed 7
```

For a short CPU check, use a small replay buffer and rollout budget.

```sh
uv run python algos/td3_rnd.py --config configs/td3_brnd.toml \
  --device cpu --env-id Reacher-v4 --backend cleanbatch --env-threads 2 \
  --seeds 7,9 --vmap-seeds true --num-envs 4 --total-timesteps 65 \
  --learning-starts 16 --buffer-size 48 --batch-size 16 --rnd-batch-size 8 \
  --eval-freq 32 --eval-episodes 2 --test-episodes 2
```

Each seed owns its target, predictor, optimizer, input statistics and discounted bonus statistics. The predictor consumes one full batch per `rnd_batch_size` fresh transitions, starting during warmup. Partial batches carry over to the next collection step. A final incomplete batch contributes to statistics only. TD3's `utd` controls the critic update budget independently.

The collector scores the successor before any episode reset and before fitting that batch. It tracks per-lane discounted intrinsic returns using `gamma` and clears them at either episode boundary. Inputs use running per-feature statistics and clipping to ±5. The initial moments include one unit-variance pseudo-observation.

Replay stores the environment reward. Every critic update recomputes the score on the sampled successor using the latest predictor. The Bellman reward is `env_reward + rnd_coef * min(error / return_std, 10)`. The bonus is detached. Episode returns, evaluation and best-model selection use environment rewards. Set `--rnd-coef 0` for a paired TD3 control.

TensorBoard records `rnd/prediction_error` for the latest fresh batch and `rnd/predictor_updates` at validation. `rnd/intrinsic_reward` is the mean weighted bonus at logged critic updates. Deployment checkpoints contain the actor and configuration. Load them with `algos.td3_rnd.load_policy`.

## Label an offline pool

Both ReLOAD presets use [OGBench recordings](https://github.com/seohongpark/ogbench/blob/master/ogbench/utils.py#L14-L86) as the default expert format. Pass a separate file of training demonstrations for the target task. The loader detects the format from the arrays in each file.

The example pairs a PointMaze medium stitch pool with task 1 experts.

```sh
uv run python tools/relabel_reload.py --config configs/reload.toml \
  --dataset-path data/pointmaze-medium-stitch-v0.npz --expert-path data/expert.npz
uv run python tools/relabel_reload.py --config configs/reload_bayesian.toml \
  --dataset-path data/pointmaze-medium-stitch-v0.npz --expert-path data/expert.npz
```

Each run replaces its configured output atomically. Choose a separate `--output-path` per dataset and label seed. Keep `--label-seed` fixed when comparing downstream policy seeds.

| NPZ input | Required arrays | Optional fields |
| --- | --- | --- |
| OGBench experts (default) | `observations[M,D]`, `terminals[M]` | Compact API `valids[M]`, optional per-trajectory `success`, `split="train"` |
| cf-fql demonstrations | `states[M,D]`, `trajectory_offsets` | `success` per trajectory, `split="train"` |
| Paired demonstrations | `observations[N,D]`, `next_observations[N,D]` | `valids[N]`, `success[N]`, `split="train"` |
| Raw OGBench pool | `observations[M,D]`, `actions[M,A]`, `terminals[M]` | Compact OGBench API files can also provide `valids[M]` |
| Explicit pool | `observations[N,D]`, `actions[N,A]`, `next_observations[N,D]` | `terminated[N]`, `truncated[N]`, `episode_offsets`, `rewards[N]` |

OGBench `terminals` mark recording boundaries. Task success is a separate signal. The expert loader reads only states and selection metadata, so you can omit actions. A file without `success` supplies every trajectory as an expert. Use a curated file in that case. To include mixed outcomes, add one binary `success` flag per trajectory. The loader keeps successful trajectories and forms pairs within each one.

For paired demonstrations, the loader keeps rows where every supplied flag (`valids`, `success`) is true. With both flags omitted, it keeps all pairs.

Offsets start at zero and end at the row count. The raw OGBench format marks the final state row of each recording. The loader drops outgoing actions on those rows and pairs consecutive states within recordings. It keeps recording boundaries separate from MDP termination and time limits. Supply explicit flags when the learner needs those distinctions. With explicit pairs, the producer owns successor alignment.

Use matching coordinates, units and feature order for both sources. The labeler concatenates `[s, s_next]`, standardizes with expert statistics and clips to ±5. Constant columns use scale 1. Disable this step with `--normalize-inputs false` for raw coordinates. It fits the predictor exclusively on training demonstrations, freezes both networks and scores the pool in fixed-size chunks. Source rewards never enter the fitting or scoring function.

The output stores `rewards`, `prediction_error`, input statistics, expert count and mean error, the configuration, label seed, SHA-256 file hashes and an ordered transition hash. The default transform is `reward_alpha * exp(-reward_beta * error)`. Use `--reward-transform negative` for `-error`. Check the score scale and the fraction of near-zero rewards when switching tasks.

```python
from rl.data import load_dataset

dataset = load_dataset(
    "data/pointmaze-medium-stitch-v0.npz",
    reward_path="runs/labels/reload_bayesian.npz",
)
print(dataset.rewards.shape, dataset.episode_offsets.shape)
```

The loader checks the pool file and row order before attaching rewards. Downstream training owns its bootstrap masks and any task-specific reward scaling.

## Compare target functions

Both presets use two Gaussian-initialized GELU hidden layers, fan-in scaling, a linear output, strict FP32 matrix products and mean squared error over embedding coordinates. Standard RND uses an independent frozen random network. Bayesian RND uses the predictor's frozen initialization and an independent random tangent with zero output-layer weights and bias. JAX computes the target with a Jacobian-vector product. Finite-width scores approximate uncertainty.

This is a controlled comparison of two targets with the same predictor and preprocessing. It implements ReLOAD-style expert distillation and reward transforms. The original release's network architecture, task-specific shifts and trajectory-return scaling are separate experimental choices.

See [RND, section 2.4](https://arxiv.org/pdf/1810.12894#page=5), [Bayesian RND, proposition 4.1](https://arxiv.org/pdf/2602.19964#page=6), [ReLOAD, algorithm 1](https://arxiv.org/pdf/2507.12815#page=7).
