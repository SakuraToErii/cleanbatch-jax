# cleanbatch-jax

[English](README.md) | **简体中文**

cleanbatch-jax 用 JAX 实现了三种连续控制算法，每种算法独立成一个文件。你可以直接训练 **PPO** 和 **TD3**，也可以用 **TD3-RND** 研究随机网络蒸馏（RND）对探索的影响。

[CleanBatch](cleanbatch/) 在 CPU 上并行运行多个 MuJoCo 环境。JAX 在 CPU 或 GPU 上运行策略网络和优化器。借助 `jax.vmap`，你可以在同一设备上用多个随机种子并行训练相互独立的策略。

每个算法文件都包含网络定义、数据采集、参数更新和策略评估。[TD3](algos/td3.py) 和 [TD3-RND](algos/td3_rnd.py) 可以独立运行，方便你修改其中一个，同时保留另一个作为实验基线。

## 在 HalfCheetah 上运行 PPO

先安装 [uv](https://docs.astral.sh/uv/) 和 C++ 编译器。项目要求 Python 3.12 或更高版本，JAX 和 MuJoCo 分别固定为 0.12.1 和 4.1.0。首次运行 `uv sync` 时，uv 会编译[仓库自带的 mjbatch 扩展](vendor/mjbatch/VENDORED.md)。

```sh
git clone https://github.com/SakuraToErii/cleanbatch-jax.git
cd cleanbatch-jax
uv sync --locked --python 3.12
```

在 CPU 上跑 4 轮 PPO，检查训练、评估和模型保存流程。下面的命令会把输出目录存入变量 `run_dir`，稍后复测策略时会用到它。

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

[PPO 默认配置](configs/ppo.toml) 使用 64 个并行环境，每个环境每轮采集 32 步。这样一轮采样（rollout）共得到 2,048 条状态转移。运行结束后，`eval.csv` 中应有两条验证记录，分别对应第 **4,096** 步和第 **8,192** 步。

PPO 按完整的 rollout 训练。若总步数除以每轮步数有余数，程序会将剩余步数记入 `budget/discarded_timesteps`。去掉示例中的 `--total-timesteps 8192` 即可使用预设的 100 万步训练预算。

## 选择算法

| 训练入口 | 预设配置 | 实现特点 |
| --- | --- | --- |
| [PPO](algos/ppo.py) | [64 个环境](configs/ppo.toml) · [单环境](configs/ppo_cleanrl.toml) | 在设备上保存采样数据，使用广义优势估计（GAE），通过 `lax.scan` 执行小批量更新。 |
| [TD3](algos/td3.py) | [单环境](configs/td3.toml) · [16 个环境](configs/td3_fast.toml) | 使用两个 Q 网络，延迟更新策略，并将经验回放缓冲区保存在设备上。 |
| [TD3-RND](algos/td3_rnd.py) | [标准 RND](configs/td3_rnd.toml) · [贝叶斯 RND](configs/td3_brnd.toml) | 更新 Q 网络时加入新颖性奖励。评估和选择最佳策略时使用环境原始奖励。 |

项目也支持离线奖励标注。[ReLOAD 工具](tools/relabel_reload.py) 用专家示范训练预测网络，再为未标注的数据集计算奖励。运行命令、输入格式和奖励定义见 [RND 探索与离线奖励标注](RND.md)。

## 配置训练参数

每个训练脚本都在 `Args` 中定义默认参数。TOML 配置文件可以用 `base` 继承其他配置，命令行参数的优先级最高。加上 `--print-config` 可以在训练前查看合并后的配置。

```sh
uv run python algos/td3_rnd.py --config configs/td3_brnd.toml \
  --env-id Hopper-v4 --rnd-coef 0.05 --print-config
```

- **计算设备**　`--device auto` 默认选择 JAX 列出的第一个设备。也可以通过 `--device cpu` 或 `--device cuda:0` 指定设备。在 x86-64 Linux 上，uv 会安装 JAX 的 CUDA 13 依赖。
- **环境后端**　使用默认选项 `--backend auto` 时，[已注册的任务](cleanbatch/__init__.py) 由 CleanBatch 运行。其他任务使用 Gymnasium 适配器，逐个推进环境，要求动作空间为浮点型 `Box`。
- **CPU 线程**　`--env-threads 0` 根据可用 CPU 数自动设置线程数。若设置了 `OMP_NUM_THREADS`，程序会将其作为上限。默认开启异步评估，CPU 资源允许时会为它预留一个线程。将 `--env-threads` 设为正整数可直接指定训练环境的线程数。

## 在同一设备上并行训练多个策略

下面的示例在 Reacher 上并行训练 3 个 TD3 策略。每个种子使用 16 个环境，共采集 4,096 条状态转移。三个种子合计并行运行 **48 个环境**，共采集 **12,288 条状态转移**。

```sh
uv run python algos/td3.py --config configs/td3_fast.toml \
  --env-id Reacher-v4 --seeds 0-2 --vmap-seeds true \
  --total-timesteps 4096 --learning-starts 1024 --buffer-size 4096
```

`--seeds` 可以混用范围和逗号分隔的列表。例如，`0-2,7` 会选取种子 0、1、2 和 7。程序默认按种子顺序逐个训练，设置 `--vmap-seeds true` 后并行训练。每个种子都有独立的模型参数、优化器状态和随机数流。

TD3 的 `--buffer-size` 指定**每个种子**的经验回放容量。显存或内存紧张时，可以减小这个值，或减少同时训练的种子数。

做对照实验时，建议固定种子分组和执行方式。改变批量形状可能引入浮点差异，进而影响后续的采样轨迹。

## 逐环境修改 MuJoCo 参数

`expand_field()` 返回可写数组，每行对应一个环境。下面的例子将第二个 Humanoid 的躯干质量翻倍，再调用 `set_const()` 重算子树总质量等派生常量。各环境的当前位置和速度保持不变。

```python
from contextlib import closing

import cleanbatch

with closing(cleanbatch.make("Humanoid-v4", num_envs=2)) as env:
    torso = env.model.body("torso").id
    env.expand_field("body_mass")[1, torso] *= 2
    env.set_const()
    print(env.expand_field("body_subtreemass")[:, torso])
```

`env.set_const()` 默认更新全部环境。要指定部分环境，可以传入升序且无重复的 NumPy `int32` 或 `int64` 索引数组，也可以传入长度为 `num_envs` 的布尔掩码。mjbatch 首次为各环境单独分配某个派生字段时，可能会重算整批环境。因此，调用 `set_const(ids)` 前只修改本次要更新的行。

## 查看训练结果

训练结束后，脚本会打印每个种子的输出目录。默认根目录为 `runs/`，可用 `--output-dir` 修改。上面的 Reacher 示例会在同一个目录下创建三个子目录 `s0/`、`s1/`、`s2/` 和种子清单 `exp_seeds.json`。

| 每个种子目录中的文件 | 内容 |
| --- | --- |
| `config.toml` | 该种子实际使用的训练配置。 |
| `eval.csv` | 每次验证时的训练步数、平均回报和回报标准差。 |
| `eval.json` | 最佳策略和最终策略的验证与测试结果，包含每个回合的回报。 |
| `best.npz` | 验证平均回报最高的策略。 |
| `final.npz` | 训练结束时的策略。 |
| `events.out.tfevents.*` | TensorBoard 使用的训练、评估和吞吐量指标。 |

两个检查点都用于推理，包含策略网络参数和配置。PPO 开启观测归一化时还会保存对应的统计量。优化器、训练缓冲区和模拟器状态仅保留在内存中。

### 加载并复测保存的策略

在运行 HalfCheetah 示例的同一个终端里执行以下命令。PPO 会加载最终策略并恢复观测归一化统计量，再用默认测试种子 1 重跑 3 个回合。对照输出中的 `Recorded` 和 `Replayed`，即可检查保存时和重新加载后的平均测试回报。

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

### 查看吞吐量

```sh
uv run tensorboard --logdir runs
```

在 TensorBoard 中，`perf/steady_steps_per_second` 表示预热后单个种子的稳态吞吐量，`perf/aggregate_steps_per_second` 表示所有并行种子从训练开始至今的总步数除以耗时。

需要定位耗时较长的阶段时，给训练命令加上 `--profile true`。分阶段计时会引入额外的设备同步，比较吞吐量时建议保留默认的 `--profile false`。各项指标的计时范围见[训练性能指标](PERFORMANCE.md)。

## 开发与测试

新增算法时可以从[算法模板](templates/algo_template.py)开始。[公共库](rl/) 提供配置解析、环境适配、经验回放、评估、日志和检查点读写功能。

自定义[环境后端](rl/envs.py)需要支持两种重置方式。训练调用 `reset_sims(ids, rngs)`，复用各环境的随机数生成器。评估调用 `reset_sims(ids, seeds=seeds)`，使用固定的回合种子。每次调用只传其中一种，按 `ids` 顺序为每个选中的环境提供一个生成器或种子。

在仓库根目录运行 CPU 测试。

```sh
uv run pytest -q
```
