# Balanced Data Loader · 变长 SFT 的 PP×DP 均衡

`window_balanced` 先读取一个窗口的样本长度，再按静态 CP 容量打包。选择 `bfd_pipeline` 时，同一轮的 DP 副本尽量分到计算量相近的箱子，各次更新也会分到相近数量的完整微批组。它调节流水线的输入和轮数，PP 的模型分层保持不变。

[使用示例](#快速验证) · [算法与手算示例](project_design_doc.md) · [GPT 对照](gpt_three_way.md) · [DSv4 对照](window_balanced_scheduler_report.md) · [Dynamic CP 后续方向](#dynamic-cp-后续方向)

## 快速验证

在安装好 Megatron 训练依赖的仓库根目录运行。下例用 4 张 GPU 和合成变长样本比较单步基线与两步窗口，第三步单独处理尾窗。

```bash
python tools/sequence_packing/bench_window_packing_train.py \
  --output-dir /tmp/packing-smoke --model gpt --gpus 4 --pp 2 --cp 1 \
  --gbs 16 --seq-length 1024 --window-steps 2 --measure-steps 3 \
  --variants baseline pipeline
```

在已有的变长 SFT 启动命令中，以下参数适用于序列上限 2048、静态 CP=2 的例子。使用 `--use-varlen-dataset` 时请勿同时启用 `--sft`。

```bash
--use-varlen-dataset --calculate-per-token-loss \
--context-parallel-size 2 --max-seqlen-per-dp-cp-rank 1024 \
--sequence-packing-scheduler window_balanced \
--packing-bin-strategy bfd_pipeline --packing-cost-model auto \
--packing-window-steps 4 --train-iters 31 --rerun-mode disabled
```

| 配置 | 含义 |
|---|---|
| `--packing-window-steps` | 默认 1，保留每步样本集合。大于 1 时允许跨步重新分配，末窗按剩余步数缩短。 |
| `--packing-bin-strategy` | `bfd` 为默认值。另有副本感知的 `bfd_replica`、局部优化的 `bfd_refine` 和均分轮组的 `bfd_pipeline`。 |
| `--packing-cost-model` | `auto` 选择全注意力或 DSv4 混合估计，也可显式选择 `full_attention`、`dense_transformer`、`dsv4_hybrid`、`dsv4_contiguous`。 |

**多步窗口的限制**　需固定全局批大小，用迭代次数控制训练，禁用 rerun、保存检查点和断点续训。窗口中途不能替换迭代器。预取会增加内存占用，改变每步的样本数和梯度轨迹。若输入只含预打包的汇总长度统计，FLOPs 以窗口总量均摊到各步。

## 三种调度器怎样处理变长输入

### 1. DP Balanced 怎样让多个副本一起跑？

`dp_balanced` 收集当前一步的样本，按顺序装箱，让每个 DP 副本拿到相同的微批轮数。它保留了更新边界，逻辑简单。容量为 640 时，按顺序处理 384、384、256、256，先得到三箱，再为了 DP=2 拆成四箱。直接配成长短两对，本来一轮就够。

### 2. DCP 怎样让一轮里的卡更均衡？

`default_dynamic_cp` 在当前一步内从长到短处理文档，同时选择 CP 组宽和装箱位置。上面的四篇文档它能一轮装完。若单篇长达 768，静态两卡箱放不下，DCP 还可以借用四张卡分摊。它能配合 PP 运行，但不会从下一次更新中取短文档来填当前的空位。

### 3. 窗口方案多做了哪个选择？

`window_balanced` 的 `bfd_pipeline` 允许在 N 次更新之间重新分配文档。把上例扩展为两步，第一步四篇 384，第二步四篇 256。每卡容量 320，静态 CP=2，DP=2。

| 算法 | 第一次更新 | 第二次更新 | 总轮数 |
|---|---|---|---:|
| DP Balanced | 四篇长文档，2 轮 | 四篇短文档，1 轮 | 3 |
| DCP | 两个 CP=2 的组，2 轮 | 四个 CP=1 的组，1 轮 | 3 |
| 窗口方案 | 两箱各装 384+256，1 轮 | 两箱各装 384+256，1 轮 | 2 |

**变化来自重新划分更新边界。** 每个窗口先由 BFD 确定箱数，再用 LPT 尝试摊平箱长，按预计代价组轮，最后把完整微批组分到 N 次更新里。训练仍更新 N 次，样本归属与梯度轨迹会变。示例展示装箱机会，速度以完整任务实测为准。

## 两类证据分开看

- [GPT 三方实验](gpt_three_way.md)在同一台 8 卡 H800 上比较三个调度器。DP Balanced、DCP、窗口方案分别执行 186、182、165 轮。窗口方案比 DP Balanced 两次都快。相对 DCP，完整任务各胜一次，DCP 两次训练段都更快。
- [DSv4 大模型实验](window_balanced_scheduler_report.md)使用随机初始化的 32B 以上 MoE 和 12 卡 H800。相对 DP Balanced，窗口方案两轮累计用时从 444.64 秒降到 430.67 秒，下降 **3.14%**。本仓库的 DSv4 明确拒绝启用 DCP，此数字只对应静态基线。

GPU 事件也体现了这种取舍。相对 DCP，窗口方案的单卡步内跨轮用时跨度从 51.43% 降到 31.88%，但同轮各卡用时差距从 7.29% 升至 7.60%。没有测出全面的 PP 等待下降。

单独把窗口从 4 缩到 1 的重放显示，单步 BFD + LPT 已将步内物理跨度降到 2.41%，但需要 180 轮。跨步调度的额外价值是再省 15 轮，不能把全部均衡收益都算给窗口。

## 如何选

| 约束 | 优先评估 |
|---|---|
| 必须保持每次更新的样本集合，静态 CP 能容纳全部输入 | DP Balanced |
| 有超过静态箱容量的长文档，模型支持动态组 | DCP |
| 可以在窗口内换样，短尾箱多、步内跨度大，或模型只能用静态 CP | 窗口方案 |

## Dynamic CP 后续方向

目前 `window_balanced` 仅支持静态 CP。启用 `--dynamic-context-parallel` 时，使用独立的 `default_dynamic_cp` 作为对照。

1. 以 [Dynamic CP 现有组选择逻辑](../../megatron/core/datasets/data_schedule_utils.py) 为起点，保留合法组宽、最小组宽和每卡容量限制。先在单步内对比候选排法，再考虑跨步重排。
2. 每轮按实际 DP×CP 物理 rank 估算负载。组宽变化时，同一个逻辑副本不能代表固定的一组卡。切步时保留完整的 VPP 微批组，并检查跨 PP 阶段的调度一致性。
3. 在相同输入上检查文档覆盖、超长样本、尾窗、监督 token 总数和训练损失，再对比 GPU 事件、流水线等待以及整次任务吞吐。分别报告单步与跨步收益。

[Dynamic CP 背景分析](dcp_packing_gaps.html)
