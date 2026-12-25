# SM-Free 流水线并行

在 Megatron-LM 的交错 1F1B 中，用 PyTorch symmetric memory 和 NCCL 单边通信传递激活与梯度。**16 卡 HybridEP MoE 代理的两对吞吐提升平均为 9.00%，同规模 Flash 六层前缀为 3.09%。完整 43 层模型尚未验证稳定收益。** 建议保持默认关闭，先在目标负载上做配对测试。

## 改动与适用条件

- 调度顺序沿用 Megatron 的 VPP 逻辑。发送流把张量复制到注册缓冲区，再用 `put_signal` 写入对端槽。接收流等待通知，计算流在消费数据时等待对应事件。
- 默认每方向为每个虚拟 microbatch 预留一个槽。前向激活可能被反向重算引用，步末由相邻 rank 确认后才复用。PP2 的前后邻居相同，反向通知使用独立通信组。
- 适用于 eager、固定形状和类型、PP ≥ 2、VPP ≥ 2、开启非批量 P2P overlap 的训练。纯前向走原路径。运行环境需支持 NCCL symmetric memory 的 `put_signal` 和 `wait_signal`。16 卡 HybridEP 实验使用 PyTorch 2.14.1+cu130、NCCL 2.32.3 和 HybridEP。
- “SM-Free”仅指目标传输路径。发送前的本地复制、其他集合通信和消费端等待仍有成本。若接收已经提前提交而上游计算尚未完成，单边写入无法让数据更早产生。

## 实验结论

A 为双边，B 为单边。固定每步 token 数，吞吐变化按 `mean(A 步时) / mean(B 步时) - 1` 计算。正反序依次运行 A1、B1、B2、A2，按编号配对后等权平均，统计窗口内保留慢步。附 [896 条逐步计时](step-times.csv)，包含预热步，单位为毫秒。

| H100 负载 | 统计窗口 | A1 → B1 平均步时 | B2 → A2 平均步时 | 单边吞吐变化 |
|---|---|---:|---:|---|
| 16 卡 HybridEP，PP8/VPP2 | 11–100 | 1154.09 → 1030.22 | 1083.27 → 1147.97 | +12.02%、+5.97% |
| 16 卡 Flash 六层，PP2/VPP2，4K | 11–100 | 1340.05 → 1299.76 | 1299.86 → 1339.83 | +3.10%、+3.07% |
| 64 卡 Flash 43 层，FP8，16K | 11–16 | 21696.07 → 21532.65 | 未测 | +0.76%，改用第 4–16 步为 −6.95% |
| 64 卡 Flash 43 层，FP8，32K | 11–16 | 24126.30 → 21819.37 | 22097.00 → 21713.40 | +10.57%、−1.74% |

Flash 使用随机权重和合成数据。六层实验保留真实宽度、专家数、HashMoE、mHC 和 MTP。43 层使用 PP8/VPP2/CP8、全层重算、CPU optimizer offload 和强制专家均衡。不同配置间无法单独归因于序列长度。历史 Flash 训练还依赖单独的模型入口与运行环境调整，本分支的 `dsv4-smoke` 只覆盖缩小模型。

**最清楚的机制证据来自 16 卡代理的反向排空阶段。** 双端 trace 第 22–25 步中，PP4 到 PP3 的发送流原来每步有 16 个事件依赖接入 PP4 计算流。切换单边后这组依赖消失，PP4 反向排空均值从 650.11 降至 572.81 ms。接收依赖仍在。该窗口无法解释全部 9.00% 收益，也无法单凭发送耗时判断对端何时提交接收。

## 下一步优化

| 优先级 | 实验与决策依据 |
|---|---|
| P0 验证 32K 的可重复性 | 固定节点、布局、种子与预热窗口，多批独立运行 A/B/B/A。逐对报告均值、中位数、P95 和置信区间。正序基线第 15 步达 31.74 秒，需同步记录节点干扰与各 stage 耗时。若收益仍随顺序变号，保持实验开关。 |
| P0 降低 160K 显存峰值 | 先用 PP2/PP4 连续多步对照 loss 和每层梯度，覆盖反向环回绕、跨步复用和 warmup/flush 两种模式。通过后扫描 2、4、8 个反向槽，分别采集注册缓冲、clone 存活量、梯度收尾和 NCCL 分配峰值。在 128 卡 CP16 上，整步槽与两槽环均 OOM，双边完成 4 步。注册 payload 从 10.625 降至 6.250 GiB/卡仅为理论值。 |
| P1 减少复制与同步成本 | 分别测 staging copy、put、接收等待、credit 等待和步末 ACK。按 warmup、steady、cooldown 对齐计算流空档。若 staging 串行化明显，再尝试双缓冲，并报告新增显存和端到端步时。若上游计算晚，优先调整 chunk 划分及 MoE 负载。 |
| P2 验证真实训练 | 载入真实 checkpoint、路由表和 SFT 数据，取消强制均衡，固定样本顺序对照 loss、梯度、恢复训练与 tokens/s。检查长尾和收敛后再决定适用配置。 |

## 运行与验证

在已安装训练依赖的 8 卡节点上运行短测。将 `PYTHON` 设为训练环境的解释器路径。两条命令分别运行一次，正式测量建议设置 `ITERS=100` 并按上面的顺序重复。

```bash
export PYTHON="$(command -v python)" LOG_INTERVAL=1 ITERS=14
bash tools/run_zero_sm_pp_benchmark.sh moe-smoke two_sided
bash tools/run_zero_sm_pp_benchmark.sh moe-smoke one_sided
python -m torch.distributed.run --standalone --nproc-per-node 8 -m pytest -q \
  tests/unit_tests/pipeline_parallel/test_symmetric_p2p.py
```

16 卡代理使用 `qwen3-next-proxy`，两台 8 卡机器分别设置 `NNODES=2`、各自的 `NODE_RANK` 及相同的 `MASTER_ADDR`、`MASTER_PORT`。单边开关为 `--use-symmetric-memory-p2p`。实验性反向环可追加 `--symmetric-p2p-backward-slots 2`，默认值 0 保留整步槽。检查 pytest 输出中的跳过项，缺少单边 API 时对照用例会跳过。

[实现报告与 VPP 调度图](zero-sm-pp-project-report.md) · [槽复用时序图](slot-timelines.html) · [术语表](glossary.md) · [基准脚本](../../tools/run_zero_sm_pp_benchmark.sh)
