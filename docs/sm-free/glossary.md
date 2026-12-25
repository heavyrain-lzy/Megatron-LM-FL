# SM-Free 术语表

## 三种信号：能读、能覆盖、能跨步复用

| 术语 | 白话解释 | 当前实现里的含义 |
|---|---|---|
| **数据 signal** | 「这条消息写好了，可以读了。」 | 发送方用 `put_signal` 写入远端注册槽并通知接收方；接收流用 `wait_signal` 等数据到达。 |
| **Credit（复用许可）** | 「我已经把这条梯度拷走了，你可以覆盖它原来的槽。」 | 反向小环中，接收流先 `clone` 到独立张量，再在 `reuse_group` 上回传 credit。发送流回绕时，先等对应的 credit，再写入旧槽。它靠消息顺序匹配，payload 不携带槽号。 |
| **ACK（Acknowledgment，确认）** | 「我这一步已经用完从你这里收到的槽，下一个 step 可以复用。」 | 本项目特指**步末 ACK**。两方向先汇合通信，并排在本地消费者完成之后，再由接收方向对应发送方发确认；发送方等到确认后，下一步才可覆盖旧槽。它不是「刚收到一条消息」的回执，也不是全组 barrier。 |
| **Ready event（就绪事件）** | 「本机计算流现在可以用这个张量了。」 | 接收流在数据就绪后记录 CUDA event；小环路径还先完成 copy-out、提交 credit。消费流只等该消息的 event，不等整条接收流。这个 event 不发给远端。 |
| **Step fence（步末栅栏）／drain（排空）** | 「把已提交的工作和确认按顺序收尾。」 | `drain` 把已入队的 send/recv 依赖汇入当前流；step fence 再加入 ACK 等待，小环还会消耗剩余 credit。这里是 GPU 流依赖，不要求 CPU 同步等待，也不释放注册槽。 |

**用两槽举例。** `g0` 写槽 0、`g1` 写槽 1；`g2` 回到槽 0 前，必须等 `g0` 拷出后的 credit。到 step 结束，仍要等步末 ACK 才能跨步复用。口诀：**数据 signal 管能不能读，credit 管本步能不能覆盖，ACK 管下步能不能复用。**

## 缓冲区和通信

| 术语 | 含义 |
|---|---|
| **Slot（接收槽）** | 接收端一块固定大小的注册 GPU 存储，用来承接远端写入。它不是 microbatch，也不是 event。 |
| **整步独占槽** | 每方向为不同消息预留独立槽，步内不覆盖。特别是前向激活，反向或重算仍可能引用同一块存储。 |
| **小环（bounded ring，有界环形缓冲）** | 用少量反向接收槽循环接消息，如槽号 `i % 2`；不是网络拓扑。`--symmetric-p2p-backward-slots 0` 表示沿用整步方案，不是没有反向槽。 |
| **Copy-out（拷出）／`clone`** | 把注册槽内容复制到普通的独立 CUDA 张量，让计算读取副本、让注册槽能早点复用。省的是注册存储，代价是本地拷贝及副本显存。 |
| **Staging（发送暂存区）** | 发送方每方向一个本地注册缓冲。模型输出先拷进 staging，再发给远端 slot。两者不是同一块存储。 |
| **Symmetric memory（对称内存）／rendezvous** | 各 rank 建立对应的注册缓冲，交换访问所需信息，拿到可用于寻址同编号远端缓冲的 handle。模型的普通输出张量并不会因此自动注册。 |
| **NCCL communicator（通信器）／peer（对端）** | 参与通信的一组 rank 及其通信上下文；同一组 rank 可以创建不同的 communicator，从而隔离 per-peer signal。`backward_group` 在 PP2 隔离反向和前向数据通知；`reuse_group` 在启用小环时隔离 credit 与数据通知。两者不改变 rank 布局。 |
| **RMA（Remote Memory Access，远端内存访问）** | 本项目中的发送方直接写入预注册远端槽，不需要接收方提交一条匹配的双边 Recv 才能发起那次写入；接收方仍需等待数据就绪。 |
| **CUDA stream（流）／`record_stream`** | 流决定其上的 GPU 操作顺序，不同流用 event 建立依赖。`record_stream` 告知 allocator 张量的存储还被另一条流使用；它不复制数据，也不替代生产或消费事件。 |
| **`detach()`／伪释放** | `detach()` 创建不参与原 autograd 关系的张量别名，仍引用原存储。Megatron 伪释放会把输出对象的 `.data` 换成小张量；发送端通过别名、再配合 `record_stream` 保住异步复制所需的旧存储。 |
| **Zero-SM / SM-Free** | 指选定 PP 传输路径不占 GPU SM（Streaming Multiprocessor）。双边 NCCL Send/Recv 在 GPU 上跑 proxy kernel，H100 上占约 16 个 channel 的 SM 常驻；与它 overlap 的 GEMM 拿不到全量 SM，落到 wave 边界会产生性能悬崖。`put_signal` 的数据走 NVLink RMA，不过 SM，overlap 的 GEMM 可以独占全部 SM。这个名字不代表整次训练的 EP/CP/DP 通信或 staging 拷贝也不占 SM。 |

## 调度、显存和测量

| 术语 | 含义 |
|---|---|
| **PP / VPP / 1F1B** | PP 把模型层切成物理 stage；VPP 把每个物理 stage 再切成多个 chunk；1F1B 在稳态交替推进一次前向与一次反向。`warmup`、`steady`、`cooldown` 分别是填充、稳态、排空。 |
| **GA / MBS / CP / EP / DP** | GA 是每个 DP 副本每步累积的 microbatch 数；MBS 是 microbatch 大小；CP 切分序列，EP 切分专家，DP 复制模型并处理不同数据。整步版每方向的注册槽预算是 `GA × VPP`，不等于每 rank 的实际消息数。 |
| **mHC / HashMoE / MTP** | mHC 使用多路残差流，本项目的 Flash 配置用四路，因而放大 PP 传输宽度；HashMoE 在指定层通过 token→expert 表指定专家；MTP 是多 token 预测，部分实验有意关闭。 |
| **Full recompute / optimizer offload** | 全层重算用额外计算减少保存的激活；optimizer offload 把优化器工作或状态移到 CPU。两者都不会直接释放注册通信槽。 |
| **注册 payload / allocator reserved / 整卡峰值** | 注册 payload 是槽与 staging 的传输数据预算；PyTorch reserved 是 allocator 持有的显存，不含所有 NCCL 分配；整卡峰值还包含外部分配和通信工作区。三者不能互换。 |
| **关键路径 / bubble / trace** | 关键路径是决定总步时的依赖链；bubble 是流水线填充、排空或等待造成的空档。Trace 是时间线证据，能看到操作在哪条流上、谁在等谁；某个 kernel 的时长不一定都在关键路径上。 |
| **A/B/B/A / P95 / bitwise** | A/B/B/A 先双边→单边，再单边→双边，减小顺序偏差；P95 是观察慢步尾部的第 95 百分位数；bitwise 指逐位一致，强于「loss 显示接近」或「没有 NaN」。 |

回到[项目报告](zero-sm-pp-project-report.md)看两张时序图；代码可对照 [`recv` 和 `finish_step`](../../megatron/core/pipeline_parallel/symmetric_p2p.py#L103)。
