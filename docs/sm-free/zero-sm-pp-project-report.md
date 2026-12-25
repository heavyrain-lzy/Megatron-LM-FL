# Zero-SM 流水线并行项目报告

> **阅读路径：** 先看「你解决了什么问题」，再看「VPP 的通信调度」和「Slot 生命周期」（这是核心难点），再看「通信器隔离」，最后看「加速实验」。术语参照[术语表](glossary.md)。

---

## 你解决了什么问题

**一句话：** 交错 1F1B 流水线里，双边 Send/Recv 要求发送方等接收方提交匹配操作；我用 NCCL 单边 put_signal 把这个等待从发送端的计算关键路径上移走。

**展开（约 45 秒）：**

PP 把模型层分布到多个 GPU，前向传激活、反向传梯度。双边通信对性能有两条独立的损耗路径：

**第一条：匹配依赖。** 双边发送要有匹配的接收才能完成。如果发送数据已经就绪，对端却还没提交 Recv，发送方就可能被拖住。如果 Recv 已经提前提交，等待的是发送方算出激活或梯度，单边通信也无法消除这段计算依赖。仅凭调度器里的 `.wait()` 无法判断哪一端先到，需要对齐两端的 trace。

**第二条：SM 竞争。** NCCL Send/Recv kernel 在 GPU 上运行，占用 SM（H100 上典型为 16 个 channel，每个 channel 一个 proxy thread block 常驻 SM）。与它 overlap 的 GEMM 拿不到全量 SM；GEMM 通常需要填满所有 wave 才能跑满带宽，SM 被挤占后落到 wave 边界就会产生性能悬崖。

**单边方案的作用：** 在接收端提前注册固定 shape 的缓冲（slot），发送端写完后 `put_signal` 通知对端，无需等待对端为这条消息提交 Recv。复用 slot 时仍要满足下文的安全条件。`put_signal` 的数据搬运走 NVLink RMA 路径，**不经过 GPU SM**，因此减少了这条传输路径与 GEMM 的 SM 竞争。

**「Zero-SM」的含义：** 只指选定的 PP 传输路径不占 GPU SM；整次训练的 EP/CP/DP 通信、staging 拷贝和其他 NCCL 操作仍占 SM。这个名字描述的是通信 kernel 对 GPU 计算资源的影响，不是整卡 SM 利用率归零。

---

## 实现：三条代码线

实现分三层，接口从外到内：

```
schedules.py           → begin/finish_symmetric_p2p_step  管 step 生命周期
p2p_communication.py   → _communicate 分流到 transport    管每次发送接收
symmetric_p2p.py       → _Direction.send / recv / finish_step  管 slot 和信号
```

调度器不动：1F1B 决定何时调 send/recv，transport 只换底层实现。要求 eager 模式、固定 PP payload shape、unbatched overlap；纯前向推理不走此路径。

---

## VPP 的通信调度：F 和 B 在哪里通信

交错 1F1B 把每个物理 stage 再切成 VPP 个 model chunk，chunk 按「全局 chunk 号 % PP size」落到 rank 上。以 PP=2、VPP=2、N=4 为例（`microbatch_group_size_per_vp_stage` 默认等于 PP size，每组连续处理 2 个 microbatch，每个 chunk 每步共处理 4 个。这里开启 `overlap_p2p_comm`，关闭 `overlap_moe_expert_parallel_comm`）：

```
forward   g0 ──▶ g1 ──▶ g2 ──▶ g3 ──▶ loss
backward  g0 ◀── g1 ◀── g2 ◀── g3 ◀── dloss
rank       0      1      0      1
```

注意这是 **chunk 链**，不是 rank 链。chunk 交替落到两个 rank 上，所以**每一条 chunk 边界都是跨 rank 的**：rank0 的前向要发给 rank1，rank1 的前向还要发回 rank0。PP=2 时 `prev` 和 `next` 是同一个 peer，这正是 `backward_group` 必须单独建的原因。PP>2 时同样的交错会让一个 rank 同时向前后两个邻居发数据。

每个 rank 的迭代顺序由 `get_schedule_table` 生成，warmup 长度是 `(PP − rank − 1) × 2 + (VPP − 1) × mbs_per_vp`。rank 0 和 rank 1 的迭代次数不同（12 对 10），所以下面的 `t` 是**各 rank 自己的迭代序号**，不是统一的墙钟时间。`F0` 和 `B0` 分别表示 microbatch 0 的前向和反向，同一格内按从左到右的顺序执行。

```
rank 0     warmup             | steady              | cooldown
t         0    1    2    3    |  4    5    6    7   |  8    9   10   11
g0       F0   F1    .    .    | F2   F3   B0   B1   |  .    .   B2   B3
g2        .    .   F0   F1    | B0   B1   F2   F3   | B2   B3    .    .

rank 1     warmup   | steady                                | cooldown
t         0    1    |   2     3     4     5     6     7     |  8    9
g1       F0   F1    |   .     .   F2/B0 F3/B1   .     .     | B2   B3
g3        .    .    | F0/B0 F1/B1   .     .   F2/B2 F3/B3   |  .    .
```

三个阶段的含义：

- **warmup**：只做前向，把流水线灌满。rank 0 灌 4 次，rank 1 只灌 2 次（它更靠近末尾，可以直接开始 1F1B）。
- **steady**：每个 `t` 先做一次 F 再做一次 B。`forward_k` 和 `backward_k` 分别查表，反向还要翻转本地 chunk 编号。两次计算可以落在不同 chunk（rank 0 的 t=4），也可以落在同一 chunk（rank 1 的 t=2）。
- **cooldown**：只剩反向，把流水线排空。rank 0 要排 4 次，rank 1 只需 2 次。

### 通信挂在哪里

沿着 **microbatch 0** 读上表，能看到 3 条激活消息和 3 条梯度消息。箭头连接数据的生产和消费，标注的 t 沿用各 rank 的本地序号。接收端可以在消费前预先提交 Recv。

```mermaid
sequenceDiagram
    participant R0 as rank 0（g0、g2）
    participant R1 as rank 1（g1、g3）
    R0->>R1: 激活 g0 F0 (t=0) → g1 F0 (t=0)
    R1->>R0: 激活 g1 F0 (t=0) → g2 F0 (t=2)
    R0->>R1: 激活 g2 F0 (t=2) → g3 F0 (t=2)
    Note over R1: t=2 在 g3 计算 loss，开始 B0
    R1->>R0: 梯度 g3 B0 (t=2) → g2 B0 (t=4)
    R0->>R1: 梯度 g2 B0 (t=4) → g1 B0 (t=4)
    R1->>R0: 梯度 g1 B0 (t=4) → g0 B0 (t=6)
```

例如 rank 1 在 t=2 做完 g3 的 B0 就可以发梯度。rank 0 在 t=4 先做 g0 的 F2，再做 g2 的 B0，后者才需要这条梯度。要判断通信是否拖慢计算，应看 g2 开始 B0 时梯度是否已经就绪。

下表对应 [`schedules.py`](../../megatron/core/pipeline_parallel/schedules.py) 中开启 P2P overlap 的稳态循环。warmup 和 cooldown 有各自的收发逻辑。

| 时机 | 代码入口 | 动作 |
|---|---|---|
| F 开始前 | `pp_pre_forward` | 等这条激活的 recv 就绪 |
| F 结束后 | `pp_post_forward` | 把激活发给下一个 chunk，按调度需要预取后续输入 |
| B 开始前 | `pp_pre_backward` | 等这条梯度的 recv 就绪 |
| B 结束后 | `pp_post_backward` | 把梯度发给上一个 chunk，按调度需要预取后续梯度 |

链两端的 chunk 例外：g0 没有输入激活要收、也没有输入梯度要发；g3 没有输出激活要发，它的输出梯度直接来自 loss，不算 P2P。

按方向统计，单步内的跨 rank 消息数（PP=2、VPP=2、N=4）：

| rank | 前向发送 | 前向接收 | 反向发送 | 反向接收 |
|---|---:|---:|---:|---:|
| 0 | 8（g0、g2 各 4） | 4（g2） | 4（g2） | 8（g0、g2 各 4） |
| 1 | 4（g1） | 8（g1、g3 各 4） | 8（g1、g3 各 4） | 4（g1） |

两个 rank 合计，前向和反向各发 12 条、各收 12 条。g3 虽然无需从下游接收梯度，仍要把输入梯度发回 g2。

这也解释了 `begin_symmetric_p2p_step` 为什么按 `num_microbatches × num_model_chunks`（本配置为 8）预留容量：每方向的消息数上界正好是这个值，而发送和接收各自有独立计数器，所以「8 发 4 收」和「4 发 8 收」都能装下。

`begin_symmetric_p2p_step` 在 warmup 之前调用，`finish_symmetric_p2p_step` 在 cooldown 全部结束、两条接收句柄队列清空之后调用——整步的槽复用边界正好覆盖这套 F/B 的完整生命周期。

---

## Slot 生命周期——核心难点

**Slot 是接收端一块预注册的固定 shape GPU 存储，不是 microbatch，也不是 CUDA event。**

核心问题只有一个：**谁、在什么条件下、可以覆盖一个 slot？**

### 整步独占槽（前向及默认反向）

每条消息一个 slot，步内不覆盖。需要这样做的原因：**前向激活在反向重算时仍可能被读**，不能在前向读完后立刻释放。

步末屏障执行以下顺序（都是 GPU stream 依赖，不是 CPU 等待）：

1. `forward.join` + `backward.join`：把已提交的 send/recv 工作排在 ACK 之前
2. 两个方向各自：接收流等计算流结束 → 向上游发步末 ACK；发送流等下游 ACK
3. 再 `join` 一次，把 ACK 等待排在下步工作之前

**时序图：整步独占槽。** 箭头表示 GPU 流上的执行依赖，不表示 CPU 同步等待。

```mermaid
sequenceDiagram
    participant P as 发送端计算流
    participant S as 发送端发送流
    participant R as 接收端注册槽／接收流
    participant C as 接收端计算流

    P-->>S: 激活产出，发送流 wait_stream 生产者
    S->>S: staging.copy_(source)，record_stream 保住源存储
    S->>R: put_signal 写入远端 slot[i]，通知数据到达
    Note over P,S: 发送端后续计算不等接收匹配
    R->>R: wait_signal 完成，记录本消息的 ready event
    R-->>C: 消费点：计算流只等这一条 ready event
    C->>C: 前向读 slot[i]；反向或重算仍可能引用
    Note over R,C: 步内不覆盖 slot[i]
    C-->>R: 步末：计算读者结束 + 双向通信汇合
    R-->>S: 步末 ACK：本步接收槽可跨步复用
    S->>R: 下步收到 ACK 后才覆盖旧槽
```

**面试讲稿（约 30 秒，指着图从上往下）：**

> 我给每条跨 stage 消息预留一个远端注册槽。激活算完后，发送流把数据拷进 staging，直接写到远端注册位置；发送端后续计算不用等对方提交匹配的 Recv。接收方仍然要等数据，但只在消费点等这一条消息的 ready event。最容易踩的坑是：前向激活在反向重算时还要读，所以整步版在步内不覆盖旧槽。等最后的读者结束，步末用 ACK 确认后，下步才复用。

代价是注册槽随 `GA × VPP` 线性增长。160K / CP16 每卡注册 payload 达 **10.625 GiB**，促使实验性的「反向小环」。

### 反向小环（`--symmetric-p2p-backward-slots R`，实验性）

**只缩反向注册槽，前向保留整步独占。**

**为什么只缩反向，前向不动？** 反向梯度可以被立刻消费：下游 stage 收到梯度后马上在自己的反向 pass 里用掉，接收端只要把数据 `clone` 到普通张量，注册槽就完成了使命——槽的生命周期和消费者的生命周期可以解耦，提前复用才有前提。

前向激活做不到：前向输出送下游是第一个读者，开 full recompute 时本 stage 反向要重算前向、重新需要同一份激活，前向槽的最后一个读者出现在 step 很靠后。「提前复用」能抢回的时间窗几乎不存在，copy-out 的本地拷贝和副本显存就是纯亏。**一句话：copy-out 让槽的生死取决于拷贝那一刻，而不是消费者的最后一刻——只有反向消费得足够快，这笔交换才划算。**

接收端收到梯度后先 `clone` 到普通张量，再发送一个 credit；反向计算读 `local`，注册槽因此可以提前被覆盖。

三种信号各管各的事：

| 信号 | 问题 | 实现 |
|---|---|---|
| **数据 signal** | 这条消息能读了吗？ | `put_signal` → `wait_signal` |
| **Credit** | 这个槽能覆盖了吗？ | 接收端 clone 完发，走 `reuse_group` |
| **步末 ACK** | 下步能跨步复用槽了吗？ | 步末 fence，走 `backward_group` |

**时序图：反向两槽环。** 数据 signal 和 credit 走不同信号组。

```mermaid
sequenceDiagram
    participant S as 发送端发送流
    participant R as 接收端接收流／两槽环
    participant C as 接收端计算流

    S->>R: g0 写入 slot 0，发数据 signal
    R->>R: wait_signal，clone → local0
    R-->>S: clone 完发 credit 0（reuse_group）
    R-->>C: 记录 ready event；计算流等事件后消费 local0
    S->>R: g1 写入 slot 1，发数据 signal
    R->>R: wait_signal，clone → local1
    R-->>S: 发 credit 1
    S->>S: g2 进 staging，在发送流等 credit 0
    S->>R: g2 覆盖 slot 0（credit 到后才写）
    Note over R,C: local0 是独立存储，slot 0 覆盖不影响它
    R-->>S: 步末 ACK（此前消耗剩余 credit）
```

**面试讲稿（约 40 秒，重点指 `g2 → slot 0`）：**

> 长序列下每条消息一个注册槽太贵。我先只缩反向槽：g0 到了之后，接收流把它 clone 到普通张量 local0，clone 完就发一个 credit。反向计算读的是 local0，所以就算反向还没算完，发送端收到 credit 就可以让 g2 覆盖 slot 0。这里有两个不同的信号：数据 signal 回答「能读吗」，credit 回答「能覆盖吗」。两者走独立 communicator，否则接收端等数据的 wait_signal 会把 credit 信号消费掉。160K 下理论少注册 4.375 GiB/卡，但这版本在 128 卡实验中还未跑过 OOM。

**当前状态：** 代码已实现，小模型整步版 bitwise 一致；小环在 128 卡 160K 步末梯度收尾遇 `ncclCuMemAlloc` OOM，尚未验证正确性。

**Ring slots 追问清单**

**为什么不对前向也做环（copy-out 版）？前向大环能省显存吗？**

不能。整步版里 slot 本体就是 input_tensor：`recv()` 返回 `slot.detach()`，调度器把它存入 `input_tensors[model_chunk_id]`，反向执行到对应 microbatch 时才 pop。换成 copy-out 方案后，注册槽缩到 1 个，但每个 clone 出来的 `local` 张量同样要在 `input_tensors` 里活到自己的反向结束——峰值时刻同时存活的激活数量不变，只是存储类型从注册内存变成 allocator 管的普通内存。

调度器侧有随机访问证据：`input_tensor = input_tensors[model_chunk_id][microbatch_id - offset]`，按 microbatch 偏移索引而非顺序消费，克隆副本的存活窗口与整步版注册槽完全相同。前向没有反向梯度那种「下一个 kernel 立刻用掉」的时间局部性，clone 的存活期分布与注册槽一一对应。

allocator 视角反而更糟：注册内存不计入 `torch.cuda.max_reserved()`，整步版这部分显存对 allocator 是「隐形」的；换成 clone 后同等大小出现在 allocator 统计里。整卡 HBM 占用不变，`max_reserved` 上升，外加每条消息多一次本地拷贝。唯一收益是普通内存可被 allocator 碎片化复用，换不回等量峰值。结论：前向大环不减小峰值，对 OOM 无帮助，不做。

**为什么不前向也做环？**
前向激活的最后一个读者在反向重算，copy-out 换不回时间窗——槽要活到 step 很靠后才能释放，提前复用几乎没有收益，反而多了拷贝和副本显存。后续方向是把前向复用绑定到「最后一个反向消费者」的 event，而不是简单取模。

**credit 丢了或迟了会怎样？**
不会丢——`put_signal`/`wait_signal` 有序可靠。迟了的表现是发送流在等 credit 处停住（staging 已填好，远端旧槽等覆盖），属于背压而非死锁：接收端 `recv_stream` 的推进只依赖远端 `put_signal`，不依赖本卡计算流，不会形成循环等待。

**槽号会错位吗？**
双方各用本方向计数器取模，同一条有向边的消息序由调度保证一致，双方对第 i 条消息落在哪个槽天然达成一致，不需要在 payload 里传槽号。跨步错位靠步末补等残余 credit 再走 ACK 消除。开发中真踩过一次：越界检查原来无差别拦掉了环回绕，报 `recv slot capacity exceeded`，修成只在非环模式（`slot_limit=0`）才检查。

**R 为什么取 2？**
反向消费紧跟着到达，第二个槽已经足够把「等 credit」完全藏进下一条消息的 staging 拷贝之后；R 再大只增加注册显存和副本峰值，收益不涨。

**整步版和小环版怎么共存？**
同一个 `_Direction`，`slot_limit=0` 时取模表达式仍在但越界先报错，等于整步独占；`slot_limit>0` 才走 copy-out + credit 分支。前向永远是 `slot_limit=0` 路径；测试参数化覆盖两种模式 × PP2/PP4。

---

## 通信器隔离——为什么需要三个 group

NCCL 按 **communicator + peer** 消费 signal。同一 communicator、同一 peer 上的 signal 会互相消费——换一块缓冲区地址不会自动隔离。

| Group | 解决什么 | 什么时候建 |
|---|---|---|
| `pp_group` | 前向数据通知 + 前向步末 ACK | 总是存在 |
| `backward_group` | 反向数据通知 + 反向步末 ACK | PP=2 时额外建；PP>2 直接用 `pp_group` |
| `reuse_group` | 反向小环 credit | 仅 `backward_slots > 0` 时建 |

**为什么 PP=2 要单独建 `backward_group`？** 两个 rank A、B，A 的 `prev` 和 `next` 都是 B。A 既向 B 发前向激活，又向 B 发反向梯度。B 的反向 `wait_signal` 可能消费前向通知，在梯度写入之前就放行。独立 `backward_group` 让两种通知各看各的 signal 计数。

**为什么 PP>2 也要单独建 `reuse_group`？** A→B 是前向，B→A 是反向，但 credit 是 B 拷完梯度后发给 A，方向也是 B→A……不对，credit 是 **A 发送端等 B 接收端** 拷出后发来的许可，方向是 B→A；但在同一 `pp_group` 上，A 的 `wait_signal(credit)` 和 B 的 `wait_signal(前向数据)` 可能错误地互相消费。独立 `reuse_group` 彻底分开两种等待。

**面试一句话：** 「不是换缓冲区地址就自动隔离了，signal 是按 communicator+peer 计数的，所以需要独立 communicator。」

---

## 两个实现细节

### `record_stream` 在 `copy_` 之后

```python
# symmetric_p2p.py:87
with torch.cuda.stream(self.send_stream):
    self.staging.copy_(source)          # 先执行拷贝
    source.record_stream(self.send_stream)  # 再保活源存储
```

`record_stream` 在 stream 里插入一个 CUDA event；event 触发时，allocator 才允许回收这块存储。放在 `copy_` 之前，event 在 copy 命令之前进队、之前触发，allocator 可能在 copy 还没执行时就回收 `source`。放在之后，event 在 copy 之后触发，保活时间覆盖整段拷贝。

### `reuse_source` credit 信号是必要的，本地 CUDA event 不能替代

一次 `send` 涉及三个可能被复用的对象，安全保证来源各不相同：

| 对象 | 谁复用它 | 保证来源 |
|---|---|---|
| `staging`（发送端本地注册缓冲） | 发送端下一条消息 | stream 顺序：`copy_` 和 `put_signal` 在同一 `send_stream` 上串行，不需要额外信号 |
| `source` 的普通存储 | PyTorch allocator | `record_stream`：allocator 保活接口，不是等待原语 |
| 远端注册槽 `slots[i % R]` | 发送端覆盖，**读的人在另一张 GPU 上** | 必须 credit，本地 event 原理上做不到 |

**为什么本地 event 不行？** 假设在发送端用 `event = send_stream.record_event()` 记录「本次 put_signal 已提交」，然后复用时 `send_stream.wait_event(event)`。这个 event 捕捉的是「发送端提交完毕」，完全不反映接收端的状态。真正决定槽能否被覆盖的事件发生在接收端 GPU B：`recv_stream` 上的 `clone()` 完成那一刻。CUDA event 是**单设备构造**：B 的 `recv_stream` 上 record 的 event，A 的 `send_stream` 无法 wait——跨设备的 `stream.wait_event()` 不存在，不绕道 CPU 或 IPC handle 就做不到。

因此发送端本地 record 的任何 event，都无法捕捉「B 已经把 slot 0 拷走」这个事实。`put_signal(reuse_source)` 从 B 写入 A 预注册的小张量、A 的 `wait_signal` 轮询它——这在语义上就是「跨 GPU 的 event record + wait」，是本地 event 无法跨越设备边界时唯一的非阻塞等价实现。

注意：`staging` 的复用只靠 stream 顺序就安全，代码里也没有为它加任何信号；只有远端槽的复用才需要 credit。

### 信号缓冲区的值本身没有意义

`put_signal(src, hdl, peer)` 在底层做两件完全独立的事：

1. **DMA 拷贝**：把 `src` 的字节写入 peer 的 `hdl` 所指向的目标缓冲
2. **计数信号**：在 NCCL 内部的 signal counter 上递增，使对端的 `wait_signal` 可以解除阻塞

`wait_signal` 解除阻塞的条件是 **NCCL 内部计数器达到预期值**，与目标缓冲里存的具体数字无关。因此：

| 缓冲区 | 值有意义吗 | 为什么必须存在 |
|---|---|---|
| `ack_source` / `reuse_source` | 无关紧要，`.zero_()` 只是习惯性初始化 | 必须经过 `rendezvous` 注册，作为合法的 DMA 读源 |
| `ack_destination` / `reuse_destination` | 被 DMA 写入但从不被读回，值无意义 | 必须经过 `rendezvous` 注册，作为合法的 DMA 写目标；Python 变量本身是注册的生命周期锚点 |

整套 ACK/credit 协议靠的是 NCCL 内部的 signal 计数，而不是数据内容。`ack_source`、`ack_destination`、`reuse_source`、`reuse_destination` 这四个缓冲区存在的唯一理由是给 DMA 提供合法的注册地址——没有已注册的目标地址，`put_signal` 会触发非法内存访问。`src` 和 `hdl` 来自不同的 `rendezvous` 调用，这是刻意设计：两个邻居可以同时向你写 ACK，各自写各自的 `ack_destination`，互不干扰。

---

## 加速从哪里来：跨机双端 trace

在 16 卡 HybridEP MoE 代理的 PP3↔PP4 边，双边组 PP4 的主计算流在反向 cooldown 每步有 **16 次**等待跨机发送完成的 CUDA event 依赖（对应 `send 4→3`）。改单边后这组依赖消失，接收就绪依赖仍在。PP4 cooldown 墙钟均值 **650 → 573 ms**，计算流长空档 **98 → 81 ms/步**，CPU 提交反而略贵（4.36 → 5.00 ms/步）。

这是机制证据：**收益来自后续计算不再等发送完成**，不是 CPU 调用变快。不能用单 rank 阶段差给整步 9% 做完整分账。

负例同样重要：2 MiB 消息短测 −7.45%。接收侧有约 12 ms 空档，但关联 peer copy 只有约 7 µs——上游晚发才是主要现象。单边不能消除生产依赖，逐消息提交和 staging 也有成本。

---

## 显存怎么算

`M = (seq / CP) × MBS × hidden × mHC路数 × bytes_per_elem`

整步版注册槽和 staging 约 `2 × (GA×VPP + 1) × M`；反向 R 槽后约 `(GA×VPP + R + 2) × M`。

| 工作负载（GA8、VPP2、MBS1） | 每条消息 | 整步版注册 payload/rank | 反向 2 槽后（估算）|
|---|---:|---:|---:|
| Flash 16K / CP8 | 64 MiB | 2.125 GiB | 1.250 GiB |
| Flash 32K / CP8 | 128 MiB | 4.250 GiB | 2.500 GiB |
| Flash 160K / CP16 | 320 MiB | 10.625 GiB | 6.250 GiB |

注意：这是注册 payload 预算，不是 PyTorch `max_reserved` 也不是整卡峰值。重算和 optimizer offload 不能释放注册槽；小环额外引入 copy 张量和 credit 等待，可能补回部分节省。

---

## 性能实验和证据等级

统一口径：`双边平均步时 / 单边平均步时 − 1`，只切 transport，慢步不删除。

| 实验 | 结果 | 能用来说什么 |
|---|---:|---|
| 16 卡 HybridEP MoE 代理，PP8/VPP2 | +12.02% / +5.97%；均值 **+9.00%** | 两对正反序各 100 步，P95 均改善约 10%。最扎实的数字。 |
| 16 卡 Flash 六层原始前缀，真实宽度/专家数 | +3.100% / +3.075%；均值 **+3.09%** | 两对正反序各 100 步；保留 HashMoE、mHC、MTP；随机权重合成数据。 |
| 64 卡完整 43 层 Flash，FP8，32K | 正序 +10.57%；反序 −1.74% | 收益方向反转，不能宣称稳定加速。 |
| 64 卡完整 43 层 Flash，FP8，16K | +0.76%（短窗口）；−6.95%（长窗口） | 结论随窗口变号；仅用于说明「跑通」。 |
| 128 卡完整 43 层，160K / CP16 | 无有效加速结果 | 整步槽和小环均 OOM；双边 4 步通过。 |

**简历写法：** 「两台 H100、16 卡 HybridEP MoE 代理，正反序配对平均吞吐 +9.00%」。不要写成完整 DSv4-Flash 提升 9%。

**64 卡 32K 正反序为何结论相反：** 两轮双边基线相差 2.41 s（正序第 15 步达 31.74 s），单边均值相差仅 0.28 s。收益反转主要来自基线波动，不是单边的不稳定。

---

## 面试讲稿

### 60 秒版本

> 我做的是 Megatron 交错 1F1B 流水线的通信加速。双边 Send/Recv 有两条性能损耗路径：一是匹配依赖，如果接收方晚提交匹配操作，发送方可能被拖住；二是 SM 竞争，NCCL Send/Recv kernel 在 GPU 上运行、占用 SM，与它 overlap 的 GEMM 拿不到全量 SM，落到 wave 边界就产生性能悬崖。
>
> 我用 symmetric memory 给每条消息在接收端预注册一个 slot，发送端写完直接 put_signal，数据走 NVLink RMA 路径，不经过 GPU SM，overlap 的 GEMM 因此可以独占全部 SM。接收方只在消费点等这一条消息的 ready event。
>
> 难点在 slot 什么时候能覆盖：前向激活要活到反向重算，所以整步版每个 slot 独占一步，步末 ACK 后才复用。160K 时注册槽达 10 GiB/卡，于是实验性地把反向改成 2 槽、先 clone 出再发 credit。两个信号要走独立 communicator，否则 wait_signal 会互相消费。
>
> 结果：16 卡 MoE 代理正反序长测平均快 9%，双端 trace 确认了反向 cooldown 的发送等待消失；保留真实宽度的 Flash 六层前缀约快 3.1%。完整 Flash 32K 正反序结论不一致，160K 还未跑通单边。

### 加速实验讲稿（约 90 秒）

> 我把实验分成两部分：不开 profiler 跑吞吐，用短 trace 找原因。固定模型、输入、节点、rank 布局，只切 transport。为了避免顺序偏差，做了正反序配对；长测每组 100 步，去掉前 10 步预热，保留所有慢步。
>
> 证据最扎实的是两台 H100 上的 16 卡 HybridEP MoE 代理：两对分别提升 12.02% 和 5.97%，均值 9.00%。为了回答时间省在哪，我在跨机 PP3 和 PP4 两端抓 trace。双边时，PP4 反向排空每步有 16 次等待跨机发送完成的 CUDA event；改单边后，这组依赖消失，但接收就绪依赖还在。这个阶段墙钟从 650 ms 降到 573 ms，CPU 提交反而略贵。所以我能指给你看：收益来自反向计算不再等这些发送完成。
>
> 到 DSv4-Flash，用保留真实宽度、专家数、HashMoE 和 mHC 的六层前缀做长测，两对都快约 3.1%。再上完整 43 层、64 卡、32K，正序快 10.57%，反序慢 1.74%；正序双边有一次 31.74 秒的慢步，反序六个步都不到 22 秒，所以不把这组当作稳定加速。160K 受显存限制，没有有效吞吐结果。Flash 实验都是随机权重和合成数据，不是生产 SFT。

### 常见追问

**为何不直接取模覆盖前向槽？**
前向输出被消费一次不代表底层存储不再被引用。要等对应反向/重算的最后一个读者，且必须有远端明确的 credit；不能只根据本地调度索引推断。

**为何不把 4.375 GiB 写成实测优化？**
这是少注册的定长 payload；普通 copy 张量、NCCL 注册元数据和 workspace 可能补回峰值。实验还发生了 OOM，从未测到实际峰值下降。

**简历上能写 9% 吗？**
可以写「两台 H100、16 卡 HybridEP MoE 代理，正反序配对平均吞吐 +9.00%」。不要写成完整 DSv4-Flash 提升 9%。如果重点是 Flash，讲六层前缀的 +3.1%，说明完整 43 层跑通但收益尚不稳定。

**为什么小消息反而慢？**
2 MiB 消息短测里，接收端有约 12 ms 空档，但 peer copy 只有约 7 µs。上游晚提交才是主要现象；单边不能消除生产依赖，逐消息提交和 staging 也有成本。

**下一步优先做什么？**
对 32K 做重复独立配对并按阶段归因；验证反向小环正确性（bitwise）；实际权重和 SFT 收敛对照。

---

## 代码入口

| 文件 | 作用 |
|---|---|
| [`symmetric_p2p.py`](../../megatron/core/pipeline_parallel/symmetric_p2p.py) | Transport 核心：slot、signal、step fence |
| [`p2p_communication.py`](../../megatron/core/pipeline_parallel/p2p_communication.py) | begin/finish step；`_communicate` 分流 |
| [`schedules.py`](../../megatron/core/pipeline_parallel/schedules.py) | 调度器入口，step 生命周期管理 |
| [`parallel_state.py`](../../megatron/core/parallel_state.py) | backward_group / reuse_group 建组 |
| [`test_symmetric_p2p.py`](../../tests/unit_tests/pipeline_parallel/test_symmetric_p2p.py) | 整步槽及反向环的 loss 与梯度对照用例（PP2/PP4） |

实验配置与优化计划见[项目总结](README.md)，逐步数据见[计时表](step-times.csv)。
