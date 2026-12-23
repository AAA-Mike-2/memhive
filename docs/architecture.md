# MemHive 架构设计：主机内存 + 8GB 显存的“内存为中心”训练

> 口径修正（2026-12-23）：任务描述里的「1T 内存」在本机实测是 4 个卷合计约 1TB 的磁盘存储（C/D/E/F），主机物理内存只有 **31.1 GB**（可用 ~20 GB）。本文第 1–2 节按真实硬件修正，四层分层细节见 `docs/architecture_4tier.md`。

## 1. 一句话结论

小显存不是靠“把模型塞进显存”解决的，而是靠**把训练状态（参数 / 梯度 / AdamW 的 m、v / 可选 EMA）全部常驻主机内存，GPU 只当逐层计算器**解决的；主机内存也放不下时，再按 `docs/architecture_4tier.md` 把优化器与检查点下沉到跨卷 SSD。
8GB 显存决定的是“**一层能算多大**”，主机内存决定的是“**模型能有多大**”（32GB 下约 1.0–1.25B 参数的理论上限）。当前原型（3.28M 参数）已验证端到端正确性，但该规模下卸载只有成本（0.31x 全 GPU 吞吐），收益从“单层 bf16 权重 + 激活 > 显存”那一刻开始出现。

## 2. 三层资源分工

| 资源 | 放什么 | 大小口径 |
|---|---|---|
| 主机内存（31.1 GB，可用 ~20 GB） | fp32 主权重 P、梯度 G、AdamW 一阶/二阶矩 M/V、可选 EMA 影子权重 E、层间激活检查点 | `16 B/参数`（P+G+M+V），开 EMA 为 `20 B/参数`；m/v 下沉 SSD 后 `12 B/参数` |
| 显存（8GB） | 当前层 bf16 权重、当前层激活与重算中间量、少量 pinned 双缓冲 | 约 `24·d²` 字节权重（d_ff≈2.67d，含 qkvo + SwiGLU 三个矩阵）+ `O(B·T·d)` 激活 |
| 主机↔GPU 链路 | 每层权重 fp32→bf16 后异步拷贝，前向一次、反向一次 | 每步 `2 × P × 2 B × 2(前/反) = 8P` 字节（bf16 往返） |

### 容量预算（可直接代入）

- 主机可训练参数量：`P_max ≈ (RAM_可用 − 激活/缓冲) / 16`（开 EMA 除以 20）。
  - 32GB 机器约 20GB 可用：**约 1.25B 参数**（无 EMA），**约 1.0B 参数**（含 EMA），m/v 下沉 SSD 后理论上限 **约 1.67B**。
  - 经验上这类“主机内存训练”可行区间是 1B–100B 级（更大内存机器）；本项目原型仅 3.28M，容量结论是公式推算而非实测。
- 显存决定单层上限：`24·d² + 激活(B,T,d) ≤ VRAM_预算`。
  - 8GB 留 2GB 给激活/系统：`d ≈ sqrt(6e9/24) ≈ 15,800`；实际取 d=2048/4096 时单层 bf16 仅 0.10/0.40 GB。
- 结论：**8GB 显存对 ≤10B 级模型的逐层训练是够用的，瓶颈不在显存容量，而在主机↔设备带宽与逐层 kernel 启动开销。**

## 3. 数据流（单个训练步）

```
for micro-batch:
  # 前向：只保留每层输出激活 h_l（存主机内存），不留 GPU autograd 图
  h_0 = embed(x)                                  # 主机内存
  for l in 0..L-1:
      w_l = cast_bf16(master[l])                  # 可选：后台线程预取
      h_{l+1} = layer_forward(h_l, w_l)           # 无状态、no_grad
      h_{l+1}.cpu()                               # 卸载到主机
  # 反向：逐层重算 + autograd.grad，只拿当前层
  for l in L-1..0:
      out = layer_forward(h_l, w_l)               # 重算该层
      dh, g_w = autograd.grad(out, [h_l, w_l], dh)
      grad_master[l] += g_w.float().cpu()         # 累积到主机
  # 优化器：全部在主机 CPU 上
  adamw(master, grad, m, v);  ema_update()
```

关键不变量：
1. GPU 同时只持有一层的 bf16 权重与瞬态激活，显存占用与层数 L 基本无关；
2. 层间激活 `h_l` 以 bf16 常驻主机内存（`L·B·T·d·2` 字节），这是显存→内存的第二笔搬运；
3. 优化器状态与更新全在主机，不占显存；
4. EMA 影子权重 fp32 常驻主机，只在优化器步后原地更新，GPU 不参与。

## 4. 实测（本机 RTX 5060 Laptop 8GB，tiny shakespeare 字节级）

模型：vocab=256，d=256，4 层，d_ff=682，3.277M 参数，seq=64，batch=16，lr=3e-3，400 步，warmup 1 步剔除。

| 方案 | wall | tok/s | 峰值显存 | 验证 ppl（live / EMA） |
|---|---|---|---|---|
| 全 GPU fp32 基线 | 7.96 s | 51,447 | 160.9 MB | 训练 loss 5.5818→2.2839 |
| MemHive + prefetch + EMA0.99 | 25.37 s | 16,147 | 41.7 MB | 9.25 / 8.84 |
| MemHive 同步（无 prefetch） | 18.26 s | 22,435 | 41.7 MB | 9.25 / 8.84 |
| MemHive 无 EMA（prefetch） | 24.44 s | 16,759 | 41.7 MB | 9.25 / — |

- 阶段耗时（prefetch+EMA，400 步）：fwd 4.85 s、bwd 17.43 s、opt 1.86 s、h2d_wait 0.45 s。
- 1600 步扫描（warmup EMA）：live ppl 6.29；EMA 0.99 得 6.02，0.999/0.9999 得 6.07（warmup 调度把后两者钳制在同一轨迹，长 decay 的独立收益尚未验证）。

## 5. 已修复的正确性缺陷

原 `engine.py` 的交叉熵目标就是输入 token 本身（未做 next-token 平移），模型在学恒等复制。修复为 `logits[:, :-1]` 对 `x_ids[:, 1:]` 后，fp32 模式与全 GPU 参考逐步 loss 一致，3 步后参数最大差 1.3e-7；bf16 模式 loss 差 0.0018、参数差 0.0167（舍入预期）。

## 6. 已知限制与下一步

- 3.28M 参数的 fp32 五项状态仅 65.5MB，**尚未验证大容量优势**；需要真实大模型 + 内存占用审计。
- prefetch 线程版反而比同步版慢（25.4s vs 18.3s）：Python 线程竞争/GIL 与逐层小 kernel 开销盖过拷贝重叠；需要改为 CUDA event 拆账与单线程流水。
- 逐层调用 `torch.autograd.grad` 的 Python 开销大（bwd 17.4s 占大头）；下一步采用**无状态层模板 + 显式反向**（MegaTrain, arXiv:2604.05091），并让主机 Adam 与 GPU 反向按层重叠。
- 已落地无状态层模板的手工反向（见 6.2），单层前向+反向不再建 autograd 图；主机 Adam 与 GPU 反向重叠、CUDA event 预取仍待做。
- 缺少 ZeRO-Offload / 激活检查点对照、多 seed、同 token 对照。

## 6.1 深度扩展审计（8GB 显存下的交叉点）

固定 d=256、seq=64、batch=16、3 步，MemHive 同步模式 vs 全 GPU fp32（RTX 5060 Laptop 8GB）：

| 层数 | 参数 | fp32 状态 | 全 GPU 峰值显存 | MemHive 峰值显存 | MemHive RSS |
|---|---|---|---|---|---|
| 4 | 3.28M | 52.4 MB | 157.0 MB | 40.9 MB | 289 MB |
| 16 | 12.7M | 203.4 MB | 542.8 MB | 40.9 MB | 211 MB |
| 64 | 50.5M | 807.4 MB | 2086.2 MB | 40.9 MB | 872 MB |
| 128 | 100.8M | 1612.7 MB | 4144.0 MB | 40.9 MB | 1820 MB |
| 192 | 151.1M | 2418.0 MB | 6201.9 MB | 40.9 MB | 2848 MB |
| 256 | 201.5M | 3223.3 MB | 8259.7 MB | 40.9 MB | 3835 MB |

- MemHive 峰值显存恒为 **40.9 MB**，与层数无关（回归斜率 b≈0）；主机 RSS 随层数线性增长（约 15 MB/层，含参数+梯度+m+v+激活检查点）。
- 全 GPU 峰值显存线性增长（约 32 MB/层），在 **256 层（201.5M 参数）** 时达到 8259.7 MB，已超出 8GB 卡可用显存；MemHive 在该规模下仍只用 40.9 MB 显存 + 3.8 GB 主机内存。**交叉点在 ~230–256 层、约 180–200M 参数**（d=256 时），这就是“主机内存买模型规模”的实测证据（与 1TB 磁盘无关）。
- 注意：MemHive 在此规模的吞吐尚未测（大层数时逐层 Python 开销上升）。

## 6.2 无状态层模板 + 手工反向（MegaTrain 思路落地）

`memhive/layer_template.py` 提供 `layer_forward_ctx(x, w, cfg, cos, sin, mask)` 与
`layer_backward(dx_out, x, w, ctx, cfg)`：RoPE、RMSNorm、多头注意力（因果 mask）、
SwiGLU MLP 的前向中间量显式返回，反向全部用普通张量算子写成，不再调用
`torch.autograd.grad`、不保留 autograd 图。`MemHiveTrainer(..., manual_bwd=True)`
在逐层循环里走这条路径，`False` 保持原 autograd 路径；两种路径共用“每层一次
`torch.cat(...).cpu()`”的梯度回传（原逐 tensor `.cpu()` 每层多 ~1.7 ms 同步开销）。

**数值正确性**

| 精度 | dx | norm/wq/wk/wv/wo/norm2/w_gate | w_up/w_down |
|---|---|---|---|
| fp32（单层，对 autograd 参考） | 1e-7 | ≤3e-7 | 0 |
| bf16（单层） | 2.2e-3 | 2.7e-3–6.2e-3 | 0 |

**端到端吞吐**（d=256、4 层、seq=64、batch=16，`bench/test_manual_bwd.py`，auto/manual 交替测）

| 步数 | auto ms/step | manual ms/step | 加速 | 峰值显存 auto→manual | 末步 loss auto / manual |
|---|---|---|---|---|---|
| 30 | 35.42 | 30.57 | 1.16x | 41.7 → 52.7 MB | 3.158 / 3.153 |
| 200 | 31.17 | 26.98 | 1.16x | 41.7 → 52.7 MB | 2.464 / 2.535 |
| 400 | 31.56 | 27.14 | 1.16x | 41.7 → 52.7 MB | 2.322 / 2.346 |

- 400 步完整 `train_shakespeare.py`（EMA 0.99）：auto seed0 wall 13.53 s、val_live 2.2247 / EMA 2.1796；manual seed0 wall 11.81 s、val_live 2.2777 / EMA 2.1945；manual seed1 wall 11.82 s、val_live 2.2513 / EMA 2.1957；auto seed1 wall 13.83 s、val_live 2.2510 / EMA 2.2261。
- 质量差异（末步 loss 差 0.024，同 seed 参数差 0.49）来自 bf16 下反向顺序不同带来的舍入路径差异：fp32 单层逐张量误差 ~1e-7，轨迹差异中段最大 0.117、末段回落到 ~0.008；同量级差异在 auto 两个 seed 之间也存在（2.2510 vs 2.2247）。
- **30 seed 配对 ABBA 实验**（`bench/paired_ab.py`，400 步、bf16、无 EMA、seed 0–29、同初始化同 batch、按 seed 交替先 auto 后 manual 与反之，`results/paired_ab_pooled30.json`）：auto 中位 32.50 ms/step、manual 27.73 ms/step，**加速中位 1.172x，bootstrap 95% CI [1.160, 1.180]**；val_live 均值 auto 2.2251 / manual 2.2227，配对差（manual−auto）均值 −0.0024，**95% CI [−0.0156, +0.0106]**；manual 更好/持平/更差 = 15/4/11（|Δ|<0.005 记持平），单 seed 最大差 ±0.077。**非劣界 +0.02 nats 通过（CI 上界 0.0106 < 0.02），更严的 +0.01 nats 不通过**；质量不劣于 bf16 舍入噪声，但不能宣称逐位等价。
- 显存代价：手工反向把当前层的中间量（注意力权重、SwiGLU 激活等）显式留在 GPU，峰值从 41.7 MB 升到 52.7 MB（+11 MB，与层数无关）；层数/宽度扩展时该增量按单层激活大小增长，仍只与一层有关。
- 缩放：16 层 d=256 时 auto 117.55 → manual 109.38 ms（1.07x）；d=512/4 层 auto 64.93 → manual 57.58 ms（1.13x，峰值 73.7 → 96.1 MB）。当前瓶颈已回到 GPU 计算本身（16 层时 bwd_layer_autograd 65 ms 占 107 ms 中的大头），D2H/H2D 合计 ~15 ms 是下一块可压缩空间。
- `bench/breakdown.py` 给出逐阶段耗时；`bench/test_manual_bwd.py` 做单层 parity + 交替计时；`bench/train_shakespeare.py --manual_bwd` 跑完整训练；`bench/paired_ab.py --seeds 30 --steps 400` 做多 seed 配对非劣检验。

## 6.3 CUDA event 时间线：瓶颈是 GPU 反向计算，不是传输

ench/timeline.py 只在阶段边界记录 CUDA event（不在阶段中间 perf_counter 同步）。
**归因修正**：最初按区间右端命名，把 mark(bwd_layer) 之后到 mark(bwd_grad_d2h) 之间的
设备时间（即反向 kernel）错记成 wd_grad_d2h；正确归因是区间归属于区间左端的 mark
（该 mark 之后发起的 kernel 才落在区间里）。修正后 d=256、bf16、manual 反向、20 步中位：

| 阶段（mark 之后发起的 kernel） | 4 层 ms/step | 4 层占比 | 16 层 ms/step | 16 层占比 |
|---|---|---|---|---|
| bwd_layer（手工反向计算） | 14.02 | 41.9% | 50.99 | 46.3% |
| fwd_layer | 4.77 | 14.3% | 21.31 | 19.4% |
| bwd_w_h2d（权重回 GPU） | 3.23 | 9.7% | 8.80 | 8.0% |
| opt（主机 AdamW） | 3.01 | 9.0% | 10.98 | 10.0% |
| bwd_grad_d2h（梯度回主机） | 2.90 | 8.7% | 8.61 | 7.8% |
| fwd_w_h2d | 2.43 | 7.3% | 7.99 | 7.3% |
| fwd_act_d2h | 0.93 | 2.8% | 2.80 | 2.5% |
| bwd_head 1.61 / bwd_emb 0.71 / fwd_head 0.49 / fwd_emb 0.45 | 3.26 | 9.8% | 3.25 | 3.0% |
| wall/step | 33.43 | — | 110.13 | — |

- 4 层 auto 反向：bwd_layer 18.59（55.8%）、fwd_layer 4.39、opt 2.90、bwd_grad_d2h 2.36、bwd_w_h2d 2.08、fwd_w_h2d 1.64、bwd_head 1.47、fwd_act_d2h 0.64。
- 修正后的结论：**GPU 计算（bwd_layer+fwd_layer）占 56%（4 层）到 66%（16 层）**，传输合计（bwd_w_h2d+fwd_w_h2d+bwd_grad_d2h+fwd_act_d2h）4 层 9.49 ms（28.4%）、16 层 28.2 ms（25.6%）。传输是第二大项、不是最大项；bwd_w_h2d 在 16 层时 8.80 ms 最大，是双缓冲/预取的合理目标，但收益上限 ~8%，远低于先前误记的 45.7%。
- host_exposed = wall − device_total 为负（−1.1 ~ −4.6 ms）是口径差：wall 取中位数、device 取均值，不是真实负开销。
- 微基准（ench/grad_d2h_micro.py，单层 d256 梯度 1.573 MB / 9 张量，200 次中位，两种运行）：	orch.cat 本身 GPU event 仅 0.057 ms；cat+阻塞 .cpu().float() 的 GPU event 0.35–0.37 ms、wall 0.63–1.16 ms；**cat + non_blocking 写 pinned + event 等待 0.29–0.63 ms，位级等价**；独立 copy stream 与 0.54 ms matmul 重叠没有收益（0.62–0.73 ms）。→ 梯度拷贝不是主瓶颈，	orch.cat 开销可忽略；之前 _GradStager 收益小与此一致。

## 6.4 异步 pinned 梯度暂存（sync_grad=True）

engine.py 新增 _GradStager：每层反向结束把拼接后的梯度 copy_(non_blocking=True)
到 pinned 环形缓冲（4 槽）并记录 event；只有槽位复用或步末 lush() 才
synchronize 并累加到主机 fp32 梯度。

- **位级等价**：10 步后 9 个主权重/优化器状态张量 max |diff| = 0（ench/async_grad.py 内建检查）。
- **配对加速**（d=256、100 步、manual 反向、5 seeds、ABBA 交替、
esults/async_grad.json）：

| 配置 | sync ms/step（中位） | async ms/step（中位） | 中位加速 | val 差 |
|---|---|---|---|---|
| 4 层，prefetch 关 | 28.48 | 28.25 | 1.005x | 0 |
| 4 层，prefetch 开 | 37.43 | 35.64 | 1.046x | 0 |
| 16 层，prefetch 关 | 104.76 | 108.82 | 1.015x | 0 |
| 16 层，prefetch 开 | 141.98 | 136.56 | 1.038x | 0 |

- 结论：异步梯度暂存位级无损、收益 0.5–4.6%，与修正后的时间线一致——梯度拷贝只占 8–9%，不是瓶颈。峰值显存不变（54.2 / 56.3 MB）。
- 下一步优先级：① GPU 反向计算本身（手工反向已较 autograd 快 1.172x，占比仍 42–46%）——单层手动反向里逐算子分解（attention 用 SDPA？RMSNorm 融合？SwiGLU 融合？）；② 16 层 bwd_w_h2d 8.80 ms 的权重双缓冲；③ 主机 AdamW 3–11 ms（numpy/BLAS 多线程或与 GPU 计算重叠）。Triton 融合（d5875:0）暂缓（本机无 triton 发行版）。

## 6.5 CUDA Graph 重放单层手工模板：位级无损，端到端 1.44–1.69x

按 GPU 算子优化专家建议（d6223:0），先证明 bwd_layer 是 launch 受限还是算力受限，再决定是否 capture。

- **逐算子 CUDA event 拆账**（`bench/layer_bwd_ops.py`，单层 d256、batch16、seq64、manual 反向、200 次中位）：eager wall 1.439 ms（无 mark 基线），其中 rope_bwd 0.359（19.1%）、norm1_bwd 0.279（14.8%）、norm2_bwd 0.225（12.0%）、mlp_swiglu_bwd 0.172（9.2%）、attn_dq_dk 0.154（8.2%）、attn_dp_dv 0.124、mlp_dw_gate_up 0.102、attn_dw_qkv 0.097、attn_dh 0.091、mlp_dw_down 0.082、attn_softmax_bwd 0.081、mlp_dh2 0.078、attn_dw_o 0.070、mlp_dg 0.055、attn_da 0.041。**带 event mark 的 eager 是 1.880 ms、device 1.840 ms、launch gap 0.040 ms**；即 Python/dispatcher 的纯启动间隙很小，但每个小算子之间的 event/同步把 GPU 拖慢了约 0.44 ms（约 23%）——这是小张量下 launch/调度开销的直接证据（不是 GPU 算力）。
- **CUDA Graph 单层 backward**：`bench/layer_bwd_ops.py` 把整个手动反向 capture 成一张 graph，eager 1.439 ms → replay 0.441 ms（3.26x）；`bench/graph_layer.py` 把 `forward_ctx + backward` 一起 capture：eager 2.352 ms → replay 0.664 ms（3.54x），改变静态输入后 replay 与 eager 逐位相同（dx、全部参数梯度 rel 0.00e+00）。
- **接入训练器**：`engine.py` 新增 `_LayerGraph`（静态缓冲 x/dx2/wflat/wpin，`run(h_in_cpu, dh, w_host)` 先拷贝新输入再 `graph.replay()`，返回 `(dx, flat_grads)`；捕获前在旁路流 warmup）；`MemHiveTrainer(..., cuda_graph=True)`，首次 `train_step` 按 `idx.shape[1]` 建图，每层调用一次 `_graph.run`；`train_shakespeare.py --cuda_graph`。图路径与 prefetch 互斥（权重经 pinned 缓冲同步拷贝），与 `async_grad` 兼容。
- **配对 A/B**（`bench/graph_ab.py`，d256、batch16、seq64、manual 反向、100 步、5 步 warmup、ABBA 交替、`results/graph_ab_L4.json` / `graph_ab_L16.json`）：

| 配置 | eager ms/step（中位） | graph ms/step（中位） | 中位加速 | 逐 seed 范围 | val 差 | 10 步后主权重 max\|diff\| |
|---|---|---|---|---|---|---|
| 4 层，6 seeds | 33.23 | 21.22 | **1.572x** | 1.440–1.596x | 0 | 0（7 张量） |
| 16 层，4 seeds | 111.46 | 67.22 | **1.675x** | 1.596–1.689x | 0 | 0（19 张量） |

- 峰值显存还略降（4 层 96.8 → 94.9 MB；16 层 88.3 → 86.4 MB），因为 graph 捕获后不再持有临时分配。
- 结论：**CUDA Graph 是本项目迄今最大的端到端加速**（手工反向 1.17x → 再叠 graph 到 1.57–1.67x），位级无损、无质量代价。下一步：把 graph 扩展到更多层（多 layer 一张图？目前每层一张图、每层一次 replay + 拷贝）与 head/embedding 的 autograd 段，以及把 graph 与 `async_grad`/权重预取一起测。
- 复现：`python bench/layer_bwd_ops.py --iters 200`、`python bench/graph_layer.py --iters 200`、`python bench/graph_ab.py --seeds 6 --steps 100 --layers 4`、`python bench/train_shakespeare.py --manual_bwd --cuda_graph --steps 100`。

## 7. 参考

- MegaTrain, arXiv:2604.05091（主机内存存状态、逐层流式、双缓冲、无状态层模板）
- Horizon-LM, arXiv:2602.04816（已撤稿，仅作反例：吞吐/显存报告须可复现）
- ZeRO-Offload, https://www.deepspeed.ai/tutorials/zero-offload/
- EMA: arXiv:2411.18704；BEMA: arXiv:2508.00180
