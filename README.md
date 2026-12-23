# MemHive — 内存中心的小显存训练架构

面向 **8GB 显存 + ~32GB 主机内存 + 4×~200GB SSD** 的小电脑：训练状态常驻主机内存，GPU 只做逐层流式计算，优化器与检查点可下沉到跨卷 SSD。
核心结论：**8GB 显存决定“一层能算多大”，32GB 内存决定“模型能有多大”，4 个卷决定“能存多少检查点/能卸载多少优化器状态”。**
> 口径修正：用户说的「1T 内存」在本机实测是 4 个卷合计约 1TB 的磁盘存储（C/D/E/F），主机物理内存为 31.1 GB。旧的「1TB 主机内存」容量推算已按 `docs/architecture_4tier.md` 修正。

## 1. 架构

| 资源 | 放什么 | 大小口径 |
|---|---|---|
| 主机内存（31.1GB，可用 ~20GB） | fp32 主权重 P、梯度 G、AdamW m/v（默认）、可选 EMA 影子权重、层间激活 | `16 B/参数`（开 EMA `20 B/参数`）；m/v 下沉 SSD 后 `12 B/参数` |
| 显存（8GB） | 当前层 bf16 权重 + 当前层激活/重算中间量 + 小 pinned 缓冲 | 单层权重约 `24·d²` 字节（d_ff≈2.67d）+ `O(B·T·d)` 激活 |
| 主机↔GPU | 每层 fp32→bf16 后 H2D，前向一次、反向一次 | 每步约 `8P` 字节 |
| SSD（4 卷，C 为系统盘只读） | 跨卷分片检查点 shard + manifest、磁盘 memmap 的 AdamW m/v、冷数据 | 单卷 seq 写 ~1.5GB/s、读 ~4GB/s；E+F 跨卷保存 1.4–1.5x |

单个训练步：
1. 前向：逐层从主机内存取一层 bf16 权重，`no_grad` 计算，层输出 `h_l` 卸载回主机（不留 GPU autograd 图）；
2. 反向：逆序逐层重算该层取 `dh` 与该层梯度，梯度累加到主机 fp32；默认 `torch.autograd.grad`，`manual_bwd=True` 走无状态层模板的手工反向（不建 autograd 图，见 2.1）；
3. 优化器：AdamW 全部在主机 CPU 上更新，可选 EMA 影子权重（`d=min(decay,(1+t)/(10+t))`）。

容量公式：
- 32GB 机器约 20GB 可用 → 无 EMA 约 **1.25B 参数**（`20GB/16B`），含 EMA 约 **1.0B 参数**（公式推算，原型未实测到该规模）；把 AdamW m/v 下沉 SSD（12 B/参）后理论上限约 **1.67B**。
- 8GB 留 2GB 给激活/系统 → 单层 `d` 上限约 15,800（理论），d=2048/4096 时单层 bf16 仅 0.10/0.40 GB。

## 2. 实测（RTX 5060 Laptop 8GB，tiny shakespeare 字节级）

模型：vocab=256，d=256，4 层，d_ff=682，3.277M 参数，seq=64，batch=16，lr=3e-3，400 步。

| 方案 | wall | tok/s | 峰值显存 | 验证 ppl（live / EMA） |
|---|---|---|---|---|
| 全 GPU fp32 基线 | 7.96 s | 51,447 | 160.9 MB | 训练 loss 5.5818→2.2839 |
| MemHive + prefetch + EMA0.99 | 25.37 s | 16,147 | 41.7 MB | 9.25 / 8.84 |
| MemHive 同步（无 prefetch） | 18.26 s | 22,435 | 41.7 MB | 9.25 / 8.84 |
| MemHive 无 EMA（prefetch） | 24.44 s | 16,759 | 41.7 MB | 9.25 / — |

阶段耗时（prefetch+EMA，400 步）：fwd 4.85 s、bwd 17.43 s、opt 1.86 s、h2d_wait 0.45 s。
1600 步全 GPU 基线：34.14 s、47,991 tok/s、峰值显存 160.9 MB；MemHive 107.02 s、15,309 tok/s、41.7 MB。

### 深度扩展审计（d=256，seq=64，batch=16，3 步）

| 层数 | 参数 | fp32 状态 | 全 GPU 峰值显存 | MemHive 峰值显存 | MemHive RSS |
|---|---|---|---|---|---|
| 4 | 3.28M | 52.4 MB | 157.0 MB | 40.9 MB | 289 MB |
| 16 | 12.7M | 203.4 MB | 542.8 MB | 40.9 MB | 211 MB |
| 64 | 50.5M | 807.4 MB | 2086.2 MB | 40.9 MB | 872 MB |
| 128 | 100.8M | 1612.7 MB | 4144.0 MB | 40.9 MB | 1820 MB |
| 192 | 151.1M | 2418.0 MB | 6201.9 MB | 40.9 MB | 2848 MB |
| 256 | 201.5M | 3223.3 MB | 8259.7 MB | 40.9 MB | 3835 MB |

- MemHive 峰值显存恒为 **40.9 MB**，与层数无关（回归斜率≈0）；RSS 线性增长（约 15 MB/层）。
- 全 GPU 峰值显存线性增长（约 32 MB/层），256 层时 8259.7 MB 已超 8GB 卡可用显存。
- **交叉点在约 230–256 层、180–200M 参数（d=256）**——这就是“主机内存买模型规模”的实测证据（与 1TB 磁盘无关；32GB 内存下该规模 RSS 仅 3.8GB）。

### EMA 配对多 seed（同初始化、同 token，800/1600 步）

1600 步、warmup 调度、3 seeds 平均 ppl：live 6.655；decay 0.99 → 6.307（−0.348）；0.999/0.9999 → 6.332（−0.322，warmup 把两者钳制在同一轨迹）。
800 步、无 warmup、3 seeds 平均：decay 0.99 → 7.486（live 7.888，−0.402）；decay 0.999 → 10.510（+2.622，随机初始化残留导致严重滞后）。

## 3. 正确性

原 `engine.py` 的交叉熵目标就是输入 token 本身（未做 next-token 平移），模型实际在学恒等复制。修复为 `logits[:, :-1]` 对 `x_ids[:, 1:]` 后：
- fp32 与全 GPU 参考逐步 loss 完全一致，3 步后参数最大差 1.3e-7；
- bf16 模式 loss 差 0.0018、参数差 0.0167（舍入预期）。

## 4. 文件

- `memhive/model.py`：模型定义（RMSNorm + RoPE + 因果自注意力 + SwiGLU）
- `memhive/engine.py`：MemHiveTrainer（主机 fp32 主权重/梯度/AdamW/EMA、逐层 bf16 前向与重算反向、可选双缓冲预取、流式 eval_loss）
- `memhive/storage.py`：Tier-2 存储层（跨卷分片检查点 `save_checkpoint/load_checkpoint` + sha256 校验 + 原子 manifest、`DiskOptimizerState` 跨卷 memmap 优化器状态）
- `bench/ckpt_bench.py` + `bench/disk_bw.py`：检查点正确性/跨卷加速基准、磁盘带宽基准
- `bench/quant_opt_test.py` + `results/quant_opt_test.json` + `results/quant_opt_L16.json`：8-bit 块量化磁盘优化器（`QuantizedDiskOptimizerState`，`MemHiveTrainer(..., disk_optim_quant=True)`）与 fp32 对照；落盘体积 4x 更小，质量持平，每步量化开销 +46–178 ms
- `docs/architecture_4tier.md`：四层存储架构（8GB VRAM + 32GB RAM + 4 卷 SSD）
- `bench/train_shakespeare.py`：端到端训练 + 全 GPU 基线
- `bench/scaling.py`：深度/显存/内存扩展审计
- `bench/ema_paired.py`：配对多 seed EMA 对照
- `docs/architecture.md`：完整架构文档
- `memhive/agency.py` + `bench/train_agency.py` + `docs/agency.md`：时钟驱动内部动力学与能动性（ClockStream）
- `memhive/clockdiag.py` + `bench/calibrate_clock.py` + `docs/clock_conditioning.md`：时钟条件依赖度 C 的校准套件（三档已知信息量 HMM + 精确真值 MI + 置换/边缘基线）
- `bench/check_counterfactual.py`：动作反事实检查
- `memhive/emotion.py` + `bench/emotion_test.py` + `bench/emotion_compare.py`：权重级情绪条件化原型（机制验证，尚未接入训练）
- `bench/audit_emotion_time.py` + `docs/emotion_time_audit.md`：情绪与时间（时钟）模块诊断：数值/因果证据、API 故障、绝对时间外推失效点与接入缺口（v2 修复已回填）
- `bench/test_clock_regression.py` + `results/agency_clock_agency_v2.json`：时钟漂移修复（`clock_drift=False` 默认周期安全、`config_from_checkpoint()` 兼容旧 ckpt）；v2 val CE 2.2926，offset 0–50000 不变
- `results/`：原始结果 JSON 与日志

## 5. 运行

```powershell
$env:PYTHONPATH="D:\DeepSeek对话\memhive_repo"
python bench\train_shakespeare.py --steps 400 --batch 16 --seq 64 --ema 0.99 --manual_bwd
python bench\test_manual_bwd_parity.py
python bench\test_manual_bwd.py --steps 400
python bench\breakdown.py --steps 20
python bench\scaling.py --layers_list 4 16 64 128 256 --steps 3
python bench\ema_paired.py --steps 1600 --seeds 0 1 2 --decays 0.99 0.999 --warmup
# Tier-2：跨盘检查点 + 磁盘优化器（E/F 为临时目录；C 盘不写）
python bench\train_shakespeare.py --layers 4 --batch 8 --steps 100 --ema 0.99 --manual_bwd --cuda_graph --disk_optim E:/memhive_bench_tmp/opt,F:/memhive_bench_tmp/opt --disk_optim_name run1 --ckpt_dir results/ckpt_run --ckpt_volumes E:/memhive_bench_tmp/ckpt,F:/memhive_bench_tmp/ckpt --ckpt_every 50 --ckpt_shard_mb 16
python bench\ckpt_bench.py --layers 64 --d 256 --shard-mb 16 --reps 2 --out results/ckpt_bench_L64.json
```
依赖：Python 3.12、PyTorch 2.11（CUDA）、psutil。

## 6. 已知限制

- 3.28M 参数下卸载只有成本（0.31x 全 GPU 吞吐）；收益从模型超出显存（约 180–200M 参数）开始。
- prefetch 线程版反而比同步版慢（25.4s vs 18.3s）：GIL 与逐层小 kernel 开销盖过拷贝重叠；需改 CUDA event 拆账与单线程流水。
- 逐层 `autograd.grad` 的 Python 开销大（bwd 占大头）；下一步是**无状态层模板 + 显式反向**（MegaTrain, arXiv:2604.05091）与**主机 Adam 与 GPU 反向按层重叠**。
- 尚未做 ZeRO-Offload / 激活检查点对照、多 seed 交叉配对。

### 2.1 无状态层模板 + 手工反向（已落地）

`memhive/layer_template.py` 用普通张量算子显式写出 RoPE / RMSNorm / 因果注意力 / SwiGLU MLP 的反向，单层前向+反向不再建 autograd 图；`MemHiveTrainer(..., manual_bwd=True)` 启用。两条路径共用“每层一次 `torch.cat(...).cpu()`”的梯度回传（原逐 tensor `.cpu()` 每层多 ~1.7 ms 同步）。

| 指标 | auto（autograd.grad） | manual（手工反向） |
|---|---|---|
| 400 步 ms/step（d256/4L） | 31.56 | 27.14（1.16x） |
| 400 步 wall（EMA0.99, seed0） | 13.53 s | 11.81 s |
| 峰值显存 | 41.7 MB | 52.7 MB |
| 400 步 val_live / EMA（seed0） | 2.2247 / 2.1796 | 2.2777 / 2.1945 |
| 单层 fwd+bwd（bench/manual_bwd.py, 60 iters） | 5.114 ms | 2.194 ms（2.33x） |
| fp32 单层梯度相对误差 | — | dx 6.2e-8，参数 ≤3.3e-7 |

- 加速 1.07–1.16x（16 层 1.07x、d=512 1.13x、d=256/4 层 1.16x）；瓶颈回到 GPU 计算本身。
- 质量差异是 bf16 舍入路径差异：**30 seed 配对 ABBA**（400 步、同初始化同 batch、交替运行顺序）中位加速 1.172x（95% CI [1.160, 1.180]），val_live 配对差均值 −0.0024、95% CI [−0.0156, +0.0106]，manual 更好/持平/更差 15/4/11；**非劣界 +0.02 nats 通过、+0.01 不通过**，不能宣称逐位等价。结果见 `results/paired_ab_pooled30.json`。
- 回归测试：`python bench\test_manual_bwd_parity.py`（fp32 单层 <1e-5 断言）；逐阶段耗时：`python bench\breakdown.py`；端到端对照：`python bench\test_manual_bwd.py --steps 400`；多 seed 配对：`python bench\paired_ab.py --seeds 30 --steps 400`。
- 已弃用路径：`D:\DeepSeek对话\memhive` 旧目录；当前仓库与数据在 `D:\DeepSeek对话\memhive_repo`。

### 2.2 时间线归因修正：瓶颈是 GPU 反向计算，不是传输
- ench/timeline.py 用 CUDA event 在阶段边界拆账（不中途同步）。归因修正后（区间属于左端 mark，之前误把反向 kernel 记成 bwd_grad_d2h），d256/4 层 manual、20 步中位：wall 33.43 ms/step，**bwd_layer 14.02（41.9%）、fwd_layer 4.77（14.3%）**、bwd_w_h2d 3.23、opt 3.01、bwd_grad_d2h 2.90、fwd_w_h2d 2.43、fwd_act_d2h 0.93；16 层 manual wall 110.13 ms，bwd_layer 50.99（46.3%）、fwd_layer 21.31（19.4%）、opt 10.98、bwd_w_h2d 8.80、bwd_grad_d2h 8.61、fwd_w_h2d 7.99、fwd_act_d2h 2.80。传输合计 28.4%（4 层）/ 25.6%（16 层），GPU 计算占 56%/66%。
- 微基准 ench/grad_d2h_micro.py（单层 1.573 MB / 9 张量）：cat 的 GPU event 0.057 ms；cat+阻塞 .cpu() wall 0.63–1.16 ms；cat + non_blocking 写 pinned + event 等待 0.29–0.63 ms 且位级等价；独立 copy stream 与 0.54 ms matmul 重叠无收益。
- engine.py _GradStager（sync_grad=True，4 槽 pinned 环形缓冲）：位级无损，5 seed ABBA 配对 4 层 1.005x–1.046x、16 层 1.015x–1.038x，val 完全相同，峰值显存不变。收益小符合修正后的瓶颈结构。
- 下一步优先级：① GPU 反向计算本身（手工反向已 1.172x，仍占 42–46%）——分解单层手动反向逐算子（attention SDPA、RMSNorm/SwiGLU 融合）；② 16 层 bwd_w_h2d 8.80 ms 的权重双缓冲；③ 主机 AdamW 3–11 ms 用 numpy/BLAS 或与 GPU 计算重叠。Triton 融合（d5875:0）暂缓（本机无 triton 发行版）。

### 2.3 CUDA Graph 重放单层手工模板：位级无损，端到端 1.57–1.67x（迄今最大加速）
- 逐算子 CUDA event 拆账（`bench/layer_bwd_ops.py`）：单层 eager 1.439 ms，最大项 rope_bwd 0.359、norm1 0.279、norm2 0.225、mlp_swiglu 0.172；带 mark 时 launch gap 仅 0.040 ms，但小算子调度拖慢约 23% → 证明是 launch/调度受限而非算力受限。
- 单层 backward graph：eager 1.439 → replay 0.441 ms（3.26x）；`forward_ctx+backward` 一张图：2.352 → 0.664 ms（3.54x），改静态输入后 replay 与 eager 逐位相同。
- `engine.py` 新增 `_LayerGraph` + `MemHiveTrainer(cuda_graph=True)`，`train_shakespeare.py --cuda_graph`；每层一次 replay + 拷贝，静态输入 x/dx2/wflat，捕获前旁路流 warmup。
- 配对 A/B（`bench/graph_ab.py`，100 步，ABBA）：4 层 eager 33.23 → graph 21.22 ms（**1.572x**，6 seeds 范围 1.440–1.596）；16 层 111.46 → 67.22 ms（**1.675x**，4 seeds 1.596–1.689）；10 步后主权重 max|diff|=0（7/19 张量），val 完全相同，峰值显存还略降（96.8→94.9 / 88.3→86.4 MB）。


## 7. 参考

- MegaTrain, arXiv:2604.05091（主机内存存状态、逐层流式、双缓冲、无状态层模板）
- Horizon-LM, arXiv:2602.04816（已撤稿，反例：吞吐/显存报告须可复现）
- ZeRO-Offload, https://www.deepspeed.ai/tutorials/zero-offload/
- EMA: arXiv:2411.18704；BEMA: arXiv:2508.00180

## 8. 容量规划、第一版小模型与本地交互服务（2026-12-23 新增）

### 8.1 容量规划器 `memhive/planner.py`
- 输入本机实测资源（RAM/VRAM/磁盘卷），输出每个训练状态张量的放置位置（VRAM/RAM/SSD）、可装下的最大参数量、E/F 训练盘分配与瓶颈估计。
- `python -X utf8 -m memhive.planner --json results\capacity_plan_EF.json`
- 当前模型（d=384, 8 层, 6 头, ff=1024, vocab=4096, seq=256, batch=32）：17.308M 参数，VRAM 估计 268.9MB / 实测峰值 639MB，RAM 估计 1.76GB / 实测 RSS ~2.9GB；E+F 400GB 中本模型只用 3.7GB，余 396.27GB。理论上限（公式推算未实测）：全 RAM 无 EMA ~1.04B 参数、开 EMA ~832M、m/v 下沉 int8 ~1.39B。详见 `docs/capacity_plan_EF.md`。

### 8.2 第一版小模型（TinyStories 语料，17.3M 参数）
- 训练脚本 `bench/train_tinystories.py`，产物在 `results/run2/`：`ckpt_best.pt`、`ckpt_final.pt`、`tokenizer.json`、`valid_tokens.bin`、`train_part3.log`。权重文件较大（各 132 MB）不入 git。当前最佳 `ckpt_best.pt`（sha256 `c6ae748383cbcf9ea0a74806ff3c1d237561124d138449f6f080c7431c725ff1`，step 17650，val_ema 1.3956）已作为资产发布在 GitHub Release [`model-v1-17m`](https://github.com/AAA-Mike-2/memhive/releases/tag/model-v1-17m)；`ckpt_final.pt` 是 300 步探针产物（step 8450，val_ema 1.4849，sha256 `b63cd984c8996c9ce2da956155c85c147e6e6c71ac7b6d14f837c763e7861df8`），仅本地保留、未上传。
- 配置：vocab=4096、d=384、8 层、6 头、ff=1024、seq=256、batch=32、lr=6e-4、EMA 0.99、manual_bwd + cuda_graph。实测 ~50k tok/s、峰值显存 639MB、RSS ~2.9GB。
- 验证集 loss（val_ema）：step4000 1.5777 → 5000 1.5721 → 6000 1.5374 → 7000 1.5123 → 7500 1.5021 → 8150 1.4765 → 10400 1.4829 → 11400 1.4659 → 12400 1.4487 → 13400 1.4343 → 14400 1.4241 → 17400 1.3974 → **17650 1.3956（当前最佳，`ckpt_best.pt`）**。训练在 step 17700 被暂停（用户要求先暂停所有训练），LR 已按余弦从 6e-4 退火到 7.99e-5；`train_part3.log` 末行即 step 17700。`train_result.json` 是 300 步探针（8150→8450，val_ema 1.4849）的产物，不是最终结果。
- **内存泄漏教训（已修复）**：`MemHiveTrainer` 的主权重是普通主机张量，但用 `tr.emb.copy_(base.tok_emb.weight)` 从 `nn.Module` 参数（requires_grad=True）拷贝初始化时，PyTorch 会把 destination 的 requires_grad 翻成 True，之后每步建 autograd 图、CPU 内存每步涨 ~80MB，最终在 `_adamw(self.head, ...)` 分配 6MB 时 OOM（step 7350）。修复：`memhive/engine.py` 构造后对 `emb/head/normf/flat_params` 调 `requires_grad_(False)`；`bench/train_tinystories.py` 的初始化拷贝包 `torch.no_grad()` 且 `.detach()`。复测 RSS 稳定在 1.7GB 左右（150 步无增长）。诊断脚本 `bench/leak_probe.py`、`bench/mem_probe2-4.py`。

### 8.3 本地交互服务 `memhive/server.py`
- FastAPI 单页聊天（暗色 UI，温度/top-k/top-p/max_new/seed 控件，SSE 逐 token 流式），带 KV cache 推理（`memhive/infer.py`，`use_cache=True` 默认）。
- 启动：
  ```powershell
  $env:PYTHONPATH="D:\DeepSeek对话\memhive_repo"
  python -X utf8 -m memhive.server --ckpt results\run2\ckpt_best.pt --tok results\run2\tokenizer.json --port 7860
  ```
- 接口：`GET /api/info`（参数/步数/val/设备/显存）、`POST /api/generate`（JSON `{prompt, max_new, temperature, top_k, top_p, seed}`，返回 `text/event-stream`，事件 `{"token": ...}` 与 `{"done": true, "n_new", "elapsed_s", "tok_s"}`）。
- 冒烟 `bench/server_smoke.py`：120 tokens / 7.43s ≈ 16.1 tok/s（含首 token 前 ~5.4s 的模型/KV 预热），文本通顺。
- 注意：服务启动时加载指定 ckpt，训练更新后需重启服务指向新 `ckpt_best.pt`；训练与推理同时跑会争用内存/显存（训练 639MB + 推理 35MB 显存，RSS 各 2–3GB）。
