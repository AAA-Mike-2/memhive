# MemHive 四层存储架构：8GB 显存 + 32GB 内存 + 4×~200GB 盘的小电脑训练

> 口径修正：任务描述里的「1T 内存」在本机实测是 **4 个卷合计约 1TB 的磁盘存储**（C/D/E/F 各 ~200–300GB），
> 主机物理内存只有 **31.1 GB**（可用 ~20 GB），GPU 为 RTX 5060 Laptop **8151 MiB**。
> 本文按真实硬件重画资源分层；旧的 `docs/architecture.md` 中「1TB 主机内存」的容量推算均按此修正。

## 1. 一句话结论

小电脑上训练小模型不靠「塞进显存」，而是按带宽/容量把训练状态分四层摆放，让每层只干自己最擅长的事：

| 层 | 硬件 | 容量（本机） | 放什么 | 带宽（实测/量级） |
|---|---|---|---|---|
| Tier 0 | GPU VRAM | 8.0 GB | 当前层 bf16 权重、当前层激活与手工反向中间量、CUDA Graph 静态输入、少量 pinned 缓冲 | TB/s 级，单层计算 |
| Tier 1 | 主机 RAM | 31.1 GB（可用 ~20 GB） | fp32 主权重 P、梯度 G、AdamW m/v（默认）、EMA 影子权重、层间激活检查点 | ~50–100 GB/s（H2D 走 PCIe ~10–20 GB/s） |
| Tier 2 | SSD（跨卷） | D/E/F 各 ~170–200 GB 可用（C 为系统盘，不写） | 分片检查点 shard、磁盘备份的 AdamW m/v（numpy memmap）、OS 页缓存热数据 | 单卷 seq 写 1.49 GB/s、读 4.0 GB/s；E+F 聚合写 ~0.63–0.64 GB/s（含 fsync） |
| Tier 3 | 冷存储 | 4 卷剩余空间 | 原始数据集/中间语料、历史检查点归档 | 同 Tier 2 |

**分层原则**：容量与持久性往下放，带宽敏感的计算往上放；跨层只传「一层」的东西，显存占用与层数无关。

## 2. 本机实测硬件（2026-12-23）

- RAM：31.1 GB，可用 ~20.1 GB；pagefile 54.2 GB。
- GPU：NVIDIA GeForce RTX 5060 Laptop GPU，8151 MiB。
- 磁盘（`Get-PSDrive`）：C 300.0 GB（26.9 GB free，系统盘，**只读不写**）、D 215.0 GB（168 GB free，工作区）、E 218.9 GB（200.5 GB free）、F 218.8 GB（176.8 GB free）。均为 fixed NTFS。
- 物理盘数/介质类型：CIM/WMI/Get-PhysicalDisk 均「拒绝访问」，无法确认；下文按「4 个卷」而非「4 块物理盘」表述。

## 3. 容量预算（按 32GB RAM 修正）

每参数状态：P+G+M+V = 16 B；开 EMA 20 B；若 m/v 走磁盘 memmap 则 RAM 只留 P+G+EMA = 12 B。

| 预算 | 公式 | 结果 |
|---|---|---|
| Tier 1 全状态（16 B/参） | 20 GB 可用 / 16 | ~1.25 B 参数（理论） |
| Tier 1 开 EMA（20 B/参） | 20 GB / 20 | ~1.0 B 参数（理论） |
| Tier 1 + Tier 2 优化器（12 B/参，m/v 在 SSD） | 20 GB / 12 | ~1.67 B 参数（理论） |
| Tier 0 单层上限 | `24·d² + O(B·T·d) ≤ 显存预算` | 留 2GB 给激活/系统时 d 理论上限 ~15,800；实际 d=2048/4096 单层 bf16 仅 0.10/0.40 GB |
| Tier 2 检查点 | 每参 16 B（P+G+M+V）+ EMA 4 B，跨卷分片 | 100M 参数 ≈ 1.6–2.0 GB；本机 64 层 812 MB 双卷保存 0.91 s |

> 结论：32GB RAM 的机器适合**数十万到十亿参数级**小模型的逐层训练；「8GB 显存」决定单层上限，不是模型上限；
> 真正的瓶颈是 PCIe 主机↔设备带宽与逐层 kernel 启动开销（见 §6）。

## 4. 四层数据流（单个训练步）

```
Tier 0 (GPU)                 Tier 1 (RAM)                     Tier 2 (SSD, 跨卷)
─────────────────────────────────────────────────────────────────────────────────
 当前层 bf16 权重  ←─H2D──   fp32 主权重 P[l]  ── 可选: 从检查点/磁盘热缓存恢复
 当前层激活/中间量 ←─D2H──   层间激活 h_l (bf16)
 手工反向 + CUDA Graph        梯度 g_l (fp32)  ←─ 累积
                              AdamW m/v (默认 RAM；--disk_optim 时在 SSD memmap) ←→ 页缓存
                              EMA 影子权重 E[l]
                              AdamW 更新 P[l] ← m/v ← g_l       每 N 步: save_checkpoint → shards + manifest
```

关键不变量（与旧版一致，已在 engine.py 落地）：
1. GPU 同时只持有一层的 bf16 权重与瞬态激活，显存占用与层数 L 基本无关（实测 4–256 层恒 ~41–53 MB）；
2. 层间激活 `h_l` 以 bf16 存主机内存；
3. 优化器状态默认在主机 CPU；`--disk_optim` 时把 m/v 换成跨卷 numpy memmap（Tier 2），RAM 只留页缓存；
4. EMA 影子权重 fp32 在主机内存，只在优化器步后更新；
5. 检查点以 16–64 MB shard 形式跨卷并行写，manifest 原子提交、每 shard sha256 校验。

## 5. 已实现并验证的 Tier-2 存储层（`memhive/storage.py`）

| 组件 | 行为 | 实测 |
|---|---|---|
| `save_checkpoint` / `load_checkpoint` | 张量按大小贪心分到各卷（最小 used/weight），每卷切 shard-XXXX.bin，线程池并行写 + fsync，manifest.json 最后原子提交；加载时逐 shard sha256 校验 | 16 层 76 张量往返 max\|diff\|=0.0；64 层 268 张量 max\|diff\|=0.0；篡改 shard 100 字节触发 `ValueError("checksum mismatch ...")` |
| 单卷 vs 双卷（E:+F:） | 跨卷并行写 | 16 层：保存 0.342→0.233 s（1.47x），加载 0.095→0.099 s（页缓存命中，无加速）；64 层 812 MB：保存 1.292→0.913 s（1.42x），加载 0.346→0.332 s（1.04x） |
| `DiskOptimizerState` | 把 AdamW m/v 换成 numpy float32 memmap，跨卷轮转 `_offload/<run>/<m|v>.<name>.bin`；不改 Adam 计算 | 与 RAM 优化器 3 步训练逐位一致（max\|diff\|=0.0）；16 层单步耗时 RAM 13.73 ms vs 磁盘 14.08 ms（1.03x） |
| 训练集成 | `MemHiveTrainer(..., disk_optim=[...], disk_optim_name=...)`；`bench/train_shakespeare.py --disk_optim E:... F:... --ckpt_dir ... --ckpt_volumes ... --ckpt_every N --resume_from name` | 4 层 60 步 RAM vs 磁盘优化器 val_live/val_ema 完全一致（3.0044/3.0008）；100 步每 50 步检查点 52.4 MB、4 shard、0.08 s（~670 MB/s）；从 step50 续训 verified=True、opt_step=50，续训 60 步 val_ema 2.7130 |
| 磁盘带宽基准 `bench/disk_bw.py` | 各卷 seq 写/读、4K 随机 IOPS、64 分片 fsync 写、多卷并行 | E/F 单卷 seq 写 ~1.49 GB/s、读 ~3.9–4.1 GB/s；随机写 24–32K IOPS、随机读 165–203K IOPS；E+F 聚合写 ~0.63–0.64 GB/s |

### 5.1 8-bit 块量化磁盘优化器（`QuantizedDiskOptimizerState`，`disk_optim_quant=True`）

按 FlashOptim / 8-bit Adam 思路，把 m/v 每 1024 元素一块做 int8 量化 + 每块一个 fp32 scale 落盘（约 1.004 B/参数/矩，m+v ≈ 2.01 B/参数，比 fp32 的 8 B/参数小 4x；加上 P+G 的 8 B 后共 ~10 B/参数）。
注意：v 存的是 `sqrt(v)` 再线性量化——训练早期 v 量级 ~1e-10，直接线性 int8 会全部舍入为 0，导致 Adam 除以 eps 产生 NaN（已实测踩到并修复）。

| 配置 | fp32 RAM 优化器 | fp32 磁盘优化器 | int8 块量化磁盘优化器 |
|---|---|---|---|
| 4 层 60 步 val_ema | 3.00076 | 3.00076（逐位一致） | **2.92621**（−0.075，质量未劣化） |
| 4 层优化器落盘字节 | — | 26.22 MB | **6.58 MB（4.0x 更小）** |
| 4 层 ms/step | 35.0 | 16.5（热缓存） | 62.7（+46.2 ms 量化开销） |
| 16 层 30 步 val_ema | 3.32584 | 3.32584 | 3.32560（−0.0002，持平） |
| 16 层优化器落盘字节 | — | 101.71 MB | **25.53 MB（4.0x 更小）** |
| 16 层 ms/step | 102.7 | 63.5（热缓存） | 241.2（+177.7 ms 量化开销） |

结论：int8 落盘把优化器状态与检查点体积压到 1/4、质量持平（4 层 60 步甚至略好，16 层 30 步差 0.0002 属噪声），但当前逐张量 numpy 量化实现每步多花 46–178 ms CPU，只适合「检查点/落盘时量化」或超页缓存的大状态场景；训练主路径默认仍用 fp32 磁盘/RAM 优化器。下一步优化方向：用 torch 向量化或只在检查点边界量化。

## 6. Tier-0 计算效率（本轮之前已完成）

- `manual_bwd=True`：无状态层模板 + 显式反向，不建 autograd 图；单层 fwd+bwd 2.33x。
- `cuda_graph=True`：逐层手工模板用 CUDA Graph 重放，静态输入逐位相同；配对 A/B 4 层 33.23→21.22 ms（1.57x，6 seeds），16 层 111.46→67.22 ms（1.69x，4 seeds），峰值显存略降。
- 阶段归因（16 层 manual）：wall 110.13 ms/step，bwd_layer 50.99（46.3%）、fwd_layer 21.31（19.4%）、opt 10.98、bwd_w_h2d 8.80、bwd_grad_d2h 8.61、fwd_w_h2d 7.99、fwd_act_d2h 2.80。瓶颈是 GPU 反向计算本身（56–66%），不是 H2D/D2H 传输（25–28%）。
- 当前默认配置（4 层 d=256 batch8 seq64，manual+cuda_graph+EMA0.99）实测 60 步 wall 1.22 s、~25.1K tok/s、峰值显存 44.3 MB。

## 7. 端到端工作流（本机可直接执行）

```powershell
$env:PYTHONPATH="D:\DeepSeek对话\memhive_repo"
# 1) 训练 + 每 50 步跨盘检查点 + 磁盘优化器（m/v 在 E/F 的临时目录）
python bench\train_shakespeare.py --layers 4 --batch 8 --steps 100 --ema 0.99 --manual_bwd --cuda_graph `
  --disk_optim E:/memhive_bench_tmp/opt,F:/memhive_bench_tmp/opt --disk_optim_name run1 `
  --ckpt_dir results/ckpt_run --ckpt_volumes E:/memhive_bench_tmp/ckpt,F:/memhive_bench_tmp/ckpt --ckpt_every 50
# 2) 从检查点续训
python bench\train_shakespeare.py --layers 4 --batch 8 --steps 60 --ema 0.99 --manual_bwd --cuda_graph `
  --ckpt_dir results/ckpt_run --ckpt_volumes E:/memhive_bench_tmp/ckpt,F:/memhive_bench_tmp/ckpt --resume_from step50 `
  --disk_optim E:/memhive_bench_tmp/opt,F:/memhive_bench_tmp/opt --disk_optim_name run1
# 3) 检查点正确性/速度基准（只写 E/F 临时目录与 results/）
python bench\ckpt_bench.py --layers 64 --d 256 --shard-mb 16 --reps 2 --out results/ckpt_bench_L64.json
```

> 注意：`E:/memhive_bench_tmp`、`F:/memhive_bench_tmp` 是临时测试目录，写这些根路径需在危险完全访问模式下运行；C 盘不写。

## 8. 已知限制与下一步

- 磁盘优化器 16 层单步仅 1.03x 开销，但更大模型（>1GB 优化器状态）超出页缓存后需重测随机读带宽；当前证据只覆盖 ≤812 MB 检查点、≤~50 MB 优化器状态。
- 检查点加载在页缓存命中时无跨卷加速（0.96–1.04x）；冷读（重启后首读）应测，但本机未做 drop-cache 测试。
- 多进程/多 rank 并行训练（Tier-2 的 DCP 式并行）未做；当前单进程 + 线程池并行 IO。
- FlashOptim 式 8-bit 优化器（16B→7B/参）未接入；与 memmap 卸载正交，可把 Tier-2 占用减半。
- 尚未把 `--disk_optim` 的 m/v 随检查点一起保存/恢复（`save_checkpoint` 默认 include_optim=True 会从 trainer 张量读，需在接入 memmap 时确认读路径一致——当前 DiskOptimizerState 只替换了 tr.m/tr.v 引用，保存路径按张量读，语义一致；冷启动后 memmap 是 w+ 空文件，续训需在 load 之后重建或保留优化器文件）。
