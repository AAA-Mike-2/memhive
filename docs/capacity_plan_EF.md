# 容量规划（E/F 400GB 训练盘）与第一版小模型

> 数据来源：`results/capacity_plan_EF.json`（`python -X utf8 -m memhive.planner --json results/capacity_plan_EF.json`，2026-12-23）。
> 本机实测：RAM 31.1GB（可用 ~20GB）、RTX 5060 Laptop 8151MiB、C/D/E/F 四个卷共约 1TB（C 为系统盘不写，D 存数据/仓库，E+F 共 400GB 作为训练盘）。
> 口径：用户口语「1T 内存」在本机是四个卷合计约 1TB 的磁盘；主机物理内存 31.1GB，详见 `docs/architecture_4tier.md` §2。

## 1. 结论

| 项 | 数值 | 说明 |
|---|---|---|
| 当前模型 | d=384, 8 层, 6 头, ff=1024, vocab=4096, seq=256, batch=32 | 17.308M 参数（emb 1.573M + head 1.573M + 8×1.770M + norm 384），`tied_embedding=False` |
| VRAM 预算 | 估计 268.9MB / 实测峰值 639MB | 估计来自规划器（单层 bf16 权重 + 激活 + 静态图）；实测为训练 12000 步的 `peak 639MB`，8GB 卡余量充足 |
| RAM 预算 | 估计 1.76GB / 实测 RSS ~2.9GB | 规划器按状态张量算；实测含 PyTorch/CUDA 上下文与工作缓冲 |
| 训练盘 E+F | 400GB | 本模型 disk_split 只占 3.7GB：优化器 0（全在 RAM）+ 滚动检查点 0.58GB + 原始语料 2.5GB + token 流 0.6GB + 日志 0.05GB，**剩余 396.27GB（99.1%）作为扩展余量** |
| 瓶颈 | PCIe 主机↔GPU 传输 | 规划器估算 12.9ms/步 @10GB/s；实测 ~50k tok/s、峰值显存 639MB、RSS 2.9GB |

## 2. 资源分配（E/F 400GB）

| 用途 | 大小 | 位置 | 备注 |
|---|---|---|---|
| 优化器状态（AdamW m/v） | 0GB | RAM（默认） | 17.3M 参数 m/v fp32 共 0.129GB；只有把模型放大到 RAM 装不下时才下沉到 E/F memmap（`--disk_optim E:... F:...`，int8 块量化再缩 4×） |
| 滚动检查点 | 0.58GB | E/F | 每参 16B（P/G/M/V）+ EMA 4B ≈ 0.33GB/份；保留 1–2 份 + 最佳 + 最终 |
| 原始语料 / token 流 | 2.5 / 0.6GB | D（数据）/ E+F（token 流） | TinyStories 训练集 tokenize 后 ~0.6GB int32（train_tokens.bin） |
| 日志/评测 | 0.05GB | D/results | train.log、ckpt JSON |
| 扩展余量 | 396.27GB | E/F | 留给更大模型/更多数据/更多检查点 |

## 3. 可扩展形状（公式推算，未实测）

按 20GB RAM 可用 × 安全系数 0.85 − 1.5GB 运行时开销，每参状态字节数：
- 全 RAM、无 EMA：P+G+M+V = 16 B/参 → **~1.04B 参数**；
- 全 RAM、开 EMA：20 B/参 → **~832M 参数**；
- m/v 下沉 SSD + int8 块量化（P+G+EMA 12B + m/v 2B = 14B/参）→ **~1.39B 参数**（无 EMA）；含 EMA 时 ~1.04B。

> 这些是规划器按字节数的理论上限，**未在本机实测到该规模**；实测只覆盖 17.3M 参数、峰值显存 639MB、RSS 2.9GB。
> 8GB 显存决定的是「单层能算多大」，不是「模型能有多大」：d=2048/4096 时单层 bf16 权重仅 0.10/0.40GB。

## 4. 与旧文档的差异

- `docs/architecture_4tier.md` 按 32GB RAM 修正了「1TB 主机内存」口径；本文件进一步给出 E/F 400GB 训练盘的显式分配与规划器输出（`results/capacity_plan_EF.json`）。
- `memhive/planner.py` 的 `--json` 输出含 `disk_split_gb`、`frontier`、`bottleneck`，可直接重算。
