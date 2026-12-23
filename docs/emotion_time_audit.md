# 情绪模块与时间（时钟）模块诊断

> 问题：MemHive 里的「情绪模块」和「时间模块」是否正常工作？后续要接外部系统与模板、构建有时间观念和情绪感受的类人系统，缺什么？
>
> 结论先行：**时间模块（ClockStream）的“短程相位跟踪”机制与因果性已验证为正常，但只在一个合成 HMM 测试台、只有相位（t mod 4）有效；绝对时间外推在 tick≈8000–10000 处失效（v2 已修复：去掉无界 `ticks/1000` 漂移项后 offset 0–50000 的 CE 不变，见 `docs/agency.md` 3.3）。情绪模块数值上自洽，但只是“机制原型”，没有接入任何训练流程、没有真实情绪数据、两个对外 API 一个是 NotImplementedError 一个是坏的——判定“未接入/不可用”。**

> 表述边界（评审修正）：以上只证明“低秩权重注入通路可微、可控、非随机”，不是情绪效度，不能据此称模型有“情绪感受”；`e=0` 恒等、剂量单调是机制检验，不是情绪语义证据。tick 偏移 10000 失效是训练范围外推、失败点在无界 `ticks/1000` 特征，取模恢复 CE 不等于“绝对时间能力整体失效”，也未证明 Transformer 没有时间观。时间结论目前仅限合成 HMM、短程相位。

复现：`python bench/audit_emotion_time.py --out results/emotion_time_audit.json`（RTX 5060 Laptop 8GB，约 30 秒）。

---

## 1. 情绪模块 `memhive/emotion.py`

### 1.1 它是什么

“Emotion-in-Weights”：连续 D 维情绪向量 `e` 不直接 steer 激活，而是先编辑权重
`W_eff = W0 + ΔW(e)`，`ΔW(e) = Σ_k e_k B_k A_k`（每个情绪维度对每层的 `wo`、`w_down` 贡献一个秩 `rank` 的低秩矩阵）。D=8、rank=4 时对 d=64/2 层的小模型，adapter 有 23,168 个参数，约为基础模型的 17.7%；对 17.3M 第一版模型同比例外推约 1.2% 参数量。

### 1.2 数值验证（`bench/emotion_test.py`，d=64、2 层、vocab=256、D=8、rank=4）

| 检查 | 结果 | 判定 |
|---|---|---|
| `e=0` 时输出与基础模型一致 | max\|Δlogit\| = 0.0 | 通过（恒等性） |
| ΔW(e) 对 e 线性 | 最大残差 5.8e-10 | 通过 |
| 改变 e 会改变 logits | max\|Δ\|=0.062，mean=0.0061 | 通过（因果链存在） |
| 一阶预测 vs 实际方向导数 | 相对误差 0.60% | 通过（梯度路径真实） |
| adapter 参数梯度 | 8/8 参数有非零梯度 | 通过（可训练） |

### 1.3 受控对照（`bench/emotion_compare.py`，合成 e）

- 权重级单位 e0 的 `mean|Δlogit|=0.00262`；激活级 steering 调到同一幅度 `scale=0.0031`；
- 等 Frobenius 范数随机低秩权重扰动 `mean|Δlogit|=0.00221`，与权重级输出的余弦相似度 −0.0225（近 0，说明响应是方向特异的，不是随机噪声）；
- 消融：e0 置零 → 0；e1..e7 置零 → 不变（当前 e 只有 e0=1）；e1 单独作用时输出方向与 e0 余弦 −0.0326（正交）；
- 剂量响应 α=0/0.5/1/2/4：`mean|Δlogit|` = 0/0.00131/0.00262/0.00523/0.01039，与单位方向余弦 0.996–1.000（线性、单调）。

这些只证明**机制自洽**，不证明情绪语义。

### 1.4 未接入与 API 故障（关键）

- `effective_forward()`（emotion.py:71-74）函数体只有 `raise NotImplementedError`；
- `apply_to_model()`（emotion.py:77-89）用 `functional_call(model, sd)` 返回可调用对象，但 `MemHiveLM.forward()` 本身是 `raise NotImplementedError`（model.py:131-133），调用即 `TypeError: MemHiveLM.forward() missing 1 required positional argument: 'idx'`；
- 训练/采样路径（`bench/train_tinystories.py`、`bench/sample_tinystories.py`、`memhive/engine.py`、`memhive/model.py`）中 **没有任何 emotion 引用**；第一版 17.3M 模型 ckpt 里没有情绪 adapter 权重，也没有 e→情绪的映射；
- 没有真实情绪数据/标签：没有情感语料、没有从文本或交互产生 e 的编码器，e 始终是随机或手设向量；
- 训练时只训练 adapter，不训练基础权重（`forward_with_emotion` 通过 functional_call 注入），没有端到端联合训练脚本。

**判定：情绪模块 = 机制原型通过、工程接入未完成、不可用于“有情绪感受”的系统。** 它目前只是一个“可微的权重编辑接口”。

---

## 2. 时间/时钟模块 `memhive/agency.py`（ClockStream）+ `clockdiag.py`

### 2.1 它是什么

`ClockStreamModel`（91,300 参数，GRU 核心 d=96）在每个 tick 把 `clock_features(t)`（周期 P=4 的 4 组 sin/cos 谐波 + `t/1000` 漂移项，共 9 维）经 MLP 注入 GRU 输入，并带一个持久状态 `h_t` 与内在驱动策略头。它在合成 `ClockedHMM`（隐状态 z∈Z_8，转移 `z_{t+1}=(z_t+1+t mod 4) mod 8`）上训练 1500 步；标签的可预测部分完全依赖时钟相位。

### 2.2 因果探针（`bench/check_clock_perm.py`，512 条验证序列，T=32，seed=2000）

| 推理时时钟输入 | CE | 相对真实时钟 |
|---|---|---|
| 真实时钟 | 2.2939 | — |
| 置零 | 3.1378 | +0.8439 |
| 相位置换（保持边缘、打乱序列对齐） | 3.4646 | +1.1707 |
| 整体 +1 偏移 | 3.9271 | +1.6332 |
| 整体 +2 偏移 | 3.5300 | +1.2361 |
| oracle NLL | 2.2616 | 模型距最优仅 0.0323 nats |

置零/置换/偏移都显著抬高 CE，且置换与偏移的伤害大于置零——说明模型不是把时钟当普通特征，而是**跟踪了 tick 的对齐关系**。多种子（seed 0–3）上置零 CE 均升 0.85–0.96 nats，val CE 2.28–2.29 稳定。

### 2.3 校准指标 C（`docs/clock_conditioning.md`）

三档已知信息量的 HMM：independent（真值 MI 0）→ partial1bit（0.0075 nats）→ full（0.1925 nats），实测 C 分别为 ≈0、0.15、0.73–0.76，排序与零点跨 2 个 seed 稳定；C 是**同族内的排序指标**，不是 MI 的线性估计（C/MI 跨档差 5 倍）。

### 2.4 关键限制：绝对时间外推失效

`clock_features` 含 `ticks/1000` 漂移项（agency.py:69）。训练时 tick 最大约 35，漂移项 ≤0.035。把推理时的绝对 tick 平移（保持相位不变）做扫描：

| tick 偏移 | CE | 相对置零 CE 的差 |
|---|---|---|
| 0 | 2.2939 | −0.8439 |
| 100 | 2.2943 | −0.8435 |
| 1000 | 2.3126 | −0.8251 |
| 3000 | 2.4634 | −0.6744 |
| 5000 | 2.7390 | −0.3988 |
| 8000 | 3.1041 | −0.0337 |
| 10000 | 3.3041 | **+0.1664（已差于不用时钟）** |
| 20000 | 3.6250 | +0.4872 |
| 50000 | 3.6127 | +0.4749 |

把偏移 10000 的 tick 取模回 [0,4)（相位完全相同、只去掉漂移）后 CE 回到 2.2939（精确复原）。所以**退化完全由 `ticks/1000` 外推导致**，不是相位编码坏了。以 100 tick/s 计，10000 tick 约 100 秒；训练见过的漂移范围是 0.035，外推到 10 就坏——外推倍数约 285 倍。

**已修复（v2，见 `docs/agency.md` 3.3）**：`clock_features` 默认不再含漂移项（`drift=False` 最后一位恒 0），先取模再算 sin/cos；旧 ckpt 经 `config_from_checkpoint()` 自动补 `clock_drift=True` 保持可复现。重训 v2：val CE 2.2926，置零 2.9794，offset 1000/5000/8000/10000/20000/50000 全部 2.2926（回归测试 `bench/test_clock_regression.py` 通过）。**修复只消除无界漂移导致的外推失效，不新增绝对时间/时长能力**——v2 仍只是周期相位时钟。

**判定：时间模块 = “短程相位时钟”正常且有因果证据；不是可用的“时间观念”模块。** 它没有真实墙钟/日期/时长估计、没有绝对时间戳的尺度不变编码、没有跨会话持久时间线、没有事件间隔/截止/等待等语义；只在 91k 参数的合成 HMM 上验证，尚未迁移到文本模型或第一版 17.3M 模型。

---

## 3. 要构建“有时间观念、有情绪感受”的系统还缺什么

### 3.1 时间侧
1. ~~**修漂移项**~~（已完成，v2）：`clock_features` 默认周期安全，旧 ckpt 兼容，回归测试已加。**剩余**：真实墙钟/日期编码（绝对时间需另加单调时钟或时间戳分桶/对数编码）、训练时覆盖足够大 tick 范围。
2. **真实时间接口**：系统时钟/日期/时区/会话开始时间 → 特征；区分 wall-clock 时间、事件时间、对话轮次时间。
3. **时间语义头**：时长估计、先后顺序、等待/截止、“多久之前”的检索；与外部记忆（MemHive 的 host 存储）挂钩的带时间戳记忆条目。
4. **接入文本模型**：ClockStream 只是合成 HMM 上的 GRU；要在第一版 Transformer 的 token 流上做时钟条件化（位置编码之外的时间通道），并重跑因果探针与 C 校准。

### 3.2 情绪侧
1. **修/实现 API**：实现 `effective_forward`（或删除它，统一走 `forward_with_emotion`）；修 `apply_to_model`（需在 `MemHiveLM` 提供可用的 `forward(idx, cos, sin, mask)`，或改为返回闭包）。
2. **接入训练**：把 adapter 加进训练/检查点；在真实文本上联合训练（至少 adapter 可训练、基础权重可冻结后解冻）。
3. **情绪数据与编码器**：情绪标签/维度语料、从文本或交互状态到 e 的编码器、e 的时间动力学（衰减/累积/惯性）——目前 e 是外部手设的静态向量，没有任何“感受”生成机制。
4. **行为验证**：情绪条件必须在下游行为上可测（如生成风格/选择偏好随 e 变化），而不只是 logits 扰动；需要和激活级 steering 的对照在真实模型上复现。

### 3.3 系统层（外部系统与模板）
- 统一 `MindState`：时间戳 + 情绪向量 + 记忆检索 + 策略；时钟驱动、情绪调节、外部工具调用都要读写同一状态。
- 模板层：prompt/工具模板中显式暴露“现在几点/距上次多久/当前情绪状态”，并让模型输出结构化状态更新（情绪变化、时间承诺）。
- 评测：时间一致性（承诺/等待/间隔）、情绪一致性（跨轮衰减与原因归因）的自动化测试集。

---

## 4. 判定汇总

| 模块 | 机制/数值 | 因果/行为证据 | 工程接入 | 判定 |
|---|---|---|---|---|
| 情绪 `emotion.py` | 恒等/线性/梯度/剂量响应通过 | 仅合成 e 的 logit 扰动；无真实情绪语义 | 未接入训练与 ckpt；2 个 API 一个 NotImplementedError 一个 TypeError | **未完成（原型）** |
| 时间 `agency.py` ClockStream | 91.3k GRU，周期 4 相位编码正常 | 置零 +0.84、置换 +1.17、偏移 +1.63 nats；多种子稳定；C 指标有标尺 | 仅合成 HMM；未接入文本模型 | **短程相位正常** |
| 时间 `clockdiag.py` | 三档 MI 校准、置换/边缘基线 | C 排序与零点跨 seed 稳定 | 仅用于合成 HMM | **正常（诊断工具）** |
| 绝对时间外推 | `ticks/1000` 漂移项 | 偏移 1000 仍好，8000 失效，10000 差于置零 | — | **v1 不正常；v2 已修复**（offset 0–50000 CE 不变） |

## 5. 复现

```powershell
Set-Location D:\DeepSeek对话\memhive_repo
python bench\audit_emotion_time.py --out results\emotion_time_audit.json
python bench\emotion_test.py --d 64 --layers 2 --heads 4 --vocab 256 --seq 32
python bench\emotion_compare.py --d 64 --layers 2 --heads 4 --vocab 256 --seq 32
python bench\check_clock_perm.py
python bench\test_clock_regression.py   # v2 回归：周期不变性 + offset 1000..50000 CE 不变
python bench\train_agency.py --steps 1500 --batch 32 --seq 32 --lambda_act 0.5 --lambda_ent 0.001 --save_ckpt results\ckpt_clock_agency_v2.pt --out results\agency_clock_agency_v2.json
```
