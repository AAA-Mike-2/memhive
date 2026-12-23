# ClockStream：时钟驱动的内部动力学与能动性（MemHive 的“意识流”层）

> 目标：在 MemHive 的 1TB RAM + 8GB VRAM 训练架构上，训练一个**由时钟驱动的持续内部动力学**——
> 模型在没有外部输入、没有人类文本、没有外部奖励的情况下，仅靠自己的上一个 token 和时钟滴答，
> 自主推进一个持续的内部状态流。这里的“能动性”指**写入权重的前向动力学 + 内在驱动策略**，
> 不是主观意识。本文件给出实现、可复现实验、消融与科学边界。

## 1. 架构

```
tick t ──► clock_enc(sin/cos harmonics) ──┐
                                           ├─► GRUCell(h_{t-1}, [x_t, clock_t, action_t]) ─► h_t ─► lm_head ─► x_{t+1}
x_t ──► tok_emb ───────────────────────────┘        │
                                                    ├─► action_head(h_{t-1}) ─► a_t ∈ {0..3}
                                                    └─► drive_head([h_{t-1}, a_t]) ─► ĥ_t
```

- **时钟**：`clock_features(t, period=4, harmonics=4)` 给出 9 维周期特征，经 MLP 编入每一步的输入。
  序列起始相位随机（`t0 ~ U{0..P-1}`），因此相位无法从窗口内位置推断，只能来自时钟输入。
- **跨步持久状态**：单层 GRU（`d=96`），状态 `h_t` 跨 tick 传递；自反馈流中 `x_{t+1}` 由 `h_t` 采样得到。
- **能动性（写入权重）**：
  - `action_head: d → 4`，策略 `π(a_t | h_{t-1})`；
  - 动作经 `action_emb`（std=1.0，固定尺度 buffer `act_scale=1.0`，不再可学，防止坍缩）注入 GRU 输入；
  - `drive_head: 2d → d`，残差前向模型 `ĥ_t = h_{t-1} + drive_head([h_{t-1}, a_t])`；
  - 内在奖励 `r_t = -‖h_t − ĥ_t‖² / max(‖h_{t-1}‖², 0.1)`（相对预测误差，无外部奖励）。
- **训练目标**：`L = CE(logits, x_{t+1}) + 1.0·MSE(ĥ, sg(h)) + 0.5·PG − 0.001·H(π)`，
  `PG = −E[log π(a_t|h_{t-1})·(r_t − mean_batch r_t)]`。
- **MemHive 不变式**：fp32 主权重/梯度/AdamW 矩全部在主机 RAM（`HostMasterTrainer`），GPU 只持有 91,300 参数的小模型工作副本；实测峰值显存 **65.5 MB**（8GB 卡的 0.8%）。

## 2. 受控测试台 ClockedHMM

- 隐状态 `z ∈ Z_8`，转移 `z_{t+1} = (z_t + 1 + (t0+t) mod 4) mod 8`；
- 发射：25% 概率落在 `{z, z+8, z+16}` 之一，其余均匀分布到 32 个 token；
- 理论熵率 **2.233 bits/token**（均匀为 5.0）；HMM oracle NLL（同一验证集）= **2.2616**；
- 无时钟模型无法预测下一相位；随机起始相位保证相位只来自时钟。

## 3. 实验（RTX 5060 Laptop 8GB，1500 步，batch=32，seq=32，lr=3e-3，seed=0）

### 3.1 时钟因果探针（`bench/check_clock_perm.py`）

同一组权重，只干预推理时的时钟输入：

| 时钟输入 | CE |
|---|---|
| 真实时钟 | 2.2939 |
| 置零 | 3.1378 |
| 相位置换（保持边缘分布、打乱序列对齐） | 3.4646 |
| 整体 +1 偏移 | 3.9271 |
| 整体 +2 偏移 | 3.5300 |
| oracle NLL | 2.2616 |

结论：**相位对齐**本身携带信息——置零/置换/偏移都会显著抬高 CE（+0.84 ~ +1.63 nats），
说明模型不是只把时钟当普通输入特征，而是真的在跟踪“第几个 tick”。

| 配置 | val CE | 时钟置零 CE | oracle | drive MSE | 评估策略熵(bits) | 自反馈流 token 熵 | 策略流内在奖励 | 随机动作流奖励 | 零动作流奖励 |
|---|---|---|---|---|---|---|---|---|---|
| 时钟 + 能动性 + REINFORCE | **2.2939** | 3.1378 | 2.2616 | 0.0421 | 0.0034 | 3.314 | −0.0460 | −0.2384 | −0.3033 |
| 无时钟（时钟特征恒零） | 2.3418 | 2.3418 | 2.2616 | 0.0389 | 0.0035 | 3.307 | −0.0354 | −0.4506 | −0.5194 |
| 无能动性（无动作/驱动头） | 2.3036 | 3.0770 | 2.2616 | 0.6041 | 1.3519 | 3.346 | 0.0 | 0.0 | 0.0 |
| 有驱动头、无 REINFORCE | 2.2905 | 3.2294 | 2.2616 | 0.0455 | 1.3479 | 3.301 | −0.0427 | −0.0405 | −0.0414 |

要点：
1. **时钟条件依赖（不是“时钟当普通特征”）**：时钟置零 CE +0.84 nats，相位置换 +1.17 nats，整体偏移 +1.24~+1.63 nats；无时钟训练 2.342 与置零值相等。措辞用“时钟条件依赖 / 相位跟踪”，不用“时钟写入动力学”这种强说法。
2. **内在驱动策略**：带 REINFORCE 时策略流奖励 −0.046，显著优于随机动作 −0.238 与零动作 −0.303；
   无 REINFORCE 时策略保持均匀（熵 1.35 bits），三种动作模式奖励几乎相同（≈ −0.042），说明奖励差异来自策略本身而非动作偏置。
   **降级措辞**：这是“可学习的确定性动作偏好”，不是“自发探索”；反事实奖励由被同一目标训练的 drive_head 自评，存在循环论证风险（需独立 forward model 交叉验证）。
3. **代价（必须诚实报告）**：λ_act=0.5 下策略熵坍缩到 0.0034 bits（几乎确定性选 action 3），token 熵 3.31 也低于均匀 5.0——
   动力学非退化（distinct-2 ≈ 0.675，4-gram 重复率 0.75%），但**探索已坍缩**，不是“自发探索”；oracle 熵率 2.233，流熵 3.31 高于它，属“非退化但未校准”。
4. **反事实检查**（`bench/check_counterfactual.py`，256 序列 seed=5）：固定动作 0..3 的奖励分别为 −0.4013 / −0.4153 / −0.4496 / −0.1590；
   贪心策略 97% 选 action 3，平均奖励 −0.1429。动作对状态确有实质影响，策略学到了“哪个动作让状态最可预测”。
5. **自反馈流非退化**：policy 流 400 tick：token 熵 3.314、distinct-2 0.675、4-gram 重复 0.75%、phase-MI 0.567 bits；state norm 8.42。

## 4. 科学边界

- 这里训练出的是**行为动力学层面的“意识流式”结构**：时钟条件依赖、持续内部状态、自生成 token、内在驱动策略，且全部固化在权重里（推理无需外部输入或奖励）。
- 它**不是**主观意识、自我觉知或“感受质”的证据；ClockedHMM 是合成测试台，token 流不是自然语言；
  当前模型规模 91,300 参数，尚未迁移到真实文本。

## 5. 复现

```powershell
Set-Location D:\DeepSeek对话\memhive_repo
# 主实验
python bench\train_agency.py --steps 1500 --batch 32 --seq 32 --lambda_act 0.5 --lambda_ent 0.001 --save_ckpt results\ckpt_clock_agency.pt --out results\agency_clock_agency.json
# 消融
python bench\train_agency.py --steps 1500 --batch 32 --seq 32 --lambda_act 0.5 --lambda_ent 0.001 --no_clock --out results\agency_ablate_no_clock.json
python bench\train_agency.py --steps 1500 --batch 32 --seq 32 --lambda_act 0.5 --lambda_ent 0.001 --no_agency --out results\agency_ablate_no_agency.json
python bench\train_agency.py --steps 1500 --batch 32 --seq 32 --lambda_act 0.5 --lambda_ent 0.001 --no_reinforce --out results\agency_ablate_no_reinforce.json
# 反事实检查（需主实验 ckpt）
python bench\check_counterfactual.py
```

## 6. 已知限制与下一步

- 策略熵坍缩（0.0034 bits）：需要熵目标/温度退火或基于集成不确定性的好奇心（InDRiVE）来保持探索。
- 反事实奖励由被同一目标训练的 drive_head 自评，需独立 forward model 交叉验证；动作置换/尺度对照待补。
- 单一 seed（已补 seed 1-3 的 1000 步复现，见 results/agency_seed*.json）、单一大小的受控测试台；下一步：更大 d_model、真实文本（tiny shakespeare 字节级）上的时钟+能动性迁移。
- 自反馈流的“意识流”仅是动力学指标；要检验记忆保持/长程一致性需加入可验证的探针任务（如相位追踪准确率、跨段状态保持）。
