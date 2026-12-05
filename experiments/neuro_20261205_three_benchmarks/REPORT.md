# CTM / BRF 补充实验报告（三组，零训练）

> 对象：`ctm-neuro-dynamics` 已发布的 15 个 checkpoint（parity16 ×5、parity64 ×6、SHD ×4）。
> 约束：不重训、不新增 benchmark 模型；所有实验只做推理与统计。
> 环境：`/home/cyzhang/3D-agent-鹈鹕/ctm-venv`（torch 2.8.0+cu128，4×RTX A6000）。
> 日期：2026-12-05。

## 数据溯源约定

- 表 1.1 / 1.2 / 1.3 来自 `results/exp1_halt_summary.csv` 与 `results/exp1_halt_all.json`；
- 表 2.1 来自 `results/exp2_causal_table.csv` 与 `results/exp2_causal_parity{16,64}.json`；
- 表 3.1 来自 `results/exp3_shd_table.csv`、`results/exp3_shd_perturb.json`、`results/exp3_seedsweep.json`；
- 正文每个结论都标注了「依据：表 x / 图 x / 文件」。凡未标注的，均为解释性文字而非数据主张。

## 结论速览

| 实验 | 探究的问题 | 主要结论 | 依据 |
| --- | --- | --- | --- |
| 1. 停机分析 | 能否用更少 tick 达到同等可信度（自适应计算） | 不能有效早停：coverage 95% 时 16 位需 18.4–22.1 tick、64 位需 19.3–20.2 tick（25 tick 的 73–88%）；certainty 在 parity64 达不到论文阈值；变体差异只在早期 tick | 表 1.1–1.3、图 1.1 |
| 2. 因果干预 | 模型是否真的在按顺序算法计算 | 16 位：是（S≈1.0、V≈0）；64 位：因果成立但算法只覆盖前 ~24 位，之后退化为常数预测；brf_detached 覆盖最远 | 表 2.1、图 2.1 |
| 3. SHD 时序扰动 | BRF 的优势来自时间编码还是稀疏放电 | 稀疏放电：破坏时间顺序的代价四种网络几乎一样；BRF 对时间抖动反而略敏感；但**随机删除 50% 输入脉冲**时准确率仅降 9.72 pp（rf 降 12.59 pp）、**输入幅值缩放 0.5×** 时降 9.76 pp（rf 降 12.28 pp），同时其放电量为 RF 的 73.9% | 表 3.1、图 3.1 |

---

# 0. 背景与命名

被替换的是 CTM 的 neuron-level module，不是 CTM 整体：

| 报告中的名字 | 代码 arm / 权重 | 来源 | 说明 |
| --- | --- | --- | --- |
| CTM-NLM | `mlp` | CTM 论文 §2.3 | 原版 neuron-level model |
| CTM-Osc | `oscillator` | 本项目 | 纯阻尼振荡，无反馈 |
| CTM-BRF | `brf` | BRF 论文（ICML 2024）+ 本项目连续读出适配 | BRF-inspired，含 q 阈值适应与 smooth reset |
| CTM-BRF-detach | `brf_detached` | 本项目消融 | 前向同 CTM-BRF，切断 q 的梯度 |
| CTM-BRF-adapt | `brf_adaptive` | 本项目消融 | β/α 可学习 |
| CTM-Gain | `gain` | 本项目消融 | 输入增益反馈（仅 parity64） |
| RF-RSNN / BRF-RSNN / RF+Gain | SHD 侧 `rf/brf/gain/fixed` | BRF 论文（原作者实现） | 脉冲网络，不是 CTM |

> 注意：论文原版 BRF 是脉冲神经元，只在 SHD 侧出现；CTM 侧的 "CTM-BRF" 是连续读出适配，不能混称。

---

# 实验 1：停机分析（halt / early stopping）

## 1.1 实验动机

CTM 的核心卖点之一是"自适应计算"：简单输入少算几个 internal tick，难输入多算。但项目前两轮的所有结果都固定在 25 个 tick、只报"最大 certainty 选出的那一个 tick"的分数，训练日志（`results/*/progress.jsonl`）也只有该 tick 的验证指标——**从未检验过"能不能更早停"**。同时 BRF 论文的卖点之一是收敛更快，如果 CTM-BRF 能让网络更早达到可用置信度，这是唯一能用现有权重验证的效率收益。

## 1.2 要解决/探究的问题

1. 准确率随 internal tick 如何增长？相同 tick 下各变体谁更高？
2. 用 certainty 阈值停机，能省多少计算、损失多少准确率？
3. 简单任务（parity16）是否比困难任务（parity64）更早达到可用的置信度？
4. 变体（尤其 CTM-BRF）是否改变了停机曲线？

## 1.3 论文来源与原文段落

> "The CTM can also leverage adaptive compute, where it can **stop earlier for simpler tasks**, or keep computing when faced with more challenging instances." —— CTM §1

> "By halting the internal ticks when an acceptable internal threshold is met, **a form of adaptive compute can be utilized**." —— CTM §3.1

> Figure 2: "Top-5 accuracies (validation) **only when making a prediction past fixed certainty thresholds** … These assessments could be used to tailor a certainty threshold to enable adaptive compute, halting compute as needed." —— CTM §3.1, Fig. 2

> "In (a) we show **the accuracy versus internal ticks** when determining the output prediction in 4 different ways … after approximately 15 internal ticks it becomes preferable to take explicit account of certainty." —— CTM §3.1, Fig. 3

> "Generally, **the accuracy of the CTM improves as the number of internal ticks increases**." —— CTM §8.1, Fig. 18

> "The CTM produces outputs at each internal tick, t. A key question arises: how do we optimize the model across this internal temporal dimension?" —— CTM §2.5

### certainty 与 adaptive compute 的归属：哪些是论文的，哪些是本实验加的

| 内容 | 归属 |
| --- | --- |
| certainty 的定义（1 − 归一化熵，跨位置平均） | **论文实现**（`models/ctm.py:302-314`、`models/utils.py:42-68`），论文正文未给公式 |
| 每个 tick 输出预测 | **论文原设计**（§2.5："produces outputs at each internal tick"） |
| 用最大 certainty 选 tick | **论文原设计**（§3.1, Fig. 3） |
| "达到阈值就截断"的停机设想 | **论文原设计**（§3.1, Fig. 2："could be truncated when a chosen minimum certainty is reached"） |
| 阈值实验只在 ImageNet 上做 | 论文现状 |
| 把该协议搬到 parity、逐 tick 扫描 | **本实验新增** |
| 用"分位数阈值 → 指定 coverage"替代绝对阈值作主分析 | **本实验新增**（原因见 1.5） |
| coverage–accuracy 前沿、同等准确率所需 tick | **本实验新增** |

> 关键事实：**模型没有学习式停机**。代码无条件跑满 `self.iterations`（25）个 tick（`models/ctm.py:586`），certainty 只是输出。因此"自适应计算"必须由用户设定阈值规则才能实现，本实验测的就是这条规则是否可用。

## 1.4 具体实验设计

- **benchmark**：Parity（CTM §8 / App. G）——现成任务，不改数据、不改模型。
- **变体**：11 个 checkpoint
  - parity16：`mlp / oscillator / brf / brf_detached / brf_adaptive`（5 个，**没有** `parity16_gain`）
  - parity64：上述 5 个 + `gain`（6 个）
- **测试集**：`neuro_followup.Data(length)` 的既定切分（16 → 6,554 条穷举切分；64 → 4,096 条，seed 6053）。
- **指标**：
  - 每个 tick 的 position / exact 准确率；
  - `t90` = 达到"本模型 25-tick 准确率 90%"所需 tick；
  - 达到绝对准确率 0.55 / 0.60 / 0.65 / 0.95 所需 tick；
  - certainty 上限（1 − 归一化熵）；
  - **停机分析**：对阈值 τ，样本在第一个 `certainty ≥ τ` 的 tick 停机，统计 coverage、停机时准确率、平均 tick；按 coverage 50%/80%/95%/100% 给出工作点；
  - 最大 certainty 选中 tick 的分布（报告里实际使用的协议）。

**certainty 的定义（代码级）**

`models/ctm.py:302-314` 的 `compute_certainty`：

```python
reshaped_pred = current_prediction.reshape([B] + self.prediction_reshaper)  # parity: [B, L, 2]
ne = compute_normalized_entropy(reshaped_pred)
current_certainty = torch.stack((ne, 1 - ne), -1)   # 第 1 个分量 = 1 - ne
```

`models/utils.py:42-68` 的 `compute_normalized_entropy`：对最后维（2 个类别）做 softmax，算熵并用 `log(2)` 归一化；由于输入是 3 维，最后再 `flatten(1).mean(-1)`——**对 L 个位置取平均**。

因此：

> **certainty = 某个 tick 上，L 个位置的「1 − 归一化熵」的平均值**，取值范围 [0,1]。1 表示每一位都接近 one-hot，0 表示每一位都接近 50/50。

它不是概率、不是"答对的概率"，也没有做校准；模型直接拿 `certainty[:, 1].argmax(1)` 选 tick。

**为什么 parity64 的上限只有 0.34**（实测 parity64_brf，256 条测试输入，第 25 tick）：

| 位置区间 | 平均 confidence |
| --- | --- |
| 0–23 | 0.835 |
| 24–63 | 0.003 |
| 全部 64 位平均（= 模型输出的 certainty） | **0.315** |

也就是说，certainty 把"模型已学会前 24 位（高置信）"和"后 40 位放弃（50/50）"平均成了一个数。对序列任务而言，它更像"完成度 × 置信度"的混合物：一个已经算完前缀、但对后缀无话可说的样本，会被判为低置信——用它做停机阈值在结构上就会偏向"整段都算对"的样本。

## 1.5 设计思想：为什么这样能回答问题

1. **一次前向拿到全部 tick**：预测与 certainty 在每个 tick 都输出，且第 t 个 tick 的输出只依赖前 t 步，因此跑 25 tick 与只跑 t tick 在同一 tick 上完全一致——不需要为每个 k 重跑。
2. **用 coverage 而不是绝对阈值**：certainty 是"1 − 归一化熵"，其绝对尺度取决于任务（ImageNet 1000 类 vs 这里的 2 类×位置）。论文的 0.5/0.8/0.95 在 parity64 上根本不可达（见 1.6），所以主分析用"分位数阈值 → 指定 coverage"，保证 16/64 可比；同时报告一次原阈值，用来展示不可移植。
3. **停机规则显式化**：模型本身没有学习式停机，certainty 只是事后选 tick；因此必须定义"用户阈值截断"这一规则，才能量化计算–精度权衡。
4. **跨长度比较用"同等准确率"**：coverage 100% 的阈值是尾部统计量，其绝对值在 16/64 上差一个数量级（表 1.3），不能直接比 tick 数。

## 1.6 实验结果

**表 1.1** 停机分析（`results/exp1_halt_summary.csv`）

| 模型 | acc@25 | acc（最大 certainty 选 tick） | certainty 中位上限 | 达 0.95 绝对准确率 tick | coverage 50%：tick / acc | coverage 80%：tick / acc | coverage 95%：tick / acc | coverage 100%（最低阈值）：tick / acc |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| parity16_mlp | 0.9749 | 0.9974 | 0.998 | 20 | 21.6 / 1.000 | 21.1 / 0.999 | 18.4 / 0.972 | 10.5 / 0.719 |
| parity16_oscillator | 0.9995 | 0.9998 | 0.995 | 18 | 23.5 / 1.000 | 22.9 / 1.000 | 21.9 / 1.000 | 9.3 / 0.739 |
| parity16_brf | 0.9997 | 0.9998 | 0.995 | 18 | 23.5 / 1.000 | 22.9 / 1.000 | 22.1 / 1.000 | 11.6 / 0.838 |
| parity16_brf_detached | 0.9998 | 0.9998 | 0.995 | **16** | 23.1 / 1.000 | 22.3 / 1.000 | 21.2 / 1.000 | 11.4 / 0.855 |
| parity16_brf_adaptive | 0.9999 | 0.9999 | 0.995 | **16** | 23.4 / 1.000 | 22.7 / 1.000 | 21.7 / 1.000 | 13.3 / 0.903 |
| parity64_mlp | 0.6392 | 0.6425 | 0.279 | — | 22.1 / 0.643 | 21.2 / 0.640 | 20.0 / 0.630 | 7.1 / 0.527 |
| parity64_oscillator | 0.6399 | 0.6420 | 0.275 | — | 22.5 / 0.644 | 21.6 / 0.641 | 20.1 / 0.634 | 10.3 / 0.559 |
| parity64_brf | 0.6719 | 0.6707 | 0.324 | — | 22.6 / 0.671 | 21.4 / 0.666 | 19.3 / 0.652 | 10.6 / 0.585 |
| parity64_brf_detached | 0.6713 | 0.6745 | 0.331 | — | 21.8 / 0.672 | 20.8 / 0.669 | 19.5 / 0.661 | 11.6 / 0.593 |
| parity64_brf_adaptive | 0.6337 | 0.6358 | 0.263 | — | 22.2 / 0.638 | 21.2 / 0.634 | 19.8 / 0.631 | 11.8 / 0.556 |
| parity64_gain | 0.6529 | 0.6513 | 0.288 | — | 22.8 / 0.657 | 21.8 / 0.652 | 20.2 / 0.646 | 9.8 / 0.566 |

**表 1.2** 达到相同 position 准确率所需 tick（跨长度的正确比较方式；"—" 表示该长度达不到此准确率）

| 模型 | ≥0.55 | ≥0.60 | ≥0.65 | ≥0.95 |
| --- | --- | --- | --- | --- |
| parity16_mlp | 8 | 9 | 10 | 20 |
| parity16_oscillator | 3 | 5 | 8 | 18 |
| parity16_brf | 4 | 6 | 9 | 18 |
| parity16_brf_detached | 3 | 5 | 8 | 16 |
| parity16_brf_adaptive | 4 | 6 | 8 | 16 |
| parity64_mlp | 13 | 18 | — | — |
| parity64_oscillator | 10 | 16 | — | — |
| parity64_brf | 7 | 13 | 20 | — |
| parity64_brf_detached | 8 | 13 | 19 | — |
| parity64_brf_adaptive | 12 | 17 | — | — |
| parity64_gain | 9 | 15 | 22 | — |


**表 1.3** 实际使用的 certainty 阈值（τ / 实际 coverage）。τ 是该模型"逐样本最大 certainty"分布的对应分位数，因此每个模型、每个长度都不同；跨模型比较必须对齐 coverage，而不是对齐 τ。

| 模型 | coverage 50% | coverage 80% | coverage 95% | coverage 100% |
| --- | --- | --- | --- | --- |
| parity16_mlp | 0.998 / 0.50 | 0.992 / 0.80 | 0.956 / 0.95 | 0.655 / 1.00 |
| parity16_oscillator | 0.995 / 0.50 | 0.990 / 0.80 | 0.977 / 0.95 | 0.684 / 1.00 |
| parity16_brf | 0.995 / 0.50 | 0.989 / 0.80 | 0.978 / 0.95 | 0.675 / 1.00 |
| parity16_brf_detached | 0.995 / 0.50 | 0.990 / 0.80 | 0.979 / 0.95 | 0.712 / 1.00 |
| parity16_brf_adaptive | 0.995 / 0.50 | 0.990 / 0.80 | 0.979 / 0.95 | 0.717 / 1.00 |
| parity64_mlp | 0.279 / 0.50 | 0.273 / 0.80 | 0.261 / 0.95 | 0.169 / 1.00 |
| parity64_oscillator | 0.275 / 0.50 | 0.269 / 0.80 | 0.260 / 0.95 | 0.172 / 1.00 |
| parity64_brf | 0.324 / 0.50 | 0.314 / 0.80 | 0.299 / 0.95 | 0.195 / 1.00 |
| parity64_brf_detached | 0.331 / 0.50 | 0.322 / 0.80 | 0.310 / 0.95 | 0.194 / 1.00 |
| parity64_brf_adaptive | 0.263 / 0.50 | 0.256 / 0.80 | 0.245 / 0.95 | 0.178 / 1.00 |
| parity64_gain | 0.288 / 0.50 | 0.281 / 0.80 | 0.270 / 0.95 | 0.184 / 1.00 |


说明：τ 是在评测集上按分位数取的（in-sample），只影响 coverage 的定义，不影响模型本身；更严格的做法应在验证集上校准阈值后冻结。这些 τ 是"逐样本最大 certainty"的分位数，而 16 位的 max-certainty 高度集中在 0.99 附近，所以看起来接近 1.0——不是我们选了高阈值，而是该模型几乎所有样本最终都会达到 0.99。

![图 1.1 停机分析](results/exp1_halting.png)

> 图 1.1 说明：上排是逐 tick 准确率；下排是计算–精度前沿，横轴为停机时实际使用的平均 tick，**星号 = coverage 100%（最低阈值）的点**（对应表 1.1 最后一列），圆点 = 跑满 25 tick 的 official 结果。

## 1.7 实验结论

1. **certainty 不能支持有效的早停（同一长度内）。** 依据：表 1.1。coverage 95% 时，16 位平均 18.4–22.1 个 tick、64 位 19.3–20.2 个 tick（表 1.1 第 6 列），相对 25 tick 只省 12–26%；若把阈值降到 coverage 100%（表 1.1 最后一列），tick 数降到 16 位 9.3–13.3、64 位 7.1–11.8，但停机准确率同时掉到 0.53–0.90——即"再早停就停不准了"。
2. **coverage 100% 的 tick 数不能跨长度比较。** 依据：表 1.3——16 位 τ=0.655–0.717、64 位 τ=0.169–0.195，因为该阈值是"最不自信样本的最大 certainty"，而 certainty 的尺度本身不同（见 1.4 节的位置分解：16 位约 1.0，64 位约 0.34）。跨长度应看表 1.2：同等准确率下 16 位更快（例如 ≥0.60：16 位 5–9 tick，64 位 13–18 tick）。
3. **论文的绝对阈值不可移植。** 依据：表 1.1"certainty 中位上限"列——parity64 为 0.263–0.331，永远达不到 0.5/0.8/0.95；parity16 为 0.995–0.998。原因见 1.4 节：certainty 跨 64 个位置平均，后 40 位退化为 50/50 会把平均值压低到 0.34 以下。
4. **变体差异只出现在早期 tick，且幅度有限。** 依据：表 1.2 的 ≥0.95 列——mlp 需 20 个 tick，oscillator/brf 18 个，brf_detached/brf_adaptive 16 个（比 mlp 少 4 个 tick，即相对 mlp 的 20%）；表 1.1 的 acc@25 列显示 25 tick 时除 mlp（0.9749）外全部 ≥0.9995，即最终精度无差异。
5. **certainty 不区分对错。** 依据：图 1.1 下排——停机准确率随 coverage 基本平坦（parity64 在 0.53–0.68），没有"越自信越准"的分层；表 1.1 中"最大 certainty 选 tick"相对 tick-25 的增益也只有 +0.003（0.6425 vs 0.6392）。

---

# 实验 2：单比特 / 双比特因果干预

## 2.1 实验动机

CTM 论文声称模型在 parity 上学到了"顺序算法"，但证据是**训练过程中逐位置准确率的增长**——这只说明它越来越会预测靠后的位置，不能排除"记住了模式"。对于一个机制研究，必须回答：模型的计算结构是否真的遵循前缀奇偶的因果规则？不同 neuron 变体是否改变了这一点？

## 2.2 要解决/探究的问题

1. 翻转第 i 位输入，模型是否按前缀奇偶规则翻转所有 j ≥ i 的预测，且不改变 j < i？
2. 同时翻转 i、k 两位时，是否只在 [i, k) 区间内翻转？
3. 6 个 parity64 变体之间，"算法一致性"是否有差异？

## 2.3 论文来源与原文段落

> "The values -1 and 1 are embedded as learnable vectors combined with positional embeddings, using attention to ingest input data." —— CTM §8

> "We apply the CTM to the task of computing the parity of a 64-length sequence … the model computes the **cumulative parity at every index** of the sequence, not just the final parity." —— CTM §8, Fig. 17

> "**The CTM learns a sequential algorithm.** To analyze how the CTM learns to solve the parity task, Figure 19 shows the accuracy for each of the 64 elements in the input sequence at different stages of training … The models first learn to predict the parity of the initial elements, and as training proceeds, learn to predict later and later positions." —— CTM §8.1, Fig. 19

> 注意：原文的"顺序算法"证据是训练期位置准确率曲线；本实验做的是**输入侧反事实干预**，是对该主张的直接因果检验。

## 2.4 具体实验设计

- **case 类型**：自建 case（反事实干预），依托 Parity 任务；不生成新数据分布，只改测试输入的符号位。
- **变体**：同实验 1 的 11 个 checkpoint（16 位 5 个、64 位 6 个）。
- **输入**：parity16 取测试集前 2,048 条；parity64 取 1,024 条；均在原输入上按"最大 certainty"选定 tick，之后固定该 tick 比较，避免 certainty 漂移。
- **指标**：
  - `S(i)` = j > i 中预测翻转的比例（正确算法 ≈ 1）；
  - `V(i)` = j < i 中预测翻转的比例（正确算法 = 0，即因果违背）；
  - `self` = 第 i 位自身翻转比例（≈1）；
  - 双翻转：`inside` = [i,k) 内翻转比例（≈1）、`outside` = 区间外翻转比例（≈0）；
  - 基础准确率（用于解释传播率的上限）。
- **位置**：i ∈ {0,1,2,3,4,6,8,12,16,24,32,40,48,56,63}（截断到序列长度）。

## 2.5 设计思想：为什么这样能回答问题

1. **规则由任务定义唯一确定**，不需要 ground truth：前缀奇偶翻转第 i 位后，j ≥ i 的奇偶必然翻转、j < i 必然不变；双翻只在 [i,k) 内翻转。因此"预测是否按规则变化"是可直接观测的因果指纹。
2. **对准确率不敏感**：即使模型答错，只要它按规则计算，翻转模式依然正确；因此这个指标能区分"算错了但算法对"与"算法本身不同"。
3. **双翻转给出更强的约束**：它同时检验"该翻的翻"和"不该翻的不翻"，能排除"一律翻转"这类退化解。
4. **固定 tick** 保证前向状态可比；`V(i)` 直接检验因果性（是否只依赖前缀）。

## 2.6 实验结果

**表 2.1** 因果干预（`results/exp2_causal_table.csv`）

| 长度 | 模型 | 基础准确率 | S(0) | S(8) | S(12) | S(16) | S(32) | V 均值 | 双翻 inside | 双翻 outside |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 16 | mlp | 0.9977 | 0.996 | 0.992 | 0.986 | — | — | 0.0002 | 1.000 | 0.006 |
| 16 | oscillator | 0.9999 | 1.000 | 1.000 | 0.999 | — | — | 0.0000 | 1.000 | 0.000 |
| 16 | brf | 0.9999 | 1.000 | 0.999 | 1.000 | — | — | 0.0000 | 1.000 | 0.000 |
| 16 | brf_detached | 1.0000 | 1.000 | 1.000 | 1.000 | — | — | 0.0000 | 1.000 | 0.000 |
| 16 | brf_adaptive | 1.0000 | 1.000 | 1.000 | 1.000 | — | — | 0.0000 | 1.000 | 0.000 |
| 64 | mlp | 0.6417 | 0.642 | 0.582 | 0.535 | 0.460 | 0.004 | 0.0012 | 0.690 | 0.303 |
| 64 | oscillator | 0.6404 | 0.638 | 0.573 | 0.538 | 0.480 | 0.015 | 0.0035 | 0.691 | 0.291 |
| 64 | brf | 0.6728 | 0.656 | 0.604 | 0.570 | 0.512 | 0.021 | 0.0040 | 0.720 | 0.269 |
| 64 | brf_detached | 0.6730 | **0.750** | **0.686** | **0.638** | **0.563** | **0.033** | 0.0059 | 0.752 | 0.313 |
| 64 | brf_adaptive | 0.6364 | 0.636 | 0.571 | 0.519 | 0.423 | 0.015 | 0.0060 | 0.686 | 0.305 |
| 64 | gain | 0.6503 | 0.666 | 0.607 | 0.554 | 0.464 | 0.010 | 0.0036 | 0.711 | 0.294 |

（"—" 表示该位置不存在：16 位序列只到 12。）

![图 2.1 因果干预](results/exp2_causal.png)

## 2.7 实验结论

1. **16 位：所有变体都是严格的前缀算法。** 依据：表 2.1 上半部分——S(0) 0.996–1.000、S(8) 0.992–1.000、S(12) 0.986–1.000、V 均值 ≤0.0002、双翻 inside 1.000 / outside ≤0.006；只有 mlp 略低（S(12)=0.986，图 2.1 左）。与表 1.1 的 acc@25（0.9749–0.9999）一致。
2. **64 位：因果性成立，但算法只覆盖前 ~24 位。** 依据：表 2.1 下半部分——V 均值 0.0012–0.0060（从不改变更早位置的预测）；S(i) 从 i=0 的 0.636–0.750 降到 i=32 的 0.004–0.033（图 2.1 右）。"~24 位"的边界由 图 2.1 右 的骤降位置给出，并与首轮报告 §4 的逐位置准确率（前 16 位 99.8%、后 16 位 50.0%）吻合。
3. **变体差异真实存在但不大。** 依据：表 2.1 与 图 2.1 右——brf_detached 在每个位置的 S 都最高：S(0)=0.750 vs brf 0.656 / mlp 0.642，S(16)=0.563 vs brf 0.512（i≤16 时高出 0.05–0.09）；而它与 brf 的基础准确率几乎相同（0.6730 vs 0.6728，表 2.1）。
4. **64 位预测对输入扰动不稳定。** 依据：表 2.1 最后一列——双翻的区间外误翻率 0.269–0.313（正确算法应为 0），与整序列准确率 0（表 2.1 基础准确率均为 position 指标，exact=0，见 `results/exp2_causal_parity64.json`）一致。

---

# 实验 3：SHD 时间结构扰动

## 3.1 实验动机

BRF 的立论是"谐振膜电位能提取时域中的频率模式"。项目前两轮对 SHD 做了**事件删除**（首轮）和**输入强度缩放**（二轮）——前者减少信息量，后者改变强度，**都没有把"放电数量"与"放电时间排布"分开**。而"BRF 是否真的在用时序"正是解释前两轮那些差异的关键。

## 3.2 要解决/探究的问题

1. 保留放电数、只破坏时间顺序，代价有多大？
2. BRF 是否比 RF 更依赖时间结构（共振假说的直接推论）？
3. BRF 在删除/强度扰动下的优势，来自时间编码还是稀疏放电？

## 3.3 论文来源与原文段落

> "the resonate-and-fire (RF) neuron … can **extract frequency patterns within the time domain** due to its resonating membrane dynamics" —— BRF, Abstract

> "Hardware implementations of SNNs pose limitations to the performance due to restricted precision or noise in the signal. Here, **four different type of restrictions and noise are explored.** Quantization reduces the bit precision representation … **Noise in the input signal from the dataset are simulated with Gaussian noise** with increasing standard deviation … For **spike deletion** … a percentage of the spikes are removed … Synaptic noise added Gaussian noise to the weights." —— BRF, App. A.10

> "Overall the vanilla RF network without reset and the BRF network performed better when faced with various noise than the ALIF network. … **The RF network is more robust against spike deletion than the BRF or ALIF network.** This may be an effect of redundant spiking for the RF networks, which highlights a trade-off of spike deletion robustness and high spiking sparsity." —— BRF, App. A.10

> 注意：A.10 的鲁棒性实验是在 **S-MNIST** 上做的，且四种扰动里没有"保留放电率、只破坏时间结构"这一项。本实验把它扩展到 SHD，并补上时间结构轴。

SHD 数据集出处：Cramer et al., 2020（Spiking Heidelberg Digits），4 ms 分箱、250 bins、700 通道。

## 3.4 具体实验设计

- **benchmark**：SHD（BRF §5 的基准），官方测试集 2,264 条。
- **变体**：4 个已训模型 `rf / brf / gain / fixed`（各 108,820 参数），全部 strict 加载。
- **扰动**（只作用于输入数组；定义如下，均对应表 3.1 的某一行）：

| 条件（表 3.1 行名） | 精确定义 | 保留 | 破坏 |
| --- | --- | --- | --- |
| clean | 原始测试输入 | — | — |
| shift 1 bin / shift 4 bin | 整段输入沿时间轴循环平移 1/4 个 bin（4/16 ms） | 全部相对时序 | 绝对延迟（对照） |
| spike jitter σ=1/2/4 | 对**每一个非零脉冲**独立加上 N(0, σ) 的 bin 位移（越界丢弃） | 脉冲数量（边界除外） | 精确发放时间 |
| scramble 10/25/50/100% | 随机选 p 比例的时间 bin，用同一个随机置换重排这些 bin（所有 700 通道共用该置换） | 每个 bin 的跨通道模式、总脉冲数、各通道放电率 | 时间顺序 |
| time reverse | 沿时间轴翻转整段输入 | 脉冲数量与各 bin 模式 | 顺序方向 |
| amplitude 0.5× / 1.5× | 输入脉冲幅值乘以 0.5 / 1.5（时间位置与脉冲数量不变） | 时间结构、数量 | 突触输入强度 |
| deletion 20% / 50% | 对每个样本的**每个时间 bin、每个通道**独立地以 0.2 / 0.5 概率把输入脉冲置零（`neuro_shd.evaluate` 内置协议，随机生成器种子 6054） | 剩余脉冲的时间位置 | 脉冲数量 |

- **指标**：测试准确率、NLL、hidden spikes/样本、相对 clean 的下降（pp）。随机扰动（jitter / scramble）在 **10 个扰动种子**上重采样，报 mean ± sd。
- **管线校验**：clean 行必须复现首轮（rf 0.9077 / brf 0.9015 / gain 0.8984 / fixed 0.9125）。

## 3.5 设计思想：为什么这样能回答问题

1. **三类扰动对应三种信息**：数量减少（deletion）、强度改变（amplitude）、时间重排（scramble/jitter）。只有控制住数量和强度，才能单独测"时序"。
2. **整段平移作为强对照**：它保留全部相对时序、只改绝对延迟；如果它对结果无影响，就说明网络不依赖绝对时间戳，那么 scramble 的效应确实来自"相对顺序"。
3. **打乱保留放电率**：逐 bin 置换不改变每个通道的总放电数，也不改变每个 bin 的跨通道模式，只破坏顺序——这是"rate code vs temporal code"的经典判别设计。
4. **10 次重采样**：随机置换的方差很大（见 3.7 第 5 条），单次抽样不可靠；用 10 个种子给出误差棒。

## 3.6 实验结果

**表 3.1** SHD 扰动（`results/exp3_shd_table.csv`；随机条件为 10 次重采样的 mean ± sd）

| 条件 | rf | brf | gain | fixed |
| --- | --- | --- | --- | --- |
| clean | 0.9077 | 0.9015 | 0.8984 | 0.9125 |
| shift 1 bin | 0.9059 | 0.9015 | 0.8984 | 0.9143 |
| shift 4 bin | 0.9086 | 0.9033 | 0.8989 | 0.9125 |
| spike jitter σ=1 | 0.8949 | 0.8830 | 0.8684 | 0.8900 |
| spike jitter σ=2 | 0.8794 | 0.8670 | 0.8542 | 0.8754 |
| spike jitter σ=4 | 0.8467 | 0.8326 | 0.8092 | 0.8503 |
| scramble 10% | 0.8726±.021 | 0.8691±.015 | 0.8629±.022 | 0.8867±.012 |
| scramble 25% | 0.8173±.046 | 0.8148±.030 | 0.7989±.055 | 0.8377±.039 |
| scramble 50% | 0.5211±.088 | 0.5822±.079 | 0.4743±.089 | 0.5687±.086 |
| scramble 100% | 0.0799 | 0.1330 | 0.0897 | 0.1321 |
| time reverse | 0.1352 | 0.1652 | 0.1533 | 0.1299 |
| amplitude 0.5× | 0.7849 | 0.8039 | 0.6921 | 0.7650 |
| amplitude 1.5× | 0.8710 | 0.8732 | 0.8458 | 0.8507 |
| deletion 20% | 0.8874 | 0.8905 | 0.8812 | 0.9055 |
| deletion 50% | 0.7818 | 0.8043 | 0.7032 | 0.7739 |
| hidden spikes/样本（clean） | 4720 | 3488 | 4859 | 4996 |

![图 3.1 SHD 扰动](results/exp3_shd_perturb.png)

## 3.7 实验结论

1. **网络不依赖绝对时间戳。** 依据：表 3.1 的 shift 1/4 bin 行——四种模型准确率变化为 −0.18～+0.18 个点（rf 0.9077→0.9059/0.9086，brf 0.9015→0.9015/0.9033，gain 0.8984→0.8984/0.8989，fixed 0.9125→0.9143/0.9125），即整段平移 4–16 ms 不影响结果。
2. **破坏时间顺序的代价很大，但四种网络几乎一样。** 依据：表 3.1 的 scramble 行——置换 25% 的时间 bin 后，四种模型准确率下降 7.5–9.9 个点（rf 0.8173±.046、brf 0.8148±.030、gain 0.7989±.055、fixed 0.8377±.039）；置换 50% 后下降 31.9–42.4 个点（rf 0.5211±.088、brf 0.5822±.079、gain 0.4743±.089、fixed 0.5687±.086），跨 10 次重采样的标准差 7.9–8.9 个点，模型间差异落在误差内；置换 100% 后准确率 0.0799–0.1330（20 类，机会水平 0.05）。
3. **BRF 对小幅时间抖动反而略敏感。** 依据：表 3.1 的 spike jitter σ=4 行——brf 0.8326（−6.89 pp）、rf 0.8467（−6.10 pp）、fixed 0.8503（−6.22 pp）、gain 0.8092（−8.92 pp）；该条件的跨种子 sd 仅 0.0022–0.0043（`results/exp3_seedsweep.json`），排序稳定。
4. **BRF 的优势出现在"脉冲数量/输入强度"扰动上，而不是时间结构上。** 三条并列证据，全部来自表 3.1：
   - **随机删除 50% 输入脉冲**（每个样本的每个时间 bin、每个通道独立以 0.5 概率置零）：brf 0.9015→0.8043（−9.72 pp），rf 0.9077→0.7818（−12.59 pp）——表 3.1 deletion 50% 行；
   - **输入幅值缩放到 0.5×**（脉冲时间与数量不变，等效突触输入减半）：brf 0.9015→0.8039（−9.76 pp），rf 0.9077→0.7849（−12.28 pp）——表 3.1 amplitude 0.5× 行；
   - **放电代价**：干净输入下 hidden spikes/样本 brf 3488、rf 4720，brf 为 rf 的 **73.9%**——表 3.1 最后一行。
   即：BRF 在"压低输入能量"的两类扰动下更稳，同时它本来就多稀疏；这与 BRF 论文 A.10 的"稀疏 vs 删除鲁棒性权衡"一致，而不是"更强的时序编码"。
5. **单次随机扰动会给出错误结论。** 依据：`results/exp3_shd_perturb.json`（单次，种子 412）中 scramble 50% 为 rf 0.4307 vs brf 0.6201；10 次重采样（`results/exp3_seedsweep.json`）后为 rf 0.5211±.088 vs brf 0.5822±.079，误差重叠。因此 3.7 第 2 条的结论必须按 10 次均值来读。

---

# 4. 三个实验放在一起看

| | 实验 1 | 实验 2 | 实验 3 |
| --- | --- | --- | --- |
| 类型 | 现有 benchmark 上的新协议 | 自建反事实 case | 现有 benchmark 上的新扰动 |
| 用到的模型 | 11 个 parity | 11 个 parity | 4 个 SHD |
| 需要新数据/训练 | 否 / 否 | 否 / 否 | 是（SHD 官方包）/ 否 |
| 主要结论 | certainty 不能有效早停；变体差异仅在早期 tick（表 1.1–1.3） | 16 位是严格前缀算法；64 位算法只覆盖前 ~24 位（表 2.1） | 时序破坏代价大但四者相同；BRF 优势来自稀疏放电（表 3.1） |
| 对"BRF 有什么用"的回答 | 计算效率有微弱优势（4 个 tick，表 1.2） | 已学部分的传播更远（表 2.1） | 没有时序优势；优势在稀疏/抗能量扰动（表 3.1） |

**综合判断**：CTM-BRF 相对 NLM 的收益是"更早收敛 + 在已学部分传播更远"，而不是"更准"或"更依赖时序"。这与两轮原始报告里"差异集中在部分前缀、整序列准确率均为 0"的观察一致（首轮 §4、二轮 §3–4）。

---

# 5. 限制

1. 每个变体只有一个训练 seed（权重已发布，无法重训），因此变体间差异没有训练方差；实验 1/2 的置信区间来自测试样本 bootstrap，实验 3 来自扰动种子。
2. certainty 是"1 − 归一化熵"，跨任务/跨长度不可直接比较绝对值；实验 1 的主分析改用 coverage，正是为此。
3. 实验 1 的停机阈值在评测集上按分位数取（in-sample），只影响 coverage 定义；严格做法应在验证集校准后冻结。
4. SHD 侧是原作者 700–128–20 脉冲网络，**不是 CTM**；实验 3 的结论只适用于该实现。
5. CTM 侧缺少 ALIF（纯适应、无共振）对照；"共振 vs 适应"的 2×2 设计仍缺一格，需训练才能补。
6. 实验 2 的 S(i) 与模型自身的位置准确率分布耦合（常数预测无法被翻转），解释时必须结合首轮的逐位置准确率。

---

# 6. 复现

```bash
# 环境
source /home/cyzhang/3D-agent-鹈鹕/ctm-venv/bin/activate

# 实验 1（分钟级）
python experiments/neuro_20261205_three_benchmarks/code/exp1_halt.py

# 实验 2（约 3 分钟）
python experiments/neuro_20261205_three_benchmarks/code/exp2_causal.py --length 16 --samples 2048
python experiments/neuro_20261205_three_benchmarks/code/exp2_causal.py --length 64 --samples 1024
python experiments/neuro_20261205_three_benchmarks/code/exp2_plot.py

# 实验 3（需先下载 SHD 官方包；主运行约 2 分钟，10-seed 重采样约 5 分钟）
python experiments/neuro_20261205_three_benchmarks/code/exp3_shd_perturb.py
python experiments/neuro_20261205_three_benchmarks/code/exp3_seedsweep.py
python experiments/neuro_20261205_three_benchmarks/code/exp3_plot.py
```

文件：`results/exp1_halt_all.json`、`exp1_halt_summary.csv`、`exp1_halting.png`；`exp2_causal_parity16/64.json`、`exp2_causal_table.csv`、`exp2_causal.png`；`exp3_shd_perturb.json`、`exp3_seedsweep.json`、`exp3_shd_table.csv`、`exp3_shd_perturb.png`。
