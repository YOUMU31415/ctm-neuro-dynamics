# CTM 神经元动力学：振荡与活动依赖适应

本项目在保留 CTM 的 attention、synchronization 和内部计算循环的前提下，替换 neuron-level MLP，研究振荡、BRF-inspired 反馈和输入增益调节的计算作用。同时使用独立的 SHD 脉冲网络分析 BRF 的活动稀疏性与扰动表现。

## 实验与结果

所有主要训练对照使用 seed 412。Parity16 与 Parity64 分别训练，不是跨长度泛化评估。SHD 使用 BRF 作者的脉冲网络，不是 CTM。

| 模型 | Parity64 位置准确率 | Parity16 完整序列准确率 |
|---|---:|---:|
| 原始 neuron-level MLP | 64.25% | 96.84% |
| Oscillator | 64.20% | 99.82% |
| BRF-inspired | 67.07% | 99.82% |
| BRF detached feedback | 67.45% | 99.80% |
| BRF learnable adaptation | 63.58% | 99.92% |

Parity64 所有模型的完整序列准确率均为 0。SHD 的 RF/BRF 干净准确率分别为 90.77%/90.15%；BRF 隐藏层 spike 数减少约 26.1%，删除 50% 输入事件时准确率高 1.68 个百分点。活动数不是实测能耗。结果为单 seed 实验，不作稳定排名或 SOTA 声明。

## 目录

```text
experiments/neuro_20261202/         # 首轮：Parity64、SHD、机制探针
experiments/neuro_20261202_round2/  # 后续：Parity16、梯度/参数对照、干预与转换
reports/round1/                    # 首轮离线 HTML 与汇总 JSON
reports/round2/                    # 后续离线 HTML 与汇总 JSON
docs/                             # 复现步骤、环境、来源与发布清单
scripts/                          # 仓库检查和隔离重建报告
```

保留两轮目录名称以维持原脚本的相对路径依赖。核心实现见 `experiments/neuro_20261202_round2/code/models/recurrent_neuron.py` 和 `code/neuro_followup.py`。`models/ctm.py` 是 CTM 接入位置。原始配置、指标、进度日志保存在各轮 `results/`。

## 快速检查与重建报告

Python 3.11：

```bash
python scripts/verify_repository.py
python -m pip install -r requirements-report.txt
python scripts/rebuild_report.py
```

重建输出位于 `build/reproduction/neuro_20261202_round2/report/index.html`。脚本在副本中运行，不覆盖归档证据，并检查重建的汇总指标与已交付结果一致。此操作从保存的实验指标生成报告，不重新执行模型推理或训练。

## 重新训练

参见 [复现说明](docs/REPRODUCING.md)。训练代码沿用 CUDA API，在原实验中通过 HIP 执行；需要兼容的 GPU PyTorch 环境。原实验环境记录见 `docs/environment_round2.json`。

仓库不含原始数据集、缓存及任何模型权重。checkpoint 清单保存的是文件大小与哈希，不是权重文件。已训练模型的重新评估、冻结模型干预及转换，需要另外取得对应 checkpoint；也可以按原协议重新训练得到新 checkpoint。

## 来源与范围

本仓库基于 CTM 与 BRF 上游代码；许可与论文见 [来源说明](docs/ATTRIBUTION.md)。部分上游辅助模块保留以避免破坏导入链，不表示本研究运行过这些模块对应的 benchmark。

本次整理没有改变训练超参数、数据划分、损失或模型计算；移除了原服务器账号路径、运维启动脚本及无关示例。源文件校验映射见 `docs/source_manifest.json`，已脱敏文件见 `docs/sanitized_files.json`。历史 config 中的源码哈希仍指原实验代码。
