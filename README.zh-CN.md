# STHGNN 疾病监测

**异构时空图神经网络：结合个人、家庭和区域数据，预测瑞典各社区的 COVID-19 住院情况**

[![tests](https://github.com/xi2618zh-s/sthgnn-disease-surveillance/actions/workflows/ci.yml/badge.svg)](https://github.com/xi2618zh-s/sthgnn-disease-surveillance/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![PyTorch Geometric](https://img.shields.io/badge/PyTorch%20Geometric-3C2179)
[![MSc thesis](https://img.shields.io/badge/MSc%20thesis-Lund%20University-0B2A55)](https://lup.lub.lu.se/student-papers/search/publication/9252377)
![Privacy-safe](https://img.shields.io/badge/data-synthetic%20only-2EA043)

[English](README.md) | 简体中文

**[📄 阅读硕士论文](https://lup.lub.lu.se/student-papers/search/publication/9252377)** · [隐私与范围](docs/privacy-and-scope.md) · [合成数据示例](examples/synthetic_demo.py)

大多数传染病预测模型把每个区域当作一个同质节点，丢失了区域内住着谁、家庭如何构成等信息。本硕士论文项目构建了 **STHGNN**：在同一张类型化图中连接个人、家庭和社区（DeSO）节点，预测 2020 年瑞典各 DeSO 在 3、7、14、21 天后的 COVID-19 住院记录数。本仓库是该模型公开的、隐私安全的参考实现。

![STHGNN 预测流程：HGT 上下文编码器、空间 GAT、时间 Transformer、Softplus 输出层](docs/assets/architecture.png)

## 亮点

- **多层级图：** 个人、家庭、DeSO 三类节点和类型化关系，由两阶段异构图 Transformer（个人 → 家庭 → 区域）编码。
- **空间排序最优：** 论文中，STHGNN 在四个预测步长上的 DeSO 级平均空间排序表现均优于 LSTM、STGCN 和 Graph WaveNet；相比只用区域数据，加入家庭信息的提升最明显，尤其在 14 天步长。
- **可解释：** 通过消融、积分梯度、时间遮挡和人群分层分析，说明哪些信息来源、特征和输入日期在驱动预测。
- **隐私优先设计：** 受管控的登记数据从不离开安全环境；本仓库只用合成图即可端到端运行。

## 工作原理

![研究流程：数据处理、异构图构建、STHGNN 预测、评估与解释](docs/assets/workflow.png)

1. **异构上下文编码器：** HGT 层把类型化信息从个人传到家庭，再从家庭和个人传到 DeSO，每个区域和日期使用采样的邻域。
2. **空间编码器：** 图注意力在相邻 DeSO 之间传播每日区域信号（含自环）。
3. **时间编码器：** Transformer 在 14 天的每日快照上做注意力，取最后一个时间步送入输出层。
4. **输出层：** Softplus 回归层输出非负预测，每个预测步长单独训练一个模型。

<details>
<summary><strong>论文中的完整架构与评估图（图 3.1）</strong></summary>

![STHGNN 架构与流程，论文图 3.1](docs/assets/sthgnn_overview.jpg)

</details>

## 结果（来自论文）

以下图片引自[已发表的论文](https://lup.lub.lu.se/student-papers/search/publication/9252377)，只包含全国总量和按随机种子汇总的结果，本仓库不包含任何 DeSO 级或分组输出。

**全国预测。** 2020 年全国每日住院记录的观测值与 3、7、14、21 天步长的预测值，对比 STHGNN 与 LSTM、STGCN、Graph WaveNet 基线（论文图 4.2）。预测为所有 DeSO 之和，测试期为 11–12 月。

![全国每日 COVID-19 住院：观测值与 STHGNN 及基线在四个步长上的预测](docs/assets/national_forecast.png)

**哪些输入有帮助。** 四种输入配置的每日 DeSO 级排序表现（AP lift，论文图 4.3）。相比只用 DeSO 数据，加入家庭信息的提升最明显，尤其在 14 天步长。

<p align="center"><img src="docs/assets/ap_lift_inputs.png" width="85%" alt="四种输入配置在四个步长上的平均每日 AP lift"></p>

## 快速开始

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python examples/synthetic_demo.py  # 在随机合成图上做一次前向传播
python -m unittest discover -s tests -v
```

示例会输出一个有限、非负、形状为 `[batch, areas]` 的预测张量。

## 公开内容与保留内容

| 本仓库包含 | 保留在安全研究环境中 |
| --- | --- |
| 通用 STHGNN 架构 | 个人和家庭层面的登记数据 |
| 合成图生成器和前向传播示例 | 数据结构、字段映射和私有文件名 |
| 基于随机数据的测试，包括仓库政策检查 | 基于受限数据的预处理、训练和评估流程 |
| 隐私政策和局限性说明 | 模型权重、嵌入、预测结果、日志和结果表 |

本仓库中没有任何文件来自受限数据集，示例也无法重建研究人群。完整结果见[论文](https://lup.lub.lu.se/student-papers/search/publication/9252377)，README 只转载了其中两张全国层面的图。

<details>
<summary><strong>局限性</strong></summary>

- 本仓库不复现论文结果，不证明临床价值，也不是可部署的监测系统。合成模型使用通用特征维度和随机数值。
- 论文中，STHGNN 在部分步长上的优势较小，也没有稳定延伸到市级计数准确度；研究没有单独证明异构图结构本身带来的收益。
- 论文评估受限于稀疏的结局、较少的训练次数和受约束的邻域采样（每个 DeSO 和锚定日采样 8 个家庭、每个家庭 4 人）。
- 研究是回顾性的，且依赖具体情境。把该模型用于其他数据集属于新实验，需要独立验证、数据治理和伦理审查。

</details>

## 引用

请引用论文：

> Zhang, X. (2026). *Heterogeneous explainable spatiotemporal graph neural networks for disease outbreak surveillance using individual and aggregated-level data.* MSc thesis, Department of Earth and Environmental Sciences, Lund University. Student thesis series INES 792. https://lup.lub.lu.se/student-papers/record/9252377

软件引用信息见 [`CITATION.cff`](CITATION.cff)。

## 许可

目前未授予开源许可证。本仓库用于作品集展示和研究透明，复用或再分发前请联系作者。
