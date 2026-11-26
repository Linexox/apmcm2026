# 2026 APMCM Problem C 中文论文初稿

[main.pdf](main.pdf) 是已编译初稿。[main.tex](main.tex) 为主入口，包含摘要、背景、总体框架、综合讨论、参考资料和末页核心结论表；[q1.tex](q1.tex)、[q2.tex](q2.tex)、[q3.tex](q3.tex)、[q4.tex](q4.tex) 分别对应四问。Chapter 1–7 的章末各有一份可复制的 `Section Symbol & Output Registry`。Chapter 2 的英文总体架构图由 LaTeX `picture` 排版，Q2 与 Q3 作为并列证据，仅在 Q4 汇合模型输出，不逐行连接。

## 编译与检查

从仓库根目录执行。无缓存时编译三遍，使目录、公式、图表引用及 PDF 书签稳定：

```sh
cd outputs/papers/03b50f0be9c5d3b54d085bcec690bfd2f3f2f690
for pass in 1 2 3; do
  xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error main.tex || exit 1
done
```

实际使用 TeX Live 2025/Debian 的 XeLaTeX 与 `ctexrep`/Fandol 字体。从无缓存开始三遍均退出 `0`，第 2、3 遍的 `.aux`、`.toc`、`.out` 校验和相同。最终为 52 页 A4 PDF；末遍无未解析引用、缺字、编译警告或溢出。PDF 核对了 7 份章末登记、16 幅图（15 张原图加 1 幅架构示意图）、27 张英文表、98 个引用标签及 17 处可检索缺项。已清除编译缓存，保留 PDF 和源；未改依赖、未重跑建模或生成新统计图。

## 数值与图件溯源

数值只使用四问交付单及其 `tables/` 下的 CSV。数值冲突采用含明确字段名的明细 CSV：Q3 交付摘要的卡方 `p` 值误用了 Fisher 的结果，正文采用 `paired_tests.csv` 的两条独立记录；Q4 权重摘要重复了首位半径，正文采用逐叫声的 `weight_sensitivity.csv` 与 `ranking_stability.csv`。Q2 原矩阵的名义距离格数不是有效长表的观测数；Q1 的结构缺失不进入相应的秩比较。

方法参数复核以已提交的 `src/apmcm2026/q*_solver.py` 为准，单位和测量定义核对 [正式题目](../../../docs/problemC/2026%20APMCM%20Problem%20C.pdf)及[数据发布者的方法文档](https://doi.org/10.12688/openreseurope.24618.1)。已补录 Q1 的分类种子、分类器配置和 `PulseRate` 单位（Hz），以及 Q3 的正则化、回变换处理和重抽样设置。Q3 响应率先筛 `Type`/`CallType` 再在组内抽 `expID`；系数 Bootstrap 从全体 `expID` 整对抽样。`110` 的 flat 系数支持固定协变量下模型概率上升的方向判断，不提供绝对概率或显著性结论。

编译时保留仓库相对目录。每行图件来自 `../../qN/figures/`，同一行的坐标文件位于 `../../qN/plot_data/`，只作追溯索引。正文的数值不从图像或坐标文件读取。

| Question | Existing figure | Coordinate index |
| --- | --- | --- |
| Q1 | `acoustic_distributions.png` | `acoustic_distributions.csv` |
| Q1 | `confusion_matrices.png` | `confusion_matrix.csv` |
| Q1 | `feature_ranking.png` | `feature_ranking.csv` |
| Q1 | `model_metrics.png` | `model_metrics.csv` |
| Q1 | `pca_scatter.png` | `pca_scatter.csv` |
| Q1 | `playback_response_rates.png` | `playback_response_rates.csv` |
| Q1 | `propagation_correlations.png` | `propagation_correlations.csv` |
| Q2 | `decay_curves.png` | `decay_curves.csv` |
| Q3 | `latency_distance.png` | `latency_distance.csv` |
| Q3 | `response_prob_distance.png` | `response_prob_distance.csv` |
| Q3 | `response_rate.png` | `response_rate.csv` |
| Q3 | `state_distribution.png` | `state_distribution.csv` |
| Q4 | `index_profiles.png` | `index_profiles.csv` |
| Q4 | `ranking_stability.png` | `ranking_profiles.csv` |
| Q4 | `sensitivity_radii.png` | `sensitivity_profiles.csv` |

## 需人工确认的 `[MISSING_VALUE]`

正文可检索到 17 处标记。以下为源资料或项目统计交付未给出的记录、估计或验证，不将它们填成零，也不从其他量反推新统计值。

### Q1：声学分类

- 逐条样本的验证折归属清单。
- 录音个体或场次的分组信息及独立验证。
- 前两个主成分的载荷与解释方差比例。
- 去除缺失模式相关特征后的消融结果。

### Q2：传播衰减

- 逐条剔除或缺失的原因、行号到原始录音对的映射及跨距离或跨指标的可核验配对关系。数据发布者已经给出通用的噪声剔除规则。
- 独立传播试验或留出距离的预测验证。
- 三档识别阈值的独立行为标签或心理声学校准。

### Q3：配对回放与延迟

- 自然叫声与对照的配对响应率差区间。
- 固定情景下自然三类逐状态的点预测、差异区间或正式对比检验。
- 正延迟的预测区间；点预测直接作指数回变换，不作均值偏差校正。
- 发声次数、抬头持续时间和靠近持续时间的强度估计或代表性预测；现表只报告起始延迟与发生概率。
- 靠近正延迟回归系数的标准误、检验统计量和显著性。
- 正延迟模型的留出预测误差和残差诊断。

### Q4：通信效能与保护情景

- 直接接入八状态联合概率后得到的有效半径与情景结果；交付半径使用总体响应代理。
- 固定距离、同情境下，实测噪声对总体或个体行为响应的影响。
- 综合指数、双门槛半径、响应数的联合置信区间及排序不确定性。
- `200–256 m` 行为外推的独立回放验证。
