# 2026 APMCM Problem C 中文论文详尽初版

本目录对应基线提交 `64c631311df50781a9e085f77df649237f4b2ed8`。`main.tex` 是 XeLaTeX/ctex 主入口，`q1.tex`--`q4.tex` 是四问章节源文件；`main.pdf` 为当前编译结果。旧论文目录 `outputs/papers/03b50f0be9c5d3b54d085bcec690bfd2f3f2f690/` 未作为输出覆盖。

## 编译与实际检查

从本目录执行：

```sh
for pass in 1 2 3; do
  xelatex -no-shell-escape -interaction=nonstopmode -halt-on-error -file-line-error main.tex || exit 1
done
```

本轮从无缓存开始实际执行三遍 XeLaTeX，三遍均退出 `0`，最终生成 **60 页 A4 PDF**。`main.aux` 中有 **17 个 Figure label**、**45 个 Table label**；17 幅图包括 16 张既有 Q1--Q4 raster figure 与 1 幅 Chapter 2 原生 LaTeX 架构图。PDF 文本可检索到 **8 个 `[MISSING_VALUE]`**；末遍无未解析引用、`Overfull`/`Underfull`、缺字或 fatal error。完成检查后已删除 `main.aux`、`main.toc`、`main.out`、`main.log` 等编译缓存，仅保留 PDF 与源文件。

## 写作与数值口径

- 正文为中文；Figure/Table 的 caption、表头、表内字段和图内文字保持英文。
- 所有统计数字只取当前 `outputs/q1/`--`outputs/q4/` 交付报告及其 CSV；不从图像坐标反推数字，不新增实验。
- 方法参数以已提交的 `src/apmcm2026/q*_solver.py` 和正式题目/数据字典为准。Q3 的响应率 Bootstrap 先筛 `Type`/`CallType` 子集，再在子集内按 `expID` 抽样；系数 Bootstrap 对全体 `expID` 的 call/control 整对重抽。二者都保留交付表规定的随机种子和重复次数。
- Q4 以八状态联合 softmax 的 `B_joint = r(1-P_000)` 为主模型；旧总体响应代理只作参照，不覆盖联合结果。默认 `g=8`、`context=after`、`r=1` 时，联合半径为 flat/mod/tv `54.8/119.7/141.8 m`，模型期望响应数为 `5.16/4.90/5.34`。
- Q4 的敏感性表只报告 `joint_softmax` 主模型；`sensitivity_radii.png` 同时展示 `joint_softmax` 与 `overall_proxy` reference 双模型曲线，`sensitivity_profiles.csv` 含两组各 33 行。旧代理仅作图中参照，不进入表格数值或主模型排序结论。
- Q2 与 Q3 是并列证据分支，只在 Q4 的模型输出接口汇合，不逐行连接记录。

## 图件与坐标索引

图像通过论文目录的相对路径引用：`../../q1/figures`、`../../q2/figures`、`../../q3/figures`、`../../q4/figures`。对应 `plot_data/*.csv` 只作可追溯索引，不重复生成图。

| Question | Figure files | Coordinate index |
| --- | --- | --- |
| Q1 | `acoustic_distributions.png`, `confusion_matrices.png`, `feature_ranking.png`, `model_metrics.png`, `pca_scatter.png`, `playback_response_rates.png`, `propagation_correlations.png` | matching names in `../../q1/plot_data/` |
| Q2 | `decay_curves.png` | `decay_curves.csv` |
| Q3 | `latency_distance.png`, `response_prob_distance.png`, `response_rate.png`, `state_distribution.png` | matching names in `../../q3/plot_data/` |
| Q4 | `index_profiles.png`, `ranking_stability.png`, `sensitivity_radii.png` (dual-model/reference), `state_probability_profiles.png` | matching names in `../../q4/plot_data/`; `sensitivity_profiles.csv` contains both model series |

## 需人工确认的 `[MISSING_VALUE]`

以下 8 项是当前交付报告和 CSV 未输出的数值或外部证据；正文保留标记，未用其他字段推算。

### Q1

- 叫声样本的个体或录音场次分组及独立外部验证。

### Q2

- 逐条剔除或缺失原因、原始录音行号映射及跨距离/跨指标的可核验配对关系。
- 独立海上传播试验或外部海况验证。
- 可用于标定三档相关性门槛的独立识别标签或心理声学证据。

### Q3

- 固定情景下自然三类叫声的逐状态概率差异区间或正式对比检验。
- 稀疏靠近模型可识别的单项系数显著性。

### Q4

- 联合有效半径、期望响应数和排名的不确定性区间。
- 从八状态联合概率到个体响应计数的独立校准。

本目录未提交 Git commit，未修改 `data/raw/`、`src/`、`outputs/q1-q4/`、`docs/` 或旧论文目录。
