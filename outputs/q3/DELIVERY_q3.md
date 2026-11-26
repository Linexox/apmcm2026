# Q3 交付单：海上回放实验的行为响应建模

## 核心数值结论

- **总体响应率**：自然 call 的 ResponseYesNo 率为 0.647（n=139，Wilson 95% CI 0.565–0.722），control 为 0.129（n=139，0.084–0.195）。McNemar 精确检验 p=7.748e-20，Fisher 精确检验 OR=12.35。
- **分类差异**：CallType 分组下 flat/mod/tv/control 的响应率分别为 0.604/0.636/0.690/0.129，卡方检验 p=1.919e-19。
- **总体响应 logistic**：5 折分组交叉验证（GroupKFold 按 expID，保持 call/control 配对同折）ROC-AUC=0.832±0.031，balanced accuracy=0.780。Type_call（自然叫声相对 control）的 OR=12.72。
- **行为组合（8 状态）**：control 仅出现 无响应/仅抬头/仅发声 三种状态（概率 0.871/0.094/0.036），从不靠近；call 覆盖全部 8 种状态。统一 multinomial logistic 样本内 accuracy=0.680、log-loss=0.962。
- **两部分延迟模型**：对 HeadsUp/Vocal/Approach 分别拟合 响应概率(logistic)+log(延迟)(OLS)。观测中位延迟为 HeadsUp=2.0s, Vocal=3.1s, Approach=8.0s，正延迟样本数为 HeadsUp=59, Vocal=81, Approach=23。

## 数据口径与实验设计

- 样本共 278 行 = 139 个 expID 的完全配对（每个 expID 各含 call 与 control 一次）。响应率 CI、系数 bootstrap 和 5 折 GroupKFold 均按 expID 簇处理，McNemar 检验使用同一配对表。
- Npenguins 全样本中位数为 8（范围 1–40）；Distance 观测值为 5;10;20;30;40;50;60;70;80;100;120;150;200 m。
- 稀疏性：Approach 阳性仅 23 例，8 状态中 仅靠近/抬头+靠近/发声+靠近 的 n 分别为 1/3/5，其 multinomial 系数不稳定，见文末局限。

## 预测变量编码与模型

预测设计矩阵采用满秩嵌套编码，同时纳入 Type 与 CallType 且无共线性：

- Context_commuting、Context_searching（参考水平 after）
- Type_call（自然叫声相对 control）
- CallType_flat、CallType_mod（自然叫声内，参考水平 tv）
- Distance_z、Npenguins_z（z 标准化：Distance 均值 80.3±43.4 m，Npenguins 均值 10.8±9.6）

**总体响应 logistic**：`logit(P(Response=1)) = β₀ + βᵀx`，x 为上述 7 列。系数与 OR（bootstrap 95% CI）：

| 项 | 系数 | OR (95% CI) | 解释 |
| --- | ---: | ---: | --- |
| Intercept | -1.962 | 0.141 (0.06–0.27) | 参考组对数优势：after 情境 + control + 平均 Distance/Npenguins |
| Context_commuting | -0.173 | 0.841 (0.40–1.80) | commuting 相对 after |
| Context_searching | 0.490 | 1.632 (0.80–3.36) | searching 相对 after |
| Type_call | 2.543 | 12.716 (7.16–25.24) | 自然叫声(tv 基线)相对 control |
| CallType_flat | -0.157 | 0.854 (0.45–1.61) | flat 相对 tv（自然叫声内） |
| CallType_mod | -0.016 | 0.984 (0.53–2.19) | mod 相对 tv（自然叫声内） |
| Distance_z | -0.126 | 0.882 (0.62–1.22) | Distance 每 +1 SD |
| Npenguins_z | -0.535 | 0.586 (0.39–0.79) | Npenguins 每 +1 SD |

**统一 multinomial logistic**：8 状态 y∈{000,…,111}，`P(y=k) ∝ exp(α_k + β_kᵀx)`，预测变量同上（含 Type、CallType、Context、Distance、Npenguins）。完整 8×8 系数见 `multinomial_coefficients.csv`。

**两部分延迟模型**（对 HeadsUp、Vocal、Approach 各一套）：

1. 响应概率：`logit(P(行为=1)) = β₀ + βᵀx`；
2. 正延迟：`log(latency) = γ₀ + γᵀx + ε`，仅使用该行为 YesNo=1 且 latency>0 的样本；NA 与 0 延迟不参与对数回归。

## 代表性预测表（Npenguins=中位数，Context=after）

| 叫声 | 距离(m) | P(抬头) | 抬头延迟 | P(发声) | 发声延迟 | P(靠近) | 靠近延迟 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flat | 50 | 0.511 | 2.13 | 0.540 | 3.41 | 0.117 | 无响应 |
| flat | 100 | 0.384 | 无响应 | 0.587 | 4.03 | 0.072 | 无响应 |
| flat | 150 | 0.272 | 无响应 | 0.631 | 4.76 | 0.043 | 无响应 |
| mod | 50 | 0.514 | 2.09 | 0.488 | 无响应 | 0.256 | 无响应 |
| mod | 100 | 0.387 | 无响应 | 0.535 | 3.52 | 0.167 | 无响应 |
| mod | 150 | 0.274 | 无响应 | 0.582 | 4.16 | 0.104 | 无响应 |
| tv | 50 | 0.395 | 无响应 | 0.519 | 4.09 | 0.180 | 无响应 |
| tv | 100 | 0.281 | 无响应 | 0.565 | 4.83 | 0.113 | 无响应 |
| tv | 150 | 0.189 | 无响应 | 0.611 | 5.71 | 0.069 | 无响应 |

完整数值（含 control 参考与各概率）见 `tables/representative_predictions.csv`。代表性表固定 `Context=after`，因为题目只指定了群体规模中位数和三个距离。延迟列中“无响应”按预测响应概率 < 0.5 或该叫声×情境没有正延迟样本判定；**这不代表受试个体未感知声音刺激**，仅表示未观察到/未预测到可计数的行为响应。

## 文件索引与作图指南

| 文件 | 内容 |
| --- | --- |
| `tables/data_summary.csv` | 样本规模、expID 配对、Npenguins/Distance 范围 |
| `tables/response_rate.csv` | Type/CallType 分组响应率及 Wilson/bootstrap 95% CI |
| `tables/paired_tests.csv` | McNemar 配对检验、Fisher 精确检验、CallType 卡方 |
| `tables/logistic_overall_coefficients.csv` | 总体响应 logistic 系数、OR、bootstrap CI |
| `tables/logistic_overall_metrics.csv` | 5 折 CV 的 AUC、balanced accuracy |
| `tables/behavior_logistic_coefficients.csv` | HeadsUp/Vocal/Approach 响应概率 logistic 系数与 OR |
| `tables/latency_coefficients.csv` | 三行为 log(延迟) OLS 系数、SE、t、p |
| `tables/latency_model_summary.csv` | 各行为阳性数、正延迟样本数、观测中位/几何均值延迟、R² |
| `tables/latency_missingness.csv` | 按行为和是否响应汇总 NA、0 与正延迟，NA 未被当作 0 |
| `tables/latency_model_metrics.csv` | 三个行为响应概率部分的按 expID 分组交叉验证指标 |
| `tables/state_distribution.csv` | 8 状态观测概率及 bootstrap 95% CI |
| `tables/state_predicted_distribution.csv` | 8 状态观测 vs 模型预测概率（call/control） |
| `tables/multinomial_coefficients.csv` | 8 状态 multinomial 系数矩阵 |
| `tables/multinomial_metrics.csv` | multinomial 样本内 accuracy 与 log-loss |
| `tables/representative_predictions.csv` | 代表性条件预测表（含概率、延迟） |

| 文件 | 横纵轴 | 推荐图表 |
| --- | --- | --- |
| `plot_data/response_rate.csv` | 横轴 CallType，纵轴响应率 | 带误差棒柱状图 |
| `plot_data/state_distribution.csv` | 横轴 8 状态，纵轴概率 | 分组柱状图（call/control） |
| `plot_data/response_prob_distance.csv` | 横轴距离，纵轴响应概率 | 折线图 |
| `plot_data/latency_distance.csv` | 横轴距离，纵轴延迟 | 分面折线图 |

## 局部异常与敏感性规律

- Approach 响应率极低（call 内 n=23/139），其 logistic 与延迟系数 SE 大，预测在 50–150 m 区间多数为“无响应”。
- HeadsUp 存在 9 例 latency=0 的即时响应，未进入 log(latency) 回归。
- control 在三种距离下均未出现靠近行为，因此 8 状态中任何含 Approach 的状态在 control 组观测概率为 0。

### 边界条件与局限性

logistic 采用汇聚样本（pooled）估计，expID 的配对仅在系数 bootstrap 与 McNemar 检验中显式处理，未拟合 expID 随机效应的混合模型，因此系数 SE 可能低估组内相关性。multinomial 的 仅靠近/抬头+靠近/发声+靠近 状态样本极少（n≤5），其系数不可靠。代表性预测固定 Context=after、Npenguins=中位数，且延迟按预测响应概率 0.5 阈值给出，不同 Context 与群体规模会改变绝对值。延迟模型假设 log(latency) 服从线性正态，未做残差诊断扩展。
