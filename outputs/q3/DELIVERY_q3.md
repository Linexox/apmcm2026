# Q3 交付单：海上回放实验的行为响应建模

## 核心数值结论

- **总体响应率**：自然 call 为 0.647（n=139，Wilson 95% CI 0.565–0.722），control 为 0.129（n=139，0.084–0.195）；139 个配对 expID 的 McNemar 精确 p=7.748e-20。
- **总体模型**：5 折 `GroupKFold(expID)` ROC-AUC=0.832±0.031，balanced accuracy=0.780；`Type_call` OR=12.72，bootstrap 95% CI 7.16–25.24。
- **8 状态联合模型**：g=8，状态字符串顺序为 HeadsUp–Vocal–Approach；样本内 accuracy=0.680，log-loss=0.962。`state_anchors.csv` 给出 Context=after、Npenguins=8、50/100/150 m、flat/mod/tv/control 的 96 个模型概率。
- **配对差**：总体 ResponseYesNo 的 call−control 差为 0.518，bootstrap 95% CI 为 0.432–0.604；HeadsUp/Vocal/Approach 的可估计配对差见 `paired_difference_ci.csv`。
| 配对指标 | call−control | bootstrap 95% CI |
| --- | ---: | ---: |
| overall_response | 0.518 | 0.432–0.604 |
| HeadsUp | 0.302 | 0.223–0.388 |
| Vocal | 0.511 | 0.424–0.597 |
| Approach | 0.165 | 0.108–0.230 |

## 数据口径、编码与证据边界

- 数据为 278 行、139 个 expID，call/control 完全配对；Npenguins 中位数为 8，Distance 单位为 m，latency 与 duration 单位为 s，VocalNcalls 单位为次。
- 总体 logistic 和三项行为概率使用 pooled 设计：Context 参考 after，CallType 参考 tv（control 由 `Type_call=0` 表示），Distance/Npenguins 使用全样本 z 分数。系数 bootstrap、响应率 bootstrap、配对差 bootstrap 都按 expID 重抽样；验证折按 expID 分组。
- `Approach` 阳性仅 23 例；观测 8 状态计数为 000/001/010/011/100/101/110/111 = 170/1/34/5/23/3/28/14。含 Approach 的稀疏状态和 control 下未观测的靠近状态不支持稳定的单项系数显著性结论。
- 联合模型的类型间比较是条件预测对比，不是随机化处理效应；50–150 m 的 anchor 是模型外推/插值结果，不能替代该距离每个叫声类型的完整观测配对。

## 统一 8 状态 anchor 概率

下表为 `state_anchors.csv` 的宽表摘录；完整长表仍保留三位状态字符串和单一 `probability` 字段。

| CallType | Distance (m) | 000 | 001 | 010 | 011 | 100 | 101 | 110 | 111 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| flat | 50 | 0.351 | 0.006 | 0.149 | 0.011 | 0.066 | 0.023 | 0.313 | 0.082 |
| flat | 100 | 0.383 | 0.003 | 0.227 | 0.011 | 0.044 | 0.006 | 0.270 | 0.058 |
| flat | 150 | 0.388 | 0.001 | 0.320 | 0.009 | 0.027 | 0.001 | 0.215 | 0.038 |
| mod | 50 | 0.321 | 0.008 | 0.108 | 0.061 | 0.150 | 0.033 | 0.184 | 0.136 |
| mod | 100 | 0.374 | 0.004 | 0.176 | 0.060 | 0.106 | 0.008 | 0.169 | 0.103 |
| mod | 150 | 0.399 | 0.002 | 0.262 | 0.054 | 0.069 | 0.002 | 0.142 | 0.071 |
| tv | 50 | 0.325 | 0.009 | 0.239 | 0.026 | 0.123 | 0.025 | 0.133 | 0.120 |
| tv | 100 | 0.343 | 0.004 | 0.352 | 0.023 | 0.078 | 0.006 | 0.111 | 0.082 |
| tv | 150 | 0.329 | 0.001 | 0.470 | 0.018 | 0.045 | 0.001 | 0.084 | 0.051 |
| control | 50 | 0.841 | 0.002 | 0.026 | 0.003 | 0.109 | 0.004 | 0.008 | 0.008 |
| control | 100 | 0.877 | 0.001 | 0.038 | 0.003 | 0.069 | 0.001 | 0.007 | 0.005 |
| control | 150 | 0.892 | 0.000 | 0.054 | 0.002 | 0.043 | 0.000 | 0.005 | 0.003 |

以自然叫声相对 control 的最大绝对 anchor 差为例，tv 在 150 m 的状态 000 差值为 -0.564；各状态、各距离的差值见 `state_anchor_contrasts.csv`。这些概率由同一个 g=8 multinomial logistic 产生，稀疏状态的数值应作为方向性/情景化证据。

## 总体 logistic 系数

`logit(P(Response=1)) = β₀ + βᵀx`，完整系数、OR 和 expID bootstrap 区间：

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

## 两部分延迟模型与正延迟预测区间

对每个行为先拟合响应概率，再在 `YesNo=1` 且 `latency>0` 的样本上拟合 `log(latency)`；NA 和 0 不进入正延迟回归。正延迟观测中位数：HeadsUp=2.0s, Vocal=3.1s, Approach=8.0s。`latency_prediction_intervals.csv` 给出每个代表条件的正延迟点预测及 log-scale OLS 95% prediction interval 回变换后的秒数；`reported_latency` 仍按响应概率 0.5 门槛写“无响应”。

| 条件 | 预测误差 | 均值 | SD |
| --- | --- | ---: | ---: |
| HeadsUp | log_rmse | 0.708 | 0.057 |
| HeadsUp | log_mae | 0.605 | 0.047 |
| HeadsUp | backtransformed_rmse | 1.977 | 0.530 |
| HeadsUp | backtransformed_mae | 1.478 | 0.212 |
| Vocal | log_rmse | 0.826 | 0.118 |
| Vocal | log_mae | 0.688 | 0.087 |
| Vocal | backtransformed_rmse | 4.808 | 3.329 |
| Vocal | backtransformed_mae | 2.985 | 1.300 |
| Approach | log_rmse | 0.729 | 0.263 |
| Approach | log_mae | 0.623 | 0.264 |
| Approach | backtransformed_rmse | 8.856 | 6.554 |
| Approach | backtransformed_mae | 6.935 | 5.390 |

| 行为 | n | rank | dof | log 残差 RMSE | log 残差偏度 |
| --- | ---: | ---: | ---: | ---: | ---: |
| HeadsUp | 59 | 8 | 51 | 0.592 | 0.047 |
| Vocal | 81 | 8 | 73 | 0.760 | 0.322 |
| Approach | 23 | 7 | 16 | 0.552 | -0.442 |

Approach 的正延迟设计秩受 call-only 阳性样本限制；不可识别的单项参数不报告显著性。残差诊断仅描述全样本正延迟 OLS，不宣称替代混合模型或后验诊断。

## 强度统计、起始延迟关系与代表性条件

强度模型不把事后强度作为事前输入。每项强度只在对应行为已发生且强度>0 的记录上拟合 `log(intensity)`；NA 与 0 分开计数。起始延迟关系为同一响应记录中完整 onset latency 与正强度的 Spearman 关联，不是因果效应。

| 行为 | 单位 | 正强度 n | 条件中位数 | 经验 95% 区间 | Spearman rho | 关系 n |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| HeadsUp | s | 68 | 19.00 | 6.35–60.00 | -0.081 | 68 |
| Vocal | calls | 81 | 3.00 | 1.00–13.00 | -0.404 | 81 |
| Approach | s | 23 | 32.00 | 16.65–60.00 | 0.336 | 23 |

| 行为 | 条件强度验证误差 | 均值 | SD |
| --- | --- | ---: | ---: |
| HeadsUp | log_rmse | 0.593 | 0.085 |
| HeadsUp | log_mae | 0.484 | 0.079 |
| HeadsUp | backtransformed_rmse | 13.513 | 3.522 |
| HeadsUp | backtransformed_mae | 10.470 | 2.899 |
| Vocal | log_rmse | 0.772 | 0.130 |
| Vocal | log_mae | 0.617 | 0.108 |
| Vocal | backtransformed_rmse | 3.052 | 1.459 |
| Vocal | backtransformed_mae | 2.119 | 0.874 |
| Approach | log_rmse | 0.680 | 0.280 |
| Approach | log_mae | 0.608 | 0.249 |
| Approach | backtransformed_rmse | 31.720 | 25.222 |
| Approach | backtransformed_mae | 26.575 | 19.291 |

`representative_intensity_predictions.csv` 提供 after、Npenguins=8、Distance=50/100/150 m、flat/mod/tv/control 的条件强度预测、正强度预测区间、响应概率和“无响应”标签。强度数值均是“给定该行为响应”的条件预测；“无响应”不等于未感知声音刺激。

## 原有与新增口径

- 原有 `representative_predictions.csv` 字段保持兼容，继续报告三项行为概率与起始延迟；其延迟展示规则不改。
- 新增 `state_anchors.csv`：统一 g=8 模型在固定代表条件下的八状态概率，字段固定为 `call_type,distance_m,state,probability`。
- 新增 `state_anchor_contrasts.csv`、`paired_difference_ci.csv`：分别用于类型间组合概率差与配对 call−control 差区间。
- 新增 `latency_prediction_intervals.csv`、`latency_residual_diagnostics.csv`：补充正延迟预测区间、按 expID 留出误差和残差诊断。
- 新增 `intensity_summary.csv`、`intensity_coefficients.csv`、`intensity_model_metrics.csv`、`representative_intensity_predictions.csv`：补充三项强度的条件统计、可复现预测和分组验证。

## 文件索引

| 文件 | 用途 |
| --- | --- |
| `tables/state_anchors.csv` | Q4/Q3 共同使用的 g=8 条件状态概率接口 |
| `tables/state_anchor_contrasts.csv` | flat/mod/tv 相对 control 的逐状态概率差 |
| `tables/paired_difference_ci.csv` | expID 配对 call−control bootstrap 95% CI |
| `tables/latency_prediction_intervals.csv` | 正延迟点预测与 95% prediction interval |
| `tables/latency_residual_diagnostics.csv` | 正延迟 log OLS 残差诊断 |
| `tables/intensity_summary.csv` | 三项强度的条件分布与 onset 关联 |
| `tables/intensity_coefficients.csv` | 条件强度 log OLS 系数；不可识别项保留 NA |
| `tables/intensity_model_metrics.csv` | 条件强度按 expID 分组留出误差 |
| `tables/representative_intensity_predictions.csv` | 代表条件强度点预测、区间及“无响应”标签 |
| `tables/representative_predictions.csv` | 原有兼容的响应概率/起始延迟表 |
| `tables/multinomial_coefficients.csv` | g=8 统一 multinomial 系数 |
| `tables/multinomial_metrics.csv` | g=8 accuracy/log-loss |
| `figures/*.png` 与 `plot_data/*.csv` | 已有 Q3 图件及逐点坐标 |

### 边界条件与局限性

总体和行为 logistic 是 pooled 模型，未估计 expID 随机截距；multinomial 稀疏状态的系数与 anchor 概率不适合当作稳定显著性证据。正延迟区间是 log-OLS 的条件 prediction interval，不含“是否响应”的不确定性，也没有把回变换偏差校正成总体均值。强度与 onset 的相关性受响应筛选、样本量和观测机制影响；不可识别的参数不作显著性推断。
