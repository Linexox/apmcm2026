# Q2 交付单：声音衰减建模与有效通信距离

## 核心数值结论

- **观测基准**：Data03–Data11 的首列实际为 4 m，后续为 8、16、32、64、128、256 m。文件名中的 `correlation1m` 表示参考录音，不表示存在 1 m 观测值，因此曲线和反函数距离均从 4 m 观测基准出发。
- **综合保真度**：CRITIC 权重为 spectrogram=0.2752、amplitude_spectrum=0.2636、amplitude_envelope=0.4612，等权重作为对照。\(F(d)=\sum_jw_j\bar r_j(d)\)，相关系数均值直接进入综合指标，CRITIC 的 min–max 仅用于估计信息量。
- **模型选择**：每类比较渐近指数、幂律和对数线性模型，按 AICc 选择，flat、mod、tv 均选择对数线性模型。
- **有效距离**：potential \(\theta=0.5\) 下 flat/mod/tv 分别为 54.8/119.7/141.8 m。reliable \(\theta=0.7\) 下分别为 14.6/21.9/14.5 m。
- **不确定性**：固定种子 2026 重抽样每个叫声、指标和距离的重复记录 1000 次，三类叫声和三个阈值均无失败拟合。

## 数据检查与指标构造

每个文件按 flat/mod/tv、spectrogram/amplitude_spectrum/amplitude_envelope 映射，原始重复记录保留在 `tables/propagation_long.csv`。范围、重复计数、距离均值单调性和三指标相关矩阵见 `data_inventory.csv`、`summary_by_distance.csv`、`monotonicity.csv` 和 `metric_correlation.csv`。raw 文件未写入。

综合保真度使用 \(F(d)=\sum_jw_j\bar r_j(d)\)，权重非负且和为 1。CRITIC 先对 21 个类别×距离均值按指标做 min–max 标准化，再用标准差与 \(1-r\) 的对比度计算权重，最终 F 使用原始相关性均值。

## 最终模型与阈值距离

对数线性模型为 \(F(d)=a-b\log(d/4)\)，其中 \(d\) 为距离（m），\(a\) 为 4 m 基准保真度，\(b\ge0\) 为衰减率，阈值反函数为 \(d_\theta=4\exp((a-\theta)/b)\)。阈值是识别情景假设，不是已观测标签。

| 叫声 | 选择模型 | 参数 | RMSE | R² | AICc |
| --- | --- | --- | ---: | ---: | ---: |
| flat | log_linear | 0.896263, 0.151394 | 0.0841 | 0.8618 | -27.668 |
| mod | log_linear | 0.899923, 0.117659 | 0.1012 | 0.7219 | -25.063 |
| tv | log_linear | 0.812964, 0.087712 | 0.1076 | 0.5608 | -24.209 |

| 叫声 | potential 0.5 距离（95% CI） | general 0.6 距离 | reliable 0.7 距离（95% CI） |
| --- | ---: | ---: | ---: |
| flat | 54.8 (53.8–55.8) | 28.3 | 14.6 (14.2–15.1) |
| mod | 119.7 (116.4–123.2) | 51.2 | 21.9 (21.5–22.3) |
| tv | 141.8 (138.3–145.4) | 45.3 | 14.5 (14.1–14.9) |

## 权重与阈值敏感性

| 阈值 | CRITIC 排名 |
| --- | --- |
| potential | tv>mod>flat |
| general | mod>tv>flat |
| reliable | mod>flat>tv |

8 个权重情景包含等权、CRITIC 和三个指标各自 ±20% 后归一化的情景。potential 排名在所有情景均为 tv > mod > flat。reliable 下 mod 始终第 1，flat 与 tv 在第 2、3 名之间交换。完整结果见 `sensitivity_weights_thresholds.csv` 与 `ranking_stability.csv`。

## 文件索引与作图指南

| 文件 | 内容 |
| --- | --- |
| `tables/bootstrap_effective_distances.csv` | 叫声×阈值的 Bootstrap 中位距离、95% percentile CI 和失败数 |
| `tables/critic_normalization.csv` | 三指标 min–max 范围、标准差与 CRITIC 对比度 |
| `tables/data_inventory.csv` | 九个原始文件的映射、范围、长表行数和各距离重复数 |
| `tables/effective_distances.csv` | CRITIC 综合保真度的三层阈值反函数距离 |
| `tables/fit_predictions_residuals.csv` | 每类叫声七个观测距离的 F(d)、拟合值和残差 |
| `tables/leave_one_distance_error_summary.csv` | 逐类别内部留出误差汇总（MAE、RMSE、偏差和最大绝对误差） |
| `tables/leave_one_distance_error_summary_by_distance.csv` | 逐留出距离汇总误差及训练域内外标识 |
| `tables/leave_one_distance_errors.csv` | 逐类别逐距离内部留出误差；留出后重新计算 CRITIC 权重并仅用其余距离拟合/选模 |
| `tables/metric_correlation.csv` | 三种相关性指标的 Pearson 相关矩阵长表 |
| `tables/model_fit_metrics.csv` | 三类叫声×三种模型的参数、RMSE、R²、AICc、BIC |
| `tables/monotonicity.csv` | 指标均值随距离的 Spearman 趋势和非单调步数 |
| `tables/propagation_long.csv` | 每条原始重复记录的叫声、指标、距离和相关系数 |
| `tables/ranking_stability.csv` | 各阈值下三类叫声在权重情景中的名次占比 |
| `tables/sensitivity_weights_thresholds.csv` | 等权、CRITIC 和 ±20% 权重扰动下的距离与名次 |
| `tables/summary_by_distance.csv` | 叫声×指标×距离的 n、均值、标准差、SE、分位数与范围 |
| `tables/weights.csv` | 等权和 CRITIC 的三指标权重，和为 1 |

| 文件 | 用途 |
| --- | --- |
| `plot_data/composite_profiles.csv` | 距离为横轴，等权与 CRITIC 综合保真度为纵轴 |
| `plot_data/decay_curves.csv` | 距离为横轴，观测/拟合 F(d) 为纵轴 |
| `plot_data/residuals.csv` | 距离为横轴，所选模型残差为纵轴 |

`decay_curves.csv` 以距离为横轴、F(d) 为纵轴，推荐对数横轴折线图。`residuals.csv` 以距离为横轴、残差为纵轴，推荐残差散点图。`composite_profiles.csv` 可比较等权与 CRITIC 曲线。

## 局部异常与敏感性规律

flat 和 mod 的指标均呈显著负 Spearman 趋势，但存在非严格下降步。tv 的 spectrogram 与 amplitude_spectrum 趋势检验 p 值较大，均值曲线整体下降但远距离波动更强。amplitude_envelope 的 CRITIC 权重最高。阈值从 0.6 提高到 0.7 后三类距离均收缩，mod 的 reliable 距离仍最长。

### 边界条件与局限性

观测距离只有 4–256 m，超出观测范围的阈值距离依赖模型外推。拟合使用各距离观测均值，重复记录不确定性通过 Bootstrap 传播。未观测的 1 m 点不参与拟合。相关性阈值代表识别情景假设，不能直接解释为已标注的行为识别事件。

## 内部距离留出验证

留一距离检验同时留出同一个距离的 flat、mod、tv 三类叫声和三个相关性指标。每个折只用其余六个距离重新计算 CRITIC 权重、拟合并按 AICc 选择模型，再预测被留出距离。逐类别逐距离结果见 `leave_one_distance_errors.csv`。

| 叫声 | 留出距离数 | MAE | RMSE | 平均误差（预测−观测） | 最大绝对误差 |
| --- | ---: | ---: | ---: | ---: | ---: |
| flat | 7 | 0.1191 | 0.1298 | 0.0235 | 0.1938 |
| mod | 7 | 0.1275 | 0.1681 | 0.0274 | 0.3226 |
| tv | 7 | 0.1366 | 0.1786 | 0.0244 | 0.3789 |

| 留出距离（m） | MAE | RMSE | 平均误差（预测−观测） | 训练域关系 | 外推 |
| ---: | ---: | ---: | ---: | --- | --- |
| 4 | 0.1878 | 0.1900 | 0.1878 | below_training_domain | yes |
| 8 | 0.0375 | 0.0409 | 0.0021 | within_training_domain | no |
| 16 | 0.0632 | 0.0794 | -0.0400 | within_training_domain | no |
| 32 | 0.0751 | 0.0806 | -0.0751 | within_training_domain | no |
| 64 | 0.1541 | 0.1612 | -0.1541 | within_training_domain | no |
| 128 | 0.0801 | 0.0939 | -0.0412 | within_training_domain | no |
| 256 | 0.2963 | 0.3070 | 0.2963 | above_training_domain | yes |

4 m 和 256 m 留出时分别位于训练域下界之外和上界之外，属于外推。其余距离位于训练域内部。该检验是同一批 raw 记录的内部距离留出，不是独立海试。raw 元数据只能追溯到文件、叫声类别、相关性指标、距离和重复计数层级。结果不包含现场录音身份，也不含心理声学识别标签。
