# Q1 交付单：声学特征剖析与分类器构建

## 核心数值结论

- **声学样本**：Data01 共 108 条，类别计数为 `{'tv': 24, 'flat': 44, 'mod': 40}`，纳入 8 个指标。
- **结构性缺失**：F02 在 flat（缺失 n=44）与 mod（缺失 n=40）两组全缺，tv 有效 n=24；PulseRate 在 flat 全缺（n=44），mod/tv 分别缺失 6/4 条。脚本在每个训练折内用中位数填补，未将缺失值写回 raw。
- **非参数证据**：Kruskal–Wallis 对 8 个指标逐项检验，最小 p 值为 0.002160；Dunn 采用三组内 Bonferroni 校正，Mann–Whitney 采用全局 24 次比较 Bonferroni 校正并报告 rank-biserial。
- **分类器**：5-fold Stratified K-Fold 中 random_forest 的平均 Macro-F1=0.889，其前三个特征为 F02, PulseRate, F01。
- **公平消融（相同折）**：RF 全 8 特征平均 Macro-F1=0.889，同时去除 F02 与 PulseRate 后为 0.495，变化 -0.395；两方案共用同一 `StratifiedKFold(5, shuffle, seed=2026)` 划分，逐样本折号见 `tables/sample_fold_assignment.csv`，逐折指标见 `tables/ablation_fold_metrics.csv`。
- **回放承上启下**：自然 call 的总体 ResponseYesNo 率为 0.647（n=139），control 为 0.129（n=139），仅作 Q1 证据摘要。

## 最终模型与统计口径

分类器比较的输入为 8 个声学特征，标签为 CallType。每个训练折先由 `SimpleImputer(strategy='median')` 估计中位数，再拟合模型。随机森林使用 400 棵树，SVM 使用线性核并报告系数排序，LDA 使用标准线性判别函数。

PCA 使用全体样本的中位数填补和标准化作描述性投影，​\(z_{ij}=(x_{ij}-\bar{x}_j)/s_j\)，再取前两个主成分。

Kruskal–Wallis 使用秩和统计量，Dunn 两两比较使用秩均值的正态近似并做 Bonferroni 校正。Mann–Whitney 的效应量定义为 `rank_biserial = 2U/(n1*n2)-1`，正值表示 group1 的秩整体较高。

## 文件索引与作图指南

| 文件 | 字段含义 | 推荐图表 |
| --- | --- | --- |
| `tables/descriptive_statistics.csv` | 类别×特征的 n、均值、标准差、中位数、四分位数、IQR 和缺失计数 | 统计表/箱线图 |
| `tables/shapiro_wilk.csv` | Shapiro–Wilk W 与 p 值 | 正态性汇总 |
| `tables/kruskal_wallis.csv` | 特征的 H 与 p 值 | 多组检验表 |
| `tables/dunn_posthoc_bonferroni.csv` | 类别对、原始和校正 p 值 | 两两比较表 |
| `tables/mann_whitney_rank_biserial.csv` | U、校正 p 值、rank-biserial | 效应量表 |
| `tables/classifier_summary.csv` | 模型×指标的 5 折均值和标准差 | 分组误差棒 |
| `tables/ablation_fold_metrics.csv` | RF 全8特征 vs 去除F02/PulseRate 的逐折 Macro-F1/balanced-accuracy/ROC-AUC | 分组误差棒 |
| `tables/ablation_summary.csv` | 两特征集的 5 折均值与标准差 | 对比表 |
| `tables/sample_fold_assignment.csv` | 逐样本验证折号(1–5)与类别 | 折号分布 |
| `tables/confusion_matrix.csv` | 实际类别×预测类别计数 | 混淆矩阵热图 |
| `tables/feature_ranking.csv` | 各模型跨折特征重要性/系数排序 | 横向条形图 |
| `tables/pca_scores.csv` | 样本 PC1、PC2 坐标 | PCA 二维散点 |
| `tables/pca_loadings.csv` | PC1、PC2 各特征载荷（主成分系数） | 载荷条形图/双标图 |
| `tables/pca_explained_variance.csv` | PC1、PC2 解释方差比例与累计比例 | 方差比例表 |
| `tables/propagation_summary.csv` | Data03–11 各类型/指标传播相关性摘要 | 距离-相关性折线 |
| `tables/playback_response_summary.csv` | Data02 自然 call/control 的反应率和延迟中位数 | 分组柱图 |
| `plot_data/*.csv` | 每张图的完整坐标数据 | Origin/Python 重绘 |

## 局部异常与敏感性规律

- F02 与 PulseRate 在部分类别存在结构性缺失，描述统计中的 `missing_n` 与 `structural_missing` 记录了这一点。
- 传播相关性数据在距离列上保留全部原始重复，图中使用每个距离的均值，便于观察三种指标的远距离下降。
- 分类器指标来自 5 个折次，`std` 可直接用于误差棒。ROC-AUC 若某折无法稳定估计，`classifier_fold_metrics.csv` 的 `roc_auc_reason` 保存原因。

## 缺失模式混淆风险

- **F02 与类别完全混淆**：F02 在 flat（n=44，缺失 100%）与 mod（n=40，缺失 100%）整组缺失，仅 tv（n=24）有观测。因此“F02 是否有值”与 CallType 完全共线：有 F02 ⟺ tv，无 F02 ⟺ flat/mod。
- **PulseRate 近似混淆**：PulseRate 在 flat（n=44，缺失 100%）整组缺失，mod/tv 分别缺失 6/4 条，缺失模式与类别强相关。
- **折内中位数填补的后果**：训练折内 F02 仅 tv 样本携带数值，flat/mod 被填补为该折 tv 的 F02 中位数这一常数，使 F02 退化为“tv vs 常数”的二值信号，可轻易分离 tv 与 {flat, mod}。该分离反映测量协议（flat/mod 未测 F02）而非真实声学差异。
- **消融边界**：全 8 特征模型里 F02/PulseRate 的贡献被类别条件缺失污染，不能据此断言二者具有物理可分性；同时去除 F02 与 PulseRate 是联合消融，只给出“无这两个特征”的下界，无法区分二者各自贡献。特征重要性排序中 F02/PulseRate 的高排名须按此混淆风险解读。

### 边界条件与局限性

本交付不把传播衰减曲线或回放响应模型升级为问题 2/3 的正式模型。PCA 的全样本填补只用于可视化，分类器评估严格在训练折内估计填补参数。传播和回放摘要未控制实验情境、距离或群体规模，不能替代后续因果或延迟模型。
