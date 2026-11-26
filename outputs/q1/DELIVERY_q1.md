# Q1 交付单：声学特征剖析与分类器构建

## 核心数值结论

- **声学样本**：Data01 共 108 条，类别计数为 `{'tv': 24, 'flat': 44, 'mod': 40}`，纳入 8 个指标。
- **结构性缺失**：F02 在 flat（缺失 n=44）与 mod（缺失 n=40）两组全缺，tv 有效 n=24；PulseRate 在 flat 全缺（n=44），mod/tv 分别缺失 6/4 条。脚本在每个训练折内用中位数填补，未将缺失值写回 raw。
- **非参数证据**：Kruskal–Wallis 对 8 个指标逐项检验，最小 p 值为 0.002160；Dunn 采用三组内 Bonferroni 校正，Mann–Whitney 采用全局 24 次比较 Bonferroni 校正并报告 rank-biserial。
- **分类器**：5-fold Stratified K-Fold 中 random_forest 的平均 Macro-F1=0.889，其前三个特征为 F02, PulseRate, F01。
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
| `tables/confusion_matrix.csv` | 实际类别×预测类别计数 | 混淆矩阵热图 |
| `tables/feature_ranking.csv` | 各模型跨折特征重要性/系数排序 | 横向条形图 |
| `tables/pca_scores.csv` | 样本 PC1、PC2 坐标 | PCA 二维散点 |
| `tables/propagation_summary.csv` | Data03–11 各类型/指标传播相关性摘要 | 距离-相关性折线 |
| `tables/playback_response_summary.csv` | Data02 自然 call/control 的反应率和延迟中位数 | 分组柱图 |
| `plot_data/*.csv` | 每张图的完整坐标数据 | Origin/Python 重绘 |

## 局部异常与敏感性规律

- F02 与 PulseRate 在部分类别存在结构性缺失，描述统计中的 `missing_n` 与 `structural_missing` 记录了这一点。
- 传播相关性数据在距离列上保留全部原始重复，图中使用每个距离的均值，便于观察三种指标的远距离下降。
- 分类器指标来自 5 个折次，`std` 可直接用于误差棒。ROC-AUC 若某折无法稳定估计，`classifier_fold_metrics.csv` 的 `roc_auc_reason` 保存原因。

### 边界条件与局限性

本交付不把传播衰减曲线或回放响应模型升级为问题 2/3 的正式模型。PCA 的全样本填补只用于可视化，分类器评估严格在训练折内估计填补参数。传播和回放摘要未控制实验情境、距离或群体规模，不能替代后续因果或延迟模型。
