# 题目 C 问题 1 实现验收门禁

本轮范围是声学特征剖析与三类叫声分类器构建，原始数据只读，产物统一写入 `outputs/q1/`。

- G1 数据入口：仅通过 `io_utils.py` 读取 Data01、Data02 和 Data03–11，脚本不修改 `data/raw`。
- G2 描述统计：flat/mod/tv 的 Duration、F01、F02、Fpeak、Q25、Q50、Q75、PulseRate 输出 n、均值、标准差、中位数、IQR、缺失计数和结构性缺失标识。
- G3 非参数证据：每个特征执行 Shapiro–Wilk、Kruskal–Wallis、Dunn 两两比较（Bonferroni）和 Mann–Whitney 两两比较（Bonferroni）并报告 rank-biserial effect size。
- G4 可视化：PCA 二维散点、特征分布、模型指标、混淆矩阵、特征排序、传播相关性和回放响应图的全部坐标先写入 `outputs/q1/plot_data/`。
- G5 分类器：5-fold Stratified K-Fold 对比随机森林、线性 SVM、LDA，固定随机种子，训练折内中位数填补，输出 Macro-F1、balanced accuracy、多分类 ROC-AUC、混淆矩阵和特征重要性/系数排序。
- G6 承上启下摘要：读取 Data03–11 和 Data02，输出传播相关性与 natural call/control 回放响应摘要，不替代问题 2/3 正式模型。
- G7 验证：`python3 -m compileall src`、Q1 入口运行、CSV 可读且关键行数非空，运行命令和真实指标写入 `docs/03_experiment_log.md` 与 `ATTEMPTS.md`。

## 已验证状态

G1--G7 已由 Q1 工作 Agent 首轮运行满足，主控需复核输出目录与统计校正口径。

# 题目 C 问题 2 实现验收门禁

- Q2 已完成数据入口、CRITIC/等权综合保真度、三模型比较、阈值反函数距离、1000 次 Bootstrap 和权重/阈值敏感性。
- 验收结果：`propagation_long.csv` 17,550 条记录，三类叫声均选对数线性模型，CRITIC 权重为 0.2752/0.2636/0.4612，Bootstrap 三阈值失败数均为 0，输出目录结构完整。
- 运行口径：系统 Python 缺少科学依赖，使用仓库已有 bundled runtime 的 `PYTHONPATH` 命令运行并在实验日志记录。

# 题目 C 问题 3 实现验收门禁

- G3-1 数据入口：通过 read_playbacks 读取 Data02，raw 只读，记录 278 行与 139 个完整 call/control 配对 expID。
- G3-2 总体响应：输出 Type、CallType、Context 分层响应率，Wilson 95% CI 与按 expID cluster bootstrap 95% CI，保留 McNemar 配对检验。
- G3-3 关系模型：总体响应 logistic 必须包含 Context、Type、CallType、Distance、Npenguins，输出可解释系数/OR/cluster bootstrap 区间，使用按 expID 分组 5 折交叉验证。
- G3-4 组合模型：HeadsUp/Vocal/Approach 编码为 8 个状态，输出 call/control 观测概率与 cluster bootstrap CI，并拟合包含 Type、CallType、Context、Distance、Npenguins 的统一 multinomial logistic 系数和预测分布。
- G3-5 延迟模型：三种行为分别拟合响应概率 logistic 与正延迟样本的 log(latency) OLS，NA 与 no-response 不当作 0，输出缺失/零/正延迟计数和响应概率交叉验证误差。
- G3-6 代表性预测：Npenguins=8、Distance=50/100/150 m、Context=after、flat/mod/tv，输出三种行为概率和延迟，概率低于 0.5 或无正延迟支持时记为“无响应”。
- G3-7 交付与验证：输出 outputs/q3/ 四项结构、表格、坐标、图像和交付单，运行 Q3 管线与定向编译。全仓 compileall 的既有 Q4 语法错误须在日志中准确记录。

## Q3 已验证状态

G3-1--G3-7 已完成。Q3 管线退出码 0，整体分组 CV ROC-AUC=0.8321，8 状态模型样本内 accuracy=0.680，代表性预测和延迟缺失记录已生成。全仓 compileall 已通过。
# 题目 C 问题 4 实现验收门禁

- Q4-1 综合指数：使用 `F_c(d)`、Q3 `B_c(g,d,s)` 和归一化 `C(s)` 的加权几何平均，默认 `w_F=0.45,w_B=0.40,w_C=0.15`，权重和为 1；同时保留 Q2 内部 CRITIC 权重 `0.2752/0.2636/0.4612`。
- Q4-2 距离评估：消费 Q2 `model_fit_metrics.csv` 的三类 log-linear 曲线和 Q3 `representative_predictions.csv` 的 50/100/150 m 模型预测锚点；典型条件 `Npenguins=8, Context=after`，输出综合半径、F-only 半径、I-only 半径和预期响应个体数。
- Q4-3 敏感性：响应比例 `r=0.25/0.5/0.75/1.0`；保真度阈值 `theta_F=0.5/0.6/0.7`；全距离保真度下降 `0/5/10/20%`；权重、阈值、噪声和排名稳定性 CSV。
- Q4-4 可复现性与边界：Q2 距离域 `[4,256]` m，Q3 观测域 `[5,200]` m，Q3 代表性锚点域 `50/100/150` m；交付单必须区分插值/外推与连续观测，raw 只读。
- Q4-5 交付：`outputs/q4/DELIVERY_q4.md`、`tables/*.csv`、`plot_data/*.csv`、`figures/*.png`，并追加实验日志、ATTEMPTS、HANDOFF。
- Q4-6 验证：`.venv/bin/python -m compileall src`、Q4 入口运行、Q4 契约探针、CSV 可读且关键行数非空。
