# 实验记录

## Q1 首轮完整管线（2026-11-26）

- 真实命令：`MPLCONFIGDIR=/tmp/apmcm-mpl PYTHONPATH=src:/home/nexox/workspace/OPMD_Pred/runtime/binary-research-deps python3 -m apmcm2026.q1_solver`
- 数据规模：Data01 声学样本 108 行、8 个特征，类别计数 flat=44、mod=40、tv=24；Data02 回放 278 行；Data03–11 传播矩阵转换后有效相关性记录 17,550 行。
- 缺失处理：描述统计保留缺失计数和结构性缺失标识；分类器每个训练折内部使用中位数填补，未修改 raw。
- 分类器指标：随机森林 Macro-F1=0.8892、balanced accuracy=0.8863、multiclass ROC-AUC=0.9418；线性 SVM 为 0.4289/0.4487/0.6056；LDA 为 0.3566/0.3807/0.5968。均为 5-fold Stratified K-Fold 均值。
- 回放摘要：自然 call 的总体 ResponseYesNo 率 0.647（n=139），control 为 0.129（n=139）。该摘要用于信息功能承上启下，不替代问题 3 的正式模型。
- 统计检验：输出 Shapiro–Wilk、Kruskal–Wallis、Dunn 两两比较（组内 Bonferroni）和 Mann–Whitney 两两比较（24 次全局 Bonferroni）以及 rank-biserial effect size。

## 产物索引

- 交付单：`outputs/q1/DELIVERY_q1.md`
- 统计表：`outputs/q1/tables/`
- 作图坐标：`outputs/q1/plot_data/`
- 图像：`outputs/q1/figures/`
- 求解器：`src/apmcm2026/q1_solver.py`

### Q2 运行环境核验

- 系统 `/usr/bin/python3` 为 3.14.4，未提供 `numpy`、`scipy`、`matplotlib`，直接运行会以清晰的 `RuntimeError` 退出，不将依赖缺失伪装为模型失败。
- 仓库已有支持的运行时包目录 `/home/nexox/workspace/OPMD_Pred/runtime/binary-research-deps`。可复现命令为 `MPLCONFIGDIR=/tmp/apmcm-mpl PYTHONPATH=src:/home/nexox/workspace/OPMD_Pred/runtime/binary-research-deps python3 -m apmcm2026.q2_solver`，最近一次退出码为 0。

## Q2 声音衰减与有效通信距离（2026-11-26）

- 真实命令：`MPLCONFIGDIR=/tmp/apmcm-mpl PYTHONPATH=src:/home/nexox/workspace/OPMD_Pred/runtime/binary-research-deps python3 -m apmcm2026.q2_solver`
- 数据规模与口径：Data03–11 共 9 个矩阵、每个 300×7，长表 17,550 行。首列实际为 4m，采用 4/8/16/32/64/128/256m 观测基准，未虚构 1m 数据。
- 权重与模型：CRITIC 权重 spectrogram/amplitude_spectrum/amplitude_envelope=0.2752/0.2636/0.4612；三类叫声的 AICc 胜出模型均为对数线性，flat/mod/tv 的 RMSE/R²=0.0841/0.8618、0.1012/0.7219、0.1076/0.5608。
- 距离结果：potential θ=0.5 的 flat/mod/tv=54.8/119.7/141.8m；reliable θ=0.7=14.6/21.9/14.5m。1000 次 Bootstrap 全部有效，potential 的 95% CI 分别为 53.8–55.8、116.4–123.2、138.3–145.4m，reliable 为 14.2–15.1、21.5–22.3、14.1–14.9m。
- 敏感性：potential 排名 8 个权重情景均为 tv>mod>flat；reliable 下 mod 始终第 1，flat/tv 在第 2/3 名之间交换。

### Q2 产物索引

- 求解器：`src/apmcm2026/q2_solver.py`
- 交付单：`outputs/q2/DELIVERY_q2.md`
- 表格：`outputs/q2/tables/`
- 作图坐标：`outputs/q2/plot_data/`
- 图像：`outputs/q2/figures/`

## Q3 海上回放实验行为响应建模（2026-11-26）

- 真实命令：MPLCONFIGDIR=/tmp/apmcm-mpl PYTHONPATH=src:/home/nexox/workspace/OPMD_Pred/runtime/binary-research-deps python3 -m apmcm2026.q3_solver
- 数据规模与配对口径：Data02 共 278 行、139 个 expID，每个 expID 各有一条 call 与一条 control，距离范围 5–200 m，Npenguins 中位数为 8。原始文件保持只读。
- 总体响应率：call=90/139=0.6475，按 expID cluster bootstrap 95% CI 0.5683–0.7266；control=18/139=0.1295，cluster bootstrap 95% CI 0.0791–0.1871。Wilson 95% CI 也写入 outputs/q3/tables/response_rate.csv。McNemar 精确检验 p=7.748e-20，Fisher OR=12.35。
- CallType 响应率：flat/mod/tv/control=0.6042/0.6364/0.6897/0.1295，按 expID cluster bootstrap CI 与 Wilson CI 均在 response_rate.csv。
- 总体 logistic：使用 Context、Type、CallType、Distance、Npenguins，按 expID 的 5 折 GroupKFold ROC-AUC=0.8321±0.0313，balanced accuracy=0.7801。Type_call OR=12.72，Distance_z OR=0.882，Npenguins_z OR=0.586，系数 cluster bootstrap 区间见 logistic_overall_coefficients.csv。
- 8 状态组合：call 的 none/head/vocal/approach/head+vocal/head+approach/vocal+approach/head+vocal+approach 概率为 0.3525/0.0719/0.2086/0.0072/0.2014/0.0216/0.0360/0.1007；control 为 0.8705/0.0935/0.0360/0/0/0/0/0。统一 multinomial logistic 样本内 accuracy=0.680、log-loss=0.962，系数和预测分布分别见 multinomial_coefficients.csv 与 state_predicted_distribution.csv。
- 两部分延迟：HeadsUp/Vocal/Approach 的响应阳性数为 68/81/23，正延迟样本数为 59/81/23。HeadsUp 有 9 条阳性且 latency=0，NA 与 no-response 记录未进入 log(latency) 回归。响应概率阶段的 GroupKFold AUC 为 0.7448/0.8879/0.7943。
- 代表性预测：Context=after、Npenguins=8、距离 50/100/150 m、自然 flat/mod/tv 共 9 行，含三种行为响应概率和预测延迟。报告阈值为 0.5，低于阈值或该叫声×情境无正延迟支持时输出“无响应”，此标签不解释为未感知声音。

### Q3 产物索引

- 求解器：src/apmcm2026/q3_solver.py
- 交付单：outputs/q3/DELIVERY_q3.md
- 统计表：outputs/q3/tables/，包括 data_summary.csv、response_rate.csv、paired_tests.csv、logistic_overall_coefficients.csv、logistic_overall_metrics.csv、behavior_logistic_coefficients.csv、latency_coefficients.csv、latency_model_summary.csv、latency_missingness.csv、latency_model_metrics.csv、state_distribution.csv、state_predicted_distribution.csv、multinomial_coefficients.csv、multinomial_metrics.csv 和 representative_predictions.csv
- 作图坐标：outputs/q3/plot_data/response_rate.csv、state_distribution.csv、response_prob_distance.csv、latency_distance.csv
- 图像：outputs/q3/figures/response_rate.png、state_distribution.png、response_prob_distance.png、latency_distance.png

### Q3 验证记录

- 定向编译：python3 -m py_compile src/apmcm2026/q3_solver.py，退出码 0。
- 全仓编译：python3 -m compileall -q src，退出码 0。
- Q3 管线退出码 0，所有 19 个 CSV 均由 csv.DictReader 成功读取且含数据行。关键数据行数为 response_rate.csv 6、state_distribution.csv 16、multinomial_coefficients.csv 64、representative_predictions.csv 12、plot_data/latency_distance.csv 480。

## Q4 海上声学通信效能综合评估（2026-11-26）

- 真实命令：`MPLCONFIGDIR=/tmp/apmcm-mpl PYTHONPATH=src .venv/bin/python -m apmcm2026.q4_solver`
- 契约探针：`PYTHONPATH=src .venv/bin/python .agents/scratch/q4_contract_check.py`，通过几何平均、默认权重和 F-only/I-only 半径约束检查。
- 数据隔离：Q4 只读取 `outputs/q2/tables/model_fit_metrics.csv`、`outputs/q2/tables/weights.csv`、`outputs/q3/tables/logistic_overall_coefficients.csv`、`outputs/q3/tables/representative_predictions.csv`、`outputs/q3/tables/data_summary.csv`；未写入 `data/raw`。
- 指数：`I=F^0.45 B^0.40 C^0.15`，权重和为 1；Q2 内部 CRITIC 权重为 0.2752/0.2636/0.4612。`F` 使用 Q2 log-linear 拟合，`B` 将 Q3 50/100/150 m 代表性模型预测在 logit-距离空间拟合为响应曲线，`C` 使用 Q3 context logit 效应按最大观察情境赔率归一化。
- 典型结果：`g=8, Context=after, r=1, theta_F=0.5, I*=0.5` 时 flat/mod/tv 综合有效半径为 54.8/119.7/141.8 m，半径处预期响应数为 5.26/5.17/5.08，排名 tv>mod>flat。
- 情景结果：`theta_F=0.6` 排名 mod>tv>flat，`theta_F=0.7` 排名 mod>flat>tv；全距离保真度下降 20% 后排名 mod>tv>flat。`r=0.25` 时三类叫声均在 4 m 未过 `I*`。
- 产物：`outputs/q4/DELIVERY_q4.md`；9 个 Q4 tables CSV；3 个 plot_data CSV；3 个 PNG figures。

## 补证与联合模型（2026-11-26）

- Q1 补证：在同一 `StratifiedKFold(5, shuffle=True, random_state=2026)`、折内中位数填补和 RF 配置下，8 特征 Macro-F1=0.889，同时去除 F02 与 PulseRate 后 Macro-F1=0.495；新增 `outputs/q1/tables/ablation_fold_metrics.csv`、`ablation_summary.csv`、`sample_fold_assignment.csv`、`pca_loadings.csv` 和 `pca_explained_variance.csv`。F02/PulseRate 的结构性缺失使其重要性不能直接解释为物理声学可分性。
- Q2 补证：每次同步留出一个距离，训练距离内重新计算 CRITIC 权重并拟合/选模，输出 `leave_one_distance_errors.csv`（21 行）及 `leave_one_distance_error_summary.csv`（3 行）。flat/mod/tv 留出 RMSE=0.129785/0.168078/0.178570；这是内部距离留出，不是独立海上传播验证。
- Q3 补证：新增八状态条件锚点、类型对比、配对响应率差、强度统计、正延迟预测区间和残差诊断。call-control 配对响应率差=0.518，Bootstrap 95% CI=[0.432,0.604]；HeadsUp/Vocal/Approach 条件强度中位数=19 s/3 calls/32 s，正延迟 log-RMSE=0.708/0.826/0.729。强度条件于行为已发生，NA 未转为 0。
- Q4 更新：以 Q3 八状态 softmax 的 `B_joint=r(1-P000)` 替代总体响应代理作为主行为分量。`g=8`、`Context=after`、`r=1` 下联合模型有效半径 flat/mod/tv=54.8/119.7/141.8 m，半径处期望响应数=5.16/4.90/5.34；`g×B_joint` 是群体期望，不是个体观测计数。噪声下降情景只作用于 Q2 保真度，没有实测噪声到响应概率的因果估计。
- 论文归档：补证基线为 `64c631311df50781a9e085f77df649237f4b2ed8`；论文目录为 `outputs/papers/64c631311df50781a9e085f77df649237f4b2ed8/`；最终论文快照 commit=`05e64e5bd920f013af1e8c125365fd7e2c2f30b1`。XeLaTeX 三遍验证生成 60 页 PDF，17 个 Figure label、45 个 Table label、7 个章末 Registry、8 个 `[MISSING_VALUE]`，编译缓存已清除。
