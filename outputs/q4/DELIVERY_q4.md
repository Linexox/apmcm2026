# Q4 交付单：海上声学通信效能评估与保护情景分析

## 核心数值结论

- **典型条件**：在 `Npenguins=8`、`Context=after`、`r=1`、识别保真度阈值 `theta_F=0.5`、指数阈值 `I*=0.5` 下，三类叫声有效半径为 flat=54.8 m、mod=119.7 m、tv=141.8 m，排名为 `tv>mod>flat`。
- **典型响应规模**：对应半径处单次刺激预期响应个体数为 flat=5.26、mod=5.17、tv=5.08；这是 `8×B` 的模型期望，不是观测计数。
- **阈值效应**：`theta_F` 从 0.5 提高到 0.6/0.7 后，半径由 Q2 保真度门槛主导；排名分别为 `tv>mod>flat`、`mod>tv>flat`、`mod>flat>tv`（见 `tables/threshold_sensitivity.csv`）。
- **噪声效应**：在 `theta_F=0.5` 下，全距离保真度下降 5%/10%/20% 会压缩半径；对应三类排名分别为 `tv>mod>flat`、`tv>mod>flat`、`mod>tv>flat`。
- **响应比例效应**：外部响应比例 `r=0.25` 时三类叫声在 4 m 处即未达到 `I*=0.5`；`r=0.50/0.75/1.00` 的半径和预期响应数见 `tables/response_ratio_sensitivity.csv`，用于区分“群体可响应比例”与声音传播本身。

## 综合指数、归一化与权重

将 Q2 保真度、Q3 行为响应和情境可靠性写成三个 `[0,1]` 分量：

\[
F_c(d;\delta)=\operatorname{clip}\left((1-\delta)[a_c-b_c\ln(d/4)],0,1\right),
\]
\[
B_c(g,d,s;r)=\operatorname{clip}\left(r\,\operatorname{logit}^{-1}\left[\alpha_c+\beta_cd+\beta_g\frac{g-8}{9.6}+\eta_s\right],0,1\right),
\]
\[
C(s)=\frac{\exp(\eta_s)}{\max_{s'\in\{after,commuting,searching\}}\exp(\eta_{s'})},
\]
\[
I_c(d,g,s)=F_c(d;\delta)^{w_F}B_c(g,d,s;r)^{w_B}C(s)^{w_C},
\qquad w_F+w_B+w_C=1.
\]

默认使用 `w_F=0.45`、`w_B=0.40`、`w_C=0.15`，和为 1。Q2 的 `F_c` 已先以 CRITIC 权重 `(0.2752, 0.2636, 0.4612)` 合并三类相关性指标；Q4 权重只作用于 `F/B/C` 三个生态分量。几何平均避免某一分量接近 0 时被其他分量完全补偿：`F` 表示信号仍可被识别的保真度，`B` 表示至少出现一种可观察行为组合（Q3 的总体 ResponseYesNo/组合概率代理），`C` 表示情境对通信可靠性的相对支持程度。高 `w_F` 反映海上远距离通信首先受信号退化限制；`w_B` 保留生态上可观察的行为证据；`w_C` 较低，因为 Q3 情境效应不确定性高于传播曲线。

`C(after)=0.613`、`C(commuting)=0.516`、`C(searching)=1.000`，按三种已观察情境的相对赔率归一化。`I* = 0.5` 是综合效能门槛；`theta_F` 是独立的识别保真度硬门槛。有效半径定义为：

\[
R_c=\sup\{d\in[4,256]:F_c(d;\delta)\ge\theta_F\ \text{且}\ I_c(d,g,s)\ge I^*\}.
\]

## Q2/Q3 模型衔接与距离口径

Q2 三类叫声均采用 AICc 选出的对数线性模型；参数和 Q3 response anchors 在 `tables/model_inputs.csv`、`tables/q3_response_anchors.csv`。Q3 `representative_predictions.csv` 的 50/100/150 m 预测先在 logit(probability)-distance 空间拟合直线，再作为模型函数插值或外推；没有把三个离散预测点宣称为连续观测。Q2 的共同保真度模型域为 4–256 m，Q3 观测距离域为 5–200 m，Q3 50–150 m 代表性预测用于响应曲线锚定。因此 4–50 m 和 150–256 m 属于模型插值/外推，超过 256 m 不纳入有效半径搜索；`right_censored_at_256m` 会在表中标出。

Q3 群体规模效应使用交付 logistic 系数 `beta_g=-0.535234`，以 `g=8` 为锚点、标准差 9.6；情境效应用交付系数 `eta_commuting=-0.172744`、`eta_searching=0.489846`。典型条件固定 `g=8` 与 `after`，不是对所有海况的平均预测。

| 叫声 | Q2 `a_c` | Q2 `b_c` | Q3 `alpha_c` | Q3 `beta_c` (每 m) |
| --- | ---: | ---: | ---: | ---: |
| flat | 0.896263 | 0.151394 | 0.809914 | -0.002904 |
| mod | 0.899923 | 0.117659 | 0.951043 | -0.002904 |
| tv | 0.812964 | 0.087712 | 0.967270 | -0.002904 |


### 典型半径与响应数

| 叫声 | 综合有效半径 (m) | F-only 半径 (m) | I-only 半径 (m) | 预期响应个体数 | 半径处 F | 半径处 B | 半径处 I | 求根状态 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| flat | 54.8 | 54.8 | 115.0 | 5.26 | 0.500 | 0.657 | 0.575 | interior_root |
| mod | 119.7 | 119.7 | 237.8 | 5.17 | 0.500 | 0.646 | 0.571 | interior_root |
| tv | 141.8 | 141.8 | 256.0 | 5.08 | 0.500 | 0.635 | 0.567 | interior_root |

## 响应比例敏感性

`r` 是外部可响应个体比例乘子，定义为 `B_{Q3}=r×B_{Q3,base}`；它不重新拟合 Q3 logistic。预期响应数为 `g×B_{Q3}`。

| r | 叫声 | 有效半径 (m) | 预期响应个体数 |
| ---: | --- | ---: | ---: |
| 0.25 | flat | 0.0 | 1.38 |
| 0.25 | mod | 0.0 | 1.44 |
| 0.25 | tv | 0.0 | 1.44 |
| 0.50 | flat | 19.3 | 2.72 |
| 0.50 | mod | 35.9 | 2.80 |
| 0.50 | tv | 30.1 | 2.83 |
| 0.75 | flat | 54.8 | 3.94 |
| 0.75 | mod | 119.7 | 3.88 |
| 0.75 | tv | 141.8 | 3.81 |
| 1.00 | flat | 54.8 | 5.26 |
| 1.00 | mod | 119.7 | 5.17 |
| 1.00 | tv | 141.8 | 5.08 |

## 识别阈值敏感性

| theta_F 情景 | 叫声 | 有效半径 (m) | 预期响应个体数 |
| --- | --- | ---: | ---: |
| theta_F=0.5 | flat | 54.8 | 5.26 |
| theta_F=0.5 | mod | 119.7 | 5.17 |
| theta_F=0.5 | tv | 141.8 | 5.08 |
| theta_F=0.6 | flat | 28.3 | 5.39 |
| theta_F=0.6 | mod | 51.2 | 5.52 |
| theta_F=0.6 | tv | 45.3 | 5.58 |
| theta_F=0.7 | flat | 14.6 | 5.46 |
| theta_F=0.7 | mod | 21.9 | 5.67 |
| theta_F=0.7 | tv | 14.5 | 5.73 |

## 噪声/恶劣海况敏感性

`delta` 使所有距离的 Q2 综合保真度乘以 `1-delta`；它是全距离比例衰减假设，不等同于重新采样环境噪声。

| 情景 | 叫声 | 有效半径 (m) | 预期响应个体数 |
| --- | --- | ---: | ---: |
| decline=0% | flat | 54.8 | 5.26 |
| decline=0% | mod | 119.7 | 5.17 |
| decline=0% | tv | 141.8 | 5.08 |
| decline=5% | flat | 46.1 | 5.30 |
| decline=5% | mod | 95.7 | 5.30 |
| decline=5% | tv | 105.0 | 5.28 |
| decline=10% | flat | 38.0 | 5.34 |
| decline=10% | mod | 74.7 | 5.41 |
| decline=10% | tv | 75.3 | 5.43 |
| decline=20% | flat | 24.0 | 5.42 |
| decline=20% | mod | 41.4 | 5.57 |
| decline=20% | tv | 34.1 | 5.64 |

## 权重与排名稳定性

| 权重情景 | 半径排名 | 排名顺序对应半径 (m) |
| --- | --- | ---: |
| default | tv,mod,flat | 141.8 | 141.8,119.7,54.8 |
| equal | tv,mod,flat | 141.8 | 141.8,119.7,54.8 |
| fidelity_heavy | tv,mod,flat | 141.8 | 141.8,119.7,54.8 |
| behavior_heavy | tv,mod,flat | 141.8 | 141.8,119.7,54.8 |
| context_heavy | tv,mod,flat | 141.8 | 141.8,119.7,54.8 |

阈值、噪声和权重情景的逐叫声名次在 `tables/ranking_stability.csv`。对 `theta_F` 0.5/0.6/0.7，排名依次为 `theta_F=0.5: tv>mod>flat; theta_F=0.6: mod>tv>flat; theta_F=0.7: mod>flat>tv`；对 0/5/10/20% 保真度下降，排名依次为 `decline=0%: tv>mod>flat; decline=5%: tv>mod>flat; decline=10%: tv>mod>flat; decline=20%: mod>tv>flat`。

权重敏感性中的 `fidelity_only_radius_m` 是硬门槛半径，`index_only_radius_m` 是只施加 `I*` 的半径；典型默认条件下前者分别为 54.8/119.7/141.8 m，后者为 115.0/237.8/256.0 m（tv 达到搜索上限）。因此默认交付的综合有效半径由两道门槛的较小者决定；权重变化主要改变 `I-only` 半径，未改变典型条件下由保真度门槛控制的最终半径。

## 文件索引与作图指南

### 表格

| 文件 | 内容 |
| --- | --- |
| `tables/context_factors.csv` | Context 的 Q3 logit 效应与按最大观察情境赔率归一化后的 C(s) |
| `tables/model_inputs.csv` | Q2 对数线性保真度参数与 Q3 代表性预测的 logit-距离拟合参数 |
| `tables/noise_sensitivity.csv` | 全距离保真度下降 0/5/10/20% 时的半径与预期响应个体数 |
| `tables/q3_response_anchors.csv` | Q3 交付代表性预测作为 logit-距离模型锚点；不是连续观测 |
| `tables/ranking_stability.csv` | 阈值、噪声和权重情景下三类叫声的半径名次 |
| `tables/response_ratio_sensitivity.csv` | 响应个体比例 r=0.25/0.5/0.75/1.0 的半径与预期响应数 |
| `tables/threshold_sensitivity.csv` | 识别保真度阈值 theta_F=0.5/0.6/0.7 的半径与预期响应数 |
| `tables/typical_radii.csv` | g=8、Context=after、r=1、theta_F=0.5、I*=0.5 的典型结果 |
| `tables/weight_sensitivity.csv` | 五组 I_c 权重情景下的半径与排名 |

### 作图坐标

| 文件 | 横纵轴与推荐图表 |
| --- | --- |
| `plot_data/index_profiles.csv` | 距离横轴；F(d)、B(d)、C(s)、I(d) 与预期响应数 |
| `plot_data/ranking_profiles.csv` | 情景横轴；三类叫声有效半径名次 |
| `plot_data/sensitivity_profiles.csv` | 阈值、噪声和响应比例情景的半径及预期响应数 |

### 图像

- `figures/index_profiles.png`：距离-综合指数曲线，带 `I*=0.5`。
- `figures/sensitivity_radii.png`：响应比例、识别阈值和噪声衰减的半径曲线。
- `figures/ranking_stability.png`：识别阈值情景下的排名散点。

## 结果解释、未来实验与保护建议

Q4 指数把“信号仍像不像”“是否出现可观察响应”“情境是否支持通信”放在同一尺度，但不把响应当作感知的充分条件。Q3 已显示 Approach 阳性仅 23 例，代表性表中靠近概率在多数条件下低于 0.5；因此半径附近的预期响应主要由总体响应概率而非靠近行为决定。

未来回放实验建议：

1. 在每个叫声类型×距离×Context×群体规模单元增加重复，并把船噪声、风浪、海况和播放声压级同步记录；适用条件是仍能保持播放设备校准和个体身份/重复实验可追踪。
2. 采用按 `expID` 配对的层级 logistic 或混合效应模型，报告个体/群体随机效应；这能处理当前 pooled logistic 可能低估相关性的风险，但需要更多独立实验单元。
3. 对 8 状态组合预先注册最小样本门槛，并分别报告“至少一种行为”“发声”“靠近”三类终点，避免稀有靠近状态主导综合结论。
4. 在 4–256 m 内增加距离层级和重复录音，尤其补足 Q3 的 200–256 m 与 Q2/Q3 交叠边界；用独立海况留出集检验外推。

海上觅食地声学保护建议：

- 在高密度觅食区设置季节性船舶低速/绕行窗口，优先覆盖模型给出的典型有效半径内活动水域；适用条件是能取得船舶 AIS、企鹅群体位置和时段化声学监测数据。
- 对工程船、观光船和拖网作业实施低噪声设备、维护和航线管理，并以水下声压级和频带暴露量作为执法指标；单凭“响应率下降”不能反推出单一船型的因果损害。
- 建立保护区内的噪声基线与事件触发机制：当观测到持续宽带噪声使相关性代理下降时，临时调整船速/航线，再用独立回放或被动声学监测评估恢复。
- 保护建议针对“声学通信可能受干扰”的风险管理，不等同于已证明噪声导致种群下降；种群趋势还需要觅食成功率、能量预算和长期生存数据验证。

### 边界条件与局限性

Q2 只有 4/8/16/32/64/128/256 m 七个传播距离，Q3 代表性预测只有 50/100/150 m；Q4 的连续曲线是已拟合模型的插值/外推，不是连续观测。Q3 pooled logistic 未拟合 expID 随机效应，Approach 事件稀少，情境系数和远距离响应存在不确定性。`r`、`theta_F`、`delta` 和 `I*` 都是情景参数，不是实验直接估计量。指数反映综合评估排序和管理情景比较，不能单独证明叫声类型、噪声或情境对个体适合度的因果影响。
