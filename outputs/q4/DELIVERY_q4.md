# Q4 交付单：联合八状态海上声学通信效能评估

## 核心数值结论

- **主结论采用联合模型**：由既有 Q3 `multinomial_coefficients.csv`、完整标准化和同一编码重建八状态 softmax，使用 `B_joint=r(1-P000)`；旧总体响应代理仅作参照。
- **典型条件**：`g=8`、`Context=after`、`r=1`、`theta_F=0.5`、`I*=0.5`。联合模型半径为 flat=54.8 m、mod=119.7 m、tv=141.8 m。
- **典型期望响应数**：联合模型对应半径处为 flat=5.16、mod=4.90、tv=5.34，定义为 `g×B_joint`，不是个体观测计数。
- **旧代理参照**：对应半径为 flat=54.8、mod=119.7、tv=141.8 m；逐情景差异见 `tables/typical_radii.csv` 和各敏感性 CSV。
- **噪声口径**：`decline=5/10/20%` 只把 Q2 保真度乘以 `1-delta`；没有噪声实测，没有人为降低响应概率，没有伪造个体计数。

## 指数与联合行为模型

\[
I_c(d,g,s)=F_c(d;\delta)^{w_F}B_c(d,g,s;r)^{w_B}C(s)^{w_C},
\qquad (w_F,w_B,w_C)=(0.45,0.40,0.15).
\]

\[
F_c(d;\delta)=\operatorname{clip}\left((1-\delta)[a_c-b_c\ln(d/4)],0,1\right).
\]

\[
\eta_k=\alpha_k+\boldsymbol{\beta}_k^\top x,\quad
P_k=\frac{e^{\eta_k}}{\sum_j e^{\eta_j}},\quad
B_{joint}(g,d,s;r)=r(1-P_{000}).
\]

其中
`x=(Context_commuting, Context_searching, Type_call, CallType_flat, CallType_mod, Distance_z, Npenguins_z)`。
`000` 是无抬头、无发声、无靠近；其余七个状态均计入至少一种行为响应。旧参照为 `B_proxy=rP_overall`，不能替代状态组合概率。

`F` 表示信号保真度，`B_joint` 表示行为组合响应，`C` 表示情境支持。`C(after)=0.613`、`C(commuting)=0.516`、`C(searching)=1.000`。Q2 内部 CRITIC 权重为 `(0.2752, 0.2636, 0.4612)`。

## Q3 标准化、编码和窗口

- Q3 完整标准化：Distance mean=80.323741007194 m、SD=43.432210480863 m；Npenguins mean=10.755395683453、SD=9.608466277773。
- Q3 特征顺序和八状态系数见 `tables/model_inputs.csv`、`tables/state_coefficients_used.csv`；既有 Q3 系数未改动。
- Q4 独立生成 `tables/state_anchors.csv`，固定距离为 50/100/150 m，条件为 `g=8, Context=after, r=1`。
- Q2 搜索窗口为 4–256 m，Q3 原始距离为 5–200 m，50/100/150 m 是状态锚点；其余连续区间属于模型插值/外推，不是连续观测。

| 叫声 | Q2 a | Q2 b | 旧代理 logit 截距 | 旧代理距离斜率 |
| --- | ---: | ---: | ---: | ---: |
| flat | 0.896263 | 0.151394 | 0.809914 | -0.002904 |
| mod | 0.899923 | 0.117659 | 0.951043 | -0.002904 |
| tv | 0.812964 | 0.087712 | 0.967270 | -0.002904 |

## 典型半径：联合主模型与旧代理

| 行为模型 | 叫声 | 综合半径(m) | F-only(m) | I-only(m) | 半径处 B | 预期响应数 | 半径处 I |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 联合八状态 softmax | flat | 54.8 | 54.8 | 113.4 | 0.645 | 5.16 | 0.571 |
| 联合八状态 softmax | mod | 119.7 | 119.7 | 256.0 | 0.613 | 4.90 | 0.559 |
| 联合八状态 softmax | tv | 141.8 | 141.8 | 256.0 | 0.667 | 5.34 | 0.579 |
| 总体响应代理（参照） | flat | 54.8 | 54.8 | 115.0 | 0.657 | 5.26 | 0.575 |
| 总体响应代理（参照） | mod | 119.7 | 119.7 | 237.8 | 0.646 | 5.17 | 0.571 |
| 总体响应代理（参照） | tv | 141.8 | 141.8 | 256.0 | 0.635 | 5.08 | 0.567 |

## 固定距离八状态概率

| 叫声 | 距离(m) | P000 | 1-P000=B_joint(r=1) |
| --- | ---: | ---: | ---: |
| flat | 50 | 0.3506 | 0.6494 |
| flat | 100 | 0.3833 | 0.6167 |
| flat | 150 | 0.3883 | 0.6117 |
| mod | 50 | 0.3206 | 0.6794 |
| mod | 100 | 0.3740 | 0.6260 |
| mod | 150 | 0.3988 | 0.6012 |
| tv | 50 | 0.3251 | 0.6749 |
| tv | 100 | 0.3434 | 0.6566 |
| tv | 150 | 0.3285 | 0.6715 |

完整八状态概率见 `tables/state_anchors.csv` 和 `plot_data/state_probability_profiles.csv`。

## 响应比例情景

| 行为模型 | 情景 | 叫声 | 半径(m) | 预期响应数 |
| --- | --- | --- | ---: | ---: |
| 联合八状态 softmax | r=0.25 | flat | 0.0 | 1.41 |
| 联合八状态 softmax | r=0.25 | mod | 0.0 | 1.50 |
| 联合八状态 softmax | r=0.25 | tv | 0.0 | 1.45 |
| 总体响应代理（参照） | r=0.25 | flat | 0.0 | 1.38 |
| 总体响应代理（参照） | r=0.25 | mod | 0.0 | 1.44 |
| 总体响应代理（参照） | r=0.25 | tv | 0.0 | 1.44 |
| 联合八状态 softmax | r=0.50 | flat | 19.7 | 2.74 |
| 联合八状态 softmax | r=0.50 | mod | 35.8 | 2.80 |
| 联合八状态 softmax | r=0.50 | tv | 27.2 | 2.78 |
| 总体响应代理（参照） | r=0.50 | flat | 19.3 | 2.72 |
| 总体响应代理（参照） | r=0.50 | mod | 35.9 | 2.80 |
| 总体响应代理（参照） | r=0.50 | tv | 30.1 | 2.83 |
| 联合八状态 softmax | r=0.75 | flat | 54.8 | 3.87 |
| 联合八状态 softmax | r=0.75 | mod | 117.2 | 3.69 |
| 联合八状态 softmax | r=0.75 | tv | 141.8 | 4.00 |
| 总体响应代理（参照） | r=0.75 | flat | 54.8 | 3.94 |
| 总体响应代理（参照） | r=0.75 | mod | 119.7 | 3.88 |
| 总体响应代理（参照） | r=0.75 | tv | 141.8 | 3.81 |
| 联合八状态 softmax | r=1.00 | flat | 54.8 | 5.16 |
| 联合八状态 softmax | r=1.00 | mod | 119.7 | 4.90 |
| 联合八状态 softmax | r=1.00 | tv | 141.8 | 5.34 |
| 总体响应代理（参照） | r=1.00 | flat | 54.8 | 5.26 |
| 总体响应代理（参照） | r=1.00 | mod | 119.7 | 5.17 |
| 总体响应代理（参照） | r=1.00 | tv | 141.8 | 5.08 |

`E[N_response]=g×B_joint` 是把软概率解释为群体期望比例，不进行二项抽样或个体级计数推断。

## 识别阈值情景

| 行为模型 | 情景 | 叫声 | 半径(m) | 预期响应数 |
| --- | --- | --- | ---: | ---: |
| 联合八状态 softmax | theta_F=0.5 | flat | 54.8 | 5.16 |
| 联合八状态 softmax | theta_F=0.5 | mod | 119.7 | 4.90 |
| 联合八状态 softmax | theta_F=0.5 | tv | 141.8 | 5.34 |
| 总体响应代理（参照） | theta_F=0.5 | flat | 54.8 | 5.26 |
| 总体响应代理（参照） | theta_F=0.5 | mod | 119.7 | 5.17 |
| 总体响应代理（参照） | theta_F=0.5 | tv | 141.8 | 5.08 |
| 联合八状态 softmax | theta_F=0.6 | flat | 28.3 | 5.38 |
| 联合八状态 softmax | theta_F=0.6 | mod | 51.2 | 5.42 |
| 联合八状态 softmax | theta_F=0.6 | tv | 45.3 | 5.43 |
| 总体响应代理（参照） | theta_F=0.6 | flat | 28.3 | 5.39 |
| 总体响应代理（参照） | theta_F=0.6 | mod | 51.2 | 5.52 |
| 总体响应代理（参照） | theta_F=0.6 | tv | 45.3 | 5.58 |
| 联合八状态 softmax | theta_F=0.7 | flat | 14.6 | 5.53 |
| 联合八状态 softmax | theta_F=0.7 | mod | 21.9 | 5.77 |
| 联合八状态 softmax | theta_F=0.7 | tv | 14.5 | 5.69 |
| 总体响应代理（参照） | theta_F=0.7 | flat | 14.6 | 5.46 |
| 总体响应代理（参照） | theta_F=0.7 | mod | 21.9 | 5.67 |
| 总体响应代理（参照） | theta_F=0.7 | tv | 14.5 | 5.73 |

排名：联合八状态 softmax theta_F=0.5: tv>mod>flat；联合八状态 softmax theta_F=0.6: mod>tv>flat；联合八状态 softmax theta_F=0.7: mod>flat>tv；总体响应代理（参照） theta_F=0.5: tv>mod>flat；总体响应代理（参照） theta_F=0.6: mod>tv>flat；总体响应代理（参照） theta_F=0.7: mod>flat>tv。

## 保真度下降情景

| 行为模型 | 情景 | 叫声 | 半径(m) | 预期响应数 |
| --- | --- | --- | ---: | ---: |
| 联合八状态 softmax | decline=0% | flat | 54.8 | 5.16 |
| 联合八状态 softmax | decline=0% | mod | 119.7 | 4.90 |
| 联合八状态 softmax | decline=0% | tv | 141.8 | 5.34 |
| 总体响应代理（参照） | decline=0% | flat | 54.8 | 5.26 |
| 总体响应代理（参照） | decline=0% | mod | 119.7 | 5.17 |
| 总体响应代理（参照） | decline=0% | tv | 141.8 | 5.08 |
| 联合八状态 softmax | decline=5% | flat | 46.1 | 5.23 |
| 联合八状态 softmax | decline=5% | mod | 95.7 | 5.04 |
| 联合八状态 softmax | decline=5% | tv | 105.0 | 5.25 |
| 总体响应代理（参照） | decline=5% | flat | 46.1 | 5.30 |
| 总体响应代理（参照） | decline=5% | mod | 95.7 | 5.30 |
| 总体响应代理（参照） | decline=5% | tv | 105.0 | 5.28 |
| 联合八状态 softmax | decline=10% | flat | 38.0 | 5.29 |
| 联合八状态 softmax | decline=10% | mod | 74.7 | 5.20 |
| 联合八状态 softmax | decline=10% | tv | 75.3 | 5.29 |
| 总体响应代理（参照） | decline=10% | flat | 38.0 | 5.34 |
| 总体响应代理（参照） | decline=10% | mod | 74.7 | 5.41 |
| 总体响应代理（参照） | decline=10% | tv | 75.3 | 5.43 |
| 联合八状态 softmax | decline=20% | flat | 24.0 | 5.43 |
| 联合八状态 softmax | decline=20% | mod | 41.4 | 5.53 |
| 联合八状态 softmax | decline=20% | tv | 34.1 | 5.51 |
| 总体响应代理（参照） | decline=20% | flat | 24.0 | 5.42 |
| 总体响应代理（参照） | decline=20% | mod | 41.4 | 5.57 |
| 总体响应代理（参照） | decline=20% | tv | 34.1 | 5.64 |

排名：联合八状态 softmax decline=0%: tv>mod>flat；联合八状态 softmax decline=5%: tv>mod>flat；联合八状态 softmax decline=10%: tv>mod>flat；联合八状态 softmax decline=20%: mod>tv>flat；总体响应代理（参照） decline=0%: tv>mod>flat；总体响应代理（参照） decline=5%: tv>mod>flat；总体响应代理（参照） decline=10%: tv>mod>flat；总体响应代理（参照） decline=20%: mod>tv>flat。该情景不是噪声实测效应，联合 `B_joint` 保持 Q3 模型值不变。

## 权重敏感性与排名稳定性

| 行为模型 | 权重情景 | 半径排名 | 排名顺序半径(m) |
| --- | --- | --- | --- |
| 联合八状态 softmax | default | tv>mod>flat | 141.8,119.7,54.8 |
| 联合八状态 softmax | equal | tv>mod>flat | 141.8,119.7,54.8 |
| 联合八状态 softmax | fidelity_heavy | tv>mod>flat | 141.8,119.7,54.8 |
| 联合八状态 softmax | behavior_heavy | tv>mod>flat | 141.8,119.7,54.8 |
| 联合八状态 softmax | context_heavy | tv>mod>flat | 141.8,119.7,54.8 |
| 总体响应代理（参照） | default | tv>mod>flat | 141.8,119.7,54.8 |
| 总体响应代理（参照） | equal | tv>mod>flat | 141.8,119.7,54.8 |
| 总体响应代理（参照） | fidelity_heavy | tv>mod>flat | 141.8,119.7,54.8 |
| 总体响应代理（参照） | behavior_heavy | tv>mod>flat | 141.8,119.7,54.8 |
| 总体响应代理（参照） | context_heavy | tv>mod>flat | 141.8,119.7,54.8 |

逐行半径和期望响应数见 `tables/weight_sensitivity.csv`；逐行名次见 `tables/ranking_stability.csv`。

## 复现假设与边界

Q3 没有把单次回放的 `Npenguins` 与个体级响应标签一一对应。Q4 采用 `E[N_response]=g×B_joint`，它是群体期望，不是实测个体数。`Context`、群体规模、距离和叫声类型进入 softmax；`C(s)` 另使用 Q3 Context 效应归一化。`theta_F`、`I*`、`r`、`delta` 和权重均为模型情景参数。

Q3 pooled multinomial 未加入随机效应，Approach 组合稀疏；`B_joint` 是可观察行为组合概率，不是感知概率。Q4 未新增实验，不能把 `delta` 解释为已测得的响应噪声效应。

## 文件索引与图像

### 表格

| 文件 | 内容 |
| --- | --- |
| `tables/behavior_probability_comparison.csv` | 固定距离联合 softmax/总体代理 B，含 r、g、Context、P000 |
| `tables/context_factors.csv` | Q3 Context 效应与 C(s) |
| `tables/model_inputs.csv` | Q2 曲线、旧代理、Q3 标准化和特征顺序 |
| `tables/noise_sensitivity.csv` | 联合/代理 F 下降情景；不是实测噪声 |
| `tables/q3_response_anchors.csv` | 旧总体响应代理锚点 |
| `tables/ranking_stability.csv` | 联合/代理阈值、噪声、权重排名 |
| `tables/response_ratio_sensitivity.csv` | 联合/代理 r 情景半径与期望响应数 |
| `tables/state_anchors.csv` | 八状态 softmax 的 call_type×距离×state 概率 |
| `tables/state_coefficients_used.csv` | Q3 multinomial 系数展开 |
| `tables/threshold_sensitivity.csv` | 联合/代理 theta_F 情景 |
| `tables/typical_radii.csv` | g=8、after、r=1 的主结果与代理参照 |
| `tables/weight_sensitivity.csv` | 联合/代理权重情景 |

### 作图坐标

| 文件 | 内容 |
| --- | --- |
| `plot_data/index_profiles.csv` | 距离- F、联合/代理 B、联合/代理 I |
| `plot_data/ranking_profiles.csv` | 联合/代理情景排名 |
| `plot_data/sensitivity_profiles.csv` | 联合/代理半径与期望响应数 |
| `plot_data/state_probability_profiles.csv` | 固定距离八状态概率 |

### 图像

- `figures/index_profiles.png`：联合 softmax 与旧代理的距离-指数曲线。
- `figures/sensitivity_radii.png`：联合/代理 r、theta_F、F 下降情景。
- `figures/ranking_stability.png`：联合/代理排名对照。
- `figures/state_probability_profiles.png`：固定距离八状态联合概率。

## 未来回放与保护建议

- 增加叫声类型×距离×Context×群体规模的独立重复，同时记录船噪声、风浪、声压级和个体可识别性，用层级/配对模型校准 `g×B_joint` 的试次到个体映射。
- 觅食地可采用低速/绕行窗口、低噪声设备和被动声学基线；当前结果只支持通信干扰风险排序，不支持噪声导致种群下降的因果结论。

### 边界条件与局限性

有效半径依赖 Q2 4–256 m 拟合窗口和 Q3 50/100/150 m 状态锚点；连续曲线包含插值/外推。联合 softmax 继承 Q3 pooled 模型、稀有 Approach 状态和有限情境覆盖的不确定性。
