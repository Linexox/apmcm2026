# 交接单

## 当前进度

题目 C 问题 3 已完成数据入口、配对响应率、总体 logistic、8 状态 multinomial、三套两部分延迟模型、代表性预测、图表和交付验证。

## 已验证产物路径

- src/apmcm2026/q3_solver.py
- outputs/q3/DELIVERY_q3.md
- outputs/q3/tables/
- outputs/q3/plot_data/
- outputs/q3/figures/
- docs/03_experiment_log.md

## 已排除的死胡同

- 系统 Python 缺少科学依赖，使用仓库已有 bundled runtime 运行，未安装依赖。
- expID 是 139 个完整 call/control 配对，响应率 CI、系数 bootstrap 和 GroupKFold 均按 expID 聚类。
- NA 和 no-response 没有进入 log(latency) 回归，HeadsUp 的 9 条正响应零延迟单独计数。

## 下一会话第一条执行指令

运行 py_compile，再执行 Q3 bundled runtime 命令并抽检 outputs/q3/tables/representative_predictions.csv 和 latency_missingness.csv。

## 当前卡点

全仓 compileall、Q3 定向编译和管线均通过。
