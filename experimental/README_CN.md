> 本文件是历史P2-14归档说明；公开候选包刻意不分发PEER原始曲线及混合逐点预测。复现以根目录README.md和prepare_peer_inputs.py、replay_archived.py为准。

# P2-14 完成版：三协议GRU重复种子及论文V2.5
本包沿用P2-13从P2-05C恢复的12根实测试件（103864状态）、屈服尺度和三个试件级隔离协议。未新增试验或有限元求解。固定n=1 Bouc–Wen及路径退化BW的结果沿用P2-13实际训练；后者不是完整BWBN。GRU单层24隐藏单元、Adam .003、16轮、TBPTT 256，训练种子17/29/43；8组本轮训练，pooled4_fixed seed17使用历史权重重放。所有试件曾接触，回顾性留出。网络未做独立内层超参数调优；不能声称普适领先。

## 复现
依赖 Python、numpy、pandas、scipy、numba、torch。`python benchmark.py` 复算BW及Yield-NR；`python complete_gru.py pooled4_fixed 29 --budget 3600` 按协议和种子训练或续训（已完成JSON存在时跳过；若需重新训练，先备份对应权重、JSON及预测文件，然后移走JSON；pooled4_fixed seed17默认加载归档权重）。协议：pooled4_fixed、PEER_to_Yoneda、Yoneda_to_PEER；种子17/29/43。`python aggregate.py` 生成逐试件和组等权均值、种子统计及集成；`python finalize_audit.py` 独立算式复核84组力及外功指标。`revise_manuscript.py` 从原V2.4生成V2.5正文；原稿需置于本目录上一级。成稿另做跨页表格防拆行排版调整。

## 主要数据
results/metrics_all_models.csv（84组），group_metrics_final.csv，gru_seed_summary.csv，final_metric_audit_84.csv，逐点预测压缩CSV、9组GRU权重及训练记录、BW参数与NR系数。重复种子产生311592条留出预测记录，不是新增独立实测状态。GRU均值和逐点集成分别计算，不挑选测试表现最好的种子。路径尺度外功误差不等同纯滞回耗能。论文V2.5新增第5.6节和表9c，保留V2.4既有内容。完整BWBN与充分调优深度模型仍未完成，建议下一阶段转投稿前全文审查，不再盲目扩大有限元工况。
