# Predictability-Gated Acoustic Residual Identity Learning

执行方案：GitHub 8d33bd2。真实完成阶段A：12个预测器、500步/模型、3个词折、一个seed42；不是三种子联合身份训练。

顺序：`test_objective.py` → `audit_targets.py` → `train_predictors.py` → `evaluate_predictability.py` → `evaluate_predicted_fusion.py` → `verify_replay.py` → `report.py`。

原始数据及目标/预测/权重缓存均为私有，不随仓库提供。标准化和监督只用各折8训练词，全部621个ACC认证窗口保留。无数据时仅能运行合成测试，不得编造真实指标。

阶段A完整门槛失败：P3融合HTER未超过P2融合。按协议未执行阶段B/正式查询，没有D0–D4成绩。
