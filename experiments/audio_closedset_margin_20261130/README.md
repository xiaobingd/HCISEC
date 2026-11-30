# 固定竞争身份间隔评分

闭集中每个目标用户的评分为 `s_target - max(s_other9_registered)`，系数固定1。注册和查询只使用ACC；全部10个注册模板均需在部署端可用。不需要重训，不能把效果归因于Audio，也不能用这批闭集结果声称未知攻击者开放集有效。

源模型为audio_articulation_cross_content_20261128的全部15个既有正式模型：16词、42/43/44种子、K12、913查询。原权重、模板、窗口保持不变，另存新150阈值。开发门槛已在读取开发变换结果之前写入另一研究的cohort_formal_gate_public.json。

仓库根目录执行：

```powershell
python experiments/audio_closedset_margin_20261130/test_margin.py
python experiments/audio_closedset_margin_20261130/run.py --phase calibrate
python experiments/audio_closedset_margin_20261130/run.py --phase query
python experiments/audio_closedset_margin_20261130/verify_replay.py
python experiments/audio_closedset_margin_20261130/report.py
```

需要已有私有ACC缓存、冻结检查点、原模板/分数及公开协议；缺少私有文件时不能运行真实数据。Python依赖与原正式实验一致。私有输出在outputs/vr261119_10x40_raw_acc/closedset_margin_20261130/，公开报告在outputs/vr261130_audio_closedset_margin/。

全部15模型重新推理并与原余弦分数比对；独立循环复核最大竞争模板排除；全部用户/词/种子的指标独立复算。逐词结果按种子拆分公开JSON，避免单文件过大；仅公开匿名聚合，不公开逐样本分数、模板、阈值或权重。
