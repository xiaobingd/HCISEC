# Stable acoustic prototype identity learning

方案6c99bb4。运行顺序：audit_prototypes.py、test_objective.py，通过prototype gate才运行train_development.py、evaluate_development.py、verify_replay.py、report.py。

全部私有缓存留在本地；无数据时只可运行合成测试，不得编造指标。本轮先seed42，门槛失败则不扩大种子和正式查询。
