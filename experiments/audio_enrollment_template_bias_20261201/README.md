# Audio-assisted enrollment template bias correction

方案e4b942b。顺序：prepare.py、test_objective.py、train_correction.py（可用--fold 0/1/2独立CPU进程）、evaluate_mechanism.py、verify_replay.py、report.py。

本轮完成150个500步校正器，机制gate失败，未做开发及正式认证。私有数据不随仓库提供；无数据只能运行合成测试，不能编造真实指标。
