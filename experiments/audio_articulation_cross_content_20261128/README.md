# 发音条件残差身份补充分支

本目录包含开发阶段实现：`model.py` 模型结构；`audit.py` 五类教师映射审计；`test_model.py` 梯度与冻结主干合成测试；`train_development.py` 单种子开发训练；`diagnose.py` 独立开发词认证及路由诊断。

开发阶段结果、协议和复现条件见 [开发报告](../../outputs/vr261128_audio_articulation_cross_content/report.md)。该报告是正式训练前的单种子快照，不能当作三种子正式结果。

正式实验入口为 `run_formal.ps1`：16训练词、42/43/44三种子、每人K12、913查询窗口。`formal_train.py` 锁定协议并训练12个补充分支；`formal_evaluate.py` 先锁定150个阈值，再评估全部15模型；`formal_verify.py` 独立复算；`formal_report.py` 仅在验证通过后生成正式报告。详见 [复现说明](../../outputs/vr261128_audio_articulation_cross_content/REPRODUCE.md)。正式完成状态以 formal_results_public.json 与 formal_verification_public.json 为准。

本轮正式实验已完成并通过独立复核，见 [三种子正式报告](../../outputs/vr261128_audio_articulation_cross_content/formal_report.md)。正确Audio相对纯ACC的英文EER仅下降0.06个百分点，HTER上升0.17个百分点，尚未形成稳定独立收益；全部用户、词和种子均报告。
