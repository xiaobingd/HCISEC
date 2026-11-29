# 正式实验复现

在仓库根目录运行。Python依赖：numpy、torch（本次2.5.0+cpu）、scipy、scikit-learn、threadpoolctl；独立复核复用旧verify模块，另外需要pandas。源码依赖仓库内 experiments/audio_phonetic_cross_content_20261127 的公共工具，不会调用其训练入口或覆盖其历史输出。

## 私有前置文件

outputs/vr261119_10x40_raw_acc/hierarchical_phonetic/ 中需要：

- acc_private.npz：2179个147×146 ACC窗口、有效掩码、匿名用户、词、唯一sample_id及10×12注册索引。
- teacher_private.npz：仅818个训练词窗口的392类CTC后验、掩码及对齐索引。
- normalization_final_private.npz：仅16训练词的通道均值、标准差及fit_indices。
- final_42_T0_private.pt、final_43_T0_private.pt、final_44_T0_private.pt：三个冻结1000步纯ACC主干。

此外需要官方wav2vec词表 .runtime/models/wav2vec2-lv-60-espeak-cv-ft/vocab.json（与已有教师版本对应），及仓库已发布的角色表、词典、历史纯ACC结果和verification_public.json。数据与权重不会上传；缺少这些文件时不能复现真实结果，不应自动生成替代数据冒充实验。

## 执行

PowerShell：

```powershell
$env:ARTICULATION_PYTHON = 'python'
& ./experiments/audio_articulation_cross_content_20261128/run_formal.ps1
```

依次执行合成测试、正式训练、全部阈值锁定、查询、独立复核和报告。训练默认三个种子，12个补充分支模型，每模型1500步，4个CPU线程。可用 formal_train.py --seeds 42 单独完成某个种子；已有检查点只有协议哈希一致且步数完整时才复用。不得为改变协议覆盖已有检查点。

输出：

- 私有检查点、中心、部署权重、分数与阈值仅存 outputs/vr261119_10x40_raw_acc/articulation/formal/。
- 公开方法与匿名聚合仅存本目录。formal_protocol_public.json 在训练前锁定；formal_threshold_lock_public.json 在任何查询评分前锁定全部150阈值。
- formal_results_public.json 包含450条逐用户×种子×类别记录和2250条逐用户×种子×词记录，以及四项主比较和各指标用户簇配对统计。
- 另包含150条合并全部913查询的逐用户×种子描述记录；它不改变预先锁定的英文主检验。
- formal_verification_public.json 记录全部15模型的重新推理、分数和阈值复核，以及独立ROC/秩AUC复算。

本次没有读取注册或查询Audio。正式查询协议固定为913个原有窗口，属于历史数据上的探索性复核；不能据此宣称新增盲测或开放集未见身份泛化。
