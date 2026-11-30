# Audio-Guided Phonetic-Aware Contrastive Identity Learning

日期：2026-11-30。状态：待执行方案，未报告新实验结果。
目标：验证真实 Audio 在训练阶段能否通过发音条件引导难负样本学习，提高 VR 原始三轴 ACC 的闭集跨内容身份认证能力。注册和查询均只用 ACC，以隔离训练期 Audio 的贡献（实际产品允许注册 Audio，但不在本轮改变注册机制）。

## 1. 出发点与待检验假设

依据提交 9b960e114ca2147aa7f5c4c4f53195dad901ce2a 与 6ae87ff33f7e518b2afd151f6541dc7a0fa007a5：
- [发音条件残差正式报告](../../outputs/vr261128_audio_articulation_cross_content/formal_report.md)：纯 ACC EER 5.66%，正确 Audio 5.60%，匹配无 Audio 5.71%；未建立独立稳定收益。
- [融合诊断](../../outputs/vr261128_audio_articulation_cross_content/formal_routing_fusion_diagnostic_public.json)：英文两类、10 用户、3 seed 平均，正确 Audio 分支本人/冒充者分数贡献约 0.1805/0.1380，差 0.0425；无 Audio 分支约 0.1687/0.0518，差 0.1169。贡献是融合分数分量，不是分支单独余弦或因果证据。
- [独立身份监督](../../outputs/vr261130_audio_articulation_branch_identity/report.md)：分支训练间隔违规率由 90.31% 降至 4.69%，但留出开发词未通过预设门槛。
- [竞争评分](../../outputs/vr261130_audio_closedset_margin/report.md)：纯 ACC 4.31%，正确 Audio 4.24%，匹配无 Audio 4.26%；主要收益来自评分后端。

假设：预测发音类别的辅助监督可能增加用户共性而非身份差异。应让 Audio 仅提供训练样本间的发音关系：同一身份跨词拉近，不同身份且发音相似时强化推远。发音相似是待检验的难样本先验，不假定它等价于 ACC 身份混淆。本方法与已有 Audio 身份嵌入距离蒸馏、局部时间对齐、音素预测、残差融合不同；不宣称已证实创新性或有效性。

## 2. 固定模型与输入

复用 audio_phonetic_cross_content_20261127 的纯 ACC192 编码器和输入协议；单身份编码器，不使用64维补充分支、发音分类头、GRL、Audio embedding 拼接或生成器。原始三轴硬件 ACC，3 秒非重叠 IMU 起点窗口，100 ms STFT、20 ms 步长、10–490 Hz、147×146 log-power；标准化仅拟合训练词。输出 L2 归一化 192 维身份向量 z。查询不得使用 Audio 定位、VAD 或词标签。所有组同初始化、训练批次、优化器与步数，主干可训练。

## 3. Audio 发音描述（仅训练）

复用既有冻结 wav2vec2 CTC 教师缓存，记录实际模型 revision、词表和缓存 SHA256，不猜测模型版本。使用完整非 blank 音素 token 后验，而非 ECAPA 身份向量或仅五类发音方式。对窗口 i 的有效帧 t：
- m_t = sum(nonblank posterior)，q_t = p_t(nonblank)/max(m_t, eps)；
- w_t = m_t * max(q_t) * valid_t * 1[m_t >= 0.001]；
- h_i = sum_t(w_t q_t)/sum_t(w_t)，L2 归一化。
- eps=1e-8；无有效质量则记录 invalid，不伪造标签、不删除 ACC 样本。教师 token 维度以真实词表为准。
- r_ij = cosine(h_i,h_j)。仅取训练词窗口级配对，不要求逐帧物理同步。复合 IPA token 保留完整 token；不拆字符。
- B2 使用已有词典/G2P 的同词表 token 计数向量，L2 归一化后余弦；无法映射的 token 明确记录。B3/B2 描述可能反映不同粒度，不假定 Audio 距离必然更准确。
- B4 在训练词范围内按用户做固定 seed 的跨词无固定点描述置换，每个描述仅使用一次（可用不同词之间的二分图完美匹配）；保持用户、描述边际分布和有效性信息，不置换 ACC 或标签。如果无法构造全覆盖置换，停止并报告，不静默改协议。
- 无效描述：使用所有组共同的候选资格掩码，仅辅助 Triplet 排除不能同时比较的 anchor/negative；CE、SupCon、注册及查询始终保留全部 ACC。记录无效比例与每用户/词的覆盖。如出现无有效候选 anchor，所有辅助组跳过该 anchor，不能因组别不同改变样本数。

预训练前审计（训练数据内）：同词与异词 Audio 距离、同音素跨词关系、词典距离相关性、同一词同/异用户距离（检查身份泄漏）、实际配对与跨词置换的差异；按用户和词记录有效窗口与候选覆盖。若描述近常量、候选不足或无法映射，则先报告问题，不进行正式训练。Audio 后验是自动伪标签，并非人工真值。

## 4. B0–B4 完全匹配的对照

| 组 | 方法 | 辅助负样本排名依据 |
|---|---|---|
| B0 | 纯 ACC CE + 跨词 SupCon | 无额外 Triplet |
| B1 | 普通 ACC 难负样本 | 当前 z 的 detached 余弦 |
| B2 | 词典发音引导 | 词典 token 描述余弦 |
| B3 | 真实 Audio 发音引导 | 正确配对 Audio 描述余弦 |
| B4 | 置换 Audio 对照 | 跨词置换后的 Audio 描述余弦 |

所有辅助组使用完全一致的候选池和权重规则：anchor 为当前 batch 的每个有效窗口；正样本从同身份不同词窗口按预生成 seed 索引选 1 个（所有组共享）；负候选为不同身份且不同词的窗口。每组取各候选排名前8，按排名等权（即选中权重1、未选0）；相似度并列以共享预生成随机顺序打破，禁止按用户编号偏置。候选不足8时各组共同取可用数量，记录覆盖，空池共同跳过。排名 detached，不回传 Audio 或排名梯度。这样 B1–B4 使用相同负样本数量、权重分布、正样本、损失形式和模型容量，仅改变排名依据。记录每用户被选为负样本的次数、被选负样本的词分布及真实 ACC 混淆程度。若 B3/B2 选择几乎相同，不将其解释为独立 Audio 价值。

## 5. 损失与训练细节

s_ij = z_i^T z_j；L_triplet = mean_valid_anchor(mean_selected_negative(max(0, 0.2+s_an-s_ap)))。
L = L_CE(scale16) + 0.1 * L_crossword_SupCon(temp0.1) + lambda * L_triplet。
B0 lambda=0；B1–B4 lambda=0.1；margin=0.2。固定 top8、lambda、margin，不扫描。
AdamW lr=0.0003、wd=0.01、grad clip=1；float32；无新增数据增强。1000 步固定末步，batch80=10用户×4共同训练词×2独立窗口，复用已有跨词 batch 逻辑。每 seed 共享主干和分类头初始化、批次及正样本索引。B0 可复用严格一致的历史权重，但须核验训练协议、初始化、batch、归一化与评估一致，否则重训。训练步数不是原双分支1500步；所有新单编码器组匹配1000步，避免把训练预算作为 Audio 收益。

记录 CE、SupCon、Triplet、激活 hinge 比例、各损失梯度范数、跨词 genuine/impostor gap；只用训练数据诊断。若辅助 loss 无有效梯度或候选覆盖异常，报告并停止正式扩展，不用查询集改参数。

## 6. 开发与正式数据协议

复用已有 10 人、40 个提示词数据和原始 2179 个固定窗口，不新增过滤规则。已知词角色参考 [正式协议](../../outputs/vr261128_audio_articulation_cross_content/formal_protocol_public.json)。锁定本轮数据哈希、样本ID、角色、初始化与教师缓存哈希。

开发（探索性复用历史划分）：
- 12 fit 词 ID: 0,1,2,4,5,6,7,10,11,13,14,15；4 dev 词 ID:16,17,33,34（197窗口）。seed42 五组模型。
- 4折循环：一个开发词查询、一个开发词校准、其余两个开发词各2条独立注册窗口，每人 K4。注册、校准、查询互不重叠；全部10人及9个冒充身份保留。
- 只训练12词、只读12词的 Audio；开发词仅 ACC。每折先锁定阈值再评分。
- 开发门槛（本方案预先提出的工程规则）：B3 相比 B0/B1/B2/B4，在主竞争评分下 EER 均至少降低0.10个百分点且 HTER 均不升高；原余弦结果一并报告。若通过，先在同开发协议补 seed43/44，要求三种子平均满足同一门槛且 B3 对 B1/B4 的 EER 改善至少2/3种子。失败则停在开发报告，分析负样本覆盖、混淆和梯度，不用正式查询选参。门槛并非统计显著性证明。
- 通过后固定设置，以16 fit 词（12+4；818窗口）从头训练三种子五组；不以开发权重选择某个正式模型。

正式历史池（探索性复核，不是新增盲测）：
- 注册词20,21,22,23，每人每词3条，K12，共120窗口；校准词8,18,24,30,31，共233窗口。
- 查询英文短词25,26,27,28,29（241）；英文长词3,9,12,19,32（333）；中文35,36,37,38,39（339）；共913窗口。核验实际计数，若不符先解释；不得以筛选修复。
- 三 seed 42/43/44，全部5组，15评估；Audio 只读16训练词。注册/校准/查询 Audio reads=0，不用词标签选择推理分数。用户编号实名映射仅私有保留。

## 7. 认证评分、指标与判定

复用冻结的竞争身份评分：s(q,u)=cos(z_q,p_u)-max_{v!=u}cos(z_q,p_v)，p 为 K12 注册 ACC 向量的归一化均值，背景为其余9已注册模板，系数1固定。原绝对余弦作为次要诊断，两个后端分别校准阈值。各模型各用户阈值=(校准本人 Q10+全部9冒充身份校准 Q95)/2，先锁定再查询，禁止读查询真值选择阈值。闭集竞争评分不能直接推广到未知用户/开放集。

主指标英文短/长词 EER 等权、用户宏平均、seed平均；HTER、FAR、FRR、AUC；中文及全913合并为补充；完整匿名逐用户、逐词、逐 seed。EER 是查询曲线的描述性指标，不作为实际部署阈值。B3-B0/B1/B2/B4 四项主 EER 配对，以用户为独立单位，10000次用户簇bootstrap、1024精确符号置换，Holm4校正。报告95%CI、原始及校正p、改善用户/种子。HTER 等次要指标配对报告，不把次要指标冒充预设主检验。

正式目标：B3 同时降低 EER/HTER 相比同容量无 Audio 难负 B1、词典 B2、置换 B4，且优于 B0；EER 3.50% 为探索性目标，不是预测或通过标准。若仅超过 B0 而不超过 B1/B2/B4，不能声称真实 Audio 的独立增益。统计不显著时如实报告效应量与不确定性；不能挑人、挑词、挑种子。即便历史池通过，最终结论须在新增独立录制（新的跨词查询及独立校准、预先锁定）确认；本轮不宣称开放集或因果物理同步。

## 8. 运行顺序、交付与复核

建议新建 experiments/audio_phonetic_aware_contrastive_20261130/ 与 outputs/vr261130_audio_phonetic_aware_contrastive/，不要修改创新点一或既有实验目录。
1. audit_teacher.py：检查 Audio 描述、置换、覆盖、词典映射；保存匿名聚合和哈希。
2. test_objective.py：验证正负条件、相同候选数、并列处理、权重、无效描述、无 Audio 梯度、训练/评估隔离。
3. train_development.py / evaluate_development.py：按门槛执行，不在正式池试参。
4. 通过门槛才运行 train_formal.py / evaluate_formal.py；分开校准锁定及查询评分。
5. verify_replay.py：重新提取特征、复算阈值及分数；独立计算 EER 等指标，核对冻结的评分规则、训练 batch/初始权重一致及零查询 Audio。
6. report.md：记录实际已完成阶段、所有对照、失败情况、统计及局限；保存 protocol_public.json、teacher_audit_public.json、training_audit_public.json、development_results_public.json、development_gate_public.json；正式完成时保存 formal_results_public.json、threshold_lock_public.json、verification_public.json 等匿名汇总。

只上传代码、匿名聚合结果、方法及哈希；不上传姓名、原始信号、音频后验、逐样本分数、embedding、模型权重、私有缓存、身份映射或具体阈值。无私有数据只能执行合成测试，不编造真实指标。

本方案的 top8、等权排名、lambda、margin、1000步、开发门槛是为落地选定的待验证工程默认值，并非已知最佳设置。核心假设是 Audio 引导采样能在同容量同预算对照下提供额外跨词身份收益；若失败，停止本候选并记录原因。
