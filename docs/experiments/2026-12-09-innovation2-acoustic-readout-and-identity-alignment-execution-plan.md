# 创新点二：声学分支读出位置与跨词身份联合学习实验
# Acoustic readout and identity-discriminative latent learning

日期：2026-12-09。状态：待执行。本文是[12月7日声学辅助深层身份方案](2026-12-07-innovation2-acoustic-guided-latent-identity-learning-plan.md)的执行细化，不重复建立另一条研究路线，不修改创新点一，也不覆盖已归档实验。与[共享编码器方案](2026-12-07-innovation2-shared-encoder-joint-optimization-plan.md)分开：本轮冻结192D身份主干，只改变独立声学分支的读出与监督。

## 1. 研究问题与现有依据

现有双分支模型从同一三轴ACC输入分别提取192D身份特征和39D预测声学属性。真实Audio仅用于训练声学预测器。完整十人K8历史查询EER/FAR/FRR/HTER为4.48/4.37/6.26/5.31%，纯ACC为4.96/4.84/6.83/5.83%；开发池EER/HTER却从4.24/8.74%变为4.50/9.30%。已有同容量、错配及随机身份码对照未确立稳定Audio独立贡献。

核心问题：39D回归输出是否限制了可用于认证的深层信息？能否通过身份分类与跨词约束，从Audio引导的潜在表征中获得相对纯ACC训练的额外收益？这是待验证假设，不假定隐层一定比显式属性好。

## 2. 结构与读取位置

```mermaid
flowchart TD
    X[三轴ACC 147×146] --> I[冻结身份编码器]
    I --> E[192D身份向量]
    X --> T[独立多尺度残差TDNN]
    T --> P[有效帧Mean和Std 128D]
    P --> H[Linear128到64 + GELU]
    H --> A[Linear64到39 声学回归]
    Y[真实Audio 仅训练] --> S[39D声学目标]
    S -. Huber .-> A
    L[身份与词标签 仅训练] -. CE和跨词SupCon .-> H
    H --> F[64D潜在身份表征]
    E --> Z[固定0.5加权拼接 256D]
    F --> Z
    Z --> V[白化 双模板相对匹配 阈值认证]
```

结构沿用原实现：Conv1d 147→64（k=3）、GELU、三个多尺度残差块（dilation=1/2/4，各64通道分四组）、多层输出拼接并1×1融合至64通道、有效帧mean/std池化得到128D，再经Linear128→64、GELU得到h，Linear64→39得到声学输出a_hat。首轮不加新可学习身份投影层，直接L2归一化h。身份分类头仅训练时保留；Audio回归头在64D读出部署时移除。原声学预测器77,351参数，去除64→39回归头后74,816参数（不含冻结主干）；实际参数以代码统计为准。

## 3. 主实验及匹配对照

| 组 | 辅助分支监督 | 读出 | 融合维数 | 新训练 |
|---|---|---|---:|---|
| P0 | 无辅助 | 仅ACC192 | 192 | 否 |
| A | 正确Audio回归 | 39D输出 | 231 | 复用原权重 |
| B | 同A | 64D隐层h | 256 | 否，与A同权重 |
| C | 正确Audio回归+身份CE+跨词SupCon | 64D隐层h | 256 | 是 |
| D | 仅身份CE+跨词SupCon | 64D隐层h | 256 | 是 |
| B128（诊断） | 同A | 128D池化层 | 320 | 否 |
| B39（维数诊断） | 同A | 64D隐层经训练折PCA至39D | 231 | 否 |

A/B/B128使用同一归档检查点、归一化及原数据；B39的PCA仅在合法训练折拟合。所有分支保持原融合权重0.5，分别在相同合法样本上拟合自身白化及后端。不同维数读出的比较不能直接归因于语义质量；B128/B39为预先声明的诊断，不替换主比较。

C/D同网络、初始化、身份分类头、批次、样本、优化预算和推理维数，D保留不参与损失的声学输出头以匹配初始化；记录实际梯度更新参数。若C相对D有可复现正向结果，再追加C_wrongrepeat（同人同词错窗）及C_wrongid（固定无固定点身份置换、同词供体），确保同一合法训练折内置换，记录供体复用及有效目标mask；C、错配组须匹配样本覆盖和训练预算，错配不能代替D。

## 4. 损失与训练

令h为64D隐层，z_h=L2Norm(h)，a为真实Audio声学目标。

- L_ac = 0.5 Huber_7(a_hat,a) + 0.5 Huber_32(a_hat,a)，delta=1；7维音高/周期性与32维低频相对谱，沿用原有效目标mask。
- L_id = CE(16 z_h W_norm^T, user) + 0.1 L_crossword；温度0.1，同人异词正对、异人负对（含同词），同人同词及自身排除；确保每个锚点至少有跨词正对。
- A/B为L_ac；C为L_id+λ L_ac；D为L_id。首轮λ=1，不更新冻结ACC192。身份损失在辅助64D上计算，而非让固定主干掩盖辅助分支判别能力。
- C/D采用匹配随机初始化，三种子42/43/44，三词折，每组9模型，共18个新训练实例。500步AdamW，lr=3e-4，weight decay=.01，clip=1，batch40=10人×2共同词×2窗。复用原批次规则和合法训练词。Audio缺失只mask回归项，不删身份样本。
- 记录辅助编码器/隐层处两项梯度范数、余弦及冲突比例、声学误差、输出方差、同人异词和异人同词间距。若有尺度问题，只允许在合法训练词内层留词验证λ∈{0.1,0.3,1}；保留λ=1预设结果，禁止根据历史查询选择权重。

## 5. 数据、注册和认证协议

沿用12训练词621个3秒ACC窗，三折每折8词训练、4词拟合后端；10个已知身份。输入三轴STFT 147×146，100ms窗/20ms hop，10–490Hz；先核验Audio时基、缓存、mask及同步来源，未经物理同步标定不声称精确对齐。先原前端精确重放；如修正采样率或前端，全组建立统一独立版本。

K8固定Pause、Play、Record、东南大学每词2窗，约24秒有效注册信号；校准233窗，历史跨词查询647窗，开发197窗采用原留一开发词协议。注册/校准/查询均仅ACC，不读取其Audio或用Audio进行筛选。所有组固定同一注册与查询索引。融合 z=L2Norm([e192;0.5 L2Norm(v)])，v为所选声学分支读出。各组分别拟合原50%收缩白化、等词训练原型、双模板及三折相对余弦评分；各组校准冒充Q95(higher,nextafter向上)锁阈值。查询只报告，不调参。

主分析完整十人，九目标排除U05仅作敏感性，仍保留其背景及冒充试次。报告宏EER、FAR、FRR、HTER、AUC、描述性FRR@FAR≤5%，以及逐用户逐种子结果。额外按content_gap.py同查询、同K、同后端构建全同词/全异词注册匹配，报告G_content=EER_cross−EER_same；K2/K4按原可用窗口协议分别固定，不用K8结果直接减去不匹配的同词结果。

## 6. 执行顺序及判定

1. 重放P0/A并核对既有指标、样本ID及检查点。提取B、B128、B39；确认各读出尺寸、参数、mask正确，不训练新网络。
2. 训练C/D的18个模型，固定配置后评估开发及历史查询，报告全部种子，不挑最佳用户/种子。
3. 主机制比较C vs D（Audio独立贡献）。B vs A检验读出方式；C vs B检验身份约束的整体效果；C vs P0检验系统净收益。C vs B不是完全匹配训练轨迹的因果对照。C vs A为系统比较。跨内容损失必须同时检查，不能只看EER。
4. 每人先跨种子聚合，以用户为单位配对bootstrap 10000次、精确符号翻转，预设比较族Holm校正；报告效果量、95%CI和p值。历史词反复被评估，结果仅为探索性；10个用户不是由窗口、种子或词折扩充得到的独立样本数。
5. 若B优于A，说明深层读出有候选价值；若C优于B但不优于D，不能归因给Audio；若C优于D且相对P0有净收益，再进行两种错配对照；若C不缩小G_content，不宣称特别解决内容变化。工程期望C相对P0 EER降低约10%、HTER改善、锁阈FAR/FRR不恶化，不是发表硬门槛。未通过核心对照不堆叠新模块。
6. 只有冻结模型、前端、K8索引、词表、校准规则并采集独立跨会话新查询后，才可确认泛化。无新增数据不得称为独立盲测。

## 7. 实现与交付

建议沿用12月7日既定实现目录 `experiments/innovation2_acoustic_latent_identity_20261207/`，输出 `outputs/vr261209_innovation2_acoustic_readout/`。如已存在同协议实现则复用而非重写。交付protocol_public.json、frontend_audit_public.json、training_audit_public.json、per_user_results_public.json、content_gap_public.json、verification_public.json、report.md，另报告各读出实际部署参数量及推理时间（实测后填写）。只发布代码及匿名聚合指标，私有权重、原始音频、身份映射和逐样本分数不上传。

## 8. 可复核依据

- [现有双分支方案](2026-12-07-innovation2-current-cross-content-acoustic-guided-authentication.md)
- [既有64D潜在身份方案](2026-12-07-innovation2-acoustic-guided-latent-identity-learning-plan.md)
- [原多尺度结构](../../experiments/acoustic_information_decomposition_20261203/architecture.py)
- [原回归与跨词身份损失](../../experiments/acoustic_information_decomposition_20261203/run.py)
- [K8历史与开发结果](../../outputs/vr_personal_cycle_multiscale_joint/report.md)
- [声学归因消融](../../outputs/vr261203_acoustic_information_decomposition/report.md)
- [跨内容损失](../../outputs/vr_cross_content_gap/report.md)

本文只提交实验计划，尚未执行训练或产生新指标。
