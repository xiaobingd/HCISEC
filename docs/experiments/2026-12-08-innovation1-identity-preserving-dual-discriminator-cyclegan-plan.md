# 创新点一候选：基于深层身份特征保持的 CycleGAN 跨模态身份认证
# Identity-Preserving Dual-Discriminator CycleGAN (IPD-CycleGAN)

日期：2026-12-08。状态：待执行。本次仅上传实验方案，保留开题报告的 CycleGAN 主体，不修改已有实验及创新点二。

## 1. 研究目标与已有证据

任务为 VR 同词/固定口令身份认证（1:1 verification）：注册阶段允许真实 Audio+ACC，校准与认证阶段仅 ACC。研究假设：利用独立训练、冻结的 ACC 身份感知网络，将身份保持直接约束到 CycleGAN 的生成信号上，减少跨模态生成中对认证有用的信息损失，并检验该机制是否能改善注册模板与最终认证。

既有实验不支持仅凭重建质量或内部瓶颈特征宣称认证增益：
- [历史身份判别 CycleGAN](2026-11-16-identity-discriminative-cycle-protocol.md)：在生成器输入编码器上加 CE/SupCon 等损失，与本轮外部冻结身份网络对生成输出的直接监督不同。
- [真实注册 Audio 固定共享映射](../../outputs/vr261208_real_enrollment_audio_48000/report.md)：T2未通过匹配对照。
- [最新十人个人 CycleGAN 注册模板增强](../../outputs/vr261208_cycle_enrollment_template/report.md)：90套训练实例，原ACC192 EER/HTER=5.05%/5.90%，无生成的P0频谱融合4.73%/5.57%，正确Audio生成P2为4.80%/5.52%，错身份Audio P3为4.71%/5.52%。尚未证明生成器独立价值。
- [分频带局部响应](../../outputs/vr261208_cycle_local_response/report.md)及[融合排序](../../outputs/vr261208_cycle_fused_rank/report.md)未形成稳定净增益。
- [残差Diffusion](../../outputs/vr261208_acoustic_residual_diffusion/report.md)亦未达到继续条件。本轮不引入Diffusion。

文献依据：
1. Kataria et al., Deep Feature CycleGANs: Speaker Identity Preserving Non-Parallel Microphone-Telephone Domain Adaptation for Speaker Verification, INTERSPEECH 2021. https://www.isca-archive.org/interspeech_2021/kataria21_interspeech.pdf 。借鉴冻结说话人网络的多层深特征判别器及深特征约束。本文的轻量池化MLP是面向ACC的改造，并非复刻其3D特征判别器。
2. Identity-aware CycleGAN for Face Photo-Sketch Synthesis and Recognition, Pattern Recognition 2020. https://doi.org/10.1016/j.patcog.2020.107249 ，开放版本 https://arxiv.org/abs/2103.16019 。借鉴以独立识别特征监督生成结果的身份保持。本轮固定身份教师而非交替优化教师。
3. CycleGAN, a Master of Steganography, https://arxiv.org/abs/1712.02950 。循环重建可能利用隐藏信息，仅作为风险与未来诊断依据，不代表本数据已经证实此现象。

原有研究处理的声学采集域或人脸图像域与ACC/Audio的异构模态不同；不得照搬原文收益或声称新增模块必然有效。

## 2. 总体架构

保留原Mei三轴生成器（32/64/128通道及残差块）、G:ACC→Audio、F:Audio→ACC、两个原PatchGAN判别器DA/DB、配对和循环损失。仅在F(a)直接生成ACC路径增加DIFD和MIPP；本轮不修改Audio生成端、不加入额外身份条件注入、注意力或身份空间循环损失。

```mermaid
flowchart TD
    X[真实注册ACC x] --> G[正向生成器 G]
    A[真实注册Audio a] --> F[反向生成器 F]
    G --> AH[生成Audio]
    F --> XH[生成ACC]
    AH --> F
    XH --> G
    X --> BASE[原双向配对与循环损失]
    A --> BASE
    XH --> DA[原ACC PatchGAN]
    AH --> DB[原Audio PatchGAN]
    X --> E[独立冻结ACC身份网络 E]
    XH --> E
    E --> DIFD[模块1 深层身份特征判别器]
    E --> MIPP[模块2 多层感知及全局身份保持]
    DIFD -. 梯度 .-> F
    MIPP -. 梯度 .-> F
```

DIFD为ACC谱域原PatchGAN之外的第二个ACC判别器；整个双域系统实际上有原DA、DB和新增Df三个判别器，避免“双判别器”被误读为全系统仅两个。身份教师冻结但生成路径必须保持输入梯度。

## 3. 数据和前端固定

沿用[上一轮注册模板增强方案](2026-12-08-innovation1-personal-cyclegan-enrollment-template-augmentation-plan.md)，十人×40词×8遍，共3200条原始硬件三轴ACC录制窗。R=1–3遍（1200条），C=4–5遍（800条），T=6–8遍（1200条）。每声明身份120本人、1080异人同词查询。所有十人和全部九名冒充来源保留。

注册留一遍交叉拟合h=1,2,3：
- 每个个人生成器只以另外两遍80对同人Audio/ACC训练或微调；对应折身份教师与独立评估网络只用全体十人另外两遍800条真实ACC训练。
- 留出遍的真实Audio仅用于该折完成后的生成，留出遍真实ACC仅用于机制评估及合法真实注册模板。不得进入该折生成器或身份教师训练、归一化、选模。
- 校准/查询只读取真实ACC，不读取Audio，不按Audio质量过滤。
- 固定首轮单折h=3；阶段A/B门槛只依据注册内留出遍机制结果，不读取C/T分数。随后才补h=1,2，最终模板由三折生成样本共同构成。
- 因为h=3用于决定是否扩展，相关留出遍结论属于探索性诊断；三折共享用户/录制池，不是独立受试或新盲测。历史同会话查询已反复使用，后续需独立会话确认。

前端复用上一轮48kHz WAV PCM解释、16kHz重采样、Mei Audio STFT（4096窗、1024 hop、16384 FFT、50–7600Hz几何40频点、32帧）及原三轴ACC 3×40×32谱。先核查实际缓存、采样ID、时钟映射、原录制边界和频率网格；44.1kHz候选时基与48kHz头部的物理同步仍需独立确认。首轮不更换前端或频率范围。若存在缺失、错配或尺度错误，先记录并按匹配共同协议修复，不依据查询结果删人或词。

生成器的每人每折归一化仍按原两遍训练数据拟合；生成ACC先逆变换到共同log-power谱域，再按该折全体真实ACC拟合的身份教师尺度变换。真实与生成输入使用同一身份网络尺度，不把不同人的个人归一化输出直接比较。保留可微分Torch操作及截断/饱和审计；不得给生成谱伪造原始波形幅度或原始时域统计。身份监督路径不转numpy、不detach生成数据。

## 4. 阶段A：独立冻结ACC身份感知网络

输入真实三轴时频图，输出单位192维身份向量与三个中间层特征，不使用此前720维统计作为教师输入。

| 层 | 配置 | 输出 |
|---|---|---|
| 输入 | 三轴共同谱空间 | 3×40×32 |
| Block1 | Conv3×3 stride1/pad1, GroupNorm, GELU | 32×40×32 |
| Block2 | Conv3×3 stride2/pad1, GroupNorm, GELU | 64×20×16 |
| Block3 | Conv3×3 stride2/pad1, GroupNorm, GELU | 128×10×8 |
| 池化 | 空间mean+std | 256 |
| 投影 | Linear 256→192, L2归一化 | 192 |
| 训练头 | 10类cosine classifier，scale16 | 10 |

每层GroupNorm预设8组，std使用unbiased=False及数值下限。身份教师训练只使用合法真实ACC。L_E=CE+0.1 SupCon；SupCon temperature=0.1，同人不同录制为正、异人（包括同词）为负。batch40=10人×2共同词×2训练遍，AdamW lr3e-4、wd0.01、clip1、1500更新、seed42。首次前向/梯度检查通过后固定末步权重，eval模式冻结所有参数；身份教师训练头不进入生成监督。

每折另训练独立评估网络 E_prime：使用相同频谱可计算的720维统计及原192维MLP身份训练风格（700更新，固定seed42）。E_prime仅用该折两遍真实训练数据及其尺度，禁止参与生成损失、检查点优化或DIFD。也以该网络的真实ACC表现作为同协议基线。

验收：以两遍真实训练模板评估注册留出遍真实ACC的同词验证EER、AUC、本人与最近异人间隔，检查10人逐人结果。CNN教师需在相同留出遍、相同模板后端下优于E_prime统计网络且无明显身份崩溃；历史完整ACC192 EER5.05%及全R统计谱EER10.57%只作参考，不能把不同划分数字当成验收结果。首轮若CNN不具备足够真实数据判别力，暂停生成微调，记录教师问题。不要通过反复挑选留出遍成绩制造教师增益。

## 5. 模块一 DIFD：深层身份特征判别器

E(x)提取h1/h2/h3卷积特征图。每层使用训练真实谱拟合的固定逐通道均值/标准差（std下限1e-6）规范特征；DIFD的每层1×1卷积可训练，将32/64/128通道分别投影到16通道，再adaptive average pooling 2×2、flatten64。三层拼接192维，经Linear192→64、LeakyReLU(0.2)、Linear64→1，无sigmoid。特征教师E冻结，DIFD投影及MLP独立优化。

H_real=H(x), H_fake=H(F(a))。
    L_Df = 0.5 * mean[(Df(H_real)-1)^2 + Df(H_fake)^2]
    L_feat_adv = mean[(Df(H_fake)-1)^2]

训练DIFD时生成样本detach；更新G/F时冻结DA/DB/Df的参数但保留对生成输入的反向传播，E始终eval/frozen。DIFD只约束身份相关特征的边缘分布，并不保证身份正确；不要将它误称为显式身份分类或身份条件判别器。本轮保持简单结构以验证作用。

## 6. 模块二 MIPP：多层身份感知保持

利用成对真实ACC及其Audio的生成ACC进行同域约束。令 z=E(x), z_hat=E(F(a))，h_norm为各层冻结训练尺度规范后的特征。
    L_per = (1/3)*sum_k mean(abs(h_norm_k(x)-h_norm_k(F(a))))
    L_id = mean(1-cos(z,z_hat))

真实教师特征可以detach缓存，生成特征必须保留梯度到F。MIPP监督真实配对生成输出而非G自身瓶颈；不强行对齐ECAPA与ACC嵌入。深层特征可能仍含内容、采集状态等信息，必须独立验真，不能先验宣称纯身份信息。

## 7. 总损失与消融

沿用原双向LSGAN（两生成路径求和）：
    L_pair = mean(abs(G(x)-a)) + mean(abs(F(a)-x))
    L_cycle = mean(abs(F(G(x))-x)) + mean(abs(G(F(a))-a))
    L_base = L_adv + 10*L_pair + 10*L_cycle
    L_G = L_base + lambda_f*L_feat_adv + lambda_p*L_per + lambda_i*L_id

首轮新增损失权重预设lambda_f=1、lambda_p=0.5、lambda_i=1。非文献最优值。记录作用于F的每项梯度范数及与L_base梯度余弦；真实/生成特征范围、饱和率、判别器输出及损失。若数值异常或梯度失衡，在合法训练数据上进行一次预先记录的共同尺度修正；不得用C/T或某方法的留出表现扫权重。

| 组 | 模块 | 配置 |
|---|---|---|
| M0 | 原CycleGAN | L_base；匹配追加训练 |
| M1 | DIFD | L_base+L_feat_adv |
| M2 | MIPP | L_base+0.5L_per+L_id |
| M3 | DIFD+MIPP | 全部上述损失 |
| M4 | 可选后续身份空间循环 | M3+1-cos(E(F(G(x))),E(x))；首轮不运行 |

M1−M0检验特征对抗，M2−M0检验配对感知身份监督，M3−M1/M2检验互补性。单轮不能充分排除新增判别器容量或Audio/循环独立贡献，见第11节。

## 8. 复用权重与执行成本

优先复用上一轮正确Audio个人CycleGAN P2的30个注册留一遍检查点（10人×3折、1867步）。核查实际训练索引、前端、个人尺度、G/F架构、checkpoint哈希；严禁复用见过完整R三遍的旧个人模型。每个声明用户和折，M0–M3从完全相同G/F初始化出发，使用相同配对训练批次、随机流、优化步数和学习率；原1867步P2保留为额外未追加训练对照。

追加500步，batch16，Adam betas=(0.5,0.999)，生成器lr2e-5，原及新增判别器lr1e-4，固定学习率、clip5；四组优化器统一重新初始化，避免归档状态不全导致不公平。若原DA/DB检查点均可用则同样复制给四组，否则统一随机初始化并做50步冻结G/F的匹配判别器预热（新增Df在M1/M3同样预热；各组共享原判别器初始化和预热批次）；预热不计入500步G/F更新。记录实际情况。若G/F检查点缺失，先复现原1867步P2合法训练、匹配四组；不假装已有权重可用。DIFD新增参数只存在M1/M3。

阶段A：预计3套CNN教师与3套独立E_prime评估器；先运行h=3并验收，再按扩展门槛补其他折。
阶段B：固定h=3，完整十人×M0–M3=40次500步追加训练；生成留出遍谱，只做注册内机制诊断。
阶段C：阶段B通过后补另外两折80次追加训练，总120次；生成三遍交叉拟合谱，才运行正式C/T评分。原90套生成训练不需要全量重做（前提为归档权重完整）；实际运行成本仍需测量。

## 9. 注册内身份保持机制诊断及门槛

使用独立E_prime、同一折真实两遍同词模板（真实与生成频谱经过同一尺度/白化/单位化）。逐用户、逐词评估：
- 真实留出ACC x，原模型和M0–M3的F(a)直接生成、F(G(x))循环输出、同词异人Audio经同一个声明用户F生成的输出。
- 真配对生成相对真实本人模板的余弦，最近异人同词真实模板余弦，以及 margin=本人相似度−最大异人相似度。记录同人不同遍距离、异人距离、验证AUC/EER（若构造分数试次则明确正负样本定义）。
- 同词异人Audio固定无自环身份置换，保持词与遍号；通过同一个声明身份F及其训练尺度。个人F可能无论输入谁都输出声明用户身份，因此错身份输入必须同时报告对声明身份及对Audio实际供体身份的匹配，并报告正确/错误输入在同一F下的margin差。不能把生成器记住模型所有者当作输入身份保持证据。
- 真实/生成配对L1、双向cycle L1、频谱能量及动态、跨遍方差与最近异人距离，检查身份保持是否仅由平均化/生成模板记忆引起。
- 同时保留训练教师E空间的诊断，但独立E_prime为阶段门槛主证据。即使E_prime改善也不是完全独立受试者泛化。

阶段B预设继续条件（工程判据，不是已证实阈值）：M3在独立E_prime的正确Audio生成身份间隔上较M0有正向宏平均改善、至少6/10用户不退化，且平均最近异人相似度不升或身份间隔改善并伴随错误Audio可区分性不退化；M3的配对及循环L1相对M0各不恶化超过10%。同时完整报告M1/M2，不用C/T挑选候选。若仅E改善、独立E_prime不改善，或生成质量/错身份选择性明显退化，则停止扩展。若M1/M2中单模块更有价值，先完整记录本预设M3门槛是否通过，另立候选协议，不静默修改主方案。

阶段B只使用合法注册留出数据，机制门槛通过并不等价于认证成功。以上6/10与10%界限为将前述“明显改善、不明显恶化”操作化的新增预设。

## 10. 最终同词身份认证

严格沿用上一轮均值模板增强协议；不同时改变为Diffusion多模板评分。

所有方法共用原完整ACC192底分、相同真实频谱模板空间及同词背景。最终注册模板编码器使用上一轮全R训练冻结E_spec（720维统计→192，若缓存缺失则按归档协议合法重放），与训练教师CNN不同；该最终编码器可见全R，故不能作为第9节留出遍机制诊断的独立教师。不可将各折不同E_prime的向量直接拼接或平均。每折生成结果逆归一化到共同谱空间，统一用全R E_spec及同一真实R拟合白化（按上一轮50%收缩等实际配置核验），单位化后按人/词求均值：
    p_real = mean(z_real_i)
    p_gen = mean(z_gen_i)
    p_aug = normalize(0.75*p_real+0.25*p_gen)

B1仅normalize(p_real)。B2–B5各3条交叉拟合生成ACC，真实样本均为相同3条。背景始终为其他九人的真实同词模板，生成只影响声明身份模板。s_spec为声明余弦减去最大同词背景余弦；完整s=s_ACC192+0.25*s_spec。模板内权重0.25与谱分支融合0.25相互独立且都固定。B0仅s_ACC192。按相同后端另报告谱单分支，不能只挑完整融合结果。认证仅真实ACC，无CycleGAN、身份教师CNN或Audio。

| 组 | 最终认证方式 |
|---|---|
| B0 | 原完整ACC192 |
| B1 | ACC192+真实频谱模板 |
| B2 | ACC192+M0生成模板 |
| B3 | ACC192+M1生成模板 |
| B4 | ACC192+M2生成模板 |
| B5 | ACC192+M3生成模板 |

各人各方法C第4–5遍校准异人分数Q95(method=higher)后nextafter(+inf)，固定阈值到T第6–8遍，不逐词调阈值。每人合并40词本人及冒充试次计算EER、AUC、FAR、FRR、HTER=(FAR+FRR)/2；十人等权宏平均。FRR@FAR≤5%来自查询ROC，仅事后诊断，不能当作真实部署锁定阈值。逐用户及总计误接受/拒绝数、相对B0/B1/B2纠正及新增错误、训练成本与认证时延。用户级配对bootstrap10000次、精确符号翻转，B5−B1/B2/B3/B4主要比较按指标Holm校正，报告百分点差、95%CI及效果方向。词、遍、折不是独立受试者。

工程目标：原ACC192 EER5.05%、FAR5.47%、FRR6.33%、HTER5.90%；历史真实谱融合4.73%、5.31%、5.83%、5.57%。期望新模型EER≤4.40%、FAR≤5.30%、FRR≤5.30%、HTER≤5.30%。仅为工程目标，不是预期成绩或论文发表阈值。实际匹配基线优先。

最终继续条件：B5对B1/B2有认证净收益（EER及HTER降低，固定阈值FAR/FRR及同FAR诊断不明显恶化），且独立E_prime机制证据一致；对B3/B4用于判断双模块互补性。报告用户级一致性、效应量和不确定性，不将点估计的小幅改进描述为显著。未通过且实现无缺陷，不继续大规模网络/权重搜索。

## 11. 第二轮必要消融（仅第一轮有效后）

- 同容量普通特征判别器：匹配新增判别器参数、训练预算与输入维度，比较非身份训练特征（如冻结同结构随机编码）与身份训练特征，明确仍存在特征分布差异。
- 同容量纯ACC自编码重建+相同身份保持约束：验证Audio的独立价值。
- 同词异人Audio输入（首轮已做机制诊断，后续完整认证）及匹配错配训练对照：验证真实身份对应，避免F仅输出所有者模板。
- 去循环约束的匹配双向配对模型：检验CycleGAN循环必要性，不能将配对GAN改进直接归因于循环。
- 可选M4身份空间循环约束，必须独立于直接生成MIPP进行消融。
- 可选中间Audio谱量化/小扰动诊断信息隐藏风险，不混入首轮。

门槛通过才补seed43/44及独立新录制/跨会话同词测试，提前锁定全部配置。当前共享身份教师见过所有十人，不声称未见用户开放集；若要验证未见用户注册能力需另设严格身份留出共享教师及评估编码器。

## 12. 创新定位与交付

候选论文表述：提出基于深层身份特征保持的跨模态循环生成对抗网络，通过频谱级和身份特征级双重对抗机制及多层身份感知约束，尝试在声振转换中保留具身份判别力的振动特征，支持注册阶段声振协同建模、认证阶段仅ACC的同词认证。只有实验验证后才可将其表述为已实现的贡献。创新点二保持训练期声学辅助的共享跨内容身份编码，注册及查询均仅ACC。

建议代码目录 experiments/innovation1_ipd_cyclegan_20261208/，输出 outputs/vr261208_ipd_cyclegan/。
交付 protocol_public.json、frontend_audit_public.json、split_audit_public.json、teacher_audit_public.json、checkpoint_audit_public.json、gradient_audit_public.json、mechanism_results_public.json、authentication_results_public.json、verification_public.json、report.md。实现需记录模型/输入/归一化/缓存哈希、实际数据角色、梯度检查、配对/阈值重放；私有Audio、ACC、身份映射、嵌入、模板、权重及逐样本生物特征留本地，仅公开匿名汇总、代码、哈希。

复用代码：
- [原Mei三轴个人CycleGAN](../../experiments/acoustic_information_decomposition_20261203/run_all40_mei_identity_cycle.py)
- [40词协议](../../experiments/acoustic_information_decomposition_20261203/run_all40_registration_only.py)
- [历史身份判别训练](../../experiments/identity_kd/identity_discriminative_cycle.py)

本次方案落实前述DIFD/MIPP、M0–M3、3折独立身份教师、500步匹配继续训练与原注册模板后端。GroupNorm组数、判别器预热步数、单折顺序、机制门槛的具体数值属于新增可复现工程预设，并非已优化配置。未访问私有检查点、未实现新训练代码、未启动实验，不能声称模块有效。
