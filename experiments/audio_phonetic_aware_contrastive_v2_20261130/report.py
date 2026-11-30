"""Report actual v2 stopping stage, training-only selection diagnostics and available dev results."""
import json
from context import OUT,PRIVATE,PLAN,ARMS,sha,IdentityEncoder

def run():
 teacher=json.loads((OUT/'teacher_audit_public.json').read_text(encoding='utf-8'));candidate=json.loads((OUT/'candidate_audit_seed42_public.json').read_text(encoding='utf-8'))
 gate=json.loads((OUT/'candidate_gate_seed42_public.json').read_text(encoding='utf-8'));dev=json.loads((OUT/'development_42_results_public.json').read_text(encoding='utf-8'));verify=json.loads((OUT/'verification_public.json').read_text(encoding='utf-8'))
 assert verify['status']=='PASS';baseline=json.loads((OUT/'development_42_B0_training_public.json').read_text(encoding='utf-8'))
 (OUT/'candidate_audit_public.json').write_text(json.dumps(candidate,indent=2),encoding='utf-8');(OUT/'candidate_gate_public.json').write_text(json.dumps(gate,indent=2),encoding='utf-8')
 (OUT/'development_results_public.json').write_text(json.dumps(dev,indent=2),encoding='utf-8')
 training=dict(status='STOPPED_AT_CANDIDATE_GATE' if not gate['passed'] else 'DEVELOPMENT_COMPLETED',source_plan_commit=PLAN,
  trained_arms=dev['trained_arms'],not_trained=dev['untrained_arms'],B0_reference_training_steps=1000,
  B0_reference_training_elapsed_s=baseline['trace'][-1]['elapsed_s'],B0_reference_parameters=sum(p.numel() for p in IdentityEncoder(12).parameters()),
  B0_initial_sha256=baseline['initial_sha256'],B0_batch_sha256=baseline['batch_sha256'],B0_checkpoint_sha256=baseline['checkpoint_sha256'],
  B0_reference_cost_separate=True,auxiliary_training_steps=0 if not gate['passed'] else 4000,
  seeds43_44_run=False,formal16word_models_run=False,formal913queries_scored=False,query_Audio_reads=0)
 (OUT/'training_audit_public.json').write_text(json.dumps(training,indent=2),encoding='utf-8')
 lines=['# Audio发音引导难负采样 v2：实际执行报告','',
  f'执行方案：GitHub `{PLAN}`。本轮是v2“冻结B0统一ACC Top16，再二次Top8”；原版单Audio全候选排序不作为本轮结果。为保留旧版运行记录，本轮使用独立v2目录。',
  '', f"**执行状态：{'候选审计通过，完成开发阶段' if gate['passed'] else '候选审计未通过，按方案停止辅助训练'}。**",'',
  '已完成：12训练词621窗口的教师描述审计、单元测试、seed42 B0从头1000步训练、全部1000批共享候选审计、独立逐索引复核、可用模型的K4开发认证。没有使用原版B1–B4权重，没有访问913个正式查询分数。',
  '', '## 核心结果','',
  '第一阶段共享ACC Top16与第二阶段Top8均可构造；10名用户每人都有8000个有效anchor实例，全部80,000个anchor均有完整16/8候选。但冻结B0在这些训练对上已满足margin=0.2，B3选中640,000个负对实例中激活hinge的数量为0。这里是反复采样的训练实例数，不是独立受试者或独立录制数量。',
  '', '| 审计项目 | 实测 | 方案阈值/要求 |','|---|---:|---|',
  f"| B3与B2 Top8平均交集比例 | {100*candidate['top8_overlap']['B2-B3']:.2f}% | ≥95%停止 |",
  f"| B3与B4 Top8平均交集比例 | {100*candidate['top8_overlap']['B3-B4']:.2f}% | ≥95%停止 |",
  f"| B3冻结参考hinge激活比例 | {100*next(r for r in candidate['summary'] if r['arm']=='B3')['reference_hinge_active_fraction']:.2f}% | 0即停止 |",
  f"| 近乎全并列anchor比例 | {100*candidate['near_tied_fraction']:.5f}% | ≥99%（排序跨度≤1e−6）停止 |",
  f"| 不足16候选比例 | {100*candidate['incomplete_Top16_fraction']:.2f}% | 记录，不筛用户修复 |",
  f"| 不足8候选比例 | {100*candidate['incomplete_Top8_fraction']:.2f}% | 记录，不筛用户修复 |",'',
  '实际触发项：'+(', '.join(candidate['stop_reasons']) if candidate['stop_reasons'] else '无')+'。',
  '', '相对“最难”不等于仍违反身份间隔。B0已经用这些训练词和窗口拟合1000步，再用它回看同一训练集筛Top16，排名最前的样本也可能全部满足0.2间隔。本轮正是这种情况，因此按v2规则停止，不更改margin、Top16/8或筛掉用户来过关。',
  '', '这条停止结论针对候选机制在当前参考模型上的状态，不是B1–B4学生的认证实验结果。学生从随机初始化开始时的hinge可能非零；本轮未训练它们，不能用冻结参考的零hinge冒充“所有学生均无梯度”或认证无收益。',
  '', '## 共享候选与二次排序实际选择','', '| 选择阶段 | 负对实例 | 同词异人占比 | 参考ACC平均余弦 | 参考hinge激活率 |','|---|---:|---:|---:|---:|']
 for row in candidate['summary']:lines.append(f"| {row['arm']} | {row['count']} | {100*row['sameword_fraction']:.2f}% | {row['mean_reference_ACC_cosine']:.4f} | {100*row['reference_hinge_active_fraction']:.2f}% |")
 lines+=['','同词异人确实保留。词典和Audio二次排序都把约一半负对分配给同词异人，而参考ACC排序约为四分之一。所有组第一阶段索引完全相同，第二阶段数量与权重相同；差异来自排序信息。以上均为训练选择诊断，不是身份认证增益。',
  '', '## Audio是否提供词典之外的变化','',
  f"按66个训练词对平均后的Audio/词典关系Spearman为{teacher['wordpair_Audio_dictionary_Spearman']:.4f}，说明描述主要跟随词汇发音组成。保持同一用户、同一词，仅置换重复录制的Audio描述后，B3 Top8平均保留{100*candidate['intra_sameuser_sameword_permutation_Top8_overlap']:.2f}%。",'',
  '固定anchor身份/词与候选身份/词后的重复录制排名诊断如下。相关性按用户汇总，不能把多个词对当成独立受试者；也不能用高重复性证明身份可迁移。现有记录不能区分真实发音细节与同次录制/自动CTC伪标签结构带来的变化。',
  '', '| 用户 | 固定身份/词组数 | 可比较排名组数 | 组内Audio余弦标准差均值 | 两次anchor排名相关中位数 |','|---|---:|---:|---:|---:|']
 for row in candidate['within_fixed_identity_word_repeatability']:
  a=row['mean_within_group_cosine_std'];b=row['median_two_anchor_repeat_rank_correlation'];lines.append(f"| U{row['user']:02} | {row['compared_fixed_identity_word_groups']} | {row['rank_comparable_groups']} | {a:.5f} | {b:.5f} |")
 lines+=['','## 已完成的B0开发认证','',
  '仅12训练词训练、4开发词197窗口；4折中1词查询、1词校准、另2词各2条注册（K4），全部10用户和9个冒充身份保留。原余弦和竞争评分分别先锁定阈值，再查询。以下不是正式K12/913窗口结果。',
  '', '| 模型 | 后端 | EER（%） | HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---|---:|---:|---:|---:|---:|']
 for row in dev['summary']:lines.append(f"| {row['arm']} | {row['backend']} | {100*row['EER']:.2f} | {100*row['HTER']:.2f} | {100*row['FAR']:.2f} | {100*row['FRR']:.2f} | {row['AUC']:.5f} |")
 if not gate['passed']:lines+=['','B1、B2、B3、B4：未训练，EER/HTER/FAR/FRR/AUC未产生；43/44种子及16词正式阶段未进入。不能填写旧版结果替代新版。']
 lines+=['','## 匿名逐用户结果与候选覆盖','', '| 用户 | 有效anchor实例 | B3负对实例 | 激活hinge实例 | B0竞争EER（%） | B0竞争HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
 for uid in range(1,11):
  rr=[r for r in dev['per_fold_word_user'] if r['user']==uid and r['arm']=='B0' and r['backend']=='margin'];m={k:sum(r[k] for r in rr)/len(rr) for k in ['EER','HTER','FAR','FRR','AUC']};c=next(r for r in candidate['per_user_anchors'] if r['user']==uid)
  lines.append(f"| U{uid:02} | {c['valid_anchors']} | {c['B3_selected']} | {c['B3_active_hinge']} | {100*m['EER']:.2f} | {100*m['HTER']:.2f} | {100*m['FAR']:.2f} | {100*m['FRR']:.2f} | {m['AUC']:.5f} |")
 lines+=['','逐用户/词的有效窗口与选择分布见teacher_audit_public.json、candidate_audit_public.json；逐用户/词/后端认证见development_results_public.json。未筛用户、词或查询。',
  '', '## 独立复核与隐私','',
  f"独立NumPy字典序排序重新核对全部{verify['anchors_independently_checked']}个anchor的共享Top16和{verify['selected_negative_instances_checked']}个二次负对索引，与Torch结果逐项一致，重新复现B3激活hinge计数为{verify['B3_active_hinge_independent_count']}。B0初始化、batch、正样本及并列顺序哈希核验通过；开发分数/阈值重新提取复算最大误差分别为{verify['score_replay_max_error']:.3g}/{verify['threshold_replay_max_error']:.3g}，{verify['developer_metric_fields_independently_checked']}个指标字段独立复算最大误差{verify['developer_metric_max_error']:.3g}。", '',
  '教师为冻结facebook/wav2vec2-lv-60-espeak-cv-ft，实际revision、词表、权重和缓存SHA256均记录在teacher_audit_public.json。仅解码12训练词621行后验；16词容器中另外197行不构建后验数组。开发、注册、校准及查询Audio均未用于本轮训练。',
  '', '只上传代码、方法、匿名聚合和哈希；不上传姓名、信号、后验、embedding、私有选择索引、模型权重、阈值数值或逐样本分数。创新点一与既有正式模型/结果未修改。',
  '', '## 下一步应改哪里','',
  '下一版最值得预注册的是训练词交叉拟合参考：用其他训练词训练参考，在参考未参与拟合的训练词上统一构造候选，先检验是否仍有激活身份间隔的难对。这样针对“参考已记住训练样本”的问题，而不是继续增加Audio权重。不同参考空间不要直接混比余弦，应在同一个留出词任务内用同一参考产生共同候选。',
  '', '本轮严格停在v2规定的位置；没有擅自替换参考、增大margin或重评913查询来修复门槛。', '']
 (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8');print('V2_REPORT_WRITTEN',gate['passed'],flush=True)

if __name__=='__main__':run()
