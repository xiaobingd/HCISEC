"""Generate Chinese report from actual bounded developer optimization results."""
import json
from study import OUT,ARMS
NAMES=dict(BASE='纯ACC主干',F0='融合身份监督，无Audio',F1='融合身份监督，正确Audio',F2='融合身份监督，错时Audio',
 S0='分支独立身份监督，无Audio',S1='分支独立身份监督，正确Audio',S2='分支独立身份监督，错时Audio')

def run():
 result=json.loads((OUT/'development_42_results_public.json').read_text(encoding='utf-8'));verification=json.loads((OUT/'development_42_verification_public.json').read_text(encoding='utf-8'))
 assert verification['status']=='PASS'
 audit=json.loads((OUT/'training_gradient_audit_public.json').read_text(encoding='utf-8'));gate=result['continuation_gate']['passed']
 lines=['# Audio补充分支独立身份监督：优化探索','',
  '本轮在独立新目录执行；未修改创新点一、历史模型或此前三种子913窗口报告。正式913查询分数未被本研究读取或重新评估。',
  '', '## 先定位问题','',
  '对上一轮已完成的三个种子、每种子8个训练词episodic批次审计发现：融合表示已满足身份间隔，但64维补充分支单独用于身份验证时仍大量违反间隔。因此，融合身份损失不一定要求补充分支自身学会区分身份；这是本轮需要检验的训练目标问题。该审计使用训练词，不是查询集。',
  '', '| 原正确Audio种子 | 融合间隔违规率（%） | 分支单独间隔违规率（%） | 融合身份梯度范数 | 分支身份梯度范数 | 加权Audio/融合身份梯度比 |',
  '|---|---:|---:|---:|---:|---:|']
 for r in audit['rows']:
  if r['arm']=='A3':
   m=r['mean'];lines.append(f"| {r['seed']} | {100*m['fused_hinge_violation_fraction']:.2f} | {100*m['standalone_hinge_violation_fraction']:.2f} | {m['fused_identity_gradient']:.4f} | {m['standalone_identity_gradient']:.4f} | {m['weighted_Audio_to_fused_identity_gradient_ratio']:.2f} |")
 lines+=['','梯度比在不同种子上有差异，不能概括为所有种子Audio梯度都占优；共同现象是融合hinge已满足，而分支自身尚未满足。审计是训练后诊断，不能单独证明因果。',
  '', '## 本轮只改什么','',
  '保持同一个冻结192维ACC主干、同一个64维补充分支、同一Audio教师目标、学习率和训练预算。F系列把身份CE、跨词SupCon及原型hinge作用于融合256维；S系列将同样形式的身份目标作用于64维补充分支，迫使它自己完成身份任务。推理仍用L2([z_base;0.5*z_art])，不增加Audio输入或推理网络。',
  '', '所有组都实例化256维和64维临时身份分类头，保证初始化和推理结构匹配；F组使用前者、S组使用后者。分类头不部署。新主干仅在12训练词上从头训练1000步，避免用弱200步主干掩盖强主干下的目标问题。六个补充分支各500+1000步，完全匹配初始化与批次。',
  '', '五类Audio发音方式监督、置信度、类别平衡、中心EMA0.95及训练词等用户权重重估均沿用；仅训练数据更新中心。辅助损失权重前500步1、后1000步0.1，未扫描lambda或融合权重。',
  '', '## 开发集实际结果','',
  'seed42、12训练词、4留出开发词197窗口。4折循环：1词查询、1词校准、另2词每词2条注册，即K4。所有用户及9个攻击身份保留。EER、HTER、FAR、FRR为百分数；AUC为0–1。该协议用于开发筛选，不能直接与正式K12/913窗口的数值比较。',
  '', '| 方法 | EER↓ | HTER↓ | FAR↓ | FRR↓ | AUC↑ |','|---|---:|---:|---:|---:|---:|']
 for r in result['summary']:lines.append(f"| {r['arm']} {NAMES[r['arm']]} | {100*r['EER']:.2f} | {100*r['HTER']:.2f} | {100*r['FAR']:.2f} | {100*r['FRR']:.2f} | {r['AUC']:.5f} |")
 rows={r['arm']:r for r in result['summary']};s=rows['S1']
 lines+=['','## 改进是否成立','']
 for control in ['BASE','F1','S0','S2']:
  c=rows[control];lines.append(f"- S1相对{control}：EER变化{100*(s['EER']-c['EER']):+.2f}个百分点，HTER变化{100*(s['HTER']-c['HTER']):+.2f}个百分点。负值表示降低。")
 lines+=['','预先通过标准：S1的EER和HTER均须至少降低0.1个百分点，且同时超过BASE、F1、S0、S2。满足才进入43/44种子确认，不用913查询挑方案。',
  '', f"**本轮开发筛选：{'通过' if gate else '未通过'}。**",'']
 if not gate:lines+=['按事先锁定的停止规则，本候选不进入额外种子或正式913窗口重评。不把训练集身份间隔改善或单项EER下降当成Audio独立增益。']
 else:lines+=['通过开发筛选仅表示可以继续种子确认，不等于正式增益；确认进度和结果另行记录。']
 lines+=['','## 改动是否真正改变了训练','', '| 方法 | 训练融合间隔违规率（%） | 训练分支单独间隔违规率（%） |','|---|---:|---:|']
 for r in verification['training_only_identity_diagnostic']:
  m=r['mean'];lines.append(f"| {r['arm']} | {100*m['fused_hinge_violation_fraction']:.2f} | {100*m['standalone_hinge_violation_fraction']:.2f} |")
 lines+=['','这些是训练词诊断，不是泛化指标；即便分支训练间隔改善，也必须以留出词的EER/HTER判断。',
  '', '## 用户级配对统计','',
  '每用户对4个词折平均，10个用户作为簇，10000次用户bootstrap、1024种精确符号置换。四个比较分别做各指标内Holm4校正。开发阶段单种子与历史开发词复用，因此统计仅作探索性描述。',
  '', '| 比较 | EER差（百分点） | 95%CI（百分点） | Holm4 p |','|---|---:|---|---:|']
 for r in result['comparisons']:
  if r['metric']=='EER':
   lo,hi=r['user_cluster_95CI'];lines.append(f"| {r['comparison']} | {100*r['difference']:+.3f} | [{100*lo:+.3f}, {100*hi:+.3f}] | {r['Holm4_within_metric_p']:.5f} |")
 lines+=['','## 匿名逐用户结果','', '| 用户 | 方法 | EER（%） | HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---|---:|---:|---:|---:|---:|']
 for uid in range(1,11):
  for arm in ['BASE']+ARMS:
   rr=[r for r in result['per_fold_word_user'] if r['user']==uid and r['arm']==arm];m={k:sum(r[k] for r in rr)/len(rr) for k in ['EER','HTER','FAR','FRR','AUC']}
   lines.append(f"| U{uid:02} | {arm} | {100*m['EER']:.2f} | {100*m['HTER']:.2f} | {100*m['FAR']:.2f} | {100*m['FRR']:.2f} | {m['AUC']:.5f} |")
 lines+=['','完整逐词、逐用户指标及分支单独认证诊断见 development_42_results_public.json；所有身份均匿名，未筛选有利用户。',
  '', '## 验证和复现','',
  f"合成梯度测试通过；实际模型初始化、批次相同、主干冻结校验通过。全部7模型的开发注册/校准/查询分数和阈值重新提取复算；{verification['independent_metric_fields_checked']}个指标字段独立复算，最大误差{verification['independent_metric_max_absolute_error']:.3g}。", '',
  '代码依赖仓库内audio_articulation_cross_content_20261128与audio_phonetic_cross_content_20261127；私有源缓存不上传。先运行audit_gradient.py，再test_objective.py、train_candidate.py、evaluate_development.py、verify_development.py、report.py。若缺少私有缓存，则不能复现实验数值。',
  '', '公开文件只包含代码、方法、匿名聚合与哈希，不包含信号、Audio/ACC缓存、embedding、身份映射、中心数值、模型权重、具体阈值或逐样本分数。初始化指纹为模型与额外临时64维分类头两个SHA256的拼接，故长度128，不是单个SHA256。',
  '', '## 下一步','',
  ('优先完成独立种子确认；在此之前不重评913窗口、不扩大模型。' if gate else
   '不继续放大发音辅助权重。下一轮应把“分支自身能否跨词泛化”与“Audio额外贡献”分开；若继续，应另锁新开发协议检验监督时机或训练词覆盖，保持正确/错时/无Audio对照，不能使用原913窗口选择。'), '']
 cohort=OUT/'cohort_score_results_public.json'
 if cohort.exists():
  cr=json.loads(cohort.read_text(encoding='utf-8'));lines+=['## 另一个有界评分对照','',
   '在原分支训练门槛失败后，另锁固定系数1的闭集竞争身份间隔：目标余弦减去其余9个已注册模板的最高余弦。该变换不读取查询真实身份，不使用查询Audio；所有7模型一致处理、重新在校准词锁阈值。不是AS-Norm，不是开放集结论，也没有改变原S1训练停止规则。',
   '', '| 方法 | 间隔EER（%） | 间隔HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---:|---:|---:|---:|---:|']
  for row in cr['summary']:lines.append(f"| {row['arm']} | {100*row['EER']:.2f} | {100*row['HTER']:.2f} | {100*row['FAR']:.2f} | {100*row['FRR']:.2f} | {row['AUC']:.5f} |")
  lines+=['','这一后端对纯ACC与原正确Audio融合组均同时降低EER和HTER，满足在读取新评分结果前预先锁定的扩展门槛；因此另开独立的冻结模型三种子正式后端研究，见 [闭集竞争评分报告](../vr261130_audio_closedset_margin/report.md)。该研究复用原16词的15个模型，不使用本轮只做过单种子的S1新权重。',
   '', '开发期新身份损失的局部改善，与独立后端三种子复核的改善，必须分开叙述。','']
 (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8');print('REPORT_WRITTEN',gate,flush=True)

if __name__=='__main__':run()
