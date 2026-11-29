"""Render actual verified formal results; no fabricated or selected metrics."""
import json
from formal_train import OUT,SEEDS,ARMS

NAMES=dict(A0='冻结纯ACC192',A1='无Audio的相同补充分支',A2='词典固定时间监督',A3='正确Audio监督',A4='时间置换Audio监督')
def pct(x):return f'{100*x:.2f}'
def main():
 r=json.loads((OUT/'formal_results_public.json').read_text(encoding='utf-8'))
 v=json.loads((OUT/'formal_verification_public.json').read_text(encoding='utf-8'));assert v['status']=='PASS'
 summary={(x['arm'],x['family']):x for x in r['summary']}
 text=['# 发音条件残差身份分支：正式三种子闭集跨词实验','',
  '状态：完成。42、43、44三个随机种子，12个新补充分支模型与3个冻结纯ACC主干，共15项评估；每人12条注册，913个查询窗口，全部10位用户和9个冒充者身份均保留。',
  '', '这里“正式”指本轮配置预先锁定后的完整评估。查询词曾被历史实验使用，本轮仍属于探索性复核，不是新增盲测，也不是未见身份开放集。',
  '', '## 主要结果：英文跨词认证','',
  '英文短词与长词各占一半权重，先逐用户宏平均，再对三个种子平均；EER、HTER、FAR和FRR以百分数表示，AUC为0–1。', '',
  '| 方法 | EER↓ | HTER↓ | FAR↓ | FRR↓ | AUC↑ |','|---|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  row=summary[arm,'english_primary'];text.append(f"| {arm} {NAMES[arm]} | {pct(row['EER'])} | {pct(row['HTER'])} | {pct(row['FAR'])} | {pct(row['FRR'])} | {row['AUC']:.5f} |")
 a3=summary['A3','english_primary']
 text+=['','## 结果判断','']
 for control in ['A0','A1','A2','A4']:
  b=summary[control,'english_primary'];de=100*(a3['EER']-b['EER']);dh=100*(a3['HTER']-b['HTER'])
  text.append(f"- A3相对{control}：EER变化 {de:+.2f} 个百分点，HTER变化 {dh:+.2f} 个百分点。负值表示错误率下降。")
 independent=all(a3['EER']<summary[c,'english_primary']['EER'] and a3['HTER']<summary[c,'english_primary']['HTER'] for c in ['A0','A1','A2','A4'])
 text+=['',('正确Audio在本轮均值上同时优于四个对照的EER和HTER，具备继续验证的价值；统计稳定性见下表。' if independent else
  '正确Audio未同时超过全部匹配对照的EER与HTER，因此本轮尚未建立独立、稳定的Audio认证增益。需要区分补充分支本身的效果与Audio监督的额外作用。'),
  '', '开发阶段主干只训练12词、200步；本轮主干训练16词、1000步，注册和查询协议也不同，因此不能把开发集9.03%等数字与本轮主指标直接相减作为方法收益。方法收益只比较本轮完全匹配的五组。没有按表现剔除用户、词或种子。',
  '', '## 三种子逐项结果（英文主指标）','', '| 方法 | seed | EER（%） | HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---:|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  for row in summary[arm,'english_primary']['per_seed']:
   text.append(f"| {arm} | {row['seed']} | {pct(row['EER'])} | {pct(row['HTER'])} | {pct(row['FAR'])} | {pct(row['FRR'])} | {row['AUC']:.5f} |")
 text+=['','## 按查询类别汇总','', '| 方法 | 类别 | EER（%） | HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  for family in ['english_short','english_long','chinese']:
   row=summary[arm,family];text.append(f"| {arm} | {family} | {pct(row['EER'])} | {pct(row['HTER'])} | {pct(row['FAR'])} | {pct(row['FRR'])} | {row['AUC']:.5f} |")
 text+=['','## 全部913窗口的合并描述结果','',
  '每个目标用户内合并全部913查询评分，计算指标后再按用户和种子平均。此项包含中文，属于补充描述；不能替代预先确定的英文等类别主检验。',
  '', '| 方法 | EER（%） | HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  row=summary[arm,'all_queries'];text.append(f"| {arm} | {pct(row['EER'])} | {pct(row['HTER'])} | {pct(row['FAR'])} | {pct(row['FRR'])} | {row['AUC']:.5f} |")
 text+=['','## 用户级配对统计','',
  '每位用户先对英文两类及三个种子平均，再计算A3−对照的配对差异。10位用户是独立统计单位；10000次用户簇bootstrap、1024种精确符号置换，四项EER主比较做Holm校正。其他指标的配对统计在JSON中完整报告，其各指标内Holm4结果作为次要描述，不把它们冒充新增主检验。',
  '', '| 比较 | EER差（百分点） | 用户簇95%CI（百分点） | 精确p | Holm4 p | 改善用户/10 | 改善种子/3 |','|---|---:|---|---:|---:|---:|---:|']
 for row in r['comparisons']:
  if row['metric']!='EER':continue
  lo,hi=row['user_cluster_bootstrap_95CI'];text.append(f"| {row['comparison']} | {100*row['mean_difference']:+.3f} | [{100*lo:+.3f}, {100*hi:+.3f}] | {row['exact_user_signflip_p']:.5f} | {row['Holm4_within_metric_p']:.5f} | {row['users_improved']} | {row['seeds_improved']} |")
 text+=['','## 匿名逐用户结果（英文主指标，三个种子平均）','', '| 用户 | 方法 | EER（%） | HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---|---:|---:|---:|---:|---:|']
 for user in range(1,11):
  for arm in ARMS:
   rows=[x for x in r['per_seed_user'] if x['user']==user and x['arm']==arm and x['family']!='chinese']
   mean={k:sum(x[k] for x in rows)/len(rows) for k in ['EER','HTER','FAR','FRR','AUC']}
   text.append(f"| U{user:02} | {arm} | {pct(mean['EER'])} | {pct(mean['HTER'])} | {pct(mean['FAR'])} | {pct(mean['FRR'])} | {mean['AUC']:.5f} |")
 text+=['','完整的450条逐种子×用户×查询类别记录、2250条逐种子×用户×词记录、24项各指标配对比较及逐用户差值，见 [formal_results_public.json](formal_results_public.json)。这些均为聚合指标，不是逐样本分数。',
  '', '## 固定实验方法','',
  '- 数据：全部16个训练词、818个训练窗口；注册4词、每词3条，共每人12条；独立校准5词、233窗口；查询英文短词241、英文长词333、中文339，共913窗口。所有角色词互不重叠。词ID与完整参数见 formal_protocol_public.json。',
  '- 输入：原始硬件三轴ACC，3秒不重叠固定窗口，无查询Audio定位；100ms STFT、20ms步长、10–490Hz，147×146通道时频谱；仅训练词全局逐通道标准化。',
  '- 主干：每个种子复用对应的纯ACC192维1000步检查点，冻结参数及归一化统计，不额外训练A0。补充分支轻量CNN64维，五类发音概率软路由、训练集类别中心残差与支持度门控。L2([z_base;0.5*z_art])构成256维。A1–A4容量相同、每个种子初始参数与批次完全相同。',
  '- 训练：前500步身份CE(scale16)+0.1跨词SupCon；后1000步跨词原型最难冒充者hinge(margin0.2)+0.1跨词SupCon。辅助发音CE权重依次1、0.1；A1无辅助损失。AdamW学习率0.0003、weight_decay0.01、clip1；无新增数据增强。原主干1000步与补充分支1500步均固定末步，不早停。',
  '- 教师：允许16词的既有冻结wav2vec2 CTC缓存；去blank后的有效概率按完整IPA token映射为五类发音方式；跨类别复合token排除；按非blank质量、条件最大置信度与可映射质量加权。类别平衡只用16个训练词统计。A2为固定0.5–2.5秒词典时间先验；A4对有效位置的目标和权重联合置换，保留各类边际。',
  '- 类别中心：EMA0.95且不回传梯度；最终用全部训练词按用户等权重新估计，注册、校准及查询不更新中心。身份损失可以通过ACC自预测路由回传，不使用教师路由代替学生推理。',
  '- 认证：ACC-only注册原型和查询余弦评分；所有15模型×10用户的150个阈值先在校准集锁定，再开始查询评分。阈值=(本人校准Q10+全部9个冒充者校准Q95)/2。EER由查询分数单独计算，HTER/FAR/FRR使用锁定阈值。',
  '- 推理：不需要Audio、词标签、身份分类头、音素训练头或词内容头；补充分支自身的路由器保留。当前K12不能构造等注册量的独立同词对照，不复用查询、不临时降低K。',
  '', '## 复核与实际限制','',
  f"独立复算检查{v['metric_fields_checked']}个指标字段，最大误差{v['independent_metric_max_absolute_error']:.3g}；全部15模型重新提取注册、校准、查询特征，复算分数和阈值通过。冻结A0与历史纯ACC结果的最大指标误差{v['original_A0_metric_max_absolute_error']:.3g}。全部主干参数逐张量保持不变，相同种子的补充分支初始参数和训练批次哈希一致。", '',
  '本实验验证的是自动教师伪标签，不是人工音素识别真值；之前的时间换算修正不等于已完成逐帧物理同步标定。该限制对正确时间监督与置换对照的解释仍然重要。当前不把音素伪标签召回或路由可训练性直接解释为身份增益。',
  '', '不上传私有信号、Audio/ACC缓存、embedding、身份映射、权重、类别中心数值、音素边界、具体阈值或逐样本分数。全部公开文件为方法代码、哈希和匿名聚合。',
  '', '## 下一步判断','',
  ('保持本轮配置，优先用新录制盲测确认正确Audio相对匹配无Audio及时间置换对照的收益，之后再考虑扩大研究。' if independent else
   '不依据这913个查询窗口继续调权重、筛用户或筛词。先依据本轮逐用户结果和路由/融合诊断定位无Audio分支、时间先验与真实Audio的差别；若继续研究，须在新的开发划分预先选择改动，并以新增录制确认，而不是把当前查询池继续当作调参集。'), '']
 diagnostic=OUT/'formal_training_teacher_diagnostic_public.json'
 if diagnostic.exists():
  teacher=json.loads(diagnostic.read_text(encoding='utf-8'));position=text.index('## 复核与实际限制')
  extra=['## 路由是否学到教师信息','',
   '以下仅为训练词上的自动教师加权宏召回，属于拟合诊断，不是人工音素准确率，也不是留出词识别性能。',
   '', '| A3 seed | 五类教师加权宏召回（%） | 最大预测类别占比（%） |','|---|---:|---:|']
  for row in teacher['rows']:
   if row['arm']=='A3':extra.append(f"| {row['seed']} | {pct(row['soft_teacher_macro_recall'])} | {pct(row['maximum_class_share'])} |")
  extra+=['','训练词上能够拟合部分教师发音分类信息，且未塌缩为单一类别，但这并未自动转化为本轮跨词身份认证的稳定收益。全部查询路由及身份分数组成的匿名聚合见 formal_routing_fusion_diagnostic_public.json；该诊断未用于选择模型或权重。','']
  text[position:position]=extra
 (OUT/'formal_report.md').write_text('\n'.join(text),encoding='utf-8')
 print('FORMAL_REPORT_WRITTEN',flush=True)

if __name__=='__main__':main()
