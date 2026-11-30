"""Render backend gains separately from Audio training contribution."""
import json
from run import OUT,ARMS,SEEDS
NAMES=dict(A0='纯ACC',A1='补充分支，无Audio',A2='词典监督',A3='正确Audio监督',A4='错时Audio监督')
def p(v):return f'{100*v:.2f}'

def main():
 r=json.loads((OUT/'results_public.json').read_text(encoding='utf-8'));v=json.loads((OUT/'verification_public.json').read_text(encoding='utf-8'))
 assert v['all15models_scores_and_thresholds_independently_replayed']
 raw={(x['arm'],x['family']):x for x in r['raw_cosine_summary']};new={(x['arm'],x['family']):x for x in r['summary']}
 lines=['# 闭集跨词认证：固定竞争身份间隔评分','',
  '完成42、43、44三种子，全部5组、15个既有模型，每人K12注册，913查询窗口。没有重训、修改或挑选模型，没有剔除用户或词；所有源权重、特征、注册模板和窗口保持不变。',
  '', '## 改了什么','',
  '原评分是查询ACC与目标注册模板的余弦相似度。新评分固定为：',
  '', '`score(q,u) = cosine(q,p_u) - max_{v != u} cosine(q,p_v)`','',
  '系数固定为1，不扫描参数。背景是其余9个已注册用户的ACC模板；评分不读取查询真实身份，不使用Audio。它消除同一查询对全部模板的共同分数偏移，并要求目标相对竞争身份更匹配。',
  '', '**适用条件：10位用户均已注册的闭集。推理必须保留全部注册模板。这不是开放集未知攻击者验证结果，也不是AS-Norm。**',
  '', '原来的Audio训练路径完全不变。本研究只检验评分后端；即使所有组都改善，也不能归因于Audio。新“补充分支独立身份监督”模型只在另外的开发研究中训练，本报告三种子结果没有使用那批单种子模型。',
  '', '## 参数如何确定','',
  '先在12训练词/4开发词、K4的单种子研究中只测试这一条固定评分规则。事先规定：纯ACC与正确Audio融合组的EER、HTER均至少下降0.1个百分点才扩展；开发条件通过后，另建本目录，在任何变换后的913查询评分之前锁定协议及全部150个新阈值。未用913窗口选择系数或用户。',
  '', '查询池曾被历史研究评估，因此这是固定规则的探索性三种子复核，不是新增盲测。阈值仍为本人校准Q10与全部冒充者校准Q95的均值；只是在新分数上重新校准。',
  '', '## 主要结果：英文短词/长词等权','',
  '先对每位用户计算，再对两类英文词等权及三个种子平均。错误率单位为百分数，AUC为0–1。',
  '', '| 方法 | 原EER | 新EER | 原HTER | 新HTER | 新FAR | 新FRR | 新AUC |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  a=raw[arm,'english_primary'];b=new[arm,'english_primary'];lines.append(f"| {arm} {NAMES[arm]} | {p(a['EER'])} | {p(b['EER'])} | {p(a['HTER'])} | {p(b['HTER'])} | {p(b['FAR'])} | {p(b['FRR'])} | {b['AUC']:.5f} |")
 lines+=['','## 合并全部913窗口','',
  '每用户内合并英文短词241、英文长词333、中文339的全部分数后计算指标，再作用户宏平均及种子平均；属于包含中文的补充描述，不替代英文主检验。',
  '', '| 方法 | 原EER | 新EER | 原HTER | 新HTER | 新FAR | 新FRR | 新AUC |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  a=raw[arm,'all_queries'];b=new[arm,'all_queries'];lines.append(f"| {arm} | {p(a['EER'])} | {p(b['EER'])} | {p(a['HTER'])} | {p(b['HTER'])} | {p(b['FAR'])} | {p(b['FRR'])} | {b['AUC']:.5f} |")
 lines+=['','## 评分收益的用户级配对统计','',
  '每用户先对两类英文及三个种子平均；10用户簇bootstrap10000次、精确符号置换1024种。每项指标对5个模型组做Holm5校正，EER为主指标，其余为次要描述。负差值表示新评分降低错误率。',
  '', '| 组 | 指标 | 新−原（百分点） | 95%CI（百分点） | Holm5 p | 改善种子/3 |','|---|---|---:|---|---:|---:|']
 for row in r['backend_comparisons']:
  if row['metric'] not in ['EER','HTER']:continue
  lo,hi=row['user_cluster_95CI'];n=sum(d<0 for d in row['per_seed_difference'].values());lines.append(f"| {row['arm']} | {row['metric']} | {100*row['difference']:+.3f} | [{100*lo:+.3f}, {100*hi:+.3f}] | {row['Holm5_within_metric_p']:.5f} | {n} |")
 lines+=['','## Audio是否出现额外收益','']
 a3=new['A3','english_primary']
 for control in ['A0','A1','A2','A4']:
  c=new[control,'english_primary'];lines.append(f"- 新评分下A3相对{control}：EER变化{100*(a3['EER']-c['EER']):+.2f}个百分点，HTER变化{100*(a3['HTER']-c['HTER']):+.2f}个百分点。")
 lines+=['','| Audio比较 | EER差（百分点） | 95%CI（百分点） | Holm4 p |','|---|---:|---|---:|']
 for row in r['Audio_comparisons']:
  if row['metric']!='EER':continue
  lo,hi=row['user_cluster_bootstrap_95CI'];lines.append(f"| {row['comparison']} | {100*row['mean_difference']:+.3f} | [{100*lo:+.3f}, {100*hi:+.3f}] | {row['Holm4_within_metric_p']:.5f} |")
 independent=all(a3['EER']<new[c,'english_primary']['EER'] and a3['HTER']<new[c,'english_primary']['HTER'] for c in ['A0','A1','A2','A4'])
 lines+=['',('Audio在新后端均值上同时超过四个对照，但仍应按上表统计及新采集确认独立贡献。' if independent else
  '评分后端收益与Audio训练贡献必须分开。正确Audio没有在EER、HTER上同时超过全部对照，因此不能把本轮后端改进表述为Audio蒸馏已经有效。'),
  '', '## 三种子及逐查询类别','', '| 方法 | seed | 英文EER（%） | 英文HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---:|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  for row in new[arm,'english_primary']['per_seed']:lines.append(f"| {arm} | {row['seed']} | {p(row['EER'])} | {p(row['HTER'])} | {p(row['FAR'])} | {p(row['FRR'])} | {row['AUC']:.5f} |")
 lines+=['','合并全部913查询的逐种子指标：','', '| 方法 | seed | EER（%） | HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---:|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  for seed in SEEDS:
   rr=[row for row in r['per_seed_all_query_user'] if row['arm']==arm and row['seed']==seed];m={k:sum(row[k] for row in rr)/len(rr) for k in ['EER','HTER','FAR','FRR','AUC']}
   lines.append(f"| {arm} | {seed} | {p(m['EER'])} | {p(m['HTER'])} | {p(m['FAR'])} | {p(m['FRR'])} | {m['AUC']:.5f} |")
 lines+=['','| 方法 | 类别 | EER（%） | HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---|---:|---:|---:|---:|---:|']
 for arm in ARMS:
  for family in ['english_short','english_long','chinese']:
   row=new[arm,family];lines.append(f"| {arm} | {family} | {p(row['EER'])} | {p(row['HTER'])} | {p(row['FAR'])} | {p(row['FRR'])} | {row['AUC']:.5f} |")
 lines+=['','## 匿名逐用户结果（英文、种子平均）','', '| 用户 | 方法 | EER（%） | HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---|---:|---:|---:|---:|---:|']
 for uid in range(1,11):
  for arm in ARMS:
   rr=[row for row in r['per_seed_user'] if row['user']==uid and row['arm']==arm and row['family']!='chinese'];m={k:sum(row[k] for row in rr)/len(rr) for k in ['EER','HTER','FAR','FRR','AUC']}
   lines.append(f"| U{uid:02} | {arm} | {p(m['EER'])} | {p(m['HTER'])} | {p(m['FAR'])} | {p(m['FRR'])} | {m['AUC']:.5f} |")
 lines+=['','完整450条逐种子×用户×类别和150条合并查询指标见results_public.json；2250条逐种子×用户×词指标按种子分为word_user_seed42/43/44_public.json。未上传逐样本分数或身份映射。',
  '', '## 验证','',
  f"变换的自身模板排除、平分、共同偏移抵消及模板置换测试通过。全部15模型重新提取ACC查询余弦分数，与原缓存最大误差{v['raw_cosine_reextraction_max_absolute_error']:.3g}；逐元素独立循环验证最大竞争模板变换，{v['metric_fields_checked']}个指标字段独立复算最大误差{v['independent_metric_max_absolute_error']:.3g}。随后再次重新提取全部模型校准与查询分数，独立直接循环复算阈值与分数，最大误差分别为{v['replay_threshold_max_absolute_error']:.3g}、{v['replay_score_max_absolute_error']:.3g}。", '',
  '原150个余弦阈值未被覆盖；新150个间隔阈值全部先于新查询评分锁定。原权重、注册模板和窗口逐项核验不变。',
  '', '## 实际意义与下一步','',
  '这条后端显式利用“目标是否比其余已注册身份更匹配”，因此比绝对余弦更能抵消查询整体相似度变化。实际是否有效由表中逐种子、逐用户结果和配对统计判断。', '',
  '若保持当前闭集产品假设，可优先保留这个无需重训的后端，并用新增录制检验。Audio独立收益仍按正确/错时/无Audio对照单独研究；不扩大已未通过开发门槛的分支独立训练，也不据本次913窗口再挑系数、用户或词。',
  '', '本方法需要所有已注册身份模板；若改做未知用户/攻击者开放集，必须另立背景身份及阈值协议，不能直接沿用这里的闭集结论。', '']
 (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8');print('CLOSEDSET_MARGIN_REPORT_WRITTEN',flush=True)

if __name__=='__main__':main()
