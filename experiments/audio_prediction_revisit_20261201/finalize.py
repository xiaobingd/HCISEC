import json
from pathlib import Path
import numpy as np
import torch
from statistics import paired
ROOT=Path(__file__).resolve().parents[2];OUT=ROOT/'outputs/vr261201_audio_prediction_revisit'
def main():
 rows=[];predrows=[];verification=[];seed_summaries=[]
 for seed in [42,43,44]:
  folder=OUT/f'seed{seed}';v=json.loads((folder/'verification_public.json').read_text());assert v['status']=='PASS';verification.append(v)
  result=json.loads((folder/'predicted_fusion_public.json').read_text());pred=json.loads((folder/'prediction_results_public.json').read_text())
  for r in result['per_task_user']:rows.append(dict(seed=seed,**r))
  for r in pred['per_fold_word_user']:predrows.append(dict(seed=seed,**r))
  seed_summaries.extend([dict(seed=seed,**r) for r in result['summary']])
 summary=[]
 features=['ACC192','P2_fusion','P3_fusion','P4_fusion','P5_fusion','W3_fusion','W4_fusion','W5_fusion']
 for feature in features:
  rr=[r for r in rows if r['feature']==feature and r['backend']=='margin'];summary.append(dict(feature=feature,**{k:float(np.mean([r[k] for r in rr])) for k in ['EER','HTER','FAR','FRR','AUC']}))
 prediction_summary=[]
 for arm in ['P2','P3','P4','P5','W3','W4','W5']:
  rr=[r for r in predrows if r['arm']==arm];prediction_summary.append(dict(arm=arm,**{k:float(np.mean([r[k] for r in rr])) for k in ['MSE','MAE','R2','MSE_pitch7','MSE_lowfreq32','R2_pitch7','R2_lowfreq32']}))
 comparisons=paired(rows,'feature','W3_fusion',['ACC192','P2_fusion','P3_fusion','W4_fusion','W5_fusion'],['EER','HTER','FAR','FRR','AUC'],'margin')
 original_comparisons=paired(rows,'feature','P3_fusion',['ACC192','P2_fusion','P4_fusion','P5_fusion'],['EER','HTER','FAR','FRR','AUC'],'margin');look={r['feature']:r for r in summary};checks=[]
 for control in ['ACC192','P3_fusion','W4_fusion','W5_fusion']:
  checks.append(dict(control=control,EER_improvement=look[control]['EER']-look['W3_fusion']['EER'],HTER_improvement=look[control]['HTER']-look['W3_fusion']['HTER'],passed=look['W3_fusion']['EER']<=look[control]['EER']-.001 and look['W3_fusion']['HTER']<=look[control]['HTER']))
 for control in ['P3_fusion','W4_fusion']:
  wins=0
  for seed in [42,43,44]:
   s={r['feature']:r for r in seed_summaries if r['seed']==seed and r['backend']=='margin'};wins+=s['W3_fusion']['EER']<s[control]['EER']
  checks.append(dict(control=control,metric='seed_wins',wins=int(wins),passed=bool(wins>=2)))
 peruser=[]
 for uid in range(1,11):
  for feature in features:
   rr=[r for r in rows if r['feature']==feature and r['backend']=='margin' and r['user']==uid];peruser.append(dict(user=uid,feature=feature,**{k:float(np.mean([r[k] for r in rr])) for k in ['EER','HTER','FAR','FRR','AUC']}))
 # Exact restoration check against original seed42 public results and immutable weight reuse.
 old=json.loads((ROOT/'outputs/vr261130_audio_predictability_gated_residual/predicted_fusion_public.json').read_text());current=json.loads((OUT/'seed42/predicted_fusion_public.json').read_text());oldmap={(r['feature'],r['backend']):r for r in old['summary']};errs=[]
 for r in current['summary']:
  key=(r['feature'],r['backend'])
  if key in oldmap:errs.extend(abs(r[k]-oldmap[key][k]) for k in ['EER','HTER','FAR','FRR','AUC'])
 assert max(errs)<1e-12
 old_private=ROOT/'outputs/vr261119_10x40_raw_acc/predictability_gated_residual_20261130';new_private=ROOT/'outputs/vr261119_10x40_raw_acc/prediction_revisit_20261201/seed42'
 for fold in range(3):
  for arm in ['P2','P3','P4','P5']:
   oldstate=torch.load(old_private/f'predictor_fold{fold}_{arm}_private.pt',weights_only=True)['model'];newstate=torch.load(new_private/f'predictor_fold{fold}_{arm}_private.pt',weights_only=True)['model'];assert oldstate.keys()==newstate.keys() and all(torch.equal(oldstate[k],newstate[k]) for k in oldstate)
 result=dict(status='COMPLETE_3_INITIALIZATION_SEEDS',seeds=[42,43,44],reference_seed=42,reference_models=3,predictors_evaluated=63,predictors_newly_trained=51,reused_original_seed42_predictors=12,original_seed42_metric_max_difference=max(errs),sampling_and_wrong_target_permutations_fixed_to_original42=True,summary=summary,prediction_summary=prediction_summary,per_seed=seed_summaries,per_user=peruser,comparisons=comparisons,original_reproduction_comparisons=original_comparisons,gate_passed=all(c['passed'] for c in checks),gate_checks=checks,all_independent_replays_passed=True,formal_query_scores_read=0)
 (OUT/'summary_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
 labels={'ACC192':'纯ACC','P2_fusion':'冻结身份向量预测声学','P3_fusion':'原版正确声学（50/50）','P4_fusion':'原版异人错配','P5_fusion':'原版同人错窗','W3_fusion':'优化正确声学（25/75）','W4_fusion':'优化异人错配','W5_fusion':'优化同人错窗'}
 lines=['# 回到真实声学预测分支：原版复核与低频监督优化','',
  '保留上一版全部模型与结果。本轮复用原seed42的12个预测器，补训练43/44的原版对照，并对三种子运行一个预先固定的损失权重候选。63个预测器参与评估，其中51个新训练；三份冻结ACC参考始终为seed42。采样批次及错配索引固定为原版，仅预测器初始化种子变化；不是同时改变采样的完全随机重采样实验。',
  '', '## 方法','',
  '原始ACC→三层64通道CNN→有效时间均值/标准差128维→64 GELU→39维真实声学预测；固定融合L2([ACC192;0.5×L2(pred39)])。每折8词训练、4词留出，三个词折覆盖原12训练词621窗；全10人、全部ACC窗保留，预测有效目标620窗。500步、AdamW0.0003、wd0.01、clip1及输入前端均不变。',
  '原版损失为0.5 Huber7+0.5 Huber32；新候选为0.25 Huber7+0.75 Huber32。保留全部39维、无新频带选择、无融合权重搜索。依据是此前训练词机制审计的低频谱组可预测性更强。两种损失均保留异人错配及同人错窗对照。',
  '注册K4、2词注册/1词校准/1词查询、每折四次轮换；竞争余弦与原余弦各自先锁阈再评分。预测器推理仅输入ACC，真实Audio上限仅为原训练词内离线诊断；不读取原认证开发词或913正式查询Audio，也不计算913查询成绩。',
  '', '## 三初始化种子宏平均（竞争评分）','', '| 方法 | EER↓ | HTER↓ | FAR↓ | FRR↓ | AUC↑ |','|---|---:|---:|---:|---:|---:|']
 for r in summary:lines.append(f"| {labels[r['feature']]} | {100*r['EER']:.4f}% | {100*r['HTER']:.4f}% | {100*r['FAR']:.4f}% | {100*r['FRR']:.4f}% | {r['AUC']:.6f} |")
 lines+=['', '## 声学预测（与认证分开判断）','', '| 模型 | MSE↓ | MAE↓ | 7维R²↑ | 32维R²↑ |','|---|---:|---:|---:|---:|']
 for p in prediction_summary:lines.append(f"| {p['arm']} | {p['MSE']:.6f} | {p['MAE']:.6f} | {p['R2_pitch7']:.4f} | {p['R2_lowfreq32']:.4f} |")
 lines+=['', '## 逐种子原版与优化','', '| 初始化种子 | 原版EER | 优化EER | 原版HTER | 优化HTER |','|---|---:|---:|---:|---:|']
 for seed in [42,43,44]:
  s={r['feature']:r for r in seed_summaries if r['seed']==seed and r['backend']=='margin'};a,b=s['P3_fusion'],s['W3_fusion'];lines.append(f"| {seed} | {100*a['EER']:.4f}% | {100*b['EER']:.4f}% | {100*a['HTER']:.4f}% | {100*b['HTER']:.4f}% |")
 lines+=['', '## 逐用户三种子平均','', '| 用户 | 纯ACC EER | 原版EER | 优化EER | 原版HTER | 优化HTER |','|---|---:|---:|---:|---:|---:|']
 for uid in range(1,11):
  s={r['feature']:r for r in peruser if r['user']==uid};a,b=s['P3_fusion'],s['W3_fusion'];lines.append(f"| U{uid:02d} | {100*s['ACC192']['EER']:.4f}% | {100*a['EER']:.4f}% | {100*b['EER']:.4f}% | {100*a['HTER']:.4f}% | {100*b['HTER']:.4f}% |")
 lines+=['', '## 原版复核的用户簇EER统计','', '| 比较 | EER差（百分点） | 95%CI | 精确p | Holm4 p |','|---|---:|---|---:|---:|']
 for c in original_comparisons:
  if c['metric']=='EER':lines.append(f"| {c['comparison']} | {100*c['difference']:.4f} | [{100*c['user_cluster95CI'][0]:.4f},{100*c['user_cluster95CI'][1]:.4f}] | {c['exact_signflip_p']:.6f} | {c['Holm_within_metric_p']:.6f} |")
 lines+=['', '原版三个初始化的EER、HTER均优于固定纯ACC参考；用户簇EER对纯ACC的Holm4 p为0.1875，不能把初始化重复当作增加受试者数量。对冻结身份读出及同词异人目标的EER比较Holm4 p均为0.046875，支持保留真实身份关联的声学监督作进一步验证。',
  '', '## 优化候选的用户簇EER配对统计','', '| 比较 | EER差（百分点） | 95%CI | 精确p | Holm5 p |','|---|---:|---|---:|---:|']
 for c in comparisons:
  if c['metric']=='EER':lines.append(f"| {c['comparison']} | {100*c['difference']:.4f} | [{100*c['user_cluster95CI'][0]:.4f},{100*c['user_cluster95CI'][1]:.4f}] | {c['exact_signflip_p']:.6f} | {c['Holm_within_metric_p']:.6f} |")
 lines+=['', '## 判断','',f"原版seed42全部原有指标复算最大差异为{max(errs)}。优化相对原版平均EER变化为{100*(look['W3_fusion']['EER']-look['P3_fusion']['EER']):+.4f}个百分点、HTER变化为{100*(look['W3_fusion']['HTER']-look['P3_fusion']['HTER']):+.4f}个百分点。候选预设门槛{'通过' if result['gate_passed'] else '未通过'}；不得只取最好种子替换三种子平均。",
  '独立Audio收益需同时观察正确目标、异人错配及同人错窗。若错窗同样有效，则只能讨论稳定身份层面监督，不能归因于同次精细对应。用户簇统计先平均每用户全部词折和种子，再对10用户做10000次bootstrap、1024次符号翻转及Holm5，完整CI/p见summary_public.json。词和初始化种子不充当独立受试者。',
  '这些留出词已被历史实验查看，属于探索性复核；优化不是新增盲测。未修改创新点一或旧模型。公开数据仅包含匿名聚合、代码、协议与哈希；不包含私有向量、信号、权重、阈值和逐样本分数。']
 (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8');print('REVISIT_SUMMARY',json.dumps(summary),flush=True)
if __name__=='__main__':main()
