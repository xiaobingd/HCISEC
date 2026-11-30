import json
import numpy as np
from audit_prototypes import OUT,PRIVATE

def main():
 a=json.loads((OUT/'prototype_audit_public.json').read_text());r=json.loads((OUT/'development_results_public.json').read_text());g=json.loads((OUT/'development_gate_public.json').read_text());v=json.loads((OUT/'verification_public.json').read_text());assert v['status']=='PASS'
 labels={'E0':'冻结纯 ACC192','E1':'同容量分支，仅身份损失','E2':'真实跨词声学原型','E3':'错身份声学原型','E4':'随机身份码','E5':'同人同词错窗目标','E6':'真实逐窗声学目标'}
 rows=[x for x in r['summary'] if x['backend']=='margin' and x['arm'] in labels];look={x['arm']:x for x in rows}
 lines=['# Audio 引导的跨内容稳定个体声学原型学习','',
  '按方案6c99bb469d7107c9ff340307582a73d8b2058a36执行。保留全部10位用户；先完成原12个训练词内的三折原型审计，再完成种子42的七组闭集跨词开发认证。没有改写上一轮失败门槛，也没有修改创新点一。',
  '', '## 原型审计','',
  f"8个训练词构建原型，匹配4个留出词声学均值的用户宏平均Top1为{100*a['top1']:.2f}%，固定身份置换为{100*a['identity_permuted_top1']:.2f}%，随机期望10%。通过预设30%门槛。三个留词折都使用种子42，不能称作三个随机种子。",
  '目标采用39维全声学描述（7维F0/周期性、32维50–490Hz相对低频谱形状）。先按各折有效8词目标拟合标准化，再对每位用户每个词的有效窗口取均值，最后词等权聚合。逐样本原型排除当前词。无效声学不参与目标均值，所有ACC认证窗口保留。三份冻结ACC参考上另训练500步192→64→39读出头，作为闭集身份标签捷径诊断；该读出不作为认证基线替换。',
  '', '## 身份训练与认证协议','',
  '开发阶段使用12个fit词621个窗口训练新分支；冻结仅在相同12词训练1000步的ACC192主干及其标准化。六组补充分支均为三层64通道CNN、时间均值/标准差池化128维、128→64 GELU→39预测头。融合固定L2([ACC192;0.5×L2(pred39)])，231维；仅身份损失组也具有相同分支和分类头。',
  'E2/E3回归排除当前词的同人/错身份跨词原型；E4为按组均方能量匹配的随机身份码；E5同人同词有效窗口无固定点错配；E6真实逐窗声学目标。E1–E6同初始化、同批次、共同辅助mask，固定1000步AdamW lr0.0003、wd0.01、clip1；batch80=10人×4词×2独立窗口。身份CE(scale16)+0.1跨词SupCon；E2–E6另加0.1等权7/32组Huber(delta1)。主干全部冻结，未用旧P3/P5仅回归模型替代新组。',
  '4个开发词[16,17,33,34]共197窗，仅输入ACC，四折轮换2词注册K4、1词校准、1词查询。所有用户及9个冒充身份保留；注册/校准/查询词互斥。竞争评分=目标余弦减其他9模板最大余弦，系数1；原余弦另报告。两后端分别校准，1040个阈值在查询评分前锁定。声学分支单独认证也完整报告，不据此改变融合权重。',
  '', '## 种子42开发结果','', '| 方法 | EER↓ | HTER↓ | FAR↓ | FRR↓ | AUC↑ |','|---|---:|---:|---:|---:|---:|']
 for x in rows:lines.append(f"| {x['arm']} {labels[x['arm']]} | {100*x['EER']:.4f}% | {100*x['HTER']:.4f}% | {100*x['FAR']:.4f}% | {100*x['FRR']:.4f}% | {x['AUC']:.6f} |")
 lines+=['', 'EER是查询ROC描述；FAR/FRR/HTER使用预先锁定的校准阈值。结果是原4个历史开发词的探索性复核，不是913查询或新增盲测。',
  '', '## 逐用户真实原型结果','', '| 用户 | E0 EER | E2 EER | E1 EER | E3 EER | E4 EER | E0 HTER | E2 HTER |','|---|---:|---:|---:|---:|---:|---:|---:|']
 for uid in range(1,11):
  def avg(arm,k):return 100*np.mean([x[k] for x in r['per_fold_word_user'] if x['user']==uid and x['arm']==arm and x['backend']=='margin'])
  vals=[avg(arm,k) for arm,k in [('E0','EER'),('E2','EER'),('E1','EER'),('E3','EER'),('E4','EER'),('E0','HTER'),('E2','HTER')]];lines.append('| U%02d | '%uid+' | '.join(f'{x:.4f}%' for x in vals)+' |')
 lines+=['', '全部七组逐用户、逐词、种子42、原余弦及分支单独结果见 development_results_public.json；没有挑选用户或删除不利结果。',
  '', '## 配对统计与门槛','', '| E2比较 | EER差（百分点） | 用户簇95%CI | 精确p | Holm6 p |','|---|---:|---|---:|---:|']
 for c in r['comparisons']:
  if c['metric']=='EER':lines.append(f"| {c['comparison']} | {100*c['difference']:.4f} | [{100*c['user_cluster95CI'][0]:.4f},{100*c['user_cluster95CI'][1]:.4f}] | {c['exact_signflip_p']:.6f} | {c['Holm_within_metric_p']:.6f} |")
 lines+=['', '每人先聚合四个开发词；以10位用户为统计单位，10000次bootstrap、1024种精确符号翻转、六比较Holm校正。重复窗口及词折不是独立受试者。',
  '', f"预设开发门槛：{'通过' if g['passed'] else '未通过'}。E2必须较E0/E1/E3/E4的EER各降低至少0.10个百分点且HTER均不升，并不劣于E5的EER/HTER。具体每项判定见 development_gate_public.json。"]
 if not g['passed']:lines+=['未通过后按协议停止种子43/44及正式16词扩展，没有913个查询成绩。']
 lines+=['', '## 结论','',
  f"真实原型相对纯ACC的EER变化为{100*(look['E2']['EER']-look['E0']['EER']):+.4f}个百分点，相对同容量身份分支为{100*(look['E2']['EER']-look['E1']['EER']):+.4f}个百分点，相对随机身份码为{100*(look['E2']['EER']-look['E4']['EER']):+.4f}个百分点。必须把这三项及错身份原型、错窗对照一起判断；原型Top1高或回归误差低本身并不是独立Audio收益。",
  '闭集个人原型是身份标签的确定函数；E3仍提供一种固定连续身份编码，E4用于检查任意身份编码是否同样有效。若E2未超过这些匹配对照，本轮不能把补充分支的改善归因于真实声学几何。保留全部结果，后续不围绕本批历史开发词扫描权重；新增独立跨词录制与独立校准更能解决剩余证据问题。',
  '', '## 独立复核与隐私','',
  f"验证状态{v['status']}：独立检查词等权及排除当前词原型、目标置换与随机码能量、初始化/批次、主干缓存、197窗特征、校准阈值、查询分数及{v['independent_metric_fields']}个指标字段。特征重放最大误差{v['feature_replay_max_error']}，分数最大误差{v['score_replay_max_error']}。",
  '没有读取原开发词及正式注册/校准/查询的Audio；不公开个人原型、私有身份映射、原始信号、向量、权重、具体阈值或逐样本分数。部署只保留ACC主干及分支，身份头及Audio目标不加载。']
 (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 (__import__('pathlib').Path(__file__).parent/'README.md').write_text('# Stable acoustic prototype identity learning\n\n方案6c99bb4。运行顺序：audit_prototypes.py、test_objective.py，通过prototype gate才运行train_development.py、evaluate_development.py、verify_replay.py、report.py。\n\n全部私有缓存留在本地；无数据时只可运行合成测试，不得编造指标。本轮先seed42，门槛失败则不扩大种子和正式查询。\n',encoding='utf-8')
 c=np.load(PRIVATE/'development_targets_private.npz');target_audit={}
 for arm in ['E2','E3','E4','E5','E6']:
  values=c[arm][c['mask']];target_audit[arm]=dict(valid_targets=len(values),pitch7_mean_square=float(np.mean(values[:,:7]**2)),lowfreq32_mean_square=float(np.mean(values[:,7:]**2)),mean_variance=float(values.var(0).mean()))
 from audit_prototypes import ROOT,CACHE,sha
 from context import IdentityEncoder
 from objective import Predictor
 model=IdentityEncoder(12);branch=Predictor('P3');cost=dict(base_deployed_parameters=sum(p.numel() for name,p in model.named_parameters() if not name.startswith('classifier.')),branch_deployed_parameters=sum(p.numel() for p in branch.parameters()),classifier_deployed=False,feature_dimensions=dict(E0=192,E1_to_E6=231))
 (OUT/'target_scale_and_cost_public.json').write_text(json.dumps(dict(target_groups=target_audit,deploy_cost=cost,reference_hashes=[sha(CACHE/f'reference_fold{fold}_private.pt') for fold in range(3)],readout_hashes=[sha(PRIVATE/f'readout_fold{fold}_private.pt') for fold in range(3)],prototype_cache_hashes=[sha(PRIVATE/f'prototype_fold{fold}_private.npz') for fold in range(3)]),indent=2),encoding='utf-8')
 print('PROTOTYPE_REPORT_COMPLETE',g['passed'],flush=True)
if __name__=='__main__':main()
