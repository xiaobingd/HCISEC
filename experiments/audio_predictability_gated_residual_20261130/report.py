import json
import numpy as np
from context import SOURCE,PRIVATE,OUT,CACHE,AUDIT,ARMS,sha

def run():
 p=json.loads((OUT/'prediction_results_public.json').read_text());f=json.loads((OUT/'predicted_fusion_public.json').read_text());g=json.loads((OUT/'stage_a_gate_public.json').read_text());v=json.loads((OUT/'verification_public.json').read_text());assert v['status']=='PASS'
 pp={r['arm']:r for r in p['summary']};ff={r['feature']:r for r in f['summary'] if r['backend']=='margin'}
 labels=dict(P0='P0 训练全局均值',P1='P1 用户均值 Oracle',P2='P2 冻结 ACC192 后预测',P3='P3 原始 ACC 正确声学目标',P4='P4 同词异人目标',P5='P5 同人同词错窗目标')
 lines=['# 可预测性门控的声学残差身份学习：阶段 A 结果','',
  '执行方案：GitHub 8d33bd2354dcd8eb035e410b25e2e994ad8ad826。阶段 A 已完成：三折各四个预测器，共12个模型；每个500步，固定种子42。这里的三折是留词交叉拟合，不是三个随机种子。全部10位用户、621个原训练词 ACC 窗口保留；620个有效 Audio 声学目标只用于预测监督及离线机制审计。',
  '', '## 主要结论','',
  f"真实声学目标能够从 ACC 中预测：P3 留词 MSE={pp['P3']['MSE']:.6f}，比全局均值降低{100*(1-pp['P3']['MSE']/pp['P0']['MSE']):.2f}%，比同词异人错配降低{100*(1-pp['P3']['MSE']/pp['P4']['MSE']):.2f}%。固定融合后竞争评分 EER 从{100*ff['ACC192']['EER']:.4f}%降至{100*ff['P3_fusion']['EER']:.4f}%，HTER 从{100*ff['ACC192']['HTER']:.4f}%降至{100*ff['P3_fusion']['HTER']:.4f}%。这是该固定候选的探索性效果，不是最终独立确认。",
  f"完整阶段门槛未通过：P3 融合 HTER={100*ff['P3_fusion']['HTER']:.4f}%高于 P2 融合的{100*ff['P2_fusion']['HTER']:.4f}%，其余8项门槛通过。按预定规则不扩大阶段 B 联合身份训练，也未进入913个正式查询评估。没有修改权重、门槛、目标维度或删用户来改写结果。",
  '', '## 实验方法','',
  '三个留出词折固定为[0,10,7,13]、[15,4,6,2]、[5,14,1,11]。每次只在另外8词训练预测器；对应8词纯 ACC 参考及归一化严格核验。输入仍为3秒原始硬件 ACC、147×146 log-power STFT（100ms窗、20ms步、10–490Hz），没有查询 Audio 定位。',
  '目标复用既有39维真实 Audio 声学统计：7维 F0/周期性、32维50–490Hz相对谱形状；只以各折有效训练目标拟合均值/标准差（下限1e-6）及无效填补。Huber(delta1)分别在7/32维组内平均再等权合并；无效目标不监督，不删除 ACC 窗口。',
  'P2 冻结192维参考，仅训练192→64→39预测头；P3–P5从原始 ACC 经过同款可训练三层64通道 CNN、有效时间均值/标准差池化128维，再接128→64 GELU→39头。三者初始化、批次及有效mask相同。AdamW lr0.0003、wd0.01、clip1、batch40（10人×2词×2独立窗口），固定500步末步。P2参数量与输入不同，是已有身份向量可读性参照，不是等容量因果控制。',
  'P4 在各训练词有效窗口内用一一匹配将目标换为异人；P5 在同人同词有效窗口内无固定点错窗。只置换训练目标，保留边际及有效mask。所有预测器均对同一真实留出目标评分；没有将 P4/P5 的错误标签当成评估真值。P1使用真实身份标签构造训练词用户均值，仅为 Oracle 诊断，不参与实际认证融合。',
  '', '## 跨词可预测性','', '| 方法 | 标准化MSE↓ | MAE↓ | R²↑ | 7维R² | 32维R² |','|---|---:|---:|---:|---:|---:|']
 for arm in ['P0','P1']+ARMS:
  r=pp[arm];lines.append(f"| {labels[arm]} | {r['MSE']:.6f} | {r['MAE']:.6f} | {r['R2']:.4f} | {r['R2_pitch7']:.4f} | {r['R2_lowfreq32']:.4f} |")
 lines+=['', '先在每位用户、每个留出词内计算，再均衡词与折做用户宏平均。R²的参照是训练全局均值，不能用1减宏平均MSE代替宏平均R²。',
  f"低频谱形状比周期性目标更可读：P3 的32维组 R²={pp['P3']['R2_lowfreq32']:.4f}，7维组 R²={pp['P3']['R2_pitch7']:.4f}。P3 与 P2 的全39维 MSE很接近，且未超过用户均值 Oracle，说明已学身份均值与原身份向量包含相当部分可预测信息。",
  f"去除同人同词的其他窗口均值后，P3 残差相关均值仅{pp['P3']['residual_correlation']:.4f}，残差 MSE={pp['P3']['residual_MSE']:.6f}，零残差预测基线 MSE={pp['P0']['residual_MSE']:.6f}；P5 残差相关为{pp['P5']['residual_correlation']:.4f}。这轮没有建立可靠的逐次发声细粒度对应预测。该留一中心化仅为离线诊断，从未进入预测或认证。",
  f"同词异人距离对照：P3 正确目标比异人目标更近的比例为{100*pp['P3']['sameword_otheruser_pairwise_discrimination']:.2f}%，P4为{100*pp['P4']['sameword_otheruser_pairwise_discrimination']:.2f}%。按异人身份均衡，再汇总用户及词；多个窗口对未被当作独立受试者。",
  '', '## ACC-only 跨词认证','',
  '同一参考未见4词内轮换：两个词每词2窗构建每人K4注册原型，一个词校准、一个词查询；三折共12个任务。预测39维逐样本L2归一化；融合固定 L2([ACC192;0.5×L2(pred39)])，未搜索权重。查询仅输入 ACC。原余弦与“目标余弦减其余9模板最高余弦”分别校准，2400个阈值全部在计算查询分数前锁定。',
  '', '| 特征（竞争评分） | EER↓ | HTER↓ | FAR↓ | FRR↓ | AUC↑ |','|---|---:|---:|---:|---:|---:|']
 authlabels={'ACC192':'纯 ACC192','Audio39':'真实 Audio39（离线上限参照）','P2':'P2 预测39单独','P3':'P3 预测39单独','P4':'P4 预测39单独','P5':'P5 预测39单独','P2_fusion':'ACC + P2','P3_fusion':'ACC + P3 正确声学','P4_fusion':'ACC + P4 异人目标','P5_fusion':'ACC + P5 同人错窗'}
 for key,label in authlabels.items():
  r=ff[key];lines.append(f"| {label} | {100*r['EER']:.4f}% | {100*r['HTER']:.4f}% | {100*r['FAR']:.4f}% | {100*r['FRR']:.4f}% | {r['AUC']:.6f} |")
 lines+=['', '真实 Audio39 行需要留出词 Audio 查询，仅作原12训练词内的离线参照；它不是 ACC-only 认证成绩。所有预测和融合行均只用 ACC。EER来自查询ROC；HTER/FAR/FRR使用预先锁定的校准阈值。闭集竞争评分需要其余已注册用户模板，不是未知用户开放集结论。',
  '', '## 逐用户结果','', '| 用户 | ACC EER | 正确声学融合 EER | ACC HTER | 正确声学融合 HTER | 同人错窗融合 EER |','|---|---:|---:|---:|---:|---:|']
 improve=0
 for uid in range(1,11):
  def avg(feature,k):return float(np.mean([r[k] for r in f['per_task_user'] if r['feature']==feature and r['user']==uid and r['backend']=='margin']))
  a,b,c,d,e=avg('ACC192','EER'),avg('P3_fusion','EER'),avg('ACC192','HTER'),avg('P3_fusion','HTER'),avg('P5_fusion','EER');improve+=b<a
  lines.append(f'| U{uid:02d} | {100*a:.4f}% | {100*b:.4f}% | {100*c:.4f}% | {100*d:.4f}% | {100*e:.4f}% |')
 comp={r['comparison']:r for r in f['comparisons'] if r['metric']=='EER'};s=comp['P3_fusion-ACC192'];sp=comp['P3_fusion-P4_fusion'];sx=comp['P3_fusion-P2_fusion']
 lines+=['', f"正确声学融合相对 ACC 的EER改善{improve}/10人。以用户为单位聚合12词任务，10000次用户簇bootstrap、1024种精确符号翻转、四项EER比较Holm校正。P3−ACC EER差={100*s['difference']:.4f}个百分点，95% bootstrap区间[{100*s['user_cluster95CI'][0]:.4f}, {100*s['user_cluster95CI'][1]:.4f}]，精确p={s['exact_signflip_p']:.6f}，Holm4 p={s['Holm_within_metric_p']:.6f}；不能仅以bootstrap区间排除0就宣称通过全部统计检验。",
  f"P3融合优于P2融合的EER比较 Holm4 p={sx['Holm_within_metric_p']:.6f}，优于异人目标P4融合的 Holm4 p={sp['Holm_within_metric_p']:.6f}。完整效应、区间、逐用户差异及全部原余弦结果保存在公开JSON，不只报告有利比较。",
  '', '## 错排救回与原正确样本损害','', '| 特征 | ACC原错误窗 | 救回 | ACC原正确窗 | 新损害 |','|---|---:|---:|---:|---:|']
 for key in ['P3','P3_fusion','P5_fusion']:
  rr=[r for r in f['rescue_damage_per_task_user'] if r['feature']==key];tot={k:sum(r[k] for r in rr) for k in ['ACC_errors','rescued','ACC_correct','damaged']};lines.append(f"| {authlabels[key]} | {tot['ACC_errors']} | {tot['rescued']} | {tot['ACC_correct']} | {tot['damaged']} |")
 lines+=['', '以上是窗口级本人高于全部冒充者的排序诊断，不是校准阈值下的接受率；不能与逐用户二分类EER互相替代。正确声学融合救回14/119个ACC错排窗口，同时损害6/502个原正确窗口。所有用户、全部窗口都计入，没有只挑救回样本。',
  '', '## 门槛、独立复核与下一步','',
  '阶段 A 的预测门槛通过；融合EER对ACC、P2、P4均改善超过0.10个百分点，HTER对ACC/P4也改善，但对P2上升0.1369个百分点，故完整门槛失败。阶段 B 的D0–D4未训练，4个原认证开发词Audio、原正式注册/校准/913查询Audio均未读取，913查询分数未计算。',
  f"独立重放12个预测器与3个参考特征，最大误差分别{v['predictor_replay_max_error']}、{v['reference_embedding_max_error']}；校准阈值及查询分数重放误差均为0，独立复算{v['independent_authentication_metric_fields']}个认证指标字段、{v['independent_prediction_metric_fields']}个预测指标字段，并复核1200个逐用户救回/损害单元。预测/参考训练词、标准化与目标置换隔离、初始化与批次均通过。",
  '这轮支持的研究方向更具体了：可读信息偏向跨词稳定的低频声学身份成分，新增预测分支在固定融合中呈现EER增量；同人错窗监督并不弱于同次配对，因此当前增量更符合身份层面关联，不能归因于精细同步。下一步应保留该候选与同人错窗控制，预先设计新录制上的独立重复和校准检验；本轮不扫描lambda、融合系数或挑选频带，也不绕过已冻结阶段门槛直接扩大联合训练。',
  '', '未修改创新点一、旧模型或历史结果。公开交付不包含信号、目标向量、embedding、私有身份映射、模型权重、具体阈值及逐样本分数。']
 (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 extraction=json.loads((AUDIT/'acoustic_extraction_public.json').read_text());assert extraction['feature_cache_sha256']==sha(CACHE/'acoustic_features_private.npz')
 provenance=dict(reused_cache_verified=True,source_acoustic_audit_sha256=sha(AUDIT/'acoustic_extraction_public.json'),source_extraction_code_sha256=sha(__import__('context').ROOT/'experiments/audio_crossfit_acoustic_audit_20261130/extract_acoustics.py'),source_mechanism_protocol_sha256=sha(AUDIT/'protocol_public.json'),clock_nominal_rates=sorted(set(r['actual_clock_nominal_rate'] for r in extraction['records'])),header_rates=sorted(set(r['header_rate'] for r in extraction['records'])),sample_rate_after_resampling=16000,frame_ms=100,hop_ms=20,F0_Hz=[50,500],low_frequency_Hz=[50,490],physical_synchronization_independently_verified=False,new_raw_Audio_reads=0,source_raw_Audio_record_count=120)
 (OUT/'inputs_provenance_public.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')
 (__import__('pathlib').Path(__file__).parent/'README.md').write_text('# Predictability-Gated Acoustic Residual Identity Learning\n\n执行方案：GitHub 8d33bd2。真实完成阶段A：12个预测器、500步/模型、3个词折、一个seed42；不是三种子联合身份训练。\n\n顺序：`test_objective.py` → `audit_targets.py` → `train_predictors.py` → `evaluate_predictability.py` → `evaluate_predicted_fusion.py` → `verify_replay.py` → `report.py`。\n\n原始数据及目标/预测/权重缓存均为私有，不随仓库提供。标准化和监督只用各折8训练词，全部621个ACC认证窗口保留。无数据时仅能运行合成测试，不得编造真实指标。\n\n阶段A完整门槛失败：P3融合HTER未超过P2融合。按协议未执行阶段B/正式查询，没有D0–D4成绩。\n',encoding='utf-8')
 print('REPORT_COMPLETE_STAGE_A_GATE',g['stage_A_passed'],flush=True)

if __name__=='__main__':run()
