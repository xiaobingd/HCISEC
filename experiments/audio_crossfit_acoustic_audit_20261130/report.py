"""Chinese report separating hard-pair feasibility, acoustic identity and transfer benefit."""
import json
from study import OUT,FOLDS,OPT
NAMES=dict(dictionary391='词典音素计数',CTC391='原CTC音素统计',pitch7='F0/周期性',lowfreq32='50–490Hz谱形状',acoustic39='真实声学组合',ACC192='交叉拟合ACC参考')

def run():
 candidate=json.loads((OUT/'candidate_audit_public.json').read_text(encoding='utf-8'));r=json.loads((OUT/'identity_results_public.json').read_text(encoding='utf-8'))
 extraction=json.loads((OUT/'acoustic_extraction_public.json').read_text(encoding='utf-8'));comp=json.loads((OUT/'complementarity_results_public.json').read_text(encoding='utf-8'));v=json.loads((OUT/'verification_public.json').read_text(encoding='utf-8'));assert v['status']=='PASS'
 for fold in range(3):
  p=OUT/f'reference_fold{fold}_training_public.json';record=json.loads(p.read_text(encoding='utf-8'));record.update(initialization_seed=42,batch_sampling_seed=42+fold);p.write_text(json.dumps(record,indent=2),encoding='utf-8')
 lines=['# 训练词交叉拟合参考与真实发声声学差异：两项可行性验证','',
  '目的：解决“强参考已拟合训练词”和“Audio描述主要重复词典”两项问题。前一轮见 [v2候选审计](../vr261130_audio_phonetic_aware_contrastive_v2/report.md)。新建独立目录，保留创新点一、所有历史模型和报告。',
  '', '**本轮完成的是可行性与互补信息审计，没有训练Audio蒸馏学生，也没有重评原913查询窗口。** 三个模型对应三个不同词折，初始化种子均为42、批次采样种子为42+fold；不是在相同划分下运行42/43/44三种子的稳健性实验。',
  '', '## 一、交叉拟合参考确实恢复了有效难对','',
  '将原12训练词预先随机固定为3组，每组4词；每折参考仅训练另外8词1000步，标准化也只拟合那8词。候选任务只能从参考未训练的4词取样，且一个batch中所有向量均来自同一个参考空间。',
  '', '| 词折 | 参考未见的候选词ID | 参考训练词数量 |','|---|---|---:|']
 for i,f in enumerate(FOLDS):lines.append(f'| {i} | {f} | 8 |')
 lines+=['','1000个任务均为10用户×4未见训练词×2个窗口，先按参考ACC筛共同Top16，再按不同描述筛Top8。正对同人异词，负对异人，可同词也可跨词。以下旧参考与交叉拟合参考比较的是完全相同的选中样本对。',
  '', '| Top8依据 | 交叉拟合参考hinge激活（%） | 全12词已拟合参考在相同对上激活（%） | 同词异人占比（%） |','|---|---:|---:|---:|']
 for row in candidate['summary']:lines.append(f"| {NAMES.get(row['feature'],row['feature']) if row['feature']!='ACC' else 'ACC难度'} | {100*row['crossfit_hinge_active_fraction']:.2f} | {100*row['memorized_full12_reference_active_fraction_same_pairs']:.2f} | {100*row['sameword_fraction']:.2f} |")
 lines+=['','真实声学组合所选难对的hinge激活恢复到约41%，原已拟合参考仍为0。这解决了上一轮候选审计停在零hinge的问题。参考每折减少4词训练，故该比较说明交叉拟合机制可用，不能单独归因于“消除了记忆”。',
  '', '## 二、Audio使用真实声学信息','',
  '只读取原12个训练词的120条原始麦克风录音。按既有回调时钟换算对应到固定3秒IMU窗口；不改变ACC窗口，不搜索时延，不读取原DEV、注册、校准或913查询的Audio。',
  '', '- F0/周期性7维：log-F0中位数、IQR、10/90分位、周期性中位数/IQR、浊音比例。100ms帧、20ms步长，归一化自相关估计50–500Hz。',
  '- 低频谱形状32维：50–490Hz分成16个等宽频带，逐帧中心化对数能量比，再取浊音帧中位数和IQR。去除整体幅度增益，保留频带形状。',
  '- 固定声学组合为39维，未通过查询结果挑维度或频段。词典391维、原CTC391维作为内容对照。',
  '', f"621窗口中{extraction['valid_windows']}个有至少3个时钟有效浊音帧，{extraction['invalid_windows']}个声学无效。身份审计保留全部621窗口，无效值只用另外8词的中位数填补；候选审计的所有描述共享同一个有效掩码。没有按用户或成绩剔除数据。", '',
  '每折的填补、均值和标准差均只拟合另外8词；不做跨用户均值配准。合成120Hz测试及音量缩小10倍不变性测试通过。时钟换算不代表已完成物理同步标定，本轮使用窗口级统计。',
  '', '## 三、跨词身份信息：声学描述优于音素统计','',
  '在每个参考未见的4词内部轮换：2词每词2条注册（K4）、1词校准、1词查询；共12任务，621窗口各作一次查询。每次查询中所有冒充者说相同的查询词，从而控制词汇内容。注册原型、查询和评分均在同一个词折中，不混参考空间。',
  '', '**下表为Audio描述自身的离线身份诊断；并非“Audio教ACC后的认证效果”。** ACC一行是对应交叉拟合参考的对照。主诊断为原余弦，竞争评分同时报告。错误率为百分数。',
  '', '| 特征 | 后端 | EER↓ | HTER↓ | FAR↓ | FRR↓ | AUC↑ |','|---|---|---:|---:|---:|---:|---:|']
 for row in r['summary']:lines.append(f"| {NAMES[row['feature']]} | {row['backend']} | {100*row['EER']:.2f} | {100*row['HTER']:.2f} | {100*row['FAR']:.2f} | {100*row['FRR']:.2f} | {row['AUC']:.5f} |")
 lines+=['','词典和CTC的跨词身份AUC约0.5；真实声学组合AUC约0.875、EER约17.26%。低频谱形状和F0都包含超出音素出现计数的身份可分信息。ACC参考本身仍更强，因此不能仅凭Audio可分就假设其知识都值得迁移。',
  '', '词典所有身份模板理论上相同。最初float32矩阵乘法在SIMD块边界产生极小的非等分数；已对所有特征统一采用固定归约顺序的float64点积，重新锁定阈值并复算。词典EER/AUC精确为0.5，未调舍入阈值或筛选结果。',
  '', '## 四、Audio在ACC错误处是否提供互补线索','',
  '在原余弦上，以真实身份得分严格超过其余9身份最大值（差>1e−6）定义正确身份排序。固定ACC错排窗口，检查Audio是否仍能正确区分身份；用1000次全局注册身份列置换做负控制，保留词、任务及分数边际。此额外诊断在读取逐查询错误前单独锁定协议，属于探索性分析。',
  '', '| Audio描述 | ACC错排窗口 | Audio正确区分窗口 | 条件区分比例 | 用户簇95%CI | 身份置换均值 | 置换p |','|---|---:|---:|---:|---|---:|---:|']
 for feature,row in comp['summary'].items():
  lo,hi=row['usercluster_95CI'];lines.append(f"| {NAMES[feature]} | {row['ACC_rank_errors']} | {row['Audio_strictly_correct_on_ACC_errors']} | {100*row['conditional_correction_rate']:.2f}% | [{100*lo:.2f}%, {100*hi:.2f}%] | {100*row['identity_permutation_null_mean']:.2f}% | {row['identity_permutation_p']:.5f} |")
 lines+=['','真实声学描述在119个ACC错排窗口中的52个具有正确身份排序，明显高于身份置换。原CTC仅8个。这里找到的是错误互补性：Audio确实有一些ACC当前排序未体现的身份线索；还没有证明这些线索能由ACC预测或通过训练迁移。查询Audio只用于原训练词内的离线诊断，没有与实际ACC认证分数融合。',
  '', '## 五、按用户统计的稳健性','',
  '12个词任务先在每用户内平均，以10用户作独立簇，10000次bootstrap及1024种精确符号置换，四项主EER比较做Holm4；不将重复窗口当独立受试者。',
  '', '| 比较 | EER差（百分点） | 95%CI（百分点） | Holm4 p |','|---|---:|---|---:|']
 for row in r['comparisons']:
  if row['metric']!='EER':continue
  lo,hi=row['user_cluster_95CI'];lines.append(f"| {row['comparison']} | {100*row['difference']:+.2f} | [{100*lo:+.2f}, {100*hi:+.2f}] | {row['Holm4_within_metric_p']:.5f} |")
 lines+=['','匿名逐用户（原余弦、12任务平均）：','', '| 用户 | 特征 | EER（%） | HTER（%） | FAR（%） | FRR（%） | AUC |','|---|---|---:|---:|---:|---:|---:|']
 for uid in range(1,11):
  for feature in ['CTC391','pitch7','lowfreq32','acoustic39','ACC192']:
   rr=[z for z in r['per_task_user'] if z['user']==uid and z['feature']==feature and z['backend']=='cosine'];m={k:sum(z[k] for z in rr)/len(rr) for k in ['EER','HTER','FAR','FRR','AUC']}
   lines.append(f"| U{uid:02} | {NAMES[feature]} | {100*m['EER']:.2f} | {100*m['HTER']:.2f} | {100*m['FAR']:.2f} | {100*m['FRR']:.2f} | {m['AUC']:.5f} |")
 lines+=['','逐用户错误互补性：','', '| 用户 | ACC错排窗口 | 真实声学正确区分 | CTC正确区分 |','|---|---:|---:|---:|']
 for uid in range(1,11):
  a=next(z for z in comp['per_user'] if z['user']==uid and z['feature']=='acoustic39');b=next(z for z in comp['per_user'] if z['user']==uid and z['feature']=='CTC391')
  lines.append(f"| U{uid:02} | {a['ACC_rank_errors']} | {a['Audio_corrects']} | {b['Audio_corrects']} |")
 lines+=['','完整1440条逐词任务×用户×特征×后端指标、配对差异及种子/词折说明见identity_results_public.json；本轮只有seed42的3个词折，没有伪称三个随机种子。',
  '', '## 六、独立复核','',
  f"三个参考的训练词与标准化均排除了各自4个留出词；重新推理参考最大误差{v['reference_embedding_max_replay_error']:.3g}。独立NumPy字典序重放1000批、{v['independent_candidate_selected_instances']}个选择索引，逐项一致。{v['independent_metric_fields']}个身份指标字段由独立ROC/秩AUC算法复算，最大误差{v['independent_metric_max_error']:.3g}；重新构建注册原型、校准阈值与查询分数，最大误差{v['threshold_replay_max_error']:.3g}/{v['score_replay_max_error']:.3g}。", '',
  '原DEV、原注册/校准及913正式查询的Audio与认证分数均未读取；所有原始信号、声学特征、CTC后验、参考embedding、模型权重、具体阈值与逐样本分数保留私有。公开文件仅为匿名聚合、方法与哈希。',
  '', '## 七、下一步方法应如何改','',
  '1. 保留交叉拟合参考，统一在参考未见词构造ACC Top16；同一任务只使用同一参考空间。',
  '2. 将真实声学39维作为新的候选关系描述，对照ACC排名、CTC/词典排名和真实声学排名，保持学生容量、步数和损失一致。先看开发EER/HTER，暂不扩大网络。',
  '3. 新声学描述包含稳定身份信息，错误监督对照应加入“同词异人Audio置换”。同人跨词置换仍保留身份，适合检验内容对应，不能充分破坏身份监督。',
  '4. 只有正确声学监督在ACC-only查询上超过无Audio/内容/错身份对照，才报告实际迁移收益；当前52/119的互补性不能直接换算成ACC认证增益。',
  '', '这两项可行性验证已完成；下一轮ACC学生训练尚未执行。本轮没有进行跨天或重新佩戴的独立留出检验。', '']
 (OUT/'report.md').write_text('\n'.join(lines),encoding='utf-8');print('CROSSFIT_ACOUSTIC_REPORT_WRITTEN',flush=True)

if __name__=='__main__':run()
