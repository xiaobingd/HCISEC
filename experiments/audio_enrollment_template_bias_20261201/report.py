import json
import numpy as np
from pathlib import Path
from prepare import OUT,PRIVATE,CACHE,SOURCE,ROOT,sha

def main():
 r=json.loads((OUT/'mechanism_results_public.json').read_text());g=json.loads((OUT/'mechanism_gate_public.json').read_text());v=json.loads((OUT/'verification_public.json').read_text());assert v['status']=='PASS';look={x['arm']:x for x in r['summary']}
 labels=dict(R0='原ACC均值模板',R1='纯ACC校正',R2='正确注册Audio',R3='同词异人Audio',R4='同人同词错窗Audio',R5='额外ACC39维统计')
 lines=['# Audio 辅助跨内容注册模板偏差校正：机制实验','',
  '按方案e4b942b2260427076ebe746297783e01d2dd807a执行。完成30个留一用户/留词任务、每任务5个匹配校正器，共150个模型；每模型500步。三个词折均种子42，不是三随机种子。机制门槛未通过，按方案停止开发认证及正式查询扩展。',
  '', '## 主要结果','',
  f"正确Audio校正的模板误差为{look['R2']['template_error']:.6f}，未校正为{look['R0']['template_error']:.6f}，相对增加{100*(look['R2']['template_error']/look['R0']['template_error']-1):.2f}%。正确Audio相对纯ACC校正只改善1/10位用户，且相对未校正的10位用户均退化。本轮不支持该校正器从注册Audio预测可泛化的跨词ACC模板偏差。",
  '', '| 方法 | 模板误差1−cos↓ | 对未校正相对变化 | 偏移与真实偏差余弦↑ | 平均偏移范数 |','|---|---:|---:|---:|---:|']
 for a in ['R0','R1','R2','R3','R4','R5']:
  x=look[a];lines.append(f"| {a} {labels[a]} | {x['template_error']:.6f} | {100*(x['template_error']/look['R0']['template_error']-1):+.2f}% | {x['offset_alignment']:.4f} | {x['offset_norm']:.4f} |")
 lines+=['', '正的相对变化代表误差增加。这里不是EER/HTER，没有用参照词T校准认证阈值。',
  '', '## 实验协议','',
  '原12个训练词621个ACC窗口；三个固定留出词折[0,10,7,13]、[15,4,6,2]、[5,14,1,11]。每折复用仅其余8词训练的冻结ACC192参考。每个目标用户的校正器只在另外9人的8词训练；参考编码器曾见全部10人，因此留一校正器并不等价于全系统未见身份。',
  '每个训练episode：一位训练用户、2个注册词×每词2窗，K4；其余6词的全部ACC窗口按词等权组成参照。S/T词和窗口互斥。2000个预生成episode，9人及词组合均衡；batch32、500步，实际使用16000次episode，每个episode重复8次。相同任务五组共享初始化、注册窗口、ACC参照和优化器。AdamW lr0.0003、wd0.01、clip1，固定末步。',
  '网络逐窗concat(ACC192,额外特征39,有效标记1)，232→64 GELU→32 GELU，注册词内再词间平均（本轮每词2窗，等价于四窗均值）；拼接原模板192，经224→64 GELU→192输出偏移，范数限幅0.25，再归一化成新ACC模板。损失为1−校正模板与跨词参照余弦，加0.05偏移范数平方；没有身份头或身份ID输入。',
  '训练Audio标准化仅使用该校正器合法9人8词。T不提供Audio目标；训练episode只把S的特征送入网络。R1额外特征和mask均为0；R5只用ACC统计和自身有效标记。评估时18个注册任务各读取固定40个注册Audio窗口（10人×K4），R2/R3/R4共同有效性规则、固定同词异人置换和S内错窗；不从T借Audio，不丢弃ACC窗。共享编排负责R2–R4的缓存读取，R0/R1/R5模型接口不接收Audio特征或Audio派生mask。',
  '留出四词遍历六个2词注册组合，另外2词仅提供ACC参照；每用户每折6任务，共18任务。所有校正模板在各自参考空间内评估，不跨参考混合向量。原4开发词和正式注册/校准/913查询Audio均未读取，913查询分数未计算。',
  '', '## R5统计与有效性','',
  '使用原始硬件三轴ACC CSV，复用原前端的时间转换和固定3秒网格（1000Hz）；未使用追踪速度。按整窗50–490Hz能量最大选择轴，并列X/Y/Z；重采样16k仅为复用自相关计算，所得频率不称为真实F0。100ms/20ms、50–500Hz自相关、周期性阈值0.45及RMS相对阈值，形成7维周期/频率统计。另从同窗三轴总功率谱提取50–490Hz的16带中心化log比例，取浊音代理帧中位数/IQR32维。',
  '全部621个窗口保留；R5有391个满足至少3个有效帧，其他额外输入置0、mask置0。原39维Audio有620个有效窗，R4/R3注册合法性另按每任务共同mask处理。R5使用与Audio对应的规则，但不假定其统计同样可观测或同信息量。',
  '', '## 逐用户模板误差','', '| 用户 | 原模板 | 纯ACC校正 | 正确Audio | 异人Audio | 错窗Audio | ACC统计 |','|---|---:|---:|---:|---:|---:|---:|']
 for uid in range(1,11):
  vals=[np.mean([x['template_error'] for x in r['per_task_user'] if x['user']==uid and x['arm']==a]) for a in ['R0','R1','R2','R3','R4','R5']];lines.append('| U%02d | '%uid+' | '.join(f'{x:.6f}' for x in vals)+' |')
 lines+=['', '全部逐任务、词折和用户结果在mechanism_results_public.json。统计以10位用户为单位，先聚合18任务，再进行10000次用户簇bootstrap、1024次精确符号翻转；五项比较的效应、CI及校正p全部保留。',
  '', '## 排序救回与损害（非认证接受率）','', '| 方法 | 原错排任务窗口 | 救回 | 原正确任务窗口 | 损害 |','|---|---:|---:|---:|---:|']
 for a in ['R0','R1','R2','R3','R4','R5']:
  rr=[x for x in r['sorting_diagnostics'] if x['arm']==a];tot={k:sum(x[k] for x in rr) for k in ['original_errors','rescued','original_correct','damaged']};lines.append(f"| {a} | {tot['original_errors']} | {tot['rescued']} | {tot['original_correct']} | {tot['damaged']} |")
 lines+=['', '1863个任务窗口是621个原始窗口在不同注册组合下重复评价，不是1863个独立录制，更不是1863位受试者。正确Audio救回4次、损害7次，错窗组同为4/7，未形成逐窗配对优势。',
  '', '## 监督中完成的修复与复核','',
  '修复了R5自相关峰全为负时空候选报错：回退到现有最大峰，仍按原阈值判为低周期性，不修改历史Audio提取器。将循环内重复解压整份NPZ改为一次载入数组；三折独立CPU进程并行，已有完整任务保留，部分任务按相同初始化重算。以上是实现与效率修复，没有更改网络、训练预算、限幅或门槛。',
  '评估统一float64计算模板余弦，避免float32不同归约路径让R0出现虚假的微小“误差改善”；R0重放自身误差改善严格为0。参考特征重放使用其原来的4线程CPU后端，校正器训练按2线程并行，均在日志与代码中记录。',
  f"独立验证状态{v['status']}：检查{v['independent_scalar_checks']}个标量，重放三份参考、训练参照T、150份初始化/权重、留一身份/词、模板、偏移限幅、注册Audio索引及门槛；最大重放误差{v['maximum_replay_error']:.3g}。合成测试检查偏移界、梯度、注册顺序不变性、逐窗配对变化及低频/静音ACF边界。",
  '', '## 决策','',
  '全部四项相对误差门槛及6/10用户门槛均未通过。按最新方案停止该候选，不用历史留出词继续搜索限幅、步数或融合系数。当前偏移与真实误差方向的平均余弦接近0且略为负，说明校正器未学到能跨身份和内容泛化的偏差方向；不能靠放大偏移补救这一点。',
  '下一步优先新采独立的注册、校准和查询录制，预先冻结任务，再检验注册Audio的独立价值。本轮没有开发或正式EER/HTER，不能以这些模板误差替代认证成绩。创新点一和历史模型未修改。仅公开方法、代码、匿名聚合及哈希，不公开信号、向量、模板、原型、真实身份映射、权重、阈值或逐样本分数。']
 (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 (Path(__file__).parent/'README.md').write_text('# Audio-assisted enrollment template bias correction\n\n方案e4b942b。顺序：prepare.py、test_objective.py、train_correction.py（可用--fold 0/1/2独立CPU进程）、evaluate_mechanism.py、verify_replay.py、report.py。\n\n本轮完成150个500步校正器，机制gate失败，未做开发及正式认证。私有数据不随仓库提供；无数据只能运行合成测试，不能编造真实指标。\n',encoding='utf-8')
 provenance=dict(reference_embeddings_sha256=sha(CACHE/'reference_embeddings_private.npz'),reference_model_sha256=[sha(CACHE/f'reference_fold{f}_private.pt') for f in range(3)],reference_normalization_sha256=[sha(CACHE/f'normalization_fold{f}_private.npz') for f in range(3)],source_ACC_sha256=sha(SOURCE/'acc_private.npz'),Audio_cache_sha256=sha(CACHE/'acoustic_features_private.npz'),extra_ACC_cache_sha256=sha(PRIVATE/'ACC_statistics_private.npz'),R5_negative_peak_boundary_fix=True,NPZ_arrays_cached_once=True,reference_replay_CPU_threads=4,corrector_CPU_threads_per_fold=2,folds_parallel=3,raw_Audio_files_opened=0)
 (OUT/'inputs_provenance_public.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8');print('ENROLLMENT_REPORT_COMPLETE; gate=',g['passed'],flush=True)
if __name__=='__main__':main()
