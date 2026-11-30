import json
from pathlib import Path
from context import ROOT,PRIVATE,OUT,ARMS,sha

def run():
 a=json.loads((OUT/'candidate_audit_public.json').read_text());v=json.loads((OUT/'verification_public.json').read_text());assert v['status']=='PASS' and a['status']=='STOP'
 gate=dict(status='STOP_BEFORE_STUDENT_TRAINING',passed=False,reasons=a['stop_reasons'],candidate_gate_passed=False,trained_arms=[],untrained_arms=ARMS,formal_allowed=False,query_Audio_reads=0,formal_query_scores_read=0,reason='C3-C2 and C3-C4 selected Top2 overlap each exceeds predeclared 95%; preserve stopping rule unchanged')
 for name in ['development_gate_public.json','training_audit_public.json','development_results_public.json']:
  (OUT/name).write_text(json.dumps(gate,indent=2),encoding='utf-8')
 lines=['# Audio 引导的选择性困难身份学习：实际执行报告','',
  '本轮严格执行 GitHub 最新方案 06cd386e23cfc2ddb9e5b996379ab465c99526ee。完成协议锁定、1000个交叉拟合任务、声学与 CTC 教师筛选、同词异人全身份置换、合成单测和独立复核。训练前机制门槛失败，按方案停止学生训练与正式认证扩展。没有五组认证成绩，也不以旧指标填充。',
  '', '## 与上一轮的区别','',
  '上一轮在单窗口负样本中按 Audio 相似度选择困难样本；本轮使用每人两个词共4窗注册、另外两个词共4窗查询的身份任务。40条查询分别取参考 ACC 最困难的3个身份，在其中优先选择“参考本人间隔小于0.2、Audio 本人间隔大于0”的两个关系，不足时按 ACC 困难度补足。Audio 只选择关系，不作为学生距离目标，也不进入认证。',
  '', '## 数据、教师与任务','',
  '10位用户全部保留，12个训练词621个固定 ACC 窗口。三折各留出4个训练词，复用在其余8词训练1000步的冻结 ACC 参考及8词标准化。每个任务只在一个参考空间内评分，注册词与查询词互斥；1000任务按334/333/333分配三折。三个参考均为种子42，不能称作三种子结果。',
  '教师为已有39维真实声学统计（F0/周期性7维、50–490Hz低频谱形状32维）与 CTC391；只读取原12个训练词缓存。C4采用一个固定全身份无固定点置换，同词、同录制窗口序号秩匹配，样本数不等时循环复用，共70次；保留失效标记，教师无效关系回退到 ACC 规则，不删除样本。',
  '', '## 机制审计结果','', '| 指标 | 实测 |','|---|---:|',
  f"| C3 与 CTC 的 Top2 选择重合率 | {100*a['C3_top2_overlap']['C2']:.4f}% |",
  f"| C3 与错身份 Audio 的 Top2 选择重合率 | {100*a['C3_top2_overlap']['C4']:.4f}% |",
  f"| C3 与 ACC Top2 选择重合率 | {100*a['C3_top2_overlap']['C1']:.4f}% |",
  f"| 正确声学教师优先选中比例 | {100*a['priority_fraction']['C3']:.4f}% |",
  f"| 正确声学 ACC 回退比例 | {100*a['fallback_fraction']['C3']:.4f}% |",
  f"| 参考 Top3 关系间隔违规率 | {100*a['reference_top3_margin_violation_fraction']:.4f}% |",
  '', '方案预定：C3 与 C2 或 C4 的平均 Top2 重合率达到95%即停止。实测两者均超过阈值，不能绕过该门槛或将其改宽后声称完成了有效对照。所有用户均有有效候选，停止原因是监督不够有区分度，而不是数据映射失败。',
  '', '## 逐用户机制结果','', '| 用户 | 查询任务数 | 正确声学优先比例 | 与CTC重合 | 与错身份Audio重合 |','|---|---:|---:|---:|---:|']
 for r in v['per_user']:
  lines.append(f"| U{r['user']:02d} | {r['queries']} | {100*r['teacher_priority_fraction']:.2f}% | {100*r['overlap_C2']:.2f}% | {100*r['overlap_C4']:.2f}% |")
 lines+=['', '逐训练词机制统计保存在 verification_public.json 的 per_word 中。此处为任务内计数，不作为独立受试者进行显著性检验。',
  '', '## 独立复核','',
  f"独立 NumPy 复算全部1000任务的候选、优先选择与回退，检查{v['independent_selected_index_checks']}个索引；重新提取三份参考的全部621个 embedding，最大差异{v['reference_embedding_replay_max_error']}。核验8词参考训练/标准化隔离、同词异人全身份置换、窗口秩循环匹配、每任务注册/查询词互斥。合成测试确认优先选择与回退、共享并列处理及身份 hinge 梯度能到达注册和查询两端。",
  '未读取开发、注册、校准及最终查询的 Audio；未计算913个正式查询分数；没有训练 C0–C4 学生。原始数据、身份映射、描述、分数、权重和阈值不公开，创新点一与历史结果未修改。',
  '', '## 结论与下一步判断','',
  '这轮否定的是当前 Top3→Top2＋回退规则作为独立 Audio 对照的可辨识性：77.71%的关系依靠 ACC 回退，最终与 ACC/CTC/错身份选择高度重叠。声学教师有较高的本人正间隔，并不保证它选出的两个身份与其他组不同；C4在注册和查询两端使用同一个身份置换，仍保留声学内部身份区分性，其本人正间隔也可以很高。',
  '不能据此否定所有 Audio 信息，但也不能将既有52/119互补错误当成迁移收益。下一轮若继续，应事先提出能在训练词上产生有区别监督、且避免固定 hinge 快速饱和的目标，再做同词异人控制；不能降低本轮门槛、使用正式查询调参或只挑有利用户。',
  '', '上一轮三种子窗口筛选的真实负结果另见 ../vr261130_audio_crossfit_acoustic_student/report.md。本轮与其均未证明 Audio 独立提升 ACC 认证。']
 (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
 (Path(__file__).parent/'README.md').write_text('# 选择性困难身份学习\n\n方案：`docs/experiments/2026-11-30-acoustic-guided-selective-hard-identity-plan.md`，提交06cd386e。\n\n依次运行 `prepare.py`、`test_objective.py`、`verify_replay.py`。候选门槛通过才可运行 `train_development.py` 与 `evaluate_development.py`。本次真实执行停在候选门槛；训练、开发认证及正式阶段均未执行。\n\n`report.py` 汇总当前停止结果；私有缓存不随仓库发布。\n',encoding='utf-8')
 print('SELECTIVE_REPORT_COMPLETE: candidate gate failed, zero students trained')

if __name__=='__main__':run()
