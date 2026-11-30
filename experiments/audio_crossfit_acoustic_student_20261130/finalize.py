"""Aggregate matched seeds with participants, rather than repeated word pairs, as units."""
import json
import numpy as np
from context import OUT, ARMS
from evaluate_development import paired

def main():
    seeds=[42,43,44]
    data=[json.loads((OUT/f'development_{s}_results_public.json').read_text()) for s in seeds]
    verification=[json.loads((OUT/f'verification_seed{s}_public.json').read_text()) for s in seeds]
    assert all(v['status']=='PASS' for v in verification)
    rows=[r for d in data for r in d['per_fold_word_user']]
    summary=[]
    for backend in ['cosine','margin']:
        for arm in ARMS:
            rr=[r for r in rows if r['backend']==backend and r['arm']==arm]
            summary.append(dict(backend=backend,arm=arm,**{k:float(np.mean([r[k] for r in rr])) for k in ['EER','HTER','FAR','FRR','AUC']}))
    comparisons=paired(rows,'pooled_42_43_44_user_cluster')
    result=dict(status='COMPLETE_THREE_SEED_DEVELOPMENT',seeds=seeds,models=15,participants=10,fit_words=12,development_words=4,development_windows=197,K=4,
        formal913_queries_evaluated=False,independent_replay_passed=True,summary=summary,comparisons=comparisons,
        formal_expansion_gate_passed=False,interpretation='No independent ACC authentication benefit from acoustic hard-negative selection; historical development exploration, not a new blind confirmation.')
    (OUT/'three_seed_summary_public.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    labels=dict(B0='纯 ACC：CE + SupCon',B1='ACC 困难负对',B2='CTC 音素分布筛选',B3='真实 Audio 39维声学特征筛选',B4='同词异人 Audio 错配筛选')
    lines=['# 跨词交叉拟合 Audio 声学筛选：三种子学生实验','',
        '42、43、44 三个随机种子、五组方法共15个模型已完成，每个1000步。10位用户全部保留；12个训练词、4个开发词197个窗口。开发阶段每人4条注册，四个词轮换注册、校准、查询。尚未进入正式16词训练、12条注册及913查询评估。',
        '', '## 主要结果','', '以下为闭集竞争者分数归一化后，逐用户、逐折、逐种子宏平均（百分数；AUC 为0–1）。所有方法独立在校准角色锁定阈值，随后计算对应查询分数。','',
        '| 方法 | EER↓ | HTER↓ | FAR↓ | FRR↓ | AUC↑ |','|---|---:|---:|---:|---:|---:|']
    for r in summary:
        if r['backend']=='margin':
            lines.append(f"| {labels[r['arm']]} | {r['EER']*100:.4f}% | {r['HTER']*100:.4f}% | {r['FAR']*100:.4f}% | {r['FRR']*100:.4f}% | {r['AUC']:.6f} |")
    lines += ['', '## 判断与机制','',
        '真实 Audio 筛选没有超过纯 ACC，且与同词异人错配结果接近，未通过事前设置的扩展门槛。这轮不支持将其扩大为正式认证方案。',
        '交叉拟合参考模型确实修复了原先困难对全部不激活的问题，但学生同时学习全部12个训练词后，固定间隔 Triplet 很快饱和。例如42号种子真实 Audio 组：第100步激活率11.5625%，第200步0.15625%，第300至1000步各记录点均为0；第500和1000步的加权辅助梯度为0。不能把参考模型的困难度等同于学生整个训练期间持续需要的监督。',
        '此前39维 Audio 特征在 ACC 错误样本上的互补身份证据，仍然只是信息存在的证据；本轮表明当前负样本筛选损失没有把这种信息转化为 ACC 认证收益。',
        '', '## 复核与统计','',
        '15个模型均通过独立复核：匹配初始化、批次、正对和随机排序；同词异人错配保持词与有效性；抽查负对选择、重放查询分数及校准阈值、独立 ROC 指标。统计以10位用户为单位，先在词折与种子内聚合，再进行10000次用户聚类 bootstrap、1024种精确符号置换和每指标四比较 Holm 校正。完整结果见 three_seed_summary_public.json，逐用户逐词逐种子见 development_*_results_public.json。',
        '', '## 下一步','',
        '优先修复已确认的监督饱和机制，采用有持续学习信号的局部物理特征辅助目标，并保留同词异人目标错配及纯 ACC 的同预算控制。先冻结方案，再训练；不通过增大固定 Triplet 权重掩盖零梯度，也不使用913个正式查询窗口选参数。当前开发词被历史实验使用过，后续探索性改善仍需要新留出数据确认。',
        '', '私有信号、特征、权重、身份映射、阈值和逐样本分数不属于公开交付。创新点一及历史实验未修改。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps(dict(models=15,verification='PASS',formal_expansion=False)))

if __name__=='__main__':main()
