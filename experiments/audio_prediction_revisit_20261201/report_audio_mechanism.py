"""Render a compact anonymous report from the four completed mechanism audits."""
import json
from pathlib import Path
from math import fsum

def mean(values):
    values=list(values)
    return fsum(values)/len(values)

folder=Path(__file__).resolve().parents[2]/'outputs/vr261203_audio_mechanism_audit'
rounds=[json.loads((folder/f'round{i}.json').read_text()) for i in range(1,5)]
a,b,c,d=rounds
fields=('FAR','FRR','EER','HTER','AUC')
def table_row(name,r):
    return '| '+name+' | '+' | '.join((f'{100*r[k]:.2f}' if k!='AUC' else f'{r[k]:.4f}') for k in fields)+' |'

lines=['# Audio 在跨词振动认证中提供了什么信息','',
       '## 协议与选择','',
       '使用相同四词注册，每人12个 ACC 窗，单个 ACC 查询。九个目标用户等权，U05 保留在竞争与冒充者池。原版为三个词折模型的集成，声学分支种子42、43、44分别评估，纯 ACC 身份主干固定。四个开发词197窗，另外11个历史查询词647窗。两套词都曾在历史工作中使用。模型、分量和注册抽样规则在各轮计算前固定。全程只在训练词使用真实 Audio。阈值按校准冒充 Q95 决定；同一查询 ROC 上的 TAR@FAR≤5% 是排序诊断量。区间按九个目标用户成组抽样，不把种子或窗口当作独立参与者。',
       '','## 第一轮：身份与时间配对','',
       '| 词池与训练监督 | FAR % | FRR % | EER % | HTER % | AUC |','|---|---:|---:|---:|---:|---:|']
for stage,title in [('dev','开发'),('history','历史')]:
    for key,name in [('ACC','纯 ACC'),('P3','正确 Audio'),('P4','同词异人 Audio'),('P5','同人同词错窗 Audio')]:
        lines.append(table_row(title+' '+name,a['summary'][stage][key]))
lines+=['','正确 Audio 相对纯 ACC 的 AUC 在开发词1/4、历史词9/11上更高。历史词池内，正确 Audio 对异人 Audio 的 EER 配对差为 −0.46 个百分点（九用户精确符号翻转未校正 p=0.0039）。开发词池差为 −0.055 个百分点，p=0.836。固定注册下正确 Audio 比同人同词错窗 Audio 的开发 FRR 低0.56个百分点，这部分差异全部来自 U08。',
        '','## 第二轮：身份均值和词均值能否解释收益','',
        '在相同纯 ACC 192维表示之后分别训练39维正则化线性预测器，拟合仅使用每折8个训练词，另外4个训练池词用于白化与模板锚点。每个用户与词的训练权重相同。目标包括完整声学描述、仅身份均值、仅词均值、去身份均值、去词均值、固定置换身份均值、ACC 的39维主成分。比较的是这个匹配容量的线性实验。直接读出原 CNN 中编码的机制需要另外验证。',
        '','| 线性目标 | 开发 AUC | 历史 AUC | 开发 EER % | 历史 EER % |','|---|---:|---:|---:|---:|']
for k in b['summary']['dev']:
    rb,rt=[b['summary'][s][k] for s in ('dev','history')]
    lines.append(f'| {k} | {rb["AUC"]:.4f} | {rt["AUC"]:.4f} | {rb["EER"]*100:.2f} | {rt["EER"]*100:.2f} |')
lines+=['','单独教每人的声学均值未复现原版 CNN 的跨词排序优势。去除身份均值在开发词降低 AUC，历史词的差异很小。',
        '','## 第三轮：哪组声学维度起作用','',
        '对原版和两种错配已训练预测器分别保留7维音高相关描述或32维低频谱描述。对每组重建白化与注册模板，分别测试恢复相同分支能量和保留原始幅度。8个随机种类掩码与目标组维数匹配，使用同一组确定随机数。此项干预测的是预测器输出中哪些维度用于评分，各分支均经全目标联合训练。',
        '','| 等能量维度，正确 Audio | 开发 EER % | 历史 EER % | 开发 AUC | 历史 AUC |','|---|---:|---:|---:|---:|']
for k in ['P3','P3_pitch7_equal','P3_low32_equal']:
    rd,rh=[c['summary'][s][k] for s in ('dev','history')]
    lines.append(f'| {k} | {100*rd["EER"]:.2f} | {100*rh["EER"]:.2f} | {rd["AUC"]:.4f} | {rh["AUC"]:.4f} |')
lines+=['','32维低频谱的 EER 在历史词优于8/8个随机32维组，在开发词优于0/8个。音高组的 EER 分别优于0/8和3/8个随机7维组（历史、开发）。本轮无法锁定单一声学分量。',
        '','## 第四轮：重抽注册窗口','',
        '在相同四词和相同录制中独立生成32套 K12 注册索引，四组共享索引和查询，分别重做校准，所有抽样均保留。下面列出正确 Audio 严格改善的抽样次数。抽样高度相关，不能用于计算32次独立实验的显著性。',
        '','| 词池与对照 | FRR 改善次数 | FAR 改善次数 | EER 改善次数 | HTER 改善次数 | AUC 改善次数 |','|---|---:|---:|---:|---:|---:|']
for s in ('dev','history'):
    for v in ('ACC','P4','P5'):
        def array(arm,k):
            return [r[k] for r in sorted(d['draws'],key=lambda r:r['draw']) if r['stage']==s and r['arm']==arm]
        wins=[]
        for k in ('FRR','FAR','EER','HTER','AUC'):
            sign=1 if k=='AUC' else -1
            wins.append(sum(sign*(i-j)>1e-12 for i,j in zip(array('P3',k),array(v,k))))
        lines.append('| '+s+' 对 '+v+' | '+' | '.join(f'{n}/32' for n in wins)+' |')
lines+=['','## 逐用户：正确配对相比异人配对','',
        '以下为第四轮跨抽样、跨声学种子的用户平均 HTER，单位为百分比。结论适用于本批已知身份及录制。','',
        '| 目标用户 | 开发正确 | 开发异人 | 历史正确 | 历史异人 |','|---|---:|---:|---:|---:|']
for uid in (1,2,3,4,6,7,8,9,10):
    values=[mean(r['HTER'] for r in d['per_user_draw'] if r['stage']==s and r['arm']==arm and r['user']==uid) for s in ('dev','history') for arm in ('P3','P4')]
    lines.append(f'| U{uid:02} | '+' | '.join(f'{100*v:.2f}' for v in values)+' |')
lines+=['','## 结论','',
        '在本批数据上，训练语音与 ACC 的说话人身份对应是目前最稳定的监督条件。与同结构同词异人错配相比，正确监督在两套查询词上的平均 HTER 均对全部32套注册抽样有利。相比纯 ACC，HTER 改善的抽样分别为26/32和27/32，AUC 改善分别为0/32和32/32。对同人同词错窗的优势较弱。窗口同步和特定频带对认证的独立贡献尚未确定。错配引入的标签冲突也会损害对照，无法把正确与错配的全部差额视为相对纯 ACC 的净增益。',
        '','预先锁定的后续复验应使用同一批身份重新佩戴后的新录制，保留纯 ACC、正确、异人和错窗四组，报告宏平均 HTER、FAR、FRR、AUC 和用户级配对差。']
(folder/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
public={f'round{i+1}':{'summary':r['summary'],'paired':r['paired']} for i,r in enumerate(rounds[:3])}
public['round4']={'draws':d['draws'],'per_user':[dict(stage=s,arm=arm,user=u,**{k:mean(v[k] for v in d['per_user_draw'] if v['stage']==s and v['arm']==arm and v['user']==u) for k in fields}) for s in ('dev','history') for arm in ('ACC','P3','P4','P5') for u in (1,2,3,4,6,7,8,9,10)]}
(folder/'summary_public.json').write_text(json.dumps(public,separators=(',',':'),allow_nan=False),encoding='utf8')
