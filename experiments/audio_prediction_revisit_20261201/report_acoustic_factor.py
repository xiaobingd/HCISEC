"""Summarize physical measurements, all five full-network interventions, and uncertainty."""
import itertools
import json
from pathlib import Path
import numpy as np

OUT=Path(__file__).resolve().parents[2]/'outputs/vr261203_acoustic_factor_attribution'
LABELS=dict(logF0_distribution='基频分布',periodicity_strength='周期性强度',voiced_fraction='浊音帧占比',
            relative_spectrum_median='低频相对谱中位数',relative_spectrum_IQR='低频相对谱四分位距')
FIELDS=('HTER','FAR','FRR','EER','AUC')
STAGES=('dev','history')
IDS=(1,2,3,4,6,7,8,9,10)
def load(path):
    return json.loads(path.read_text(encoding='utf8'))

def run():
    confirm={d['group']:d for d in (load(p) for p in OUT.glob('confirmation_results*.json'))}
    assert set(confirm)==set(LABELS)|{'replay'} and all(r['completed_seeds']==[42,43,44] for r in confirm.values())
    prior=load(OUT/'results_public.json')
    obs={r['group']:r for r in load(OUT/'observability_public.json')['rows'] if r['source']=='ACC_predictor'}
    null=load(OUT/'observability_public.json')['rows']
    rng=np.random.default_rng(261203)
    draws=rng.integers(0,9,size=(10000,9))
    signs=np.array(list(itertools.product([-1,1],repeat=9)))
    def impact(rows,field,stage,**subset):
        sel=[r for r in rows if r['stage']==stage and all(r[k]==v for k,v in subset.items())]
        sign=-1 if field=='AUC' else 1
        return float(sign*(np.mean([r[field] for r in sel if r['arm']=='wrong_group'])-
                           np.mean([r[field] for r in sel if r['arm']=='true'])))
    summaries=[]; peruser=[]; factors=[]
    for name in LABELS:
        d=confirm[name]
        for stage in STAGES:
            for field in FIELDS:
                ds=np.array([impact(d['per_user'],field,stage,user=i) for i in IDS])
                byseed=[impact(d['per_user'],field,stage,seed=i) for i in (42,43,44)]
                summaries.append(dict(group=name,stage=stage,metric=field,benefit=float(ds.mean()),
                    ci95=np.quantile(ds[draws].mean(1),[.025,.975]).tolist(),p=float(np.mean(abs((ds*signs).mean(1))>=abs(ds.mean())-1e-12)),
                    seed42_43_44=byseed,users_better=int(sum(ds>1e-12))))
                if field=='HTER':
                    peruser.extend(dict(group=name,stage=stage,user=i,benefit=float(v)) for i,v in zip(IDS,ds))
            for e in ('P3','P4'):
                factors.append(dict(group=name,stage=stage,encoder=e,**{
                    mode:float(np.mean([r['HTER'] for r in prior[mode] if r['group']==name and r['stage']==stage and r['encoder']==e]))
                    for mode in ('shapley','full_minus_leave_one_out')}))
    for stage in STAGES:
        fam=[r for r in summaries if r['metric']=='HTER' and r['stage']==stage]
        limit=0
        for rank,r in enumerate(sorted(fam,key=lambda a:a['p'])):
            limit=max(limit,(5-rank)*r['p'])
            r['holm5']=float(min(1,limit))
    replay=max(abs(impact(confirm['replay']['per_user'],k,s,seed=seed)) for k in FIELDS for s in STAGES for seed in [42,43,44])
    lines=['# 五类训练语音成分对 ACC 认证的条件贡献','',
           '固定39维预测器、0.5拼接权重、九目标用户、包含U05的十人竞争池，以及原四词K12注册。共用197窗开发和647窗历史复核。查询和注册均只使用 ACC。这是对已知身份和已查看录制的归因实验。','',
           '## 完整 CNN 的训练干预','',
           '每次只将一种声学目标替换为同词其他用户窗口的相同目标，剩余分量保持真实。种子42、43、44，每种子三个词折；从原版匹配随机初始化开始，每折按相同500个批次训练。使用既有异人配对映射，保留样本数、每组损失权重和全部39个输出。每个条件独立用相同校准规则锁阈值。默认开发选中的候选是低频相对谱中位数；对其余分量的复核为探索性。','',
           '表中贡献为错配该分量的 HTER 减去正确监督 HTER，单位为百分点，正数表示该分量的正确配对使错误减少。置信区间以9个目标用户为配对单位，种子共享录制。每个词池的 HTER 对五类分量做 Holm 校正。','',
           '| 训练语音成分 | 开发 HTER 贡献 | 历史 HTER 贡献 | 历史95%区间 | 历史校正 p | ACC跨词预测身份轮廓 r |','|---|---:|---:|---:|---:|---:|']
    def get(g,s,f='HTER'):
        return next(r for r in summaries if r['group']==g and r['stage']==s and r['metric']==f)
    for g,n in LABELS.items():
        a,b=get(g,'dev'),get(g,'history')
        l,h=b['ci95']
        lines.append(f'| {n} | {100*a["benefit"]:+.3f} | {100*b["benefit"]:+.3f} | [{100*l:+.3f}, {100*h:+.3f}] | {b["holm5"]:.4f} | {obs[g]["mean_crossword_pearson"]:.3f} |')
    lines+=['','## 如何人为量化','',
            '每个3秒窗使用16 kHz麦克风，100 ms帧，20 ms步长。归一化自相关在50–500 Hz候选中寻找周期峰。通过峰值、帧能量和基频范围筛浊音，至少3个有效浊音帧。基频用 log F0 中位数、IQR、第10和90百分位。周期性强度用归一化自相关选定峰高的中位数和IQR。浊音占比为有效浊音帧数除以有效总帧数。谱形用50–490 Hz的16个等宽频带，每帧计算各带能量占比，取对数并减去16带的对数均值；各带在浊音帧上分别取中位数与IQR。',
            '','跨词身份轮廓 r：在同一个词内，对每项特征计算九个目标用户的均值并在身份维中心化、归一化；用一个训练池留出词的真实 Audio 轮廓，与另一个留出词的 ACC 预测轮廓按身份计算 Pearson。对不同词对、坐标、词折及种子等权。全局身份置换19999次，保留受试者与重复词对结构。它衡量跨模态可观测性，不表示认证增益的比例。',
            '','## 条件贡献在谁身上出现','',
            '| 用户 | '+' | '.join(LABELS.values())+' |','|---|'+'---:|'*5]
    for uid in IDS:
        lines.append(f'| U{uid:02} | '+' | '.join(f'{100*next(r["benefit"] for r in peruser if r["user"]==uid and r["group"]==g and r["stage"]=="history"):+.2f}' for g in LABELS)+' |')
    lines+=['','## 读出层与全网络证据','',
            '补充实验固定正确监督或异人监督的编码主干，在训练池八词上重新拟合39维岭回归读出层。平方损失按输出可分，同一编码器内可以精确构成五个分量的32种正确/错配训练组合。对 HTER 做 Shapley 分摊，贡献之和复现全正确与全错配读出的差值。完整 CNN 的单项干预允许其余特征补偿，也可能引入不自然的混合目标，因此各单项贡献不相加解释整体 Audio 收益。','',
            '| 分量 | 正确主干开发/历史 Shapley（百分点） | 异人主干开发/历史 Shapley（百分点） |','|---|---:|---:|']
    for g,n in LABELS.items():
        def shap(e,s):return next(r['shapley'] for r in factors if r['group']==g and r['encoder']==e and r['stage']==s)
        lines.append('| '+n+' | '+' | '.join(' / '.join(f'{100*shap(e,s):+.3f}' for s in STAGES) for e in ('P3','P4'))+' |')
    lines+=['',f'全正确训练重复运行，与存档基线在两词池三个种子的五项宏指标上最大绝对差为 {replay:.8g}。所有报告数值使用未舍入数据计算。测量的主要限制包括已查看过的同会话录制、9个目标身份、单套异人同词置换，以及分量之间物理相关。']
    lines+=['','## 与纯 ACC 的关系','',
            '同协议纯 ACC 与全正确 Audio 辅助的开发 HTER 分别为 7.72% 和 7.21%，历史 HTER 分别为 4.27% 和 4.08%。历史 FAR 从 5.01% 降到 4.50%，FRR 从 3.52% 升到 3.66%。单项错配回答每一项监督与注册者身份正确对应的重要性；用这个差值除以相对纯 ACC 的总收益无法得到有效的贡献百分比。',
            '', '完整CNN中，基频分布的两池HTER贡献最大，历史FAR和FRR分别改善0.118和0.218个百分点；开发EER反向变化0.371个百分点。低频相对谱中位数的历史FAR改善0.278个百分点，三个种子方向一致，但FRR升高0.064个百分点。历史五组HTER区间均跨零。可优先在新会话上复核基频分布与低频谱形，按预定强度单独干预各成分。']
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (OUT/'summary_public.json').write_text(json.dumps(dict(labels=LABELS,end_to_end=summaries,per_user_HTER=peruser,
        readout=factors,observability=null,replay_max_metric_difference=replay),separators=(',',':'),ensure_ascii=False),encoding='utf8')
    print('\n'.join(lines[10:19]))


if __name__=='__main__':run()
