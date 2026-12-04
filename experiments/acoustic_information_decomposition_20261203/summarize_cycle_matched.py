"""Report matched CycleGAN pilot metrics and paired user-level contrasts."""
import json
from pathlib import Path

import numpy as np

OUT=Path(__file__).resolve().parents[2]/'outputs/vr_cycle_matched_cpu'
ARMS=('ACC','no_cycle','cycle_input','cycle_path','P3')
FIELDS=('EER','FAR','FRR','HTER','AUC')


def main():
    paired=json.loads((OUT/'calibrated_summary_local.json').read_text(encoding='utf8'))
    k8=json.loads((OUT/'k8_public.json').read_text(encoding='utf8'))
    pairs=[('ACC','no_cycle'),('ACC','cycle_input'),('no_cycle','cycle_input'),
           ('cycle_input','cycle_path'),('ACC','P3')]
    other=OUT.parent/'vr261203_acoustic_information_decomposition'
    identity_rows=[]
    for seed in (42,43,44):
        saved=json.loads((other/f'cost_D12_seed{seed}_public.json').read_text(encoding='utf8'))
        identity_rows.extend(r for r in saved['rows'] if r['stage']=='history' and r['K']==8)
    results=[]
    lines=['# 原始 ACC 上的共享 CycleGAN 配对试验','',
           'CPU 轻量生成器，三训练词折。没有使用个人微调。C1 去循环损失，C2 完整损失的输入编码，'
           'C3 与 C2 共享权重并在 ACC→Audio→ACC 后编码。C0 为冻结纯 ACC；A1 为归档 Audio 声学辅助 CNN。'
           '注册和查询均只用 ACC。Audio 训练采用名义时钟匹配的低频谱，物理同步未独立验证。','',
           '下表先汇报九目标结果，U05 仍为其他目标的冒充者。K2 严格配对同词和跨词，K8 使用固定四词和双模板。','',
           '| 方法 | K2 同词 EER % | K2 跨词 EER % | K2 跨内容损失 pp | K8 EER % | K8 FAR % | K8 FRR % | K8 HTER % |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    rng=np.random.default_rng(261203)
    for size in (9,10):
        ids=[u for u in range(1,11) if size==10 or u!=5]
        draws=rng.integers(0,size,(10000,size))
        per={}
        for arm in ARMS:
            r=[x for x in paired['per_user_seed_word'] if x['stage']=='history' and x['K']==2 and x['arm']==arm]
            s=[x for x in k8['rows'] if x['arm']==arm]
            values=np.array([[np.mean([x[m] for x in r if x['user']==u]) for m in ('same','cross','gap')]+
                             [np.mean([x[m] for x in s if x['user']==u]) for m in FIELDS] for u in ids])
            assert np.isfinite(values).all()
            per[arm]=values
            row=values.mean(0)
            if size==9:
                lines.append('| '+arm+' | '+' | '.join(f'{100*v:.2f}' for v in row[:-1])+' |')
        contrasts=[]
        for a,b in pairs:
            d=per[a]-per[b]
            contrasts.append(dict(comparison=[a,b],benefit=d.mean(0).tolist(),
                                  user95=np.quantile(d[draws].mean(1),[.025,.975],axis=0).tolist()))
        identity = [[float(np.mean([r[m] for r in identity_rows if r['user']==u]))
                     for m in FIELDS] for u in ids]
        if size==9:
            lines.append('| A2 同容量纯 ACC | — | — | — | '+
                         ' | '.join(f'{100*v:.2f}' for v in np.mean(identity,axis=0)[:-1])+' |')
        results.append(dict(target_count=size,user_order=ids,per_user={k:v.tolist() for k,v in per.items()},
                            A2_K8_per_user=identity,contrasts=contrasts))
    lines.extend(['','配对差值使用基准减改动。评估 K2 同词注册和查询窗口来自同一录制；'
                   '无独立重戴复核。K8 每组用原校准池锁定阈值。'])
    (OUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (OUT/'summary_public.json').write_text(json.dumps(dict(
        ordered_metrics=['K2_same_EER','K2_cross_EER','K2_gap',*['K8_'+m for m in FIELDS]],
        stats=results,content_summary=paired['summary'],k8_protocol={k:v for k,v in k8.items() if k!='rows'}),
        ensure_ascii=False,separators=(',',':')),encoding='utf8')


if __name__=='__main__':
    main()
