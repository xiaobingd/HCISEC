"""Report the matched four-condition CycleGAN and Audio fusion comparison."""
import json
from pathlib import Path
import numpy as np

OUTPUT = Path(__file__).resolve().parents[2]/'outputs/vr_cycle_audio_joint'
ARMS = {'ACC':'纯 ACC', 'cycle_input':'ACC + CycleGAN 输入编码',
        'P3':'ACC + Audio 声学辅助', 'joint':'ACC + CycleGAN + Audio'}
FIELDS = ('EER','FAR','FRR','HTER','AUC')


def run():
    pair = json.loads((OUTPUT/'calibrated_summary_local.json').read_text(encoding='utf8'))
    k8 = json.loads((OUTPUT/'k8_public.json').read_text(encoding='utf8'))
    baseline = json.loads((OUTPUT.parent/'vr_cycle_matched_cpu/k8_public.json').read_text(encoding='utf8'))
    old_scores = {(r['arm'],r['seed'],r['user']):r for r in baseline['rows']}
    for r in k8['rows']:
        if r['arm']!='joint':
            before=old_scores[r['arm'],r['seed'],r['user']]
            np.testing.assert_allclose([r[m] for m in FIELDS],[before[m] for m in FIELDS],atol=1e-10,rtol=0)
    assert len(k8['rows'])==120
    assert k8['queries']==647 and k8['calibration']==233
    rng=np.random.default_rng(261203)
    summary=[]
    lines=['# 同协议比较 CycleGAN、Audio 与联合特征','',
           '复用三个种子的冻结权重，注册和查询始终使用 ACC。纯 ACC、CycleGAN 单分支和 Audio 单分支'
           '的全部 K8 宏指标逐用户逐种子复核。单分支权重 0.5，联合组两个 L2 归一化分支各为 0.5/√2，'
           '对拼接向量重新使用同一白化与评分规则。K2 同词和跨词共享427个历史查询窗，K8为固定四词双模板647窗。'
           '每组使用同一独立校准池并按5% FAR规则分别锁阈值。K2严格同词来自同一录制的不同窗口。','']
    for size in (10,9):
        lines.extend([f'## {size} 个目标用户','',
              '| 方法 | K2 同词 EER | K2 跨词 EER | K2 跨内容损失 | K8 FAR | K8 FRR | K8 HTER | K8 EER |',
              '|---|---:|---:|---:|---:|---:|---:|---:|'])
        ids=list(range(1,11)) if size==10 else [1,2,3,4,6,7,8,9,10]
        draws=rng.integers(0,size,(10000,size))
        per_user={}
        for arm,label in ARMS.items():
            primary=[r for r in pair['per_user_seed_word'] if r['arm']==arm and r['K']==2 and r['stage']=='history']
            operational=[r for r in k8['rows'] if r['arm']==arm]
            z=np.array([[np.mean([r[m] for r in primary if r['user']==u]) for m in ('same','cross','gap')]+
                        [np.mean([r[m] for r in operational if r['user']==u]) for m in FIELDS] for u in ids])
            assert np.isfinite(z).all()
            per_user[arm]=z
            a,b,c,e,f,g,h,_=z.mean(0)
            lines.append(f'| {label} | {100*a:.2f}% | {100*b:.2f}% | {100*c:.2f} pp | {100*f:.2f}% | {100*g:.2f}% | {100*h:.2f}% | {100*e:.2f}% |')
        comparisons=[]
        for base in ('ACC','cycle_input','P3'):
            delta=per_user[base]-per_user['joint']
            comparisons.append(dict(base=base,benefit=delta.mean(0).tolist(),
                                user95=np.quantile(delta[draws].mean(1),[.025,.975],axis=0).tolist()))
        d=comparisons[-1]
        lines.extend(['',f'联合组相对于 Audio 的 K2 跨词 EER 收益为 {100*d["benefit"][1]:+.3f} 个百分点，'
                      f'K8 HTER 收益为 {100*d["benefit"][6]:+.3f} 个百分点。正值表示联合组的误差更低。',''])
        summary.append(dict(target_count=size,users=ids,per_user={k:v.tolist() for k,v in per_user.items()},
                            contrasts=comparisons))
    (OUTPUT/'report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    (OUTPUT/'summary_public.json').write_text(json.dumps(dict(
        metrics=['K2_same_EER','K2_cross_EER','K2_content_gap',*['K8_'+m for m in FIELDS]],
        summary=summary,secondary_evaluation=pair['summary'],k8_per_seed_user=k8['rows'],
        control_replay='all three frozen controls reproduce the previous K8 metrics'),
        ensure_ascii=False,separators=(',',':')),encoding='utf8')


if __name__=='__main__':
    run()
