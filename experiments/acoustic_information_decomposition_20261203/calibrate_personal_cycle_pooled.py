"""Calibrate strict same-word K2 scores and evaluate mixed held query trials."""
import json
from pathlib import Path
import numpy as np

import personal_cycle_strict_sameword as experiment
from matched_k12_coverage import write_json
from operating_targets import threshold

ROOT=experiment.OUT
OUT=ROOT/'pooled'
ARMS={'ACC':'纯 ACC','shared':'共享 CycleGAN','personal':'个人 CycleGAN'}
USERS=np.arange(1,11)
SEEDS=(42,43,44)


def score_pool(folder,seed,num_words,num_queries):
    files=sorted(folder.glob(f'word*_seed{seed}_scores_private.npz'))
    assert len(files)==num_words,(folder,seed,len(files))
    data=[]
    for path in files:
        with np.load(path) as f:
            data.append({key:f[key] for key in f.files})
    pooled={name:np.concatenate([z[name] for z in data]) for name in data[0]}
    indices=pooled['queries']
    assert len(indices)==len(np.unique(indices))==num_queries
    assert np.array_equal(np.unique(pooled['query_users']),USERS)
    assert all(pooled[arm].shape==(num_queries,10) for arm in ARMS)
    return pooled


def run():
    OUT.mkdir(parents=True,exist_ok=True)
    calibration=ROOT/'calibration'
    audit=json.loads((calibration/'registration_audit_public.json').read_text())
    test_audit=json.loads((ROOT/'registration_audit_public.json').read_text())
    assert audit['query_pcm_reads']==test_audit['query_pcm_reads']==0
    with np.load(calibration/'registration_audio_private.npz') as reg_cal,np.load(ROOT/'registration_audio_private.npz') as reg_test:
        assert not np.isin(reg_cal['indices'],reg_test['indices']).any()
        registered=np.r_[reg_cal['indices'],reg_test['indices']]
    results,coverage,sizes=[],[],[]
    reference=None
    for seed in SEEDS:
        c=score_pool(calibration,seed,5,133)
        q=score_pool(ROOT,seed,11,427)
        assert not np.isin(registered,np.r_[c['queries'],q['queries']]).any()
        assert not np.isin(c['queries'],q['queries']).any()
        pair=(c['queries'],q['queries'])
        if reference is None:
            reference=pair
        assert all(np.array_equal(x,y) for x,y in zip(reference,pair))
        cy=c['query_users'][:,None]==USERS
        qy=q['query_users'][:,None]==USERS
        for arm in ARMS:
            cutoff=threshold(c[arm],c['query_users'],'far5')
            cal_far=float(np.mean(c[arm][~cy]>=cutoff))
            assert cal_far<=.05
            coverage.append(dict(seed=seed,arm=arm,calibration_FAR=cal_far))
            accepted=q[arm]>=cutoff
            for j,user in enumerate(USERS):
                genuine=qy[:,j]
                results.append(dict(seed=seed,arm=arm,user=int(user),
                    FAR=float(accepted[~genuine,j].mean()),FRR=float((~accepted[genuine,j]).mean()),
                    n_genuine=int(genuine.sum()),n_impostor=int((~genuine).sum())))
    rng=np.random.default_rng(261204)
    lines=['# 同词 K2 合并查询的校准阈值 FAR 与 FRR','',
           '在5个独立同词校准词中，注册每人每词前两窗，剩余133窗用来校准。'
           '每个方法和种子分别按十目标冒充分数池的第95分位数锁阈值。'
           '再对11个历史查询词的427窗测试。三个种子，注册、校准和测试使用相同的规则。'
           '所有查询只用 ACC。个人 CycleGAN 的注册阶段使用同窗配对 Audio。','',
           f'校准配对注册覆盖 {audit["valid"]}/{audit["total"]}。',
           '历史结果先混合所有词，再按用户和种子等权统计。九目标口径下 U05 保留为冒充者。','']
    for k in (10,9):
        selected=[i for i in USERS if k==10 or i!=5]
        lines.extend([f'## {k} 个目标用户','',
             '| 方法 | FAR | FRR | HTER |','|---|---:|---:|---:|'])
        arms={}
        for arm,label in ARMS.items():
            by_user=np.array([[np.mean([r[m] for r in results if r['user']==u and r['arm']==arm])
                               for m in ('FAR','FRR')] for u in selected])
            far,frr=by_user.mean(0)
            arms[arm]=by_user
            lines.append(f'| {label} | {far:.2%} | {frr:.2%} | {(far+frr)/2:.2%} |')
        draws=rng.integers(0,k,size=(10000,k))
        comparisons=[]
        for a,b in [('ACC','shared'),('shared','personal'),('ACC','personal')]:
            d=arms[a]-arms[b]
            d=np.column_stack([d,d.mean(1)])
            comparisons.append(dict(baseline=a,candidate=b,benefit=d.mean(0).tolist(),
                               user95=np.quantile(d[draws].mean(1),[.025,.975],axis=0).tolist()))
        sizes.append(dict(target_count=k,users=[int(i) for i in selected],
                          per_user={a:z.tolist() for a,z in arms.items()},
                          macro={a:z.mean(0).tolist() for a,z in arms.items()},comparisons=comparisons))
        lines.append('')
    (OUT/'calibrated_report.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    write_json(OUT/'calibrated_public.json',dict(metrics=['FAR','FRR'],seeds=SEEDS,
             calibration_windows=133,query_windows=427,calibration_audit=audit,achieved_calibration_FAR=coverage,
             results=sizes,per_user_seed=results))


if __name__=='__main__':
    run()
