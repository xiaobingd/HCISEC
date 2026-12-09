import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from threadpoolctl import threadpool_limits
root=Path(r'D:\Codex\HCISEC')
sys.path[:0]=[str(root/'work/ssh41515_runtime'),str(root/'experiments/acoustic_information_decomposition_20261203'),str(root/'work/full40_archive_20261209'),str(root/'work/legacy_cyclegan_source_20261019')]
import run_all40_registration_only as all40
# Protocol and private input cache: all model fitting data are only repeats 1-3.
ids,u,w,reg,cal,q=all40.protocol()
assert reg.shape==(10,40,3) and len(cal)==800 and len(q)==1200
assert len(np.unique(ids))==3200
with np.load(all40.replay.DATA/'paired_raw_acc_private.npz',allow_pickle=False) as source:
    roles={k:source[k] for k in ('sample_id','user','word','role')}
old_fit=all40.replay.split(roles)['fit']
with np.load(all40.cycle.OUT/'frontend_private.npz',allow_pickle=False) as front:
    np.testing.assert_array_equal(front['sample_id'],ids)
    acc=front['acc']
work=root/'work/wgan_first_four_seen40_20261209/eval_all10_private'; work.mkdir(parents=True,exist_ok=True)
out=root/'outputs/vr261209_wgan_all10_seen40'; out.mkdir(parents=True,exist_ok=True)
np.savez_compressed(work/'acc_input_private.npz',acc=acc,fit=old_fit,registration=reg.reshape(10,-1),id_sha256=np.asarray(hashlib.sha256(ids.tobytes()).hexdigest()))
checkpoint_dir=root/'checkpoints/wgan_first_four_seen40_20261209'
oldout=all40.OUT

def checkpoint_path(uid):
    p=(oldout if uid<=3 else checkpoint_dir)/f'owner{uid:02}_full_private.pt'
    assert p.is_file(),p
    return p
for uid in range(1,11):
    ck=torch.load(checkpoint_path(uid),map_location='cpu',weights_only=True)
    assert ck['owner']==uid and ck['steps']==2800
print('Verified all 10 checkpoints: 2800 updates each.',flush=True)
# Reuse the established feature extraction code without copying private weights into outputs.
infer_path=root/'work/full40_archive_20261209/infer_full40_archive.py'
infer_src=infer_path.read_text(encoding='utf-8')
infer_src=infer_src.replace('for uid in range(1,4):','for uid in range(1,11):')
infer_src=infer_src.replace('ck = torch.load(a.work/f"{mode}_u{uid:02}_gf.pt",map_location=a.device,weights_only=True)','ck = torch.load(checkpoint_path(uid),map_location=a.device,weights_only=True)')
assert 'range(1,11)' in infer_src and 'checkpoint_path(uid)' in infer_src
sys.argv=[str(infer_path),'--work',str(work),'--device','cpu','--mode','registration']
ns={'__name__':'__main__','__file__':str(infer_path),'checkpoint_path':checkpoint_path}
with threadpool_limits(4): exec(compile(infer_src,str(infer_path),'exec'),ns)
# Use the established strict 40-word scorer; expand from three owners to all ten.
eval_path=root/'work/full40_archive_20261209/evaluate_full40_archive.py'
eval_src=eval_path.read_text(encoding='utf-8')
eval_src=eval_src.replace('TARGETS = np.asarray((1,2,3))','TARGETS = np.arange(1,11)')
eval_src=eval_src.replace('np.testing.assert_array_equal(reg[:3].reshape(3,-1),new_fit)','np.testing.assert_array_equal(reg.reshape(10,-1),new_fit)')
eval_src=eval_src.replace('len(eval_idx),3','len(eval_idx),10')
assert 'TARGETS = np.arange(1,11)' in eval_src and 'reg.reshape(10,-1)' in eval_src
ens={'__name__':'strict40_all10_eval','__file__':str(eval_path)}
exec(compile(eval_src,str(eval_path),'exec'),ens)
with threadpool_limits(4):
    scores,labels,words,ncal,clean,overlap=ens['model_scores'](work,('registration',))
    scopes={'strict40':ens['score_scope'](scores['registration'],labels,words,ncal,np.arange(40))}
summary={'protocol':{'users':10,'words':40,'repetitions_per_word':8,'training_and_enrollment_repetitions':[1,2,3],'calibration_repetitions':[4,5],'query_repetitions':[6,7,8],'cycle_steps_per_user':2800,'training_pairs_per_user':120,'calibration_windows_total':800,'query_windows_total':1200},'scopes':scopes}
(out/'results_public.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
lines=['# 十人严格 40 词个人 CycleGAN 认证','',
'每人 40 个词的第 1–3 遍（120 条配对）用于个人 CycleGAN 训练并作为 K3 注册；第 4–5 遍只用于个体阈值校准；第 6–8 遍只用于查询。每个用户的模型均训练 2,800 步。纯 ACC、直接编码和循环编码使用同一批注册、校准与查询数据及同一白化原型认证后端。阈值在各目标用户校准集的冒充分数第 95 百分位锁定。双词查询按词 ID 顺序组成不重叠词对，先对两个分数取均值，再独立校准。','',
'以下是同一协议下的逐用户 FAR、FRR、EER、HTER 和 AUC；百分比指标以百分数显示，AUC 为 0–1。','']
for scope_name,groups in scopes.items():
    lines += [f'## {scope_name} 单词与双词查询','']
    for query_type,methods in groups.items():
        lines += [f'### {query_type}','', '|用户|方法|FAR|FRR|EER|HTER|AUC|','|---|---|---:|---:|---:|---:|---:|']
        for method,row in methods.items():
            for user in row['per_user']:
                lines.append(f"|U{user['user']:02}|{method}|{100*user['far']:.2f}%|{100*user['frr']:.2f}%|{100*user['eer']:.2f}%|{100*user['hter']:.2f}%|{user['auc']:.4f}|")
            macro=row['macro']
            lines.append(f"|宏平均|{method}|{100*macro['far']:.2f}%|{100*macro['frr']:.2f}%|{100*macro['eer']:.2f}%|{100*macro['hter']:.2f}%|{macro['auc']:.4f}|")
        lines.append('')
(out/'report.md').write_text('\n'.join(lines),encoding='utf-8')
print('WROTE',out/'results_public.json',out/'report.md',flush=True)
print(json.dumps({s:{q:{m:r['macro'] for m,r in ms.items()} for q,ms in qs.items()} for s,qs in scopes.items()},ensure_ascii=False),flush=True)


