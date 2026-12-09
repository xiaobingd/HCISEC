"""Evaluate archived original models, with separate training-overlap and clean scopes."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

import run_all40_registration_only as all40


TARGETS = np.asarray((1,2,3))
FIELDS = ("far","frr","eer","hter")
LABELS = {"strict":"仅注册训练・40 词","historical_all":"原 350 轮・40 词（含重叠）",
          "historical_clean":"原 350 轮・未见词"}
METHODS = {"ACC":"纯 ACC","direct":"CycleGAN 直接编码","cycle":"CycleGAN 循环编码"}


def model_scores(work, modes=("historical","registration")):
    ids,u,w,reg,cal,q = all40.protocol()
    with np.load(work/"acc_input_private.npz",allow_pickle=False) as inputs:
        old_fit,new_fit = inputs["fit"],inputs["registration"]
        checksum = str(inputs["id_sha256"])
    np.testing.assert_array_equal(reg[:3].reshape(3,-1),new_fit)
    assert hashlib.sha256(ids.tobytes()).hexdigest()==checksum
    eval_idx = np.r_[cal,q]
    acc = all40.train_acc(ids,u,reg)
    white_fit = reg[:,:,0].ravel()
    white = all40.matched.pure.white_with_anchor
    train_u,train_w = u[white_fit],w[white_fit]
    baseline = white(acc[white_fit],train_u,train_w,acc)[0]
    scores = {mode:{method:np.empty((len(eval_idx),3)) for method in METHODS}
              for mode in ("historical","registration")}
    clean = np.setdiff1d(np.arange(40),np.unique(w[old_fit]))
    assert len(clean)==14
    overlap = []
    for j,owner in enumerate(TARGETS):
        overlap.append(dict(user=int(owner),train_words=int(len(np.unique(w[old_fit[j]]))),
                            query=int(np.intersect1d(old_fit[j],q).size),
                            calibration=int(np.intersect1d(old_fit[j],cal).size)))
    assert not np.intersect1d(old_fit,q[np.isin(w[q],clean)]).size
    assert not np.intersect1d(old_fit,cal[np.isin(w[cal],clean)]).size
    assert not np.intersect1d(reg,eval_idx).size
    for mode,own_fit in (("historical",old_fit),("registration",new_fit)):
        if mode not in modes:
            continue
        for j,owner in enumerate(TARGETS):
            source = work/f"{mode}_u{owner:02}_private.npz"
            with np.load(source,allow_pickle=False) as stored:
                assert str(stored["id_sha256"])==checksum and int(stored["owner"])==owner
                assert int(stored["steps"])==(4550 if mode=="historical" else 2800)
                views = {"ACC":baseline}
                for branch in ("direct","cycle"):
                    z=stored[branch]
                    assert z.shape==(3200,512) and np.isfinite(z).all()
                    scaled = all40.replay.unit(StandardScaler().fit(z[own_fit[j]]).transform(z))
                    fused = np.column_stack((acc,.5*scaled))/np.sqrt(1.25)
                    views[branch]=white(fused[white_fit],train_u,train_w,fused)[0]
            for branch,view in views.items():
                scores[mode][branch][:,j]=all40.matched.score_owner(
                    view,None,owner,np.arange(40),reg,eval_idx,w)
    return scores,u[eval_idx],w[eval_idx],len(cal),clean,overlap


def trial_groups(u,w,ncal,words,pair):
    groups,labels = [],[]
    ndev = 0
    for split,takes in ((slice(0,ncal),2),(slice(ncal,len(u)),3)):
        indices = np.arange(len(u))[split].reshape(10,40,takes)
        np.testing.assert_array_equal(u[indices],np.broadcast_to(np.arange(1,11)[:,None,None],indices.shape))
        np.testing.assert_array_equal(w[indices],np.broadcast_to(np.arange(40)[None,:,None],indices.shape))
        if pair:
            selected = indices[:,words.reshape(-1,2)].transpose(0,1,3,2).reshape(-1,2)
        else:
            selected = indices[:,words].reshape(-1,1)
        groups.append(selected)
        labels.append(u[selected[:,0]])
        if takes==2:
            ndev = len(selected)
    return np.concatenate(groups),np.concatenate(labels),ndev


def metrics(s,labels,ncal):
    results = []
    for j,owner in enumerate(TARGETS):
        actual = labels==owner
        threshold = np.nextafter(np.quantile(s[:ncal,j][~actual[:ncal]],.95,method="higher"),np.inf)
        row = all40.replay.metrics(s[ncal:,j],actual[ncal:],threshold)
        row.update(user=int(owner))
        results.append(row)
    return dict(per_user=results,macro={k:float(np.mean([row[k] for row in results])) for k in (*FIELDS,"auc")})


def score_scope(branches,u,w,ncal,words):
    result = {}
    for name,pair in (("single",False),("double",True)):
        indices,labels,n = trial_groups(u,w,ncal,words,pair)
        result[name] = {method:metrics(s[indices].mean(1),labels,n) for method,s in branches.items()}
    return result


def write_report(out,result):
    lines = [
        "# U01–U03 个人 CycleGAN 的 40 词同词认证",
        "",
        "三名目标均面对其余九个冒充者。沿用真实 ACC K3 注册、同一白化原型后端、个人阈值"
        "（校准冒充分数第 95 百分位）和固定 0.5 的 CycleGAN 特征拼接权重。"
        "两套生成器使用相同结构，纯 ACC 编码器用全部十人的第 1–3 遍注册录制训练。",
        "",
        "原 350 轮权重每人训练过 26 个词，对应的 78 条本人查询和 52 条校准已参与过原模型训练。"
        "因此原权重同时报告含重叠的 40 词回放及完全排除其训练词的 14 词评估。"
        "严格 40 词使用另一批 350 轮、2,800 次更新的个人权重，每轮只读取每个人前 3 遍的 120 条配对。"
        "第 4–5 遍校准，第 6–8 遍查询。",
        "",
        "双词以每个评估范围内的词 ID 递增顺序作不重叠配对，将同一人同一遍的两个分数平均后独立校准。"
        "40 词每名目标有 120 次本人单词查询或 60 次本人双词查询。14 词分别为 42 或 21 次。",
        "",
        "| 范围 | 查询 | 方法 | FAR | FRR | EER | HTER |",
        "|---|---|---|---:|---:|---:|---:|",
    ]
    def add(fields,row):
        values = [f"{100*row[k]:.2f}%" for k in FIELDS]
        lines.append("| "+" | ".join([*fields,*values])+" |")
    for scope,content in result["scopes"].items():
        for query,evaluations in content.items():
            for branch,row in evaluations.items():
                add([LABELS[scope],"单词" if query=="single" else "双词",METHODS[branch]],row["macro"])
    for scope,content in result["scopes"].items():
        lines += ["",f"## {LABELS[scope]}逐用户","",
                  "| 查询 | 用户 | 方法 | FAR | FRR | EER | HTER |","|---|---|---|---:|---:|---:|---:|"]
        for query,evaluations in content.items():
            for i in range(3):
                for branch,row in evaluations.items():
                    add(["单词" if query=="single" else "双词",f"U{i+1:02}",METHODS[branch]],row["per_user"][i])
    lines += ["","双词使用两段独立录制的分数。全部结果来自历史数据，尚无连续双词录制或跨佩戴确认。"]
    (out/"report.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--work",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    with threadpool_limits(3):
        scores,u,w,ncal,clean,overlap = model_scores(args.work)
    assert ncal==800 and len(u)==2000
    result = dict(held_words=clean.tolist(),training_overlap=overlap,scopes={
        "strict":score_scope(scores["registration"],u,w,ncal,np.arange(40)),
        "historical_clean":score_scope(scores["historical"],u,w,ncal,clean),
        "historical_all":score_scope(scores["historical"],u,w,ncal,np.arange(40)),
    })
    differences = {}
    for i,uid in enumerate(TARGETS):
        path = all40.OUT / f"u{uid:02}_all_methods_public.json"
        archived = json.loads(path.read_text(encoding="utf-8"))["results"]
        differences[str(uid)] = {
            arm: {k:result["scopes"]["strict"]["single"][arm]["per_user"][i][k]-archived[arm][k]
                  for k in FIELDS}
            for arm in METHODS
        }
    result["delta_vs_archived_strict_single"] = differences
    args.out.mkdir(parents=True,exist_ok=True)
    (args.out/"results_public.json").write_text(json.dumps(result,indent=2),encoding="utf-8")
    write_report(args.out,result)
    print(json.dumps({key:{k:{arm:r["macro"] for arm,r in methods.items()} for k,methods in value.items()}
                      for key,value in result["scopes"].items()}),flush=True)


if __name__=="__main__":
    main()

