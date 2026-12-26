r"""Step15-13   双重体积控制，独立脚本，PyCharm 直接运行。
使用 Step15-12 已保存的训练集 OOF，不训练模型，不读取验证或测试预测。
依赖 numpy、pandas、matplotlib。M=1 是医生高可疑评分，B=0 低可疑。
A. 对每一查询只从相近体积的同一参考库取 5 位不同患者，每票 1/5。
B. 评价时仅比较原同折、不同患者的 M 与 B 查询，限制体积比；另平衡大小方向。
本次为探索性分析，评分为可疑度而非病理真值。结果自动写入 H 盘新目录。
"""
import hashlib
import json
import time
from datetime import datetime
from math import comb
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT=Path(r"H:\LIDC-IDRI-H1")
RUN12=None  # 多次通过时，填 Path(r"H:\...\12_matched_retrieval\时间戳")
OUTPUT=ROOT/"step15"/"13_double_size_control"
K=5
SEED=42
BOOT=2000
MAIN=125                 # 比值的百分数，125 表示最大体积/最小体积 <= 1.25
LIMITS=[110,125,150,200]
FOLDS=[1,2,3,4,5]
RULE="nearest_volume"
KEYS=["texture","volume","CT","random"]
REFS=["volume_lr","texture_lr","TGRA"]
METHODS=KEYS+["random_expected"]+REFS+["size_order"]
CONTRASTS=[("texture","volume"),("texture","CT"),("texture","random_expected"),
           ("texture","random"),("volume","random_expected"),("CT","volume"),
           ("texture","size_order"),("texture","volume_lr"),("texture","texture_lr"),
           ("TGRA","texture"),("TGRA","texture_lr"),("texture_lr","volume_lr")]
SCORES=["ordinary","balanced","M_larger","M_smaller","equal_volume"]
FILE_ENCODING="utf-8-sig"


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as file:
        for chunk in iter(lambda:file.read(1024*1024),b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return pd.read_csv(path,encoding=FILE_ENCODING,keep_default_na=False,
                       dtype={"patient_id":str,"nodule_id":str,"query_nodule_id":str,
                              "query_patient_id":str,"neighbor_patient_id":str,"neighbor_nodule_id":str,
                              "candidate_patient_id":str,"candidate_nodule_id":str,
                              "M_id":str,"B_id":str})


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def audit_passed(meta):
    return (meta.get("status")=="passed" and meta.get("experiment")=="Step15-12"
            and meta.get("scope")=="train_oof" and meta.get("patients")==370
            and meta.get("nodules")==589 and meta.get("patient_overlap")==0
            and meta.get("main_ratio")==1.25 and meta.get("k")==K)


def inputs():
    source=RUN12
    if not source:
        choices=[p.parent for p in (ROOT/"step15"/"12_matched_retrieval").glob("*/audit.json") if audit_passed(load(p))]
        check(len(choices)==1,f"请在脚本顶部手动填写 RUN12，已通过的候选目录 {choices}")
        source=choices[0]
    source=Path(source)
    a=load(source/"audit.json")
    check(audit_passed(a),"Step15-12 未通过审核或实验范围不符")
    print(f"[1/5] 读取 {source}",flush=True)
    history={Path(p):h for p,h in a["input_sha256"].items()}
    versions={}
    def track(file):
        file=Path(file)
        now=sha(file)
        check(now==history.get(file,now),f"上游文件在 Step15-12 后有变动 {file}")
        versions[file]=now
        return file
    def locate(name,step):
        files=[p for p in history if p.name==name and any(k.startswith(step+"_") for k in p.parts)]
        check(len(files)==1,f"历史文件无法唯一定位 {step} {name}，候选 {files}")
        return track(files[0])
    def local(name):
        return track(source/name)
    def table(name):
        df=read(local(name+".csv"))
        check(len(df)==a["rows"][name],f"{name} 行数与历史审核不符")
        return df
    local("audit.json")
    upstream=Path(a["source"])
    check(load(track(upstream/"audit.json"))["status"]=="passed","Step15-11 审核未通过")
    d=read(track(upstream/"predictions.csv"))
    tr=read(locate("train.csv","step3")).set_index("nodule_id")
    check(len(d)==589 and d.nodule_id.is_unique and d.nodule_id.ne("").all()
          and d.patient_id.ne("").all() and d.patient_id.nunique()==370
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and set(d.heldout_fold)==set(FOLDS) and set(d.label)=={0,1} and d.label.sum()==285
          and d.groupby("heldout_fold").label.nunique().eq(2).all() and d.volume_mm3.gt(0).all()
          and d.volume_mm3.mod(1).eq(0).all() and tr.index.is_unique and set(d.nodule_id)==set(tr.index),
          "训练样本、标签、体积或分折异常")
    d=d.sort_values("nodule_id").reset_index(drop=True)
    d["volume_mm3"]=d.volume_mm3.astype(np.int64)
    ref=d.set_index("nodule_id")
    tr=tr.reindex(ref.index)
    check(tr.split.eq("train").all() and tr.patient_id.eq(ref.patient_id).all() and tr.label.eq(ref.label).all()
          and tr.resampled_mask_voxels.eq(ref.volume_mm3).all(),"训练病例清单或体积校验不符")
    all_scores=table("predictions")
    rules=all_scores.rule.unique()
    check(RULE in rules and len(rules)==2 and len(set(all_scores.ratio_limit))==4
          and not all_scores.duplicated(["nodule_id","rule","ratio_limit"]).any(),"预测票型或范围覆盖错误")
    check(set(np.round(all_scores.ratio_limit*100).astype(int))==set(LIMITS),"候选范围变动")
    for col in ["patient_id","label","volume_mm3","heldout_fold"]:
        check(all_scores.nodule_id.map(ref[col]).eq(all_scores[col]).all(),f"查询身份错位 {col}")
    for method in REFS:
        check(np.allclose(all_scores.nodule_id.map(ref[method]),all_scores[method],atol=1e-12,rtol=0),
              f"旧预测不一致 {method}")
    check(all(all_scores[k].between(0,1).all() for k in METHODS if k!="size_order")
          and all(np.allclose(all_scores[k]*K,np.round(all_scores[k]*K)) for k in KEYS),"分数或等票值异常")
    c=table("candidates")
    check(len(c)==len(d)*4 and not c.duplicated(["ratio_limit","nodule_id"]).any()
          and c.eligible.eq(c.eligible_patients>=K).all(),"候选覆盖表异常")
    ratios=c.ratio_limit.to_numpy()
    passes={}
    for pct in LIMITS:
        sub=c[np.isclose(ratios,pct/100)]
        check(set(sub.nodule_id)==set(d.nodule_id),"候选结节覆盖缺失")
        allowed=set(sub.loc[sub.eligible==1,"nodule_id"])
        passes[pct]=allowed
        for rule in rules:
            one=all_scores[(all_scores.rule==rule)&(all_scores.ratio_limit==pct/100)]
            check(set(one.nodule_id)==allowed and len(one)==len(allowed),"各方法可评估结节不一致")
    check(all(passes[u]<=passes[v] for u,v in zip(LIMITS,LIMITS[1:])),"覆盖随范围扩大反而减少")
    for file in ("fold_audit","method_scores","primary"):
        table(file)
    fold_a=read(source/"fold_audit.csv")
    check(set(fold_a.fold)==set(FOLDS) and len(fold_a)==5 and fold_a.patients_in_bank_and_holdout.eq(0).all()
          and fold_a.kept_features.eq(56).all(),"旧折库患者混入或纹理字段不符")
    links=table("neighbors")
    q,n=links.query_nodule_id,links.neighbor_nodule_id
    check(len(links)==len(all_scores)*len(KEYS)*K and set(links.method)==set(KEYS)
          and q.isin(ref.index).all() and n.isin(ref.index).all() and q.map(ref.patient_id).eq(links.query_patient_id).all()
          and n.map(ref.patient_id).eq(links.neighbor_patient_id).all()
          and n.map(ref.label).eq(links.neighbor_label).all()
          and q.map(ref.heldout_fold).eq(links.heldout_fold).all() and n.map(ref.heldout_fold).eq(links.neighbor_fold).all()
          and links.heldout_fold.ne(links.neighbor_fold).all() and links.query_patient_id.ne(links.neighbor_patient_id).all()
          and links["rank"].isin(range(1,K+1)).all()
          and (links.weight==1/K).all() and not links.duplicated(["rule","ratio_limit","query_nodule_id","method","rank"]).any(),
          "近邻分折、患者隔离、标签或投票审核失败")
    hi=np.maximum(q.map(ref.volume_mm3),n.map(ref.volume_mm3))
    lo=np.minimum(q.map(ref.volume_mm3),n.map(ref.volume_mm3))
    check((hi*100<=np.rint(links.ratio_limit*100)*lo).all(),"某个检索近邻超出候选体积范围")
    ix=["rule","ratio_limit","query_nodule_id"]
    score_table=all_scores.rename(columns={"nodule_id":"query_nodule_id"}).set_index(ix).sort_index()
    for key in KEYS:
        g=links[links.method==key].groupby(ix)
        check(score_table.index.equals(g.size().index) and g.size().eq(K).all()
              and g.neighbor_patient_id.nunique().eq(K).all() and
              np.allclose(g.neighbor_label.mean(),score_table[key],atol=1e-12,rtol=0),f"{key} 等票重算失败")
    banks=table("candidate_bank_125")
    chosen=banks[banks.rule==RULE]
    check(not chosen.duplicated(["query_nodule_id","candidate_patient_id"]).any()
          and set(chosen.query_nodule_id)==passes[MAIN]
          and chosen.query_nodule_id.map(ref.heldout_fold).eq(chosen.heldout_fold).all()
          and chosen.candidate_nodule_id.map(ref.heldout_fold).ne(chosen.heldout_fold).all()
          and chosen.candidate_nodule_id.map(ref.patient_id).eq(chosen.candidate_patient_id).all(),
          "主候选库覆盖或身份错误")
    counts=chosen.groupby("query_nodule_id").size()
    chosen_main=all_scores[(all_scores.ratio_limit==MAIN/100)&(all_scores.rule==RULE)].set_index("nodule_id")
    check(counts.reindex(chosen_main.index).eq(chosen_main.eligible_patients).all(),"患者库代表人数不符")
    used=links[(links.ratio_limit==MAIN/100)&(links.rule==RULE)]
    check(set(zip(used.query_nodule_id,used.neighbor_nodule_id))<=set(zip(chosen.query_nodule_id,chosen.candidate_nodule_id)),
          "主比较出现候选库外近邻")
    # 所有查询同样的体积筛选，并检查缺少近邻时没有按查询放宽体积限制。
    sizes=d.volume_mm3.to_numpy()
    pat=d.patient_id.to_numpy()
    fold=d.heldout_fold.to_numpy()
    for pct in LIMITS:
        eligible=c[c.ratio_limit==pct/100].set_index("nodule_id").reindex(d.nodule_id)
        near=np.maximum.outer(sizes,sizes)*100<=pct*np.minimum.outer(sizes,sizes)
        mask=near&(fold[:,None]!=fold[None,:])
        check(np.array_equal(mask.sum(axis=1),eligible.eligible_nodules)
              and np.array_equal([len(set(pat[z])) for z in mask],eligible.eligible_patients),
              f"体积比 {pct/100} 候选清单复核失败")
        if pct==MAIN:
            for qid,part in chosen.groupby("query_nodule_id"):
                ind=ref.index.get_loc(qid)
                valid=ref[mask[ind]]
                gap=np.abs(np.log(valid.volume_mm3/sizes[ind])).groupby(valid.patient_id).min()
                check(set(gap.index)==set(part.candidate_patient_id)
                      and np.allclose(gap.loc[part.candidate_patient_id],
                                      abs(np.log(part.candidate_nodule_id.map(ref.volume_mm3)/sizes[ind])),
                                      atol=1e-11,rtol=0),"主候选库患者代表异常")
    # 用完整候选库中代表病例的标签独立复核随机对照。
    majority=chosen.candidate_nodule_id.map(ref.label).groupby(chosen.query_nodule_id).sum()
    check(majority.reindex(chosen_main.index).eq(chosen_main.eligible_M_representatives).all(),
          "随机期望票数复核失败")
    for key,part in all_scores.groupby(["rule","ratio_limit"]):
        size=part.eligible_patients.to_numpy(dtype=int)
        high=part.eligible_M_representatives.to_numpy(dtype=int)
        pm=np.array([[comb(h,k)*comb(m-h,K-k)/comb(m,K) for k in range(K+1)]
                     for m,h in zip(size,high)])
        check(np.allclose(pm,part[[f"random_p{k}" for k in range(K+1)]],rtol=0,atol=1e-12)
              and np.allclose(pm @ (np.arange(K+1)/K),part.random_expected,rtol=0,atol=1e-12),
              f"随机检索概率分布不一致 {key}")
    prev=read(source/"method_scores.csv")
    check(len(passes[MAIN])==a["coverage"]["eligible_nodules"],"历史有效结节数异常")
    print(f"[1/5] 训练集 {len(d)} 个结节，{d.patient_id.nunique()} 位患者。共 {len(links):,} 条检索记录。",flush=True)
    return d,all_scores,passes,source,versions,prev,rules


def patient_draws(d):
    rng=np.random.default_rng(SEED)
    patients,idx=np.unique(d.patient_id.to_numpy(),return_inverse=True)
    fold=d.groupby("patient_id").heldout_fold.first().reindex(patients).to_numpy()
    counts=np.zeros((BOOT,len(patients)),np.int32)
    for f in FOLDS:
        mask=fold==f
        n=int(mask.sum())
        counts[:,mask]=rng.multinomial(n,np.full(n,1/n),size=BOOT)
    check((counts.sum(axis=1)==len(patients)).all(),"患者重采样异常")
    return counts[:,idx]


def make_plan(part):
    # 同一折、不同患者、高评分在前。所有方法共用完全相同的查询对。
    label=part.label.to_numpy()
    f=part.heldout_fold.to_numpy(dtype=int)
    patient=part.patient_id.to_numpy()
    i,j=np.where((label[:,None]==1)&(label[None,:]==0)&(f[:,None]==f[None,:])&
                 (patient[:,None]!=patient[None,:]))
    size=part.volume_mm3.to_numpy(np.int64)
    vi,vj=size[i],size[j]
    idx=part.index.to_numpy()
    votes=part[[f"random_p{k}" for k in range(6)]].to_numpy()
    win=np.greater.outer(np.arange(6),np.arange(6)).astype(float)+.5*np.eye(6)
    mat=np.empty((len(i),len(METHODS)))
    for k,m in enumerate(METHODS):
        if m=="random_expected":
            # 先计算一次随机五票的期望排序得分，不对期望分数直接排序。
            mat[:,k]=((votes[i]@win)*votes[j]).sum(axis=1)
        else:
            score=part["volume_mm3" if m=="size_order" else m].to_numpy()
            mat[:,k]=(score[i]>score[j]).astype(float)+.5*(score[i]==score[j])
    check(np.isfinite(mat).all() and ((mat>=-1e-12)&(mat<=1+1e-12)).all(),"结节对得分无效")
    return dict(i=idx[i],j=idx[j],f=f[i],hi=vi,lo=vj,direction=np.sign(vi-vj),score=mat)


def interval(a):
    keep=np.asarray(a)[np.isfinite(a)]
    if len(keep)<.95*BOOT:
        return np.nan,np.nan
    return tuple(np.percentile(keep,[2.5,97.5]))


def draw_stats(plan,mask,weights,balanced):
    """按折和方向累计。每轮患者抽样对所有方法共用。在每折内将大/小方向权重压到相等。
    两侧各取 min(n+, n-) 等效权重，同体积原权保留，缺少一侧的折只保留同体积结节对。
    """
    fc,dr=plan["f"][mask],plan["direction"][mask]
    i,j=plan["i"][mask],plan["j"][mask]
    credit=plan["score"][mask]
    count=len(weights)
    score=np.full((count,len(METHODS)),np.nan)
    total=np.zeros(count)
    if not len(i):
        return score,total
    ix=[]
    for f in FOLDS:
        sections=[np.flatnonzero((fc==f)&(dr==k)) for k in (1,-1,0)]
        ix.append(sections)
    for first in range(0,count,50):
        last=min(count,first+50)
        w=weights[first:last]
        wt=(w[:,i]*w[:,j]).astype(float)
        if balanced:
            for larger,smaller,_ in ix:
                a,b=wt[:,larger].sum(axis=1),wt[:,smaller].sum(axis=1)
                shared=np.minimum(a,b)
                for ids,den in [(larger,a),(smaller,b)]:
                    scale=np.divide(shared,den,out=np.zeros_like(shared),where=den>0)
                    wt[:,ids]*=scale[:,None]
        den=wt.sum(axis=1)
        num=np.einsum("bi,ik->bk",wt,credit,optimize=False)
        score[first:last]=np.divide(num,den[:,None],out=np.full_like(num,np.nan),where=den[:,None]>0)
        total[first:last]=den
    return score,total


def balance_weights(f,sign):
    w=np.ones(len(f),float)
    for k in FOLDS:
        pos=(f==k)&(sign==1)
        neg=(f==k)&(sign==-1)
        m=min(pos.sum(),neg.sum())
        if pos.any():
            w[pos]=m/pos.sum()
        if neg.any():
            w[neg]=m/neg.sum()
    return w

def replay(d,old):
    # 从原投票逐折复算 Step15-12 的同折 AUC，包括上一步保留的同患者对。
    y=d.label.to_numpy()
    f=d.heldout_fold.to_numpy()
    i,j=np.where((y[:,None]==1)&(y[None,:]==0)&(f[:,None]==f[None,:]))
    rec={}
    table=old[(old.rule==RULE)&(old.scope=="eligible")&(old.fold==0)&(old.ratio_limit==MAIN/100)].set_index("method")
    for key in KEYS+REFS:
        v=d[key].to_numpy()
        obs=float(((v[i]>v[j])+.5*(v[i]==v[j])).mean())
        check(abs(obs-table.loc[key,"auc"])<1e-10 and len(i)==table.loc[key,"pairs"],
              f"Step15-12 主实验 AUC 无法复算 {key}")
        rec[key]=obs
    rec["pairs"]=len(i)
    print(f"[2/5] 还原 Step15-12，{len(i):,} 对，纹理减体积 {rec['texture']-rec['volume']:+.6f}",flush=True)
    return rec


def analyze(d,raw,eligible,old):
    # 先固定全部查询，四种大小上限、四种方法都使用同一份结节名单。
    start=time.monotonic()
    weights=patient_draws(d)
    common=set.intersection(*(eligible[t] for t in LIMITS))
    plans={}
    for (rule,r),g in raw.groupby(["rule","ratio_limit"]):
        pct=round(r*100)
        cohort=d[d.nodule_id.isin(g.nodule_id)]
        sub=g.set_index("nodule_id").loc[cohort.nodule_id].reset_index()
        sub.index=cohort.index
        plans[rule,pct]=make_plan(sub)
    check(len(plans)==8,"缺少某个规则的候选范围预测")
    refmain=raw[(raw.rule==RULE)&(raw.ratio_limit==MAIN/100)]
    reproduced=replay(refmain,old)
    v=d.volume_mm3.to_numpy()
    f=d.heldout_fold.to_numpy()
    y=d.label.to_numpy()
    patients=d.patient_id.to_numpy()
    a,b=np.where((y[:,None]==1)&(y[None,:]==0)&(f[:,None]==f[None,:])&
                 (patients[:,None]!=patients[None,:]))
    possible=np.maximum(v[a],v[b])*100<=MAIN*np.minimum(v[a],v[b])
    check(possible.sum()==751,"Step15-11 不同患者体积接近的 751 对未复现")
    all_ids=np.flatnonzero(possible)
    allpairs=set(zip(a[all_ids],b[all_ids]))
    which=d.nodule_id.isin(eligible[MAIN]).to_numpy()
    expected={(h,k) for h,k in allpairs if which[h] and which[k]}
    loss=[]
    for h,k in sorted(allpairs):
        if (h,k) not in expected:
            loss.append(dict(fold=f[h],M_id=d.nodule_id.iloc[h],B_id=d.nodule_id.iloc[k],
                             M_included=which[h],B_included=which[k]))
    cases=[("main",RULE,MAIN,MAIN,False)]
    cases.extend(("query_sensitivity",RULE,MAIN,t,False) for t in LIMITS if t!=MAIN)
    cases.extend(("bank_sensitivity",RULE,t,MAIN,True) for t in LIMITS)
    alt=next(k for k in raw.rule.unique() if k!=RULE)
    cases.append(("patient_representative",alt,MAIN,MAIN,False))
    cases.append(("fixed_both",RULE,MAIN,MAIN,True))
    score_rows,comparisons,coverage,folds,omit,details=[],[],[],[],[],[]
    boot_table=dict(draw=np.arange(1,BOOT+1))
    mainpair=None
    for order,(title,rule,bank_limit,pair_limit,fixed) in enumerate(cases,1):
        tag=title+"_"+str(bank_limit)+"_"+str(pair_limit)
        plan=plans[rule,bank_limit]
        i,j=plan["i"],plan["j"]
        m,b=plan["hi"],plan["lo"]
        mask=np.maximum(m,b)*100<=pair_limit*np.minimum(m,b)
        query=d.nodule_id.isin(common if fixed else eligible[bank_limit]).to_numpy()
        mask &= query[i]&query[j]
        spec=dict(analysis=tag,rule=rule,bank_limit=bank_limit/100,pair_limit=pair_limit/100,
                  common_queries=int(fixed),eligible_queries=int(query.sum()),eligible_patients=len(set(patients[query])))
        idx=np.flatnonzero(mask)
        fm=plan["f"][mask]
        dr=plan["direction"][mask]
        hits=plan["score"][mask]
        vi,vj=m[mask],b[mask]
        pos,neg=i[mask],j[mask]
        check((patients[pos]!=patients[neg]).all() and (f[pos]==f[neg]).all()
              and (y[pos]==1).all() and (y[neg]==0).all(),"实际配对患者或标签异常")
        if title=="main":
            check(set(zip(pos,neg))==expected and len(pos)==len(expected) and len(pos)>0,"主评价病例对覆盖失败")
            mainpair=pd.DataFrame(dict(heldout_fold=fm,M_id=d.nodule_id.to_numpy()[pos],B_id=d.nodule_id.to_numpy()[neg],
                          M_patient=patients[pos],B_patient=patients[neg],M_volume_mm3=vi,B_volume_mm3=vj,
                          volume_ratio=np.maximum(vi,vj)/np.minimum(vi,vj),direction=dr,
                          balanced_weight=balance_weights(fm,dr)))
            for k,method in enumerate(METHODS):
                mainpair[method]=hits[:,k]
            freq=np.bincount(np.r_[pos,neg],minlength=len(d))
            cases_table=d.copy()
            cases_table["eligible"]=query.astype(int)
            cases_table["pair_count"]=freq
            cases_table["participates"]=(freq>0).astype(int)
            cases_table["reason"]=np.select([~query,freq==0],["bank_under_5","no_distinct_opposite_match"],default="included")
        # 每个分析的主分母、方向计数和患者数。折号 0=所有折。
        for fold in [0]+FOLDS:
            keep=fm==fold if fold else np.ones(len(fm),bool)
            ii,jj=pos[keep],neg[keep]
            nodes=np.unique(np.r_[ii,jj])
            subset=(query & (f==fold)) if fold else query
            coverage.append(dict(**spec,fold=fold,pairs=len(ii),M_larger=int((dr[keep]==1).sum()),
                            M_smaller=int((dr[keep]==-1).sum()),equal_volume=int((dr[keep]==0).sum()),
                            M_nodules=len(set(ii)),B_nodules=len(set(jj)),M_patients=len(set(patients[ii])),
                            B_patients=len(set(patients[jj])),nodules=len(nodes),patients=len(set(patients[nodes])),
                            queries_in_fold=int(subset.sum()),query_patients_in_fold=len(set(patients[subset])),
                            same_patient_pairs=0,median_ratio=np.median(np.maximum(vi[keep],vj[keep])/np.minimum(vi[keep],vj[keep]))
                            if keep.any() else np.nan))
        if not len(idx):
            print(f"[3/5] {tag} 无有效结节对，仅记录覆盖",flush=True)
            continue
        masks={"ordinary":np.ones(len(mask),bool),"balanced":np.ones(len(mask),bool),
               "M_larger":plan["direction"]==1,"M_smaller":plan["direction"]==-1,
               "equal_volume":plan["direction"]==0}
        for mode,extra in masks.items():
            if title!="main" and mode not in ["ordinary","balanced"]:
                continue
            use=mask & extra
            if not use.any():
                continue
            frac=plan["score"][use]
            kfold=plan["f"][use]
            sign=plan["direction"][use]
            ip,jp=i[use],j[use]
            bal=mode=="balanced"
            weight=balance_weights(kfold,sign) if bal else np.ones(len(ip))
            used=weight>0
            if not used.any():
                continue
            val=np.average(frac,weights=weight,axis=0)
            if bal:
                check(abs(val[-1]-.5)<1e-12,"方向平衡失败，单调体积排序应为 0.5")
            point=np.r_[np.ones((1,len(d)),dtype=np.int32),weights]
            sim,den=draw_stats(plan,use,point,bal)
            check(np.allclose(val,sim[0],rtol=0,atol=1e-11) and abs(weight.sum()-den[0])<1e-10,
                  "点估计与加权配对不符")
            sim=sim[1:]
            if bal:
                check(np.allclose(sim[np.isfinite(sim[:,-1]),-1],.5,atol=1e-12,rtol=0),
                      "某轮抽样未重做方向平衡")
            cases_here=np.unique(np.r_[ip[used],jp[used]])
            stats=dict(**spec,mode=mode,pairs=int(used.sum()),nodules=len(cases_here),
                       patients=len(set(patients[cases_here])),effective_weight=weight.sum(),
                       min_patient_count=min(len(set(patients[ip[used]])),len(set(patients[jp[used]]))))
            byfold=[]
            for fold in FOLDS:
                sel=(kfold==fold)&used
                if not sel.any():
                    continue
                count=weight[sel].sum()
                local=np.average(frac[sel],axis=0,weights=weight[sel])
                byfold.append((fold,count,local))
                folds.append(dict(**spec,mode=mode,fold=fold,pairs=int(sel.sum()),effective_weight=count,
                                  **dict(zip(METHODS,local))))
            for k,name in enumerate(METHODS):
                lo,hi=interval(sim[:,k])
                score_rows.append(dict(**stats,method=name,score=val[k],ci_low=lo,ci_high=hi,
                                       valid_boot=int(np.isfinite(sim[:,k]).sum()),
                                       wins=int((frac[used,k]==1).sum()),ties=int((frac[used,k]==.5).sum()),
                                       losses=int((frac[used,k]==0).sum())))
            for method,ref in CONTRASTS:
                k,l=METHODS.index(method),METHODS.index(ref)
                gain=val[k]-val[l]
                dif=sim[:,k]-sim[:,l]
                low,high=interval(dif)
                key=tag+"__"+mode+"__"+method+"__"+ref
                if title=="main" or (method=="texture" and ref=="volume"):
                    boot_table[key]=dif
                diffs=np.array([v0[k]-v0[l] for _,_,v0 in byfold])
                w=np.array([wt for _,wt,_ in byfold])
                check(abs(np.average(diffs,weights=w)-gain)<1e-11,"合并折差值复算不一致")
                leave=[]
                for bidx,(fold,wf,_) in enumerate(byfold):
                    rest=np.arange(len(w))!=bidx
                    remain=np.average(diffs[rest],weights=w[rest]) if rest.any() else np.nan
                    leave.append(remain)
                    if title=="main" or (method=="texture" and ref=="volume"):
                        omit.append(dict(analysis=tag,mode=mode,method=method,reference=ref,fold=fold,
                                         improvement=diffs[bidx],omit_delta=remain,fold_weight=wf))
                comparisons.append(dict(**stats,method=method,reference=ref,method_score=val[k],
                              reference_score=val[l],delta=gain,ci_low=low,ci_high=high,
                              positive_folds=int((diffs>1e-12).sum()),folds_present=len(diffs),
                              omit_min=min(leave) if len(leave)>1 else np.nan,
                              omit_max=max(leave) if len(leave)>1 else np.nan,valid_boot=int(np.isfinite(dif).sum()),
                              weighted_better=weight[frac[:,k]>frac[:,l]+1e-12].sum(),
                              weighted_worse=weight[frac[:,k]<frac[:,l]-1e-12].sum()))
        details.append(dict(analysis=tag,pairs=len(pos),unique_pairs=len(set(zip(pos,neg))),
                            key_digest=hashlib.sha256(np.column_stack([pos,neg]).astype("<i8").tobytes()).hexdigest()))
        elapsed=time.monotonic()-START
        print(f"[3/5] {order}/{len(cases)} {tag}，{len(pos):,} 对，累计 {elapsed:.1f} 秒，"
              f"抽样阶段预计还需 {elapsed*(len(cases)-order)/order:.1f} 秒",flush=True)
    compare=pd.DataFrame(comparisons)
    scores=pd.DataFrame(score_rows)
    pick=compare[compare.analysis.eq("main_125_125")&compare["mode"].isin(["ordinary","balanced"])
                 &compare.method.eq("texture")&compare.reference.isin(["volume","CT","random_expected","random",
                                                                      "size_order","volume_lr","texture_lr"])].copy()
    check(len(pick)==14 and pick.valid_boot.ge(.95*BOOT).all(),"主分析区间有效轮数小于 95%")
    check(all(v0["unique_pairs"]==v0["pairs"] for v0 in details),"配对重复")
    check(len(set(v0["key_digest"] for v0 in details if v0["analysis"].startswith("bank_sensitivity")))==1,
          "固定病例库敏感性分析未共用同一评价集")
    require_names=["main_125_125","fixed_both_125_125","patient_representative_125_125"]
    check(set(require_names)<=set(compare.analysis),"主要比较不完整")
    return dict(primary=pick,comparisons=compare,method_scores=scores,folds=pd.DataFrame(folds),
                fold_differences=pd.DataFrame(omit),coverage=pd.DataFrame(coverage),
                pair_detail=mainpair,query_coverage=cases_table,paired_draws=pd.DataFrame(boot_table),
                pair_versions=pd.DataFrame(details),lost_from_step11=pd.DataFrame(loss,columns=["fold","M_id","B_id",
                "M_included","B_included"]),main_predictions=refmain),reproduced,len(allpairs)


def figures(dest,tables):
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    g=tables["primary"]
    for k,ref in enumerate(["volume","CT","random_expected","volume_lr","texture_lr"]):
        for mode,shift,c in [("ordinary",-.11,"#176864"),("balanced",.11,"#bf562d")]:
            row=g[(g.reference==ref)&(g["mode"]==mode)].iloc[0]
            ax[0].plot([row.ci_low,row.ci_high],[k+shift]*2,color=c,lw=2)
            ax[0].scatter(row.delta,k+shift,color=c,label=mode if k==0 else None)
    ax[0].set_yticks(range(5),["Volume KNN","CT KNN","Random (exact)","Volume LR","Texture LR"])
    ax[0].set_ylim(5.1,-.5)
    ax[0].axvline(0,color="gray",ls="--")
    ax[0].set(title="Double control (1.25, 1.25)",xlabel="Texture KNN minus comparator")
    ax[0].legend(loc="lower right",fontsize=8)
    q=tables["comparisons"]
    for title,prefix,color in [("Change query pair ratio","query_sensitivity","#176864"),
                               ("Change bank ratio on fixed pairs","bank_sensitivity","#bf562d")]:
        z=q[(q.method=="texture")&(q.reference=="volume")&q["mode"].eq("ordinary")&
            (q.analysis.str.startswith(prefix)|((prefix=="query_sensitivity")&q.analysis.eq("main_125_125")))]
        z=z.sort_values(["pair_limit","bank_limit"])
        x=np.arange(len(z))
        ax[1].plot(x,z.delta,"o-",color=color,label=title)
        ax[1].fill_between(x,z.ci_low.to_numpy(),z.ci_high.to_numpy(),color=color,alpha=.12)
    ax[1].axhline(0,color="gray",ls="--")
    ax[1].set_xticks(range(len(LIMITS)),[f"{u/100:.2f}" for u in LIMITS])
    ax[1].set(title="Sensitivity of the paired difference",xlabel="Maximum volume ratio",
              ylabel="Texture KNN minus volume KNN")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    path=dest/"double_control.png"
    fig.savefig(path,dpi=180,bbox_inches="tight")
    plt.close(fig)
    check(plt.imread(path).std()>.001,"图像回读失败")

def verify(out,tables):
    def back(name):
        return pd.read_csv(out/(name+".csv"),encoding=FILE_ENCODING,
                           dtype={"M_id":str,"B_id":str,"M_patient":str,"B_patient":str,
                                  "nodule_id":str,"patient_id":str})
    for key,table in tables.items():
        table=table.reset_index(drop=True)
        table.to_csv(out/(key+".csv"),encoding=FILE_ENCODING,index=False)
        pd.testing.assert_frame_equal(table,back(key),check_dtype=False,rtol=1e-10,atol=1e-12)
    p=back("pair_detail")
    sc=back("main_predictions").set_index("nodule_id")
    check(sc.index.is_unique and not p.duplicated(["M_id","B_id"]).any() and len(p)>0
          and p.M_id.map(sc.label).eq(1).all() and p.B_id.map(sc.label).eq(0).all()
          and p.M_id.map(sc.heldout_fold).eq(p.heldout_fold).all()
          and p.B_id.map(sc.heldout_fold).eq(p.heldout_fold).all()
          and p.M_id.map(sc.patient_id).eq(p.M_patient).all() and p.B_id.map(sc.patient_id).eq(p.B_patient).all()
          and (p.M_patient!=p.B_patient).all()
          and (np.maximum(p.M_volume_mm3,p.B_volume_mm3)*100<=MAIN*np.minimum(p.M_volume_mm3,p.B_volume_mm3)).all(),
          "主配对回读有跨折、同患者或体积越界")
    check(len(p)+len(back("lost_from_step11"))==751,"Step15-11 覆盖加总异常")
    for f in FOLDS:
        g=p[p.heldout_fold==f]
        check(abs(g.balanced_weight[g.direction==1].sum()-g.balanced_weight[g.direction==-1].sum())<1e-10,
              "某折体积方向权重不守恒")
    primary=back("primary")
    detail=back("comparisons")
    bt=back("paired_draws")
    check(len(bt)==BOOT and bt.draw.is_unique and bt.draw.min()==1 and bt.draw.max()==BOOT,"配对抽样次数不符")
    for row in detail.itertuples():
        check(abs(row.method_score-row.reference_score-row.delta)<1e-10,"差值方向核对失败")
        key="__".join([row.analysis,row.mode,row.method,row.reference])
        if key in bt:
            check(row.valid_boot==bt[key].count() and np.allclose(interval(bt[key]),[row.ci_low,row.ci_high],
                  atol=1e-10,rtol=0,equal_nan=True),"置信区间复算失败")
    for tag in METHODS:
        if tag=="random_expected":
            c=0.
            for k in range(K+1):
                m=p.M_id.map(sc[f"random_p{k}"])
                c=c+m*(sum(p.B_id.map(sc[f"random_p{j}"]) for j in range(k))+.5*p.B_id.map(sc[f"random_p{k}"]))
            check(np.allclose(c,p[tag],rtol=0,atol=1e-11),"随机对照期望复核失败")
        else:
            field="volume_mm3" if tag=="size_order" else tag
            high,low=p.M_id.map(sc[field]),p.B_id.map(sc[field])
            check(np.array_equal(high.gt(low).astype(float)+.5*high.eq(low),p[tag]),f"表中得分方向不一致 {tag}")
    for row in primary.itertuples():
        weight=p.balanced_weight if row.mode=="balanced" else np.ones(len(p))
        check(abs(np.average(p[row.method]-p[row.reference],weights=weight)-row.delta)<1e-10,
              "配对信用分独立复核失败")
    return primary


def main():
    global START
    START=time.monotonic()
    out=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(status="running",experiment="Step15-13",scope="train_oof",seed=SEED,bootstrap=BOOT,
                endpoint="exploratory ranking of high vs low physician suspicion, not pathology",
                primary="main_125_125 ordinary: texture minus volume five-vote within-fold concordance",
                direction_check="balanced: equalize M larger and M smaller weights separately by fold, half credit for ties",
                direction_weights="Each direction contributes min(n+,n-) in each fold. Equal volumes retain weight 1. Recomputed in every draw.",
                note="Neutralizes strictly monotone size ordering only, not arbitrary residual size or contour effects.",
                scope_note="M_larger / M_smaller are separate descriptive subsets; equal_volume is sparse.",
                bank="larger/smaller <= 1.25 in primary. Each query has K distinct bank patients outside original fold",
                pair_rule="M vs B in same original fold, different patient, ratio <=1.25; reuse all eligible pairs",
                sensitivity="Only vary one ratio at a time; bank sensitivity uses same 1.10-eligible queries and fixed evaluation pairs.",
                secondary="TGRA and LR are unrestricted historical reference predictions. random_expected integrates independent random K votes.",
                uncertainty="OOF fixed. Resample 370 patients within original fold, paired, percentile intervals. No refit or bank resampling.",
                limits="No adjustment for multiple exploratory comparisons. Doctor scores and repeated cases. Report valid draws.",
                labels="fold=0 indicates all folds; direction +1 means M larger, -1 smaller, 0 equal",
                rule=RULE,main_limit=MAIN/100,k=K,margins=[k/100 for k in LIMITS],
                versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__))
    def write():
        report["elapsed_seconds"]=round(time.monotonic()-START,3)
        file=out/"audit.json"
        file.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        check(load(file)==report,"JSON 报告复核异常")

    print(f"输出目录 {out}，预计 5～90 秒，取决于磁盘和 CPU。",flush=True)
    try:
        print("[1/5] 读取历史折外得分、近邻和训练清单，独立复核检索库",flush=True)
        d,raw,eligible,source,versions,old,rules=inputs()
        report.update(source=str(source),input_sha256={str(k):v for k,v in versions.items()})
        print("[2/5] 核对 Step15-11 配对及 Step15-12 投票和排名",flush=True)
        print("[3/5] 构建全部病例对、折内方向平衡和患者级配对区间",flush=True)
        tables,prior,n11=analyze(d,raw,eligible,old)
        print("[4/5] 绘制主比较与体积范围敏感性图",flush=True)
        figures(out,tables)
        print("[5/5] 写入并回读所有表，核对配对、条件排序、区间和历史文件",flush=True)
        primary=verify(out,tables)
        check(all(sha(p)==old_sha for p,old_sha in versions.items()),"运行过程中上游文件改变")
        check(sha(source/"audit.json")==versions[source/"audit.json"],"Step15-12 报告发生变化")
        mainrows=primary[primary.reference=="volume"]
        check(len(mainrows)==2,"缺少主分析或方向平衡结果")
        cov=tables["coverage"]
        cov=cov[(cov.analysis=="main_125_125")&(cov.fold==0)].iloc[0].to_dict()
        report.update(status="passed",nodules=len(d),patients=d.patient_id.nunique(),patient_overlap=0,
                      step11_pairs=n11,step12_recomputed=prior,coverage=cov,
                      results=mainrows.to_dict("records"),rows={k:len(v) for k,v in tables.items()})
        write()
        print("\n主实验：参考库和评价对体积比均 ≤1.25，同折跨患者。每对同分计半分。")
        print(f"覆盖 {cov['patients']} 位患者，{cov['nodules']} 个结节，{cov['pairs']} 对。")
        print("delta > 0 表示纹理检索更好。ordinary 是主结果，balanced 是方向平衡结果。")
        print(primary[["mode","method","reference","method_score","reference_score","delta","ci_low","ci_high",
                       "positive_folds","folds_present"]].round(6).to_string(index=False))
        print(f"审核通过，总耗时 {time.monotonic()-START:.1f} 秒。结果目录 {out}")
    except Exception as e:
        report.update(status="failed",error=f"{type(e).__name__}: {e}")
        write()
        print(f"审核失败。请查看 {out/'audit.json'}")
        raise


if __name__=="__main__":
    main()
