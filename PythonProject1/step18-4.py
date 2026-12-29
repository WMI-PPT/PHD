"""
Step18-4 | 训练内折外概率校准 + 双向近邻融合；无须重新训练 CT。
独立脚本，PyCharm 直接运行，用 Step17-6 的 torch 解释器。仅用 LIDC-IDRI 训练集。
目标是放射科医生可疑度二分类。按既有五折作探索性消融；已查看旧实验，不能作独立确认。
使用 Step21 已核验的冻结脚本和历史训练折外 CT 预测；不向训练库添加查询患者。
uniform_neural 是历史均匀网络，vote_mix 是 CT 与 5 票概率各占一半，二者不同。
所有阈值、邻居数、概率融合比例都固定；不按结果选参数。所有运行另建 H 盘目录。
"""
import os
for key in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(key,"1")
import sys
import json
import csv
import time
import math
import traceback
import hashlib
import importlib.util
from pathlib import Path
from datetime import datetime
from itertools import combinations
from collections import Counter
import numpy as np
import pandas as pd
import sklearn
import torch
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_auc_score,roc_curve,confusion_matrix,average_precision_score

ROOT=Path(r"H:\LIDC-IDRI-H1")
RUN21=None  # 多个通过版本时，指定 Step21 时间戳目录的完整路径
EXPERIMENT=4
K=5
SEED=42
DRAWS=2000
THRESHOLD=.5
FOLDS=(1,2,3,4,5)
OUTPUT=ROOT/"step18"/"4_calibrated_dual"
START=time.monotonic()


def check(ok,why):
    if not ok:
        raise ValueError(why)


def log(msg):
    print(f"{msg} | 已用 {time.monotonic()-START:.1f} 秒",flush=True)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda:f.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def obj(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def dump(path,payload):
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def read(path):
    return pd.read_csv(path,encoding="utf-8-sig",dtype=str,keep_default_na=False)


def save(out,name,records):
    d=pd.DataFrame(records).reset_index(drop=True)
    file=out/(name+".csv")
    d.to_csv(file,index=False,encoding="utf-8-sig",float_format="%.17g")
    with file.open(encoding="utf-8-sig",newline="") as src:
        check(next(csv.reader(src))==list(d),"列名变化 "+name)
    check(read(file).shape==d.shape,"CSV 回读错误 "+name)
    return d


def locked(meta,path,expected):
    check(path.is_file() and sha(path)==expected,"文件缺失或历史指纹变化 "+str(path))
    meta["inputs"][str(path)]=expected
    return path


def sources(meta):
    candidates=[Path(RUN21)/"audit.json"] if RUN21 else sorted((ROOT/"step15").glob("21_*/*/audit.json"))
    good=[f for f in candidates if obj(f).get("status")=="passed" and obj(f).get("experiment")=="Step15-21"]
    check(len(good)==1,"请填写唯一通过的 RUN21 目录："+str(good))
    p=good[0].parent
    a=obj(good[0])
    check(a["scope"]=="train_only_preparation" and a["patient_overlap"]==0 and a["classification_mismatches"]==0,
          "历史模型审核不符合要求")
    meta["step21"]=str(p)
    meta["inputs"][str(good[0])]=sha(good[0])
    def artifact(name):
        return locked(meta,p/name,a["output_sha256"][name])
    def prior(name):
        matches=[Path(k) for k in a["input_sha256"] if Path(k).name==name]
        check(len(matches)==1,"找不到唯一训练输入 "+name)
        return locked(meta,matches[0],a["input_sha256"][str(matches[0])])
    manifest=obj(artifact("manifest.json"))
    engine=artifact(next(k for k in a["output_sha256"] if k.endswith(".py")
                         and a["output_sha256"][k]==a["script_sha256"]))
    check(manifest["script_sha256"]==sha(engine) and manifest["top_k"]==5 and manifest["threshold"]==.5,
          "历史脚本参数或指纹错误")
    name="step18_frozen_"+a["script_sha256"][:12]
    spec=importlib.util.spec_from_file_location(name,engine)
    m=importlib.util.module_from_spec(spec)
    sys.modules[name]=m
    spec.loader.exec_module(m)
    check(m.ROOT==ROOT and m.TOP_K==K and m.NFOLD==5,"历史根目录、折数或近邻数不一致")
    train_path=prior("train.csv")
    feature_path=prior("train_features.csv")
    data=read(train_path)
    cols=manifest["texture_columns"]
    require_n=len(data)
    check(require_n==589 and data.patient_id.nunique()==370 and data.split.eq("train").all()
          and data.nodule_id.is_unique and set(data.label)=={"0","1"} and len(cols)==len(set(cols))==56,
          "训练集规模或特征异常")
    roster=read(artifact("training_roster.csv"))
    replay=read(artifact("base_replay.csv"))
    df=read(feature_path)
    for frame in [roster,replay,df]:
        check(frame.nodule_id.equals(data.nodule_id) and frame.patient_id.equals(data.patient_id),
              "结节顺序或患者不符")
    for col in ("study_uid","series_uid","image_sha256","volume_path"):
        check(roster[col].equals(data[col]),"训练身份错位 "+col)
    check(df.label.equals(data.label) and replay.label.equals(data.label)
          and df.split.eq("train").all() and df.columns.tolist()[-56:]==cols
          and roster.heldout_fold.equals(replay.heldout_fold), "评分/影像/纹理不匹配")
    data["heldout_fold"]=roster.heldout_fold.astype(int)
    for k in ("patient_id","study_uid","series_uid","nodule_id","image_sha256","volume_path"):
        check(data[k].str.strip().ne("").all() and
              data.groupby(data[k].str.strip().str.upper()).heldout_fold.nunique().max()==1,"发现跨折记录 "+k)
    rows=read(train_path).to_dict("records")
    people,_,y,folds=m.make_patient_folds(rows)
    people=np.asarray(people)
    check(np.array_equal(people,data.patient_id) and np.array_equal(folds,data.heldout_fold)
          and np.array_equal(y,data.label.astype(int)),"无法复现第21步患者折")
    data["label"]=y.astype(int)
    x=df[cols].to_numpy(dtype=float)
    check(np.isfinite(x).all(),"特征包含非有限值")
    ids=data.nodule_id.to_numpy()
    ct=replay.replayed_ct_only.to_numpy(float)
    archive=replay.replayed_uniform.to_numpy(float)
    check(np.isfinite([ct,archive]).all() and np.min([ct,archive])>=0 and np.max([ct,archive])<=1,
          "历史折外概率异常")
    plans={}
    for item in manifest["folds"]:
        f=int(item["fold"])
        check(f in FOLDS and f not in plans,"重复折")
        fit=np.flatnonzero(folds!=f)
        test=np.flatnonzero(folds==f)
        check(set(people[fit]).isdisjoint(people[test]),"患者泄漏")
        entry=obj(locked(meta,p/item["resources"],item["resources_sha256"]))
        bank=entry["bank"]
        locked(meta,p/bank["file"],bank["sha256"])
        bid,bpid,by,_,keys=m.read_reference(p,entry)
        check(entry["fold"]==f and np.array_equal(bid,ids[fit]) and np.array_equal(bpid,people[fit])
              and np.array_equal(y[fit],by),"参考库身份、标签或折次错误")
        prep=entry["preprocessing"]
        check(prep["input_feature_columns"]==cols and prep["fit_nodules"]==len(fit),"历史变换错误")
        local,sims=m.find_references(x[test],prep,keys,bpid,people[test])
        refs=fit[local]
        check(np.allclose(y[refs].mean(1),replay.consensus_vote.to_numpy(float)[test],atol=1e-8,rtol=0),
              "五票复算不同")
        plans[f]=dict(fit=fit,test=test,refs=refs,sim=sims,keys=keys,pre=prep)
    check(set(plans)==set(FOLDS),"参考库折次不完整")
    meta.update(nodules=len(data),patients=data.patient_id.nunique(),feature_order=cols,
                patient_overlap=0,original_bank_votes_checked=len(data),torch=str(torch.__version__),
                sklearn=sklearn.__version__,numpy=np.__version__,python=sys.version)
    return dict(m=m,rows=rows,df=data,ct=ct,uniform=archive,x=x,y=y,ids=ids,people=people,
                folds=folds,plans=plans,meta=meta)


def links(d,query,refs,tag,details=None):
    f=int(d["folds"][query])
    selected=set()
    rows=[]
    for rank,idx in enumerate(refs,1):
        person=d["people"][idx]
        check(d["folds"][idx]!=f and person!=d["people"][query] and person not in selected,
              "错误的跨折或重复患者近邻")
        selected.add(person)
        extra={} if details is None else details(rank-1,idx)
        rows.append(dict(heldout_fold=f,query_id=d["ids"][query],query_patient=d["people"][query],
                         arm=tag,rank=rank,neighbor_id=d["ids"][idx],neighbor_patient=person,
                         neighbor_fold=int(d["folds"][idx]),neighbor_label=int(d["y"][idx]),**extra))
    return rows


def ordinary(d):
    z=d["df"][["patient_id","nodule_id","heldout_fold","label"]].copy()
    z["ct_only"]=d["ct"]
    z["neural_uniform"]=d["uniform"]
    z["vote"]=np.nan
    rows=[]
    for f,plan in d["plans"].items():
        for i,q in enumerate(plan["test"]):
            refs=plan["refs"][i]
            z.loc[q,"vote"]=d["y"][refs].mean()
            rows.extend(links(d,q,refs,"texture",lambda j,r:dict(cosine=float(plan["sim"][i,j]))))
    z["vote_mix"]=(z.ct_only+z.vote)/2
    z["ct_vote_conflict"]=((z.ct_only>=.5)!=(z.vote>=.5)).astype(int)
    return z,rows


def scores(y,p,w):
    # 按患者聚类抽样，点估计按结节计权；配对模型始终共享抽样。
    rank=np.argsort(p,kind="stable")
    starts=np.flatnonzero(np.r_[True,np.diff(p[rank])!=0])
    pred=(p>=.5).astype(float)
    def ratio(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)
    total=w.sum(1)
    tp=w@(y*pred)
    tn=w@((1-y)*(1-pred))
    fp=w@((1-y)*pred)
    fn=w@(y*(1-pred))
    auc=[]
    for begin in range(0,len(w),100):
        weight=w[begin:begin+100,rank]
        pos=np.add.reduceat(weight*y[rank],starts,axis=1)
        neg=np.add.reduceat(weight*(1-y[rank]),starts,axis=1)
        auc.extend(ratio((pos*(neg.cumsum(1)-neg*.5)).sum(1),pos.sum(1)*neg.sum(1)))
    low=ratio(2*tn,2*tn+fp+fn)
    high=ratio(2*tp,2*tp+fp+fn)
    result=dict(brier=ratio(w@((y-p)**2),total),auc=np.array(auc),
                accuracy=ratio(tp+tn,total),macro_f1=(low+high)*.5,
                recall_low=ratio(tn,tn+fp),recall_high=ratio(tp,tp+fn),
                precision_low=ratio(tn,tn+fn),precision_high=ratio(tp,tp+fp),f1_low=low,f1_high=high)
    if len(set(y))==2:
        check(abs(result["auc"][0]-roc_auc_score(y,p))<1e-9,"AUC 独立检查失败")
    return result


def estimate(arr):
    draws=arr[1:][np.isfinite(arr[1:])]
    low,high=np.quantile(draws,[.025,.975]) if len(draws)>=.95*DRAWS else (np.nan,np.nan)
    return dict(estimate=arr[0],ci_low=low,ci_high=high,valid_boot=len(draws))


def evaluate_group(z,names,group,ref):
    people,ix=np.unique(z.patient_id.to_numpy(),return_inverse=True)
    n=len(people)
    check(n>=2,"患者太少")
    counts=np.random.default_rng(SEED).multinomial(n,np.full(n,1./n),size=DRAWS)
    w=np.vstack([np.ones(n),counts])[:,ix]
    y=z.label.to_numpy(int)
    result={}
    reports=[]
    long_rows=[]
    diffs=[]
    changes=[]
    for name in names:
        p=z[name].to_numpy(float)
        check(np.isfinite(p).all() and ((0<=p)&(p<=1)).all(),"概率越界 "+name)
        result[name]=scores(y,p,w)
        cm=confusion_matrix(y,p>=.5,labels=[0,1]).ravel()
        info=dict(scope=group,method=name,patients=n,nodules=len(z))
        reports.append(dict(**info,**{k:v[0] for k,v in result[name].items()},
                            **dict(zip(("TN","FP","FN","TP"),cm))))
        for k,arr in result[name].items():
            long_rows.append(dict(**info,metric=k,**estimate(arr)))
    for candidate,reference in combinations(names,2):
        candidate,reference=reference,candidate
        if candidate!=names[-1] and reference not in ("ct_only","calibrated_vote_mix","dual_score","dual_mix","vote_mix","vote"):
            continue
        base=dict(scope=group,candidate=candidate,reference=reference,nodules=len(z),patients=n)
        for key in ("brier","auc","accuracy","macro_f1"):
            gain=(result[candidate][key]-result[reference][key])*(-1 if key=="brier" else 1)
            role="primary" if group=="all" and key=="brier" and candidate==names[-1] and reference==ref else "secondary"
            diffs.append(dict(**base,role=role,metric=key,positive_favors=candidate,**estimate(gain)))
        fixed=(z[candidate].to_numpy()>=.5)==y
        old=(z[reference].to_numpy()>=.5)==y
        for group_name,mask in [("all",np.ones(len(z),bool)),("conflict",z.ct_vote_conflict.to_numpy()==1),
                                ("agree",z.ct_vote_conflict.to_numpy()==0)]:
            if not mask.any():
                continue
            gain=(fixed.astype(int)-old.astype(int))*mask
            den=w@mask.astype(float)
            effect=np.divide(w@gain,den,out=np.full(len(den),np.nan),where=den>0)
            changes.append(dict(**base,ct_vote_state=group_name,group_n=int(mask.sum()),
                group_patients=z[mask].patient_id.nunique(),corrected=int((mask&fixed&~old).sum()),
                harmed=int((mask&~fixed&old).sum()),net=int(gain.sum()),**estimate(effect)))
    return reports,long_rows,diffs,changes


# 18-1 和 18-2 自动寻找唯一通过的时间戳；如有多个版本在这里填写历史完整目录。
RUN18_1=None
RUN18_2=None
PLAN=dict(method="CT calibration and low/high dual texture retrieval",
          primary="both_calibrated_dual vs calibrated_vote_mix; positive Brier gain favors dual",
          control="both_calibrated_vote: same nested calibration applied to ordinary vote",
          sensitivity="calibrated_ct_raw_dual: reuse 18-1 CT calibration but leave dual score unchanged",
          fusion="fixed probability average (50:50), no hyperparameter search",
          inner="each pair of folds excluded; Step18-1 inner CT predictions and texture from other three folds",
          calibration="separate regularized Platt on logits, C=1, epsilon=1e-6",
          dual="mean low-class distance divided by sum of both distances, 5 patients on each side",
          note="Reader suspicion not pathology. Prior OOF results were inspected. No new external assessment.")


def previous(meta,idx,explicit):
    base=ROOT/"step18"
    options=[Path(explicit)/"audit.json"] if explicit else sorted(base.glob(str(idx)+"_*/*/audit.json"))
    good=[f for f in options if obj(f).get("status")=="passed" and
          obj(f).get("experiment")=="Step18-"+str(idx)]
    check(len(good)==1,"请将 RUN18_"+str(idx)+" 设为唯一通过的目录 "+str(good))
    audit=good[0]
    note=obj(audit)
    locked(meta,audit,sha(audit))
    check(Path(note["step21"])==Path(meta["step21"]) and note["patient_overlap"]==0 and
          note["cases_verified"]==589 and note["k"]==5 and note["threshold"]==.5, "历史训练版本不一致")
    meta["source18_"+str(idx)]=str(audit.parent)
    def table(name):
        p=audit.parent/(name+".csv")
        return read(locked(meta,p,note["output_sha256"][p.name]))
    return table


def align(d,z,df):
    check(len(df)==len(z) and df.nodule_id.is_unique and set(df.nodule_id)==set(d["ids"]),"历史覆盖不完整")
    df=df.set_index("nodule_id",drop=False).loc[d["ids"]].reset_index(drop=True)
    for k in ("patient_id","nodule_id"):
        check(np.array_equal(z[k],df[k]),"历史患者错位 "+k)
    for k in ("label","heldout_fold","ct_only","vote","vote_mix","neural_uniform"):
        check(np.allclose(z[k],df[k].to_numpy(float),atol=1e-10,rtol=0),"历史对照未复现 "+k)
    return df


def distinct(order,people,n):
    seen=set()
    chosen=[]
    for r in order:
        if people[r] in seen:
            continue
        seen.add(people[r])
        chosen.append(r)
        if len(chosen)==n:
            break
    check(len(chosen)==n,"有效患者不够")
    return np.asarray(chosen,dtype=int)


def dual_reference(order,similarity,people,classes):
    used=set()
    sides=[[],[]]
    for r in order:
        k=int(classes[r])
        if len(sides[k])==K or people[r] in used:
            continue
        sides[k].append(r)
        used.add(people[r])
        if len(used)==2*K:
            break
    check(len(used)==2*K,"检索库低/高可疑组不足五名独立患者")
    low,high=[float(np.mean(1.-similarity[group])) for group in sides]
    score=.5 if low+high<1e-12 else low/(low+high)
    return sides,score


def nested_scores(d,f,history,columns):
    # 双留出：查询患者组 f 不参与任何拟合；每个参考患者还有自己的留出组 g。
    # 两个组都从标准化、纹理库、内层 CT 训练中排除。同一个病例只获得一个内层概率。
    engine=d["m"]
    y,people,folds=d["y"],d["people"],d["folds"]
    features=d["x"]
    n=len(y)
    values=np.full((n,3),np.nan)
    records=[]
    for g in FOLDS:
        if f==g:
            continue
        training=np.flatnonzero((folds!=f)&(folds!=g))
        cross=np.flatnonzero(folds==g)
        check(set(people[training]).isdisjoint(people[folds==f]) and
              set(people[training]).isdisjoint(people[cross]) and set(y[training])=={0,1},
              "双留出患者分组错误")
        local=history[(history.excluded_query_fold==str(f)) & (history.reference_fold==str(g))]
        check(local.nodule_id.is_unique and set(local.nodule_id)==set(d["ids"][cross]), "内折覆盖异常")
        hist=local.set_index("nodule_id").loc[d["ids"][cross]]
        check(np.array_equal(hist.patient_id,people[cross]) and hist.train_overlap.eq("0").all()
              and hist.fit_n.astype(int).eq(len(training)).all()
              and hist.excluded_pair.eq("_".join(map(str,sorted((f,g))))).all(),"内层训练记录有变化")
        # 仅用剩余3折估计预处理参数；重建两个检索分支的折外分数。
        scaler=engine.fit_texture_transform(features,training,columns)
        normalized=engine.normalized_rows(engine.apply_texture_transform(features,scaler).numpy())
        sim=np.clip(normalized[cross]@normalized[training].T,-1.,1.)
        check(np.isfinite(sim).all(),"相似度中存在非有限值")
        for i,q in enumerate(cross):
            order=training[np.argsort(-sim[i],kind="stable")]
            nearest=distinct(order,people,K)
            full_sim=np.full(n,np.nan)
            full_sim[training]=sim[i]
            sides,score=dual_reference(order,full_sim,people,y)
            check(people[q] not in set(people[nearest]) and
                  len(set(people[nearest]))==K and len(set(people[sides[0]+sides[1]]))==2*K,
                  "内层参考库同患者重复")
            old=hist.ct_inner.iloc[i]
            values[q]=[float(old),y[nearest].mean(),score]
            records.append(dict(outer_fold=f,inner_fold=g,patient_id=people[q],nodule_id=d["ids"][q],
                library_n=len(training),ct_inner=float(old),vote_inner=values[q,1],dual_inner=score,
                vote_ids="|".join(d["ids"][nearest]),low_ids="|".join(d["ids"][sides[0]]),
                high_ids="|".join(d["ids"][sides[1]]),overlap_patients=0))
    check(np.isfinite(values[folds!=f]).all() and np.isnan(values[folds==f]).all()
          and len(records)==np.sum(folds!=f) and len({r["nodule_id"] for r in records})==len(records),
          "校准样本覆盖或隔离错误")
    return values,records


def calibrator(train,truth,query):
    from scipy.special import logit,expit
    from sklearn.linear_model import LogisticRegression
    def transform(v):
        check(np.isfinite(v).all() and ((0<=v)&(v<=1)).all(),"校准前分数异常")
        return logit(np.clip(v,1e-6,1-1e-6))
    model=LogisticRegression(C=1.,solver="lbfgs",max_iter=2000,tol=1e-9)
    model.fit(transform(train).reshape(-1,1),truth)
    check(model.n_iter_[0]<2000 and np.array_equal(model.classes_,[0,1]),"校准失败")
    slope=float(model.coef_[0,0])
    intercept=float(model.intercept_[0])
    prob=expit(intercept+slope*transform(query))
    return prob,slope,intercept


def experiment(d,z,edges,out):
    log("[3/5] 核实18-1/18-2指纹、复算双向检索，按外折拟合三个独立校准器")
    old1=previous(d["meta"],1,RUN18_1)
    old2=previous(d["meta"],2,RUN18_2)
    ref1=align(d,z,old1("oof_predictions"))
    ref2=align(d,z,old2("oof_predictions"))
    history=old1("nested_reference_scores")
    check(len(history)==4*len(z) and not history.duplicated(["excluded_query_fold","nodule_id"]).any(),
          "双留出 CT 记录数异常")
    transform_rows=[]
    provenance=[]
    for f,plan in d["plans"].items():
        tic=time.monotonic()
        held,fit=plan["test"],plan["fit"]
        m=d["m"]
        keys=m.normalize_query(m.apply_texture_transform(d["x"][held],plan["pre"]).numpy())
        sims=np.clip(keys@plan["keys"].T,-1.,1.)
        for i,q in enumerate(held):
            ranking=fit[np.argsort(-sims[i],kind="stable")]
            sim=np.zeros(len(z))
            sim[fit]=sims[i]
            groups,score=dual_reference(ranking,sim,d["people"],d["y"])
            z.loc[q,"dual_score"]=score
            for tag,group in zip(["dual_low","dual_high"],groups):
                edges.extend(links(d,q,group,tag,lambda j,r:dict(cosine=sim[r],distance=1.-sim[r])))
        check(np.allclose(z.loc[held,"dual_score"],ref2.loc[held,"dual_score"].to_numpy(float),
                          atol=1e-10,rtol=0),"双向证据与18-2不一致")
        nested,entries=nested_scores(d,f,history,d["meta"]["feature_order"])
        provenance.extend(entries)
        for j,(col,name) in enumerate([("ct_only","ct_cal"),("vote","vote_cal"),("dual_score","dual_cal")]):
            raw=z.loc[held,col].to_numpy(float)
            calibrated,slope,intercept=calibrator(nested[fit,j],d["y"][fit],raw)
            z.loc[held,name]=calibrated
            transform_rows.append(dict(fold=f,feature=col,output=name,slope=slope,intercept=intercept,
                 calibration_patients=len(set(d["people"][fit])),calibration_n=len(fit),
                 query_patients=len(set(d["people"][held])),query_n=len(held),overlap=0))
        log(f"  完成 {f}/5 折，{len(held)} 个查询、{len(entries)} 条内层记录，本折耗时 {time.monotonic()-tic:.1f} 秒")
    z["calibrated_vote_mix"]=(z.ct_cal+z.vote)/2
    z["dual_mix"]=(z.ct_only+z.dual_score)/2
    z["calibrated_ct_raw_dual"]=(z.ct_cal+z.dual_score)/2
    z["both_calibrated_vote"]=(z.ct_cal+z.vote_cal)/2
    z["both_calibrated_dual"]=(z.ct_cal+z.dual_cal)/2
    for name,old in [("calibrated_vote_mix",ref1),("dual_mix",ref2),("dual_score",ref2)]:
        check(np.allclose(z[name],old[name].to_numpy(float),atol=1e-8,rtol=0),"历史消融未复现 "+name)
    check(len(provenance)==len(z)*4 and len(transform_rows)==15,"内层数据或校准器数量错误")
    save(out,"calibration_by_fold",transform_rows)
    save(out,"inner_scores",provenance)
    d["meta"].update(outer_folds=5,inner_oof_n=len(provenance),calibrators=15,
         nested_patient_overlap=0,previous_arms_reproduced=["calibrated_vote_mix","dual_score","dual_mix"])
    return ["ct_only","neural_uniform","vote","vote_mix","dual_score","dual_mix","ct_cal","dual_cal",
            "calibrated_vote_mix","calibrated_ct_raw_dual","both_calibrated_vote","both_calibrated_dual"],"calibrated_vote_mix"


def figures(z,names,out):
    names=["ct_only","vote","dual_score","calibrated_vote_mix","both_calibrated_vote","both_calibrated_dual"]
    fig,ax=plt.subplots(1,2,figsize=(13,5.3),constrained_layout=True)
    for k in names:
        f,t,_=roc_curve(z.label,z[k])
        ax[0].plot(f,t,label=f"{k}  {roc_auc_score(z.label,z[k]):.4f}",lw=1.6)
        order=np.argsort(z[k].to_numpy(),kind="stable")
        bins=np.array_split(order,8)
        ax[1].plot([z[k].iloc[i].mean() for i in bins],[z.label.iloc[i].mean() for i in bins],".-")
    for a in ax:
        a.plot([0,1],[0,1],color="grey",ls="--",lw=1)
        a.set(xlim=(0,1),ylim=(0,1))
        a.grid(alpha=.15)
    ax[0].set(xlabel="False positive rate",ylabel="True positive rate",title="Training OOF ROC")
    ax[0].legend(fontsize=8,loc="lower right")
    ax[1].set(xlabel="Mean probability",ylabel="Observed high-suspicion fraction",title="Calibration (8 equal-count bins)")
    fig.savefig(out/"roc_and_calibration.png",dpi=180)
    plt.close(fig)
    fig,axs=plt.subplots(2,math.ceil(len(names)/2),figsize=(3.25*math.ceil(len(names)/2),6.2),constrained_layout=True)
    for ax,k in zip(axs.ravel(),names):
        matrix=confusion_matrix(z.label,z[k]>=.5,labels=[0,1])
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=matrix.max())
        for (i,j),n in np.ndenumerate(matrix):
            ax.text(j,i,str(n),ha="center",va="center",color="white" if n>matrix.max()*.55 else "#15222a")
        ax.set(title=k,xlabel="Predicted",ylabel="Reader class")
        ax.set_xticks([0,1],["Low","High"])
        ax.set_yticks([0,1],["Low","High"])
    for ax in axs.ravel()[len(names):]:
        ax.axis("off")
    fig.savefig(out/"confusion_matrices.png",dpi=160)
    plt.close(fig)


def finish(d,z,neighbors,names,reference,out):
    log("[4/5] 统计各折和总体结果；患者配对重抽样 2000 次，预计 1～35 秒")
    meta=d["meta"]
    check(len(z)==len(d["df"]) and z.nodule_id.is_unique and np.array_equal(z.nodule_id,d["ids"])
          and np.array_equal(z.label,d["y"]) and z.patient_id.nunique()==370
          and z.groupby("patient_id").heldout_fold.nunique().max()==1,"折外覆盖不完整")
    for k in names:
        z["pred_"+k]=(z[k]>=THRESHOLD).astype(int)
    save(out,"oof_predictions",z)
    table=save(out,"neighbors",neighbors)
    check(table.query_id.nunique()==len(z) and (table.neighbor_fold!=table.heldout_fold).all()
          and (table.query_patient!=table.neighbor_patient).all()
          and not table.duplicated(["query_id","arm","neighbor_patient"]).any()
          and table.groupby(["query_id","arm"]).size().eq(K).all(),"参考库链接泄露、重复或名额异常")
    stats=[]
    cirows=[]
    comparisons=[]
    transitions=[]
    frames=[("all",z)]
    if EXPERIMENT==3:
        for key in ["matched","fallback"]:
            mask=z.matched==int(key=="matched")
            if mask.any() and z[mask].patient_id.nunique()>1:
                frames.append((key,z[mask]))
    for scope,frame in frames:
        results=evaluate_group(frame,names,scope,reference)
        for dest,part in zip((stats,cirows,comparisons,transitions),results):
            dest.extend(part)
    folds=[]
    for f,group in z.groupby("heldout_fold"):
        y=group.label.to_numpy(int)
        for k in names:
            p=group[k].to_numpy(float)
            met=scores(y,p,np.ones((1,len(group))))
            folds.append(dict(fold=f,method=k,nodules=len(group),patients=group.patient_id.nunique(),
                    **{a:b[0] for a,b in met.items()}))
    summary=save(out,"summary",stats)
    save(out,"metrics_ci",cirows)
    save(out,"fold_metrics",folds)
    save(out,"corrections",transitions)
    paired=save(out,"paired_differences",comparisons)
    selected=paired[paired.role=="primary"]
    check(len(selected)==1 and selected.iloc[0].valid_boot==DRAWS,"主比较不唯一或重抽样失败")
    save(out,"primary_comparison",selected)
    save(out,"key_comparisons",paired[(paired.candidate==names[-1]) &
         paired.reference.isin([reference,"both_calibrated_vote","dual_score","neural_uniform","vote_mix","dual_mix","vote"])])
    figures(z,names,out)
    log("[5/5] 回读病例、近邻及各组概率，复算 Brier，复查历史指纹")
    reread=pd.read_csv(
        out/"oof_predictions.csv",encoding="utf-8-sig")
    for name in names:
        p=reread[name].to_numpy(float)
        check(np.allclose(p,z[name],atol=1e-12,rtol=0) and np.array_equal(p>=.5,z["pred_"+name].astype(bool)),
              "概率回读失败 "+name)
    check(np.array_equal(reread.nodule_id,z.nodule_id)
          and np.array_equal(reread.patient_id,z.patient_id) and np.array_equal(reread.label,z.label),
          "回读身份变化")
    primary=selected.iloc[0]
    diff=((reread[reference]-reread.label)**2-(reread[names[-1]]-reread.label)**2).mean()
    check(abs(diff-primary.estimate)<1e-10,"主比较复算失败")
    for path,h in meta["inputs"].items():
        check(sha(Path(path))==h,"运行中来源变化 "+path)
    check(sha(Path(__file__))==meta["script_sha256"],"运行期间本脚本已变化")
    for fn in ("roc_and_calibration","confusion_matrices"):
        check(plt.imread(out/(fn+".png")).size>0,"图片读取失败")
    meta.update(status="passed",primary_result=dict(candidate=names[-1],reference=reference,
                brier_gain=float(diff),ci_low=float(primary.ci_low),ci_high=float(primary.ci_high)),
                cases_verified=len(z),neighbors_verified=len(table),
                elapsed_seconds=time.monotonic()-START,
                output_sha256={f.name:sha(f) for f in out.iterdir() if f.is_file() and f.name!="audit.json"})
    dump(out/"audit.json",meta)
    print(summary[summary.scope=="all"][["method","brier","auc","accuracy","macro_f1","recall_high","recall_low"]]
          .round(5).to_string(index=False))
    print(f"主比较 Brier({reference}) - Brier({names[-1]}) = {diff:+.6f}  "
          f"患者配对95% CI [{primary.ci_low:+.6f}, {primary.ci_high:+.6f}]，正值有利于新方法。")
    print("按折AUC变化：")
    print(pd.DataFrame(folds).pivot(index="fold",columns="method",values="auc")[[reference,names[-1]]].round(5))
    log("审核通过，结果目录 "+str(out))


def main():
    out=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    report=out/"audit.json"
    print("Step18-"+str(EXPERIMENT),"结果目录",out,flush=True)
    meta=dict(experiment="Step18-"+str(EXPERIMENT),status="running",inputs={},script_sha256=sha(Path(__file__)),
              design="Patient-grouped LIDC training-only exploratory OOF; no validation, test or NLST queries",
              threshold=.5,seed=SEED,k=K,primary_metric="Brier(reference) - Brier(candidate)",
              uncertainty="Patient-cluster bootstrap, nodule weighted, fixed OOF predictions; no refitting",
              replicates=DRAWS,endpoint="radiologist suspicion only",split="train",method=PLAN)
    dump(report,meta)
    try:
        log("[1/5] 核对第21步历史模型、原始训练清单、患者五折、纹理和近邻库")
        d=sources(meta)
        log("[2/5] 589 个结节基础预测核对完成，开始新实验")
        z,edges=ordinary(d)
        plan=experiment(d,z,edges,out)
        finish(d,z,edges,*plan,out)
    except BaseException as exc:
        meta.update(status="failed",reason=str(exc),traceback=traceback.format_exc(),elapsed_seconds=time.monotonic()-START)
        dump(report,meta)
        print("审核未通过或运行被中断，详见",report,flush=True)
        raise


if __name__=="__main__":
    main()
