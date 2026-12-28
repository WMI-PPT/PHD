"""Step15-18：固定 50:50、单一全局权重、基础门控的患者级配对比较。
在 PyCharm 中选择 Step15-17 的 torch 环境，直接运行此文件。
仅使用已有训练集折外数据，无需训练神经网络。普通全局权重在每一次拟合中对所有病例恒定。
对待评价患者，在其原始留出折中仅用其余患者学习权重，不能把其他原折混入拟合。
所有模型权重均指注意力模型所占比例。B/M 代表医生低/高可疑度。
"""
import os
for var in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import hashlib
import json
import sys
import traceback
from datetime import datetime
from itertools import combinations
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
import scipy


import sklearn
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"H:\LIDC-IDRI-H1")
RUN17 = None  # 多个审核通过的版本时，指定第17步时间戳目录的完整路径
OUTPUT = ROOT / "step15" / "18_fixed_vs_adaptive"
SEED = 42
DRAWS = 2000
THRESHOLD = .5

GATE_L2 = .10
BASE = ["ct_confidence", "vote_margin", "ct_vote_disagree", "log_volume"]

FOLDS = range(1,6)
ARMS = ("ct_only","attention","uniform","similarity","fixed50","global_fit","gate_base","global_l2")
START = 0


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def load(path):
    return Path(path).read_text(encoding="utf-8-sig")


def tick(title, n, total, start):
    elapsed = monotonic()-start
    print(f"{title} {n}/{total} ({100*n/total:.1f}%)，总已用 {monotonic()-START:.1f} 秒，"
          f"预计本阶段剩余 {elapsed*(total-n)/n:.1f} 秒", flush=True)


def save(out, name, data):
    df = pd.DataFrame(data).reset_index(drop=True)
    file = out/(name+".csv")
    df.to_csv(file, index=False, encoding="utf-8-sig", float_format="%.17g")
    other = pd.read_csv(file, encoding="utf-8-sig")
    check(df.shape==other.shape and list(df)==list(other), "表格结构异常 "+name)
    for k in df:
        if pd.api.types.is_numeric_dtype(df[k]):
            check(np.allclose(df[k].to_numpy(float), other[k].to_numpy(float), atol=1e-10,
                              rtol=1e-10, equal_nan=True), f"{name} 数值回读不符 {k}")
        else:
            check(df[k].fillna("").astype(str).tolist()==other[k].fillna("").astype(str).tolist(),
                  f"{name} 文字回读不符 {k}")
    return other


def inputs(report):
    root17 = ROOT/"step15"/"17_vote_increment"
    files = [Path(RUN17)/"audit.json"] if RUN17 else sorted(root17.glob("*/audit.json"))
    good = []
    for path in files:
        r = json.loads(load(path))
        if (r.get("status")=="passed" and r.get("experiment")=="Step15-17"
                and r.get("scope")=="exploratory_train_oof"):
            good.append((path,r))
    check(len(good)==1, f"需唯一通过审核的 Step15-17，请指定 RUN17。候选 {[str(item[0]) for item in good]}")
    audit17, hist17 = good[0]
    check(hist17["features_base"]==BASE and hist17["gate_l2"]==GATE_L2 and hist17["threshold"]==THRESHOLD
          and hist17["patient_exclusions"]==370 and hist17["fits"]==1480, "Step15-17 配置非预期")
    path = Path(hist17["source"])/"audit.json"
    a = json.loads(load(path))
    check(a.get("status")=="passed" and a.get("experiment")=="Step15-16" and
          a.get("scope")=="train_oof" and a.get("source_split")=="train", "历史 Step15-16 未通过")
    folder = path.parent
    check(a["finished_models"]==20 and a["patient_overlap"]==0 and a["matched_oof_neighbors"]==2945
          and a["config"]["top_k"]==5 and a["config"]["folds"]==5
          and a["config"]["threshold_M"]==.5, "历史实验设置不一致")
    report.update(source=str(folder),input_sha256={str(path):sha(path)})
    report["source17"] = str(audit17.parent)
    report["input_sha256"][str(audit17)] = sha(audit17)
    hist = {Path(p):v for p,v in a["input_sha256"].items()}

    def locked(p,expected):
        check(p.is_file() and sha(p)==expected,"输入文件版本不同或缺失 "+str(p))
        report["input_sha256"][str(p)] = expected
        return read(p)

    def prior(name):
        return locked(folder/name,a["output_sha256"][name])

    d = prior("oof_predictions.csv").sort_values("nodule_id").reset_index(drop=True)
    roster = prior("patient_folds.csv").set_index("patient_id")
    links = prior("retrieval_neighbors.csv")
    doctors = prior("reader_predictions.csv")
    checks = prior("model_audit.csv")
    tr_path = ROOT/"step3_random"/"train.csv"
    tr = locked(tr_path,hist[tr_path]).set_index("nodule_id")
    qc_path = Path(a["reader_source"])/"reader_qc.csv"
    qc = locked(qc_path,hist[qc_path])
    ids = pd.Index(d.nodule_id)
    check(ids.is_unique and len(ids)==589 and d.patient_id.nunique()==370
          and set(d.label)=={0,1} and d.label.sum()==285 and set(d.heldout_fold)==set(FOLDS)
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and d.groupby("heldout_fold").label.nunique().eq(2).all(), "训练结节、标签或分折异常")
    check(set(roster.index)==set(d.patient_id) and roster.index.is_unique and
          np.array_equal(roster.loc[d.patient_id].heldout_fold,d.heldout_fold)
          and np.array_equal(roster.nodules,d.groupby("patient_id").size().reindex(roster.index)),
          "患者分折表无法复现")
    check(set(tr.index)==set(ids) and tr.index.is_unique and tr.split.eq("train").all(), "训练清单异常")
    tr = tr.loc[ids].reset_index()
    check(tr.patient_id.equals(d.patient_id) and tr.label.equals(d.label), "训练样本未对齐")
    for field in ("patient_id","study_uid","series_uid","image_sha256","volume_path"):
        check(d.groupby(tr[field]).heldout_fold.nunique().eq(1).all() and tr[field].ne("").all(),
              field+" 缺失或跨折")
    check(len(checks)==20 and set(checks["mode"])=={"ct_only","attention","uniform","similarity"}
          and checks.groupby("mode").fold.nunique().eq(5).all(), "历史检查点不全")
    d["volume_mm3"] = tr.resampled_mask_voxels.astype(float)
    check((d.volume_mm3>0).all() and np.isfinite(d.volume_mm3).all(), "体积非法")
    d["log_volume"] = np.log(d.volume_mm3)
    d["ct_confidence"] = abs(d.p_ct_only-.5)
    for method in ARMS[:4]:
        p = d["p_"+method]
        pred = p.ge(.5).astype(int)
        check(p.between(0,1).all() and pred.equals(d["pred_"+method])
              and np.array_equal((pred!=d.label).astype(int),d["error_"+method]),method+" 历史预测不符")
    labels = d.label.to_numpy()
    patients = d.patient_id.to_numpy()
    folds = d.heldout_fold.to_numpy()
    check(len(links)==len(d)*5 and not links.duplicated(["query_nodule_id","rank"]).any(),
          "共识检索行数或排名不完整")
    links = links.sort_values(["query_nodule_id","rank"])
    check(np.array_equal(links.query_nodule_id,np.repeat(ids,5))
          and np.array_equal(links["rank"],np.tile(np.arange(1,6),len(d))), "Top-5 排名异常")

    def verify(query,ref):
        check((query>=0).all() and (ref>=0).all() and len(query)==len(ref)
              and (folds[ref]!=folds[query,None]).all() and (patients[ref]!=patients[query,None]).all()
              and all(len(set(g))==5 for g in patients[ref]),"检索存在跨折泄露、自身或重复患者")
        return labels[ref].mean(axis=1)

    ref = ids.get_indexer(links.neighbor_nodule_id).reshape(-1,5)
    votes = verify(np.arange(len(ids)),ref)
    check(np.array_equal(labels[ref].ravel(),links.neighbor_label)
          and np.array_equal(patients[ref].ravel(),links.neighbor_patient_id)
          and np.array_equal(links.heldout_fold,np.repeat(folds,5))
          and np.array_equal(links.query_patient_id,np.repeat(patients,5)), "共识参考身份或标签异常")
    check(np.allclose(votes,d.consensus_vote) and np.allclose(abs(votes-.5),d.vote_margin)
          and np.array_equal((votes>=.5)!=(d.p_ct_only>=.5),d.ct_vote_disagree),"共识投票复核失败")
    qc = qc[qc.valid==1]
    key = ["nodule_id","session"]
    check(len(qc)==len(doctors)==a["valid_reader_masks"] and not doctors.duplicated(key).any()
          and not qc.duplicated(key).any() and set(map(tuple,doctors[key].values))==set(map(tuple,qc[key].values)),
          "医生轮廓会话不匹配")
    q = ids.get_indexer(doctors.nodule_id)
    nb = np.column_stack([ids.get_indexer(doctors[f"neighbor_{k}"]) for k in range(1,6)])
    rv = verify(q,nb)
    check(np.array_equal(doctors.patient_id,patients[q]) and np.array_equal(doctors.heldout_fold,folds[q])
          and np.allclose(doctors.ct_only,d.p_ct_only.to_numpy()[q],atol=2e-6,rtol=0)
          and np.allclose(rv,doctors.vote), "单人轮廓分数或身份核对失败")
    diffs = []
    for nid,g in doctors.assign(replay_vote=rv).groupby("nodule_id"):
        vals = g.replay_vote.to_numpy()
        if len(vals)>=2:
            diffs.append(dict(nodule_id=nid,num=len(vals),
                              gap=np.mean([abs(u-v) for u,v in combinations(vals,2)])))
    detail = pd.DataFrame(diffs).set_index("nodule_id").reindex(ids)
    check(detail.gap.notna().all() and np.allclose(detail.gap,d.gap_vote)
          and np.array_equal(detail.num,d.readers)
          and np.array_equal(np.where(detail.gap>=.2-1e-10,"high","low"),d.instability),
          "投票波动复现失败")
    # 只用其他患者参考标签计算的医生投票差。医生本人的可疑度评分不进入模型。
    d["gap_vote"] = detail.gap.to_numpy()
    d["vote_margin"] = abs(votes-.5)
    d["gap_per_vote"] = d.gap_vote/.2
    d["ct_correct"] = 1-d.error_ct_only
    d["harm"] = (d.ct_correct.eq(1)&d.error_attention.eq(1)).astype(int)
    d["corrected"] = (d.ct_correct.eq(0)&d.error_attention.eq(0)).astype(int)
    check(d.harm.sum()==34 and d.corrected.sum()==69 and d.ct_correct.sum()==469
          and d.instability.eq("high").sum()==126, "与该次 Step15-16 基线不符，请检查运行版本")
    report.update(patient_overlap=0,patients=d.patient_id.nunique(),nodules=len(d),reader_masks=len(doctors),
                  original_harmed=int(d.harm.sum()),original_corrected=int(d.corrected.sum()))
    # 按 ID 对齐历史折外结果，仅用于复现核对，所有新权重均重新估计。
    hist_pred = locked(audit17.parent/"case_predictions.csv", hist17["output_sha256"]["case_predictions.csv"])
    hist_fit = locked(audit17.parent/"fit_audit.csv", hist17["output_sha256"]["fit_audit.csv"])
    check(len(hist_pred)==len(d) and hist_pred.nodule_id.is_unique and set(hist_pred.nodule_id)==set(d.nodule_id),
          "第17步缺少患者或结节")
    hist_pred = hist_pred.set_index("nodule_id").loc[d.nodule_id].reset_index()
    for col in ["patient_id","label","heldout_fold",*BASE,"p_ct_only","p_attention","p_uniform","p_similarity"]:
        if col=="patient_id":
            check(np.array_equal(d[col],hist_pred[col]),"历史患者不符")
        else:
            check(np.allclose(d[col],hist_pred[col],rtol=0,atol=1e-10),"历史数据不符 "+col)
    base_fit = hist_fit[(hist_fit.task=="gate")&(hist_fit.model=="base")].set_index("excluded_patient")
    check(base_fit.index.is_unique and set(base_fit.index)==set(d.patient_id)
          and base_fit.patient_overlap.eq(0).all(), "历史排除记录异常")
    return d,hist_pred,base_fit


def standardize(raw,fit,test):
    mu = raw[fit].mean(0)
    sd = raw[fit].std(0)
    sd[sd<1e-10] = 1.
    z = (raw-mu)/sd
    return np.c_[np.ones(len(fit)),z[fit]], np.c_[np.ones(len(test)),z[test]], mu, sd


def fit_gate(X,y,ct,attention):
    # 直接最小化平方误差。模型只见可用输入，CT 是否判对仅用于分析。
    # g=clip(0.5+Xb,0,1)，以 CT 为起点。正则约束整个修正（含常数），固定强度。
    delta = attention-ct
    a = X*delta[:,None]
    target = y-ct-.5*delta
    return np.linalg.solve(a.T@a + GATE_L2*np.eye(X.shape[1]),a.T@target)




def replay(d, old, coeff):
    p=d.p_ct_only.to_numpy(float)
    a=d.p_attention.to_numpy(float)
    y=d.label.to_numpy(float)
    pt=d.patient_id.to_numpy()
    f=d.heldout_fold.to_numpy()
    v=d[BASE].to_numpy(float)
    check(np.isfinite(v).all(),"门控输入存在无效值")
    n=len(d)
    ww={k:np.full(n,np.nan) for k in ("global_fit","global_l2","gate_base")}
    ww["fixed50"]=np.full(n,.5)
    coverage=np.zeros(n,int)
    records=[]
    times=monotonic()
    for fold in FOLDS:
        group=np.unique(pt[f==fold])
        for patient in group:
            held=np.flatnonzero(pt==patient)
            fit=np.flatnonzero((pt!=patient)&(f==fold))
            check(len(held)>0 and (f[held]==fold).all() and set(f[fit])=={fold}
                  and len(set(pt[fit]))==len(group)-1 and not set(pt[fit])&set(pt[held]),
                  "患者排除失败")
            # 每一拟合只估计一个常数，对当前拟合集的所有病例共用，不使用体积或置信度。
            # all cases: p = p_CT + w * (p_TGRA - p_CT), 0<=w<=1
            delta=a[fit]-p[fit]
            den=float(delta@delta)
            num=float(delta@(y[fit]-p[fit]))
            raw_global=num/den if den>1e-14 else .5
            w_const=float(np.clip(raw_global,0.,1.))
            # 用 Step17 一样的截距惩罚再做一次敏感性比较，分离收缩和逐例调节。
            w_l2=float(np.clip((num+.5*GATE_L2)/(den+GATE_L2),0.,1.))
            train,test,mu,sd=standardize(v,fit,held)
            b=fit_gate(train,y[fit],p[fit],a[fit])
            w_case=np.clip(.5+test@b,0.,1.)
            w_intercept=np.clip(.5+fit_gate(train[:,:1],y[fit],p[fit],a[fit])[0],0.,1.)
            check(abs(w_intercept-w_l2)<1e-11, "常数门控闭式解与截距模型不符")
            residual=y[fit]-p[fit]-w_const*delta
            check(all(residual@residual<=np.sum((y[fit]-p[fit]-u*delta)**2)+1e-10
                      for u in (0.,.5,1.,w_l2)), "全局权重未最小化拟合集 Brier")
            row=coeff.loc[patient]
            check(int(row.heldout_fold)==fold and row.fit_nodules==len(fit) and row.held_nodules==len(held)
                  and row.fit_patients==len(group)-1, "历史拟合患者数不符")
            for values,fields in ((b,["intercept"]+["coef_"+k for k in BASE]),
                                  (mu,["mean_"+k for k in BASE]),(sd,["sd_"+k for k in BASE])):
                check(np.allclose(values,row[fields].to_numpy(float),atol=2e-8,rtol=1e-9),
                      "未能复现 Step15-17 系数或标准化 "+patient)
            ww["global_fit"][held]=w_const
            ww["global_l2"][held]=w_l2
            ww["gate_base"][held]=w_case
            coverage[held]+=1
            records.append(dict(heldout_fold=fold,excluded_patient=patient,fit_nodules=len(fit),
                       held_nodules=len(held),fit_patients=len(group)-1,patient_overlap=0,
                       normal_numerator=num,normal_denominator=den,global_unclipped=raw_global,
                       global_fit=w_const,global_l2=w_l2,gate_intercept=b[0],
                       **{"coef_"+k:t for k,t in zip(BASE,b[1:])},
                       **{"mean_"+k:t for k,t in zip(BASE,mu)},**{"sd_"+k:t for k,t in zip(BASE,sd)}))
            if len(records)==1 or len(records)%50==0 or len(records)==d.patient_id.nunique():
                tick("[2/5] 逐患者拟合常数权重、复现第17步门控",len(records),d.patient_id.nunique(),times)
    check((coverage==1).all() and len(records)==370,"折外覆盖不完整")
    for mode,w in ww.items():
        check(np.isfinite(w).all() and ((w>=0)&(w<=1)).all(),"权重越界")
        d["weight_"+mode]=w
        d["p_"+mode]=np.clip(p+w*(a-p),0,1)
    check(np.allclose(d.p_gate_base,old.p_gate_base,atol=1e-9,rtol=0) and
          np.allclose(d.weight_gate_base,old.weight_base,atol=1e-9,rtol=0) and
          np.array_equal(d.p_gate_base>=.5, old.pred_gate_base),"第17步逐例预测未复现")
    check(np.allclose((d.p_gate_base-y)**2,old.brier_gate_base,rtol=0,atol=2e-9),
          "第17步逐例 Brier 分数不一致")
    for mode in ARMS:
        prob=d["p_"+mode]
        pred=(prob>=THRESHOLD).astype(int)
        d["pred_"+mode]=pred
        d["brier_"+mode]=(prob-y)**2
        d["corrected_"+mode]=((pred==y)&(d.ct_correct==0)).astype(int)
        d["harmed_"+mode]=((pred!=y)&(d.ct_correct==1)).astype(int)
    d["weight_delta"]=d.weight_gate_base-d.weight_global_fit
    d["brier_gain_vs_global"]=d.brier_global_fit-d.brier_gate_base
    d["brier_gain_vs_half"]=d.brier_fixed50-d.brier_gate_base
    d["global_gain_vs_half"]=d.brier_fixed50-d.brier_global_fit
    return d,records


def weights(d):
    rng = np.random.default_rng(SEED)
    patients,idx = np.unique(d.patient_id,return_inverse=True)
    pf = d.groupby("patient_id").heldout_fold.first().reindex(patients).to_numpy()
    w = np.zeros((DRAWS+1,len(patients)),np.int32)
    w[0] = 1
    for f in FOLDS:
        use = pf==f
        n = use.sum()
        w[1:,use] = rng.multinomial(n,np.full(n,1./n),size=DRAWS)
    check((w.sum(axis=1)==len(patients)).all(), "患者重抽样计数失败")
    return w[:,idx]


def div(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)


def ci(arr):
    keep = arr[1:][np.isfinite(arr[1:])]
    lo,hi = np.percentile(keep,[2.5,97.5]) if len(keep)>=.95*DRAWS else (np.nan,np.nan)
    return dict(estimate=arr[0],ci_low=lo,ci_high=hi,valid_boot=len(keep))


def metrics(y,p,w):
    # 对分数平局给半分。首行权重全部为 1，回查 sklearn 点估计。
    order = np.argsort(-p,kind="stable")
    starts = np.flatnonzero(np.r_[True,np.diff(p[order])!=0])
    pred = (p>=THRESHOLD).astype(int)
    n = w.sum(1)
    tp,tn = w@(pred*y),w@((1-pred)*(1-y))
    fp,fn = w@(pred*(1-y)),w@((1-pred)*y)
    auc,ap = [],[]
    for b in range(0,len(w),80):
        a = w[b:b+80,order].astype(float)
        pos = np.add.reduceat(a*y[order],starts,axis=1)
        neg = np.add.reduceat(a*(1-y[order]),starts,axis=1)
        t,u = np.cumsum(pos,axis=1),np.cumsum(neg,axis=1)
        auc.append(div((neg*(t-.5*pos)).sum(1),pos.sum(1)*neg.sum(1)))
        ap.append(div((pos*div(t,np.maximum(t+u,1))).sum(1),pos.sum(1)))
    auc,ap = np.concatenate(auc),np.concatenate(ap)
    f1_m = div(2*tp,2*tp+fp+fn)
    f1_b = div(2*tn,2*tn+fp+fn)
    result = dict(auc=auc,average_precision=ap,brier=div(w@((y-p)**2),n),accuracy=div(tp+tn,n),
                  precision_B=div(tn,tn+fn),precision_M=div(tp,tp+fp),recall_B=div(tn,tn+fp),
                  recall_M=div(tp,tp+fn),f1_B=f1_b,f1_M=f1_m,f1_macro=(f1_m+f1_b)*.5)
    check(abs(auc[0]-roc_auc_score(y,p))<1e-10 and abs(ap[0]-average_precision_score(y,p))<1e-10
          and abs(result["brier"][0]-np.mean((p-y)**2))<1e-10, "指标独立复算失败")
    return result




CONTRASTS = (
    ("gate_base","global_fit","primary"),
    ("gate_base","fixed50","secondary"),
    ("global_fit","fixed50","secondary"),
    ("gate_base","global_l2","sensitivity"),
    ("gate_base","uniform","exploratory"),
    ("gate_base","attention","exploratory"),
    ("gate_base","ct_only","exploratory"),
    ("fixed50","attention","exploratory"),
    ("global_fit","attention","exploratory"),
    ("gate_base","similarity","exploratory"),
)
GROUPS = ("all","high","low")


def describe(d,out,w):
    y=d.label.to_numpy(int)
    folds=d.heldout_fold.to_numpy()
    reports,folds_out,cms,by_arm,paired,stored=[],[],[],{},[],{}
    fig,axes=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    start=monotonic()
    for num,m in enumerate(ARMS,1):
        p=d["p_"+m].to_numpy(float)
        est=metrics(y,p,w)
        by_arm[m]=est
        for key,z in est.items():
            reports.append(dict(method=m,metric=key,**ci(z)))
        for fold in [0,*FOLDS]:
            ok=(folds==fold) if fold else np.ones(len(d),bool)
            actual=y[ok]
            score=p[ok]
            pred=(score>=THRESHOLD).astype(int)
            tn,fp,fn,tp=confusion_matrix(actual,pred,labels=[0,1]).ravel()
            folds_out.append(dict(method=m,fold=fold,patients=d.patient_id[ok].nunique(),nodules=len(score),
                                  auc=roc_auc_score(actual,score),accuracy=(actual==pred).mean(),
                                  brier=np.mean((actual-score)**2),M_recall=tp/(tp+fn),B_recall=tn/(tn+fp)))
            cms.append(dict(method=m,fold=fold,TN=tn,FP=fp,FN=fn,TP=tp))
        if m not in ("similarity","global_l2"):
            fpr,tpr,_=roc_curve(y,p)
            axes[0].plot(fpr,tpr,label=f"{m}  {est['auc'][0]:.4f}",lw=1.6)
        tick("[3/5] 配对重采样与性能复核",num,len(ARMS),start)
    save(out,"metrics",reports)
    save(out,"fold_metrics",folds_out)
    save(out,"confusion_matrices",cms)
    for method,ref,role in CONTRASTS:
        for metric in ("brier","auc","accuracy","f1_macro","average_precision"):
            sign=-1 if metric=="brier" else 1
            delta=sign*(by_arm[method][metric]-by_arm[ref][metric])
            stored[f"{method}_vs_{ref}_{metric}"]=delta[1:]
            paired.append(dict(candidate=method,reference=ref,metric=metric,
                               analysis=role if metric=="brier" else "supporting",
                               positive_favors="candidate",formula="ref-candidate" if sign<0 else "candidate-ref",
                               **ci(delta)))
    result=save(out,"paired_differences",paired)
    np.savez_compressed(out/"paired_draws.npz",**stored)
    with np.load(out/"paired_draws.npz",allow_pickle=False) as dat:
        check(set(dat.files)==set(stored) and all(np.array_equal(dat[k],z,equal_nan=True) for k,z in stored.items()),
              "配对样本回读错误")
    axes[0].plot([0,1],[0,1],":",color="grey")
    axes[0].legend(fontsize=8,loc="lower right")
    axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="Training OOF ROC")
    ax=axes[1]
    sub=result[result.metric.eq("brier")].iloc[:6].iloc[::-1]
    for k,row in enumerate(sub.itertuples()):
        ax.plot([row.ci_low,row.ci_high],[k,k],lw=2,color="#316e84")
        ax.scatter(row.estimate,k,color="#eb762f" if row.analysis=="primary" else "#316e84",s=36)
    ax.set_yticks(range(len(sub)),[f"{a} vs {b}" for a,b in zip(sub.candidate,sub.reference)],fontsize=8)
    ax.axvline(0,color="grey",ls="--")
    ax.set(xlabel="Reference Brier minus candidate Brier",title="Paired differences (95% CI)")
    fig.savefig(out/"roc_and_brier.png",dpi=220)
    plt.close(fig)
    fig,panels=plt.subplots(2,4,figsize=(13,6),layout="constrained")
    for ax,m in zip(panels.flat,ARMS):
        cm=confusion_matrix(y,d["pred_"+m],labels=[0,1])
        ax.imshow(cm,cmap="Blues",vmin=0,vmax=310)
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=["Low","High"],yticklabels=["Low","High"],
               title=m,xlabel="Predicted",ylabel="Reader label")
        for (i,j),val in np.ndenumerate(cm):
            ax.text(j,i,str(val),ha="center",va="center",color="white" if val>165 else "black")
    fig.savefig(out/"confusion_matrices.png",dpi=180)
    plt.close(fig)
    return result


def clinical_changes(d,w,out):
    summary,rows,weights_info=[],[],[]
    compare=("global_fit","fixed50","global_l2","attention","uniform")
    for group in GROUPS:
        use=np.ones(len(d),bool) if group=="all" else (d.instability==group).to_numpy()
        part=d.loc[use]
        z=w[:,use].astype(float)
        count=z.sum(1)
        good=z@part.ct_correct.to_numpy(float)
        bad=count-good
        for m in ARMS:
            corrected=z@part["corrected_"+m].to_numpy(float)
            harmed=z@part["harmed_"+m].to_numpy(float)
            row=dict(group=group,method=m,patients=part.patient_id.nunique(),nodules=len(part),
                     ct_correct=int(good[0]),ct_wrong=int(bad[0]),corrected=int(corrected[0]),
                     harmed=int(harmed[0]),net=int(corrected[0]-harmed[0]))
            for k,arr in (("harm_rate",div(harmed,good)),("correction_rate",div(corrected,bad)),
                          ("net_accuracy",div(corrected-harmed,count)),("brier",div(z@part["brier_"+m].to_numpy(),count))):
                res=ci(arr)
                row[k]=res["estimate"]
                row[k+"_low"]=res["ci_low"]
                row[k+"_high"]=res["ci_high"]
            summary.append(row)
        for ref in compare:
            correct_ref=part["pred_"+ref].to_numpy()==part.label.to_numpy()
            correct_gate=part.pred_gate_base.to_numpy()==part.label.to_numpy()
            rescued=(~correct_ref)&correct_gate
            worsened=correct_ref&(~correct_gate)
            row=dict(group=group,reference=ref,candidate="gate_base",nodules=len(part),
                     changed_to_right=int(rescued.sum()),changed_to_wrong=int(worsened.sum()),
                     both_right=int((correct_ref&correct_gate).sum()),both_wrong=int((~correct_ref&~correct_gate).sum()),
                     net=int(rescued.sum()-worsened.sum()))
            for k,arr in (("brier_gain",div(z@(part["brier_"+ref]-part.brier_gate_base).to_numpy(),count)),
                          ("net_accuracy",div(z@(rescued.astype(float)-worsened),count)),
                          ("harm_reduction",div(z@(part["harmed_"+ref]-part.harmed_gate_base).to_numpy(),good)),
                          ("correction_gain",div(z@(part.corrected_gate_base-part["corrected_"+ref]).to_numpy(),bad))):
                bounds=ci(arr)
                row[k]=bounds["estimate"]
                row[k+"_low"]=bounds["ci_low"]
                row[k+"_high"]=bounds["ci_high"]
            rows.append(row)
        for name in ("fixed50","global_fit","global_l2","gate_base"):
            wt=part["weight_"+name].to_numpy()
            weights_info.append(dict(group=group,method=name,nodules=len(wt),mean=float(wt.mean()),
                 sd=wt.std(ddof=1),min=wt.min(),q25=np.quantile(wt,.25),median=np.median(wt),
                 q75=np.quantile(wt,.75),max=wt.max(),ct_only=int((wt==0).sum()),attention_only=int((wt==1).sum())))
    save(out,"weight_summary",weights_info)
    save(out,"direct_transitions",rows)
    return save(out,"corrections",summary)


def sensitivity(d,out):
    # 同一患者结节先取均值。附加单折与去掉单折后的差值，观察是否由某一折驱动。
    roster=[]
    for pid,g in d.groupby("patient_id",sort=True):
        roster.append(dict(patient_id=pid,heldout_fold=int(g.heldout_fold.iloc[0]),nodules=len(g),
                           delta_global=g.brier_gain_vs_global.mean(),delta_fixed=g.brier_gain_vs_half.mean(),
                           delta_global_fit_vs_fixed=g.global_gain_vs_half.mean()))
    pp=save(out,"per_patient",roster)
    table=[]
    for f in [0,*FOLDS]:
        for kind in (["pooled"] if f==0 else ["one_fold","omit_fold"]):
            sub=d if f==0 else d[(d.heldout_fold==f) if kind=="one_fold" else (d.heldout_fold!=f)]
            for m,ref in (("gate_base","global_fit"),("gate_base","fixed50"),("global_fit","fixed50")):
                gain=sub["brier_"+ref]-sub["brier_"+m]
                table.append(dict(analysis=kind,fold=f,method=m,reference=ref,nodules=len(sub),
                                  patients=sub.patient_id.nunique(),nodule_mean_gain=gain.mean(),
                                  patient_mean_gain=gain.groupby(sub.patient_id).mean().mean()))
    save(out,"fold_sensitivity",table)
    check(abs(pp.delta_global.mean()-table[0]["patient_mean_gain"])<1e-10,"患者平均结果核对失败")


def verify(out,back,fit,summary,paired,report):
    check(len(back)==589 and back.patient_id.nunique()==370 and back.nodule_id.is_unique
          and back.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and len(fit)==370 and fit.excluded_patient.is_unique and fit.patient_overlap.eq(0).all(),"回读患者分折错误")
    record=fit.set_index("excluded_patient").loc[back.patient_id]
    check(np.array_equal(record.heldout_fold,back.heldout_fold),"拟合折回读异常")
    v=record.gate_intercept.to_numpy().copy()
    for k in BASE:
        v+=(back[k].to_numpy()-record["mean_"+k].to_numpy())*record["coef_"+k].to_numpy()/record["sd_"+k].to_numpy()
    check(np.allclose(np.clip(.5+v,0,1),back.weight_gate_base,rtol=0,atol=1e-8),"系数回读失败")
    for m in ("fixed50","global_fit","global_l2","gate_base"):
        wt=back["weight_"+m].to_numpy()
        expected=(1.-wt)*back.p_ct_only.to_numpy()+wt*back.p_attention.to_numpy()
        check(np.allclose(expected,back["p_"+m],rtol=0,atol=1e-10),"融合回算失败 "+m)
    for item in summary.itertuples():
        g=back if item.group=="all" else back[back.instability==item.group]
        mis=(g["p_"+item.method]>=.5)!=g.label
        check(item.harmed==int((mis&g.ct_correct.eq(1)).sum()) and item.corrected==int((~mis&g.ct_correct.eq(0)).sum()),
              "纠错汇总复核失败")
    for row in paired[paired.metric=="brier"].itertuples():
        val=(back["brier_"+row.reference]-back["brier_"+row.candidate]).mean()
        check(abs(val-row.estimate)<1e-10 and row.valid_boot==DRAWS,"配对差值复算失败")
    for pic in out.glob("*.png"):
        check(pic.read_bytes()[:8]==b"\x89PNG\r\n\x1a\n","图形回读失败")
    for file,h in report["input_sha256"].items():
        check(sha(file)==h,"历史输入在运行时发生改变 "+file)


def main():
    global START
    START=monotonic()
    out=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(experiment="Step15-18",status="running",scope="exploratory_train_oof",
                script_sha256=sha(__file__),seed=SEED,bootstrap=DRAWS,features_base=BASE,
                gate_l2=GATE_L2,threshold=THRESHOLD,python=sys.version,sklearn=sklearn.__version__,
                pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,
                primary="Brier(global_fit) minus Brier(gate_base). Positive favors adaptive weighting.",
                method="Attention share w. Prob = CT + w*(attention-CT). fixed50 uses w=.5. global_fit is the "
                       "unpenalized least-squares constant clipped to [0,1] for each training subset. "
                       "global_l2 uses the same fixed penalty as the gate. The gate standardizes per fit, "
                       "then learns a ridge adjustment around 0.5 and clips predicted weights.",
                controls="Uniform = equal weights among the five neighbors inside Step16, distinct from fixed50. "
                         "All four single-model predictions come unchanged from Step16.",
                limits="Exploratory post-hoc reanalysis of train OOF. Each original heldout fold is isolated. "
                       "Target patient omitted in all weight fitting and standardization. No holdout model selection. "
                       "Paired fixed-prediction percentile intervals resample patients within folds, not model refits. "
                       "No multiplicity correction. Other arms, high/low volatility and classification metrics exploratory. "
                       "Endpoint: reader suspicion; B/M are historical names for low/high scores.",
                notes="Positive differences favor candidate. Brier gain = reference minus candidate. "
                      "Fold 0 = pooled. Ties at probability 0.5 predict high suspicion. "
                      "Coefficients in fit_audit are the excluded-patient-specific fits, not a deployment model.")
    def audit():
        report["elapsed_seconds"]=round(monotonic()-START,3)
        file=out/"audit.tmp"
        file.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        file.replace(out/"audit.json")
    print(f"Step15-18 输出目录 {out}。预计 5～60 秒，CPU 即可，进度会实时更新。",flush=True)
    audit()
    try:
        print("[1/5] 审核 Step15-17 与对应的 Step15-16 文件、训练患者和参考库",flush=True)
        d,old,coeff=inputs(report)
        print(f"清单通过：{d.patient_id.nunique()} 人、{len(d)} 个结节，原 5 折。",flush=True)
        audit()
        d,rows=replay(d,old,coeff)
        report.update(patient_exclusions=len(rows),patient_overlap=0,
                      replay_max_error=float(np.max(abs(d.p_gate_base-old.p_gate_base))))
        back=save(out,"case_predictions",d)
        fit=save(out,"fit_audit",rows)
        print("[3/5] 患者级配对重抽样 2000 次，输出性能、配对差与图像",flush=True)
        w=weights(d)
        paired=describe(d,out,w)
        print("[4/5] 核对逐例纠错、改错、分层表现和权重分布，约 1～10 秒",flush=True)
        summary=clinical_changes(d,w,out)
        sensitivity(d,out)
        print("[5/5] 回读各表及图表，复算权重并核对历史版本",flush=True)
        verify(out,back,fit,summary,paired,report)
        primary=paired[paired.analysis=="primary"]
        check(len(primary)==1,"主比较不唯一")
        report.update(primary_result=primary.iloc[0].to_dict(),status="passed",
                      output_sha256={p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!="audit.json"})
        audit()
        check(json.loads(load(out/"audit.json"))["status"]=="passed","审核记录异常")
        print("\n配对 Brier 改善（正值表示候选更好）")
        print(paired[paired.metric=="brier"].round(6).to_string(index=False))
        print("\n与 CT 相比的纠正和改错")
        print(summary[summary.group=="all"][["method","corrected","harmed","net","brier"]].round(6).to_string(index=False))
        print(f"审核通过。总用时 {monotonic()-START:.1f} 秒。结果目录 {out}",flush=True)
    except BaseException:
        report.update(status="failed",error=traceback.format_exc())
        audit()
        print(f"运行失败，请查看 {out/'audit.json'}",flush=True)
        raise


if __name__=="__main__":
    main()
