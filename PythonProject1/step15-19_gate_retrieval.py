"""Step15-19  固定同一套基础门控，比较三种检索融合分支。PyCharm 直接运行单个文件。
使用 Step15-18 的 Python 环境。只读训练集患者级历史 OOF，输出到 H 盘新目录。
主比较是门控后的交叉注意力相对门控后的平均、相似度加权。Brier 越小越好。
不训练 CT 网络，不读取验证集或测试集结节。所有病例分数指医生评定的影像可疑度。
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
RUN18 = None  # 多个审核通过的版本时，在此指定 Step15-18 的时间戳目录
OUTPUT = ROOT / "step15" / "19_gate_retrieval"
SEED = 42
DRAWS = 2000
THRESHOLD = .5

GATE_L2 = .10
BASE = ["ct_confidence", "vote_margin", "ct_vote_disagree", "log_volume"]

FOLDS = range(1,6)
BRANCHES = ("attention","uniform","similarity")
POLICIES = ("fixed50","global_fit","global_l2","gate")
ARMS = ("ct_only", *BRANCHES, *(policy+"_"+branch for branch in BRANCHES for policy in POLICIES))
GATES = tuple("gate_"+name for name in BRANCHES)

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
    root18 = ROOT/"step15"/"18_fixed_vs_adaptive"
    files = [Path(RUN18)/"audit.json"] if RUN18 else sorted(root18.glob("*/audit.json"))
    good = []
    for path in files:
        r = json.loads(load(path))
        if (r.get("status")=="passed" and r.get("experiment")=="Step15-18"
                and r.get("scope")=="exploratory_train_oof"):
            good.append((path,r))
    check(len(good)==1, f"需唯一通过审核的 Step15-18，请指定 RUN18。候选 {[str(item[0]) for item in good]}")
    audit18,hist18 = good[0]
    check(hist18["patient_overlap"]==0 and hist18["patient_exclusions"]==370
          and hist18["gate_l2"]==GATE_L2 and hist18["features_base"]==BASE
          and hist18["replay_max_error"]<1e-8, "第18步审核或配置不符")
    audit17 = Path(hist18["source17"])/"audit.json"
    hist17 = json.loads(load(audit17))
    check(hist17["status"]=="passed" and hist17["experiment"]=="Step15-17","第17步审核不通过")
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
    report["source18"]=str(audit18.parent)
    for old_file,old_sha in report["input_sha256"].items():
        check(hist18["input_sha256"].get(old_file)==old_sha,"与第18步历史链不一致 "+old_file)
    report["input_sha256"][str(audit18)]=sha(audit18)
    reference=locked(audit18.parent/"case_predictions.csv", hist18["output_sha256"]["case_predictions.csv"])
    check(len(reference)==len(d) and set(reference.nodule_id)==set(d.nodule_id),"Step18 结节不匹配")
    reference=reference.set_index("nodule_id").loc[d.nodule_id].reset_index()
    check(reference.patient_id.equals(d.patient_id) and np.array_equal(reference.label,d.label)
          and np.array_equal(reference.heldout_fold,d.heldout_fold),"Step18 结节身份不一致")
    for k in [*BASE,"p_ct_only","p_uniform","p_similarity","p_attention"]:
        check(np.allclose(d[k],reference[k],rtol=0,atol=1e-10),"Step18 共同字段不同 "+k)
    return d,hist_pred,base_fit,reference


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




def replay(d,old,coeff,branch):
    p=d.p_ct_only.to_numpy(float)
    a=d["p_"+branch].to_numpy(float)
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
            if branch=="attention":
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
            records.append(dict(branch=branch,heldout_fold=fold,excluded_patient=patient,fit_nodules=len(fit),
                       held_nodules=len(held),fit_patients=len(group)-1,patient_overlap=0,
                       normal_numerator=num,normal_denominator=den,global_unclipped=raw_global,
                       global_fit=w_const,global_l2=w_l2,gate_intercept=b[0],
                       **{"coef_"+k:t for k,t in zip(BASE,b[1:])},
                       **{"mean_"+k:t for k,t in zip(BASE,mu)},**{"sd_"+k:t for k,t in zip(BASE,sd)}))
            if len(records)==1 or len(records)%50==0 or len(records)==d.patient_id.nunique():
                tick("[2/5] 逐患者拟合常数权重、复现第17步门控",len(records),d.patient_id.nunique(),times)
    check((coverage==1).all() and len(records)==370,"折外覆盖不完整")
    for mode,w in ww.items():
        check(np.isfinite(w).all() and np.all((w>=0)&(w<=1)), "权重范围异常")
        arm=("gate" if mode=="gate_base" else mode)+"_"+branch
        d["weight_"+arm]=w
        d["p_"+arm]=np.clip(p+w*(a-p),0,1)
    if branch=="attention":
        check(np.allclose(d.p_gate_attention,old.p_gate_base,atol=1e-9,rtol=0) and
              np.allclose(d.weight_gate_attention,old.weight_base,atol=1e-9,rtol=0) and
              np.array_equal(d.p_gate_attention>=.5, old.pred_gate_base),"第17步逐例预测未复现")
    return records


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






# 仅两个主对比，同时报告名义95%和两项Bonferroni 97.5%区间。
# 若差值为正，表示行中的候选组更好。其他差值为辅助/探索性。
CONTRASTS=[
    ("gate_attention","gate_uniform","primary"),
    ("gate_attention","gate_similarity","primary"),
    ("gate_similarity","gate_uniform","secondary"),
    ("attention","uniform","ungated"),
    ("attention","similarity","ungated"),
    ("similarity","uniform","ungated")]
for branch in BRANCHES:
    for ref,role in ((branch,"retrieval_original"),("ct_only","ct_baseline"),
                     ("global_fit_"+branch,"adaptive_vs_global"),("fixed50_"+branch,"adaptive_vs_half"),
                     ("global_l2_"+branch,"adaptive_vs_l2")):
        CONTRASTS.append(("gate_"+branch,ref,role))
    CONTRASTS.append(("global_fit_"+branch,"fixed50_"+branch,"global_vs_half"))


def fit_all(d,old,coeff,ref,report):
    records=[]
    for branch in BRANCHES:
        records.extend(replay(d,old,coeff,branch))
    audit=pd.DataFrame(records)
    check(len(audit)==1110 and not audit.duplicated(["branch","excluded_patient"]).any()
          and (audit.groupby("excluded_patient").branch.nunique()==3).all(),"患者排除记录异常")
    for col in ("heldout_fold","fit_nodules","fit_patients","held_nodules",*["mean_"+k for k in BASE],*["sd_"+k for k in BASE]):
        check(audit.groupby("excluded_patient")[col].nunique().eq(1).all(),"三组门控没有共享拟合布局 "+col)
    errors={}
    for mode,col in (("fixed50","fixed50"),("global_fit","global_fit"),("global_l2","global_l2"),("gate","gate_base")):
        for stem in ("p_","weight_"):
            new=d[stem+mode+"_attention"].to_numpy()
            previous=ref[stem+col].to_numpy()
            errors[stem+col]=float(np.max(np.abs(new-previous)))
            check(errors[stem+col]<2e-9, "未复现 Step15-18 "+stem+col)
        check(np.array_equal(d["p_"+mode+"_attention"]>=.5,ref["pred_"+col]),"历史分类不符")
    report.update(replay_errors=errors, replay_max_error=max(errors.values()),fits=len(audit),
                  patient_exclusions=d.patient_id.nunique(),patient_overlap=0)
    y=d.label.to_numpy()
    added={}
    for m in ARMS:
        p=d["p_"+m].to_numpy()
        pred=(p>=THRESHOLD).astype(int)
        check(np.isfinite(p).all() and (p>=0).all() and (p<=1).all(),"概率异常 "+m)
        added["pred_"+m]=pred
        added["brier_"+m]=(p-y)**2
        added["corrected_"+m]=((pred==y)&(d.ct_correct.to_numpy()==0)).astype(int)
        added["harmed_"+m]=((pred!=y)&(d.ct_correct.to_numpy()==1)).astype(int)
    # 用同一批训练病例、同一套输入和算法分别估计系数；额外固定第18步的权重，隔离重新拟合的影响。
    for branch in BRANCHES:
        ct=d.p_ct_only.to_numpy()
        score=d["p_"+branch].to_numpy()
        added["shared_weight_"+branch]=ct+d.weight_gate_attention.to_numpy()*(score-ct)
    d=pd.concat([d.drop(columns=list(added),errors="ignore"),pd.DataFrame(added,index=d.index)],axis=1)
    return d,audit


def describe(d,out,w):
    y=d.label.to_numpy(int)
    folds=d.heldout_fold.to_numpy()
    reports,folds_out,cms,by_arm,paired,stored=[],[],[],{},[],{}
    fig,axes=plt.subplots(1,2,figsize=(14,5),layout="constrained")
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
        if m in ("ct_only",*BRANCHES,*GATES):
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
    axes[0].legend(fontsize=7,loc="lower right")
    axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="Training OOF ROC")
    ax=axes[1]
    sub=result[result.metric.eq("brier")].iloc[:6].iloc[::-1]
    for k,row in enumerate(sub.itertuples()):
        ax.plot([row.ci_low,row.ci_high],[k,k],lw=2,color="#316e84")
        ax.scatter(row.estimate,k,color="#eb762f" if row.analysis=="primary" else "#316e84",s=36)
    ax.set_yticks(range(len(sub)),[f"{a} vs {b}" for a,b in zip(sub.candidate,sub.reference)],fontsize=7)
    ax.axvline(0,color="grey",ls="--")
    ax.set(xlabel="Reference Brier minus candidate Brier",title="Paired differences (95% CI)")
    fig.savefig(out/"roc_and_brier.png",dpi=220)
    plt.close(fig)
    fig,panels=plt.subplots(4,4,figsize=(14,13),layout="constrained")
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




def additional(d,w,out,paired):
    # 主比较和机制检验均使用完全相同的患者抽样，主比较进行两项区间校正。
    count=w.sum(1)
    patients,ix=np.unique(d.patient_id,return_inverse=True)
    _,positions=np.unique(ix,return_index=True)
    inv_size=1./np.bincount(ix)[ix]
    pooled,interaction,folds,primary,desc=[],[],[],[],[]
    boot={}
    for m,ref,role in CONTRASTS:
        loss=(d["brier_"+ref]-d["brier_"+m]).to_numpy(float)
        draws=div(w@loss,count)
        pdraws=div(w@(loss*inv_size),w[:,positions].sum(1))
        check(abs(pdraws[0]-pd.Series(loss).groupby(d.patient_id).mean().mean())<1e-10,"患者等权复算失败")
        which=paired[(paired.candidate==m)&(paired.reference==ref)&(paired.metric=="brier")]
        check(len(which)==1 and abs(which.iloc[0].estimate-draws[0])<1e-10,"配对 Brier 复算错误")
        pooled.append(dict(candidate=m,reference=ref,unit="patient_mean",**ci(pdraws)))
        if role=="primary":
            lower,upper=np.percentile(draws[1:],[1.25,98.75])
            direction="inconclusive"
            if lower>0:
                direction="favors_attention"
            elif upper<0:
                direction="favors_comparator"
            primary.append(dict(candidate=m,reference=ref,metric="brier_gain",**ci(draws),
                family_low=lower,family_high=upper,folds_positive=sum(loss[d.heldout_fold==f].mean()>0 for f in FOLDS),
                patient_equal_gain=pdraws[0],direction=direction))
        for f in FOLDS:
            for scope in ("only","omit"):
                sel=(d.heldout_fold==f).to_numpy()
                if scope=="omit":
                    sel=~sel
                sub=d.loc[sel]
                folds.append(dict(candidate=m,reference=ref,fold=f,scope=scope,nodules=len(sub),
                    patients=sub.patient_id.nunique(),gain=loss[sel].mean(),
                    equal_patient_gain=pd.Series(loss[sel]).groupby(sub.patient_id.to_numpy()).mean().mean()))
    for br in BRANCHES:
        y=d.label.to_numpy()
        # 每个分支相对自身全局融合的自适应增益。
        gain=(d["brier_global_fit_"+br]-d["brier_gate_"+br]).to_numpy()
        boot[br]=div(w@gain,count)
        interaction.append(dict(analysis="gate_gain",branch=br,reference="own_global_fit",**ci(boot[br])))
        # 沿用注意力门控的折外权重，替换融合分数。这只是推理敏感性检查。
        z=d["shared_weight_"+br].to_numpy()
        desc.append(dict(branch=br,brier=np.mean((z-y)**2),auc=roc_auc_score(y,z),accuracy=np.mean((z>=.5)==y)))
        if br!="attention":
            delta=div(w@((z-y)**2-d.brier_gate_attention.to_numpy()),count)
            interaction.append(dict(analysis="shared_attention_weights",branch="attention",reference=br,**ci(delta)))
    for ref in BRANCHES[1:]:
        interaction.append(dict(analysis="difference_in_gate_gain",branch="attention",reference=ref,
                                **ci(boot["attention"]-boot[ref])))
    save(out,"patient_equal_sensitivity",pooled)
    save(out,"fold_sensitivity",folds)
    save(out,"gate_interactions",interaction)
    save(out,"frozen_weights",desc)
    return save(out,"primary_comparisons",primary)


def cases(d,w,out):
    summary,transitions,distributions=[],[],[]
    for name in ("all","high","low"):
        keep=np.ones(len(d),bool) if name=="all" else (d.instability==name).to_numpy()
        part=d.loc[keep]
        z=w[:,keep].astype(float)
        ns=z.sum(1)
        ct_ok=z@part.ct_correct.to_numpy(float)
        ct_bad=ns-ct_ok
        for arm in ARMS:
            corrected=z@part["corrected_"+arm].to_numpy(float)
            harmed=z@part["harmed_"+arm].to_numpy(float)
            row=dict(group=name,method=arm,nodules=len(part),patients=part.patient_id.nunique(),
                     ct_correct=int(ct_ok[0]),ct_wrong=int(ct_bad[0]),corrected=int(corrected[0]),
                     harmed=int(harmed[0]),net=int(corrected[0]-harmed[0]))
            for k,vals in (("harm_rate",div(harmed,ct_ok)),("correction_rate",div(corrected,ct_bad)),
                           ("brier",div(z@part["brier_"+arm].to_numpy(float),ns))):
                res=ci(vals)
                row[k]=res["estimate"]
                row[k+"_low"]=res["ci_low"]
                row[k+"_high"]=res["ci_high"]
            summary.append(row)
        for arm,ref,role in CONTRASTS:
            good=part["pred_"+arm].to_numpy()==part.label.to_numpy()
            before=part["pred_"+ref].to_numpy()==part.label.to_numpy()
            fixed=(~before)&good
            lost=before&(~good)
            row=dict(group=name,candidate=arm,reference=ref,nodules=len(part),patients=part.patient_id.nunique(),
                     changed_to_right=int(fixed.sum()),changed_to_wrong=int(lost.sum()),
                     both_right=int((good&before).sum()),both_wrong=int((~good&~before).sum()),
                     net=int(fixed.sum()-lost.sum()))
            for k,values in (("net_accuracy",div(z@(fixed.astype(float)-lost),ns)),
                   ("brier_gain",div(z@(part["brier_"+ref]-part["brier_"+arm]).to_numpy(),ns)),
                   ("harm_reduction",div(z@(part["harmed_"+ref]-part["harmed_"+arm]).to_numpy(),ct_ok)),
                   ("correction_gain",div(z@(part["corrected_"+arm]-part["corrected_"+ref]).to_numpy(),ct_bad))):
                ci0=ci(values)
                row[k]=ci0["estimate"]
                row[k+"_low"]=ci0["ci_low"]
                row[k+"_high"]=ci0["ci_high"]
            transitions.append(row)
        for b in BRANCHES:
            for policy in POLICIES:
                wt=part["weight_"+policy+"_"+b].to_numpy()
                distributions.append(dict(group=name,branch=b,policy=policy,nodules=len(wt),
                    mean=wt.mean(),sd=wt.std(ddof=1),median=np.median(wt),q25=np.quantile(wt,.25),
                    q75=np.quantile(wt,.75),min=wt.min(),max=wt.max(),ct_only=int(sum(wt==0)),branch_only=int(sum(wt==1))))
    save(out,"weight_summary",distributions)
    save(out,"direct_transitions",transitions)
    rows=save(out,"corrections",summary)
    return rows


def verify(out,back,fit,summary,paired,report):
    check(len(back)==589 and back.patient_id.nunique()==370 and back.nodule_id.is_unique
          and back.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and len(fit)==1110 and fit.groupby("excluded_patient").branch.nunique().eq(3).all(),
          "患者分折或模型参数表异常")
    for br in BRANCHES:
        rec=fit[fit.branch==br].set_index("excluded_patient").loc[back.patient_id]
        check(np.array_equal(rec.heldout_fold,back.heldout_fold),"排除患者的折号不一致")
        gate=rec.gate_intercept.to_numpy().copy()
        for k in BASE:
            gate+=(back[k].to_numpy()-rec["mean_"+k].to_numpy())*rec["coef_"+k].to_numpy()/rec["sd_"+k].to_numpy()
        for k,wt in (("gate",np.clip(.5+gate,0,1)),("fixed50",np.full(len(back),.5)),
                     ("global_fit",rec.global_fit.to_numpy()),("global_l2",rec.global_l2.to_numpy())):
            arm=k+"_"+br
            check(np.allclose(wt,back["weight_"+arm],rtol=0,atol=1e-8),"系数回读失败 "+arm)
            expected=(1.-wt)*back.p_ct_only.to_numpy()+wt*back["p_"+br].to_numpy()
            check(np.allclose(expected,back["p_"+arm],rtol=0,atol=1e-8),"融合回算失败 "+arm)
    for row in summary.itertuples():
        g=back if row.group=="all" else back[back.instability==row.group]
        mis=(g["p_"+row.method]>=THRESHOLD)!=g.label
        check(row.harmed==int((mis&g.ct_correct.eq(1)).sum()) and row.corrected==int((~mis&g.ct_correct.eq(0)).sum()),
              "纠错回读失败")
    for row in paired[paired.metric=="brier"].itertuples():
        gain=(back["brier_"+row.reference]-back["brier_"+row.candidate]).mean()
        check(abs(gain-row.estimate)<1e-10 and row.valid_boot==DRAWS,"回读差值异常")
    check(len(list(out.glob("*.png")))==2 and all(p.read_bytes()[:8]==b"\x89PNG\r\n\x1a\n" for p in out.glob("*.png")),
          "图形文件异常")
    for file,h in report["input_sha256"].items():
        check(sha(file)==h,"运行中历史输入变化 "+file)


def main():
    global START
    START=monotonic()
    out=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(experiment="Step15-19",status="running",scope="exploratory_train_oof",
                script_sha256=sha(__file__),seed=SEED,bootstrap=DRAWS,features_base=BASE,
                gate_l2=GATE_L2,threshold=THRESHOLD,python=sys.version,sklearn=sklearn.__version__,
                pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,
                primary="Two paired Brier gains: gate_uniform or gate_similarity Brier minus gate_attention Brier. "
                        "Positive favors learned attention. Bonferroni individual 97.5% two-sided percentile intervals for two contrasts.",
                fusion="p = CT + w*(branch-CT). All three gates have the same four consensus inputs, standardization, "
                       "penalty and patient exclusions. Each branch learns its own coefficients. Frozen weights diagnostic uses "
                       "the historical attention gate's OOF weight for the other branches, no refitting.",
                controls="Uniform and similarity are separate CT plus retrieval networks with five neighbors. "
                         "fixed50 denotes a 50/50 CT and branch blend. global_fit is an intercept-only constrained "
                         "least squares blend, global_l2 uses the gate's penalty around .5. Weight = share assigned to branch.",
                limits="Exploratory analysis after earlier experiments. Original training heldout folds kept separate, "
                       "leave one patient out within each fold. No validation/test cases. Fixed prediction, paired patient "
                       "bootstrap within original folds, no model refits in draws. Comparisons beyond two primary "
                       "Brier contrasts exploratory. Reader suspicion, not histology. A null difference does not establish equivalence.",
                notes="Positive differences favor candidate. Brier gain=reference minus candidate. All group estimates "
                      "are nodule-weighted unless marked patient-equal. High/low instability only for descriptive summaries. "
                      "Fold 0 pooled. Doctor scores and Step15-15 volatility excluded from gate features.")
    def audit():
        report["elapsed_seconds"]=round(monotonic()-START,3)
        file=out/"audit.tmp"
        file.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        file.replace(out/"audit.json")
    print(f"Step15-19 输出目录 {out}。预计 10～120 秒，CPU 即可，无需重训网络。",flush=True)
    audit()
    try:
        print("[1/5] 读取历史版本及哈希，复核纹理检索、医生轮廓、患者和分折",flush=True)
        d,previous,coef,ref=inputs(report)
        print(f"历史输入通过：{d.patient_id.nunique()} 人、{len(d)} 个结节，原 5 折。",flush=True)
        audit()
        d,records=fit_all(d,previous,coef,ref,report)
        print(f"第17、18步匹配通过，最大复现误差 {report['replay_max_error']:.3g}",flush=True)
        audit()
        back=save(out,"case_predictions",d)
        fit=save(out,"fit_audit",records)
        print(f"[3/5] 同一患者抽样表，配对重抽 {DRAWS} 次，生成 ROC、混淆矩阵与区间",flush=True)
        w=weights(d)
        paired=describe(d,out,w)
        print("[4/5] 逐例纠错、权重及敏感性分析，预计剩余 1～15 秒",flush=True)
        primary=additional(d,w,out,paired)
        summary=cases(d,w,out)
        print("[5/5] 文件回读、历史哈希和逐例复算审核",flush=True)
        verify(out,back,fit,summary,paired,report)
        check(len(primary)==2 and np.isfinite(primary[["estimate","family_low","family_high"]].to_numpy()).all(),
              "主比较结果不完整")
        report.update(status="passed",primary_result=primary.to_dict("records"),output_sha256={
            p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!="audit.json"})
        audit()
        check(json.loads(load(out/"audit.json"))["status"]=="passed","审核记录不完整")
        print("\n主比较 Brier 差值，正值有利于交叉注意力。family_low/high 为两项比较调整后的区间")
        print(primary.round(6).to_string(index=False))
        print("\n相对 CT 的纠错、改错与净多判对数")
        print(summary[summary.group=="all"][["method","corrected","harmed","net","brier"]].round(6).to_string(index=False))
        print(f"审核通过。用时 {monotonic()-START:.1f} 秒。结果目录 {out}",flush=True)
    except BaseException:
        report.update(status="failed",error=traceback.format_exc())
        audit()
        print(f"运行失败，请查看 {out/'audit.json'}",flush=True)
        raise


if __name__=="__main__":
    main()
