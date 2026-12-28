"""Step15-17 | 医生轮廓导致的纹理投票波动，对检索风险和融合的增量信息。
PyCharm 用 Step15-16 的 torch 环境直接运行。只读训练集折外数据，不训练 CT。
每个原留出折单独建模；每次排除当前患者所有结节。其余患者同样未参与该折基础模型训练。
本轮是小样本机制探索，非外部验证；医生评级标签仅反映影像可疑度。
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
from scipy.special import expit
from scipy.optimize import minimize
import sklearn
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, average_precision_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(r"H:\LIDC-IDRI-H1")
RUN16 = None  # 如果有多个审核通过的版本，填写 Step15-16 指定运行的时间戳目录
OUTPUT = ROOT / "step15" / "17_vote_increment"
SEED = 42
DRAWS = 2000
THRESHOLD = .5
RISK_L2 = 1.0
GATE_L2 = .10
BASE = ["ct_confidence", "vote_margin", "ct_vote_disagree", "log_volume"]
EXT = BASE + ["gap_vote"]
FOLDS = range(1,6)
ARMS = ("ct_only","attention","uniform","similarity","gate_base","gate_gap")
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
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, float_precision="round_trip")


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
    other = pd.read_csv(file, encoding="utf-8-sig", float_precision="round_trip")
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
    base = ROOT/"step15"/"16_attention_ablation"
    files = [Path(RUN16)/"audit.json"] if RUN16 else sorted(base.glob("*/audit.json"))
    good = []
    for path in files:
        a = json.loads(load(path))
        if (a.get("status")=="passed" and a.get("experiment")=="Step15-16"
                and a.get("scope")=="train_oof" and a.get("source_split")=="train"):
            good.append((path,a))
    check(len(good)==1, f"需唯一通过审核的 Step15-16，请指定 RUN16。候选 {[str(item[0]) for item in good]}")
    path, a = good[0]
    folder = path.parent
    check(a["finished_models"]==20 and a["patient_overlap"]==0 and a["matched_oof_neighbors"]==2945
          and a["config"]["top_k"]==5 and a["config"]["folds"]==5
          and a["config"]["threshold_M"]==.5, "历史实验设置不一致")
    report.update(source=str(folder),input_sha256={str(path):sha(path)})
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
    return d



def standardize(raw,fit,test):
    mu = raw[fit].mean(0)
    sd = raw[fit].std(0)
    sd[sd<1e-10] = 1.
    z = (raw-mu)/sd
    return np.c_[np.ones(len(fit)),z[fit]], np.c_[np.ones(len(test)),z[test]], mu, sd


def fit_risk(X,y):
    # 仅在 CT 已正确的子集中估计条件风险。该风险不可直接用作融合开关。
    check(len(np.unique(y))==2,"条件风险训练样本缺少一类")
    def fn(b):
        u = X@b
        return (np.logaddexp(0.,u).sum()-y@u+.5*RISK_L2*(b[1:]@b[1:]),
                X.T@(expit(u)-y)+RISK_L2*np.r_[0.,b[1:]])
    sol = minimize(fn,np.zeros(X.shape[1]),method="L-BFGS-B",jac=True,
                   options={"ftol":1e-13,"gtol":1e-8,"maxiter":500})
    check(np.isfinite(sol.x).all() and np.max(np.abs(sol.jac))<1e-4,"风险模型未收敛 "+str(sol.message))
    return sol.x


def fit_gate(X,y,ct,attention):
    # 直接最小化平方误差。模型只见可用输入，CT 是否判对仅用于分析。
    # g=clip(0.5+Xb,0,1)，以 CT 为起点。正则约束整个修正（含常数），固定强度。
    delta = attention-ct
    a = X*delta[:,None]
    target = y-ct-.5*delta
    return np.linalg.solve(a.T@a + GATE_L2*np.eye(X.shape[1]),a.T@target)


def crossfit(d):
    y = d.label.to_numpy(float)
    p = d.p_ct_only.to_numpy()
    a = d.p_attention.to_numpy()
    pts = d.patient_id.to_numpy()
    f = d.heldout_fold.to_numpy()
    vals = d[EXT].to_numpy(float)
    check(np.isfinite(vals).all(), "输入含非有限值")
    n = len(d)
    progress_start = monotonic()
    done = 0
    all_p = d.patient_id.nunique()
    diagnostics = []
    order = np.zeros(n,int)
    for name in ("base","gap"):
        for prefix in ("risk_","weight_","p_gate_"):
            d[prefix+name] = np.nan
    for fold in FOLDS:
        group = np.unique(pts[f==fold])
        for patient in group:
            held = np.flatnonzero(pts==patient)
            fit = np.flatnonzero((pts!=patient)&(f==fold))
            check(len(held) and (f[held]==fold).all() and not set(pts[fit])&set(pts[held])
                  and set(f[fit])=={fold} and len(set(pts[fit]))==len(group)-1,"患者排除错误")
            selected = fit[d.ct_correct.to_numpy()[fit]==1]
            for mode, fields in (("base",BASE),("gap",EXT)):
                raw = vals[:,:len(fields)]
                for task,index in (("gate",fit),("risk",selected)):
                    train,test,mu,sd = standardize(raw,index,held)
                    if task=="risk":
                        b = fit_risk(train,d.harm.to_numpy()[index])
                        d.loc[held,"risk_"+mode] = expit(test@b)
                    else:
                        b = fit_gate(train,y[index],p[index],a[index])
                        w = np.clip(.5+test@b,0.,1.)
                        d.loc[held,"weight_"+mode] = w
                        d.loc[held,"p_gate_"+mode] = np.clip(p[held]+w*(a[held]-p[held]),0.,1.)
                    diagnostics.append(dict(heldout_fold=fold,excluded_patient=patient,
                        task=task,model=mode,fit_patients=len(set(pts[index])),fit_nodules=len(index),
                        events=int(d.harm.iloc[index].sum()),held_nodules=len(held),patient_overlap=0,
                        intercept=b[0],**{"coef_"+k:v for k,v in zip(fields,b[1:])},
                        **{"mean_"+k:v for k,v in zip(fields,mu)},**{"sd_"+k:v for k,v in zip(fields,sd)}))
            order[held]+=1
            done += 1
            if done==1 or done%40==0 or done==all_p:
                tick("[2/5] 折内留一患者拟合风险与融合模型",done,all_p,progress_start)
    check((order==1).all() and len(diagnostics)==4*all_p, "患者折外覆盖不完整")
    for mode in ("base","gap"):
        for prefix in ("risk_","weight_","p_gate_"):
            check(d[prefix+mode].between(0,1).all(),"非有限或越界的折外分数")
    for method in ARMS:
        prob = d["p_"+method]
        pred = (prob>=THRESHOLD).astype(int)
        d["pred_"+method] = pred
        d["brier_"+method] = (prob-y)**2
        d["harmed_"+method] = ((pred!=y)&(d.ct_correct==1)).astype(int)
        d["corrected_"+method] = ((pred==y)&(d.ct_correct==0)).astype(int)
    d["brier_gain"] = d.brier_gate_base-d.brier_gate_gap
    d["avoided_harm"] = ((d.harm==1)&(d.harmed_gate_gap==0)).astype(int)
    d["lost_correction"] = ((d.corrected==1)&(d.corrected_gate_gap==0)).astype(int)
    return d,pd.DataFrame(diagnostics)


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


def compare(d, w, out):
    results, strata, differences, matrices, deltas = [], [], [], [], {}
    riskmask = d.ct_correct.to_numpy()==1
    tasks = {"risk":(["base","gap"], riskmask,d.harm.to_numpy(int)),
             "classification":(ARMS, np.ones(len(d),bool),d.label.to_numpy(int))}
    fig,axes = plt.subplots(1,2,figsize=(11,4.7),layout="constrained")
    for ax,(task,(names,ok,label)) in zip(axes,tasks.items()):
        y = label[ok]
        all_metrics = {}
        for name in names:
            score = d[("risk_" if task=="risk" else "p_")+name].to_numpy()[ok]
            values = metrics(y,score,w[:,ok])
            all_metrics[name] = values
            for key,vals in values.items():
                if task=="risk" and key not in ("auc","average_precision","brier"):
                    continue
                results.append(dict(task=task,method=name,metric=key,nodules=len(y),
                                    patients=d.patient_id[ok].nunique(),positives=int(y.sum()),**ci(vals)))
            fp,tp,_ = roc_curve(y,score)
            ax.plot(fp,tp,label=f"{name}  {values['auc'][0]:.3f}")
            for fold in [0,*FOLDS]:
                take = np.ones(len(y),bool) if not fold else (d.heldout_fold.to_numpy()[ok]==fold)
                target,prob = y[take],score[take]
                valid = len(np.unique(target))==2
                strata.append(dict(task=task,method=name,fold=fold,nodules=len(target),events=int(target.sum()),
                    auc=roc_auc_score(target,prob) if valid else np.nan,brier=np.mean((target-prob)**2),
                    average_precision=average_precision_score(target,prob) if valid else np.nan))
                if task=="classification":
                    tn,fp0,fn,tp0 = confusion_matrix(target,prob>=.5,labels=[0,1]).ravel()
                    matrices.append(dict(method=name,fold=fold,TN=tn,FP=fp0,FN=fn,TP=tp0))
        ax.plot([0,1],[0,1],":",color="grey")
        ax.legend(loc="lower right",fontsize=8)
        ax.set(title="Risk of losing a correct CT call" if task=="risk" else "Suspicion classification",
               xlabel="False positive rate",ylabel="True positive rate")
        contrasts = [("gap","base")] if task=="risk" else [
            ("gate_gap","gate_base"),("gate_gap","attention"),("gate_base","attention"),
            ("gate_gap","ct_only"),("gate_gap","uniform"),("gate_gap","similarity")]
        for candidate,ref in contrasts:
            for metric in ("brier","auc","average_precision") if task=="risk" else ("brier","auc","accuracy","f1_macro"):
                sign = -1 if metric=="brier" else 1
                diff = sign*(all_metrics[candidate][metric]-all_metrics[ref][metric])
                key = f"{task}_{candidate}_vs_{ref}_{metric}"
                deltas[key] = diff[1:]
                differences.append(dict(task=task,candidate=candidate,reference=ref,metric=metric,
                    direction="positive_is_better",formula="reference-candidate" if sign==-1 else "candidate-reference",
                    **ci(diff)))
    fig.savefig(out/"roc_comparison.png",dpi=220)
    plt.close(fig)
    save(out,"metrics",results)
    save(out,"fold_metrics",strata)
    save(out,"confusion_matrices",matrices)
    np.savez_compressed(out/"paired_draws.npz",**deltas)
    with np.load(out/"paired_draws.npz",allow_pickle=False) as data:
        check(all(np.array_equal(val,data[k],equal_nan=True) for k,val in deltas.items()),"重采样回读失败")
    return save(out,"paired_differences",differences)



def changes(d,w,out):
    summary, effects, per_patient = [], [], []
    for group,mask in (("all",np.ones(len(d),bool)),("high",d.instability.eq("high").to_numpy()),
                       ("low",d.instability.eq("low").to_numpy())):
        block = d[mask]
        ww = w[:,mask]
        total = ww.sum(1)
        correct = ww@block.ct_correct.to_numpy(int)
        incorrect = total-correct
        cache = {}
        for arm in ARMS:
            fixed = ww@block["corrected_"+arm].to_numpy(int)
            lost = ww@block["harmed_"+arm].to_numpy(int)
            brier = div(ww@block["brier_"+arm].to_numpy(float),total)
            metrics0 = dict(harm_rate=div(lost,correct),correction_rate=div(fixed,incorrect),
                            net_accuracy=div(fixed-lost,total),brier=brier)
            row = dict(group=group,method=arm,patients=block.patient_id.nunique(),nodules=len(block),
                       ct_correct=int(correct[0]),ct_wrong=int(incorrect[0]),corrected=int(fixed[0]),
                       harmed=int(lost[0]),net=int(fixed[0]-lost[0]))
            for k,vals in metrics0.items():
                c=ci(vals)
                row[k]=c["estimate"]
                row[k+"_low"]=c["ci_low"]
                row[k+"_high"]=c["ci_high"]
            summary.append(row)
            cache[arm]=metrics0
        for ref in ("gate_base","attention","ct_only"):
            for name in cache["gate_gap"]:
                sign = -1 if name in ("brier","harm_rate") else 1
                delta = sign*(cache["gate_gap"][name]-cache[ref][name])
                effects.append(dict(group=group,candidate="gate_gap",reference=ref,metric=name,
                                    direction="positive_is_better",**ci(delta)))
    result = save(out,"corrections",summary)
    save(out,"tradeoffs",effects)
    for pid,g in d.groupby("patient_id"):
        per_patient.append(dict(patient_id=pid,heldout_fold=g.heldout_fold.iloc[0],nodules=len(g),
                                mean_brier_gain=g.brier_gain.mean(),
                                **{k:int(g[k].sum()) for k in ("harm","corrected","avoided_harm","lost_correction",
                                "harmed_gate_base","corrected_gate_base","harmed_gate_gap","corrected_gate_gap")}))
    save(out,"per_patient",per_patient)
    return result


def audit_outputs(back,d,coef,summary,out):
    check(len(back)==589 and back.patient_id.nunique()==370 and back.nodule_id.is_unique
          and back.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and back.nodule_id.tolist()==d.nodule_id.tolist(), "逐结节表重复、缺失或跨折")
    check(len(coef)==1480 and not coef.duplicated(["task","model","excluded_patient"]).any()
          and coef.patient_overlap.eq(0).all(), "留一患者记录异常")
    for mode in ("base","gap"):
        q = back["p_gate_"+mode]
        expected = back.p_ct_only + back["weight_"+mode]*(back.p_attention-back.p_ct_only)
        check(np.allclose(q,expected,rtol=0,atol=2e-12),"门控复算失败")
        for task in ("risk","gate"):
            cols = BASE if mode=="base" else EXT
            rec = coef[(coef.task==task)&(coef.model==mode)].set_index("excluded_patient").loc[back.patient_id]
            check(np.array_equal(rec.heldout_fold,back.heldout_fold),"患者排除记录与折号不一致")
            u = rec.intercept.to_numpy().copy()
            for k in cols:
                u += (back[k].to_numpy()-rec["mean_"+k].to_numpy())/rec["sd_"+k].to_numpy()*rec["coef_"+k].to_numpy()
            value = expit(u) if task=="risk" else np.clip(.5+u,0,1)
            check(np.allclose(value,back[("risk_" if task=="risk" else "weight_")+mode],
                              atol=1e-10,rtol=0),"系数回读复核失败")
    for z in summary.itertuples():
        g=back if z.group=="all" else back[back.instability==z.group]
        mis = (g["p_"+z.method]>=THRESHOLD)!=g.label
        check(z.harmed==int((mis & g.ct_correct.eq(1)).sum()) and
              z.corrected==int((~mis & g.ct_correct.eq(0)).sum()) and z.corrected-z.harmed==z.net,
              "纠错记录回读失败")
    check(len(read(out/"metrics.csv"))>0 and (out/"roc_comparison.png").read_bytes()[:8]==b"\x89PNG\r\n\x1a\n",
          "表或图回读失败")


def main():
    global START
    START=monotonic()
    out = OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    report = dict(experiment="Step15-17",status="running",scope="exploratory_train_oof",
        script_sha256=sha(__file__),seed=SEED,bootstrap=DRAWS,threshold=THRESHOLD,
        python=sys.version,numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,sklearn=sklearn.__version__,
        features_base=BASE,features_plus=EXT,risk_l2=RISK_L2,gate_l2=GATE_L2,
        method="Split by original fold, then exclude all nodules from target patient within each held-out fold. "
               "Feature statistics and both models are fit separately per exclusion. Patient groups never pooled for fitting.",
        primary="Overall classification Brier: gate_base minus gate_gap. Positive favors adding vote gap.",
        secondary="Conditional harm risk in CT-correct cases only, predicting a CT-correct to attention-wrong change. "
                  "Risk is a diagnostic analysis and cannot be used directly at inference.",
        gates="p=(1-w)*CT+w*attention. Ridge least squares on all calibration nodules; w clipped to [0,1]. "
              "Static sensitivity comparators use original Step16 OOF. Labels represent physician suspicion.",
        limits="Exploratory post-hoc training OOF. Fixed prediction, paired within-fold patient bootstrap; "
               "uncertainty excludes model retraining, fold choice and hyperparameter search. No multiplicity adjustment. "
               "Requires multiple contours. Base and augmented gates use original consensus votes. "
               "Consensus selection and original volumes retain existing annotation dependencies.",
        ci_method="Percentile 95%, paired by patient, resampled within original folds. Blank CI if <95% draws valid.",
        columns="risk_ variables for CT-correct assessment only. weight_ = attention share. "
                "gap_vote = mean absolute difference of 5-vote fractions over all pairs of reading sessions. "
                "Fold 0 in fold_metrics is pooled. gap >= 0.2 is the historical high-instability group.")
    def audit():
        report["elapsed_seconds"]=round(monotonic()-START,3)
        f=out/"audit.tmp"
        f.write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
        f.replace(out/"audit.json")
    print(f"Step15-17。输出目录 {out}。预计 10～90 秒，仅使用 CPU，无需重训网络。", flush=True)
    audit()
    try:
        print("[1/5] 读取历史版本并复核折、患者、共识近邻与医生轮廓",flush=True)
        d=inputs(report)
        print(f"核对通过。{len(d)} 个结节，{d.patient_id.nunique()} 位患者。CT 判对 {d.ct_correct.sum()}，"
              f"注意力改错 {d.harm.sum()}，纠正 {d.corrected.sum()}。",flush=True)
        audit()
        d,models=crossfit(d)
        print("[3/5] 逐例写出折外预测，按患者在原折内配对重抽样",flush=True)
        back=save(out,"case_predictions",d)
        model_back=save(out,"fit_audit",models)
        w=weights(d)
        print("[4/5] 汇总 AUC、Brier、纠错和改错，计算 95% 区间，约 2～30 秒",flush=True)
        diff=compare(d,w,out)
        summary=changes(d,w,out)
        print("[5/5] 回读模型系数、预测、纠错明细并核对输入版本",flush=True)
        audit_outputs(back,d,model_back,summary,out)
        for file,digest in report["input_sha256"].items():
            check(sha(file)==digest,"输入运行中发生变化 "+file)
        primary = diff[(diff.candidate=="gate_gap")&(diff.reference=="gate_base")&(diff.metric=="brier")].iloc[0]
        check(primary.valid_boot==DRAWS and abs(primary.estimate-d.brier_gain.mean())<1e-10,"主比较不符")
        report.update(status="passed",fits=len(models),patient_exclusions=d.patient_id.nunique(),
                      primary_result=primary.to_dict(), output_sha256={p.name:sha(p) for p in out.iterdir()
                      if p.is_file() and p.name!="audit.json"})
        audit()
        check(json.loads(load(out/"audit.json"))["status"]=="passed","审核记录回读失败")
        print("\n配对差值（正值均表示候选方法更好，Brier 取参照减候选）")
        print(diff[diff.reference.isin(["base","gate_base","attention"])].round(5).to_string(index=False))
        print("\n分类结果（相对单独 CT）")
        print(summary[summary.group=="all"][["method","corrected","harmed","net","brier"]].round(5).to_string(index=False))
        print(f"审核通过。总用时 {monotonic()-START:.1f} 秒。结果目录 {out}",flush=True)
    except BaseException:
        report.update(status="failed",error=traceback.format_exc())
        audit()
        print(f"审核失败。详情见 {out/'audit.json'}",flush=True)
        raise


if __name__=="__main__":
    main()
