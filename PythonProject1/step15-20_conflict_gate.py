"""Step15-20 | CT 与近邻是否冲突：两档规则能否解释四特征门控收益？
直接使用 Step15-19 的 Python 环境。只读训练病例历史折外预测，输出 H 盘独立目录。
原折内排除当前患者所有结节，在其余患者上拟合所有变换与参数。不重训网络。
主要比较：gate_attention 对 two_attention 的 Brier 改善，正值有利于完整门控。
影像标签为医生可疑度，不代表病理。脚本无需导入历史项目文件。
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
RUN19 = None  # 若存在多份通过审核的历史版本，在此填 Step15-19 时间戳目录的完整路径
OUTPUT = ROOT / "step15" / "20_conflict_gate"
SEED = 42
DRAWS = 2000
THRESHOLD = .5

GATE_L2 = .10
BASE = ["ct_confidence", "vote_margin", "ct_vote_disagree", "log_volume"]

FOLDS = range(1,6)
BRANCHES = ("attention","uniform","similarity")
POLICIES = ("global_fit","two","binary","without","gate")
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
    root19 = ROOT/"step15"/"19_gate_retrieval"
    runs = [Path(RUN19)/"audit.json"] if RUN19 else sorted(root19.glob("*/audit.json"))
    passed = []
    for fp in runs:
        record = json.loads(load(fp))
        if (record.get("experiment")=="Step15-19" and record.get("status")=="passed"
                and record.get("scope")=="exploratory_train_oof"):
            passed.append((fp,record))
    check(len(passed)==1, "请将 RUN19 指向唯一审核通过的 Step15-19 运行目录。候选："+str([str(x[0].parent) for x in passed]))
    audit19,hist19=passed[0]
    check(hist19["features_base"]==BASE and hist19["patient_overlap"]==0 and hist19["patient_exclusions"]==370
          and hist19["fits"]==1110 and hist19["replay_max_error"]<1e-8 and hist19["gate_l2"]==GATE_L2,
          "Step15-19 训练布局、历史复现或版本异常")
    root18 = ROOT/"step15"/"18_fixed_vs_adaptive"
    files = [Path(hist19["source18"])/"audit.json"]
    good = []
    for path in files:
        r = json.loads(load(path))
        if (r.get("status")=="passed" and r.get("experiment")=="Step15-18"
                and r.get("scope")=="exploratory_train_oof"):
            good.append((path,r))
    check(len(good)==1, f"需唯一通过审核的 Step15-18，请核查第19步记录的源目录。候选 {[str(item[0]) for item in good]}")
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
    for source_file,source_hash in report["input_sha256"].items():
        check(hist19["input_sha256"].get(source_file)==source_hash,"历史输入与 Step19 不同 "+source_file)
    report["source19"]=str(audit19.parent)
    report["input_sha256"][str(audit19)]=sha(audit19)
    old19=locked(audit19.parent/"case_predictions.csv", hist19["output_sha256"]["case_predictions.csv"])
    check(old19.nodule_id.is_unique and set(old19.nodule_id)==set(d.nodule_id),"Step19 ID 异常")
    old19=old19.set_index("nodule_id").loc[d.nodule_id].copy().reset_index()
    check(np.array_equal(old19.patient_id,d.patient_id) and np.array_equal(old19.label,d.label)
          and np.array_equal(old19.heldout_fold,d.heldout_fold),"Step19 身份、标签或分折不一致")
    for k in [*BASE,"p_ct_only","p_uniform","p_similarity","p_attention"]:
        check(np.allclose(d[k],old19[k],atol=1e-10,rtol=0),"Step19 输入复核不符 "+k)
    return d,old19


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






FLAG = BASE[2]
check(FLAG.startswith("ct_vote_") and len(BASE)==4, "四项配置异常")
COLS = {"gate":BASE, "binary":[FLAG], "without":[k for k in BASE if k!=FLAG]}
CONTRASTS = [
    ("gate_attention","two_attention","primary"),
    ("gate_attention","binary_attention","matched_penalty"),
    ("gate_attention","without_attention","remove_conflict"),
    ("two_attention","global_fit_attention","conflict_value"),
    ("gate_uniform","two_uniform","replication"),
    ("gate_similarity","two_similarity","replication")]
for br in BRANCHES:
    for m,ref,tag in (("gate","binary","matched_penalty"),("gate","without","remove_conflict"),
                      ("two","global_fit","conflict_value"),("binary","two","penalty"),
                      ("gate","global_fit","adaptive"),("gate","raw","branch_baseline"),
                      ("gate","two","replication"),("gate","ct_only","ct_baseline")):
        a=m+"_"+br
        b=br if ref=="raw" else (ref if ref=="ct_only" else ref+"_"+br)
        if not any((a,b)==r[:2] for r in CONTRASTS):
            CONTRASTS.append((a,b,tag))
for strategy in ("two","binary","gate"):
    for alt in BRANCHES[1:]:
        CONTRASTS.append((strategy+"_attention",strategy+"_"+alt,"between_branches"))


def fit_all(d,old,report):
    pt=d.patient_id.to_numpy()
    f=d.heldout_fold.to_numpy()
    y=d.label.to_numpy(float)
    ct=d.p_ct_only.to_numpy(float)
    conflict=d[FLAG].to_numpy(int)
    check(np.array_equal(conflict,(ct>=.5)!=(d.consensus_vote.to_numpy()>=.5)), "冲突标记不一致")
    check(set(conflict)=={0,1},"缺少一致或冲突组")
    # 两档只读取原始查询 CT 与训练库五近邻多数票。医生波动、查询标签和 CT 正误不进入输入。
    raw={k:d[cols].to_numpy(float) for k,cols in COLS.items()}
    check(all(np.isfinite(v).all() for v in raw.values()),"门控输入存在无效值")
    arms={m:np.full(len(d),np.nan) for m in ARMS[4:]}
    records=[]
    done=0
    start=monotonic()
    hits=np.zeros(len(d),int)
    for fold in FOLDS:
        group=np.unique(pt[f==fold])
        for patient in group:
            held=np.flatnonzero(pt==patient)
            fit=np.flatnonzero((pt!=patient)&(f==fold))
            check(len(held)>0 and (f[held]==fold).all() and set(f[fit])=={fold} and
                  set(pt[fit])==set(group)-{patient} and not set(pt[held])&set(pt[fit]),"患者隔离失败")
            blocks=[fit[conflict[fit]==v] for v in (0,1)]
            std={model:standardize(values,fit,held) for model,values in raw.items()}
            for br in BRANCHES:
                score=d["p_"+br].to_numpy(float)
                rec=dict(branch=br,heldout_fold=fold,excluded_patient=patient,patient_overlap=0,
                         fit_patients=len(group)-1,fit_nodules=len(fit),held_nodules=len(held))
                def constant(ix):
                    # 最小化该组平方误差，分母为零时两模型相同，返回缺失由上一级兜底。
                    change=score[ix]-ct[ix]
                    den=float(change@change)
                    num=float(change@(y[ix]-ct[ix]))
                    return (float(np.clip(num/den,0.,1.)) if den>1e-14 else None),num,den
                g,_,_=constant(fit)
                g=.5 if g is None else g
                rec["global_fit"]=g
                arms["global_fit_"+br][held]=g
                levels=[]
                for name,ix in zip(("agree","conflict"),blocks):
                    w,num,den=constant(ix)
                    fallback=w is None
                    if fallback:
                        w=g
                    levels.append(w)
                    rec.update({name+"_n":len(ix),name+"_patients":len(set(pt[ix])),
                                name+"_weight":w,name+"_numerator":num,name+"_denominator":den,
                                name+"_fallback":int(fallback)})
                    if len(ix):
                        err=y[ix]-ct[ix]
                        z=score[ix]-ct[ix]
                        check(all(np.sum((err-w*z)**2)<=np.sum((err-v*z)**2)+1e-10 for v in (.0,.5,1.,g)),
                              "两档权重拟合检查失败")
                arms["two_"+br][held]=np.asarray(levels)[conflict[held]]
                for model,columns in COLS.items():
                    X,test,mean,sd=std[model]
                    beta=fit_gate(X,y[fit],ct[fit],score[fit])
                    value=np.clip(.5+test@beta,0.,1.)
                    arms[model+"_"+br][held]=value
                    rec[model+"_intercept"]=beta[0]
                    for k,v,m0,s0 in zip(columns,beta[1:],mean,sd):
                        rec[model+"_coef_"+k]=v
                        rec[model+"_mean_"+k]=m0
                        rec[model+"_sd_"+k]=s0
                rec["conflict_minus_agree"]=levels[1]-levels[0]
                records.append(rec)
            hits[held]+=1
            done+=1
            if done==1 or done%50==0 or done==len(set(pt)):
                tick("[2/5] 同折排除当前患者，拟合三分支及权重对照",done,len(set(pt)),start)
    check(np.all(hits==1) and len(records)==1110,"折外覆盖不完整")
    replay={}
    fields={}
    for m,v in arms.items():
        check(np.isfinite(v).all() and ((0<=v)&(v<=1)).all(),"权重越界 "+m)
        branch=m.split("_")[-1]
        fields["weight_"+m]=v
        fields["p_"+m]=np.clip(ct+v*(d["p_"+branch].to_numpy()-ct),0.,1.)
        if m.startswith(("global_fit_","gate_")):
            for k in ("p_"+m,"weight_"+m):
                replay[k]=float(np.max(np.abs(old[k].to_numpy()-fields[k])))
                check(replay[k]<=2e-9, "第19步复算失败 "+k)
            check(np.array_equal(fields["p_"+m]>=THRESHOLD,old["pred_"+m]),"第19步分类不同 "+m)
    for method in ARMS:
        p=fields["p_"+method] if "p_"+method in fields else d["p_"+method].to_numpy(float)
        check(np.isfinite(p).all() and np.all((0<=p)&(p<=1)),"无效概率 "+method)
        pred=(p>=THRESHOLD).astype(int)
        fields["pred_"+method]=pred
        fields["brier_"+method]=(p-y)**2
        fields["corrected_"+method]=((pred==y)&(d.ct_correct.to_numpy()==0)).astype(int)
        fields["harmed_"+method]=((pred!=y)&(d.ct_correct.to_numpy()==1)).astype(int)
    core=["patient_id","nodule_id","heldout_fold","label","ct_correct","consensus_vote",*BASE,
          "gap_vote","instability",*["p_"+m for m in ARMS[:4]]]
    d=pd.concat([d[core],pd.DataFrame(fields,index=d.index)],axis=1)
    audit=pd.DataFrame(records)
    check(not audit.duplicated(["branch","excluded_patient"]).any() and
          audit.groupby("excluded_patient").branch.nunique().eq(3).all(),"患者被重复评价")
    for col in ["heldout_fold","fit_patients","fit_nodules","agree_n","conflict_n","held_nodules"]:
        check(audit.groupby("excluded_patient")[col].nunique().eq(1).all(),"三分支训练布局不同 "+col)
    report.update(fits=len(records),patient_exclusions=done,patient_overlap=0,replay_max_error=max(replay.values()),
                  replay_errors=replay,conflicts=int(conflict.sum()),agreements=int((conflict==0).sum()),
                  fallback_groups=int(audit.agree_fallback.sum()+audit.conflict_fallback.sum()))
    return d,audit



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
check(len({(left,right) for left,right,_ in CONTRASTS})==len(CONTRASTS) and
      all(left in ARMS and right in ARMS for left,right,_ in CONTRASTS), "比较列表重复或组名无效")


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
        if m in ("ct_only","attention","global_fit_attention","two_attention","binary_attention",*GATES):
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
    fig,panels=plt.subplots(5,4,figsize=(15,16),layout="constrained")
    for unused in list(panels.flat)[len(ARMS):]:
        unused.axis("off")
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
    # 主比较：若 Brier 差为正，更复杂的策略改善了概率预测。
    folds=d.heldout_fold.to_numpy()
    disagree=d[FLAG].to_numpy(bool)
    people,ix=np.unique(d.patient_id,return_inverse=True)
    _,first=np.unique(ix,return_index=True)
    patient_weight=1./np.bincount(ix)[ix]
    err=d.ct_correct.to_numpy()==0
    rows,summary,weights_out,validation,spread=[],[],[],[],[]
    baseline=d.p_ct_only.to_numpy()
    subgroups={"agree":~disagree,"conflict":disagree}
    for group,mask in dict(all=np.ones(len(d),bool),**subgroups).items():
        g=d[mask]
        for m in ARMS:
            corrected=int(g["corrected_"+m].sum())
            harmed=int(g["harmed_"+m].sum())
            summary.append(dict(group=group,method=m,nodules=len(g),patients=g.patient_id.nunique(),
                    ct_right=int(g.ct_correct.sum()),ct_wrong=int(len(g)-g.ct_correct.sum()),
                    corrected=corrected,harmed=harmed,net=corrected-harmed,
                    brier=g["brier_"+m].mean(),accuracy=(g["pred_"+m]==g.label).mean(),
                    auc=roc_auc_score(g.label,g["p_"+m]) if g.label.nunique()==2 else np.nan))
        for method in ARMS[4:]:
            v=g["weight_"+method].to_numpy()
            weights_out.append(dict(group=group,method=method,nodules=len(g),patients=g.patient_id.nunique(),
                mean=v.mean(),sd=v.std(ddof=1),q25=np.percentile(v,25),median=np.median(v),q75=np.percentile(v,75),
                min=v.min(),max=v.max(),ct_only=int(sum(v==0)),branch_only=int(sum(v==1))))
        for br in BRANCHES:
            # 控制原始留出折和一致性状态，避免把不同拟合折带来的波动算成个体化。
            if group!="all":
                for fold in FOLDS:
                    group_df=g[g.heldout_fold==fold]
                    if not len(group_df):
                        continue
                    for policy in POLICIES:
                        wt=group_df["weight_"+policy+"_"+br].to_numpy()
                        spread.append(dict(group=group,branch=br,fold=fold,policy=policy,
                            nodules=len(wt),mean=wt.mean(),sd=wt.std(),min=wt.min(),max=wt.max()))
    save(out,"weight_summary",weights_out)
    save(out,"weights_by_state_fold",spread)
    check(int(disagree.sum())>0 and int((~disagree).sum())>0,"冲突亚组缺失")
    transitions,patient_equal,hetero,contrast_scores=[],[],[],{}
    for a,b,tag in CONTRASTS:
        loss=(d["brier_"+b]-d["brier_"+a]).to_numpy(float)
        grouped={}
        good=d["pred_"+a].to_numpy()==d.label.to_numpy()
        prev=d["pred_"+b].to_numpy()==d.label.to_numpy()
        fixed=good&~prev
        broken=prev&~good
        for group,mask in dict(all=np.ones(len(d),bool),**subgroups).items():
            z=w[:,mask].astype(float)
            count=z.sum(1)
            sub=d[mask]
            n_correct=z@sub.ct_correct.to_numpy(float)
            n_wrong=count-n_correct
            gain=div(z@loss[mask],count)
            grouped[group]=gain
            row=dict(group=group,candidate=a,reference=b,nodules=len(sub),patients=sub.patient_id.nunique(),
                     changed_to_right=int(fixed[mask].sum()),changed_to_wrong=int(broken[mask].sum()),
                     net=int(fixed[mask].sum()-broken[mask].sum()),
                     both_right=int((good[mask]&prev[mask]).sum()),both_wrong=int((~good[mask]&~prev[mask]).sum()))
            for metric,arr in (("brier_gain",gain),("net_accuracy",div(z@(good[mask].astype(int)-prev[mask]),count)),
                       ("harm_reduction",div(z@(sub["harmed_"+b]-sub["harmed_"+a]).to_numpy(),n_correct)),
                       ("correction_gain",div(z@(sub["corrected_"+a]-sub["corrected_"+b]).to_numpy(),n_wrong))):
                res=ci(arr)
                row[metric]=res["estimate"]
                row[metric+"_low"]=res["ci_low"]
                row[metric+"_high"]=res["ci_high"]
            transitions.append(row)
        contrast_scores[(a,b)]=grouped["all"]
        hetero.append(dict(candidate=a,reference=b,agree_gain=grouped["agree"][0],
                           conflict_gain=grouped["conflict"][0],contrast="conflict_minus_agree",
                           **ci(grouped["conflict"]-grouped["agree"])))
        eq=div(w@(loss*patient_weight),w[:,first].sum(1))
        check(abs(eq[0]-pd.Series(loss).groupby(d.patient_id).mean().mean())<1e-10,"患者等权复算异常")
        patient_equal.append(dict(candidate=a,reference=b,**ci(eq)))
        for fold in FOLDS:
            for scope in ("only","omit"):
                keep=folds==fold if scope=="only" else folds!=fold
                validation.append(dict(candidate=a,reference=b,scope=scope,fold=fold,nodules=int(keep.sum()),
                         patients=d.patient_id[keep].nunique(),gain=loss[keep].mean(),
                         patient_mean_gain=pd.Series(loss[keep]).groupby(d.patient_id.to_numpy()[keep]).mean().mean()))
        target=paired[(paired.candidate==a)&(paired.reference==b)&(paired.metric=="brier")]
        check(len(target)==1 and abs(target.estimate.iloc[0]-grouped["all"][0])<1e-10,
              "逐例配对差与主表不一致")
        pos=[loss[folds==k].mean() for k in FOLDS]
        rows.append(dict(candidate=a,reference=b,role=tag,positive_favors="candidate",metric="brier_gain",
                         **ci(grouped["all"]),patient_equal_gain=eq[0],folds_positive=sum(v>0 for v in pos),
                         worst_fold=min(pos),best_fold=max(pos),net_correct=int(fixed.sum()-broken.sum())))
    checks=[]
    for ref in BRANCHES[1:]:
        def improvement(br):
            return contrast_scores[("gate_"+br,"two_"+br)]
        delta=improvement("attention")-improvement(ref)
        checks.append(dict(branch="attention",reference=ref,metric="extra_gain_over_two_levels",**ci(delta)))
    save(out,"branch_interactions",checks)
    save(out,"subgroup_interactions",hetero)
    save(out,"direct_transitions",transitions)
    save(out,"fold_sensitivity",validation)
    save(out,"patient_equal_sensitivity",patient_equal)
    save(out,"corrections",summary)
    return save(out,"primary_comparisons",rows[:1]),save(out,"brier_comparisons",rows)


def review(out,back,fit,paired,report):
    check(len(back)==589 and back.patient_id.nunique()==370 and back.nodule_id.is_unique
          and back.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and len(fit)==1110 and fit.patient_overlap.eq(0).all()
          and fit.groupby("excluded_patient").branch.nunique().eq(3).all(),"回读身份或分折复核失败")
    # 由回读参数重建逐病例结果，双档闭式解也独立重算。
    for br in BRANCHES:
        rec=fit[fit.branch==br].set_index("excluded_patient").loc[back.patient_id]
        check(np.array_equal(rec.heldout_fold,back.heldout_fold),"患者折编号回读失败")
        for group in ("agree","conflict"):
            den=rec[group+"_denominator"].to_numpy()
            num=rec[group+"_numerator"].to_numpy()
            wt=np.divide(num,den,out=rec.global_fit.to_numpy().copy(),where=den>1e-14)
            check(np.allclose(np.clip(wt,0,1),rec[group+"_weight"],atol=1e-9,rtol=0),"双档闭式权重复算失败")
        expected={"two":np.where(back[FLAG].to_numpy()==1,rec.conflict_weight,rec.agree_weight),
                  "global_fit":rec.global_fit.to_numpy()}
        for name,cols in COLS.items():
            raw=rec[name+"_intercept"].to_numpy().copy()
            for k in cols:
                raw+=(back[k].to_numpy()-rec[name+"_mean_"+k].to_numpy())*rec[name+"_coef_"+k].to_numpy()/rec[name+"_sd_"+k].to_numpy()
            expected[name]=np.clip(.5+raw,0.,1.)
        for policy,weight in expected.items():
            m=policy+"_"+br
            check(np.allclose(weight,back["weight_"+m],rtol=0,atol=1e-8),"回读标准化或权重异常 "+m)
            predicted=back.p_ct_only.to_numpy()+weight*(back["p_"+br].to_numpy()-back.p_ct_only.to_numpy())
            check(np.allclose(predicted,back["p_"+m],rtol=0,atol=1e-8),"回读预测不符 "+m)
    for row in paired[paired.metric=="brier"].itertuples():
        val=(back["brier_"+row.reference]-back["brier_"+row.candidate]).mean()
        check(abs(val-row.estimate)<1e-10 and row.valid_boot==DRAWS,"配对差值复算失败")
    for item in read(out/"corrections.csv").itertuples():
        part=back if item.group=="all" else back[back[FLAG]==int(item.group=="conflict")]
        wrong=(part["p_"+item.method]>=.5)!=part.label
        check(item.harmed==int((wrong&part.ct_correct.eq(1)).sum()) and
              item.corrected==int((~wrong&part.ct_correct.eq(0)).sum()),"改错数回算失败")
    for item in read(out/"direct_transitions.csv").itertuples():
        check(item.both_right+item.both_wrong+item.changed_to_right+item.changed_to_wrong==item.nodules and
              item.changed_to_right-item.changed_to_wrong==item.net,"逐例翻转数异常")
    images=list(out.glob("*.png"))
    check(len(images)==2 and all(p.read_bytes()[:8]==b"\x89PNG\r\n\x1a\n" for p in images),"图像损坏")
    for file,h in report["input_sha256"].items():
        check(sha(file)==h,"运行时输入文件变化 "+file)


def main():
    global START
    START=monotonic()
    out=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(experiment="Step15-20",status="running",scope="exploratory_train_oof",
                script_sha256=sha(__file__),seed=SEED,bootstrap=DRAWS,features_base=BASE,
                gate_l2=GATE_L2,threshold=THRESHOLD,python=sys.version,sklearn=sklearn.__version__,
                pandas=pd.__version__,numpy=np.__version__,scipy=scipy.__version__,
                primary="Brier(two_attention) minus Brier(gate_attention) on all 589 nodules; positive favors full gate. "
                        "A single primary contrast. Other contrasts are exploratory; no multiplicity correction.",
                formula="p=CT+w*(branch-CT). Vote = unweighted high-suspicion label fraction of five Step9 neighbors. "
                        "Conflict if CT and vote give different calls at 0.5. No reader volatility or true query label used in gate inputs.",
                models="two: constrained least squares separately by agreement with CT. Fallback to global then .5 on zero denominator. "
                       "binary: standardized conflict-only gate with intercept and identical penalty as gate. "
                       "without: other three features without explicit conflict flag. gate: full four features. "
                       "global_fit: one fitted constant. CT and retrieval branches are previously trained OOF models. "
                       "Each fusion layout fit independently on patients of the original heldout fold, excluding the target patient.",
                limits="Post-hoc dataset reuse. Fixed-prediction paired bootstrap samples patients within original folds. "
                       "Intervals do not include refitting or development selection. No external validation. "
                       "Low and high physician suspicion are not pathology. Dominance or equivalence requires further validation.",
                output_notes="fold 0 pooled, primary estimates nodule-weighted; patient_equal_sensitivity gives patient-mean. "
                             "Positive differences favor candidate. Conflict and agreement subsets can share patients. "
                             "Fitted weights in fit_audit are patient-exclusion estimates, not deployment coefficients. "
                             "Weights are shares on the retrieval model. No raw cases in the validation or test split are used.")
    def audit():
        report["elapsed_seconds"]=round(monotonic()-START,3)
        f=out/"audit.tmp"
        f.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        f.replace(out/"audit.json")
    print(f"Step15-20 目录 {out}。预计 CPU 10～120 秒，复用历史分数，无需训练网络。",flush=True)
    audit()
    try:
        print("[1/5] 核对第16～19步历史版本、患者、投票、轮廓和折外清单",flush=True)
        d,previous=inputs(report)
        print(f"核对通过。{len(d)} 个结节、{d.patient_id.nunique()} 人、5 个原始留出折。",flush=True)
        audit()
        d,fit=fit_all(d,previous,report)
        print(f"第19步复算误差 {report['replay_max_error']:.3g}。一致 {report['agreements']}，冲突 {report['conflicts']}。",flush=True)
        audit()
        back=save(out,"case_predictions",d)
        model=save(out,"fit_audit",fit)
        print(f"[3/5] 患者级配对重抽 {DRAWS} 次并绘图，预计 3～60 秒",flush=True)
        w=weights(d)
        paired=describe(d,out,w)
        print("[4/5] 冲突与一致组、纠错及折敏感性分析，预计剩余 1～30 秒",flush=True)
        primary,contrasts=additional(d,w,out,paired)
        print("[5/5] 回读各表、复算逐例权重、核对版本及输出完整性",flush=True)
        review(out,back,model,paired,report)
        check(len(primary)==1 and primary.valid_boot.iloc[0]==DRAWS,"主要比较错误")
        report.update(status="passed",primary_result=primary.to_dict("records"),output_sha256={
            p.name:sha(p) for p in out.iterdir() if p.is_file() and p.name!="audit.json"})
        audit()
        check(json.loads(load(out/"audit.json"))["status"]=="passed","报告回读失败")
        print("\n首行是主比较。Brier 改善为参照减候选；正值有利于候选，区间跨 0 时方向尚不确定。")
        print(contrasts.iloc[:6].round(6).to_string(index=False))
        print(f"审核通过。总用时 {monotonic()-START:.1f} 秒。结果目录 {out}",flush=True)
    except BaseException:
        report.update(status="failed",error=traceback.format_exc())
        audit()
        print(f"运行失败，详见 {out/'audit.json'}",flush=True)
        raise


if __name__=="__main__":
    main()
