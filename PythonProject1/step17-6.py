"""Step17-6 修订版 | 正式运行。使用 Step17-5 的 torch 环境，直接运行本文件。
每次写入新的时间戳目录。从头重新进行全量推理，严格分析复用主队列的预测。
修正：回读审核按 nodule_id 定位记录，再按冻结表原列顺序逐字段精确比较。
"""
import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var,"1")

import sys
import csv
import json
import hashlib
import platform
import importlib.util
import traceback
import time
from pathlib import Path
from datetime import datetime
from itertools import combinations
from time import monotonic
try:
    import numpy as np
    import pandas as pd
    import sklearn
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, average_precision_score
except ImportError as exc:
    raise SystemExit("请使用 Step15-21 的 torch 解释器。缺失依赖："+str(exc)) from exc

ROOT = Path(r"H:\LIDC-IDRI-H1")

SPLIT_DIR = ROOT/"step3_random"
TEXTURE_DIR = ROOT/"step4_radiomics"/"full"
THRESHOLD = .5
DRAWS = 2000
SEED = 42
ARMS = ("ct_only","two_uniform","two_attention","gate_attention")
import io
sys.dont_write_bytecode=True
EXTERNAL = Path(r"H:\NLST501_audit")
LOCK_ROOT = EXTERNAL/"step17_5"
OUTPUT = EXTERNAL/"step17_6"
RUN17_5 = None  # 如果有多个通过的 locked，改填所选 locked 目录的完整路径
CHECK_ONLY = False
COMPARE = dict(primary="two_uniform",candidate="gate_attention",primary_metric="Brier",
               sign="Brier(two_uniform) minus Brier(gate_attention), positive favors candidate",
               secondary="paired AUC, accuracy, macro-F1, corrected, harmed, net vs ct_only",
               group="conflict if at least 3 of 5 folds disagree between fold CT and top-5 majority",
               rule="flip thresholded ensemble CT decision iff conflict, otherwise keep CT",
               rule_type="binary diagnostic control only; no fabricated AUC/Brier for flipped decisions",
               probability_threshold=0.5,positive_if=">=0.5",top_k=5,
               ensemble="fuse within fold then arithmetic mean across folds",
               retrieval="Step21 training-only banks, one neighbor per patient, fair stable tie order",
               uncertainty="2000 paired patient cluster bootstrap replicates, seed 42, nodule-weighted",
               primary_label="median <=3 versus >=4",strict_label="median <=3 versus >=6",
               marker="Reader suspicion; no pathology assumption",model_arms=ARMS,
               qc="Require a decision on every flagged case. Exclude only documented technical problems.")

FOLDS = (1,2,3,4,5)
START = monotonic()
def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda:f.read(1024*1024),b""):
            digest.update(buf)
    return digest.hexdigest()


def obj(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def dump(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def track(meta,path,digest=None):
    p=Path(path).resolve()
    check(p.is_file(),"文件缺失 "+str(p))
    h=sha(p)
    check(digest is None or h==digest,"文件历史哈希不符 "+str(p))
    check(meta["input_sha256"].setdefault(str(p),h)==h,"运行中输入变化 "+str(p))
    return p


def strings(p):
    with p.open(encoding="utf-8-sig",newline="") as file:
        reader=csv.reader(file)
        fields=next(reader)
    check(len(fields)==len(set(fields)) and all(fields), "CSV 列名重复/为空 "+str(p))
    df=pd.read_csv(p,dtype=str,keep_default_na=False,encoding="utf-8-sig")
    check(list(df)==fields and len(df)>0, "CSV 结构异常 "+str(p))
    return df


def save(out,name,rows):
    df=pd.DataFrame(rows).reset_index(drop=True)
    file=out/(name+".csv")
    check(len(df)>0 and df.columns.is_unique,"空表或重复列 "+name)
    df.to_csv(file,index=False,encoding="utf-8-sig",float_format="%.17g")
    other=pd.read_csv(
        file,encoding="utf-8-sig",float_precision="round_trip",dtype={c:str for c in df if not pd.api.types.is_numeric_dtype(df[c])})
    check(other.shape==df.shape and list(other)==list(df),"输出字段回读异常 "+name)
    for k in df:
        if pd.api.types.is_numeric_dtype(df[k]):
            check(np.allclose(df[k].to_numpy(float),other[k].to_numpy(float),atol=1e-10,rtol=1e-10,equal_nan=True),
                  f"数值回读不符 {name} {k}")
        else:
            check(df[k].fillna("").astype(str).tolist()==other[k].fillna("").astype(str).tolist(),
                  f"文字回读不符 {name} {k}")
    return other


def tick(title,num,total,start):
    elapsed=monotonic()-start
    print(f"{title} {num}/{total} ({100*num/total:.1f}%)，总已用 {monotonic()-START:.1f} 秒，"
          f"预计本阶段剩余 {elapsed*(total-num)/num:.1f} 秒",flush=True)


def get_package(meta):
    paths=[Path(meta["selected21"])/"audit.json"]
    good=[]
    for p in paths:
        audit=obj(p)
        if audit.get("status")=="passed" and audit.get("experiment")=="Step15-21" and audit.get("ready_for_new_patients") is True:
            good.append((p,audit))
    check(len(good)==1, "第17-5步指定的推理包未通过审核 "+str([str(k[0].parent) for k in good]))
    history,hist=good[0]
    root=history.parent
    check(hist["scope"]=="train_only_preparation" and hist["patient_overlap"]==0 and hist["replayed_models"]==20
          and hist["classification_mismatches"]==0 and hist["oof_predictions_checked"]==2356
          and hist["fold_branch_coefficients"]==15 and hist["calibration_nodules"]==589,"训练准备数据异常")
    track(meta,history)
    for item,h in hist["output_sha256"].items():
        file=(root/item).resolve()
        check(file.is_relative_to(root.resolve()),"包内输出路径未锁定")
        track(meta,file,h)
    manifest=obj(root/"manifest.json")
    check(sha(root/"manifest.json")==hist["manifest_sha256"] and manifest["script_sha256"]==hist["script_sha256"]
          and manifest["threshold"]==THRESHOLD and manifest["top_k"]==5
          and manifest["proposed_outputs"]==list(ARMS) and [rec["fold"] for rec in manifest["folds"]]==list(FOLDS),
          "第21步的输出、阈值或五折协议不符")
    scripts=[root/k for k,h in hist["output_sha256"].items() if k.endswith(".py") and h==manifest["script_sha256"]]
    check(len(scripts)==1,"推理包中的脚本副本缺失或不唯一")
    file=scripts[0]
    check(sha(file)==hist["script_sha256"],"推理引擎改变")
    # 只从已审核目录加载已核验的那一版本，不依赖 PyCharm 工程的同名脚本。
    name="frozen_inference_"+hist["script_sha256"][:12]
    spec=importlib.util.spec_from_file_location(name,file)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    check(module.ROOT.resolve()==ROOT.resolve() and module.SPLIT_DIR==SPLIT_DIR and module.TEXTURE_DIR==TEXTURE_DIR
          and module.TOP_K==5 and module.THRESHOLD==THRESHOLD and list(module.BASE)==manifest["feature_columns"]
          and list(module.SHAPE_ZYX)==manifest["shape_zyx"] and list(module.HU_WINDOW)==manifest["hu_window"]
          and list(module.MODES)==manifest["modes"] and list(module.BRANCHES)==manifest["branches"],
          "历史影像配置或模型版本异常")
    meta.update(source21=str(root),source21_manifest_sha256=sha(root/"manifest.json"),
                engine_sha256=hist["script_sha256"],locked_features=manifest["feature_columns"])
    return module,root,hist,manifest


def training_assets(m,root,manifest,roster,train,meta):
    check(set(roster.heldout_fold.astype(int))==set(FOLDS) and len(roster)==589,"训练库组数异常")
    unique_assets=set()
    bank_maps={}
    begin=monotonic()
    for item in manifest["folds"]:
        fold=int(item["fold"])
        entry=obj(track(meta,root/item["resources"],item["resources_sha256"]))
        pack=obj(track(meta,root/item["fusion"],item["fusion_sha256"]))
        keep=roster.heldout_fold.astype(int)!=fold
        check(entry["fold"]==pack["fold"]==fold and list(entry["preprocessing"]["input_feature_columns"])==manifest["texture_columns"]
              and set(entry["models"])==set(m.MODES) and pack["features"]==m.BASE
              and entry["bank_n"]==int(keep.sum()) and np.isclose(pack["regularization"],m.GATE_L2)
              and set(pack["branches"])==set(m.BRANCHES),"折内资源配置错误")
        for spec in (entry["bank"],*entry["models"].values()):
            path=m.resolve_asset(root,spec).resolve()
            check(path not in unique_assets,"不同折重复引用权重或参考库")
            unique_assets.add(path)
            meta["input_sha256"][str(path)]=spec["sha256"]
        ids,persons,bank_labels,emb,keys=m.read_reference(root,entry)
        check(np.array_equal(ids,roster.nodule_id[keep]) and np.array_equal(persons,roster.patient_id[keep])
              and np.array_equal(bank_labels,train.label[keep].to_numpy(int))
              and set(persons).isdisjoint(set(roster.patient_id[~keep])),"冻结参考库患者、标签或顺序不一致")
        bank_maps[fold]={nid:(pid,int(lbl)) for nid,pid,lbl in zip(ids,persons,bank_labels)}
        tick("[2/6] 核对单折参考病例、检查点与门控资源",fold,5,begin)
    check(len(unique_assets)==25,"需要20个模型和5个库")
    meta.update(assets_verified=len(unique_assets),training_bank_membership="passed")
    return bank_maps


def predict(m,root,manifest,hu,features,volume,patient_ids,device):
    # 只有查询影像、纹理、体积及患者ID进入冻结引擎。推理不读诊断标签。
    begin=monotonic()
    call=m.query_one_fold
    completed=[]
    def traced(*args,**kwargs):
        result=call(*args,**kwargs)
        completed.append(1)
        tick("[3/6] 每折独立检索和四个基础分支推理",len(completed),5,begin)
        return result
    m.query_one_fold=traced
    try:
        with torch.inference_mode():
            result=m.use_locked_bundle(root,hu,features,volume,patient_ids,device)
    finally:
        m.query_one_fold=call
    check(len(completed)==5,"折数不足")
    return result


def recheck_inference(root,manifest,result,cas,banks,meta,out):
    frame=cas.copy()
    p=result["probabilities"]
    linked,per_fold,query_rows=[],[],[]
    n=len(frame)
    check(set(ARMS)<=set(p),"缺少指定输出")
    fold_numbers=[]
    errors=[]
    query_ids=set(frame.nodule_id)
    for k,item in enumerate(manifest["folds"]):
        fold=int(item["fold"])
        pkg=obj(root/item["fusion"])
        ids=np.asarray(result["per_fold_neighbors"][k])
        raw=result["per_fold_raw"][k]
        post=result["per_fold_fused"][k]
        vote=np.asarray(result["per_fold_unweighted_votes"][k])
        check(ids.shape==(n,5) and len(raw)==4 and set(raw)==set(manifest["modes"]) and vote.shape==(n,),
              "外部病例数/模型数不同")
        check(not set(ids.ravel())&query_ids,"测试病例出现在近邻库")
        branch_a=np.asarray(raw["attention"],float)
        branch_u=np.asarray(raw["uniform"],float)
        ct=np.asarray(raw["ct_only"],float)
        for scores in [*raw.values(),*post.values()]:
            check(scores.shape==(n,) and np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all(),
                  "某一折预测越界或缺失")
        truth_by_bank=banks[fold]
        for i,rec in enumerate(cas.itertuples()):
            refs=[truth_by_bank[k1] for k1 in ids[i]]
            pids=[p0 for p0,_ in refs]
            check(len(set(pids))==5 and len(set(ids[i]))==5 and rec.patient_id not in pids and
                  abs(sum(lab for _,lab in refs)/5.-vote[i])<1e-9, "重复患者或五票回算不符")
            for rank,(nid,(person,lab)) in enumerate(zip(ids[i],refs),1):
                linked.append(dict(fold=fold,query_nodule_id=rec.nodule_id,query_patient_id=rec.patient_id,
                             rank=rank,neighbor_nodule_id=nid,neighbor_patient_id=person,neighbor_label=lab))
        # 独立于 Step21 的向量实现回算 4 组，不带查询标签。
        mismatch=((ct>=.5)!=(vote>=.5)).astype(int)
        fold_numbers.append(mismatch)
        x=np.column_stack([abs(ct-.5),abs(vote-.5),mismatch,np.log(cas.volume_mm3.to_numpy())])
        z=(x-np.asarray(pkg["mean"]))/np.asarray(pkg["sd"])
        weights={}
        for br in ("uniform","attention"):
            levels=pkg["branches"][br]["two"]
            weights["two_"+br]=np.where(mismatch==1,levels["conflict"],levels["agree"])
        beta=np.asarray(pkg["branches"]["attention"]["gate_coef"])
        weights["gate_attention"]=np.clip(.5+beta[0]+(z*beta[1:]).sum(axis=1),0.,1.)
        check(np.isfinite(z).all() and np.all(np.isfinite(beta)),"输入或门控系数无效")
        for arm in ARMS:
            if arm=="ct_only":
                expected=ct
            else:
                retrieval=branch_u if arm=="two_uniform" else branch_a
                r=weights[arm]
                check(((0<=r)&(r<=1)).all(),"权重非法")
                expected=(1-r)*ct+r*retrieval
            err=float(np.max(abs(expected-post[arm])))
            check(err<1e-9,"回算单折融合概率失败 "+arm)
            errors.append(err)
        per_fold.append(pd.DataFrame(dict(patient_id=cas.patient_id,nodule_id=cas.nodule_id,fold=fold,
                 vote=vote,conflict=mismatch,**{"base_"+key:v for key,v in raw.items()},
                 **{"weight_"+key:v for key,v in weights.items()},**{"p_"+key:post[key] for key in ARMS})))
    details=save(out,"fold_predictions",pd.concat(per_fold,ignore_index=True))
    other=save(out,"retrieval_neighbors",linked)
    check(len(details)==5*n and not details.duplicated(["nodule_id","fold"]).any()
          and details.groupby("nodule_id").fold.nunique().eq(5).all(),"外部折预测覆盖异常")
    check(len(other)==5*5*n and not other.duplicated(["fold","query_nodule_id","rank"]).any()
          and other.groupby(["fold","query_nodule_id"]).neighbor_patient_id.nunique().eq(5).all()
          and not other.query_patient_id.eq(other.neighbor_patient_id).any(), "近邻回读错误")
    frame["conflict_folds"]=np.sum(fold_numbers,axis=0)
    frame["conflict_group"]=np.where(frame.conflict_folds>=3,"conflict","agree")
    for arm in ARMS:
        stack=np.stack([g["p_"+arm].to_numpy() for g in per_fold])
        back=details.groupby("nodule_id")["p_"+arm].mean().reindex(frame.nodule_id)
        err=float(np.max(np.abs(back.to_numpy()-p[arm])))
        check(err<1e-10 and np.allclose(stack.mean(0),p[arm],rtol=0,atol=1e-10),"模型概率平均方式不符 "+arm)
        errors.append(err)
        frame["p_"+arm]=np.asarray(p[arm],float)
        frame["pred_"+arm]=(frame["p_"+arm]>=THRESHOLD).astype(int)
        frame["sd_"+arm]=np.std(stack,axis=0,ddof=1)
    result0=save(out,"locked_scores",frame)
    meta.update(checked_neighbors=len(other),unique_reference_patients=other.neighbor_patient_id.nunique(),
                max_fusion_error=max(errors),score_sha256=sha(out/"locked_scores.csv"),fold_predictions=len(details),
                conflict_nodules=int(frame.conflict_group.eq("conflict").sum()))
    return result0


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
                  precision_low=div(tn,tn+fn),precision_high=div(tp,tp+fp),recall_low=div(tn,tn+fp),
                  recall_high=div(tp,tp+fn),f1_low=f1_b,f1_high=f1_m,f1_macro=(f1_m+f1_b)*.5)
    check(abs(auc[0]-roc_auc_score(y,p))<1e-10 and abs(ap[0]-average_precision_score(y,p))<1e-10
          and abs(result["brier"][0]-np.mean((p-y)**2))<1e-10, "指标独立复算失败")
    return result






def gain(metric,candidate,reference):
    sign=-1. if metric in ("brier","log_loss") else 1.
    return sign*(candidate-reference)


def row_ci(row,name,z):
    result=ci(z)
    row[name]=result["estimate"]
    row[name+"_low"]=result["ci_low"]
    row[name+"_high"]=result["ci_high"]
    row[name+"_draws"]=int(np.isfinite(z[1:]).sum())



def fingerprint(data):
    return hashlib.sha256(json.dumps(data,sort_keys=True,ensure_ascii=False,allow_nan=False).encode("utf-8")).hexdigest()


def lock_path():
    paths=[Path(RUN17_5)/"audit.json"] if RUN17_5 else sorted(LOCK_ROOT.glob("*/locked/audit.json"))
    good=[f.parent.resolve() for f in paths if obj(f).get("status")=="passed"]
    check(len(good)==1,"请将 RUN17_5 设为唯一通过的 locked 完整目录 "+str(good))
    return good[0]


def verify_lock(folder,meta):
    locked=obj(track(meta,folder/"audit.json"))
    stamp=obj(track(meta,folder/"preflight.json"))
    rules=obj(track(meta,folder/"protocol.json"))
    check(locked["experiment"]=="Step17-5" and locked["status"]=="passed" and
          locked["stage"]=="locked_before_predictions" and locked["pending"]==0 and
          locked["fitted_on_external"] is False and locked["external_inference_performed"] is False
          and fingerprint(stamp)==locked["source_digest"],"不是预测前锁定的包")
    check(rules==stamp["protocol"]==json.loads(json.dumps(COMPARE)) and
          SEED==42 and THRESHOLD==.5 and DRAWS==2000,"第17-5步锁定的比较方案已改变")
    check(locked["excluded"]==0 and locked["required"]==locked["reviewed"]==107 and
          locked["primary"]==dict(patients=382,nodules=765,low=471,high=294) and
          locked["strict"]==dict(patients=322,nodules=571,low=471,high=100),"已核对的纳入范围改变")
    for filename,h in locked["output_sha256"].items():
        file=(folder/filename).resolve()
        check(file.is_relative_to(folder),"锁定文件路径异常")
        track(meta,file,h)
    track(meta,folder.parent/"progress.json",locked["decisions_sha256"])
    for filename,h in stamp["audit_digests"].items():
        track(meta,filename,h)
    roster=strings(folder/"decisions.csv")
    check(len(roster)==765 and roster.nodule_id.is_unique and
          roster[roster.review_required=="1"].decision.eq("keep").all() and
          roster[roster.review_required=="0"].decision.eq("auto_keep").all()
          and roster.review_required.eq("1").sum()==107 and roster.decision.eq("auto_keep").sum()==658,
          "复核记录缺失、暂缓或有排除")
    meta.update(source17_5=str(folder),selected21=locked["source21"],protocol=rules,
                lock_sha256=sha(folder/"audit.json"),prediction_inputs="queries.csv + texture_56.csv",
                labels_joined=False,fitted_on_external=False,external_added_to_banks=False)
    check(Path(stamp["step21"])==Path(locked["source21"]) and
          Path(stamp["step17_4"])==Path(locked["source17_4"]),"冻结目录不符")
    return stamp,roster


def prepare(meta,folder):
    stamp,dec=verify_lock(folder,meta)
    m,root,hist,manifest=get_package(meta)
    q=strings(folder/"queries.csv")
    tex=strings(folder/"texture_56.csv")
    check(len(q)==765 and q.patient_id.nunique()==382 and q.nodule_id.is_unique and
          q.nodule_id.equals(tex.nodule_id) and q.nodule_id.equals(dec.nodule_id)
          and dec.patient_id.equals(q.patient_id) and dec.qc_flags.equals(q.qc_flags)
          and q.volume_path.is_unique and q.image_sha256.is_unique,"锁定查询表顺序或身份不符")
    cols=manifest["texture_columns"]
    check(len(cols)==len(set(cols))==56 and cols==stamp["feature_columns"] and
          list(tex)==["nodule_id"]+cols and set(q.columns)=={"patient_id","nodule_id","study_uid",
               "series_uid","volume_path","npz_sha256","image_sha256","mask_sha256","volume_mm3","qc_flags"},
          "查询表或检索表字段异常")
    x=tex[cols].astype(np.float64)
    check(np.isfinite(x.to_numpy()).all(),"纹理非有限")
    records=strings(root/"training_roster.csv")
    paths=[Path(k) for k in hist["input_sha256"] if Path(k).name=="train.csv"]
    check(len(paths)==1,"缺少唯一训练清单")
    source=strings(track(meta,paths[0],hist["input_sha256"][str(paths[0])]))
    check(source.split.eq("train").all() and source.nodule_id.is_unique and len(source)==589 and
          set(source.nodule_id)==set(records.nodule_id),"历史训练表成员变化")
    train=source.set_index("nodule_id").loc[records.nodule_id].reset_index()
    for col in ("patient_id","study_uid","series_uid","image_sha256","nodule_id"):
        check(train[col].equals(records[col]),"训练库和清单不一致 "+col)
        a=set(train[col].str.strip().str.upper())
        b=set(q[col].str.strip().str.upper())
        check(not a&b and "" not in b,"患者或影像交叉 "+col)
    banks=training_assets(m,root,manifest,records,train,meta)
    check(set(banks)==set(FOLDS),"参考库折次异常")
    return m,root,manifest,q,x,banks


def read_queries(m,q,meta):
    start=monotonic()
    hu=np.empty((len(q),*m.SHAPE_ZYX),np.float32)
    volume=np.empty(len(q),np.float64)
    for i,r in enumerate(q.to_dict("records")):
        path=track(meta,r["volume_path"],r["npz_sha256"])
        with np.load(path,allow_pickle=False) as b:
            # 只取 HU、共识掩膜、几何及身份，不使用 NPZ 中的评分标签。
            for k in ("patient_id","nodule_id","study_uid","series_uid"):
                check(str(b[k].item())==r[k],"影像身份不符 "+r["nodule_id"])
            ct,mask=b[m.CT_KEY],b["mask"]
            check(ct.shape==mask.shape==m.SHAPE_ZYX==(64,64,64) and
                  np.isfinite(ct).all() and ct.dtype==np.float32 and mask.dtype==np.uint8
                  and np.isin(mask,(0,1)).all() and str(b["array_order"].item()).lower()=="zyx" and
                  np.allclose(b["spacing_xyz_mm"],np.ones(3),atol=1e-6,rtol=0),"外部影像几何错误")
            check(hashlib.sha256(np.ascontiguousarray(ct)).hexdigest()==r["image_sha256"] and
                  hashlib.sha256(np.ascontiguousarray(mask)).hexdigest()==r["mask_sha256"],"影像或掩膜指纹错误")
            volume[i]=int(mask.sum())
            check(volume[i]==float(r["volume_mm3"])>0,"不符合冻结门控体积定义")
            hu[i]=ct
        if i==0 or (i+1)%75==0 or i+1==len(q):
            tick("[2/6] 外部 CT 与掩膜",i+1,len(q),start)
    meta.update(volume_voi_verified=len(q),queried_patients=int(q.patient_id.nunique()))
    cases=q[["patient_id","nodule_id","qc_flags","image_sha256","mask_sha256"]].copy()
    cases["volume_mm3"]=volume
    return hu,volume,cases

FLIP="conflict_flip"
COUNT=5
PRIMARY=ARMS[-1]
SIMPLE=ARMS[1]
CT=ARMS[0]


def check_scores(unlabeled,manifest,out):
    frame=unlabeled.copy()
    check(frame.nodule_id.is_unique and len(frame)==765 and "label" not in frame,"查询数量或评分锁定错误")
    check(all(list(frame["pred_"+a])==list((frame["p_"+a]>=.5).astype(int)) for a in ARMS),
          "临界概率回读改变了分类")
    frame["pred_"+FLIP]=np.bitwise_xor(frame["pred_"+CT].to_numpy(int),
                                        (frame.conflict_folds>=3).to_numpy(int))
    check((frame["pred_"+FLIP].ne(frame["pred_"+CT])==(frame.conflict_folds>=3)).all(),
          "翻转对照没有按规则执行")
    save(out,"frozen_predictions",frame)
    return frame


def label_join(folder,arm,scores,meta):
    name=arm+"_labels.csv"
    file=folder/name
    check(sha(file)==obj(folder/"audit.json")["output_sha256"][name],"锁定标签发生变化")
    labels=strings(file)
    check(list(labels)==["patient_id","nodule_id","label"] and labels.nodule_id.is_unique
          and set(labels.label)=={"0","1"},"标签格式错误")
    chosen=scores.set_index("nodule_id",drop=False).loc[labels.nodule_id].reset_index(drop=True).copy()
    check(chosen.patient_id.equals(labels.patient_id) and chosen.nodule_id.equals(labels.nodule_id),
          "评分与结节身份不一致")
    chosen["label"]=labels.label.astype(int).to_numpy()
    stats=dict(patients=int(chosen.patient_id.nunique()),nodules=len(chosen),
               low=int((chosen.label==0).sum()),high=int(chosen.label.sum()))
    check(stats==obj(folder/"audit.json")[arm],"锁定病例数有误")
    meta[arm+"_cohort"]=stats
    return chosen


def binary_metrics(y,decision,w):
    den=w.sum(1)
    tp=w@(decision*y)
    tn=w@((1-decision)*(1-y))
    fp=w@(decision*(1-y))
    fn=w@((1-decision)*y)
    high=div(2*tp,2*tp+fp+fn)
    low=div(2*tn,2*tn+fp+fn)
    return dict(accuracy=div(tp+tn,den),precision_low=div(tn,tn+fn),precision_high=div(tp,tp+fp),
                recall_low=div(tn,tn+fp),recall_high=div(tp,tp+fn),
                f1_low=low,f1_high=high,f1_macro=.5*(low+high))


def draw_weights(cases,folder):
    people,rev=np.unique(cases.patient_id.to_numpy(),return_inverse=True)
    n=len(people)
    rng=np.random.default_rng(SEED)
    sample=rng.multinomial(n,np.full(n,1./n),size=DRAWS)
    check(np.all(sample.sum(1)==n),"Bootstrap 抽样错误")
    np.savez_compressed(folder/"patient_draws.npz",patients=people.astype(str),counts=sample,seed=SEED)
    return np.vstack([np.ones(n,dtype=int),sample])[:,rev].astype(np.float64)


def plot_report(folder,cases,y,summary):
    # 二值翻转规则没有连续风险分数，只有混淆矩阵。
    fig,ax=plt.subplots(figsize=(6,5.4),constrained_layout=True)
    ax.plot([0,1],[0,1],ls="--",color="#8a9799")
    for name,color in zip(ARMS,["#51627b","#be690e","#8a51a6","#00846e"]):
        f,t,_=roc_curve(y,cases["p_"+name])
        z=summary[(summary.method==name)&(summary.metric=="auc")].iloc[0]
        ax.plot(f,t,lw=2,color=color,label=f"{name}   {z.estimate:.4f} [{z.ci_low:.4f}, {z.ci_high:.4f}]")
    ax.set(xlabel="False positive rate",ylabel="True positive rate",xlim=(0,1),ylim=(0,1.01),
           title=f"NLST501 | {folder.name} | AUC and patient-cluster 95% CI")
    ax.legend(loc="lower right",fontsize=8)
    ax.grid(alpha=.15)
    fig.savefig(folder/"roc.png",dpi=220)
    plt.close(fig)
    fig,axs=plt.subplots(2,3,figsize=(11,6.6),constrained_layout=True)
    for name,ax in zip((*ARMS,FLIP),axs.ravel()):
        cm=confusion_matrix(y,cases["pred_"+name],labels=[0,1])
        ax.imshow(cm,cmap="Blues",vmin=0,vmax=max(np.bincount(y)))
        for (i,j),v in np.ndenumerate(cm):
            ax.text(j,i,str(v),ha="center",va="center",fontsize=15,
                    color="white" if v>max(np.bincount(y))*.55 else "#182e43")
        ax.set_xticks([0,1],["Low","High"])
        ax.set_yticks([0,1],["Low","High"])
        ax.set(xlabel="Predicted",ylabel="Reader group",title=name)
    axs.flat[-1].axis("off")
    fig.suptitle("NLST501 | "+folder.name+" | threshold 0.5")
    fig.savefig(folder/"confusion_matrices.png",dpi=180)
    plt.close(fig)


def evaluate(cases,folder):
    folder.mkdir(exist_ok=False)
    y=cases.label.to_numpy(dtype=int)
    check(set(y)=={0,1},"需两种标签")
    w=draw_weights(cases,folder)
    ct=cases["pred_"+CT].to_numpy(dtype=int)
    conflict=cases.conflict_folds.to_numpy()>=3
    table,summary,cm_rows,comparisons,changes=[],[],[],[],[]
    results={}
    for arm in (*ARMS,FLIP):
        pred=cases["pred_"+arm].to_numpy(int)
        binary=binary_metrics(y,pred,w)
        if arm==FLIP:
            values=binary
        else:
            p=cases["p_"+arm].to_numpy(float)
            values=metrics(y,p,w)
            for k in ("accuracy","f1_macro"):
                check(np.allclose(binary[k],values[k],equal_nan=True),"二分类指标校验失败")
            values.update(binary)
        results[arm]=values
        tn,fp,fn,tp=map(int,confusion_matrix(y,pred,labels=[0,1]).ravel())
        base=dict(cohort=folder.name,method=arm,nodules=len(y),patients=cases.patient_id.nunique())
        cm_rows.append(dict(**base,TN=tn,FP=fp,FN=fn,TP=tp))
        point=dict(**base,**{k:v[0] for k,v in values.items()},TN=tn,FP=fp,FN=fn,TP=tp)
        check(abs(point["accuracy"]-(tn+tp)/len(y))<1e-12 and
              abs(point["f1_macro"]-(tp/(2*tp+fp+fn)+tn/(2*tn+fp+fn)))<1e-12,
              "混淆矩阵与准确率或 F1 不一致")
        table.append(point)
        for k,v in values.items():
            summary.append(dict(**base,metric=k,**ci(v)))
        cases["correct_"+arm]=(pred==y).astype(int)
        cases["change_"+arm]=np.where(pred==ct,"unchanged",np.where(pred==y,"corrected","harmed"))
    scores=save(folder,"metrics",summary)
    save(folder,"summary",table)
    save(folder,"confusion_matrices",cm_rows)
    save(folder,"predictions",cases)
    for candidate,reference in combinations((*ARMS,FLIP),2):
        candidate,reference=reference,candidate
        names=("brier","auc","accuracy","f1_macro") if candidate!=FLIP else ("accuracy","f1_macro")
        for key in names:
            z=gain(key,results[candidate][key],results[reference][key])
            is_target=key=="brier" and candidate==PRIMARY and reference==SIMPLE
            role="primary" if is_target and folder.name=="primary" else "sensitivity" if is_target else "secondary"
            comparisons.append(dict(cohort=folder.name,candidate=candidate,reference=reference,metric=key,
                               role=role,positive_favors=candidate,**ci(z)))
        alt=cases["pred_"+candidate].to_numpy(int)
        ref=cases["pred_"+reference].to_numpy(int)
        fix=(alt==y)&(ref!=y)
        harm=(alt!=y)&(ref==y)
        for group,mask in [("all",np.ones(len(y),bool)),("conflict",conflict),("agree",~conflict)]:
            if not np.any(mask):
                continue
            denom=w@mask.astype(float)
            good=w@(mask&fix).astype(float)
            bad=w@(mask&harm).astype(float)
            net=good-bad
            info=dict(cohort=folder.name,group=group,candidate=candidate,reference=reference,
                      nodules=int(mask.sum()),patients=cases.loc[mask,"patient_id"].nunique(),
                      corrected=int(good[0]),harmed=int(bad[0]),net=int(net[0]),
                      both_right=int((mask&(alt==y)&(ref==y)).sum()),
                      both_wrong=int((mask&(alt!=y)&(ref!=y)).sum()))
            check(info["corrected"]+info["harmed"]+info["both_right"]+info["both_wrong"]==info["nodules"],
                  "净纠错数无法核对")
            row_ci(info,"accuracy_gain",div(net,denom))
            row_ci(info,"correction_rate",div(good,denom))
            row_ci(info,"harm_rate",div(bad,denom))
            changes.append(info)
    contrasts=save(folder,"paired_differences",comparisons)
    selected=contrasts[contrasts.metric.eq("brier") & contrasts.candidate.eq(PRIMARY)
                       & contrasts.reference.eq(SIMPLE)]
    check(len(selected)==1 and selected.iloc[0].valid_boot==DRAWS,"主比较重抽样失败")
    save(folder,"primary_comparison",selected)
    counts=save(folder,"corrections",changes)
    for model in (*ARMS[1:],FLIP):
        comp=counts[(counts.candidate==model)&(counts.reference==CT)]
        check(comp.iloc[0].net==comp.iloc[1:].net.sum()
              and comp.iloc[0].net==cases["correct_"+model].sum()-cases["correct_"+CT].sum(),"纠错回算失败")
    check(not any((scores.method==FLIP)&scores.metric.isin(["auc","brier"])),"翻转规则不能伪造概率指标")
    pick=selected.iloc[0]
    direct=float(np.mean((cases["p_"+SIMPLE].to_numpy()-y)**2-(cases["p_"+PRIMARY].to_numpy()-y)**2))
    check(abs(pick.estimate-direct)<1e-10,"Brier 差值复算失败")
    plot_report(folder,cases,y,scores)
    print("\n"+folder.name+" | "+str(len(cases))+" nodules, "+str(cases.patient_id.nunique())+" patients")
    print(pd.DataFrame(table)[["method","auc","brier","accuracy","f1_macro","TN","FP","FN","TP"]].round(5).to_string(index=False))
    print(f"Brier({SIMPLE}) - Brier({PRIMARY}) = {pick.estimate:+.6f}  "
          f"paired 95% CI [{pick.ci_low:+.6f}, {pick.ci_high:+.6f}]")
    print(counts[(counts.reference==CT)&(counts.group=="all")][
          ["candidate","corrected","harmed","net"]].to_string(index=False),flush=True)
    return dict(nodules=len(cases),patients=int(cases.patient_id.nunique()),
                conflicts=int(conflict.sum()),conflict_patients=int(cases[conflict].patient_id.nunique()),
                brier_gain=float(pick.estimate),ci_low=float(pick.ci_low),ci_high=float(pick.ci_high))


def evaluate_once(out,source,meta,scores):
    # 输出概率完成锁定后才打开标签表，严格集复用预测，绝不重复检索或前向传播。
    names=["locked_scores.csv","fold_predictions.csv","retrieval_neighbors.csv","frozen_predictions.csv"]
    h={name:sha(out/name) for name in names}
    check(h["locked_scores.csv"]==meta["score_sha256"],"预测表变动")
    baseline=obj(source/"audit.json")
    for f in ("primary_labels.csv","strict_labels.csv"):
        check(sha(source/f)==baseline["output_sha256"][f],"标签文件变动")
    record=dict(protocol_sha256=sha(source/"protocol.json"),lock_sha256=meta["lock_sha256"],
                written_at=datetime.now().isoformat(),predictions=h,cohort_labels_read_for_metrics=False)
    dump(out/"prediction_lock.json",record)
    meta["prediction_lock_sha256"]=sha(out/"prediction_lock.json")
    main=label_join(source,"primary",scores,meta)
    strict=label_join(source,"strict",scores,meta)
    check(main.nodule_id.equals(scores.nodule_id) and
          main[main.nodule_id.isin(strict.nodule_id)].reset_index(drop=True).equals(strict),
          "严格队列不是主队列同一预测的子集")
    meta["labels_joined"]=True
    for name,data in [("primary",main),("strict",strict)]:
        print("[5/6] "+name+" | 2000次患者聚类配对重抽样，预计 1～60 秒",flush=True)
        meta[name+"_results"]=evaluate(data,out/name)
    check(sha(out/"prediction_lock.json")==meta["prediction_lock_sha256"]
          and all(sha(out/name)==v for name,v in h.items()),"指标计算期间预测变化")


def verify_frozen_rows(frozen,scored,cohort):
    """两表均由 strings() 以文本读入。按 ID 配对，严格比较全部冻结列及其原始文本。"""
    check(frozen.columns.is_unique and scored.columns.is_unique,"预测表列名重复 "+cohort)
    check("nodule_id" in frozen and set(frozen.columns)<=set(scored.columns),
          "评分表缺少冻结字段 "+cohort+" "+str(sorted(set(frozen.columns)-set(scored.columns))))
    for frame in (frozen,scored):
        check(frame.nodule_id.is_unique and frame.nodule_id.str.strip().ne("").all(),
              "结节 ID 重复或为空 "+cohort)
    missing=set(scored.nodule_id)-set(frozen.nodule_id)
    check(not missing,"结节未出现在冻结表 "+cohort+" "+str(sorted(missing)[:3]))
    if cohort=="primary":
        check(set(scored.nodule_id)==set(frozen.nodule_id),"主分析未覆盖全部冻结病例")
    # drop=False 保留 nodule_id 原列；reset_index(drop=True) 丢弃定位用的索引。
    # 显式按原始列顺序投影，避免 reset_index() 将 nodule_id 插入首列。
    cols=list(frozen.columns)
    index=frozen.set_index("nodule_id",drop=False)
    expected=index.loc[scored.nodule_id.tolist(),cols].reset_index(drop=True)
    actual=scored.loc[:,cols].reset_index(drop=True)
    if not actual.equals(expected):
        delta=actual.ne(expected)
        changed=delta.to_numpy().nonzero()
        check(len(changed[0])>0,"回读字段类型或结构变化 "+cohort)
        i,j=int(changed[0][0]),int(changed[1][0])
        raise ValueError(f"{cohort} 冻结后预测表改变，结节 {actual.iloc[i]['nodule_id']}，"
                         f"字段 {cols[j]}，原值 {expected.iat[i,j]!r}，读回 {actual.iat[i,j]!r}")
    return len(actual)


def validate_outputs(out,meta):
    frozen=strings(out/"frozen_predictions.csv")
    base=frozen.set_index("nodule_id")
    check(len(base)==765 and base.index.is_unique and base.patient_id.nunique()==382,"无标签清单异常")
    fold_data=strings(out/"fold_predictions.csv")
    votes=fold_data.vote.astype(float)
    expected=(fold_data["base_"+CT].astype(float)>=.5)!=(votes>=.5)
    check(np.array_equal(expected.astype(int),fold_data.conflict.astype(int)),"冲突重算错误")
    cnt=expected.groupby(fold_data.nodule_id).sum().reindex(base.index)
    check(np.array_equal(cnt,base.conflict_folds.astype(int)) and
          np.array_equal(base["pred_"+FLIP].astype(int),
                         (cnt>=3).astype(int)^base["pred_"+CT].astype(int)), "五折冲突计数错误")
    for cohort in ("primary","strict"):
        directory=out/cohort
        scored=strings(directory/"predictions.csv")
        check(len(scored)==meta[cohort+"_cohort"]["nodules"] and scored.nodule_id.is_unique,
              "最终预测数异常")
        matched=verify_frozen_rows(frozen,scored,cohort)
        meta.setdefault("frozen_row_checks",{})[cohort]=dict(rows=matched,columns=len(frozen.columns),differences=0)
        print(f"[6/6] {cohort} 逐字段核验通过：{matched} 行 × {len(frozen.columns)} 个冻结字段，差异 0。",flush=True)
        primary=strings(directory/"primary_comparison.csv")
        check(len(primary)==1 and len(strings(directory/"summary.csv"))==5,"模型报告缺失")
        for arm in ARMS:
            probs=scored["p_"+arm].to_numpy(float)
            check(np.isfinite(probs).all() and np.array_equal((probs>=.5).astype(int),
                      scored["pred_"+arm].astype(int)),"重新计算0.5分类失败")
        for name in ("roc","confusion_matrices"):
            check(plt.imread(directory/(name+".png")).size>0,"绘图未通过回读")
    check(len(strings(out/"retrieval_neighbors.csv"))==19125 and
          len(fold_data)==3825,"记录缺失")
    for path,h in meta["input_sha256"].items():
        check(sha(path)==h,"运行时原始输入被改动 "+path)
    check(sha(Path(__file__))==meta["script_sha256"],"运行时脚本发生变化")


def run(out,meta):
    print("[1/6] 审核 Step17-5 锁定队列与 Step21 固定推理包",flush=True)
    source=lock_path()
    m,root,manifest,q,x,banks=prepare(meta,source)
    print("输入锁定通过。765 个查询，382 位患者，严格组复用 571 个查询。",flush=True)
    hu,volume,cases=read_queries(m,q,meta)
    if CHECK_ONLY:
        meta.update(status="preflight_only",prediction_performed=False)
        print("CHECK_ONLY=True，输入核对完成。正式运行请将 CHECK_ONLY 改回 False。",flush=True)
        return
    device=m.configure_device()
    meta.update(device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu",
                prediction_performed=True,queries=len(q))
    dump(out/"audit.json",meta)
    print("[3/6] 冻结推理设备",device,"20 个模型，按折检索，每折从 5 位不同训练患者取参考。",flush=True)
    result=predict(m,root,manifest,hu,x,volume,cases.patient_id.to_numpy(),device)
    del hu
    print("[4/6] 核对全部五折概率、近邻身份、融合权重和冲突状态，保存标签关联前预测。",flush=True)
    cases=recheck_inference(root,manifest,result,cases,banks,meta,out)
    scores=check_scores(cases,manifest,out)
    del result
    evaluate_once(out,source,meta,scores)
    print("[6/6] 回读两个队列、重查冲突对照及预测，复核来源、模型和文件指纹。",flush=True)
    validate_outputs(out,meta)
    meta.update(status="passed",bootstrap_unit="patient",paired=True,
        bootstrap_replicates=DRAWS,bootstrap_seed=SEED,threshold=THRESHOLD,
        strict_reused_predictions=True,network_inference_passes=1,patients=382,nodules=765,
        interpretation="Fixed reader suspicion endpoint; not pathology. Same locked cases and banks, no adaptation.",
        uncertainty_note="Patient-cluster paired percentile intervals, fixed models. Secondary analyses exploratory.",
        output_sha256={str(k.relative_to(out)):sha(k) for k in out.rglob("*")
                       if k.is_file() and k!=out/"audit.json"})
    for key,h in meta["output_sha256"].items():
        check(sha(out/key)==h,"输出指纹未通过 "+key)


def main():
    global START
    START=monotonic()
    out=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    report=out/"audit.json"
    print("Step17-6 修订版 | NLST501 外部验证。预计 GPU 约 2～12 分钟，CPU 可能更久。结果目录",out,flush=True)
    meta=dict(experiment="Step17-6",status="running",input_sha256={},script_sha256=sha(Path(__file__)),
              python=sys.version,torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__,
              pandas=pd.__version__,check_only=CHECK_ONLY,device_selection="frozen Step21",
              patient_overlap=0,primary_metric="Brier",reader_label_as_input=False)
    dump(report,meta)
    try:
        run(out,meta)
        meta.update(elapsed_seconds=monotonic()-START)
        dump(report,meta)
        check(obj(report)["status"]==meta["status"],"审核回读不一致")
        print("最终状态",meta["status"],"总耗时 %.1f 秒"%(monotonic()-START),"结果目录",out,flush=True)
    except BaseException as exc:
        meta.update(status="failed",reason=str(exc),traceback=traceback.format_exc(),elapsed_seconds=monotonic()-START)
        dump(report,meta)
        print("审核未通过，详情见",report,flush=True)
        raise


if __name__=="__main__":
    main()
