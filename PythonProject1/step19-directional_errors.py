"""Step19 | 冻结预测的方向性纠错分析（独立脚本，直接运行）
用 Step17-6 的 torch 解释器。无需显卡、训练、重新推理、CT 或另一个项目脚本。
只读 Step15-23 和 Step17-6 的预测与锁定标签，输出到 H 盘独立时间戳目录。
已有结果之后进行的探索性分析，不替代原锁定的 Brier 主比较。
0/1 是医生低/高可疑度；采用二分类 0.5 界线。本实验不推断病理结局。
"""
import os
for name in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(name,"1")
from pathlib import Path
from datetime import datetime
import traceback
import time
import hashlib
import json
import sys
import csv
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

LIDC=Path(r"H:\LIDC-IDRI-H1")
NLST=Path(r"H:\NLST501_audit")
OUT=NLST/"step19"/"directional_errors"
RUN23=None    # 可填写 23_internal_test 下时间戳目录的完整路径
RUN17_6=None  # 可填写 step17_6 下时间戳目录的完整路径
DRAWS=2000
SEED=42
ARMS=("ct_only","two_uniform","two_attention","gate_attention")
CT,UNIFORM,ATTENTION,GATE=ARMS
FLIP="conflict_flip"
NAMES=(*ARMS,FLIP)
PAIRS=[(UNIFORM,CT),(ATTENTION,CT),(GATE,CT),(FLIP,CT),
       (GATE,UNIFORM),(GATE,ATTENTION),(FLIP,GATE)]
GROUPS=("all","conflict","agree")
EXPECTED={"internal":(134,79,71,63,20), "primary":(765,382,471,294,124),
          "strict":(571,322,471,100,73)}
START=time.perf_counter()


def check(ok,why):
    if not ok:
        raise ValueError(why)


def log(msg):
    print(f"{msg} | 已用 {time.perf_counter()-START:.1f} 秒",flush=True)


def obj(f):
    return json.loads(Path(f).read_text(encoding="utf-8-sig"))


def dump(path,report):
    tmp=path.with_suffix(".writing")
    tmp.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as stream:
        fields=next(csv.reader(stream))
    data=pd.read_csv(p,dtype=str,keep_default_na=False,encoding="utf-8-sig")
    check(fields==list(data) and len(fields)==len(set(fields)),"列名不唯一 "+str(p))
    return data


def write(out,stem,rows):
    df=pd.DataFrame(rows).reset_index(drop=True)
    file=out/(stem+".csv")
    df.to_csv(file,encoding="utf-8-sig",index=False,float_format="%.17g")
    other=read(file)
    check(other.shape==df.shape and list(other)==list(df),"输出字段错误 "+stem)
    for col in df:
        if pd.api.types.is_numeric_dtype(df[col]):
            check(np.allclose(pd.to_numeric(other[col],errors="coerce").to_numpy(float),
                  df[col].to_numpy(float),equal_nan=True,rtol=1e-10,atol=1e-12),"数值回读不符 "+stem+" "+col)
        else:
            check(df[col].fillna("").astype(str).tolist()==other[col].tolist(),"文本回读不符 "+col)
    return df


def choose(root,pattern,run,experiment):
    files=[Path(run)/"audit.json"] if run else sorted(root.glob(pattern))
    valid=[f for f in files if obj(f).get("status")=="passed" and obj(f).get("experiment")==experiment]
    check(len(valid)==1,"找不到唯一通过的 "+experiment+"，请填写脚本开头时间戳路径："+str(valid))
    return valid[0].parent.resolve()


def lock_file(meta,p,expected=None):
    p=Path(p)
    digest=sha(p)
    check((expected is None or expected==digest) and meta["input_sha256"].setdefault(str(p),digest)==digest,
          "历史文件指纹变化 "+str(p))
    return p


def check_run(meta,folder,external):
    a=obj(lock_file(meta,folder/"audit.json"))
    check(a["status"]=="passed" and a["patient_overlap"]==0 and a["training_bank_membership"]=="passed",
          "历史审核或患者隔离失败")
    paths={}
    for name,digest in a["output_sha256"].items():
        f=(folder/name).resolve()
        check(f.is_relative_to(folder),"历史输出路径越界")
        paths[f.relative_to(folder).as_posix()]=lock_file(meta,f,digest)
    if external:
        src=Path(a["source17_5"])
        prior=obj(lock_file(meta,src/"audit.json",a["lock_sha256"]))
        check(prior["status"]=="passed" and prior["pending"]==0 and prior["excluded"]==0,
              "17-5 锁定队列不同")
        lock=obj(lock_file(meta,folder/"prediction_lock.json",a["prediction_lock_sha256"]))
        check(lock["lock_sha256"]==a["lock_sha256"] and a["protocol"]["model_arms"]==list(ARMS)
              and a["protocol"]["probability_threshold"]==.5 and a["protocol"]["top_k"]==5
              and a["strict_reused_predictions"] and a["fitted_on_external"] is False,"外部方案错误")
        for file,digest in lock["predictions"].items():
            check(sha(paths[file])==digest,"冻结分数有变动")
        for name in ["primary_labels.csv","strict_labels.csv","protocol.json"]:
            lock_file(meta,src/name,prior["output_sha256"][name])
        check(obj(src/"protocol.json")==a["protocol"],"验证协议变化")
        frozen=read(paths["frozen_predictions.csv"])
    else:
        check(a["threshold"]==.5 and a["nodules"]==134 and a["patients"]==79,"内部测试队列不匹配")
        files=[Path(f) for f in a["input_sha256"] if Path(f).name=="test.csv"]
        check(len(files)==1,"找不到内部测试标签清单")
        src=files[0].parent
        lock_file(meta,files[0],a["input_sha256"][str(files[0])])
        frozen=read(lock_file(meta,folder/"locked_scores.csv",a["score_sha256"]))
    check("label" not in frozen and frozen.nodule_id.is_unique,"冻结表标签或编号异常")
    return a,src,frozen,read(paths["fold_predictions.csv"])


def verify_cases(folder,src,frozen,folds,cohort):
    internal=cohort=="internal"
    current=folder if internal else folder/cohort
    g=read(current/("test_predictions.csv" if internal else "predictions.csv"))
    labels=read(src/("test.csv" if internal else cohort+"_labels.csv"))
    check(g.nodule_id.is_unique and labels.nodule_id.is_unique and
          set(g.nodule_id)==set(labels.nodule_id)<=set(frozen.nodule_id),"病例身份漏项或重复")
    labels=labels.set_index("nodule_id").loc[g.nodule_id]
    check(np.array_equal(labels.patient_id,g.patient_id) and np.array_equal(labels.label,g.label)
          and set(g.label)=={"0","1"},"标签或患者不符")
    hist=frozen.set_index("nodule_id",drop=False).loc[g.nodule_id].reset_index(drop=True)
    check(g.patient_id.equals(hist.patient_id) and g.conflict_folds.astype(int).equals(hist.conflict_folds.astype(int)),
          "冻结身份或分折冲突不同")
    y=g.label.to_numpy(int)
    n=len(frozen)
    check(len(folds)==5*n and not folds.duplicated(["nodule_id","fold"]).any()
          and set(folds.fold)==set("12345") and set(folds.nodule_id)==set(frozen.nodule_id)
          and np.array_equal(folds.patient_id,frozen.set_index("nodule_id").patient_id.loc[folds.nodule_id]),
          "五折身份与数量不符")
    vote=folds.vote.to_numpy(float)
    check(np.isfinite(vote).all() and (vote>=0).all() and (vote<=1).all()
          and np.allclose(vote*5,np.round(vote*5),rtol=0,atol=1e-6),"近邻投票不合法")
    conflict=(folds["base_"+CT].to_numpy(float)>=.5)!=(vote>=.5)
    check(np.array_equal(conflict.astype(int),folds.conflict.astype(int)),"折内冲突异常")
    counts=pd.Series(conflict.astype(int)).groupby(folds.nodule_id).sum().loc[g.nodule_id].to_numpy()
    flag=counts>=3
    check(np.array_equal(counts,g.conflict_folds.astype(int)) and
          np.array_equal(np.where(flag,"conflict","agree"),g.conflict_group),"冲突分组错误")
    check((len(g),g.patient_id.nunique(),int(sum(y==0)),int(sum(y==1)),int(sum(flag)))==EXPECTED[cohort],
          "标签或冲突数量与历史不符 "+cohort)
    pred={}
    for name in ARMS:
        key="p_"+name
        p=g[key].to_numpy(float)
        avg=folds[key].astype(float).groupby(folds.nodule_id).mean().loc[g.nodule_id].to_numpy()
        check(np.isfinite(p).all() and (p>=0).all() and (p<=1).all() and
              np.allclose(p,hist[key].astype(float),atol=1e-12,rtol=0) and
              np.allclose(p,avg,atol=1e-10,rtol=0),"复算概率不符 "+name)
        pred[name]=(p>=.5).astype(int)
        check(np.array_equal(pred[name],g["pred_"+name].astype(int)) and
              np.array_equal(pred[name],hist["pred_"+name].astype(int)),"阈值判断错误 "+name)
    pred[FLIP]=pred[CT]^flag.astype(int)
    if not internal:
        check(np.array_equal(pred[FLIP],g["pred_"+FLIP].astype(int)) and
              np.array_equal(pred[FLIP],hist["pred_"+FLIP].astype(int)), "翻转分类变化")
    oldcm=read(current/"confusion_matrices.csv").set_index("method")
    for name,v in pred.items():
        if name==FLIP and internal:
            continue
        cm=np.bincount(y*2+v,minlength=4)
        check(np.array_equal(cm,oldcm.loc[name,["TN","FP","FN","TP"]].to_numpy(int)),
              "与既往混淆矩阵不一致 "+name)
    return g,flag,y,pred,current


def weights(g,current,internal,out):
    patients,rev=np.unique(g.patient_id.to_numpy(),return_inverse=True)
    n=len(patients)
    if internal:
        draws=np.random.default_rng(SEED).multinomial(n,np.full(n,1/n),size=DRAWS)
        np.savez_compressed(out/"patient_draws.npz",patients=patients.astype(str),counts=draws,seed=SEED)
    else:
        # 复用已冻结的患者配对抽样，保持原有置信区间抽样身份不变。
        with np.load(current/"patient_draws.npz",allow_pickle=False) as pack:
            persons=pack["patients"].astype(str)
            check(len(persons)==n and set(persons)==set(patients),"重抽样患者不同")
            draws=pack["counts"][:,pd.Index(persons).get_indexer(patients)]
    check(draws.shape==(DRAWS,n) and np.issubdtype(draws.dtype,np.integer) and
          np.all(draws.sum(1)==n) and draws.min()>=0,"患者抽样不合规")
    return np.vstack([np.ones(n),draws])[:,rev]


def subgroup(g,mask,y,pred,w,cand,ref,cohort,scope):
    # 方向1 FN→TP：原低实高，改为高可疑。方向2 FP→TN：原高实低，改为低可疑。
    old=pred[ref]
    new=pred[cand]
    fields={}
    def agg(v):
        return w@(v&mask).astype(float)
    def rate(a,b):
        return np.divide(a,b,out=np.full_like(a,np.nan),where=b>0)
    def report(key,v):
        ok=v[1:][np.isfinite(v[1:])]
        lo,hi=np.percentile(ok,[2.5,97.5]) if len(ok)>=.95*DRAWS else (np.nan,np.nan)
        fields.update({key:v[0],key+"_low":lo,key+"_high":hi,key+"_draws":int(len(ok))})
    high,low=y==1,y==0
    up=(new==1)&(old==0)
    down=(new==0)&(old==1)
    nh,nl=agg(high),agg(low)
    fh,fl,hh,hl=agg(high&up),agg(low&down),agg(high&down),agg(low&up)
    fixed,harmed=fh+fl,hh+hl
    net=fixed-harmed
    tn0,fp0,fn0,tp0=[int(n) for n in np.bincount(2*y[mask]+old[mask],minlength=4)]
    tn,fp,fn,tp=[int(n) for n in np.bincount(2*y[mask]+new[mask],minlength=4)]
    check(tp-tp0==int(fh[0]-hh[0]) and tn-tn0==int(fl[0]-hl[0]) and
          tn+tp-tn0-tp0==int(net[0]) and
          int(fixed[0]+harmed[0])==int((mask&(new!=old)).sum()),"转移数未与混淆矩阵闭合")
    fields.update(cohort=cohort,group=scope,candidate=cand,reference=ref,nodules=int(mask.sum()),
        patients=g.loc[mask,"patient_id"].nunique(),low=int(nl[0]),high=int(nh[0]),
        corrected=int(fixed[0]),harmed=int(harmed[0]),net=int(net[0]),changed=int((fixed+harmed)[0]),
        FN_to_TP=int(fh[0]),TP_to_FN=int(hh[0]),FP_to_TN=int(fl[0]),TN_to_FP=int(hl[0]),
        high_net=int(fh[0]-hh[0]),low_net=int(fl[0]-hl[0]),
        ref_TN=tn0,ref_FP=fp0,ref_FN=fn0,ref_TP=tp0,TN=tn,FP=fp,FN=fn,TP=tp,
        affected_patients=g.loc[mask&(new!=old),"patient_id"].nunique())
    report("accuracy_gain",rate(net,nh+nl))
    report("high_recall_gain",rate(fh-hh,nh))
    report("low_recall_gain",rate(fl-hl,nl))
    report("fixed_per_100",100*rate(fixed,nh+nl))
    report("harmed_per_100",100*rate(harmed,nh+nl))
    report("fix_fraction_of_changes",rate(fixed,fixed+harmed))
    report("high_recall",rate(agg(high & (new==1)),nh))
    report("low_recall",rate(agg(low & (new==0)),nl))
    return fields


def previous_counts(current,cohort,output):
    internal=cohort=="internal"
    df=read(current/("direct_transitions.csv" if internal else "corrections.csv"))
    gold={(r["candidate"],r["reference"],r["group"]):r for r in output}
    used=0
    for x in df.itertuples(index=False):
        if (x.candidate,x.reference,x.group) not in gold:
            continue
        r=gold[x.candidate,x.reference,x.group]
        right=int(x.changed_to_right if internal else x.corrected)
        wrong=int(x.changed_to_wrong if internal else x.harmed)
        check((right,wrong,int(x.net),int(x.nodules))==(r["corrected"],r["harmed"],r["net"],r["nodules"]),
              "历史纠错表与逐例复算不符 "+str((cohort,x.candidate,x.reference,x.group)))
        used+=1
    check(used>=9,"未找到主要比较的历史改判数 "+cohort)
    return used


def case_table(g,flag,y,pred,cohort):
    out=g[["patient_id","nodule_id","label","conflict_folds","conflict_group","qc_flags"]].copy()
    out.insert(0,"cohort",cohort)
    for name in NAMES:
        out["pred_"+name]=pred[name]
        if name!=FLIP:
            out["p_"+name]=g["p_"+name]
    changes=[]
    for arm,base in PAIRS:
        codes=np.array(["TN","FP","FN","TP"])
        before=codes[2*y+pred[base]]
        after=codes[2*y+pred[arm]]
        for i in np.flatnonzero(pred[base]!=pred[arm]):
            changes.append(dict(cohort=cohort,patient_id=g.patient_id.iloc[i],nodule_id=g.nodule_id.iloc[i],
                label=int(y[i]),candidate=arm,reference=base,group=g.conflict_group.iloc[i],
                conflict_folds=int(g.conflict_folds.iloc[i]),direction=before[i]+"_to_"+after[i],
                from_class=int(pred[base][i]),to_class=int(pred[arm][i]),
                outcome="corrected" if pred[arm][i]==y[i] else "harmed",
                reference_probability=g["p_"+base].iloc[i],
                candidate_probability=g["p_"+arm].iloc[i] if arm!=FLIP else "",
                qc_flags=g.qc_flags.iloc[i]))
    return out,changes


def plot(direction,root):
    # 所有条形的分母都是该行的全体结节；每个分图独立标注数目。
    rows=direction[(direction["group"]=="all") & (direction.reference==CT) &
                   direction.candidate.isin([GATE,FLIP])].set_index(["cohort","candidate"])
    fig,axes=plt.subplots(1,3,figsize=(13.5,4.2),constrained_layout=True)
    for ax,arm in zip(axes,EXPECTED):
        ds=[rows.loc[(arm,k)] for k in (GATE,FLIP)]
        ind=np.array([3,2,1,0])
        fixed=np.array([int(r[h]) for r in ds for h in ("FN_to_TP","FP_to_TN")])
        harmed=np.array([int(r[h]) for r in ds for h in ("TP_to_FN","TN_to_FP")])
        scale=max(np.max(fixed),np.max(harmed),1)
        ax.barh(ind,fixed,color="#00786B",height=.6,label="Corrected")
        ax.barh(ind,-harmed,color="#BC4E43",height=.6,label="Harmed")
        ax.axvline(0,color="#222b38",lw=1)
        for k,r,w in zip(ind,fixed,harmed):
            ax.text(r+scale*.035,k,str(r),ha="left",va="center",fontsize=10)
            ax.text(-w-scale*.035,k,str(w),ha="right",va="center",fontsize=10)
        ax.set_yticks(ind)
        ax.set_yticklabels(["Gate / high","Gate / low","Flip / high","Flip / low"])
        ax.set_xlim(-scale*1.35,scale*1.35)
        ax.set_xticks([])
        ax.set_title(arm+"  |  n="+str(ds[0].nodules))
        ax.set_xlabel("Harmed    |    Corrected")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    fig.suptitle("Changed decisions vs CT by reader class (high / low) | counts")
    for ext in ("png","pdf"):
        fig.savefig(root/("directional_changes."+ext),dpi=220,bbox_inches="tight")
    plt.close(fig)
    check(plt.imread(root/"directional_changes.png").size>0,"图像回读失败")


def fmt(r,key):
    v,l,h=[r[key+s] for s in ("","_low","_high")]
    return f"{100*v:+.2f} pp [{100*l:+.2f}, {100*h:+.2f}]" if np.isfinite(l) else "NA"


def run(root,meta):
    log("[1/5] 读取历史审核及预测锁")
    internal=choose(LIDC/"step15","23_*/*/audit.json",RUN23,"Step15-23")
    external=choose(NLST,"step17_6/*/audit.json",RUN17_6,"Step17-6")
    meta.update(source23=str(internal),source17_6=str(external))
    a,src,locked,folds=check_run(meta,external,True)
    b,src_b,locked_b,folds_b=check_run(meta,internal,False)
    check(Path(a["source21"])==Path(b["source21"]),"内部与外部验证使用的包不同")
    check(set(locked_b.image_sha256).isdisjoint(locked.image_sha256),"跨队列影像重复")
    meta["frozen_engine"]=a["source21"]
    meta["historical_rows_verified"]={}
    meta["counts"]={}
    total_rows=[]
    all_changes=[]
    patient_rows=[]
    case_sets={}
    summary=[]
    log("[2/5] 从每折概率和五票复核冲突组、分类及历史混淆矩阵")
    for cohort in EXPECTED:
        if cohort=="internal":
            part=verify_cases(internal,src_b,locked_b,folds_b,cohort)
        else:
            part=verify_cases(external,src,locked,folds,cohort)
        case_sets[cohort]=part
    base=case_sets["primary"][0]
    subset=case_sets["strict"][0]
    check(base[base.nodule_id.isin(subset.nodule_id)].reset_index(drop=True).equals(subset),
          "严格队列不是原主队列的相同预测")
    log("[3/5] 逐例分析高低可疑两个方向，进行 2000 次患者聚类配对重抽样")
    tic=time.perf_counter()
    for number,(cohort,(g,flag,y,pred,current)) in enumerate(case_sets.items(),1):
        output=root/cohort
        output.mkdir()
        w=weights(g,current,cohort=="internal",output)
        table,changes=case_table(g,flag,y,pred,cohort)
        write(output,"prediction_review",table)
        events=write(output,"changed_cases",changes)
        all_changes.extend(changes)
        totals=[]
        for candidate,reference in PAIRS:
            for scope,mask in zip(GROUPS,[np.ones(len(g),dtype=bool),flag,~flag]):
                r=subgroup(g,mask,y,pred,w,candidate,reference,cohort,scope)
                totals.append(r)
                ev=events[(events.candidate==candidate)&(events.reference==reference)]
                if scope!="all":
                    ev=ev[ev.group==scope]
                check(len(ev)==r["changed"] and
                      all((ev.direction==key).sum()==r[key] for key in ("FN_to_TP","FP_to_TN","TN_to_FP","TP_to_FN")),
                      "逐例转移表与汇总不同")
            full,conf,agree=totals[-3:]
            for key in ("high_net","low_net","net","corrected","harmed","TN","TP","FN","FP",
                        "FN_to_TP","TP_to_FN","FP_to_TN","TN_to_FP","nodules"):
                check(full[key]==conf[key]+agree[key],"分组计数不闭合")
            # 每位患者的计数，不按患者把多个结节合成一个病理标签。
            old,new=pred[reference],pred[candidate]
            cases=pd.DataFrame(dict(patient_id=g.patient_id,nodules=1,conflict=flag.astype(int),
                FN_to_TP=((y==1)&(old==0)&(new==1)).astype(int),TP_to_FN=((y==1)&(old==1)&(new==0)).astype(int),
                FP_to_TN=((y==0)&(old==1)&(new==0)).astype(int),TN_to_FP=((y==0)&(old==0)&(new==1)).astype(int)))
            by=cases.groupby("patient_id",as_index=False).sum()
            by["net"]=by.FN_to_TP+by.FP_to_TN-by.TP_to_FN-by.TN_to_FP
            check(by.net.sum()==full["net"],"患者汇总异常")
            by.insert(0,"cohort",cohort)
            by.insert(1,"candidate",candidate)
            by.insert(2,"reference",reference)
            patient_rows.extend(by.to_dict("records"))
            summary.append(dict(**full,conflict_net=conf["net"],agree_net=agree["net"],
                patients_better=int(sum(by.net>0)),patients_worse=int(sum(by.net<0)),
                patients_no_net_change=int(sum(by.net==0))))
        meta["historical_rows_verified"][cohort]=previous_counts(current,cohort,totals)
        meta["counts"][cohort]=dict(nodules=len(g),patients=g.patient_id.nunique(),
                  high=int(y.sum()),low=int(len(y)-y.sum()),conflict=int(flag.sum()))
        total_rows.extend(totals)
        write(output,"directional_summary",totals)
        log(f"  完成 {cohort} {number}/3，{len(g)} 个结节，本阶段预计剩余 "
            f"{(time.perf_counter()-tic)*(3-number)/number:.1f} 秒")
    log("[4/5] 保存论文汇总、病例和患者表、方向对比图")
    detail=write(root,"all_comparisons",total_rows)
    brief=write(root,"overall",summary)
    write(root,"changed_cases",all_changes)
    write(root,"patient_counts",patient_rows)
    focus=detail[((detail.reference==CT)&(detail.candidate.isin([GATE,FLIP])))|
                 ((detail.reference==GATE)&(detail.candidate==FLIP))]
    write(root,"key_comparisons",focus)
    plot(detail,root)
    log("[5/5] 回读各表、核对旧结果、输入输出指纹")
    check(len(detail)==3*len(PAIRS)*len(GROUPS) and len(brief)==3*len(PAIRS)
          and not detail.duplicated(["cohort","group","candidate","reference"]).any(),"汇总表漏行")
    for k,v in meta["input_sha256"].items():
        check(sha(k)==v,"计算期间历史文件发生变化 "+k)
    check(sha(Path(__file__))==meta["script_sha256"],"运行时脚本发生变化")
    primary=focus[focus.cohort=="primary"]
    print("\nNLST501 主要分析，参考方法 -> 候选方法。正值代表候选组净多判对。")
    for r in primary[primary.group=="all"].to_dict("records"):
        print("\n",r["reference"],"->",r["candidate"])
        print("高可疑：从低改对 %d，原高改错 %d，净增 %+d；高可疑召回率变化 %s"%
              (r["FN_to_TP"],r["TP_to_FN"],r["high_net"],fmt(r,"high_recall_gain")))
        print("低可疑：从高改对 %d，原低改错 %d，净增 %+d；低可疑召回率变化 %s"%
              (r["FP_to_TN"],r["TN_to_FP"],r["low_net"],fmt(r,"low_recall_gain")))
        print("总体改对 %d，改错 %d，净增 %+d，准确率变化 %s"%
              (r["corrected"],r["harmed"],r["net"],fmt(r,"accuracy_gain")))
    print("\n全部队列：")
    show=focus[focus.reference==CT]
    print(show[["cohort","group","candidate","nodules","FN_to_TP","TP_to_FN","FP_to_TN",
                "TN_to_FP","high_net","low_net","net"]].to_string(index=False))
    meta.update(status="passed",elapsed_seconds=time.perf_counter()-START,
                output_sha256={str(f.relative_to(root)):sha(f) for f in root.rglob("*")
                               if f.is_file() and f.name!="audit.json"})
    check(all(sha(root/name)==h for name,h in meta["output_sha256"].items()),"输出摘要复核失败")
    dump(root/"audit.json",meta)
    log("审核通过，结果目录 "+str(root))


def main():
    root=OUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(exist_ok=False,parents=True)
    print("Step19 | 预计 3～40 秒，机械盘可能更长。输出",root,flush=True)
    meta=dict(experiment="Step19",status="running",input_sha256={},script_sha256=sha(Path(__file__)),
              python=sys.version,pandas=pd.__version__,numpy=np.__version__,draws=DRAWS,seed=SEED,
              frozen_predictions_only=True,training=False,model_inference=False,patient_paired=True,
              post_hoc=True,threshold=.5,reference_endpoint="radiologist suspicion, not histology",
              interpretation="Nodule-weighted differences within each cohort. No pooling of overlapping cohorts.",
              conflict=">=3 folds with fold CT vs nearest 5 majority disagreement; 0.5 tie assigned high",
              flip="flip the thresholded CT ensemble if conflict, otherwise keep CT. Binary only.",
              bootstrap="Whole patient paired percentile intervals, fixed models; subgroup masks after cohort resampling. "
                        "Undefined rates left empty. No multiple comparisons adjustment.",
              corrected="wrong to right vs reference",harmed="right to wrong vs reference",
              high_net="FN_to_TP - TP_to_FN",low_net="FP_to_TN - TN_to_FP",
              units="recall and accuracy gains are fractions; times 100 for percentage points; *_per_100 use 100 nodules")
    dump(root/"audit.json",meta)
    try:
        run(root,meta)
    except BaseException as e:
        meta.update(status="failed",error=str(e),traceback=traceback.format_exc(),elapsed_seconds=time.perf_counter()-START)
        dump(root/"audit.json",meta)
        print("审核未通过，请查看",root/"audit.json",flush=True)
        raise


if __name__=="__main__":
    main()
