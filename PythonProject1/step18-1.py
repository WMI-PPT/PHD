"""
Step18-1 | 纹理近邻历史 CT 偏差修正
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
EXPERIMENT=1
K=5
SEED=42
DRAWS=2000
THRESHOLD=.5
FOLDS=(1,2,3,4,5)
OUTPUT=ROOT/"step18"/("1_"+ "residual")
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
        if candidate!=names[-1] and reference!="ct_only":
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

# 首次运行需训练 C(5,2)=10 个 CT-only 模型；各外折只取完全没看过该折的4份历史误差。
# 每个 epoch 完成后自动保存。相同输入和设备复用，脚本指纹变化会启用新的缓存。
# 默认沿用原实验30轮，绝不依据评估折的表现挑 epoch；实际耗时取决于硬件。
PLAN=dict(method="texture-neighbor CT residual transfer",primary="residual_mix vs calibrated_vote_mix",
          corrected="clip(Platt(CT) + 0.5 * mean(label_neighbor - Platt(inner_CT_neighbor)),0,1)",
          matched_reference="0.5 * Platt(CT) + 0.5 * mean(label_neighbor)",
          historical="For each pair of original folds, fit CT on the remaining three folds only.",
          threshold=0.5,coefficient=.5,clip_logit=1e-6,
          calibration="Platt logistic C=1 trained only on nested CT OOF predictions inside each outer fitting split")
CACHE=OUTPUT/"pair_cache"


def isolation(d,outer,inner):
    folds=d["folds"]
    avoid=np.isin(folds,[outer,inner])
    ids=np.flatnonzero(~avoid)
    tests=np.flatnonzero(avoid)
    check(outer!=inner and set(d["y"][ids])=={0,1} and
          set(d["people"][ids]).isdisjoint(d["people"][tests]),"两折联合隔离失败")
    return ids,tests


def cache_name(d):
    # 每次运行仍核对来源指纹和拟合名单，绝不复用另一份数据上的缓存。
    signature=dict(inputs=d["meta"]["inputs"],script=d["meta"]["script_sha256"],
                  gpu=d["meta"]["device_name"],torch=str(torch.__version__),seed=SEED)
    code=hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    return CACHE/code[:18], code


def train_pair(d,ct,device,cache,key,first,second,position):
    m=d["m"]
    folder=cache/f"exclude_{first}_{second}"
    folder.mkdir(exist_ok=True,parents=True)
    completed=folder/"complete.json"
    preds=folder/"heldout.csv"
    checkpoint=folder/"resume.pt"
    fit,held=isolation(d,first,second)
    fit_ids=d["ids"][fit].tolist()
    test_ids=d["ids"][held].tolist()
    title=f"[3/5] {position}/10 同时排除折 {first} 和 {second}"
    def validated():
        state=obj(completed)
        check(state["key"]==key and state["status"]=="passed" and
              state["fit"]==fit_ids and state["held"]==test_ids and state["epochs"]==m.EPOCHS
              and sha(preds)==state["prediction_sha256"],"历史两折缓存不一致 "+str(folder))
        df=read(preds)
        prob=df.ct_inner.to_numpy(float)
        check(df.nodule_id.tolist()==test_ids and df.patient_id.tolist()==d["people"][held].tolist()
              and np.isfinite(prob).all() and ((0<=prob)&(prob<=1)).all(),"回读历史 CT 概率异常")
        return held,prob,state
    if completed.is_file():
        log(title+" | 断点缓存复验通过")
        return validated()
    tic=time.monotonic()
    use_amp=device.type=="cuda" and m.AMP_CUDA
    model=m.new_model("ct_only",device)
    optimizer=torch.optim.AdamW(model.parameters(),lr=m.LEARNING_RATE,weight_decay=m.WEIGHT_DECAY)
    amp=torch.amp.GradScaler("cuda",enabled=use_amp)
    loss_fn=torch.nn.BCEWithLogitsLoss()
    generator=torch.Generator().manual_seed(m.SEED)
    loader=torch.utils.data.DataLoader(torch.utils.data.Subset(ct,fit.tolist()),shuffle=True,
           batch_size=m.BATCH_SIZE,num_workers=0,pin_memory=use_amp,generator=generator)
    start=0
    history=[]
    if checkpoint.exists():
        snap=torch.load(checkpoint,map_location="cpu",weights_only=True)
        check(snap["key"]==key and snap["fit"]==fit_ids and snap["pair"]==[first,second],
              "断点参数不同，不允许载入")
        model.load_state_dict(snap["model"],strict=True)
        optimizer.load_state_dict(snap["optimizer"])
        amp.load_state_dict(snap["scaler"])
        generator.set_state(snap["generator"])
        torch.set_rng_state(snap["rng"])
        if use_amp:
            torch.cuda.set_rng_state(snap["cuda_rng"])
        start=int(snap["epoch"])
        history=snap["loss"]
        check(0<=start<=m.EPOCHS and len(history)==start,"断点迭代数异常")
        del snap
        log(title+" | 恢复已完成的 "+str(start)+" 轮")
    for e in range(start,m.EPOCHS):
        model.train()
        total=0.
        count=0
        for images,targets in loader:
            images=images.to(device,non_blocking=use_amp)
            targets=targets.to(device,non_blocking=use_amp)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type,dtype=torch.float16,enabled=use_amp):
                logits=model.classifier(model.encode(images)).squeeze(1)
                loss=loss_fn(logits,targets)
            val=loss.item()
            check(math.isfinite(val),"内层训练损失非有限")
            amp.scale(loss).backward()
            amp.step(optimizer)
            amp.update()
            total+=val*targets.numel()
            count+=targets.numel()
        check(count==len(fit),"内层训练成员数量有误")
        history.append(total/count)
        staged=folder/"writing.pt"
        torch.save(dict(key=key,pair=[first,second],fit=fit_ids,epoch=e+1,model=model.state_dict(),
                        optimizer=optimizer.state_dict(),scaler=amp.state_dict(),generator=generator.get_state(),
                        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state() if use_amp else None,
                        loss=history),staged)
        staged.replace(checkpoint)
        eta=(time.monotonic()-tic)/(e+1-start)*(m.EPOCHS-e-1+(10-position)*m.EPOCHS)
        log(f"{title} | epoch {e+1}/{m.EPOCHS} | train loss={history[-1]:.5f} | 若后续均未缓存，约剩 {eta/60:.1f} 分钟")
    # 只有训练全部结束才读取双留出影像，不计算其损失，不提前停止。
    model.eval()
    blocks=[]
    with torch.inference_mode():
        for i in range(0,len(held),m.BATCH_SIZE):
            images=ct.tensors[0][held[i:i+m.BATCH_SIZE].tolist()].to(device)
            blocks.append(torch.sigmoid(model.classifier(model.encode(images)).float()).flatten().cpu().numpy())
    prob=np.concatenate(blocks)
    check(len(prob)==len(held) and np.isfinite(prob).all(),"双留出预测不完整")
    save(folder,"heldout",pd.DataFrame(dict(nodule_id=test_ids,patient_id=d["people"][held],ct_inner=prob)))
    dump(completed,dict(key=key,status="passed",pair=[first,second],fit=fit_ids,held=test_ids,
        epochs=m.EPOCHS,loss=history,prediction_sha256=sha(preds),checkpoint_sha256=sha(checkpoint)))
    log(title+" | 检查点和历史概率已保存")
    return validated()


def prepare_inner(d,out):
    m=d["m"]
    device=m.configure_device()
    check(m.EPOCHS==30 and m.SEED==SEED,"CT 训练协议变化")
    d["meta"].update(device=str(device),device_name=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu",
                    epochs=m.EPOCHS,batch=m.BATCH_SIZE,learning_rate=m.LEARNING_RATE,weight_decay=m.WEIGHT_DECAY,
                    HU=list(m.HU_WINDOW),inner_fits=10,outer_folds=5)
    cache,key=cache_name(d)
    d["meta"]["cache"]=str(cache)
    log("18-1 首次训练10个模型，预计 GPU 约 10～60 分钟，CPU 可能数小时。已完成的组可复用。")
    log("缓存位置 "+str(cache))
    ct=None
    data=np.full((6,len(d["y"])),np.nan)
    provenance=[]
    for j,(f,g) in enumerate(combinations(FOLDS,2),1):
        if ct is None and not (cache/f"exclude_{f}_{g}"/"complete.json").exists():
            ct=m.load_ct_dataset(d["rows"])
            check(np.array_equal(ct.tensors[1].numpy(),d["y"]),"CT 张量标签错位")
        held,prob,hist=train_pair(d,ct,device,cache,key,f,g,j)
        if device.type=="cuda":
            torch.cuda.empty_cache()
        for excluded,ref_fold in ((f,g),(g,f)):
            which=d["folds"][held]==ref_fold
            indices=held[which]
            check(np.isnan(data[excluded,indices]).all(),"历史预测覆盖重复")
            data[excluded,indices]=prob[which]
            provenance.extend(dict(excluded_query_fold=excluded,reference_fold=ref_fold,
                        nodule_id=d["ids"][idx],patient_id=d["people"][idx],ct_inner=p,
                        excluded_pair=f"{f}_{g}",fit_n=len(hist["fit"]),train_overlap=0)
                        for idx,p in zip(indices,prob[which]))
        for file in ("complete.json","heldout.csv","resume.pt"):
            path=cache/f"exclude_{f}_{g}"/file
            d["meta"]["inputs"][str(path)]=sha(path)
    for f in FOLDS:
        check(np.array_equal(np.isfinite(data[f]),d["folds"]!=f),"双层 CT 缺失或多算")
    table=save(out,"nested_reference_scores",provenance)
    check(len(table)==4*len(d["df"]) and not table.duplicated(["nodule_id","excluded_query_fold"]).any()
          and table.reference_fold.ne(table.excluded_query_fold).all(),"双留出隔离复核异常")
    return data


def experiment(d,z,edges,out):
    from sklearn.linear_model import LogisticRegression
    from scipy.special import expit,logit
    data=prepare_inner(d,out)
    people=d["people"]
    y=d["y"]
    params=[]
    def logits(p):
        return logit(np.clip(p,1e-6,1-1e-6))
    for f,plan in d["plans"].items():
        fit,held=plan["fit"],plan["test"]
        hist=data[f]
        check(np.isfinite(hist[fit]).all() and np.isnan(hist[held]).all()
              and set(people[fit]).isdisjoint(people[held]),"校准交叉")
        # 单个全局校准器只使用本外折参考患者的内层未见预测。
        lr=LogisticRegression(C=1.,solver="lbfgs",max_iter=2000,tol=1e-9)
        lr.fit(logits(hist[fit])[:,None],y[fit])
        check(lr.n_iter_[0]<2000,"校准未收敛")
        def calibrate(prob):
            return expit(lr.intercept_[0]+lr.coef_[0,0]*logits(prob))
        params.append(dict(fold=f,fit_patients=len(set(people[fit])),fit_nodules=len(fit),
                     query_patients=len(set(people[held])),query_nodules=len(held),patient_overlap=0,
                     slope=lr.coef_[0,0],intercept=lr.intercept_[0]))
        z.loc[held,"global_calibrated"]=calibrate(d["ct"][held])
        for i,q in enumerate(held):
            selected=plan["refs"][i]
            ref_ct=calibrate(hist[selected])
            residual=y[selected]-ref_ct
            delta=residual.mean()
            z.loc[q,["mean_neighbor_ct","local_residual","residual_sd","positive_residuals"]]=[
                ref_ct.mean(),delta,residual.std(ddof=1),(residual>0).sum()]
            edges.extend(links(d,q,selected,"residual",lambda j,r:dict(cosine=plan["sim"][i,j],
                excluded_folds=str(f)+"_"+str(int(d["folds"][r])),
                ct_inner=hist[r],calibrated_neighbor_ct=ref_ct[j],residual=residual[j])))
    check(np.allclose(z.local_residual,z.vote-z.mean_neighbor_ct),"残差等式回读失败")
    z["calibrated_vote_mix"]=(z.global_calibrated+z.vote)/2
    z["residual_unclipped"]=z.global_calibrated+.5*z.local_residual
    z["residual_mix"]=z.residual_unclipped.clip(0,1)
    d["meta"]["clipped_scores"]=int((z.residual_mix!=z.residual_unclipped).sum())
    save(out,"calibration_by_fold",params)
    return ["ct_only","neural_uniform","vote","vote_mix","global_calibrated",
            "calibrated_vote_mix","residual_mix"],"calibrated_vote_mix"


def figures(z,names,out):
    fig,ax=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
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
