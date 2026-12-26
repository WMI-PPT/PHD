r"""Step15-12 在同一体积相近候选库比较纹理、CT、体积和随机检索。PyCharm 独立运行。
依赖 numpy、pandas、scikit-learn、matplotlib 和 PyTorch，沿用原 torch 环境。
仅读取 Step3 训练清单对应病例，不重训编码器。M=1 是医生高可疑评分，B=0 为低可疑。
主实验：同折高低可疑结节对的排序差，纹理等票减体积等票。每位查询的五票来自不同患者。
"""
import os
import time
import json
import hashlib
from datetime import datetime
from pathlib import Path
from math import comb

import numpy as np
import pandas as pd
import sklearn
import torch
from torch import nn
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT=Path(r"H:\LIDC-IDRI-H1")
RUN11=None    # 有多个通过的目录时改为 Path(r"H:\...\11_size_control\运行时间戳")
RUN_CT=None   # 多次 CT 检索运行时指定 Step10 的 cv5/ct/运行时间戳
OUTPUT=ROOT/"step15"/"12_matched_retrieval"
SEED=42
BOOT=2000
K=5
FOLDS=[1,2,3,4,5]
RATIOS=[1.10,1.25,1.50,2.00]
MAIN=1.25
DEVICE="auto"    # 自动用 CUDA，无 CUDA 时用 CPU。显存不足可改为 "cpu"
# 冻结参考 CT 复现补丁 v2。读取原 Step8 批量，保留其 CUDA 卷积精度。
REPLAY_ATOL=1e-6
REPLAY_RTOL=1e-6
REPLAY_AUDIT=[]
RULES=["nearest_volume","best_per_key"]
KEYS=["texture","CT","volume","random"]
TARGET="TGRA"
METHODS=KEYS+["random_expected","volume_lr","texture_lr","TGRA"]
CONTRASTS=[("texture","volume"),("texture","CT"),("texture","random_expected"),
           ("texture","random"),("CT","volume"),("CT","random_expected"),
           ("volume","random_expected"),("texture","volume_lr"),("texture","texture_lr"),
           ("TGRA","texture"),("TGRA","texture_lr")]
# random 为固定种子的一次实际 5 票；random_expected 为随机取 5 位患者时的期望指标。
# best_per_key 比较所有符合大小的结节，按每种键的第一名代表患者。
# 该敏感性分析的随机对照仍从体积最近的每患者代表抽取，随机病人池相同。


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda:f.read(1024*1024),b""):
            h.update(buf)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read(path):
    return pd.read_csv(path,encoding="utf-8-sig",keep_default_na=False)


def indexed(path):
    df=read(path).set_index("nodule_id")
    check(df.index.is_unique and df.index.to_series().ne("").all(),f"结节 ID 缺失或重复 {path}")
    return df


def same(d,df,name):
    check(set(d.index)==set(df.index),f"{name} 结节集合不同")
    df=df.loc[d.index]
    for key in ["patient_id","label","heldout_fold"]:
        check(d[key].eq(df[key]).all(),f"{name} {key} 不符")
    return df


def choose(parent,filename,valid,explicit):
    if explicit:
        p=Path(explicit)
        check(valid(load(p/filename)),f"指定目录未通过审核 {p}")
        return p
    paths=[p.parent for p in parent.glob("*/"+filename) if valid(load(p))]
    check(len(paths)==1,f"请在顶部手动指定 {parent} 运行目录。候选 {paths}")
    return paths[0]


def valid11(a):
    return (a.get("status")=="passed" and a.get("scope")=="train_oof"
            and a.get("experiment")=="Step15-11" and a.get("patients")==370
            and a.get("nodules")==589 and a.get("patient_overlap")==0)


def valid_ct(a):
    return (a.get("output_audit")=="passed" and a.get("run_state")=="finished"
            and a.get("source_split")=="train" and a.get("config",{}).get("folds")==5
            and a["config"].get("retrieval_mode")=="ct"
            and a["config"].get("retrieval_key")=="frozen_step8_ct_embedding")


def inputs():
    source=choose(ROOT/"step15"/"11_size_control","audit.json",valid11,RUN11)
    a=load(source/"audit.json")
    versions={Path(k):h for k,h in a["input_sha256"].items()}
    for path,old in versions.items():
        check(sha(path)==old,f"上游文件在 Step15-11 后发生改变 {path}")
    def add(p):
        p=Path(p)
        now=sha(p)
        check(versions.get(p,now)==now,f"上游文件版本不一致 {p}")
        versions[p]=now
        return p
    def locate(name,step=None):
        opts=[p for p in versions if p.name==name and
              (step is None or any(folder.startswith(f"step{step}_") for folder in p.parts))]
        check(len(opts)==1,f"无法唯一定位 {name}，步骤 {step}：{opts}")
        return opts[0]
    add(source/"audit.json")
    d=indexed(add(source/"predictions.csv"))
    first=load(locate("cases.csv").parent/"audit.json")
    check(first["status"]=="passed" and first["temperature"]==.2,"Step15-1 审核或温度不符")
    paths={k:Path(first["inputs"][k]) for k in ["train","links","oof","folds"]}
    for k,path in paths.items():
        check(versions.get(path)==first["sha256"][k],f"历史文件版本错位 {k}")
    train=indexed(paths["train"])
    check(train.index.equals(d.index) and train.split.eq("train").all() and len(d)==589
          and d.patient_id.ne("").all() and d.patient_id.nunique()==370
          and train.patient_id.eq(d.patient_id).all() and train.label.eq(d.label).all()
          and train.resampled_mask_voxels.eq(d.volume_mm3).all() and d.volume_mm3.between(1,64**3).all()
          and (d.volume_mm3%1==0).all() and set(d.label)=={0,1} and d.label.sum()==285
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and set(d.heldout_fold)==set(FOLDS),"训练集、体积或患者分折错误")
    orig=same(d,indexed(paths["oof"]),"Step11")
    check(np.allclose(d.TGRA,orig.probability_M,rtol=0,atol=1e-12),"历史 TGRA 分数不一致")
    data6=load(locate("cv_summary.json",6))["input"]
    featfile=Path(data6["texture_csv"])
    check(versions[paths["train"]]==data6["train_csv_sha256"] and
          versions[featfile]==data6["texture_csv_sha256"],"训练清单或特征版本不符")
    feat=indexed(featfile).loc[d.index]
    cols=[k for k in feat if k.startswith("original_")]
    check(len(cols)==56 and [sum(k.startswith("original_"+tag+"_") for k in cols)
          for tag in ["glcm","glrlm","glszm"]]==[24,16,16] and feat.split.eq("train").all()
          and feat.label.eq(d.label).all() and feat.patient_id.eq(d.patient_id).all(),"纹理输入异常")
    x=feat[cols].to_numpy(dtype=float)
    check(np.isfinite(x).all(),"纹理有非有限值")
    run=choose(ROOT/"step10"/"cv5"/"ct","cv_summary.json",valid_ct,RUN_CT)
    meta=load(add(run/"cv_summary.json"))
    guided=Path(meta["input"]["guided_reference"])
    pre=load(add(guided/"cv_summary.json"))
    conf=pre["config"]
    check(pre["output_audit"]=="passed" and pre["source_split"]=="train" and pre["run_state"]=="finished"
          and conf["folds"]==5 and conf["seed"]==42 and conf["inference_input"]=="ct_only"
          and conf["hu_window"]==[-1000.,400.] and conf["shape_zyx"]==[64,64,64],
          "Step8 条件、CT 输入范围或分折不一致")
    for record in [meta,pre]:
        item=record["input"]
        check(item["train_csv_sha256"]==versions[paths["train"]] and
              item["texture_csv_sha256"]==versions[featfile],"CT 权重对应的清单版本不符")
    for path in [paths["folds"],add(run/"patient_folds.csv"),add(guided/"patient_folds.csv")]:
        pf=read(path).set_index("patient_id")
        check(pf.index.is_unique and set(pf.index)==set(d.patient_id) and
              d.patient_id.map(pf.heldout_fold).eq(d.heldout_fold).all(),"Step8/10/11 患者分折不一致")
    pred=same(d,indexed(add(guided/"oof_predictions.csv")),"Step8")
    d["encoder_oof"]=pred.probability_M
    ctlinks=read(add(run/"retrieval_neighbors.csv"))
    tlinks=read(paths["links"])
    for links in [tlinks,ctlinks]:
        q,n=links.query_nodule_id,links.neighbor_nodule_id
        check(len(links)==len(d)*5 and set(q)==set(d.index) and n.isin(d.index).all()
              and q.map(d.patient_id).eq(links.query_patient_id).all()
              and n.map(d.patient_id).eq(links.neighbor_patient_id).all()
              and n.map(d.label).eq(links.neighbor_label).all()
              and q.map(d.heldout_fold).eq(links.heldout_fold).all()
              and n.map(d.heldout_fold).ne(links.heldout_fold).all()
              and links.groupby(q).neighbor_patient_id.nunique().eq(K).all()
              and not links.duplicated(["query_nodule_id","rank"]).any()
              and links["rank"].isin(range(1,K+1)).all(),"历史检索越折、患者、票数或标签错误")
    ck={}
    for f in FOLDS:
        block=guided/f"fold_{f:02d}"
        files=list(block.glob("*texture_guided*.pt"))
        preferred=[p for p in files if "last" in p.name]
        opts=preferred or files
        check(len(opts)==1,f"第 {f} 折无法唯一定位 Step8 的最后一轮权重 {opts}")
        ck[f]=add(opts[0])
        add(run/f"fold_{f:02d}"/"retrieval_bank.npz")
    check(all(d[m].between(0,1).all() for m in ["texture_lr","volume_lr","texture_equal","volume_equal","TGRA"]),
          "历史预测越界")
    d=d.reset_index()
    return d,x,cols,train.loc[d.nodule_id].reset_index(),versions,source,run,conf,ck,tlinks,ctlinks


class Block(nn.Module):
    def __init__(self,a,b,stride=1):
        super().__init__()
        self.conv1=nn.Conv3d(a,b,3,stride=stride,padding=1,bias=False)
        self.bn1=nn.BatchNorm3d(b)
        self.conv2=nn.Conv3d(b,b,3,padding=1,bias=False)
        self.bn2=nn.BatchNorm3d(b)
        self.relu=nn.ReLU(inplace=True)
        self.skip=nn.Identity() if a==b and stride==1 else nn.Sequential(
            nn.Conv3d(a,b,1,stride=stride,bias=False),nn.BatchNorm3d(b))

    def forward(self,x):
        z=self.relu(self.bn1(self.conv1(x)))
        return self.relu(self.bn2(self.conv2(z))+self.skip(x))


class FrozenCT(nn.Module):
    def __init__(self,num):
        super().__init__()
        self.stem=nn.Sequential(nn.Conv3d(1,64,7,stride=2,padding=3,bias=False),
                                nn.BatchNorm3d(64),nn.ReLU(inplace=True),nn.MaxPool3d(3,stride=2,padding=1))
        self.layer1=nn.Sequential(Block(64,64),Block(64,64))
        self.layer2=nn.Sequential(Block(64,128,2),Block(128,128))
        self.layer3=nn.Sequential(Block(128,256,2),Block(256,256))
        self.layer4=nn.Sequential(Block(256,512,2),Block(512,512))
        self.pool=nn.AdaptiveAvgPool3d(1)
        self.classifier=nn.Linear(512,1)
        self.texture_head=nn.Linear(512,num)

    def forward(self,x):
        h=self.layer4(self.layer3(self.layer2(self.layer1(self.stem(x)))))
        return self.pool(h).flatten(1)


def normalize(z):
    z=z.astype(np.float32)
    return z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)


def patient_best(idx,score,people):
    ordered=idx[np.argsort(-score[idx],kind="stable")]
    _,unique=np.unique(people[ordered],return_index=True)
    return ordered[np.sort(unique)]


def replay(d,links,idx,bank,sim,patients,title):
    # 检查原始不限体积检索，防止错误模型、折号或特征空间混用。
    lookup=pd.Series(d.index.to_numpy(),index=d.nodule_id)
    held=links[links.heldout_fold==int(d.heldout_fold.iloc[idx[0]])]
    def field(name):
        return held.pivot(index="query_nodule_id",columns="rank",values=name).loc[
            d.nodule_id.iloc[idx],list(range(1,K+1))].to_numpy()
    stored=lookup.loc[field("neighbor_nodule_id").ravel()].to_numpy().reshape(len(idx),K)
    history=field("key_cosine_similarity").astype(float)
    require_tol=3e-5 if title=="CT" else 4e-6
    check(np.allclose(np.take_along_axis(sim,stored,axis=1),history,atol=require_tol,rtol=0),
          f"{title} 历史余弦值复核失败")
    changed=0
    for r in range(len(idx)):
        best=patient_best(bank,sim[r],patients)[:K]
        changed+=int((best!=stored[r]).sum())
        left=np.ones(len(bank),bool)
        for k,chosen in enumerate(stored[r]):
            check(sim[r,chosen]>=sim[r,bank[left]].max()-require_tol,f"{title} 检索排名复核异常")
            left &= patients[bank]!=patients[chosen]
    return changed


@torch.inference_mode()
def ct_sim(d,train,fold,bank,held,run,conf,ck,device,start):
    # Step10 保存的是参考库。留出病例必须由相同原折的 Step8 冻结编码器重新前向。
    items=torch.load(ck[fold],map_location="cpu",weights_only=True)
    prep=items["texture_preprocessing"]
    check(items["fold"]==fold and items["epoch"]==conf["epochs_per_fold"] and
          items["architecture"]==conf["architecture"] and prep["fit_nodules"]==len(bank),
          f"Step8 第 {fold} 折权重元数据不符")
    net=FrozenCT(len(prep["kept_indices"]))
    net.load_state_dict(items["model_state_dict"],strict=True)
    net.to(device).eval().requires_grad_(False)
    with np.load(run/f"fold_{fold:02d}"/"retrieval_bank.npz",allow_pickle=False) as archive:
        check(np.array_equal(archive["nodule_id"].astype(str),d.nodule_id.to_numpy()[bank])
              and np.array_equal(archive["patient_id"].astype(str),d.patient_id.to_numpy()[bank])
              and np.array_equal(archive["label"],d.label.to_numpy()[bank]),"CT 库与本折训练病例不符")
        bank_ct=archive["ct_embedding"].astype(np.float32)
        bank_key=archive["retrieval_key"].astype(np.float32)
    check(bank_ct.shape==(len(bank),512) and np.allclose(normalize(bank_ct),bank_key,atol=2e-6,rtol=0),
          "第10步 CT 库检索键异常")
    vectors,probs=[],[]
    batch=int(conf["batch_size"])
    check(batch>0 and items["config"]["batch_size"]==batch, f"第 {fold} 折 batch_size 与历史配置不一致")
    order=held
    for left in range(0,len(order),batch):
        images=[]
        for h in order[left:left+batch]:
            row=train.iloc[h]
            path=Path(row.volume_path)
            with np.load(path,allow_pickle=False) as arr:
                for key in ("patient_id","nodule_id","study_uid","series_uid","label"):
                    check(str(arr[key].item())==str(row[key]),f"影像标识不符 {path} {key}")
                img=arr["image_hu"]
                check(img.shape==(64,64,64) and img.dtype==np.float32 and np.isfinite(img).all()
                      and str(arr["array_order"].item())=="zyx"
                      and np.allclose(arr["spacing_xyz_mm"],1.,atol=1e-6,rtol=0)
                      and hashlib.sha256(np.ascontiguousarray(img)).hexdigest()==row.image_sha256,
                      f"影像指纹、几何或值域错误 {path}")
                image=np.clip(img,-1000.,400.).astype(np.float32)
                image+=1000.
                image*=2./1400.
                image-=1.
                images.append(image)
        # Step8/10 只在训练阶段使用 AMP，冻结前向与分类均采用原来的 float32 路径。
        vec=net(torch.from_numpy(np.stack(images)[:,None]).to(device))
        vectors.append(vec.float().cpu().numpy())
        probs.append(torch.sigmoid(net.classifier(vec).flatten().float()).cpu().numpy())
        done=left+len(images)
        if left==0 or done%40==0 or done==len(order):
            elapsed=time.monotonic()-start
            total=int((d.heldout_fold<fold).sum())+done
            print(f"[2/5] 冻结 CT 编码器，折 {fold}/5，{done}/{len(order)}，总计 {total}/{len(d)}，"
                  f"已用 {elapsed:.1f} 秒，预计读取剩余 {elapsed*(len(d)-total)/total:.1f} 秒",flush=True)
    expected=d.encoder_oof.to_numpy(dtype=np.float64)[held]
    actual=np.concatenate(probs).astype(np.float64)
    check(actual.shape==expected.shape and np.isfinite(actual).all() and np.isfinite(expected).all(),
          f"第 {fold} 折 Step8 概率覆盖异常")
    errors=np.abs(actual-expected)
    worst=int(errors.argmax())
    err=float(errors[worst])
    passed=np.isclose(actual,expected,rtol=REPLAY_RTOL,atol=REPLAY_ATOL)
    REPLAY_AUDIT.append(dict(fold=int(fold),heldout_nodules=len(held),batch=batch,
                        max_error=err,mean_error=float(errors.mean()),failed=int((~passed).sum()),
                        allclose=bool(passed.all())))
    check(passed.all(),f"第 {fold} 折 Step8 复现失败 {int((~passed).sum())}/{len(held)}，"
          f"最大误差 {err:.9g}，历史值 {expected[worst]:.10g}，复算 {actual[worst]:.10g}，"
          f"batch={batch}，设备={device}，请检查 PyTorch/cuDNN 版本、TF32 环境变量和权重")
    ct=np.full((len(held),len(d)),np.nan,dtype=np.float32)
    ct[:,bank]=np.clip(normalize(np.concatenate(vectors)) @ bank_key.T,-1,1)
    return ct,err


def random_pmf(m,h):
    # 在 m 位患者中均匀不放回抽 K 位，高可疑票数的精确分布，不依赖单个随机种子。
    den=comb(m,K)
    return np.array([comb(h,k)*comb(m-h,K-k)/den for k in range(K+1)])


def run_retrieval(d,x,train,run,conf,ck,texture_links,ct_links,device,start):
    v=d.volume_mm3.to_numpy(dtype=np.int64)
    patients=d.patient_id.to_numpy()
    labels=d.label.to_numpy(dtype=int)
    ids=d.nodule_id.to_numpy()
    fold=d.heldout_fold.to_numpy()
    # 保留 Step11 的体积同距离规则。
    tie=np.asarray([hashlib.sha256(("volume|"+str(z)).encode()).hexdigest() for z in ids])
    counts=[]
    rows=[]
    banks=[]
    links=[]
    audits=[]
    for f in FOLDS:
        bank,held=[np.flatnonzero(mask) for mask in [fold!=f,fold==f]]
        check(set(patients[bank]).isdisjoint(patients[held]),f"原折 {f} 患者交叉")
        kept=VarianceThreshold(0.).fit(x[bank]).get_support(indices=True)
        sc=StandardScaler().fit(x[bank][:,kept])
        check(int(sc.n_samples_seen_)==len(bank),"纹理标准化范围异常")
        z=normalize(sc.transform(x[:,kept]))
        sim=np.clip(z[held] @ z.T,-1.,1.)
        ct,error=ct_sim(d,train,f,bank,held,run,conf,ck,device,start)
        ch_tex=replay(d,texture_links,held,bank,sim,patients,"texture")
        ch_ct=replay(d,ct_links,held,bank,ct,patients,"CT")
        audits.append(dict(fold=f,bank_nodules=len(bank),bank_patients=len(set(patients[bank])),
                           heldout_nodules=len(held),heldout_patients=len(set(patients[held])),
                           CT_max_error=error,CT_rank_changes=ch_ct,texture_rank_changes=ch_tex,
                           patients_in_bank_and_holdout=0,kept_features=len(kept)))
        # 不按标签、结局或模型结果调整候选库；不因近邻不足放宽单个查询的体积范围。
        for j,q in enumerate(held):
            dist=np.abs(np.log(v.astype(float)/v[q]))
            sims={"texture":sim[j],"CT":ct[j],"volume":-dist}
            names=np.argsort(tie[bank],kind="stable")
            ordered=bank[names]
            ratio=np.maximum(v,v[q])/np.minimum(v,v[q])
            for cutoff in RATIOS:
                tag=f"{cutoff:.2f}"
                eligible=ordered[np.maximum(v[ordered],v[q])*100<=int(round(100*cutoff))*np.minimum(v[ordered],v[q])]
                reps=patient_best(eligible,-dist,patients)
                meta=dict(ratio_limit=tag,heldout_fold=f,nodule_id=ids[q],patient_id=patients[q],label=labels[q],
                          volume_mm3=v[q],eligible_nodules=len(eligible),eligible_patients=len(reps),
                          eligible=int(len(reps)>=K))
                counts.append(meta)
                if not meta["eligible"]:
                    continue
                check(len(set(patients[reps]))==len(reps) and not (fold[eligible]==f).any()
                      and patients[q] not in patients[eligible],"候选库越界或患者重复")
                # 所有方法在查阅标签前完成排序。随机对照先等概率抽 5 位患者，代表为体积最近结节。
                seed=int.from_bytes(hashlib.sha256((str(SEED)+"|"+str(ids[q])+"|"+tag).encode()).digest()[:8],"big")
                random_ids=np.random.default_rng(seed).choice(reps,size=K,replace=False)
                for rule in RULES:
                    pool=reps if rule=="nearest_volume" else eligible
                    chosen={key:patient_best(pool,score,patients)[:K] for key,score in sims.items()}
                    chosen["random"]=random_ids
                    # 同一个查询只让一名患者占一个投票位置。先选结节，再读取标签。
                    row=dict(**meta,rule=rule,pool_nodules=len(pool),volume_lr=d.volume_lr.iloc[q],
                             texture_lr=d.texture_lr.iloc[q],TGRA=d.TGRA.iloc[q])
                    positives=int(labels[reps].sum())
                    pmf=random_pmf(len(reps),positives)
                    row["eligible_M_representatives"]=positives
                    row["random_expected"]=positives/len(reps)
                    for k,pr in enumerate(pmf):
                        row[f"random_p{k}"]=pr
                    for method,near in chosen.items():
                        check(len(near)==K and len(set(patients[near]))==K and set(near).issubset(pool)
                              and (fold[near]!=f).all() and (ratio[near]<=cutoff+1e-12).all(),
                              f"近邻不满足条件 {f} {ids[q]} {method}")
                        row[method]=float(labels[near].sum()/K)
                        row[method+"_median_ratio"]=float(np.median(ratio[near]))
                        row[method+"_exact"]=int((v[near]==v[q]).sum())
                        for rank,k in enumerate(near,1):
                            links.append(dict(ratio_limit=tag,rule=rule,method=method,heldout_fold=f,
                                       query_nodule_id=ids[q],query_patient_id=patients[q],rank=rank,
                                       neighbor_nodule_id=ids[k],neighbor_patient_id=patients[k],neighbor_fold=fold[k],
                                       neighbor_label=labels[k],query_volume_mm3=v[q],neighbor_volume_mm3=v[k],
                                       volume_ratio=ratio[k],weight=1/K,
                                       criterion=float(sims[method][k]) if method!="random" else 0.))
                    for key in ["CT","volume","random"]:
                        row["texture_"+key+"_overlap"]=len(set(patients[chosen["texture"]])&set(patients[chosen[key]]))
                    rows.append(row)
                    if abs(cutoff-MAIN)<1e-12:
                        for k in pool:
                            banks.append(dict(rule=rule,heldout_fold=f,query_nodule_id=ids[q],
                                candidate_nodule_id=ids[k],candidate_patient_id=patients[k],candidate_fold=fold[k],
                                query_volume=v[q],candidate_volume=v[k],volume_ratio=ratio[k],
                                texture_cosine=float(sim[j,k]),CT_cosine=float(ct[j,k]),abs_log_gap=float(dist[k]),
                                random_representative=bool(k in reps)))
        print(f"[2/5] 第 {f}/5 折：冻结 CT 概率复核最大尾差 {error:.3g}，"
              f"累计 {len(counts)} 条候选范围核对",flush=True)
    return tuple(pd.DataFrame(t) for t in (counts,rows,links,banks,audits))

def coverage(d,candidates):
    rows=[]
    for limit in RATIOS:
        block=candidates[candidates.ratio_limit.astype(float)==limit]
        for f in [0]+FOLDS:
            sub=block if f==0 else block[block.heldout_fold==f]
            valid=sub[sub.eligible==1]
            miss=sub[sub.eligible==0]
            rows.append(dict(ratio_limit=limit,fold=f,patients=sub.patient_id.nunique(),nodules=len(sub),
                             eligible_patients=valid.patient_id.nunique(),eligible_nodules=len(valid),
                             ineligible_nodules=len(miss),patients_any_missing=miss.patient_id.nunique(),
                             patients_no_eligible=sub.patient_id.nunique()-valid.patient_id.nunique(),
                             fraction=len(valid)/len(sub),B=int(valid.label.eq(0).sum()),M=int(valid.label.eq(1).sum()),
                             eligible_M_patients=valid.patient_id[valid.label==1].nunique(),
                             eligible_B_patients=valid.patient_id[valid.label==0].nunique(),
                             full_cohort_median_candidates=sub.eligible_patients.median(),
                             min_candidates=sub.eligible_patients.min(),max_candidates=sub.eligible_patients.max(),
                             under_10=int(valid.eligible_patients.lt(10).sum()),exactly_5=int(valid.eligible_patients.eq(5).sum()),
                             excluded_median_volume=miss.volume_mm3.median() if len(miss) else np.nan,
                             included_median_volume=valid.volume_mm3.median() if len(valid) else np.nan))
    return pd.DataFrame(rows)


def expected_counts(g):
    pmf=g[[f"random_p{k}" for k in range(K+1)]].to_numpy(dtype=float)
    check(np.allclose(pmf.sum(axis=1),1) and np.allclose(pmf @ (np.arange(K+1)/K),g.random_expected),
          "超几何票数分布错误")
    return pmf


def build_pairs(part):
    y=part.label.to_numpy()
    f=part.heldout_fold.to_numpy()
    i,j=np.where((y[:,None]==1)&(y[None,:]==0)&(f[:,None]==f[None,:]))
    c=expected_counts(part)
    win=np.greater.outer(np.arange(K+1),np.arange(K+1)).astype(float)+.5*np.eye(K+1)
    credit=np.empty((len(i),len(METHODS)))
    loss=np.empty((len(y),len(METHODS)))
    recall=np.empty_like(loss)
    for k,m in enumerate(METHODS):
        if m=="random_expected":
            # 先对单次随机检索的排序得分取期望，不能把平均票数当成一次分类再计算 AUC。
            credit[:,k]=((c[i]@win)*c[j]).sum(axis=1)
            loss[:,k]=(c*(np.arange(K+1)/K-y[:,None])**2).sum(axis=1)
            recall[:,k]=c[:,K//2+1:].sum(axis=1)
        else:
            p=part[m].to_numpy(float)
            credit[:,k]=(p[i]>p[j]).astype(float)+.5*(p[i]==p[j])
            loss[:,k]=(p-y)**2
            recall[:,k]=p>=.5
    same=part.patient_id.to_numpy()[i]==part.patient_id.to_numpy()[j]
    check(np.isfinite(credit).all() and np.isfinite(loss).all(),"配对评分异常")
    return y,f,i,j,credit,loss,recall,same


def draws(d):
    # 同一位患者所有查询共享重复次数，所有方法、体积范围共用相同抽样。
    rng=np.random.default_rng(SEED)
    patients,idx=np.unique(d.patient_id.to_numpy(),return_inverse=True)
    pf=d.groupby("patient_id").heldout_fold.first().reindex(patients).to_numpy()
    count=np.zeros((BOOT,len(patients)),dtype=np.int32)
    for f in FOLDS:
        mask=pf==f
        n=int(mask.sum())
        count[:,mask]=rng.multinomial(n,np.full(n,1/n),size=BOOT)
    check((count.sum(axis=1)==len(patients)).all(),"患者抽样次数不守恒")
    return count[:,idx]


def weighted(w,z):
    den=w.sum(axis=1,keepdims=True)
    num=np.einsum("bi,ij->bj",w,z,optimize=False)
    return np.divide(num,den,out=np.full_like(num,np.nan),where=den>0)


def interval(x):
    valid=x[np.isfinite(x)]
    return np.percentile(valid,[2.5,97.5]) if len(valid)>=.95*BOOT else (np.nan,np.nan)


def metrics(s,parts,w,bt,summary,paired,folds,diagnostic):
    y,f,i,j,credit,loss,recall,same=build_pairs(parts)
    check(len(i)>0 and set(y)=={0,1},f"没有有效的高低评分配对 {s}")
    rows=[]
    for k in [0]+FOLDS:
        use=np.ones(len(y),bool) if not k else f==k
        m=use[i]
        h=parts.iloc[np.flatnonzero(use)]
        pairs=int(m.sum())
        if not len(h):
            continue
        for t,method in enumerate(METHODS):
            p=recall[use,t]
            labels=y[use]
            tp=float(p @ labels)
            tn=float((1-p) @ (1-labels))
            pos=int(labels.sum())
            neg=len(labels)-pos
            def rate(v,den):
                return v/den if den else np.nan
            value=credit[m,t].mean() if pairs else np.nan
            row=dict(**s,fold=k,method=method,patients=h.patient_id.nunique(),nodules=len(h),M=pos,B=neg,
                     pairs=pairs,auc=value,brier=loss[use,t].mean(),accuracy=(tp+tn)/len(h),
                     recall_M=rate(tp,pos),recall_B=rate(tn,neg),precision_M=rate(tp,tp+neg-tn),
                     precision_B=rate(tn,tn+pos-tp),F1_M=rate(2*tp,tp+len(h)-tn),
                     F1_B=rate(2*tn,tn+len(h)-tp),TN=tn,FP=neg-tn,FN=pos-tp,TP=tp)
            if method!="random_expected":
                row["pooled_auc"]=roc_auc_score(labels,h[method]) if pos*neg else np.nan
                if k and pairs:
                    check(abs(row["pooled_auc"]-value)<1e-12,"单折排序回算失败")
            if k:
                folds.append(row)
            else:
                rows.append(row)
    weights=w[:,parts.index.to_numpy()]
    auc=np.empty((BOOT,len(METHODS)))
    diff_ids=np.flatnonzero(~same)
    for start in range(0,BOOT,50):
        stop=min(BOOT,start+50)
        wt=weights[start:stop]
        weight=(wt[:,i]*wt[:,j]).astype(float)
        auc[start:stop]=weighted(weight,credit)
    brier=weighted(weights.astype(float),loss)
    for idx,method in enumerate(METHODS):
        rows[idx]["auc_low"],rows[idx]["auc_high"]=interval(auc[:,idx])
        rows[idx]["brier_low"],rows[idx]["brier_high"]=interval(brier[:,idx])
    summary.extend(rows)
    g=pd.DataFrame(rows).set_index("method")
    block=pd.DataFrame([row for row in folds if all(row[k]==val for k,val in s.items())])
    for key,mat in [("auc",auc),("brier",brier)]:
        sign=1 if key=="auc" else -1
        for first,ref in CONTRASTS:
            a,b=METHODS.index(first),METHODS.index(ref)
            change=sign*(mat[:,a]-mat[:,b])
            lo,hi=interval(change)
            delta=sign*(g.loc[first,key]-g.loc[ref,key])
            tab=block.pivot(index="fold",columns="method",values=key)
            obs=sign*(tab[first]-tab[ref]).dropna()
            size=block[block.method==first].set_index("fold")["pairs" if key=="auc" else "nodules"].reindex(obs.index)
            check(abs(delta-np.average(obs,weights=size))<1e-11,"逐折分数权重复算错误")
            omit=[]
            for fold in obs.index:
                others=obs.index!=fold
                if others.any():
                    omit.append(np.average(obs[others],weights=size[others]))
            row=dict(**s,metric=key,method=first,reference=ref,nodules=len(parts),patients=parts.patient_id.nunique(),
                     pairs=len(i),method_score=g.loc[first,key],reference_score=g.loc[ref,key],improvement=delta,
                     ci_low=lo,ci_high=hi,positive_folds=int((obs>1e-12).sum()),folds_present=len(obs),
                     omit_min=min(omit) if omit else np.nan,omit_max=max(omit) if omit else np.nan,
                     valid_boot=int(np.isfinite(change).sum()))
            if key=="auc":
                row["no_same_patient_delta"]=float((credit[diff_ids,a]-credit[diff_ids,b]).mean()) if len(diff_ids) else np.nan
                row["same_patient_pairs"]=int(same.sum())
                row["better"]=int((credit[:,a]>credit[:,b]+1e-12).sum())
                row["worse"]=int((credit[:,a]<credit[:,b]-1e-12).sum())
            paired.append(row)
            bt[keyname(s,key,first,ref)]=change
    for m in KEYS:
        diagnostic.append(dict(**s,method=m,queries=len(parts),patients=parts.patient_id.nunique(),
                                median_neighbor_size_ratio=parts[m+"_median_ratio"].median(),
                                mean_neighbor_median_ratio=parts[m+"_median_ratio"].mean(),
                                exact_size_fraction=parts[m+"_exact"].sum()/(K*len(parts)),
                                unanimous_fraction=parts[m].isin([0,1]).mean(),
                                mean_shared_patients_with_texture=K if m=="texture" else parts["texture_"+m+"_overlap"].mean()))


def keyname(s,metric,name,ref):
    return "__".join([s["rule"],s["scope"],format(s["ratio_limit"],".2f"),metric,name,ref])


def analyze(d,candidates,rows):
    # 体积范围不满足 5 个不同参考患者时，该查询在该范围的全部方法均排除。
    # 另外固定 1.10 范围也能检索到的队列，区分范围变化与查询人群变化。
    weights=draws(d)
    common=set(candidates.loc[candidates.eligible.eq(1)&candidates.ratio_limit.astype(float).eq(RATIOS[0]),"nodule_id"])
    plans=[]
    for rule in RULES:
        for ratio in RATIOS:
            sub=rows[(rows.rule==rule)&(rows.ratio_limit.astype(float)==ratio)].set_index("nodule_id")
            target=d[d.nodule_id.isin(sub.index)]
            check(sub.index.is_unique and set(target.nodule_id)==set(sub.index),"无唯一查询分数")
            sub=sub.loc[target.nodule_id].reset_index()
            sub.index=target.index
            plans.append((dict(rule=rule,scope="eligible",ratio_limit=ratio),sub))
            if rule==RULES[0]:
                plans.append((dict(rule=rule,scope="common_1.10",ratio_limit=ratio),sub[sub.nodule_id.isin(common)]))
    boot={"draw":np.arange(1,BOOT+1)}
    summary,paired,folds,diag=[],[],[],[]
    t0=time.monotonic()
    for k,(s,g) in enumerate(plans,1):
        # 极窄范围若一个有效配对也没有，保留覆盖率并明确跳过，不填入零得分。
        if g.groupby("heldout_fold").label.nunique().eq(2).any():
            metrics(s,g,weights,boot,summary,paired,folds,diag)
        else:
            print(f"[3/5] {s} 没有高低可疑同折配对，保留覆盖表",flush=True)
        took=time.monotonic()-t0
        print(f"[3/5] {k}/{len(plans)} {s['rule']} {s['scope']} 体积比 ≤{s['ratio_limit']}，"
              f"{len(g)} 个结节，抽样阶段预计还需 {took*(len(plans)-k)/k:.1f} 秒",flush=True)
    results=pd.DataFrame(paired)
    main=results[(results.rule==RULES[0])&(results.scope=="eligible")&(results.ratio_limit==MAIN)]
    select=[]
    for tag,a,b,k in [("primary","texture","volume","auc"),("CT_control","texture","CT","auc"),
                     ("random_exact","texture","random_expected","auc"),("random_seed","texture","random","auc"),
                     ("probability","texture","volume","brier"),("simple_volume","texture","volume_lr","auc"),
                     ("simple_texture","texture","texture_lr","auc"),("TGRA_extra",TARGET,"texture","auc"),
                     ("TGRA_vs_texture_lr",TARGET,"texture_lr","auc")]:
        row=main[(main.method==a)&(main.reference==b)&(main.metric==k)]
        check(len(row)==1 and row.iloc[0].valid_boot>=.95*BOOT,f"主实验缺失或有效抽样不足 {tag}")
        select.append(dict(test=tag,**row.iloc[0].to_dict()))
    return dict(primary=pd.DataFrame(select),comparisons=results,method_scores=pd.DataFrame(summary),
                folds=pd.DataFrame(folds),bootstrap=pd.DataFrame(boot),diagnostics=pd.DataFrame(diag))


def draw(dest,tables):
    fig,ax=plt.subplots(1,2,figsize=(11.5,4.7))
    cov=tables["coverage"]
    cov=cov[cov.fold==0].sort_values("ratio_limit")
    ax[0].bar(np.arange(len(cov)),cov.fraction*100,color="#2B797D",width=.62)
    for k,r in enumerate(cov.itertuples()):
        ax[0].text(k,r.fraction*100+1,f"{r.eligible_nodules}/{r.nodules}",ha="center",fontsize=9)
    ax[0].set_xticks(range(len(cov)),[f"{t:.2f}" for t in cov.ratio_limit])
    ax[0].set(title="Queries with five distinct neighbors",xlabel="Maximum volume ratio",ylabel="Coverage (%)",ylim=(0,112))
    table=tables["primary"].set_index("test")
    for j,key in enumerate(["primary","CT_control","random_exact","simple_volume","simple_texture"]):
        r=table.loc[key]
        ax[1].plot([r.ci_low,r.ci_high],[j,j],lw=2,color="#2B797D")
        ax[1].scatter(r.improvement,j,s=36,zorder=3,color="#B44F29")
    ax[1].set_yticks(range(5),["Volume KNN","CT KNN","Random KNN (expected)","Volume LR","Texture LR"])
    ax[1].set_ylim(4.5,-.5)
    ax[1].axvline(0,color="grey",ls="--")
    ax[1].set(title=f"Matched bank (ratio <= {MAIN})",xlabel="Same-fold AUC: texture KNN minus comparator")
    fig.tight_layout()
    img=dest/"matched_retrieval.png"
    fig.savefig(img,dpi=180,bbox_inches="tight")
    plt.close(fig)
    check(plt.imread(img).std()>.001,"图像回读失败")


def verify(dest,tables,d):
    def back(name):
        return pd.read_csv(dest/(name+".csv"),encoding="utf-8-sig",
                           dtype={"patient_id":str,"nodule_id":str,"neighbor_patient_id":str,
                                  "neighbor_nodule_id":str,"query_nodule_id":str,"query_patient_id":str,
                                  "candidate_nodule_id":str,"candidate_patient_id":str})
    for key,table in tables.items():
        table=table.reset_index(drop=True)
        if "ratio_limit" in table:
            table["ratio_limit"]=table.ratio_limit.astype(float)
        table.to_csv(dest/(key+".csv"),index=False,encoding="utf-8-sig")
        pd.testing.assert_frame_equal(table,back(key),check_dtype=False,rtol=1e-10,atol=1e-12)
    nbr=back("neighbors")
    scores=back("predictions")
    bank=back("candidate_bank_125")
    cover=back("candidates")
    bt=back("bootstrap")
    ref=d.set_index("nodule_id")
    check(len(cover)==len(d)*len(RATIOS) and not cover.duplicated(["nodule_id","ratio_limit"]).any()
          and len(nbr)==len(scores)*K*len(KEYS) and bt.draw.is_unique and len(bt)==BOOT
          and not scores.duplicated(["nodule_id","ratio_limit","rule"]).any(),"输出覆盖异常")
    q,n=nbr.query_nodule_id,nbr.neighbor_nodule_id
    check(n.map(ref.heldout_fold).ne(q.map(ref.heldout_fold)).all()
          and n.map(ref.patient_id).eq(nbr.neighbor_patient_id).all()
          and q.map(ref.patient_id).eq(nbr.query_patient_id).all()
          and n.map(ref.label).eq(nbr.neighbor_label).all()
          and n.map(ref.volume_mm3).eq(nbr.neighbor_volume_mm3).all()
          and q.map(ref.volume_mm3).eq(nbr.query_volume_mm3).all()
          and (nbr.volume_ratio<=nbr.ratio_limit+1e-10).all() and nbr.weight.eq(1/K).all(),
          "输出近邻检验失败")
    vk=["rule","ratio_limit","query_nodule_id"]
    for key in KEYS:
        g=nbr[nbr.method==key].groupby(vk)
        pred=scores.rename(columns={"nodule_id":"query_nodule_id"}).set_index(vk).sort_index()
        check(g.neighbor_patient_id.nunique().eq(K).all() and pred.index.equals(g.size().index)
              and np.allclose(g.neighbor_label.mean(),pred[key],rtol=0,atol=1e-12),f"{key} 票数回读失败")
    # 从体积表重建全部候选集合，核对主分析四个方法确实共用完全相同的候选库。
    voters=nbr[nbr.ratio_limit==MAIN]
    for qid,case in ref.iterrows():
        diff=ref.heldout_fold.ne(case.heldout_fold)
        want=ref[diff & (np.maximum(ref.volume_mm3,case.volume_mm3)*100<=125*np.minimum(ref.volume_mm3,case.volume_mm3))]
        ids=set(want.patient_id)
        use=bank[bank.query_nodule_id==qid]
        if len(ids)<K:
            check(len(use)==0 and not voters.query_nodule_id.eq(qid).any(),"候选不足仍投票")
            continue
        for rule in RULES:
            section=use[use.rule==rule]
            keys=set(section.candidate_nodule_id)
            check(set(section.candidate_patient_id)==ids
                  and (keys==set(want.index) if rule=="best_per_key" else len(section)==len(ids)),
                  "主分析候选库与独立重算不符")
            sel=voters[voters.query_nodule_id.eq(qid)&voters.rule.eq(rule)]
            check(len(sel)==K*len(KEYS) and set(sel.neighbor_nodule_id)<=keys,"某方法擅自改变候选库")
            if rule=="nearest_volume":
                gaps=np.abs(np.log(want.volume_mm3/case.volume_mm3)).groupby(want.patient_id).min()
                check(np.allclose(gaps.loc[section.candidate_patient_id],section.abs_log_gap,atol=1e-12,rtol=0),
                      "患者代表非最接近体积")
    for r in back("comparisons").itertuples():
        pre=keyname(dict(rule=r.rule,scope=r.scope,ratio_limit=r.ratio_limit),r.metric,r.method,r.reference)
        change=bt[pre]
        check(change.count()==r.valid_boot and np.allclose(interval(change),[r.ci_low,r.ci_high],
              atol=1e-10,rtol=0,equal_nan=True) and
              abs((r.method_score-r.reference_score)*(-1 if r.metric=="brier" else 1)-r.improvement)<1e-11,
              "配对区间或方向回读失败")
    first=back("primary")
    g=scores[(scores.rule==RULES[0])&(scores.ratio_limit==MAIN)]
    check(set(g.nodule_id)==set(cover.loc[(cover.ratio_limit==MAIN)&cover.eligible.eq(1),"nodule_id"]),
          "主分析覆盖不符")
    for k in KEYS:
        num=count=0
        for _,fold in g.groupby("heldout_fold"):
            n=int(fold.label.sum()*(len(fold)-fold.label.sum()))
            if n:
                num+=n*roc_auc_score(fold.label,fold[k])
                count+=n
        expect=back("method_scores")
        score=expect[(expect.rule==RULES[0])&(expect.ratio_limit==MAIN)&(expect.scope=="eligible")&(expect.method==k)]
        check(len(score)==1 and count>0 and abs(num/count-score.iloc[0]["auc"])<1e-10,"主比较 AUC 回读不一致")
    return first


def main():
    start=time.monotonic()
    dest=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True,exist_ok=False)
    report=dict(status="running",experiment="Step15-12",scope="train_oof",seed=SEED,bootstrap=BOOT,
                primary="texture minus volume KNN within original fold at maximum query/neighbor volume ratio 1.25",
                first_rule="Each eligible patient represented by nearest log-volume nodule before any ranking",
                sensitivity="best_per_key ranks all eligible nodules then retains one per patient. Random uses nearest representative.",
                size="max(query, neighbor) / min(query, neighbor); inclusive; mm3 using consensus segmentation",
                bank="all original fit patients, entire heldout fold excluded, five distinct patients, equal votes",
                ties="stable volume SHA256 ID order across methods; voting scores are integer counts / 5; equal scores earn 0.5",
                CT="Step8 CT-only inference with texture auxiliary supervision during training, frozen reference used by Step10",
                texture="56 historical features fitted on bank only. Standardization and cosine as in Step11",
                volume="negative absolute log-volume distance",
                random="fixed seed uniform draw without replacement; random_expected integrates independent random five-votes by exact hypergeometric probabilities. Score column is mean only.",
                diagnostics="TGRA and LR on same query subset are historical unrestricted references, not restricted retrievers",
                unit="nodule, same-fold pair-weighted AUC; classification threshold >= 0.5",
                analysis="conditional on available bank; no query-specific relaxation. No outcome-based cutoff selection",
                intervals="original fold stratified paired patient bootstrap, fixed OOF scores, no bank resampling/refitting, percentile 95% CIs, no adjustment",
                interpretation="Exploratory; applies to grouped train OOF, doctor suspicion labels. Not pathology or independent validation.",
                folds=FOLDS,ratios=RATIOS,main_ratio=MAIN,k=K,
                versions=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
                              matplotlib=matplotlib.__version__,pytorch=str(torch.__version__)))
    def save():
        report["elapsed_seconds"]=round(time.monotonic()-start,3)
        file=dest/"audit.json"
        file.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        check(load(file)==report,"审核报告不一致")

    print(f"输出目录 {dest}。第一次需读取 589 份 VOI，GPU 预计 1～6 分钟，CPU 约 5～40 分钟，以实际进度为准。",flush=True)
    try:
        device=torch.device(("cuda" if torch.cuda.is_available() else "cpu") if DEVICE=="auto" else DEVICE)
        torch.manual_seed(SEED)
        if device.type=="cuda":
            torch.backends.cudnn.benchmark=False
            torch.backends.cudnn.deterministic=True
            # 第 8/10 步未关闭 cuDNN 的卷积 TF32。保持线性层的矩阵乘法使用 IEEE FP32。
            torch.backends.cudnn.allow_tf32=True
            torch.backends.cuda.matmul.allow_tf32=False
        REPLAY_AUDIT.clear()
        report.update(device=str(device),revision="v2_step8_precision",ct_replay=REPLAY_AUDIT,
                      replay_atol=REPLAY_ATOL,replay_rtol=REPLAY_RTOL,
                      cudnn_version=torch.backends.cudnn.version(),
                      cudnn_tf32=bool(torch.backends.cudnn.allow_tf32) if device.type=="cuda" else None,
                      matmul_tf32=bool(torch.backends.cuda.matmul.allow_tf32) if device.type=="cuda" else None,
                      torch_tf32_env={key:os.environ.get(key) for key in ("NVIDIA_TF32_OVERRIDE","TORCH_ALLOW_TF32_CUBLAS_OVERRIDE")})
        print("[1/5] 核对 Step15-11 输入版本、Step10 CT 参考库和原五折清单，设备",device,flush=True)
        d,x,cols,train,versions,source,run,conf,ck,l1,l2=inputs()
        report["batch"]=int(conf["batch_size"])
        print(f"[1/5] Step8 历史批量 {report['batch']}，cuDNN TF32={report['cudnn_tf32']}，"
              f"矩阵乘法 TF32={report['matmul_tf32']}，概率复核 atol=rtol=1e-6",flush=True)
        report.update(source=str(source),CT_reference=str(run),feature_columns=cols,
                      input_sha256={str(k):h for k,h in versions.items()})
        print("[2/5] 读取每折留出 CT，复现历史概率和近邻，建立同一候选库",flush=True)
        candidates,rows,links,bank,checks=run_retrieval(d,x,train,run,conf,ck,l1,l2,device,start)
        check(len(REPLAY_AUDIT)==5 and all(v["allclose"] for v in REPLAY_AUDIT)
              and sum(v["heldout_nodules"] for v in REPLAY_AUDIT)==len(d),"Step8 复核覆盖不足")
        cov=coverage(d,candidates)
        selected=cov[(cov.ratio_limit==MAIN)&(cov.fold==0)].iloc[0]
        print("[3/5] 主分析覆盖：")
        print(selected.to_string())
        print("[3/5] 按原折逐位抽样，比较同折排序与投票误差",flush=True)
        tables=analyze(d,candidates,rows)
        tables.update(coverage=cov,candidates=candidates,insufficient=candidates[candidates.eligible==0],
                      predictions=rows,neighbors=links,candidate_bank_125=bank,fold_audit=checks)
        print("[4/5] 主分析、范围敏感性、相同查询集对照及绘图",flush=True)
        draw(dest,tables)
        print("[5/5] 逐表回读并独立复核候选库、等票、患者隔离、统计区间和历史文件",flush=True)
        primary=verify(dest,tables,d)
        check(all(sha(path)==old for path,old in versions.items()),"运行中源文件发生变化")
        report.update(status="passed",nodules=len(d),patients=d.patient_id.nunique(),patient_overlap=0,
                      rows={k:len(t) for k,t in tables.items()},primary_result=primary.iloc[0].to_dict(),
                      coverage={k:(None if pd.isna(val) else val) for k,val in selected.to_dict().items()})
        save()
        print("\n主范围 = 1.25。improvement 为正表示前者优于对照。")
        print(primary[["test","method","reference","method_score","reference_score","improvement","ci_low","ci_high",
                       "positive_folds","folds_present"]].round(6).to_string(index=False))
        print(f"审核通过，总耗时 {time.monotonic()-start:.1f} 秒，结果目录 {dest}")
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        save()
        print(f"审核失败，详见 {dest/'audit.json'}")
        raise


if __name__=="__main__":
    main()
