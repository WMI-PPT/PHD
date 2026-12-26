r"""Step15-11 控制结节大小后纹理是否仍有价值？独立运行。
依赖 numpy、pandas、scikit-learn、matplotlib。读取经过审核的训练集历史文件。
只分析原五折训练集折外数据。M=1 为高可疑评分，B=0 为低可疑评分。
A 体积 / 纹理 / 体积+纹理逻辑回归；B 同库检索；C 限定体积比的同折配对。
不读取验证或测试预测，不修改历史文件。结果写入 H 盘独立时间戳目录。
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import sklearn
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.metrics import roc_auc_score
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(r"H:\LIDC-IDRI-H1")
RUN10 = None  # 如果有多次审核通过的 Step15-10，在这里填 Path(r"H:\...\运行时间戳")
OUTPUT = ROOT / "step15" / "11_size_control"
SEED = 42
BOOT = 2000
K = 5
TEMP = 0.2
FOLDS = [1, 2, 3, 4, 5]
RATIOS = [1.10, 1.25, 1.50, 2.00]
TARGET = "TGRA"
METHODS = ["volume_lr", "texture_lr", "volume_texture_lr", "volume_vote", "texture_vote",
           "volume_equal", "texture_equal", TARGET]
# 正向改善：AUC 前者减后者，Brier 后者减前者。
TESTS = [("texture_vote", "volume_vote"), ("texture_equal", "volume_equal"),
         ("texture_lr", "volume_lr"), ("volume_texture_lr", "volume_lr"),
         ("volume_texture_lr", "texture_lr"), (TARGET, "volume_lr"),
         (TARGET, "volume_vote"), (TARGET, "texture_vote"), (TARGET, "texture_lr"),
         ("texture_vote", "texture_lr"), ("volume_vote", "volume_lr")]
KEYS = ["patient_id", "heldout_fold", "label"]
EPS = 1e-6


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def csv(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def indexed(path):
    df = csv(path).set_index("nodule_id")
    check(df.index.is_unique and df.index.to_series().ne("").all(), f"结节 ID 重复或缺失 {path}")
    return df


def same(d, other, title):
    check(set(d.index)==set(other.index),f"{title} 结节 ID 集合不一致")
    other = other.loc[d.index]
    for k in KEYS:
        check(other[k].eq(d[k]).all(),f"{title} 的 {k} 与历史记录不符")
    return other


def passed(a):
    return (a.get("status")=="passed" and a.get("scope")=="train_oof"
            and a.get("experiment")=="Step15-10" and a.get("nodules")==589
            and a.get("patients")==370)


def inputs():
    source = RUN10
    if not source:
        ok = [p.parent for p in (ROOT/"step15"/"10_fold3_audit").glob("*/audit.json") if passed(load(p))]
        check(len(ok)==1,f"请在顶部明确指定 RUN10，候选目录 {ok}")
        source = ok[0]
    source=Path(source)
    a=load(source/"audit.json")
    check(passed(a),"Step15-10 审核状态、数据范围或样本数异常")
    v={Path(path):h for path,h in a["input_sha256"].items()}
    for path,old in v.items():
        check(sha(path)==old,f"上游文件在 Step15-10 后改变 {path}")
    for name in ("audit.json","nodules.csv"):
        v[source/name]=sha(source/name)

    def locate(name,step=None):
        opts=[p for p in v if p.name==name and
              (step is None or any(s.startswith(f"step{step}_") for s in p.parts))]
        check(len(opts)==1,f"无法唯一定位 {name}，步骤 {step} 候选 {opts}")
        return opts[0]

    base=load(locate("cases.csv").parent/"audit.json")
    check(base["status"]=="passed" and base["temperature"]==TEMP,"Step15-1 审核或温度不符")
    paths={k:Path(base["inputs"][k]) for k in ["train","links","oof","folds"]}
    for k,path in paths.items():
        check(v.get(path)==base["sha256"][k],f"历史输入版本不一致 {k}")
    # 保留 Step3 清单的原始行序，用于核对历史纹理检索的稳定排序。
    train=indexed(paths["train"])
    d=indexed(source/"nodules.csv")
    check(set(d.index)==set(train.index) and train.split.eq("train").all(),"训练清单或范围不符")
    d=d.loc[train.index]
    check(len(d)==589 and d.patient_id.nunique()==370 and d.patient_id.ne("").all()
          and set(d.heldout_fold)==set(FOLDS) and set(d.label)=={0,1} and d.label.sum()==285
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and d.groupby("heldout_fold").label.nunique().eq(2).all() and train.label.eq(d.label).all()
          and train.patient_id.eq(d.patient_id).all() and train.resampled_mask_voxels.eq(d.volume_mm3).all()
          and d.volume_mm3.between(1,64**3).all() and (d.volume_mm3%1==0).all(),
          "原分折、患者、标签或重采样体积异常")
    cfg=load(locate("cv_summary.json",6))
    check(cfg["output_audit"]=="passed" and cfg["config"]["folds"]==5
          and cfg["config"]["solver"]=="lbfgs" and cfg["config"]["C"]==1.
          and cfg["config"]["max_iter"]==2000 and cfg["config"].get("class_weight") is None,
          "Step6 参数或审核状态不符")
    info=cfg["input"]
    feat_path=Path(info["texture_csv"])
    check(v[paths["train"]]==info["train_csv_sha256"] and sha(feat_path)==info["texture_csv_sha256"],
          "Step6 训练清单或纹理矩阵版本不符")
    v[feat_path]=info["texture_csv_sha256"]
    feat=indexed(feat_path).loc[d.index]
    cols=[key for key in feat if key.startswith("original_")]
    check(len(cols)==56 and len(set(cols))==56
          and [sum(k.startswith("original_"+tag+"_") for k in cols) for tag in ("glcm","glrlm","glszm")]==[24,16,16]
          and feat.split.eq("train").all() and feat.patient_id.eq(d.patient_id).all()
          and feat.label.eq(d.label).all(),"原始纹理列或元数据不符")
    config_path=feat_path.parent/"radiomics_config.json"
    if config_path.is_file():
        conf=load(config_path)
        check(conf["feature_columns"]==cols and conf["input_csv_sha256"]["train.csv"]==v[paths["train"]],
              "Step4 纹理版本异常")
        v[config_path]=sha(config_path)
    x=feat[cols].to_numpy(dtype=np.float64)
    check(np.isfinite(x).all(),"纹理特征缺失")
    six=same(d,indexed(locate("oof_predictions.csv",6)),"Step6")
    eleven=same(d,indexed(paths["oof"]),"Step11")
    for fp in [locate("patient_folds.csv",6),paths["folds"]]:
        folds=csv(fp).set_index("patient_id")
        check(folds.index.is_unique and set(d.patient_id)==set(folds.index)
              and d.patient_id.map(folds.heldout_fold).eq(d.heldout_fold).all(),"患者分折发生变化")
    check(np.allclose(d.texture_raw,six.probability_M,rtol=0,atol=1e-12)
          and np.allclose(d[TARGET],eleven.probability_M,rtol=0,atol=1e-12)
          and np.allclose(d.vote,eleven.retrieval_vote_probability_M.clip(0,1),rtol=0,atol=1e-12),
          "历史模型分数不一致")
    links=csv(paths["links"])
    q,n=links.query_nodule_id,links.neighbor_nodule_id
    check(len(links)==len(d)*K and set(q)==set(d.index) and n.isin(d.index).all()
          and q.map(d.patient_id).eq(links.query_patient_id).all()
          and n.map(d.patient_id).eq(links.neighbor_patient_id).all()
          and n.map(d.label).eq(links.neighbor_label).all()
          and q.map(d.heldout_fold).eq(links.heldout_fold).all()
          and n.map(d.heldout_fold).ne(links.heldout_fold).all()
          and links.groupby(q).neighbor_patient_id.nunique().eq(K).all()
          and links["rank"].isin(range(1,K+1)).all()
          and not links.duplicated(["query_nodule_id","rank"]).any(),"历史近邻存在越折、身份、标签或票数异常")
    links=links.sort_values(["query_nodule_id","rank"]).reset_index(drop=True)
    links["neighbor_index"]=d.index.get_indexer(links.neighbor_nodule_id)
    subset=d.reset_index()[["nodule_id","patient_id","label","heldout_fold","volume_mm3","texture_raw","vote",TARGET]].copy()
    print(f"[1/5] 370 位患者，589 个结节，{len(cols)} 项纹理，{len(links)} 条历史近邻已核对",flush=True)
    return subset,x,links,source,v,cols


def make_model(x,y,fit_idx,test_idx):
    pipeline=make_pipeline(VarianceThreshold(0.),StandardScaler(),
                           LogisticRegression(C=1.,solver="lbfgs",max_iter=2000,random_state=SEED))
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        pipeline.fit(x[fit_idx],y[fit_idx])
    prob=pipeline.predict_proba(x[test_idx])[:,1]
    sel,scaler,lr=pipeline.steps[0][1],pipeline.steps[1][1],pipeline.steps[2][1]
    check(scaler.n_samples_seen_==len(fit_idx) and np.array_equal(lr.classes_,[0,1]),"标准化样本或类别异常")
    return prob,sel.get_support(indices=True),scaler,lr


def nearest(sim,bank,patients):
    # 候选已排除整个原始留出折，每名患者只保留最高分结节。
    order=np.argsort(-sim,axis=1,kind="stable")
    chosen=[]
    for row in order:
        seen=set()
        found=[]
        for k in bank[row]:
            if patients[k] in seen:
                continue
            seen.add(patients[k])
            found.append(k)
            if len(found)==K:
                break
        check(len(found)==K,"可用近邻患者不足")
        chosen.append(found)
    return np.array(chosen,dtype=int)


def softmax(sim):
    z=(sim-sim.max(axis=1,keepdims=True))/TEMP
    w=np.exp(z)
    return w/w.sum(axis=1,keepdims=True)


def canonical(p,n):
    # 保留原始投票另作复核；数学上全票的分数严格为 0 或 1。
    return np.where(n==0,0.,np.where(n==K,1.,p))


def run_models(d,x,links):
    logv=np.log(d.volume_mm3.to_numpy(float))[:,None]
    y=d.label.to_numpy(dtype=int)
    patients=d.patient_id.to_numpy()
    fold=d.heldout_fold.to_numpy()
    ids=d.nodule_id.to_numpy()
    v=d.volume_mm3.to_numpy()
    # 同体积时使用不含标签、与查询无关的固定结节 ID 哈希打破顺序，避免清单排序影响。
    order_ids=np.array([hashlib.sha256(("volume|"+str(z)).encode()).hexdigest() for z in ids])
    d=d.copy()
    d["log_volume"]=logv[:,0]
    for k in METHODS[:-1]:
        d[k]=np.nan
    records,checks,queries=[],[],[]
    baseline=d.texture_raw.to_numpy()
    for f in FOLDS:
        bank,hold=np.flatnonzero(fold!=f),np.flatnonzero(fold==f)
        check(set(patients[bank]).isdisjoint(patients[hold]) and len(np.unique(y[bank]))==2,
              f"折 {f} 拟合患者越界或类别缺失")
        # A：预先固定 C=1，训练折内删除常量列、标准化，复算第 6 步全部 56 个纹理特征。
        vprob,_,sc,model=make_model(logv,y,bank,hold)
        tprob,kept,scaler,_=make_model(x,y,bank,hold)
        both,*_=make_model(np.column_stack([logv,x]),y,bank,hold)
        diff=float(np.abs(tprob-baseline[hold]).max())
        check(diff<=1e-5,f"第 {f} 折纯纹理复算偏差 {diff:.8g}，请核查环境和原始特征次序")
        d.loc[hold,"volume_lr"]=vprob
        d.loc[hold,"texture_lr"]=baseline[hold]
        d.loc[hold,"volume_texture_lr"]=both
        # B：纹理复用原始 Step11 的近邻和权重，同时核对标准化余弦相似度和 top K。
        z=scaler.transform(x[:,kept]).astype(np.float32)
        z=z/np.maximum(np.linalg.norm(z,axis=1,keepdims=True),1e-12)
        sim=np.clip(z@z[bank].T,-1.,1.)
        nearest_fresh=nearest(sim[hold],bank,patients)
        cols=links[links.heldout_fold==f]
        lookup=lambda key:cols.pivot(index="query_nodule_id",columns="rank",values=key).loc[ids[hold],list(range(1,K+1))].to_numpy()
        chosen=lookup("neighbor_index").astype(int)
        score=lookup("key_cosine_similarity").astype(float)
        weights=lookup("similarity_weight").astype(float)
        # 允许底层矩阵乘法导致等分边界的近邻 ID 不同，但不能有更优候选被漏掉。
        actual=(z[hold,None,:]*z[chosen]).sum(axis=2)
        top=(z[hold,None,:]*z[nearest_fresh]).sum(axis=2)
        check(np.allclose(actual,score,rtol=0,atol=3e-6)
              and np.allclose(top,score,rtol=0,atol=3e-6)
              and np.allclose(softmax(score),weights,atol=1e-6,rtol=0),"复核历史纹理检索失败")
        for r,q in enumerate(hold):
            remaining=np.ones(len(bank),bool)
            for k,selected in enumerate(chosen[r]):
                check(patients[selected] not in patients[chosen[r,:k]]
                      and score[r,k]>=sim[q,remaining].max()-3e-6,"纹理近邻排名与候选库不符")
                remaining &= patients[bank]!=patients[selected]
        n_texture=y[chosen].sum(axis=1)
        raw_vote=(weights*y[chosen]).sum(axis=1)
        check(np.allclose(raw_vote,d.vote.iloc[hold],rtol=0,atol=1e-6)
              and np.array_equal(raw_vote>=.5,d.vote.iloc[hold].to_numpy()>=.5),"纹理投票复算不一致")
        d.loc[hold,"texture_vote"]=canonical(d.vote.iloc[hold].to_numpy(),n_texture)
        d.loc[hold,"texture_equal"]=n_texture/K
        # 单维体积直接做余弦会退化。按 |标准化 logV 差| 由小到大排序。
        # exp(-|差|) 为体积相似度；同样 K=5、不同近邻患者、softmax 温度 0.2。
        # 等权对照隔离相似度量纲和权重锐度差异。检索过程不接触查询标签。
        vb=bank[np.argsort(order_ids[bank],kind="stable")]
        dist=np.abs(logv[hold]-logv[vb].T)/sc.scale_[0]
        size_ids=nearest(-dist,vb,patients)
        dist5=np.abs(logv[hold]-logv[size_ids,0])/sc.scale_[0]
        size_sim=np.exp(-dist5)
        size_w=softmax(size_sim)
        size_n=y[size_ids].sum(axis=1)
        d.loc[hold,"volume_vote"]=canonical((size_w*y[size_ids]).sum(axis=1),size_n)
        d.loc[hold,"volume_equal"]=size_n/K
        boundary_ties=0
        for r,q in enumerate(hold):
            remain=np.ones(len(vb),bool)
            for j,k in enumerate(size_ids[r]):
                check(abs(dist[r,remain].min()-dist5[r,j])<1e-12,"体积近邻非最近")
                remain&=patients[vb]!=patients[k]
            tie=bool(abs(dist[r,remain].min()-dist5[r,-1])<1e-12)
            boundary_ties+=int(tie)
            sets=[set(b[r]) for b in (chosen,size_ids)]
            groups=[set(patients[b[r]]) for b in (chosen,size_ids)]
            qr=dict(heldout_fold=f,patient_id=patients[q],nodule_id=ids[q],volume_mm3=v[q],
                    overlap_nodules=len(sets[0]&sets[1]),overlap_patients=len(groups[0]&groups[1]),
                    volume_rank5_tie=tie)
            for key,idx,scores,prior in [("texture",chosen[r],score[r],weights[r]),
                                         ("volume",size_ids[r],size_sim[r],size_w[r])]:
                check(len(set(patients[idx]))==K and (fold[idx]!=f).all() and patients[q] not in patients[idx],
                      f"查询泄漏 {ids[q]}")
                ratios=np.maximum(v[idx],v[q])/np.minimum(v[idx],v[q])
                qr[key+"_median_ratio"]=float(np.median(ratios))
                qr[key+"_high_votes"]=int(y[idx].sum())
                qr[key+"_effective_k"]=float(1/(prior**2).sum())
                for rank,k in enumerate(idx):
                    records.append(dict(key=key,heldout_fold=f,query_nodule_id=ids[q],query_patient_id=patients[q],
                                        query_volume_mm3=v[q],rank=rank+1,neighbor_nodule_id=ids[k],
                                        neighbor_patient_id=patients[k],neighbor_fold=fold[k],neighbor_label=y[k],
                                        neighbor_volume_mm3=v[k],volume_ratio=ratios[rank],
                                        similarity=scores[rank],weight=prior[rank]))
            queries.append(qr)
        checks.append(dict(fold=f,bank_patients=len(set(patients[bank])),bank_nodules=len(bank),
                           query_patients=len(set(patients[hold])),query_nodules=len(hold),same_patient=0,
                           heldout_bank=0,training_log_volume_mean=sc.mean_[0],training_log_volume_sd=sc.scale_[0],
                           volume_lr_coef=model.coef_[0,0],volume_lr_intercept=model.intercept_[0],
                           kept_texture=len(kept),texture_max_error=diff,
                           texture_rank_id_changes=int((nearest_fresh!=chosen).sum()),
                           volume_rank5_tie_queries=boundary_ties))
        print(f"[2/5] {f}/5 折，参考 {len(bank)} 个结节，留出 {len(hold)} 个，纹理模型最大复算误差 {diff:.3g}",flush=True)
    check(all(d[m].between(0,1).all() for m in METHODS),"结果概率无效")
    return d,pd.DataFrame(records),pd.DataFrame(queries),pd.DataFrame(checks)

def pairs(d):
    m,b=[],[]
    for f in FOLDS:
        keep=d.heldout_fold.eq(f)
        i,j=[np.flatnonzero(keep & d.label.eq(label)) for label in [1,0]]
        m.extend(np.repeat(i,len(j)))
        b.extend(np.tile(j,len(i)))
    m,b=np.asarray(m,int),np.asarray(b,int)
    v=d.volume_mm3.to_numpy(dtype=np.int64)
    fold=d.heldout_fold.to_numpy()
    patient=d.patient_id.to_numpy()
    check(len(m)==17327 and len(set(zip(m,b)))==len(m) and (fold[m]==fold[b]).all(),"同折配对计数错误")
    p=pd.DataFrame(dict(heldout_fold=fold[m],M_id=d.nodule_id.to_numpy()[m],B_id=d.nodule_id.to_numpy()[b],
                        M_volume=v[m],B_volume=v[b],same_patient=patient[m]==patient[b]))
    p["ratio"]=np.maximum(v[m],v[b])/np.minimum(v[m],v[b])
    p["M_larger"]=np.sign(v[m]-v[b])
    for key in METHODS:
        scores=d[key].to_numpy()
        p[key]=(scores[m]>scores[b]).astype(float)+.5*(scores[m]==scores[b])
    return p,m,b


def scopes(p):
    # 体积比 = 较大体积/较小体积。用整数交叉乘法保留边界，允许同一结节进入多个配对。
    large=np.maximum(p.M_volume,p.B_volume).to_numpy(np.int64)
    small=np.minimum(p.M_volume,p.B_volume).to_numpy(np.int64)
    different=~p.same_patient.to_numpy()
    groups={"all":np.ones(len(p),bool),"all_distinct":different}
    for cutoff in RATIOS:
        close=large*100<=round(100*cutoff)*small
        groups[f"ratio_{cutoff:.2f}"]=close
        if cutoff==1.25:
            groups["ratio_1.25_distinct"]=close & different
    return groups


def measurements(d,p,i,j):
    rows,blocks,cover=[],[],[]
    participants=[]
    for group,mask in scopes(p).items():
        for fold in [0]+FOLDS:
            used=mask if fold==0 else mask & p.heldout_fold.eq(fold).to_numpy()
            angles=p[used]
            mi,bi=np.unique(i[used]),np.unique(j[used])
            covered=d.iloc[np.union1d(mi,bi)]
            full=d if fold==0 else d[d.heldout_fold==fold]
            cover.append(dict(scope=group,fold=fold,pairs=int(used.sum()),nodules=len(covered),
                              patients=covered.patient_id.nunique(),M_nodules=len(mi),B_nodules=len(bi),
                              M_patients=d.patient_id.iloc[mi].nunique(),B_patients=d.patient_id.iloc[bi].nunique(),
                              total_nodules=len(full),total_patients=full.patient_id.nunique(),
                              same_patient_pairs=int(angles.same_patient.sum()),
                              M_larger=int(angles.M_larger.gt(0).sum()),M_smaller=int(angles.M_larger.lt(0).sum()),
                              equal_volume=int(angles.M_larger.eq(0).sum()),
                              median_ratio=angles.ratio.median()))
            if fold==0:
                participants.append(pd.DataFrame(dict(scope=group,nodule_id=d.nodule_id,
                   patient_id=d.patient_id,heldout_fold=d.heldout_fold,label=d.label,volume_mm3=d.volume_mm3,
                   pair_count=np.bincount(np.r_[i[used],j[used]],minlength=len(d)))))
            if not len(angles):
                continue
            for key in METHODS:
                row=dict(scope=group,fold=fold,method=key,pairs=len(angles),
                         patients=covered.patient_id.nunique(),nodules=len(covered),
                         within_auc=angles[key].mean(),wins=int((angles[key]==1).sum()),
                         ties=int((angles[key]==.5).sum()),losses=int((angles[key]==0).sum()))
                if fold==0:
                    rows.append(row)
                else:
                    blocks.append(row)
                    if group=="all":
                        check(abs(roc_auc_score(full.label,full[key])-row["within_auc"])<1e-12,
                              "AUC 独立核对失败")
    return pd.DataFrame(rows),pd.DataFrame(blocks),pd.DataFrame(cover),pd.concat(participants,ignore_index=True)


def classify(d):
    # 0.5 阈值和 Brier 仅用于全体 OOF 结节。匹配子集的条件排序不当作诊断准确率。
    rows=[]
    for f in [0]+FOLDS:
        g=d if not f else d[d.heldout_fold==f]
        y=g.label.to_numpy()
        for key in METHODS:
            z=g[key].to_numpy(dtype=float)
            pred=z>=.5
            m=int(y.sum())
            b=len(y)-m
            tp=int((pred & (y==1)).sum())
            tn=int((~pred & (y==0)).sum())
            def frac(a,den):
                return a/den if den else np.nan
            rows.append(dict(fold=f,method=key,patients=g.patient_id.nunique(),nodules=len(g),
                         pooled_auc=roc_auc_score(y,z),brier=np.mean((z-y)**2),accuracy=(tp+tn)/len(y),
                         precision_B=frac(tn,tn+m-tp),precision_M=frac(tp,tp+b-tn),
                         recall_B=tn/b,recall_M=tp/m,f1_B=2*tn/(tn+len(y)-tp),
                         f1_M=2*tp/(tp+len(y)-tn),TN=tn,FP=b-tn,FN=m-tp,TP=tp))
    out=pd.DataFrame(rows)
    out["macro_f1"]=(out.f1_B+out.f1_M)/2
    return out


def bootstrap(d,pairs_table,i,j,begin):
    # 分折按患者有放回抽样，患者的所有结节共享次数。所有方法和各体积范围共用同一轮。
    patients,ids=np.unique(d.patient_id.to_numpy(),return_inverse=True)
    pf=d.groupby("patient_id").heldout_fold.first().reindex(patients).to_numpy()
    rng=np.random.default_rng(SEED)
    visits=np.zeros((BOOT,len(patients)),np.int32)
    for k in FOLDS:
        mask=pf==k
        m=int(mask.sum())
        visits[:,mask]=rng.multinomial(m,np.full(m,1/m),size=BOOT)
    check((visits.sum(axis=1)==len(patients)).all(),"患者权重错误")
    outcomes=d.label.to_numpy()[:,None]
    err=(d[METHODS].to_numpy()-outcomes)**2
    plans=[(tag,np.flatnonzero(mask),np.ascontiguousarray(pairs_table.loc[mask,METHODS].to_numpy(float)))
           for tag,mask in scopes(pairs_table).items()]
    chunks=[]
    start=time.monotonic()
    for left in range(0,BOOT,40):
        stop=min(BOOT,left+40)
        w=visits[left:stop,ids].astype(float)
        # 将重采样的整位患者复制后配对，权重为双方患者出现次数的乘积。
        weight=w[:,i]*w[:,j]
        part=dict(draw=np.arange(left+1,stop+1))
        mse=np.einsum("bi,ik->bk",w,err)/w.sum(axis=1,keepdims=True)
        for k,m in enumerate(METHODS):
            part["brier__"+m]=mse[:,k]
        for tag,indices,values in plans:
            weights=weight[:,indices]
            den=weights.sum(axis=1)
            part[tag+"__pairs"]=den.astype(int)
            score=np.einsum("bi,ik->bk",weights,values,optimize=False)
            for k,method in enumerate(METHODS):
                part[tag+"__"+method]=np.divide(score[:,k],den,out=np.full(len(den),np.nan),where=den>0)
        chunks.append(pd.DataFrame(part))
        if left==0 or stop%200==0 or stop==BOOT:
            took=time.monotonic()-start
            print(f"[4/5] 患者配对重采样 {stop}/{BOOT}，已用 {time.monotonic()-begin:.1f} 秒，"
                  f"预计剩余 {took*(BOOT-stop)/stop:.1f} 秒",flush=True)
    draws=pd.concat(chunks,ignore_index=True)
    check(len(draws)==BOOT and draws.draw.is_unique,"重采样轮数异常")
    return draws


def interval(z):
    x=z.dropna().to_numpy()
    return tuple(np.percentile(x,[2.5,97.5])) if len(x)>=.95*BOOT else (np.nan,np.nan)


def compare(raw,folds,prob,draws):
    # 主比较 B: 全体同折纹理投票与体积投票。C 的默认最大体积比 1.25。
    raw=raw.copy()
    limits=[]
    for row in raw.itertuples():
        x=draws[row.scope+"__"+row.method]
        limits.append([x.count(),*interval(x)])
    raw[["valid_boot","low","high"]]=pd.DataFrame(limits)
    tests,each=[],[]
    def add(scope,metric,base,byfold):
        sign=-1 if metric=="brier" else 1
        prefix=("brier" if sign<0 else scope)+"__"
        cols="nodules" if sign<0 else "pairs"
        score=base.set_index("method")
        check(score.index.is_unique,"汇总方法重复")
        for a,b in TESTS:
            value=sign*(score.loc[a,metric]-score.loc[b,metric])
            paired=sign*(draws[prefix+a]-draws[prefix+b])
            lo,hi=interval(paired)
            one=byfold.pivot(index="fold",columns="method",values=metric)
            freq=byfold[byfold.method==a].set_index("fold")[cols].reindex(one.index)
            gain=sign*(one[a]-one[b])
            check(abs(value-np.average(gain,weights=freq))<1e-11,"逐折合计差值异常")
            for f in one.index:
                mask=one.index!=f
                rest=np.average(gain[mask],weights=freq[mask]) if mask.any() else np.nan
                each.append(dict(scope=scope,metric=metric,method=a,reference=b,fold=f,units=int(freq[f]),
                                 improvement=gain[f],omit_fold_gain=rest))
            tests.append(dict(scope=scope,metric=metric,method=a,reference=b,units=int(score.loc[a,cols]),
                              patients=int(score.loc[a,"patients"]),nodules=int(score.loc[a,"nodules"]),
                              method_score=score.loc[a,metric],reference_score=score.loc[b,metric],
                              improvement=value,ci_low=lo,ci_high=hi,valid_boot=paired.count(),
                              positive_folds=int((gain>1e-12).sum()),folds_present=len(one)))
    for scope,g in raw.groupby("scope",sort=False):
        add(scope,"within_auc",g,folds[folds.scope==scope])
    add("all","brier",prob[prob.fold==0],prob[prob.fold>0])
    results=pd.DataFrame(tests)
    focus=[]
    for code,scope,metric,a,b in [
        ("B_main","all","within_auc","texture_vote","volume_vote"),
        ("B_equal","all","within_auc","texture_equal","volume_equal"),
        ("B_probability","all","brier","texture_vote","volume_vote"),
        ("A_texture","all","within_auc","texture_lr","volume_lr"),
        ("A_increment","all","within_auc","volume_texture_lr","volume_lr"),
        ("C_matched","ratio_1.25_distinct","within_auc","texture_vote","volume_vote"),
        ("C_texture","ratio_1.25_distinct","within_auc","texture_lr","volume_lr"),
        ("C_TGRA","ratio_1.25_distinct","within_auc",TARGET,"volume_lr"),
        ("C_TGRA_vote","ratio_1.25_distinct","within_auc",TARGET,"texture_vote"),
        ("C_TGRA_texture","ratio_1.25_distinct","within_auc",TARGET,"texture_lr")]:
        hit=results[(results.scope==scope)&(results.metric==metric)&(results.method==a)&(results.reference==b)]
        check(len(hit)==1,f"缺少比较 {code}")
        focus.append(dict(test=code,**hit.iloc[0].to_dict()))
    return raw,results,pd.DataFrame(each),pd.DataFrame(focus)


def chart(dest,scores,comparisons):
    fig,ax=plt.subplots(1,2,figsize=(12,5))
    order=["ratio_"+f"{r:.2f}" for r in RATIOS]
    for m in ["volume_lr","texture_lr","volume_vote","texture_vote",TARGET]:
        g=scores[scores.method==m].set_index("scope").loc[order]
        ax[0].plot(range(len(g)),g.within_auc,"o-",label=m)
    ax[0].axhline(.5,ls="--",color="grey")
    ax[0].set_xticks(range(len(order)),[str(k) for k in RATIOS])
    ax[0].set_xlabel("Maximum volume ratio")
    ax[0].set_ylabel("Conditional same-fold concordance")
    ax[0].legend(fontsize=8,loc="best")
    ax[0].set_title("M-B pairs of similar size")
    part=comparisons[(comparisons.method=="texture_vote")&(comparisons.reference=="volume_vote")
                     &(comparisons.metric=="within_auc")].reset_index(drop=True)
    for i,r in enumerate(part.itertuples()):
        ax[1].plot([r.ci_low,r.ci_high],[i,i],color="#20716b",lw=2)
        ax[1].scatter(r.improvement,i,color="#AD5029",zorder=3)
    ax[1].axvline(0,color="gray",ls="--")
    ax[1].set_yticks(range(len(part)),part.scope)
    ax[1].invert_yaxis()
    ax[1].set_title("Weighted vote: texture minus size")
    ax[1].set_xlabel("Paired ranking gain with 95% intervals")
    fig.tight_layout()
    path=dest/"size_control.png"
    fig.savefig(path,dpi=180,bbox_inches="tight")
    plt.close(fig)
    check(plt.imread(path).std()>.001,"图像回读失败")

def verify(dest,tables):
    def back(name):
        return pd.read_csv(dest/(name+".csv"),encoding="utf-8-sig")
    for key,table in tables.items():
        table=table.reset_index(drop=True)
        table.to_csv(dest/(key+".csv"),encoding="utf-8-sig",index=False)
        pd.testing.assert_frame_equal(table,back(key),check_dtype=False,rtol=1e-10,atol=1e-12)
    d=back("predictions").set_index("nodule_id")
    links=back("neighbors")
    p=back("pair_details")
    bt=back("bootstrap")
    check(len(bt)==BOOT and bt.draw.is_unique and len(d)==589 and d.index.is_unique and len(links)==len(d)*10
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and len(p)==17327 and not p.duplicated(["M_id","B_id"]).any(),"回读规模或 ID 覆盖异常")
    for key in ["texture","volume"]:
        g=links[links.key==key]
        q,n=g.query_nodule_id,g.neighbor_nodule_id
        check(set(q)==set(d.index) and len(g)==len(d)*K and n.isin(d.index).all()
              and q.map(d.patient_id).eq(g.query_patient_id).all()
              and n.map(d.patient_id).eq(g.neighbor_patient_id).all()
              and n.map(d.label).eq(g.neighbor_label).all()
              and q.map(d.heldout_fold).eq(g.heldout_fold).all()
              and n.map(d.heldout_fold).ne(g.heldout_fold).all()
              and g.groupby(q).neighbor_patient_id.nunique().eq(K).all()
              and not g.duplicated(["query_nodule_id","rank"]).any() and g["rank"].isin(range(1,K+1)).all(),
              f"{key} 患者分折、排名或票数回读失败")
        unscaled=np.exp(g.similarity/TEMP)
        w=unscaled/unscaled.groupby(q).transform("sum")
        weighted=(w*g.neighbor_label).groupby(q).sum().reindex(d.index)
        high=g.neighbor_label.groupby(q).sum().reindex(d.index)
        check(np.allclose(w,g.weight,atol=1e-6,rtol=0) and np.allclose(d[key+"_equal"],high/K,rtol=0,atol=1e-12)
              and np.allclose(d[key+"_vote"],canonical(weighted,high),rtol=0,atol=1e-6),
              f"{key} 软投票或等票复算失败")
    m,b=p.M_id,p.B_id
    check(m.map(d.label).eq(1).all() and b.map(d.label).eq(0).all()
          and m.map(d.heldout_fold).eq(p.heldout_fold).all() and b.map(d.heldout_fold).eq(p.heldout_fold).all()
          and m.map(d.volume_mm3).eq(p.M_volume).all() and b.map(d.volume_mm3).eq(p.B_volume).all()
          and np.array_equal(m.map(d.patient_id).eq(b.map(d.patient_id)),p.same_patient),"结节对身份回读失败")
    for method in METHODS:
        x,y=m.map(d[method]),b.map(d[method])
        check(np.array_equal(x.gt(y).astype(float)+.5*x.eq(y),p[method]),f"概率排序回读失败 {method}")
    masks=scopes(p)
    for row in back("scores").itertuples():
        sub=p.loc[masks[row.scope],row.method]
        check(len(sub)==row.pairs and abs(sub.mean()-row.within_auc)<1e-12
              and row.wins+row.losses+row.ties==row.pairs,"条件配对审核失败")
    for row in back("comparisons").itertuples():
        prefix=("brier" if row.metric=="brier" else row.scope)+"__"
        change=(bt[prefix+row.method]-bt[prefix+row.reference])*(-1 if row.metric=="brier" else 1)
        check(change.count()==row.valid_boot and np.allclose(interval(change),[row.ci_low,row.ci_high],
              atol=1e-10,rtol=0,equal_nan=True),"配对区间复算不符")
    check(back("primary").valid_boot.ge(.95*BOOT).all(),"主要分析有效抽样比例不足 95%")
    return back("primary")


def main():
    start=time.monotonic()
    dest=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True,exist_ok=False)
    report=dict(status="running",experiment="Step15-11",scope="train_oof",seed=SEED,bootstrap=BOOT,
                primary="B_main: same-fold pair-weighted AUC of texture_vote minus volume_vote",
                model_A="ln(mask volume mm3), 56 textures, or both. Standardized logistic with C=1, no tuning.",
                retrieval_B="5 unique neighbor patients, outside original fold. Softmax(similarity / 0.2).",
                volume_key="exp(-abs(log(volume_q)-log(volume_n))/training_log_volume_sd), stable ID tie-break",
                texture_key="historical Step11 standardized cosine, audited against recomputed neighbors",
                unanimous="force five identical votes to exact 0/1 for both methods; stored vote in predictions unchanged",
                secondary="Both sets of five neighbors with equal weights, classification threshold 0.5",
                matched_C="all within-fold high-low pairs with max(volume)/min(volume) <= 1.25, different patients",
                ratios=RATIOS,comparison="AUC method minus reference; Brier reference minus method; positive favors method",
                uncertainty="patient bootstrap stratified by fold, fixed OOF models and banks; shared draws; patient multiplicities",
                interpretation="Exploratory paired 95% intervals conditional on historical scores. No tuning or multiplicity correction.",
                notes="Primary uses all same-fold pairs. Matched concordance is conditional, not pooled AUC. Fold 0=all.",
                versions=dict(numpy=np.__version__,pandas=pd.__version__,sklearn=sklearn.__version__,
                              matplotlib=matplotlib.__version__))
    def save():
        report["seconds"]=round(time.monotonic()-start,3)
        path=dest/"audit.json"
        path.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        check(load(path)==report,"审核报告回读不一致")
    print(f"输出目录 {dest}。预计 5～120 秒，依磁盘和 CPU 而定。",flush=True)
    try:
        print("[1/5] 读取历史训练集和审核链，核对源文件",flush=True)
        data,x,links,source,v,cols=inputs()
        report.update(source=str(source),input_sha256={str(k):old for k,old in v.items()},feature_columns=cols)
        print("[2/5] 逐折拟合、复核第 6 步、重建两套检索库",flush=True)
        d,bank,queries,audits=run_models(data,x,links)
        print("[3/5] 枚举原折内高低评分配对并检查体积范围、覆盖率和同分",flush=True)
        p,i,j=pairs(d)
        raw,folds,coverage,participation=measurements(d,p,i,j)
        cls=classify(d)
        close=coverage[(coverage.scope=="ratio_1.25_distinct")&(coverage.fold==0)].iloc[0]
        print(f"[3/5] 主匹配覆盖 {close.patients} 位患者、{close.nodules} 个结节、{close.pairs} 对",flush=True)
        draws=bootstrap(d,p,i,j,start)
        scores,results,each,focus=compare(raw,folds,cls,draws)
        print("[5/5] 生成图表，回读表格并独立复核各项差值、近邻和置信区间",flush=True)
        chart(dest,scores,results)
        tables=dict(primary=focus,comparisons=results,scores=scores,folds=folds,fold_differences=each,
                    classification=cls,coverage=coverage,patient_coverage=participation,predictions=d,
                    neighbors=bank,retrieval_diagnostics=queries,fold_audit=audits,pair_details=p,bootstrap=draws)
        final=verify(dest,tables)
        check(all(sha(path)==old for path,old in v.items()),"运行时上游文件改变")
        report.update(status="passed",patients=d.patient_id.nunique(),nodules=len(d),pairs=len(p),
                      patient_overlap=0,matched_pairs=int(close.pairs),matched_patients=int(close.patients),
                      matched_nodules=int(close.nodules),rows={k:len(t) for k,t in tables.items()},
                      primary_result=final.iloc[0].to_dict())
        save()
        print("\n正值表示前者更好。B_main 加权投票，B_equal 等权投票。C 为体积比 ≤1.25 且不同患者。")
        print(final[["test","units","method_score","reference_score","improvement","ci_low","ci_high",
                     "positive_folds","folds_present"]].round(6).to_string(index=False))
        print(f"审核通过，总耗时 {time.monotonic()-start:.1f} 秒。结果目录 {dest}")
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        save()
        print(f"审核失败，请查看 {dest/'audit.json'}")
        raise


if __name__=="__main__":
    main()
