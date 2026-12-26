r"""Step15-10  第3折纠错收益来源核对，PyCharm 独立运行。
仅读取 Step15-9 的训练集折外预测及历史审核输入。每次生成独立输出目录。
依赖 numpy、pandas、matplotlib。正类 M=1 表示评分高可疑，B=0 为低可疑。
探索性描述：第3折在查看 Step15-9 后选定。固定预测、系数和阈值，不重训或选择参数。
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(r"H:\LIDC-IDRI-H1")
RUN9 = None  # 多次通过时填 Path(r"H:\...\9_texture_offset\时间戳")
OUTPUT = ROOT / "step15" / "10_fold3_audit"
FOCUS = 3
FOLDS = [1,2,3,4,5]
RAW = "texture_raw"
METHODS = ["CT","fusion","TGRA"]
TARGET = METHODS[-1]
# 仅用于消除浮点尾差。1e-3 和 1e-2 是额外的描述性检查。
TOL = 1e-12
CUTOFFS = [TOL,0.001,0.01]
BOOT = 2000
SEED = 42
RANKS = [1,3,5,10]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def indexed(path):
    d = read(path).set_index("nodule_id").sort_index()
    check(d.index.is_unique and d.index.to_series().ne("").all(), f"结节 ID 重复或缺失 {path}")
    return d


def valid(a):
    return (a.get("status")=="passed" and a.get("scope")=="train_oof"
            and a.get("experiment")=="Step15-9" and a.get("patients")==370
            and a.get("nodules")==589 and a.get("patient_overlap")==0)


def source_data():
    source = RUN9
    if not source:
        choices = [p.parent for p in (ROOT/"step15"/"9_texture_offset").glob("*/audit.json") if valid(load(p))]
        check(len(choices)==1, f"请在顶部明确指定 RUN9。候选目录 {choices}")
        source = choices[0]
    source = Path(source)
    a = load(source/"audit.json")
    check(valid(a) and a["pairs"]==17327 and a["bootstrap"]==2000,"Step15-9 审核状态或版本不一致")
    versions = {Path(p):v for p,v in a["input_sha256"].items()}
    for path,old in versions.items():
        check(sha(path)==old,f"上游文件在 Step15-9 后已变化 {path}")
    for name in ["audit.json","predictions.csv","fits.csv","method_scores.csv","folds.csv","pair_predictions.csv"]:
        versions[source/name]=sha(source/name)

    def locate(name):
        options=[p for p in versions if p.name==name]
        check(len(options)==1,f"无法唯一定位 {name}，候选 {options}")
        return options[0]

    d=indexed(source/"predictions.csv")
    base=indexed(locate("cases.csv"))
    check(len(d)==589 and d.patient_id.nunique()==370 and d.patient_id.ne("").all()
          and d.index.equals(base.index) and set(d.heldout_fold)==set(FOLDS)
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and d.groupby("patient_id").block.nunique().eq(1).all()
          and d.block.isin(range(1,6)).all() and set(d.label)=={0,1}
          and all(d[c].eq(base[c]).all() for c in ["label","patient_id","heldout_fold"]),
          "病例覆盖、患者、标签或分折不一致")
    check(d.texture_raw.eq(d.texture).all() and np.allclose(d[TARGET],base.probability_M,rtol=0,atol=1e-12)
          and all(d[k].between(0,1).all() for k in [RAW]+METHODS+["offset_"+m for m in METHODS]),
          "原始纹理分数、TGRA 分数或概率范围异常")
    first = load(locate("cases.csv").parent/"audit.json")
    check(first["status"]=="passed","Step15-1 审核异常")
    for key in ["links","train","oof"]:
        check(versions.get(Path(first["inputs"][key]))==first["sha256"][key],f"历史版本不符 {key}")
    train=indexed(Path(first["inputs"]["train"]))
    check(d.index.equals(train.index) and train.split.eq("train").all() and train.label.eq(d.label).all()
          and train.patient_id.eq(d.patient_id).all() and train.resampled_mask_voxels.eq(base.volume_mm3).all()
          and base.volume_mm3.gt(0).all(),"训练清单或体积不同")
    links=read(Path(first["inputs"]["links"]))
    q,n=links.query_nodule_id,links.neighbor_nodule_id
    check(len(links)==len(d)*5 and set(q)==set(d.index) and n.isin(d.index).all()
          and n.map(d.label).eq(links.neighbor_label).all()
          and q.map(d.patient_id).eq(links.query_patient_id).all()
          and n.map(d.patient_id).eq(links.neighbor_patient_id).all()
          and q.map(d.heldout_fold).eq(links.heldout_fold).all()
          and n.map(d.heldout_fold).ne(links.heldout_fold).all()
          and links.groupby(q).neighbor_patient_id.nunique().eq(5).all(),"近邻身份或折号异常")
    high=links.neighbor_label.groupby(q).sum().reindex(d.index)
    check(high.isin(range(6)).all(),"近邻票数异常")
    d["high_count"]=high.astype(int)
    d["volume_mm3"]=base.volume_mm3
    d["vote"]=base.vote
    d["vote_confidence"]=2*(base.vote-.5).abs()
    d["texture_confidence"]=np.maximum(d.texture_raw,1-d.texture_raw)
    d["vote_pattern"]=np.array(["5v0","4v1","3v2"])[np.minimum(high,5-high).astype(int)]
    d["vote_direction"]=np.where(base.vote>=.5,"M","B")
    d["class_name"]=np.where(d.label==1,"M","B")
    # 全训练集统一分位点，用于描述，不用标签或改进值选分界。
    cuts=d.volume_mm3.quantile([1/3,2/3]).to_list()
    check(0<cuts[0]<cuts[1],"体积分位点异常")
    d["volume_bin"]=pd.cut(d.volume_mm3,[0,*cuts,np.inf],labels=["small","medium","large"]).astype(str)
    d["confidence_bin"]=np.select([d.texture_confidence<.7,d.texture_confidence<.9],
                                  ["[0.5,0.7)","[0.7,0.9)"],default="[0.9,1]")
    fits=read(source/"fits.csv")
    fits=fits[fits.for_brier==1].set_index(["heldout_fold","group_a"])
    check(fits.index.is_unique and len(fits)==25 and fits.texture_weight.eq(1).all()
          and fits.intercept.eq(0).all() and np.array_equal(fits.index.get_level_values(1),fits.group_b),
          "单结节拟合记录异常")
    one=fits.loc[pd.MultiIndex.from_arrays([d.heldout_fold,d.block])].reset_index()
    y=d.label.to_numpy()
    t=d.texture_raw.to_numpy()
    d["raw_brier"]=(t-y)**2
    d["raw_wrong"]=((t>=.5)!=y).astype(int)
    for m in METHODS:
        beta=one["beta_"+m].to_numpy()
        cap=a["logit_cap"]
        aux=np.clip(d[m].to_numpy(),1e-8,1-1e-8)
        shift=beta*np.clip(np.log(aux)-np.log1p(-aux),-cap,cap)/cap
        rebuilt=t*np.exp(shift)/(1+t*np.expm1(shift))
        s=d["offset_"+m].to_numpy()
        check(np.all((beta>=0)&(beta<=a["max_shift"])) and np.allclose(rebuilt,s,atol=1e-10,rtol=0),
              f"{m} 概率与保存系数不符")
        d["beta_"+m]=beta
        d["gain_"+m]=d.raw_brier-(s-y)**2
        d["change_"+m]=d.raw_wrong-((s>=.5)!=y).astype(int)
    d["gain_vs_CT"]=d["gain_"+TARGET]-d.gain_CT
    d["gain_vs_fusion"]=d["gain_"+TARGET]-d.gain_fusion
    d["unique_gain"]=(d["gain_"+TARGET]>TOL)&(d.gain_CT<=TOL)&(d.gain_fusion<=TOL)
    d["beats_both"]=(d.gain_vs_CT>TOL)&(d.gain_vs_fusion>TOL)
    d["best_gain"]=d.beats_both & (d["gain_"+TARGET]>TOL)
    d["unique_fix"]=(d["change_"+TARGET]==1)&(d.change_CT!=1)&(d.change_fusion!=1)
    d["effect"]=np.select([d["gain_"+TARGET]>TOL,d["gain_"+TARGET]<-TOL],
                          ["improved","worsened"],default="unchanged")
    prev=pd.concat([read(source/"method_scores.csv"),read(source/"folds.csv")],ignore_index=True)
    prev=prev.set_index(["fold","method"])
    check(len(prev)==24 and prev.index.is_unique,"Step15-9 指标不完整")
    for f in [0]+FOLDS:
        part=d if not f else d[d.heldout_fold==f]
        for name in [RAW]+["offset_"+m for m in METHODS]:
            row=prev.loc[(f,name)]
            check(len(part)==row.nodules and part.patient_id.nunique()==row.patients
                  and abs(((part[name]-part.label)**2).mean()-row.brier)<1e-10
                  and abs((part[name].ge(.5)==part.label).mean()-row.accuracy)<1e-10,
                  f"Step15-9 复算失败 {f} {name}")
    return d.reset_index(),source,versions,prev,cuts


def check_pairs(d,source,prev):
    # AUC 的同一对共享一个打分模型，不能拿逐结节概率表计算。
    data=read(source/"pair_predictions.csv")
    base=d.set_index("nodule_id")
    u,v=data.M_id,data.B_id
    check(len(data)==17327 and not data.duplicated(["M_id","B_id"]).any()
          and u.map(base.label).eq(1).all() and v.map(base.label).eq(0).all()
          and u.map(base.heldout_fold).eq(data.heldout_fold).all()
          and v.map(base.heldout_fold).eq(data.heldout_fold).all(),"结节配对异常")
    data["M_patient"]=u.map(base.patient_id)
    data["B_patient"]=v.map(base.patient_id)
    for tag in [RAW]+["offset_"+m for m in METHODS]:
        high,low=data[tag+"_M"],data[tag+"_B"]
        check(data[tag].eq((high>low).astype(float)+.5*high.eq(low)).all(),f"{tag} 排序复算不符")
    for m in METHODS:
        data["gain_"+m]=data["offset_"+m]-data[RAW]
    data["unique_gain"]=(data["gain_"+TARGET]>0)&(data.gain_CT<=0)&(data.gain_fusion<=0)
    for k in [0]+FOLDS:
        g=data if k==0 else data[data.heldout_fold==k]
        for tag in [RAW]+["offset_"+m for m in METHODS]:
            ref=prev.loc[(k,tag)]
            check(len(g)==ref.pairs and abs(g[tag].mean()-ref.within_auc)<1e-10,"同折 AUC 不一致")
    return data


def scopes(d):
    return {"fold3":d[d.heldout_fold==FOCUS],"other4":d[d.heldout_fold!=FOCUS],"all":d,
            **{f"fold{k}":d[d.heldout_fold==k] for k in FOLDS if k!=FOCUS}}


def patients(d):
    g=d.groupby("patient_id",sort=True)
    out=g.agg(heldout_fold=("heldout_fold","first"),nodules=("label","size"),M=("label","sum"),
              unique_gain_nodules=("unique_gain","sum"),unique_fixes=("unique_fix","sum"),
              mean_volume=("volume_mm3","mean"),mean_texture_confidence=("texture_confidence","mean"))
    for m in METHODS:
        v=d["gain_"+m]
        out["gain_"+m]=g["gain_"+m].sum()
        out["mean_gain_"+m]=g["gain_"+m].mean()
        out["net_fix_"+m]=g["change_"+m].sum()
        out["improved_"+m]=v.gt(TOL).groupby(d.patient_id).sum()
        out["worsened_"+m]=v.lt(-TOL).groupby(d.patient_id).sum()
    return out.reset_index()


def mean(x):
    return float(np.mean(x)) if len(x) else np.nan


def profile(g):
    net=g["gain_"+TARGET]
    return dict(patients=g.patient_id.nunique(),nodules=len(g),M=int(g.label.sum()),B=len(g)-int(g.label.sum()),
                texture_brier=g.raw_brier.mean(),TGRA_brier=(g.raw_brier-net).mean(),
                TGRA_gain=net.mean(),CT_gain=g.gain_CT.mean(),fusion_gain=g.gain_fusion.mean(),
                TGRA_sum=net.sum(),TGRA_vs_CT=g.gain_vs_CT.mean(),TGRA_vs_fusion=g.gain_vs_fusion.mean(),
                improved=int((net>TOL).sum()),worsened=int((net < -TOL).sum()),unchanged=int((net.abs()<=TOL).sum()),
                unique_nodules=int(g.unique_gain.sum()),unique_patients=g.patient_id[g.unique_gain].nunique(),
                TGRA_better_than_both_and_raw=int(g.best_gain.sum()),
                corrected=int((g["change_"+TARGET]>0).sum()),introduced=int((g["change_"+TARGET]<0).sum()),
                median_volume_mm3=g.volume_mm3.median(),mean_texture_confidence=g.texture_confidence.mean(),
                mean_vote_confidence=g.vote_confidence.mean(),mean_beta=g["beta_"+TARGET].mean())


def summarize(d,pt):
    rows,groups,features=[],[],[]
    for name,g in scopes(d).items():
        sub=pt[pt.patient_id.isin(g.patient_id)]
        for m in METHODS:
            v=g["gain_"+m]
            u=sub["gain_"+m]
            change=g["change_"+m]
            rows.append(dict(scope=name,method=m,nodules=len(g),patients=len(sub),brier_raw=g.raw_brier.mean(),
                             brier_offset=g.raw_brier.mean()-v.mean(),improvement=v.mean(),sum_gain=v.sum(),
                             patient_equal_gain=sub["mean_gain_"+m].mean(),
                             patients_net_better=int((u>TOL).sum()),patients_net_worse=int((u < -TOL).sum()),
                             patients_net_equal=int((u.abs()<=TOL).sum()),
                             patients_mixed=int(((sub["improved_"+m]>0)&(sub["worsened_"+m]>0)).sum()),
                             better=int((v>TOL).sum()),worse=int((v < -TOL).sum()),equal=int((v.abs()<=TOL).sum()),
                             corrected=int((change==1).sum()),introduced=int((change==-1).sum()),
                             beta_zero=int((g["beta_"+m]==0).sum()),beta_max=int((g["beta_"+m]==.5).sum())))
        for key in ["volume_bin","vote_pattern","confidence_bin","class_name","vote_direction","block"]:
            for level,piece in g.groupby(key,observed=True):
                groups.append(dict(scope=name,feature=key,level=str(level),**profile(piece)))
        for key,part in [("all",g),("TGRA_only",g[g.unique_gain]),("improved",g[g.effect=="improved"]),
                         ("worsened",g[g.effect=="worsened"]),("unchanged",g[g.effect=="unchanged"]),
                         ("all_three",g[(g.gain_CT>TOL)&(g.gain_fusion>TOL)&(g["gain_"+TARGET]>TOL)])]:
            row=dict(scope=name,subset=key,**profile(part))
            for col in ["volume_mm3","texture_confidence","vote_confidence"]:
                for pct in [25,50,75]:
                    row[col+"_p"+str(pct)]=part[col].quantile(pct/100) if len(part) else np.nan
            for pattern in ["5v0","4v1","3v2"]:
                row["vote_"+pattern]=int(part.vote_pattern.eq(pattern).sum())
            features.append(row)
    return pd.DataFrame(rows),pd.DataFrame(groups),pd.DataFrame(features)

def overlaps(d,pt):
    records,sim=[],[]
    # 患者层按其全部结节的平均改善量，区别于至少一个结节获益。
    for unit,table,prefix in [("nodule",d,"gain_"),("patient",pt,"mean_gain_")]:
        for name,g in scopes(table).items():
            for threshold in CUTOFFS:
                positive=np.column_stack([g[prefix+m].to_numpy()>threshold for m in METHODS])
                code=positive @ np.array([4,2,1])
                for v in range(8):
                    used=g[code==v]
                    bits=format(v,"03b")
                    records.append(dict(unit=unit,scope=name,threshold=threshold,
                                        pattern="CT"+bits[0]+"_fusion"+bits[1]+"_TGRA"+bits[2],
                                        count=len(used),patients=used.patient_id.nunique(),fraction=len(used)/len(g),
                                        TGRA_total=used[prefix+TARGET].sum(),CT_total=used[prefix+"CT"].sum(),
                                        fusion_total=used[prefix+"fusion"].sum()))
                for i,j in [(0,2),(1,2),(0,1)]:
                    a,b=positive[:,i],positive[:,j]
                    union=int((a|b).sum())
                    common=int((a&b).sum())
                    sim.append(dict(unit=unit,scope=name,threshold=threshold,first=METHODS[i],second=METHODS[j],
                                    shared=common,first_only=int((a&~b).sum()),second_only=int((~a&b).sum()),
                                    neither=int((~a&~b).sum()),jaccard=common/union if union else np.nan,
                                    both_patients=g.patient_id[a&b].nunique()))
    return pd.DataFrame(records),pd.DataFrame(sim)


def influence(pt,pairs):
    tables,summary,removed=[],[],[]
    for name in ["fold3","other4","all"]+[f"fold{x}" for x in FOLDS if x!=FOCUS]:
        part=scopes(pt)[name].copy()
        edges=scopes(pairs)[name]
        for m in METHODS:
            g=part[["patient_id","heldout_fold","nodules","M"]].copy()
            g["method"]=m
            g["scope"]=name
            g["net"]=part["gain_"+m]
            g["mean_gain"]=g.net/g.nodules
            g["net_fix"]=part["net_fix_"+m]
            g["net_total"]=g.net.sum()
            g["remaining_brier_gain"]=(g.net.sum()-g.net)/(g.nodules.sum()-g.nodules)
            column="gain_"+m
            per_pair=pd.concat([edges[["M_patient",column]].rename(columns={"M_patient":"patient_id"}),
                                edges.loc[~edges.same_patient,["B_patient",column]].rename(columns={"B_patient":"patient_id"})])
            both=per_pair.groupby("patient_id")[column].agg(["size","sum"])
            g["pairs_removed"]=g.patient_id.map(both["size"]).fillna(0).astype(int)
            g["remaining_auc_gain"]=(edges[column].sum()-g.patient_id.map(both["sum"]).fillna(0))/(len(edges)-g.pairs_removed)
            g=g.sort_values(["net","patient_id"],ascending=[False,True]).reset_index(drop=True)
            pos=g[g.net>TOL]
            gross=pos.net.sum()
            g["positive_rank"]=np.where(g.net>TOL,np.arange(1,len(g)+1),0)
            g["share_of_positive"]=g.net.clip(lower=0)/gross if gross>TOL else 0.
            g["cumulative_positive"]=g.share_of_positive.cumsum()
            tables.append(g)
            def needed(fraction):
                return int((pos.net.cumsum()<fraction*gross).sum()+1) if gross>TOL else 0
            info=dict(scope=name,method=m,patients=len(g),nodules=int(g.nodules.sum()),
                      better_patients=len(pos),worse_patients=int((g.net < -TOL).sum()),
                      equal_patients=int((g.net.abs()<=TOL).sum()),total_positive=gross,
                      total_negative=g[g.net < -TOL].net.sum(),net_total=g.net.sum(),
                      n_for_half_positive=needed(.5),n_for_80pct_positive=needed(.8),
                      brier_gain=g.net.sum()/g.nodules.sum(),auc_gain=edges[column].mean(),
                      omit_one_brier_min=g.remaining_brier_gain.min(),omit_one_brier_max=g.remaining_brier_gain.max(),
                      omit_one_auc_min=g.remaining_auc_gain.min(),omit_one_auc_max=g.remaining_auc_gain.max())
            for k in RANKS:
                donors=pos.head(k)
                keep=~(edges.M_patient.isin(donors.patient_id)|edges.B_patient.isin(donors.patient_id))
                gain=(g.net.sum()-donors.net.sum())/(g.nodules.sum()-donors.nodules.sum())
                share=donors.net.sum()/gross if gross>TOL else np.nan
                info[f"top{k}_share"]=share
                info[f"remove{k}_gain"]=gain
                removed.append(dict(scope=name,method=m,requested_k=k,removed_patients=len(donors),
                                    removed_nodules=int(donors.nodules.sum()),gross_positive_share=share,
                                    remaining_brier_gain=gain,remaining_auc_gain=mean(edges.loc[keep,column]),
                                    remaining_pairs=int(keep.sum())))
            summary.append(info)
    return pd.concat(tables,ignore_index=True),pd.DataFrame(summary),pd.DataFrame(removed)


def ranking(data):
    rows=[]
    for name,g in scopes(data).items():
        for m in METHODS:
            score=g["gain_"+m]
            rows.append(dict(scope=name,method=m,pairs=len(g),raw_auc=g[RAW].mean(),auc=g["offset_"+m].mean(),
                             gain=score.mean(),better=int((score>0).sum()),worse=int((score<0).sum()),
                             equal=int((score==0).sum()),same_patient_pairs=int(g.same_patient.sum()),
                             only_TGRA_pairs=int(g.unique_gain.sum()) if m==TARGET else 0,
                             no_same_patient_gain=mean(g.loc[~g.same_patient,"gain_"+m])))
    return pd.DataFrame(rows)


def resample(d,data,begin):
    # 固定 Step15-9 留出预测，按折有放回抽患者，所有结节共享抽样次数。
    # 用于描述收益集中程度，不重拟合，也不替代 Step15-9 的重拟合区间。
    rng=np.random.default_rng(SEED)
    patients,ids=np.unique(d.patient_id.to_numpy(),return_inverse=True)
    pf=d.groupby("patient_id").heldout_fold.first().reindex(patients).to_numpy()
    rep=np.zeros((BOOT,len(patients)),dtype=np.int32)
    for k in FOLDS:
        mask=pf==k
        m=int(mask.sum())
        rep[:,mask]=rng.multinomial(m,np.full(m,1/m),size=BOOT)
    check((rep.sum(axis=1)==len(patients)).all(),"患者抽样异常")
    key={p:i for i,p in enumerate(patients)}
    u,v=data.M_patient.map(key).to_numpy(),data.B_patient.map(key).to_numpy()
    comps=[TARGET+"_vs_texture",TARGET+"_vs_CT",TARGET+"_vs_fusion","CT_vs_texture","fusion_vs_texture"]
    def matrix(df):
        z=df["gain_"+TARGET].to_numpy()
        return np.column_stack([z,z-df.gain_CT,z-df.gain_fusion,df.gain_CT,df.gain_fusion])
    details=[]
    chunks=[]
    start=time.monotonic()
    for name in ["fold3","other4","all"]:
        g=scopes(d)[name]
        h=scopes(data)[name]
        details.append((name,g.index.to_numpy(),h.index.to_numpy(),matrix(g),matrix(h)))
    for left in range(0,BOOT,40):
        stop=min(BOOT,left+40)
        w=rep[left:stop]
        weights=(w[:,u]*w[:,v]).astype(float)
        chunk={"draw":np.arange(left+1,stop+1)}
        for scope,ind,ii,x,y in details:
            for tag,weight,mat in [("brier",w[:,ids[ind]],x),("auc",weights[:,ii],y)]:
                den=weight.sum(axis=1)
                check((den>0).all(),"抽样缺少有效配对或病例")
                delta=np.einsum("bi,ij->bj",weight,mat)/den[:,None]
                for k,comp in enumerate(comps):
                    chunk[scope+"__"+tag+"__"+comp]=delta[:,k]
        chunks.append(pd.DataFrame(chunk))
        if left==0 or stop%200==0 or stop==BOOT:
            took=time.monotonic()-start
            print(f"[4/5] 患者重采样 {stop}/{BOOT}，已用 {time.monotonic()-begin:.1f} 秒，"
                  f"预计剩余 {took*(BOOT-stop)/stop:.1f} 秒",flush=True)
    bt=pd.concat(chunks,ignore_index=True)
    stats=[]
    for scope,ind,ii,x,y in details:
        for tag,z in [("brier",x),("auc",y)]:
            for k,comp in enumerate(comps):
                col=scope+"__"+tag+"__"+comp
                low,high=np.percentile(bt[col],[2.5,97.5])
                stats.append(dict(scope=scope,metric=tag,comparison=comp,gain=z[:,k].mean(),
                                  ci_low=low,ci_high=high,valid_boot=bt[col].count()))
    return bt,pd.DataFrame(stats)


def charts(dest,d,conc,overlap):
    fig,ax=plt.subplots(2,2,figsize=(12,8))
    colors=["#24747a","#cb684b","#465488"]
    for ix,m in enumerate(METHODS):
        vals=d.groupby("heldout_fold")["gain_"+m].mean()
        ax[0,0].bar(np.array(FOLDS)+(ix-1)*.24,vals,width=.23,label=m,color=colors[ix])
        g=conc[(conc.scope=="fold3")&(conc.method==m)]
        ax[0,1].plot(np.arange(len(g)+1),np.r_[0,g.cumulative_positive.to_numpy()],label=m,color=colors[ix])
    ax[0,0].axhline(0,color="gray",lw=.8)
    ax[0,0].set(title="Brier error reduction by original fold",xlabel="Fold",xticks=FOLDS)
    ax[0,0].legend()
    ax[0,1].set(title="Fold 3: share of positive patient contributions",xlabel="Patients in descending order",ylim=(0,1.05))
    ax[0,1].legend()
    sel=overlap[(overlap.scope=="fold3")&(overlap.unit=="nodule")&(overlap.threshold==TOL)]
    ax[1,0].bar(np.arange(8),sel["count"],color="#23737a")
    ax[1,0].set_xticks(range(8),[format(i,"03b") for i in range(8)])
    ax[1,0].set(title="Fold 3: improvement patterns (CT, fusion, TGRA)",ylabel="Nodules",xlabel="1 = reduced Brier error")
    for idx,mask in enumerate([d.heldout_fold!=FOCUS,d.heldout_fold==FOCUS]):
        sub=d[mask]
        ax[1,1].scatter(sub.texture_confidence,sub["gain_"+TARGET],s=15,alpha=.55,color=colors[idx],
                        label=["Other folds","Fold 3"][idx])
    ax[1,1].axhline(0,color="grey",ls="--")
    ax[1,1].set(title="TGRA correction vs original confidence",xlabel="Texture confidence",ylabel="Brier error reduction")
    ax[1,1].legend()
    fig.tight_layout()
    path=dest/"fold3.png"
    fig.savefig(path,dpi=180,bbox_inches="tight")
    plt.close(fig)
    check(plt.imread(path).std()>.001,"绘图回读失败")

def verify(dest,tables):
    def back(name):
        return pd.read_csv(dest/(name+".csv"),encoding="utf-8-sig",
                           dtype={"level":str,"nodule_id":str,"patient_id":str,"M_id":str,"B_id":str})
    for key,t in tables.items():
        t=t.reset_index(drop=True)
        t.to_csv(dest/(key+".csv"),encoding="utf-8-sig",index=False)
        pd.testing.assert_frame_equal(t,back(key),check_dtype=False,rtol=1e-10,atol=1e-12)
    d,pt,pp=back("nodules"),back("patients"),back("pair_details")
    check(d.nodule_id.is_unique and pt.patient_id.is_unique and len(d)==589 and len(pt)==370
          and len(pp)==17327 and not pp.duplicated(["M_id","B_id"]).any(),"输出行数或 ID 重复")
    for row in back("fold_summary").itertuples():
        g=scopes(d)[row.scope]
        sub=scopes(pt)[row.scope]
        gain=((g.label-g.texture_raw)**2-(g.label-g["offset_"+row.method])**2)
        check(abs(gain.mean()-row.improvement)<1e-10 and abs(gain.sum()-sub["gain_"+row.method].sum())<1e-9
              and row.better+row.worse+row.equal==row.nodules and row.patients==sub.patient_id.nunique(),
              "患者、结节或概率贡献加总失败")
    groups=back("strata")
    for (name,k),sub in groups.groupby(["scope","feature"]):
        g=scopes(d)[name]
        check(sub.nodules.sum()==len(g) and abs(sub.TGRA_sum.sum()-g["gain_"+TARGET].sum())<1e-9,
              f"分组加总异常 {name} {k}")
    for (unit,name,thr),sub in back("overlap").groupby(["unit","scope","threshold"]):
        part=scopes(d if unit=="nodule" else pt)[name]
        check(len(sub)==8 and sub["count"].sum()==len(part),"八种重叠模式计数不守恒")
        if unit=="nodule" and thr==TOL:
            check(sub.loc[sub.pattern=="CT0_fusion0_TGRA1","count"].sum()==part.unique_gain.sum(),"特有改善计数异常")
    draws=back("bootstrap")
    check(len(draws)==BOOT and draws.draw.is_unique and np.isfinite(draws.values).all(),"抽样文件回读失败")
    for row in back("fixed_score_intervals").itertuples():
        key=row.scope+"__"+row.metric+"__"+row.comparison
        check(np.allclose(np.percentile(draws[key],[2.5,97.5]),[row.ci_low,row.ci_high],atol=1e-10,rtol=0),
              "患者区间回算不一致")
    return back("fold_summary"),back("concentration"),back("overlap")


def main():
    start=time.monotonic()
    dest=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True,exist_ok=False)
    report=dict(status="running",experiment="Step15-10",scope="train_oof",focus=FOCUS,seed=SEED,boot=BOOT,
                design="Post-hoc descriptive audit of fold 3 after Step15-9. All folds reported.",
                brier="gain = squared error(raw texture) - squared error(offset); positive is better",
                auc="pair credit gain from Step15-9 pair_predictions, M above B earns 1 and ties 0.5",
                fold_scope="other4 is all folds except 3; all includes fold 3",
                texture_confidence="max(p_texture, 1-p_texture); descriptors fixed at .70 and .90",
                votes="five neighbor labels, direction-free tally; high_count retains M label count",
                thresholds=CUTOFFS,pattern="CT, fusion, TGRA in this order; 1 if gain strictly larger than threshold",
                unique_gain="Improves over texture while CT and fusion gains are <= 1e-12; not causal attribution",
                improvement_unit="nodule paired decrease in squared error; patient uses mean gain for overlap",
                concentration="rank within scope by patient summed Brier gain; denominator is all positive patient sums",
                removal="Fixed predictions; omit top positive contributors ranked by Brier, do not refit",
                sensitivity="fixed prior predictions, patient bootstrap stratified by fold, no refitting",
                inference="Exploratory only; original refit intervals remain in Step15-9. No multiplicity adjustment.",
                volume="consensus mask after 1 mm isotropic resampling; bins from full train OOF tertiles",
                versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__))
    def save():
        report["elapsed_seconds"]=round(time.monotonic()-start,3)
        file=dest/"audit.json"
        file.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        check(load(file)==report,"审核报告回读失败")
    print(f"输出目录 {dest}。预计 3～60 秒，随 CPU 和磁盘而变。",flush=True)
    try:
        print("[1/5] 核对 Step15-9、训练清单、体积、投票票型和修正分数",flush=True)
        d,source,versions,prev,cuts=source_data()
        report.update(source=str(source),input_sha256={str(k):v for k,v in versions.items()},
                      volume_tertiles_mm3=cuts)
        print("[2/5] 复算 17,327 对结节的排序、统计患者净收益和逐人排除影响",flush=True)
        pair=check_pairs(d,source,prev)
        people=patients(d)
        ranks,conc,drop=influence(people,pair)
        auc=ranking(pair)
        print("[3/5] 分析模型收益重叠、独有改善、体积、票型及纹理置信度",flush=True)
        summary,strata,desc=summarize(d,people)
        ov,shared=overlaps(d,people)
        target=d[d.heldout_fold==FOCUS].sort_values("gain_"+TARGET,ascending=False)
        print("[4/5] 固定原有预测，计算描述性患者抽样区间，绘图",flush=True)
        bt,ci=resample(d,pair,start)
        charts(dest,d,ranks,ov)
        tables=dict(fold_summary=summary,concentration=conc,remove_top=drop,patient_influence=ranks,
                    overlap=ov,shared_cases=shared,strata=strata,case_profiles=desc,
                    ranking=auc,patients=people,nodules=d,fold3_cases=target,
                    unique_cases=d[d.unique_gain],pair_details=pair,fixed_score_intervals=ci,bootstrap=bt)
        print("[5/5] 输出并逐表回读，复算病例数、收益和区间，复查历史文件版本",flush=True)
        summary,conc,ov=verify(dest,tables)
        check(all(sha(p)==old for p,old in versions.items()),"运行中源文件发生改变")
        report.update(status="passed",patients=len(people),nodules=len(d),pairs=len(pair),rows={k:len(v) for k,v in tables.items()},
                      focus_patients=target.patient_id.nunique(),focus_nodules=len(target),
                      focus_unique_nodules=int(target.unique_gain.sum()),
                      focus_unique_patients=target.loc[target.unique_gain,"patient_id"].nunique(),
                      focus_TGRA_net=float(target["gain_"+TARGET].sum()))
        save()
        print("\n逐折 Brier 改善量（正值表示改善）")
        print(summary.pivot(index="scope",columns="method",values="improvement").round(6).to_string())
        print("\n第3折净获益患者、正贡献集中程度及剔除后的平均收益")
        print(conc.loc[conc.scope=="fold3",["method","better_patients","worse_patients","equal_patients",
                  "n_for_half_positive","top1_share","top5_share","remove1_gain","remove3_gain","remove5_gain"]]
              .round(6).to_string(index=False))
        print("\n第3折改善重叠情况，1 表示误差下降，0 表示未下降")
        print(ov[(ov.scope=="fold3")&(ov.unit=="nodule")&(ov.threshold==TOL)]
              [["pattern","count","patients","TGRA_total"]].round(6).to_string(index=False))
        print(f"审核通过，总耗时 {time.monotonic()-start:.1f} 秒。结果目录 {dest}")
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        save()
        print(f"审核失败，详见 {dest/'audit.json'}")
        raise


if __name__=="__main__":
    main()
