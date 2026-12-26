r"""Step15-9  固定原始纯纹理分数，用一个附加分数做限幅修正。
独立脚本；PyCharm 直接运行。仅依赖 numpy、pandas、matplotlib。只读取训练集 OOF。
M=1 为高可疑评分，B=0 为低可疑评分。所有结果写入 H 盘独立时间戳目录。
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
RUN8 = None  # 多个审核通过的版本时填 Path(r"H:\...\8_texture_increment\时间戳")
OUTPUT = ROOT / "step15" / "9_texture_offset"
SEED = 42
BOOT = 2000
BATCH = 40
FOLDS = [1,2,3,4,5]
BLOCKS = 5
PENALTY = 5.0
MAX_SHIFT = .5
LOGIT_CAP = 4.
AUX = ["CT","fusion","TGRA"]
RAW = ["texture"]+AUX
NAMES = ["texture_raw"]+["offset_"+m for m in AUX]
TESTS = [("offset_TGRA","texture_raw"),("offset_TGRA","offset_CT"),
         ("offset_TGRA","offset_fusion"),("offset_CT","texture_raw"),("offset_fusion","texture_raw")]
KEYS = ["patient_id","label","heldout_fold"]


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
    df=read(path).set_index("nodule_id").sort_index()
    check(df.index.is_unique and df.index.to_series().ne("").all(), f"结节 ID 缺失或重复 {path}")
    return df


def same(d, other, title):
    check(d.index.equals(other.index),f"{title} 结节集合不一致")
    for col in KEYS:
        check(other[col].eq(d[col]).all(),f"{title} 的 {col} 不一致")


def inputs():
    source=RUN8
    if not source:
        options=[f.parent for f in (ROOT/"step15"/"8_texture_increment").glob("*/audit.json")
                 if load(f).get("scope")=="train_oof" and load(f).get("status")=="passed"]
        check(len(options)==1,f"请在顶部明确指定 RUN8。候选 {options}")
        source=options[0]
    source=Path(source)
    a=load(source/"audit.json")
    check(a["status"]=="passed" and a["scope"]=="train_oof" and a["experiment"]=="Step15-8"
          and a["patients"]==370 and a["nodules"]==589 and a["patients_in_own_fit"]==0,
          "Step15-8 状态、范围或样本数异常")
    v={Path(k):h for k,h in a["input_sha256"].items()}
    for path,old in v.items():
        check(sha(path)==old,f"上游文件在 Step15-8 后有改动 {path}")
    for name in ["audit.json","predictions.csv","method_scores.csv"]:
        v[source/name]=sha(source/name)

    def locate(name,step=None):
        found=[p for p in v if p.name==name and
               (step is None or any(folder.startswith(f"step{step}_") for folder in p.parts))]
        check(len(found)==1,f"无法唯一定位 {name}，步骤 {step}，候选 {found}")
        return found[0]

    hist=indexed(source/"predictions.csv")
    d=hist[KEYS+RAW].copy()
    check(len(d)==589 and d.patient_id.nunique()==370 and d.patient_id.ne("").all()
          and set(d.heldout_fold)==set(FOLDS) and set(d.label)=={0,1} and d.label.sum()==285
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and d.groupby("heldout_fold").label.nunique().eq(2).all()
          and all(d[col].between(0,1).all() for col in RAW)
          and np.allclose(d.texture,hist.texture_raw,atol=1e-12,rtol=0),"标签、概率或患者分折错误")
    a1=load(locate("cases.csv").parent/"audit.json")
    check(a1["status"]=="passed","Step15-1 未通过")
    paths={k:Path(a1["inputs"][k]) for k in ("train","oof","links","folds")}
    for k,path in paths.items():
        check(v.get(path)==a1["sha256"][k],f"历史参考文件不符 {k}")
    train=indexed(paths["train"])
    check(train.index.equals(d.index) and train.split.eq("train").all()
          and train.label.eq(d.label).all() and train.patient_id.eq(d.patient_id).all(),"训练清单异常")
    for m,k in [("CT",5),("texture",6),("fusion",7),("TGRA",11)]:
        path=paths["oof"] if k==11 else locate("oof_predictions.csv",k)
        split=paths["folds"] if k==11 else locate("patient_folds.csv",k)
        old=indexed(path)
        same(d,old,m)
        f=read(split).set_index("patient_id")
        check(f.index.is_unique and set(f.index)==set(d.patient_id)
              and d.patient_id.map(f.heldout_fold).eq(d.heldout_fold).all()
              and np.allclose(d[m],old.probability_M,rtol=0,atol=1e-12),f"{m} 分折或原始概率异常")
    links=read(paths["links"])
    q,n=links.query_nodule_id,links.neighbor_nodule_id
    check(len(links)==len(d)*5 and set(q)==set(d.index) and n.isin(d.index).all()
          and q.map(d.patient_id).eq(links.query_patient_id).all()
          and n.map(d.patient_id).eq(links.neighbor_patient_id).all()
          and q.map(d.heldout_fold).eq(links.heldout_fold).all()
          and n.map(d.heldout_fold).ne(links.heldout_fold).all()
          and links.groupby(q).neighbor_patient_id.nunique().eq(5).all()
          and n.map(d.label).eq(links.neighbor_label).all(),"患者、近邻折号或标签不符")
    prev=read(source/"method_scores.csv")
    prev=prev[(prev.fold==0)&(prev.method=="texture_raw")]
    check(len(prev)==1,"找不到原始纹理基准")
    return d.reset_index(),source,v,prev.iloc[0]


def features(d):
    # 任意附加分数都用同一固定变换，不从留出患者估计均值或标准差。
    p=d[AUX].to_numpy(dtype=float)
    p=np.clip(p,1e-8,1-1e-8)
    return np.clip(np.log(p)-np.log1p(-p),-LOGIT_CAP,LOGIT_CAP)/LOGIT_CAP


def adjust(t,shift):
    # logit(p)=1*logit(t)+beta*x。等价的稳定形式，保留原始概率 0、1 和零修正。
    odds=np.exp(shift)
    prob=t*odds/(1+t*np.expm1(shift))
    return np.where((t==0)|(t==1)|(shift==0),t,prob)


def fit(t,x,y,w):
    # 每一行是一轮训练权重。求加权负对数似然加 L2 正则的单参数最小值。
    # 无截距，0 <= beta <= 0.5。beta=0 可完全保留原始纹理分数。
    check((w.sum(axis=1)>0).all(),"拟合集为空")
    b=np.zeros((len(w),len(AUX)))
    for _ in range(25):
        prob=adjust(t[None,:,None],b[:,None,:]*x[None,:,:])
        grad=np.einsum("bi,bij,ij->bj",w,prob-y[None,:,None],x)+PENALTY*b
        hess=np.einsum("bi,bij,ij->bj",w,prob*(1-prob),x*x)+PENALTY
        updated=np.clip(b-grad/hess,0,MAX_SHIFT)
        if np.max(np.abs(updated-b))<1e-10:
            check(np.isfinite(updated).all(),"系数存在无效值")
            return updated
        b=updated
    raise RuntimeError("限幅拟合未收敛")


def independent(t,x,y):
    # 独立二分求根，核对原始样本的拟合参数。
    lo=np.zeros(len(AUX))
    hi=np.full(len(AUX),MAX_SHIFT)
    for _ in range(45):
        mid=(lo+hi)/2
        residual=adjust(t[:,None],mid*x)-y[:,None]
        g=(residual*x).sum(axis=0)+PENALTY*mid
        lo=np.where(g<0,mid,lo)
        hi=np.where(g<0,hi,mid)
    return (lo+hi)/2


def prepare(d):
    # 每个原始折内，按患者 ID 排序后固定随机分 5 组。划分不接触标签。
    rng=np.random.default_rng(SEED)
    d=d.copy()
    d["block"]=0
    plans=[]
    for f in FOLDS:
        g=d[d.heldout_fold==f]
        patients,ids=np.unique(g.patient_id.to_numpy(),return_inverse=True)
        assignment=np.empty(len(patients),dtype=int)
        assignment[rng.permutation(len(patients))]=np.arange(len(patients))%BLOCKS+1
        block=assignment[ids]
        d.loc[g.index,"block"]=block
        y=g.label.to_numpy(dtype=int)
        pos,neg=[np.flatnonzero(y==k) for k in (1,0)]
        i,j=np.repeat(pos,len(neg)),np.tile(neg,len(pos))
        groups=[]
        one=np.zeros(len(g),dtype=int)
        twice=np.zeros(len(i),dtype=int)
        for a in range(1,BLOCKS+1):
            for b in range(a,BLOCKS+1):
                held=(block==a)|(block==b)
                tr=np.flatnonzero(~held)
                test=np.flatnonzero(held)
                # 拟合时排除两侧患者的整个分组。同组配对时只排除一个组。
                use=np.flatnonzero((np.minimum(block[i],block[j])==a)&(np.maximum(block[i],block[j])==b))
                if a==b:
                    one[test]+=1
                twice[use]+=1
                check(set(ids[test]).isdisjoint(ids[tr]) and len(np.unique(y[tr]))==2
                      and held[i[use]].all() and held[j[use]].all(),"拟合患者与待评分病例交叉")
                groups.append((a,b,tr,test,use))
        check((one==1).all() and (twice==1).all(),"每个结节和结节对必须恰好评分一次")
        plans.append(dict(fold=f,idx=g.index.to_numpy(),ids=ids,patients=patients,block=block,
                          y=y,t=g.texture.to_numpy(float),x=features(g),i=i,j=j,groups=groups))
    check(d.groupby("patient_id").block.nunique().eq(1).all()
          and sum(len(g["i"]) for g in plans)==17327,"同折配对或分组失败")
    return d,plans


def concordance(a,b):
    return (a>b).astype(float)+.5*(a==b)


def evaluate(g,counts,details=False):
    # Brier 用单组留出概率。比较排序时同一对的两个结节必须共享一个拟合器。
    ids,y,t,x,i,j=[g[k] for k in ["ids","y","t","x","i","j"]]
    w=counts[:,ids].astype(float)
    check(np.all(w>=0) and np.all(w.sum(axis=1)>0),"患者权重无效")
    r=len(counts)
    prob=np.full((r,len(t),4),np.nan)
    prob[:,:,0]=t
    score=np.full((r,len(i),4),np.nan)
    score[:,:,0]=concordance(t[i],t[j])
    fits=[]
    if details:
        check(r==1 and np.all(counts==1),"原始训练权重错误")
        pair_m=np.empty((len(i),4))
        pair_b=np.empty_like(pair_m)
        which=np.empty(len(i),dtype=object)
    for a,b,tr,test,use in g["groups"]:
        co=fit(t[tr],x[tr],y[tr],w[:,tr])
        if details:
            ref=independent(t[tr],x[tr],y[tr])
            check(np.allclose(co[0],ref,rtol=0,atol=1e-8),"系数独立重算不符")
            key=f"F{g['fold']}_G{a}_{b}"
            record=dict(fit_id=key,heldout_fold=g["fold"],group_a=a,group_b=b,
                        fit_patients=len(np.unique(ids[tr])),fit_nodules=len(tr),
                        excluded_patients=len(np.unique(ids[test])),excluded_nodules=len(test),
                        pairs=len(use),for_brier=int(a==b),texture_weight=1.0,intercept=0.0)
            for k,name in enumerate(AUX):
                record["beta_"+name]=co[0,k]
            fits.append(record)
            which[use]=key
        if a==b:
            prob[:,test,1:]=adjust(t[test,None],co[:,None,:]*x[test])
        if len(use):
            # 先给每个结节评分，避免在每个配对上重复计算指数。
            all_p=adjust(t[:,None],co[:,None,:]*x)
            left,right=all_p[:,i[use],:],all_p[:,j[use],:]
            score[:,use,1:]=concordance(left,right)
            if details:
                pair_m[use]=np.column_stack([t[i[use]],left[0]])
                pair_b[use]=np.column_stack([t[j[use]],right[0]])
    check(np.isfinite(prob).all() and np.isfinite(score).all(),"有未覆盖的预测")
    # 整位患者重采样，包含该患者全部结节。病例对权重等于两侧患者次数之积。
    pair_w=w[:,i]*w[:,j]
    num=np.einsum("bi,bij->bj",pair_w,score)
    den=pair_w.sum(axis=1)
    loss=np.einsum("bi,bij->bj",w,(prob-y[None,:,None])**2)
    if details:
        return prob[0],pair_m,pair_b,which,fits
    return num,den,loss,w.sum(axis=1)


def via_rank(y,score):
    y=np.asarray(y,dtype=int)
    m=int(y.sum())
    check(0<m<len(y),"缺少正类或负类")
    ranks=pd.Series(np.asarray(score)).rank(method="average").to_numpy()
    return (ranks[y==1].sum()-m*(m+1)/2)/(m*(len(y)-m))


def point(d,plans,previous):
    pred=d.copy()
    for model in NAMES:
        pred[model]=np.nan
    tables=[]
    fit_records=[]
    for g in plans:
        f=g["fold"]
        idx=g["idx"]
        p,pm,pb,fit_id,records=evaluate(g,np.ones((1,len(g["patients"])),dtype=int),True)
        fit_records.extend(records)
        pred.loc[idx,NAMES]=p
        i,j=idx[g["i"]],idx[g["j"]]
        df=pd.DataFrame(dict(heldout_fold=f,M_id=d.nodule_id.to_numpy()[i],B_id=d.nodule_id.to_numpy()[j],
                             fit_id=fit_id,same_patient=d.patient_id.to_numpy()[i]==d.patient_id.to_numpy()[j]))
        for k,model in enumerate(NAMES):
            df[model+"_M"]=pm[:,k]
            df[model+"_B"]=pb[:,k]
            df[model]=concordance(pm[:,k],pb[:,k])
        tables.append(df)
        print(f"[2/5] 原折 {f}/5，已核验 {len(fit_records)} 套留组划分，"
              f"累计 {sum(len(z) for z in tables):,} 对结节",flush=True)
    pairs=pd.concat(tables,ignore_index=True)
    fits=pd.DataFrame(fit_records)
    check(len(fits)==75 and fits.fit_id.is_unique and fits.for_brier.sum()==25 and
          not pairs.duplicated(["M_id","B_id"]).any() and len(pairs)==17327,"配对或拟合次数不符")
    stats=measure(pred,pairs)
    base=stats.query("fold==0 and method=='texture_raw'").iloc[0]
    check(abs(base.within_auc-previous.within_auc)<1e-10 and abs(base.brier-previous.brier)<1e-10
          and base.pairs==previous.pairs, "原始纹理基线与 Step15-8 不符")
    return pred,pairs,fits,stats


def measure(d,pairs):
    rows=[]
    for f in [0]+FOLDS:
        part=d if not f else d[d.heldout_fold==f]
        sub=pairs if not f else pairs[pairs.heldout_fold==f]
        y=part.label.to_numpy()
        for model in NAMES:
            p=part[model].to_numpy()
            ok=p>=.5
            tp=int((ok & (y==1)).sum())
            tn=int((~ok & (y==0)).sum())
            rows.append(dict(fold=f,method=model,patients=part.patient_id.nunique(),nodules=len(part),
                             pairs=len(sub),within_auc=sub[model].mean(),brier=np.mean((p-y)**2),
                             accuracy=(tp+tn)/len(y),recall_M=tp/y.sum(),specificity_B=tn/(len(y)-y.sum()),
                             TN=tn,FP=int(len(y)-y.sum()-tn),FN=int(y.sum()-tp),TP=tp))
    return pd.DataFrame(rows)

def bootstrap(plans,start):
    rng=np.random.default_rng(SEED)
    by_fold=[]
    for g in plans:
        m=len(g["patients"])
        by_fold.append(rng.multinomial(m,np.full(m,1./m),size=BOOT))
    chunks=[]
    begin=time.monotonic()
    for left in range(0,BOOT,BATCH):
        stop=min(BOOT,left+BATCH)
        size=stop-left
        credit=np.zeros((size,4))
        squared=np.zeros_like(credit)
        pairs=np.zeros(size)
        nodules=np.zeros(size)
        for g,counts in zip(plans,by_fold):
            freq=counts[left:stop]
            check((freq.sum(axis=1)==len(g["patients"])).all(),"患者抽样计数异常")
            num,den,loss,total=evaluate(g,freq)
            credit+=num
            pairs+=den
            squared+=loss
            nodules+=total
        check((pairs>0).all() and (nodules>0).all(),"抽样分母为零")
        block=dict(draw=np.arange(left+1,stop+1),pairs=pairs.astype(int),nodules=nodules.astype(int))
        for k,m in enumerate(NAMES):
            block["within_auc__"+m]=credit[:,k]/pairs
            block["brier__"+m]=squared[:,k]/nodules
        chunks.append(pd.DataFrame(block))
        if left==0 or left//200!=stop//200 or stop==BOOT:
            took=time.monotonic()-begin
            print(f"[3/5] 按患者重采样并重拟合 {stop}/{BOOT}，总耗时 {time.monotonic()-start:.1f} 秒，"
                  f"预计剩余 {took*(BOOT-stop)/stop:.1f} 秒",flush=True)
    bt=pd.concat(chunks,ignore_index=True)
    check(len(bt)==BOOT and np.isfinite(bt.to_numpy()).all(),"抽样结果异常")
    return bt


def paired(draws,metric,a,b):
    # 正值一律代表前者改善。AUC 越大越好，Brier 越小越好。
    raw=draws[metric+"__"+a]-draws[metric+"__"+b]
    return -raw if metric=="brier" else raw


def compare(stats,boot):
    rows,folds=[],[]
    overall=stats[stats.fold==0].set_index("method")
    subset={f:stats[stats.fold==f].set_index("method") for f in FOLDS}
    for model,ref in TESTS:
        for metric,den in [("within_auc","pairs"),("brier","nodules")]:
            sign=1 if metric=="within_auc" else -1
            base=overall.loc[ref,metric]
            score=overall.loc[model,metric]
            improvement=sign*(score-base)
            diffs=[]
            sizes=[]
            for f,g in subset.items():
                diffs.append(sign*(g.loc[model,metric]-g.loc[ref,metric]))
                sizes.append(g.loc[model,den])
            check(abs(improvement-np.average(diffs,weights=sizes))<1e-12,"逐折加权与总体不一致")
            omitted=[]
            for k,f in enumerate(FOLDS):
                idx=np.arange(len(FOLDS))!=k
                om=np.average(np.array(diffs)[idx],weights=np.array(sizes)[idx])
                omitted.append(om)
                folds.append(dict(fold=f,method=model,reference=ref,metric=metric,
                                  method_score=subset[f].loc[model,metric],reference_score=subset[f].loc[ref,metric],
                                  improvement=diffs[k],omit_delta=om))
            changes=paired(boot,metric,model,ref)
            low,high=np.percentile(changes,[2.5,97.5])
            rows.append(dict(method=model,reference=ref,metric=metric,method_score=score,
                             reference_score=base,improvement=improvement,ci_low=low,ci_high=high,
                             positive_folds=sum(x>1e-12 for x in diffs),omit_min=min(omitted),omit_max=max(omitted),
                             bootstrap_median=changes.median(),estimate_inside_ci=bool(low<=improvement<=high),
                             valid_boot=int(changes.count())))
    return pd.DataFrame(rows),pd.DataFrame(folds)


def graph(dest,primary):
    fig,ax=plt.subplots(1,2,figsize=(11,4.4))
    labels=["vs raw texture","vs texture + CT","vs texture + fusion"]
    for a,key,title in zip(ax,["within_auc","brier"],["Same-fold AUC gain","Brier error reduction"]):
        for j,r in enumerate(primary[primary.metric==key].itertuples()):
            a.plot([r.ci_low,r.ci_high],[j,j],lw=2,color="#0f6b6d")
            a.scatter(r.improvement,j,s=42,color="#bb472b",zorder=3)
        a.axvline(0,color="grey",ls="--")
        a.set_yticks(range(3),labels)
        a.set_ylim(2.6,-.6)
        a.set_title(title)
        a.set_xlabel("Positive favors texture + TGRA")
    fig.suptitle("Fixed texture offset | paired 95% patient intervals")
    fig.tight_layout()
    path=dest/"paired_gain.png"
    fig.savefig(path,dpi=180,bbox_inches="tight")
    plt.close(fig)
    check(plt.imread(path).std()>.001,"图像回读失败")


def verify(dest,tables):
    def back(name):
        return pd.read_csv(dest/(name+".csv"),encoding="utf-8-sig")
    for name,frame in tables.items():
        frame=frame.reset_index(drop=True)
        frame.to_csv(dest/(name+".csv"),index=False,encoding="utf-8-sig")
        pd.testing.assert_frame_equal(frame,back(name),check_dtype=False,rtol=1e-10,atol=1e-12)
    d,p,coeff,bt=map(back,["predictions","pair_predictions","fits","bootstrap"])
    check(len(bt)==BOOT and bt.draw.is_unique and d.nodule_id.is_unique
          and d.groupby("patient_id").block.nunique().eq(1).all()
          and len(coeff)==75 and coeff.fit_id.is_unique
          and coeff.texture_weight.eq(1).all() and coeff.intercept.eq(0).all()
          and all(coeff["beta_"+k].between(0,MAX_SHIFT).all() for k in AUX),"模型参数或患者覆盖异常")
    indexed_d=d.set_index("nodule_id")
    check(len(p)==17327 and not p.duplicated(["M_id","B_id"]).any()
          and p.M_id.map(indexed_d.label).eq(1).all() and p.B_id.map(indexed_d.label).eq(0).all()
          and p.M_id.map(indexed_d.heldout_fold).eq(p.heldout_fold).all()
          and p.B_id.map(indexed_d.heldout_fold).eq(p.heldout_fold).all(),"高低结节配对异常")
    # 从 CSV 独立验证比较双方使用同一模型、修正系数和留出组。
    low=np.minimum(p.M_id.map(indexed_d.block),p.B_id.map(indexed_d.block))
    high=np.maximum(p.M_id.map(indexed_d.block),p.B_id.map(indexed_d.block))
    fitted=coeff.set_index("fit_id").loc[p.fit_id].reset_index()
    check(fitted.group_a.eq(low).all() and fitted.group_b.eq(high).all()
          and fitted.heldout_fold.eq(p.heldout_fold).all(),"同对结节未共享同一拟合模型")
    diag=coeff[coeff.group_a==coeff.group_b].set_index(["heldout_fold","group_a"])
    one=diag.loc[pd.MultiIndex.from_arrays([d.heldout_fold,d.block])].reset_index()
    for items,co,ending in [(d,one,""),(indexed_d.loc[p.M_id],fitted,"_M"),(indexed_d.loc[p.B_id],fitted,"_B")]:
        table=d if ending=="" else p
        t=items.texture.to_numpy()
        check(np.allclose(table["texture_raw"+ending],t,atol=1e-12,rtol=0),"纹理原分数改变")
        x=features(items)
        for j,model in enumerate(AUX):
            updated=adjust(t,x[:,j]*co["beta_"+model].to_numpy())
            check(np.allclose(updated,table["offset_"+model+ending],atol=1e-10,rtol=0)
                  and np.max(np.abs(updated-t))<=np.tanh(MAX_SHIFT/4)+1e-10,"修正量或概率复算失败")
    stats=back("method_scores")
    for r in stats.itertuples():
        tag=r.method
        scores=concordance(p[tag+"_M"].to_numpy(),p[tag+"_B"].to_numpy())
        check(np.array_equal(scores,p[tag]) and abs(scores.mean()-r.within_auc)<1e-12
              and abs(((d[tag]-d.label)**2).mean()-r.brier)<1e-12
              and abs(((d[tag]>=.5)==d.label).mean()-r.accuracy)<1e-12,"AUC、Brier 或分类回读失败")
    for r in back("comparisons").itertuples():
        vals=paired(bt,r.metric,r.method,r.reference)
        check(np.allclose(np.percentile(vals,[2.5,97.5]),[r.ci_low,r.ci_high],atol=1e-10,rtol=0)
              and abs(r.improvement-(r.method_score-r.reference_score)*(-1 if r.metric=="brier" else 1))<1e-10,
              "配对区间或方向异常")
    return back("primary")


def main():
    start=time.monotonic()
    dest=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True,exist_ok=False)
    report=dict(status="running",experiment="Step15-9",scope="train_oof",seed=SEED,bootstrap=BOOT,
                penalty=PENALTY,max_shift=MAX_SHIFT,logit_cap=LOGIT_CAP,blocks=BLOCKS,
                baseline="texture_raw; probability unchanged",
                equation="logit(texture) + beta * clip(logit(aux), -4, 4)/4. Fixed intercept 0 and texture slope 1.",
                fit="sum logistic NLL plus 0.5*penalty*beta**2. beta in [0,0.5]. No tuning.",
                primary="Brier improvement of offset_TGRA over texture_raw; within_auc ranking check",
                brier="nodule mean from one held-out block in original fold",
                within_auc="same-fold pairs, both blocks omitted jointly for each pair, ties count half",
                improvement="AUC method minus reference; Brier reference minus method; positive favors method",
                uncertainty="patient bootstrap within fold, shared draws, fixed OOF and blocks, refit all corrections",
                interpretation="Exploratory; no external validation. Unadjusted percentile intervals conditional on base OOF.",
                versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__))
    def save():
        report["elapsed_seconds"]=round(time.monotonic()-start,3)
        path=dest/"audit.json"
        path.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        check(load(path)==report,"审核报告回读失败")

    print(f"输出目录 {dest}。预计 15 秒至 5 分钟，随 CPU 而变化。",flush=True)
    try:
        print("[1/5] 读取历史训练集折外分数，核对输入版本、患者和检索库",flush=True)
        d,source,versions,prev=inputs()
        report.update(source=str(source),input_sha256={str(k):v for k,v in versions.items()})
        print("[2/5] 组内按患者留出，独立回算参数，结节对共享同一模型",flush=True)
        d,plans=prepare(d)
        pred,pairs,fits,stats=point(d,plans,prev)
        print("[3/5] 每轮按患者复制结节，重新估计三种修正系数",flush=True)
        bt=bootstrap(plans,start)
        summary,byfold=compare(stats,bt)
        primary=summary[summary.method=="offset_TGRA"].copy()
        print("[4/5] 生成配对区间、逐折收益和总图",flush=True)
        graph(dest,primary)
        blocks=d.groupby(["heldout_fold","block"]).agg(patients=("patient_id","nunique"),
                          nodules=("nodule_id","size"),M=("label","sum")).reset_index()
        blocks["B"]=blocks.nodules-blocks.M
        tables=dict(primary=primary,comparisons=summary,method_scores=stats[stats.fold==0],
                    folds=stats[stats.fold>0],fold_differences=byfold,patient_blocks=blocks,
                    predictions=pred,pair_predictions=pairs,fits=fits,bootstrap=bt)
        print("[5/5] 回读各表，复算留出组、逐对排序、概率误差和置信区间",flush=True)
        final=verify(dest,tables)
        check(all(sha(p)==old for p,old in versions.items()),"运行中输入文件变化")
        report.update(status="passed",nodules=len(d),patients=d.patient_id.nunique(),pairs=len(pairs),
                      patient_overlap=0,model_fits=len(fits)*3,rows={k:len(t) for k,t in tables.items()},
                      primary_results=final.to_dict("records"))
        save()
        print("improvement 为正代表加入 TGRA 比对照好。within_auc 使用同一拟合模型对每对结节打分。")
        print(final.round(6).to_string(index=False))
        print(stats[stats.fold==0].round(6).to_string(index=False))
        if not final.estimate_inside_ci.all():
            print("提示：有点估计落在百分位区间之外，请核对 bootstrap_median 及重采样分布。")
        print(f"审核通过，耗时 {time.monotonic()-start:.1f} 秒。结果目录 {dest}")
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        save()
        print(f"审核失败，详见 {dest/'audit.json'}")
        raise


if __name__=="__main__":
    main()
