r"""Step15-8 纯纹理基线上的增量价值，PyCharm 独立运行。
依赖 numpy、pandas、matplotlib。只读取训练集折外数据，不训练 3D 网络。
M=1 为高可疑评分，B=0 为低可疑评分。只在同一原留出折中拟合、留出患者和配对。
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
OUTPUT = ROOT / "step15" / "8_texture_increment"
RUN7 = None  # 如果有多次审核通过的 Step15-7，可填 Path(r"H:\...\运行时间戳")
BOOT = 2000
SEED = 42
BATCH = 12
PENALTY = 5.0   # 固定：训练集负对数似然之和 + 0.5*PENALTY*标准化斜率平方和
EPS = 1e-6
FOLDS = [1,2,3,4,5]
EXTRA = ["CT","fusion","TGRA"]
RAW = ["texture"] + EXTRA
FITTED = ["texture_cal"] + ["texture_"+m for m in EXTRA]
METHODS = ["texture_raw"]+FITTED
COMPARISONS = [
    ("texture_TGRA","texture_cal"),
    ("texture_TGRA","texture_CT"),
    ("texture_TGRA","texture_fusion"),
    ("texture_TGRA","texture_raw"),
    ("texture_CT","texture_cal"),
    ("texture_fusion","texture_cal"),
    ("texture_cal","texture_raw"),
    ("texture_CT","texture_raw"),
    ("texture_fusion","texture_raw"),
]
METRICS = ["within_auc","brier","pooled_auc"]
KEYS = ["patient_id","label","heldout_fold"]


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(path,encoding="utf-8-sig",keep_default_na=False)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def indexed(path):
    table = read(path).set_index("nodule_id").sort_index()
    require(table.index.is_unique and table.index.to_series().ne("").all(), f"结节 ID 重复或缺失 {path}")
    return table


def align(d,t,name):
    require(d.index.equals(t.index),f"{name} 结节 ID 集合不同")
    for col in KEYS:
        require(d[col].eq(t[col]).all(),f"{name} 的 {col} 不一致")


def inputs():
    source = RUN7
    if not source:
        options = [p.parent for p in (ROOT/"step15"/"7_unanimous_ranking").glob("*/audit.json")
                   if load(p).get("status")=="passed" and load(p).get("scope")=="train_oof"]
        require(len(options)==1,f"请在顶部手动填写 RUN7，候选目录 {options}")
        source = options[0]
    source = Path(source)
    a = load(source/"audit.json")
    require(a["status"]=="passed" and a["scope"]=="train_oof" and a["patients"]==370
            and a["nodules"]==589 and a["pairs"]==17327,"Step15-7 审核或数据规模不符")
    versions = {Path(p):h for p,h in a["input_sha256"].items()}
    for path,old in versions.items():
        require(sha(path)==old,f"上游文件在 Step15-7 审核后发生改变 {path}")
    for name in ("audit.json","predictions.csv","method_scores.csv"):
        versions[source/name]=sha(source/name)

    def locate(name,step=None):
        cand = [p for p in versions if p.name==name and
                (step is None or any(folder.startswith(f"step{step}_") for folder in p.parts))]
        require(len(cand)==1,f"无法唯一定位 {name}，步骤 {step}，候选 {cand}")
        return cand[0]

    d = indexed(source/"predictions.csv")
    require(len(d)==589 and d.patient_id.nunique()==370 and d.patient_id.ne("").all()
            and set(d.heldout_fold)==set(FOLDS) and set(d.label)=={0,1} and d.label.sum()==285
            and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
            and d.groupby("heldout_fold").label.nunique().eq(2).all(), "标签或患者分折异常")
    first = load(locate("cases.csv").parent/"audit.json")
    require(first["status"]=="passed","Step15-1 未通过")
    files = {k:Path(first["inputs"][k]) for k in ["train","oof","links","folds"]}
    for k,path in files.items():
        require(versions.get(path)==first["sha256"][k],f"审核输入版本不同 {k}")
    tr = indexed(files["train"])
    require(tr.index.equals(d.index) and tr.patient_id.eq(d.patient_id).all() and tr.split.eq("train").all()
            and tr.label.eq(d.label).all(),"训练清单不一致")
    for model,k in [("CT",5),("texture",6),("fusion",7),("TGRA",11)]:
        path = files["oof"] if k==11 else locate("oof_predictions.csv",k)
        folds = files["folds"] if k==11 else locate("patient_folds.csv",k)
        pred = indexed(path)
        align(d,pred,model)
        pf = read(folds).set_index("patient_id")
        require(pf.index.is_unique and set(pf.index)==set(d.patient_id)
                and d.patient_id.map(pf.heldout_fold).eq(d.heldout_fold).all(),f"{model} 分折不符")
        require(d[model].between(0,1).all() and np.allclose(d[model],pred.probability_M,rtol=0,atol=1e-12),
                f"{model} 预测概率复核失败")
    links=read(files["links"])
    q,n=links.query_nodule_id,links.neighbor_nodule_id
    require(len(links)==5*len(d) and set(q)==set(d.index) and n.isin(d.index).all()
            and q.map(d.patient_id).eq(links.query_patient_id).all()
            and n.map(d.patient_id).eq(links.neighbor_patient_id).all()
            and q.map(d.heldout_fold).eq(links.heldout_fold).all()
            and n.map(d.heldout_fold).ne(links.heldout_fold).all()
            and links.groupby(q).neighbor_patient_id.nunique().eq(5).all()
            and n.map(d.label).eq(links.neighbor_label).all(),"检索分折、患者或标签不符")
    prev=read(source/"method_scores.csv")
    prev=prev[(prev.scope=="canonical") & (prev.group=="all")].set_index("method")
    require(prev.index.is_unique and set(RAW).issubset(prev.index),"Step15-7 缺少原始模型")
    print(f"[1/5] 370 位患者、589 个结节、{len(links)} 条近邻，四个模型逐例对齐",flush=True)
    return d.reset_index()[["nodule_id"]+KEYS+RAW],prev,source,versions


def sigmoid(z):
    return 1/(1+np.exp(-np.clip(z,-40.,40.)))


def logit(p):
    p=np.clip(p,EPS,1-EPS)
    return np.log(p)-np.log1p(-p)


def design(x,w):
    # w 每行为一个拟合集的结节权重，留出患者的所有结节始终为零。
    count=w.sum(axis=1,keepdims=True)
    require(np.all(count>0),"留出后无拟合病例")
    avg=np.einsum("bn,nk->bk",w,x)/count
    centered=x[None,:,:]-avg[:,None,:]
    scale=np.sqrt(np.einsum("bn,bnk,bnk->bk",w,centered,centered)/count)
    scale[scale<1e-8]=1.
    z=centered/scale[:,None,:]
    return np.concatenate([np.ones((*z.shape[:2],1)),z],axis=2),avg,scale


def logistic(x,y,w):
    # 逐行是一个独立的留出拟合，牛顿法批量实现。截距不惩罚。
    z,avg,scale=design(x,w)
    k=z.shape[-1]
    penalty=np.full(k,PENALTY)
    penalty[0]=0
    beta=np.zeros((len(w),k))
    n1=w@y
    n0=w.sum(axis=1)-n1
    require(np.all((n1>0)&(n0>0)),"拟合子集缺少某一类标签")
    beta[:,0]=np.log(n1/n0)
    # 每次迭代由训练样本计算梯度和 Hessian；极端情况下独立回溯步长。
    for iteration in range(50):
        eta=np.einsum("bnk,bk->bn",z,beta)
        pr=sigmoid(eta)
        grad=np.einsum("bnk,bn->bk",z,w*(pr-y))+penalty*beta
        if np.max(np.abs(grad))<1e-7:
            break
        h=np.einsum("bnk,bnl,bn->bkl",z,z,w*pr*(1-pr))
        h+=np.diag(penalty)
        change=np.linalg.solve(h,grad[...,None])[...,0]
        big=np.abs(change).max(axis=1)>1
        if big.any():
            def loss(coef):
                logits=np.einsum("bnk,bk->bn",z[big],coef)
                return (w[big]*(np.logaddexp(0.,logits)-y*logits)).sum(axis=1)+.5*(penalty*coef**2).sum(axis=1)
            b0=beta[big]
            step=change[big]
            old=loss(b0)
            for _ in range(30):
                bad=loss(b0-step)>old+1e-10
                if not bad.any():
                    break
                step[bad]*=.5
            change[big]=step
        beta-=change
    else:
        raise RuntimeError("逻辑回归迭代未收敛，请查看输入概率或样本分布")
    require(np.isfinite(beta).all(),"拟合产生非有限系数")
    return beta,avg,scale


def prepare(part):
    patients,ids=np.unique(part.patient_id.to_numpy(),return_inverse=True)
    y=part.label.to_numpy(dtype=float)
    x=logit(part[RAW].to_numpy(dtype=float))
    return patients,ids,y,x


def predict(pack,counts,record=False):
    # 行为重采样轮，列为患者。留出前删除被留出患者的所有副本。
    patients,ids,y,x=pack
    r,m=counts.shape
    require(m==len(patients) and (counts>=0).all(),"重采样维度异常")
    draw,held=np.nonzero(counts)
    w=counts[draw[:,None],ids[None,:]].astype(float)
    w[held[:,None]==ids[None,:]]=0
    require((w[held[:,None]==ids[None,:]]==0).all(),"患者出现在自身拟合集")
    loc=np.full((r,m),-1,dtype=int)
    loc[draw,held]=np.arange(len(draw))
    active=counts[:,ids]>0
    b,row=np.nonzero(active)
    fit_idx=loc[b,ids[row]]
    require((fit_idx>=0).all() and np.array_equal(held[fit_idx],ids[row]),"预测患者对齐错误")
    pred=np.full((r,len(ids),len(METHODS)),np.nan)
    pred[:,:,0]=0. # 由调用者填入未处理的原始纹理概率
    records=[]
    for col,method in enumerate(FITTED,1):
        keys=[0] if col==1 else [0,col-1]
        xx=x[:,keys]
        coef,avg,scale=logistic(xx,y,w)
        test=(xx[row]-avg[fit_idx])/scale[fit_idx]
        value=coef[fit_idx,0]+(coef[fit_idx,1:]*test).sum(axis=1)
        pred[b,row,col]=sigmoid(value)
        if record:
            require(r==1 and np.all(counts==1),"系数仅保存原始样本")
            for h,pid in enumerate(patients):
                train=ids!=h
                require(np.array_equal(w[h].astype(bool),train),"同折患者排除错误")
                info=dict(patient_id=pid,method=method,fit_patients=m-1,fit_nodules=int(train.sum()),
                          fit_M=int(y[train].sum()),test_nodules=int((~train).sum()),intercept=coef[h,0])
                for j,k in enumerate(keys):
                    info[RAW[k]+"_mean"]=avg[h,j]
                    info[RAW[k]+"_sd"]=scale[h,j]
                    info[RAW[k]+"_beta"]=coef[h,j+1]
                records.append(info)
    return pred,records


def fold_predictions(d):
    result=d.copy()
    result["texture_raw"]=d.texture
    for m in FITTED:
        result[m]=np.nan
    seen=np.zeros(len(d),dtype=int)
    coeffs=[]
    packs=[]
    for f in FOLDS:
        part=d[d.heldout_fold==f]
        pack=prepare(part)
        patients,ids,y,x=pack
        check_ids=part.patient_id.to_numpy()
        batch,records=predict(pack,np.ones((1,len(patients)),dtype=int),True)
        result.loc[part.index,FITTED]=batch[0,:,1:]
        seen[part.index]+=1
        # 用独立单患者训练切片复算所有标准化参数、拟合的一阶条件和留出预测。
        for info in records:
            pid=info["patient_id"]
            take=check_ids!=pid
            require(pid not in set(check_ids[take]) and take.sum()==info["fit_nodules"],"患者留出异常")
            info["heldout_fold"]=f
            keys=["texture"] if info["method"]=="texture_cal" else ["texture",info["method"][8:]]
            xx=x[:,[RAW.index(key) for key in keys]]
            mu=xx[take].mean(axis=0)
            sd=xx[take].std(axis=0)
            sd[sd<1e-8]=1
            require(np.allclose(mu,[info[k+"_mean"] for k in keys],atol=1e-10,rtol=0)
                    and np.allclose(sd,[info[k+"_sd"] for k in keys],atol=1e-10,rtol=0),
                    "标准化参数复算错误")
            z=(xx-mu)/sd
            slope=np.array([info[key+"_beta"] for key in keys])
            prob=sigmoid(z@slope+info["intercept"])
            res=prob[take]-y[take]
            require(abs(res.sum())<1e-5 and np.abs(z[take].T@res+PENALTY*slope).max()<1e-5
                    and np.allclose(prob[~take],result.loc[part.index[~take],info["method"]],rtol=0,atol=1e-9),
                    f"留出拟合复核失败 {pid}")
        coeffs.extend(records)
        packs.append((part.index.to_numpy(),pack))
        print(f"[2/5] 第 {f}/5 折，已逐位留出 {len(coeffs)//4} 位患者",flush=True)
    coef=pd.DataFrame(coeffs)
    require((seen==1).all() and coef.groupby("patient_id").method.nunique().eq(4).all()
            and len(coef)==4*d.patient_id.nunique() and np.isfinite(result[METHODS].to_numpy()).all(),
            "留出预测覆盖异常")
    return result,coef,packs

def arc(y,prob,w):
    # 同一轮所有模型相同患者权重。高可疑分数大计 1，同分计 0.5。
    pos,neg=np.flatnonzero(y==1),np.flatnonzero(y==0)
    den=w[:,pos].sum(axis=1)*w[:,neg].sum(axis=1)
    diff=prob[:,pos,None,:]-prob[:,None,neg,:]
    value=(diff>0).astype(float)+.5*(diff==0)
    num=np.einsum("bi,bj,bijk->bk",w[:,pos],w[:,neg],value,optimize=False)
    return num,den


def via_rank(y,score):
    rank=pd.Series(score).rank(method="average").to_numpy()
    pos=int(y.sum())
    neg=len(y)-pos
    require(pos*neg>0,"AUC 缺少正负例")
    return (rank[y==1].sum()-.5*pos*(pos+1))/(pos*neg)


def point(d,prev):
    rows=[]
    for f in [0]+FOLDS:
        part=d if not f else d[d.heldout_fold==f]
        y=part.label.to_numpy()
        total=len(part)
        for tag in METHODS+EXTRA:
            scores=part[tag].to_numpy()
            credit=0.
            pairs=0
            for _,g in part.groupby("heldout_fold"):
                labels=g.label.to_numpy()
                z=g[tag].to_numpy()
                pairs_here=int(labels.sum()*(len(g)-labels.sum()))
                num,den=arc(labels,z[None,:,None],np.ones((1,len(g))))
                require(den[0]==pairs_here and abs(num[0,0]/den[0]-via_rank(labels,z))<1e-12,
                        f"AUC 独立复算失败 {tag} {f}")
                credit+=num[0,0]
                pairs+=pairs_here
            area=credit/pairs
            if f==0 and tag in ["texture_raw"]+EXTRA:
                key="texture" if tag=="texture_raw" else tag
                require(abs(area-prev.loc[key,"score"])<1e-10 and pairs==prev.loc[key,"pairs"],
                        f"{tag} 与 Step15-7 不符")
            pred=(scores>=.5)
            tp=int((pred & (y==1)).sum())
            tn=int((~pred & (y==0)).sum())
            rows.append(dict(fold=f,method=tag,nodules=total,patients=part.patient_id.nunique(),pairs=pairs,
                             within_auc=float(area),pooled_auc=float(via_rank(y,scores)),
                             brier=float(np.mean((scores-y)**2)),accuracy=(tn+tp)/total,
                             recall_M=tp/y.sum(),specificity_B=tn/(total-y.sum()),
                             TN=tn,FP=int(total-y.sum()-tn),FN=int(y.sum()-tp),TP=tp))
    return pd.DataFrame(rows)


def weighted_auc(y,scores,w):
    # 合并折的次要 AUC。先按概率排序，用平均秩处理完全相同的预测值。
    idx=np.argsort(scores,kind="stable")
    last=np.r_[np.diff(scores[idx])!=0,True]
    c1=np.cumsum(w[idx]*y[idx])[last]
    c0=np.cumsum(w[idx]*(1-y[idx]))[last]
    pos=np.diff(np.r_[0.,c1])
    neg=np.diff(np.r_[0.,c0])
    return float((pos@(c0-.5*neg))/(c1[-1]*c0[-1]))


def bootstrap(d,packs,start):
    # 同一位患者所有结节共享抽样次数。先按折抽患者，模型间共用抽样。
    rng=np.random.default_rng(SEED)
    by_fold=[]
    for indices,pack in packs:
        m=len(pack[0])
        by_fold.append(rng.multinomial(m,np.full(m,1/m),size=BOOT))
    labels=d.label.to_numpy(dtype=int)
    raw=d.texture.to_numpy()
    chunks=[]
    begin=time.monotonic()
    for left in range(0,BOOT,BATCH):
        stop=min(BOOT,left+BATCH)
        size=stop-left
        pred=np.zeros((size,len(d),len(METHODS)))
        wt=np.zeros((size,len(d)))
        correct=np.zeros((size,len(METHODS)))
        den=np.zeros(size)
        for (ind,pack),all_counts in zip(packs,by_fold):
            counts=all_counts[left:stop]
            patients,ids,y,x=pack
            # 留出患者若抽中多次，拟合阶段同时去除全部副本。每次重新估计缩放量和回归系数。
            scores,_=predict(pack,counts)
            scores[:,:,0]=raw[ind]
            weights=counts[:,ids].astype(float)
            require(np.isfinite(scores[weights>0]).all(),"患者重采样后出现无效预测")
            scores[weights==0]=0
            pred[:,ind]=scores
            wt[:,ind]=weights
            num,pairs=arc(y,scores,weights)
            correct+=num
            den+=pairs
        require((den>0).all() and (wt.sum(axis=1)>0).all(),"抽样缺少有效配对")
        mse=(wt[:,:,None]*(pred-labels[None,:,None])**2).sum(axis=1)/wt.sum(axis=1,keepdims=True)
        chunk={"draw":np.arange(left+1,stop+1),"pairs":den.astype(int)}
        for j,name in enumerate(METHODS):
            chunk["within_auc__"+name]=correct[:,j]/den
            chunk["brier__"+name]=mse[:,j]
            chunk["pooled_auc__"+name]=[weighted_auc(labels,pred[b,:,j],wt[b]) for b in range(size)]
        chunks.append(pd.DataFrame(chunk))
        if left==0 or stop//100!=left//100 or stop==BOOT:
            took=time.monotonic()-begin
            print(f"[3/5] 已重拟合抽样 {stop}/{BOOT}，总耗时 {time.monotonic()-start:.1f} 秒，"
                  f"预计剩余 {took*(BOOT-stop)/stop:.1f} 秒",flush=True)
    bt=pd.concat(chunks,ignore_index=True)
    require(len(bt)==BOOT and np.isfinite(bt.to_numpy()).all(),"重采样轮数或数值不正确")
    return bt


def paired_diff(bt,metric,plus,ref):
    # 所有 improvement 都是越大越好。Brier 取对照减组合。
    change=bt[metric+"__"+plus]-bt[metric+"__"+ref]
    return -change if metric=="brier" else change


def summarize(stats,bt):
    overall=stats[stats.fold==0].set_index("method")
    result=[]
    records=[]
    for plus,ref in COMPARISONS:
        for metric in METRICS:
            sign=-1 if metric=="brier" else 1
            lhs,rhs=overall.loc[plus,metric],overall.loc[ref,metric]
            values=paired_diff(bt,metric,plus,ref)
            lo,hi=np.percentile(values,[2.5,97.5])
            delta_f=[]
            for f in FOLDS:
                one=stats[stats.fold==f].set_index("method")
                gain=sign*(one.loc[plus,metric]-one.loc[ref,metric])
                delta_f.append(gain)
                records.append(dict(fold=f,metric=metric,method=plus,reference=ref,
                                    method_score=one.loc[plus,metric],reference_score=one.loc[ref,metric],
                                    improvement=gain))
            result.append(dict(metric=metric,method=plus,reference=ref,method_score=lhs,reference_score=rhs,
                               improvement=sign*(lhs-rhs),ci_low=lo,ci_high=hi,
                               positive_folds=sum(x>0 for x in delta_f),valid_boot=len(values)))
    return pd.DataFrame(result),pd.DataFrame(records)


def draw(dest,primary):
    fig,axes=plt.subplots(1,2,figsize=(11,4.7))
    names=["vs calibrated texture","vs texture + CT","vs texture + fusion","vs raw texture"]
    for ax,metric,title in zip(axes,["within_auc","brier"],["Same-fold AUC gain","Brier error reduction"]):
        rows=primary[primary.metric==metric].reset_index(drop=True)
        for j,row in rows.iterrows():
            ax.plot([row.ci_low,row.ci_high],[j,j],lw=2,color="#216869")
            ax.scatter(row.improvement,j,s=36,color="#b6412d",zorder=3)
        ax.axvline(0,color="gray",ls="--")
        ax.set_yticks(range(4),names)
        ax.set_ylim(3.55,-.55)
        ax.set_title(title)
        ax.set_xlabel("Positive favors texture + TGRA")
    fig.suptitle("Increment over texture | paired 95% patient intervals")
    fig.tight_layout()
    path=dest/"increment.png"
    fig.savefig(path,dpi=180,bbox_inches="tight")
    plt.close(fig)
    require(plt.imread(path).std()>.001,"图像回读失败")


def verify(dest,tables):
    def back(name):
        return pd.read_csv(dest/(name+".csv"),encoding="utf-8-sig")
    for name,g in tables.items():
        g=g.reset_index(drop=True)
        g.to_csv(dest/(name+".csv"),index=False,encoding="utf-8-sig")
        pd.testing.assert_frame_equal(g,back(name),check_dtype=False,rtol=1e-10,atol=1e-12)
    d,coefs,bt=back("predictions"),back("patient_fits"),back("bootstrap")
    require(len(bt)==BOOT and bt.draw.is_unique and d.nodule_id.is_unique
            and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
            and len(coefs)==1480 and not coefs.duplicated(["patient_id","method"]).any(),"回读覆盖异常")
    for row in back("method_scores").itertuples():
        part=d if row.fold==0 else d[d.heldout_fold==row.fold]
        y=part.label.to_numpy()
        scores=part[row.method].to_numpy()
        require(abs(((scores-y)**2).mean()-row.brier)<1e-10
                and abs(via_rank(y,scores)-row.pooled_auc)<1e-10
                and abs(((scores>=.5)==y).mean()-row.accuracy)<1e-10,"分类指标或概率误差复核失败")
        if row.fold==0:
            sub=back("folds")
            sub=sub[sub.method==row.method]
            require(sub.pairs.sum()==17327 and abs(np.average(sub.within_auc,weights=sub.pairs)-row.within_auc)<1e-10,
                    "同折 AUC 加总失败")
    for row in back("comparisons").itertuples():
        gain=(row.method_score-row.reference_score)*(-1 if row.metric=="brier" else 1)
        vals=paired_diff(bt,row.metric,row.method,row.reference)
        require(abs(gain-row.improvement)<1e-10 and np.allclose(np.percentile(vals,[2.5,97.5]),
                [row.ci_low,row.ci_high],atol=1e-10,rtol=0),"收益方向或区间审核失败")
    return back("primary")


def main():
    start=time.monotonic()
    dest=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True,exist_ok=False)
    report=dict(status="running",experiment="Step15-8",scope="train_oof",seed=SEED,bootstrap=BOOT,
                penalty=PENALTY,eps=EPS,folds=FOLDS,features=RAW,
                design="Same original fold, leave out every nodule of one patient, fit on remaining patients",
                estimator="Ridge logistic on train-standardized clipped log-odds. Sum NLL, free intercept.",
                primary="texture_TGRA vs texture_cal; then vs texture_CT and texture_fusion",
                baseline="texture_raw and recalibrated texture_cal",
                within_auc="within-fold concordance weighted by positive-negative pairs, ties worth half",
                pooled_auc="secondary: pooled scores from distinct fits",
                brier="nodule mean square probability error",
                improvement="AUC method minus reference; Brier reference minus method; positive favors method",
                uncertainty="patient bootstrap stratified by fold, refit second-stage only, fixed base OOF",
                interpretation="Exploratory; conditional on historical OOF. Paired 95% percentile intervals, unadjusted.",
                versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__))
    def save():
        report["seconds"]=round(time.monotonic()-start,3)
        path=dest/"audit.json"
        path.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        require(load(path)==report,"审核报告回读不符")

    print(f"输出目录 {dest}。预计 1～12 分钟，随 CPU 和数值库变化。",flush=True)
    try:
        print("[1/5] 核对 Step15-7 输入及患者、近邻、折号",flush=True)
        d,previous,source,versions=inputs()
        report.update(source=str(source),input_sha256={str(k):v for k,v in versions.items()})
        print("[2/5] 同折留一位患者，逐位复核拟合集和模型参数",flush=True)
        detail,coef,packs=fold_predictions(d)
        stats=point(detail,previous)
        print("[3/5] 按患者抽样，每轮两个结局类别共用同一批患者，重新拟合校准和组合模型",flush=True)
        draws=bootstrap(d,packs,start)
        summary,byfold=summarize(stats,draws)
        primary=summary[(summary.method=="texture_TGRA") & summary.metric.isin(["within_auc","brier"])].copy()
        require(len(primary)==8,"主要比较行数不符")
        print("[4/5] 汇总 AUC、Brier 和配对区间，生成图表",flush=True)
        draw(dest,primary)
        tables=dict(primary=primary,comparisons=summary,method_scores=stats[stats.fold==0],
                    folds=stats[stats.fold>0],fold_differences=byfold,predictions=detail,
                    patient_fits=coef,bootstrap=draws)
        print("[5/5] 回读各表、复算各组差值与区间、核查输入版本",flush=True)
        final=verify(dest,tables)
        require(all(sha(p)==old for p,old in versions.items()),"运行过程中上游文件变化")
        report.update(status="passed",patients=d.patient_id.nunique(),nodules=len(d),fits=len(coef),
                      patients_in_own_fit=0,rows={k:len(v) for k,v in tables.items()},
                      primary_results=final.to_dict("records"))
        save()
        print("主要比较：improvement 为正，表示 method 相比 reference 表现改善")
        print(final.round(6).to_string(index=False))
        print(f"审核通过，总耗时 {time.monotonic()-start:.1f} 秒。结果目录 {dest}")
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        save()
        print(f"审核失败，请查看 {dest/'audit.json'}")
        raise


if __name__=="__main__":
    main()
