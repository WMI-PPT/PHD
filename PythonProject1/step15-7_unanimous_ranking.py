r"""Step15-7  全票时细排：五折训练集配对实验，PyCharm 中直接运行。
只读历史 OOF 分数。依赖 numpy、pandas、matplotlib。所有结果写入 H 盘。
正类 M=1 表示评分高可疑，B=0 表示低可疑。仅分析排序，不改变概率或分类阈值。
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
OUTPUT = ROOT / "step15" / "7_unanimous_ranking"
RUN6 = None  # 多个审核通过的目录时改为 Path(r"H:\...\运行时间戳")
RUN_TEXTURE = None  # 默认按 Step7 的 Step6 引用选取
BOOT = 2000
SEED = 42
FOLDS = [1,2,3,4,5]
MODELS = ["CT","texture","fusion","TGRA"]
RULES = ["vote"] + ["tie_"+m for m in MODELS] + MODELS
SCOPES = ["canonical","different_patients","exact"]
# 所有配对差均为前者减后者。主要关注同样的排序规则下不同细排分数的价值。
COMPARISONS = [("tie_TGRA","tie_texture"),("tie_TGRA","tie_fusion"),("tie_TGRA","tie_CT"),
               ("tie_TGRA","vote"),("tie_TGRA","TGRA"),("TGRA","vote"),
               ("TGRA","texture"),("TGRA","fusion"),("TGRA","CT"),
               ("tie_texture","vote"),("tie_fusion","vote"),("tie_CT","vote")]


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
    df = read(path).set_index("nodule_id").sort_index()
    require(df.index.is_unique and df.index.to_series().ne("").all(), f"重复或空结节 ID {path}")
    return df


def same(d, other, title):
    require(d.index.equals(other.index),f"{title} 结节集合不同，停止比较")
    for key in ["patient_id","label","heldout_fold"]:
        require(d[key].eq(other[key]).all(),f"{title} 的 {key} 不符")


def choose(folder, name, valid):
    choices = [p.parent for p in folder.glob("*/"+name) if valid(load(p))]
    require(len(choices)==1,f"请在顶部明确指定运行目录。候选 {choices}，搜索位置 {folder}")
    return choices[0]


def valid6(a):
    return (a.get("status")=="passed" and a.get("scope")=="train_oof"
            and a.get("patients")==370 and a.get("nodules")==589)


def valid_cv(a):
    return (a.get("source_split")=="train" and a.get("output_audit")=="passed"
            and a.get("run_state")=="finished" and a.get("config",{}).get("folds")==5)


def inputs():
    source = Path(RUN6) if RUN6 else choose(ROOT/"step15"/"6_tie_ranking","audit.json",valid6)
    a = load(source/"audit.json")
    require(valid6(a),"Step15-6 的审核状态、实验范围或人数不符")
    versions = {Path(p):h for p,h in a["input_sha256"].items()}
    for path,old in versions.items():
        require(sha(path)==old,f"上游文件自 Step15-6 后已变化 {path}")
    for name in ["audit.json","predictions.csv","summary.csv"]:
        versions[source/name] = sha(source/name)

    def locate(name):
        options = [p for p in versions if p.name==name]
        require(len(options)==1,f"无法唯一定位 {name}，候选 {options}")
        return options[0]

    d = indexed(source/"predictions.csv")
    require(len(d)==589 and d.patient_id.nunique()==370 and d.patient_id.ne("").all()
            and set(d.heldout_fold)==set(FOLDS) and set(d.label)=={0,1} and d.label.sum()==285
            and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
            and d.groupby("heldout_fold").label.nunique().eq(2).all(), "训练结节、标签或分折异常")
    first = load(locate("cases.csv").parent/"audit.json")
    require(first["status"]=="passed" and first["temperature"]==.2,"Step15-1 状态或温度异常")
    train_path = Path(first["inputs"]["train"])
    for key in ["train","links","oof","folds"]:
        require(versions.get(Path(first["inputs"][key]))==first["sha256"][key],f"Step15-1 版本异常 {key}")
    train = indexed(train_path)
    require(train.split.eq("train").all() and train.index.equals(d.index)
            and train.patient_id.eq(d.patient_id).all() and train.label.eq(d.label).all(),"训练清单不一致")
    ori = indexed(Path(first["inputs"]["oof"]))
    same(d,ori,"Step11")
    require(np.allclose(ori.probability_M,d.TGRA,rtol=0,atol=1e-12)
            and np.allclose(ori.retrieval_vote_probability_M.clip(0,1),d.vote,rtol=0,atol=1e-12),
            "Step11 的原始概率与 Step15-6 不一致")
    links = read(Path(first["inputs"]["links"]))
    q,n = links.query_nodule_id,links.neighbor_nodule_id
    require(len(links)==len(d)*5 and set(q)==set(d.index) and n.isin(d.index).all()
            and q.map(d.patient_id).eq(links.query_patient_id).all()
            and n.map(d.patient_id).eq(links.neighbor_patient_id).all()
            and q.map(d.heldout_fold).eq(links.heldout_fold).all()
            and n.map(d.heldout_fold).ne(links.heldout_fold).all()
            and links.groupby(q).neighbor_patient_id.nunique().eq(5).all()
            and n.map(d.label).eq(links.neighbor_label).all(), "近邻身份或折号异常")
    high = links.neighbor_label.groupby(q).sum().reindex(d.index)
    count_col = list(d.filter(regex=r"^(high|positive)_count$").columns)
    require(count_col and high.eq(d[count_col[0]]).all(), "五票统计与 Step15-6 不符")
    d["high_count"] = high.astype(int)
    canonical = np.where(high==0,0.,np.where(high==5,1.,d.vote))
    require(np.array_equal(canonical,d.canonical_vote) and (d.vote-d.canonical_vote).abs().max()<=1e-6
            and d.loc[high.between(1,4),"vote"].between(0,1,inclusive="neither").all(),
            "全票端点或部分票型异常")
    fusion_paths = [p.parent for p in versions if p.name=="cv_summary.json"
                    and any(item.startswith("step7_") for item in p.parts)]
    require(len(fusion_paths)==1,"无法唯一定位 Step7 对照")
    fusion = fusion_paths[0]
    meta7 = load(fusion/"cv_summary.json")
    ref = meta7["input"].get("step6_fold_reference",{})
    ref_path = ref.get("path",ref.get("expected_reference_path",""))
    if RUN_TEXTURE:
        texture = Path(RUN_TEXTURE)
    elif ref_path and Path(ref_path).is_file():
        texture = Path(ref_path).parent
    else:
        texture = choose(ROOT/"step6_texture_logistic"/"cv5","cv_summary.json",valid_cv)
    print(f"[1/5] 读取纯纹理预测 {texture}",flush=True)
    for file in ("cv_summary.json","oof_predictions.csv","patient_folds.csv"):
        versions[texture/file] = sha(texture/file)
    meta6 = load(texture/"cv_summary.json")
    require(valid_cv(meta6) and valid_cv(meta7), "Step6 或 Step7 训练折外审核未通过")
    require(meta6["input"]["train_csv_sha256"]==versions[train_path]
            and meta6["input"]["texture_csv_sha256"]==meta7["input"]["texture_csv_sha256"],
            "训练清单或纹理矩阵版本不同")
    if ref.get("sha256"):
        require(sha(texture/"patient_folds.csv")==ref["sha256"],"Step7 登记的 Step6 分折校验值不同")
    # 逐行核对每组的模型、分折及预测。允许不同模型的 CSV 行序不同。
    for tag, folder in [("texture",texture),("CT",None),("fusion",fusion)]:
        if folder is None:
            ct = [p.parent for p in versions if p.name=="cv_summary.json"
                  and any(item.startswith("step5_") for item in p.parts)]
            require(len(ct)==1,"纯 CT 对照目录不唯一")
            folder=ct[0]
        folds = read(folder/"patient_folds.csv").set_index("patient_id")
        require(folds.index.is_unique and set(folds.index)==set(d.patient_id)
                and d.patient_id.map(folds.heldout_fold).eq(d.heldout_fold).all(),f"{tag} 患者分折不一致")
        old = indexed(folder/"oof_predictions.csv")
        same(d,old,tag)
        if tag=="texture":
            d[tag] = old.probability_M
        else:
            require(np.allclose(old.probability_M,d[tag],rtol=0,atol=1e-12),f"{tag} 预测版本不符")
    require(all(d[m].between(0,1).all() for m in MODELS+["vote"]),"分数超出 [0,1]")
    print(f"[1/5] 370 位患者，589 个结节，{len(links)} 条近邻，所有对照逐例对齐",flush=True)
    return d.reset_index(),source,versions


def make_pairs(d):
    pos,neg=[],[]
    for k in FOLDS:
        mask = d.heldout_fold.eq(k)
        a,b = [np.flatnonzero(mask & d.label.eq(label)) for label in [1,0]]
        pos.append(np.repeat(a,len(b)))
        neg.append(np.tile(b,len(a)))
    i,j = np.concatenate(pos),np.concatenate(neg)
    patient=d.patient_id.to_numpy()
    fold=d.heldout_fold.to_numpy()
    check_fold=(fold[i]==fold[j]).all() and len(set(zip(i,j)))==len(i)
    require(check_fold,"同折配对失败")
    out = pd.DataFrame(dict(heldout_fold=fold[i],M_id=d.nodule_id.to_numpy()[i],
                            B_id=d.nodule_id.to_numpy()[j],same_patient=patient[i]==patient[j]))
    def compare(keys):
        return (keys[i]>keys[j]).astype(float)+.5*(keys[i]==keys[j])
    for name in MODELS+["vote","canonical_vote"]:
        out[name]=compare(d[name].to_numpy())
    high = d.high_count.to_numpy()
    for prefix,key in [("main","canonical_vote"),("raw","vote")]:
        tie=out[key].eq(.5).to_numpy()
        low=tie & (high[i]==0) & (high[j]==0)
        high_pair=tie & (high[i]==5) & (high[j]==5)
        out[prefix+"_group"]=np.select([low,high_pair,tie],["B5","M5","other_tie"],default="untied")
    return out,i,j


def rules(pairs,scope):
    raw=scope=="exact"
    vote=pairs.vote if raw else pairs.canonical_vote
    group=pairs.raw_group if raw else pairs.main_group
    use=group.isin(["B5","M5"])
    keep=~pairs.same_patient if scope=="different_patients" else np.ones(len(group),dtype=bool)
    masks={"all":np.asarray(keep),"unanimous":np.asarray(keep & use),
           "B5":np.asarray(keep & group.eq("B5")),"M5":np.asarray(keep & group.eq("M5")),
           "other":np.asarray(keep & ~use)}
    data={"vote":vote.to_numpy()}
    for m in MODELS:
        data[m] = pairs[m].to_numpy()
        data["tie_"+m]=np.where(use,data[m],data["vote"])
        require(np.array_equal(data["tie_"+m][~use],data["vote"][~use]),"原投票顺序被修改")
    return masks,np.column_stack([data[k] for k in RULES])


def reference_check(pairs,source):
    ref = read(source/"summary.csv")
    for key,scope in [("canonical","canonical"),("exact","exact")]:
        masks,x = rules(pairs,scope)
        for previous,group in [("all","all"),("unanimous_B","B5"),("unanimous_M","M5")]:
            row = ref[(ref.scope==key)&(ref.group==previous)&(ref.reference=="vote")]
            require(len(row)==1,f"Step15-6 缺少 {key} {previous}")
            r=row.iloc[0]
            vals=x[masks[group]]
            require(len(vals)==r.pairs and np.allclose(vals[:,[0,-4,-2,-1]].mean(axis=0),
                    np.asarray([r.vote,r.CT,r.fusion,r.TGRA],dtype=float),rtol=0,atol=1e-10),
                    f"与 Step15-6 的 {key} {previous} 不一致")


def rank_check(d,pairs):
    masks,x=rules(pairs,"canonical")
    for f in FOLDS:
        part=d[d.heldout_fold==f]
        scores=x[pairs.heldout_fold.eq(f).to_numpy()]
        m=int(part.label.sum())
        b=len(part)-m
        for k,method in enumerate(RULES):
            if method.startswith("tie_"):
                score=part[method[4:]].where(part.high_count.isin([0,5]),0.)
                order=pd.MultiIndex.from_arrays([part.canonical_vote,score])
                ids=pd.factorize(order,sort=True)[0]
            else:
                ids=part["canonical_vote" if method=="vote" else method].to_numpy()
            rank=pd.Series(ids).rank(method="average").to_numpy()
            val=(rank[part.label.to_numpy()==1].sum()-m*(m+1)/2)/(b*m)
            require(abs(val-scores[:,k].mean())<1e-12,f"独立复算失败 {method} 折 {f}")

def group_sizes(d,i,j,mask):
    indices = np.unique(np.r_[i[mask],j[mask]])
    m = d.iloc[np.unique(i[mask])]
    b = d.iloc[np.unique(j[mask])]
    return dict(pairs=int(mask.sum()),patients=d.patient_id.iloc[indices].nunique(),
                M_nodules=len(m),B_nodules=len(b),M_patients=m.patient_id.nunique(),
                B_patients=b.patient_id.nunique())


def metrics(d,pairs,i,j):
    rows,raw,folds = [],[],[]
    for scope in SCOPES:
        masks,x=rules(pairs,scope)
        for group,mask in masks.items():
            sizes = group_sizes(d,i,j,mask)
            require(sizes["pairs"]>0,f"分组为空 {scope} {group}")
            values = x[mask].mean(axis=0)
            for tag,score in zip(RULES,values):
                raw.append(dict(scope=scope,group=group,method=tag,score=score,**sizes))
            for left,right in COMPARISONS:
                a,b = RULES.index(left),RULES.index(right)
                diff=x[:,a]-x[:,b]
                gap=diff[mask]
                row=dict(scope=scope,group=group,method=left,reference=right,**sizes,
                         method_score=values[a],reference_score=values[b],delta=gap.mean(),
                         contribution=gap.sum()/masks["all"].sum(),
                         better=int((gap>0).sum()),worse=int((gap<0).sum()),equal=int((gap==0).sum()))
                require(row["better"]+row["worse"]+row["equal"]==len(gap),"胜负计数错误")
                rows.append(row)
                for k in FOLDS:
                    here=pairs.heldout_fold.eq(k).to_numpy()
                    used=mask & here
                    leftout=mask & ~here
                    if used.sum()==0:
                        continue
                    folds.append(dict(scope=scope,group=group,method=left,reference=right,fold=k,
                                      pairs=int(used.sum()),method_score=x[used,a].mean(),
                                      reference_score=x[used,b].mean(),delta=diff[used].mean(),
                                      omit_pairs=int(leftout.sum()),
                                      omit_delta=diff[leftout].mean() if leftout.any() else np.nan))
    return pd.DataFrame(raw),pd.DataFrame(rows),pd.DataFrame(folds)


def bootstrap(d,pairs,i,j):
    # 按折抽患者，所有模型共用抽样次数；同一患者的所有结节一起重复。
    # 若一对来自同一患者，权重为该患者抽中次数的平方，与完整复制病例后配对一致。
    patients,ids=np.unique(d.patient_id.to_numpy(),return_inverse=True)
    pf=d.groupby("patient_id").heldout_fold.first().reindex(patients).to_numpy()
    rng=np.random.default_rng(SEED)
    count=np.zeros((BOOT,len(patients)),dtype=np.int32)
    for k in FOLDS:
        mask=pf==k
        m=int(mask.sum())
        count[:,mask]=rng.multinomial(m,np.full(m,1/m),size=BOOT)
    require((count.sum(axis=1)==len(patients)).all(),"患者权重错误")
    plans = []
    for scope in SCOPES:
        masks,x=rules(pairs,scope)
        for group,mask in masks.items():
            plans.append((scope,group,np.flatnonzero(mask),np.ascontiguousarray(x[mask])))
    chunks=[]
    begin=time.monotonic()
    for start in range(0,BOOT,40):
        stop=min(BOOT,start+40)
        weights=(count[start:stop,ids[i]]*count[start:stop,ids[j]]).astype(float)
        chunk={}
        for scope,group,indices,matrix in plans:
            w=weights[:,indices]
            den=w.sum(axis=1)
            totals=np.einsum("ij,jk->ik",w,matrix,optimize=False)
            prefix=scope+"__"+group+"__"
            chunk[prefix+"pairs"]=den.astype(int)
            for col,method in enumerate(RULES):
                chunk[prefix+method]=np.divide(totals[:,col],den,out=np.full(len(den),np.nan),where=den>0)
        chunks.append(pd.DataFrame(chunk))
        if start==0 or stop%200==0 or stop==BOOT:
            used=time.monotonic()-begin
            print(f"[3/5] 患者配对重采样 {stop}/{BOOT}，阶段已用 {used:.1f} 秒，"
                  f"预计剩余 {used*(BOOT-stop)/stop:.1f} 秒",flush=True)
    samples=pd.concat(chunks,ignore_index=True)
    samples.insert(0,"draw",np.arange(1,BOOT+1))
    return samples


def ci_for(x):
    valid=x.dropna()
    if len(valid)<.95*BOOT:
        return np.nan,np.nan
    return tuple(np.percentile(valid,[2.5,97.5]))


def attach(raw,summary,folds,draws):
    intervals=[]
    for row in raw.itertuples():
        a = draws[row.scope+"__"+row.group+"__"+row.method]
        intervals.append([a.count(),*ci_for(a)])
    raw[["valid_boot","low","high"]]=pd.DataFrame(intervals)
    intervals=[]
    for row in summary.itertuples():
        prefix=row.scope+"__"+row.group+"__"
        diff=draws[prefix+row.method]-draws[prefix+row.reference]
        share=draws[prefix+"pairs"]/draws[row.scope+"__all__pairs"]
        # 某轮组内没有样本时条件差无定义，对总 AUC 的贡献记 0。
        contrib=diff.fillna(0)*share
        intervals.append([diff.count(),*ci_for(diff),*ci_for(contrib)])
    summary[["valid_boot","ci_low","ci_high","contribution_low","contribution_high"]]=pd.DataFrame(intervals)
    keys=["scope","group","method","reference"]
    signs=folds.groupby(keys).agg(folds_present=("delta","size"),
                                  positive_folds=("delta",lambda x:int((x>0).sum())),
                                  omit_min=("omit_delta","min"),omit_max=("omit_delta","max"))
    return raw, summary.join(signs,on=keys,validate="one_to_one")


def figures(dest,raw,summary):
    fig,ax=plt.subplots(1,2,figsize=(12,5.2))
    names=["Vote","Vote + CT","Vote + texture","Vote + fusion","Vote + TGRA","TGRA alone"]
    scores=raw[(raw.scope=="canonical")&(raw.group=="all")].set_index("method")
    which=RULES[:5]+["TGRA"]
    for k,method in enumerate(which):
        row=scores.loc[method]
        ax[0].plot([row.low,row.high],[k,k],lw=2,color="#47787B")
        ax[0].scatter(row.score,k,color="#B44F29",zorder=3)
    ax[0].set_yticks(range(6),names)
    ax[0].set_xlabel("Within-fold AUC")
    ax[0].set_title("Overall ranking")
    ax[0].invert_yaxis()
    part=summary[(summary.scope=="canonical")&(summary.group=="unanimous")&
                 (summary.method=="tie_TGRA")].set_index("reference")
    for k,ref in enumerate(["tie_CT","tie_texture","tie_fusion"]):
        row=part.loc[ref]
        ax[1].plot([row.ci_low,row.ci_high],[k,k],lw=2,color="#47787B")
        ax[1].scatter(row.delta,k,color="#B44F29",zorder=3)
    ax[1].axvline(0,color="grey",ls="--")
    ax[1].set_yticks(range(3),["vs CT","vs texture","vs fusion"])
    ax[1].set_ylim(2.6,-.6)
    ax[1].set_title("Unanimous pairs only")
    ax[1].set_xlabel("TGRA minus comparator, concordance")
    fig.suptitle("Vote first, break unanimous ties only  |  paired 95% intervals")
    fig.tight_layout()
    path=dest/"ranking.png"
    fig.savefig(path,dpi=200,bbox_inches="tight")
    plt.close(fig)
    require(plt.imread(path).std()>.001,"图像回读失败")


def coverage(d,pairs):
    # 两个全票组的有效信息量可能取决于很少的反向标签患者。
    rows=[]
    for k in [0]+FOLDS:
        for count,group in [(0,"B5"),(5,"M5")]:
            mask=d.high_count==count
            pmask=pairs.main_group.eq(group)
            if k:
                mask &= d.heldout_fold.eq(k)
                pmask &= pairs.heldout_fold.eq(k)
            selected=d[mask]
            reverse=selected[selected.label!=(count//5)]
            rows.append(dict(fold=k,group=group,nodules=len(selected),patients=selected.patient_id.nunique(),
                             opposite_label_nodules=len(reverse),opposite_label_patients=reverse.patient_id.nunique(),
                             pairs=int(pmask.sum()),same_patient_pairs=int(pairs.same_patient[pmask].sum())))
    return pd.DataFrame(rows)


def verify(dest,tables):
    def back(name):
        return pd.read_csv(dest/(name+".csv"),encoding="utf-8-sig")
    for key,table in tables.items():
        table=table.reset_index(drop=True)
        table.to_csv(dest/(key+".csv"),index=False,encoding="utf-8-sig")
        pd.testing.assert_frame_equal(table,back(key),check_dtype=False,rtol=1e-10,atol=1e-12)
    summary=back("summary")
    draws=back("bootstrap")
    require(len(draws)==BOOT and draws.draw.is_unique,"重采样轮数异常")
    for row in summary.itertuples():
        prefix=row.scope+"__"+row.group+"__"
        delta=draws[prefix+row.method]-draws[prefix+row.reference]
        require(row.valid_boot==delta.count() and
                np.allclose(ci_for(delta),[row.ci_low,row.ci_high],atol=1e-10,rtol=0,equal_nan=True)
                and abs(row.method_score-row.reference_score-row.delta)<1e-10,"差值或区间审核失败")
    for _,g in summary.groupby(["scope","method","reference"]):
        a=g.set_index("group")
        for parent,kids in [("all",["unanimous","other"]),("unanimous",["B5","M5"])]:
            require(a.loc[parent,"pairs"]==a.loc[kids,"pairs"].sum()
                    and abs(a.loc[parent,"contribution"]-a.loc[kids,"contribution"].sum())<1e-10,
                    "子组计数或贡献加总失败")
    for scope in SCOPES:
        for m in MODELS:
            for group in ["all","other"]:
                prefix=scope+"__"+group+"__"
                require(np.allclose(draws[prefix+"tie_"+m] if group=="other" else
                                   draws[prefix+"tie_"+m]-draws[prefix+"vote"],
                                   draws[prefix+"vote"] if group=="other" else
                                   (draws[scope+"__unanimous__"+m]-.5).fillna(0)
                                   *draws[scope+"__unanimous__pairs"]/draws[prefix+"pairs"],
                                   rtol=0,atol=1e-10), "重采样时修改了非全票排序，或收益分解不符")
    return back("primary")


def main():
    start=time.monotonic()
    dest=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True,exist_ok=False)
    report=dict(status="running",experiment="Step15-7",scope="train_oof",seed=SEED,bootstrap=BOOT,
                method="paired patient bootstrap stratified by original fold, fixed OOF, within-fold pairs",
                rule="canonical vote first, secondary score only for two 0/5 or two 5/5, residual ties count half",
                primary="canonical all tie_TGRA minus tie_texture; tie_fusion and tie_CT secondary",
                interpretation="Exploratory. Fixed OOF; descriptive percentile 95% intervals, no multiplicity correction.",
                scopes={"canonical":"force unanimous endpoints to 0/1",
                        "different_patients":"canonical excluding same-patient pairs",
                        "exact":"original Step15-5A vote, break only exact unanimous ties"},
                group="B5 and M5 describe votes, not ground truth. Fold 0 means all folds.",
                contribution="difference sum in group / all pairs in scope",
                versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__))
    def save():
        report["seconds"]=round(time.monotonic()-start,3)
        file=dest/"audit.json"
        file.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        require(load(file)==report,"报告回读失败")
    print(f"输出目录 {dest}。预计 5～120 秒，依 CPU 而定。",flush=True)
    try:
        print("[1/5] 读取历史训练集预测、核对版本及患者划分",flush=True)
        d,source,versions=inputs()
        report.update(source=str(source),patients=d.patient_id.nunique(),nodules=len(d),
                      input_sha256={str(k):v for k,v in versions.items()})
        print("[2/5] 同折配对，核对 Step15-6，独立按秩和复算全部排序方法",flush=True)
        pairs,i,j=make_pairs(d)
        reference_check(pairs,source)
        rank_check(d,pairs)
        raw,summary,folds=metrics(d,pairs,i,j)
        print(f"[2/5] {len(pairs):,} 对同折结节，{pairs.main_group.isin(['B5','M5']).sum()} 对全票同分",flush=True)
        draws=bootstrap(d,pairs,i,j)
        print("[4/5] 汇总配对差、置信区间和各折影响，绘图",flush=True)
        raw,summary=attach(raw,summary,folds,draws)
        primary=summary[(summary.scope=="canonical")&(summary.group=="all")&
                        (summary.method=="tie_TGRA")].copy()
        require(len(primary)==5 and primary.valid_boot.eq(BOOT).all(), "主要比较不完整")
        figures(dest,raw,summary)
        tables=dict(primary=primary,summary=summary,method_scores=raw,folds=folds,
                    coverage=coverage(d,pairs),predictions=d,pair_details=pairs,bootstrap=draws)
        print("[5/5] 回读各表，检查每次抽样的保序约束及输入哈希",flush=True)
        primary=verify(dest,tables)
        require(all(sha(p)==old for p,old in versions.items()),"运行中源文件发生变化")
        report.update(status="passed",rows={name:len(df) for name,df in tables.items()},
                      pairs=len(pairs),same_patient_pairs=int(pairs.same_patient.sum()),
                      primary_result=primary.iloc[0].to_dict())
        save()
        columns=["method","reference","pairs","method_score","reference_score","delta",
                 "ci_low","ci_high","positive_folds","omit_min","omit_max"]
        print("全体同折 AUC 差，前者减后者")
        print(primary[columns].round(6).to_string(index=False))
        print("全票同分组内排序，B5 与 M5 分别代表低可疑全票和高可疑全票")
        detail=summary[(summary.scope=="canonical")&(summary.group.isin(["unanimous","B5","M5"]))
                       &(summary.method=="tie_TGRA")&summary.reference.isin(["tie_texture","tie_fusion","tie_CT"])]
        print(detail[["group"]+columns].round(6).to_string(index=False))
        print(f"审核通过，总耗时 {time.monotonic()-start:.1f} 秒。结果目录 {dest}")
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        save()
        print(f"审核失败，请查看 {dest/'audit.json'}")
        raise


if __name__=="__main__":
    main()
