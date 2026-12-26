r"""Step15-6 纹理加权投票同分时的折内排序分析。PyCharm 直接运行。
只读历史训练集折外记录，依赖 numpy、pandas、matplotlib。所有输出写入 H 盘。
正类 1 为医生评分高可疑。研究单位为同折的高低可疑结节对。
主要复核 Step15-5A 的精确同分；按五票一致性重建端点为敏感性分析。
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
STEP15 = ROOT / "step15"
OUTPUT = STEP15 / "6_tie_ranking"
# 每个目录只有一次审核通过的运行时自动定位。多次运行时可在下方指定相应绝对路径。
RUN_5A = None
RUN_FUSION = None
RUN_CT = None  # 默认依据 Step7 汇总里登记的 Step5 路径选取
SEED = 42
BOOT = 2000
FOLDS = [1, 2, 3, 4, 5]
MODELS = ["vote", "CT", "fusion", "TGRA"]
GROUPS = ["all", "tied", "unanimous_B", "unanimous_M", "other_tied", "untied"]
CONTRASTS = [("TGRA","vote"), ("TGRA","CT"), ("TGRA","fusion")]
SCOPES = ["exact", "canonical", "different_patients"]
KEYS = ["patient_id", "heldout_fold", "label"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def pick(explicit, folder, report, passed):
    if explicit is not None:
        path = Path(explicit)
        check(passed(load(path / report)), f"指定目录未通过审核 {path}")
        return path
    choices = [p.parent for p in folder.glob("*/"+report) if passed(load(p))]
    check(len(choices)==1, f"请在脚本顶部手动指定 {folder} 的运行目录。候选 {choices}")
    return choices[0]


def indexed(path):
    df = read(path).set_index("nodule_id").sort_index()
    check(df.index.is_unique and df.index.to_series().ne("").all(), f"结节 ID 缺失或重复 {path}")
    return df


def compare_ids(d, other, name):
    check(d.index.equals(other.index), f"{name} 结节集合不一致")
    for col in KEYS:
        check(d[col].eq(other[col]).all(), f"{name} {col} 与 5A 不一致，停止配对")


def passed_cv(meta):
    return (meta.get("source_split") == "train" and meta.get("output_audit") == "passed"
            and meta.get("run_state") == "finished" and meta.get("config",{}).get("folds")==5)


def baseline(path, d, train_hash, versions):
    summary = path / "cv_summary.json"
    files = [summary, path / "patient_folds.csv", path / "oof_predictions.csv"]
    for f in files:
        versions[f] = sha(f)
    meta = load(summary)
    check(passed_cv(meta), f"训练折外审核失败 {summary}")
    source = meta["input"]
    check(source.get("train_csv_sha256",source.get("sha256")) == train_hash,
          f"训练清单版本不符 {path}")
    pf = read(files[1]).set_index("patient_id")
    check(pf.index.is_unique and set(pf.index)==set(d.patient_id)
          and d.patient_id.map(pf.heldout_fold).eq(d.heldout_fold).all(), f"分折不一致 {path}")
    pred = indexed(files[2])
    compare_ids(d,pred,path)
    check(pred.probability_M.between(0,1).all(), f"概率超限 {path}")
    return pred.probability_M


def inputs():
    run = pick(RUN_5A,STEP15/"5A_auc","audit.json",
               lambda r:r.get("status")=="passed" and r.get("scope")=="train_oof")
    a = load(run/"audit.json")
    check(a["patients"]==370 and a["nodules"]==589,"Step15-5A 样本数异常")
    v = {Path(k):h for k,h in a["input_sha256"].items()}
    for path, old in v.items():
        check(sha(path)==old,f"历史输入已改变 {path}")
    for name in ("audit.json","predictions.csv","summary.csv","folds.csv"):
        v[run/name] = sha(run/name)
    cases = [p for p in v if p.name=="cases.csv"]
    check(len(cases)==1, "无法定位唯一 Step15-1 cases.csv")
    a1 = load(cases[0].parent/"audit.json")
    check(a1["status"]=="passed" and a1["temperature"]==.2,"Step15-1 审核或温度不符")
    paths = {k:Path(a1["inputs"][k]) for k in ("train","oof","links","folds")}
    for k,path in paths.items():
        check(path in v and v[path]==a1["sha256"][k], f"审核文件版本不一致 {k}")
    d = indexed(run/"predictions.csv")
    check(len(d)==589 and d.patient_id.nunique()==370 and d.patient_id.ne("").all()
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and set(d.heldout_fold)==set(FOLDS) and set(d.label)=={0,1} and d.label.sum()==285
          and d.groupby("heldout_fold").label.nunique().eq(2).all(), "训练结节、标签或分折异常")
    tr = indexed(paths["train"])
    check(tr.split.eq("train").all() and tr.index.equals(d.index) and tr.patient_id.eq(d.patient_id).all()
          and tr.label.eq(d.label).all(), "训练清单与折外病例不同")
    original = indexed(paths["oof"])
    compare_ids(d,original,"Step11")
    check(np.allclose(d.vote,original.retrieval_vote_probability_M.clip(0,1),rtol=0,atol=1e-12)
          and np.allclose(d.TGRA,original.probability_M,rtol=0,atol=1e-12), "Step11 概率不一致")
    # 直接使用 5A 文件中的 vote，不做小数位四舍五入或人为合并相近分数。
    links = read(paths["links"])
    q, n = links.query_nodule_id, links.neighbor_nodule_id
    check(len(links)==5*len(d) and set(q)==set(d.index) and n.isin(d.index).all()
          and q.map(d.patient_id).eq(links.query_patient_id).all()
          and n.map(d.patient_id).eq(links.neighbor_patient_id).all()
          and q.map(d.heldout_fold).eq(links.heldout_fold).all()
          and n.map(d.heldout_fold).ne(links.heldout_fold).all()
          and links.groupby(q).neighbor_patient_id.nunique().eq(5).all()
          and n.map(d.label).eq(links.neighbor_label).all(), "近邻分折、患者或标签不符")
    w = np.exp(links.key_cosine_similarity/a1["temperature"])
    w = w/w.groupby(q).transform("sum")
    rebuilt = (w*links.neighbor_label).groupby(q).sum().reindex(d.index)
    check(np.allclose(rebuilt,d.vote,atol=1e-6,rtol=0),"相似度投票复算失败")
    d["high_count"] = links.neighbor_label.groupby(q).sum().reindex(d.index).astype(int)
    # 5 个标签全相同时，理论加权概率恰为 0 或 1。只在敏感性分析中修正尾差。
    d["canonical_vote"] = np.where(d.high_count==0,0.,np.where(d.high_count==5,1.,d.vote))
    check((d.canonical_vote-d.vote).abs().max()<=1e-6,"全票概率异常")
    fusion = pick(RUN_FUSION,ROOT/"step7_ct_texture_fusion"/"cv5","cv_summary.json",passed_cv)
    ref = load(fusion/"cv_summary.json")["input"].get("step5_fold_reference",{})
    ref_path = ref.get("path",ref.get("expected_reference_path",""))
    if RUN_CT:
        ct = Path(RUN_CT)
    elif ref_path and Path(ref_path).is_file():
        ct = Path(ref_path).parent
    else:
        ct = pick(None,ROOT/"step5_ct_resnet18"/"cv5","cv_summary.json",passed_cv)
    if ref.get("sha256"):
        check(sha(ct/"patient_folds.csv")==ref["sha256"],"Step7 引用的患者分折版本不符")
    for method,folder in [("CT",ct),("fusion",fusion)]:
        d[method] = baseline(folder,d,v[paths["train"]],v)
        print(f"[1/5] {method} 已逐条对齐 {folder}",flush=True)
    check(all(d[m].between(0,1).all() for m in MODELS),"预测分数超出 [0,1]")
    print(f"[1/5] 已核对 {len(d)} 个结节、{d.patient_id.nunique()} 位患者、{len(links)} 条近邻记录",flush=True)
    return d.reset_index(),v,run


def pairs_for(d):
    # 枚举每一折内的 M-B 结节对，M 分高记 1，同分记 0.5，否则记 0。
    i, j = [], []
    for f in FOLDS:
        mask = d.heldout_fold.eq(f)
        pos = np.flatnonzero(mask & d.label.eq(1))
        neg = np.flatnonzero(mask & d.label.eq(0))
        i.extend(np.repeat(pos,len(neg)))
        j.extend(np.tile(neg,len(pos)))
    i,j = np.array(i),np.array(j)
    p = d.patient_id.to_numpy()
    fold = d.heldout_fold.to_numpy()
    check(np.all(fold[i]==fold[j]) and len(set(zip(i,j)))==len(i), "配对越折或重复")
    pairs = pd.DataFrame(dict(heldout_fold=fold[i],M_id=d.nodule_id.to_numpy()[i],
                              B_id=d.nodule_id.to_numpy()[j],same_patient=p[i]==p[j]))
    for method in MODELS+["canonical_vote"]:
        values = d[method].to_numpy()
        pairs[method] = (values[i]>values[j]).astype(float)+.5*(values[i]==values[j])
    for name,key in [("exact","vote"),("canonical","canonical_vote")]:
        tie = pairs[key].eq(.5).to_numpy()
        high = d.high_count.to_numpy()
        groups = np.select([tie & (high[i]==0) & (high[j]==0),tie & (high[i]==5) & (high[j]==5),tie],
                           ["unanimous_B","unanimous_M","other_tied"],default="untied")
        pairs[name+"_group"] = groups
    return pairs,i,j


def check_reference(pairs,run):
    folds = read(run/"folds.csv").set_index("scope")
    summary = read(run/"summary.csv").set_index("scope")
    for key in ["within_fold_pairs"]+[f"fold_{k}" for k in FOLDS]:
        all_pairs = key=="within_fold_pairs"
        row = summary.loc[key] if all_pairs else folds.loc[key]
        sub = pairs if all_pairs else pairs[pairs.heldout_fold==int(key[-1])]
        check(len(sub)==row.pairs and abs(sub.vote.mean()-row.vote)<1e-10
              and abs(sub.TGRA.mean()-row.TGRA)<1e-10
              and abs((sub.TGRA-sub.vote).mean()-row.delta_auc)<1e-10,
              f"{key} 与 5A 不符，请核对输入版本和概率精度")
    print(f"[2/5] 与 5A 的五折及同折加权 AUC 一致，共 {len(pairs):,} 对",flush=True)

def group_masks(pairs, scope):
    k = "canonical" if scope=="canonical" else "exact"
    keep = ~pairs.same_patient if scope=="different_patients" else np.ones(len(pairs),bool)
    g = pairs[k+"_group"]
    return {name:np.asarray(keep & (g.ne("untied") if name=="tied" else
                                   np.ones(len(pairs),bool) if name=="all" else g.eq(name)))
            for name in GROUPS}


def summarize(d,pairs,i,j):
    results = []
    for scope in SCOPES:
        masks = group_masks(pairs,scope)
        for f in [0]+FOLDS:
            folded = np.ones(len(pairs),bool) if not f else pairs.heldout_fold.eq(f).to_numpy()
            denom = int((masks["all"] & folded).sum())
            check(denom>0, "无法计算同折配对总数")
            for name,mask in masks.items():
                used = mask & folded
                indices = np.unique(np.r_[i[used],j[used]])
                sub = pairs.loc[used,MODELS].copy()
                if scope=="canonical":
                    sub["vote"] = pairs.loc[used,"canonical_vote"]
                stat = dict(scope=scope,fold=f,group=name,pairs=len(sub),nodules=len(indices),
                            patients=d.patient_id.iloc[indices].nunique(),same_patient_pairs=int(pairs.same_patient[used].sum()),
                            total_pairs=denom)
                for model in MODELS:
                    stat[model] = float(sub[model].mean())
                for m,ref in CONTRASTS:
                    gain = sub[m]-sub[ref]
                    results.append(dict(**stat,reference=ref,delta=float(gain.mean()),
                                        contribution=float(gain.sum()/denom),
                                        better_pairs=int((gain>0).sum()),worse_pairs=int((gain<0).sum()),
                                        equal_pairs=int((gain==0).sum())))
    return pd.DataFrame(results)


def bootstrap(d,pairs,i,j):
    # 共享患者权重。高低结节来自同一患者时使用次数的平方，与按患者复制后枚举完全一致。
    patients, ids = np.unique(d.patient_id.to_numpy(),return_inverse=True)
    pf = d.groupby("patient_id").heldout_fold.first().reindex(patients).to_numpy()
    rng = np.random.default_rng(SEED)
    multiplicity = np.zeros((BOOT,len(patients)),dtype=np.int32)
    for k in FOLDS:
        mask = pf == k
        size = int(mask.sum())
        multiplicity[:,mask] = rng.multinomial(size,np.full(size,1/size),size=BOOT)
    check((multiplicity.sum(axis=1)==len(patients)).all(), "重采样患者数错误")
    # 每个组只保留对应的结节对。分母逐轮重算。无有效结节对的轮次留空。
    plans = []
    for scope in SCOPES:
        for name,mask in group_masks(pairs,scope).items():
            subset = pairs.loc[mask,MODELS].to_numpy(dtype=float)
            if scope=="canonical":
                subset[:,0] = pairs.loc[mask,"canonical_vote"].to_numpy()
            if len(subset):
                plans.append((scope,name,np.flatnonzero(mask),np.ascontiguousarray(subset)))
    rows = []
    t0 = time.monotonic()
    size = 40
    for start in range(0,BOOT,size):
        stop = min(BOOT,start+size)
        freq = multiplicity[start:stop]
        weights = (freq[:,ids[i]]*freq[:,ids[j]]).astype(float)
        block = {}
        for scope,name,idx,matrix in plans:
            w = weights[:,idx]
            count = w.sum(axis=1)
            totals = np.einsum("ij,jk->ik",w,matrix,optimize=False)
            prefix = scope+"__"+name+"__"
            block[prefix+"pairs"] = count.astype(int)
            if name=="all":
                block[scope+"__denominator"] = count
            for k,ref in enumerate(MODELS[:3]):
                diff = totals[:,3]-totals[:,k]
                block[prefix+ref] = np.divide(diff,count,out=np.full(len(count),np.nan),where=count>0)
                block[prefix+ref+"_contribution"] = diff / block[scope+"__denominator"]
        rows.append(pd.DataFrame(block))
        if start==0 or stop % 200==0 or stop==BOOT:
            used = time.monotonic()-t0
            print(f"[3/5] 患者配对重采样 {stop}/{BOOT}，阶段已用 {used:.1f} 秒，"
                  f"预计剩余 {used*(BOOT-stop)/stop:.1f} 秒",flush=True)
    out = pd.concat(rows,ignore_index=True)
    out.insert(0,"draw",np.arange(1,BOOT+1))
    return out


def attach_ci(stats,boot):
    rows = []
    for row in stats[stats.fold==0].to_dict("records"):
        key = row["scope"]+"__"+row["group"]+"__"+row["reference"]
        row["valid_boot"] = 0
        row.update(ci_low=np.nan,ci_high=np.nan,contribution_low=np.nan,contribution_high=np.nan)
        if row["pairs"]:
            values = boot[key].dropna().to_numpy()
            row["valid_boot"] = len(values)
            # 小组没有足够有效抽样时不报告条件 AUC 区间，避免误读。
            if len(values)>=.95*BOOT:
                row["ci_low"],row["ci_high"] = np.percentile(values,[2.5,97.5])
            row["contribution_low"],row["contribution_high"] = np.percentile(
                boot[key+"_contribution"],[2.5,97.5])
        rows.append(row)
    return pd.DataFrame(rows)


def sensitivity(stats):
    rows = []
    for omit in FOLDS:
        rest = stats[(stats.fold!=0) & (stats.fold!=omit)]
        for (scope,group,ref), part in rest.groupby(["scope","group","reference"]):
            if part.pairs.sum()==0:
                continue
            rows.append(dict(excluded_fold=omit,scope=scope,group=group,reference=ref,
                             pairs=int(part.pairs.sum()),delta=(part.TGRA-part[ref]).mul(part.pairs).sum()/part.pairs.sum(),
                             contribution=(part.TGRA-part[ref]).mul(part.pairs).sum()/part.total_pairs.sum()))
    return pd.DataFrame(rows)


def plot(dest,summary):
    # 每个点是 TGRA 与对应方法在完全相同结节对上的差，横线是配对区间。
    fig,axes = plt.subplots(1,2,figsize=(11,4.7))
    for ax,group in zip(axes,["tied","untied"]):
        part = summary[(summary.scope=="exact") & (summary.group==group)]
        for k,r in enumerate(part.itertuples()):
            if np.isfinite(r.ci_low):
                ax.hlines(k,r.ci_low,r.ci_high,color="#176b71",linewidth=2)
            ax.scatter(r.delta,k,color="#aa4325",s=40,zorder=3)
        ax.axvline(0,color="grey",ls="--")
        ax.set_yticks(range(3),["vs weighted vote","vs CT","vs simple fusion"])
        ax.set_ylim(-.6,2.6)
        ax.set_title(f"{group.capitalize()} vote scores ({part.pairs.iloc[0]} pairs)")
        ax.set_xlabel("TGRA minus comparator, concordance")
    fig.suptitle("Within-fold ranking differences with paired 95% intervals")
    fig.tight_layout()
    path = dest/"ranking.png"
    fig.savefig(path,dpi=200,bbox_inches="tight")
    plt.close(fig)
    check(plt.imread(path).std() > .001,"图像回读失败")


def verify(dest, tables, run):
    def back(name):
        return pd.read_csv(dest/(name+".csv"),encoding="utf-8-sig")
    for key,table in tables.items():
        table = table.reset_index(drop=True)
        table.to_csv(dest/(key+".csv"),index=False,encoding="utf-8-sig")
        pd.testing.assert_frame_equal(table,back(key),check_dtype=False,atol=1e-12,rtol=1e-11)
    pairs = back("pair_details")
    check_reference(pairs,run)
    stats = pd.concat([back("summary"),back("folds")],ignore_index=True)
    boot = back("bootstrap")
    check(len(boot)==BOOT and boot.draw.is_unique, "重采样行数或轮次异常")
    for (scope,fold,ref),group in stats.groupby(["scope","fold","reference"]):
        by = group.set_index("group")
        for parent, kids in [("all",["tied","untied"]),("tied",GROUPS[2:5])]:
            check(by.loc[parent,"pairs"]==by.loc[kids,"pairs"].sum()
                  and abs(by.loc[parent,"contribution"]-by.loc[kids,"contribution"].sum())<1e-11,
                  "同分分解不守恒")
        if fold==0:
            prefix = scope+"__"
            check(np.allclose(boot[prefix+"all__"+ref+"_contribution"],
                              boot[prefix+"tied__"+ref+"_contribution"]+boot[prefix+"untied__"+ref+"_contribution"],
                              rtol=0,atol=1e-11), "逐轮贡献不守恒")
            for key,row in by.iterrows():
                if row.pairs:
                    col = prefix+key+"__"+ref
                    check(row.valid_boot==boot[col].count(),"有效重采样轮数异常")
                    if row.valid_boot>=BOOT*.95:
                        check(np.allclose(np.percentile(boot[col].dropna(),[2.5,97.5]),
                                          [row.ci_low,row.ci_high],atol=1e-11,rtol=0),"区间回读不符")
    check((stats.better_pairs+stats.equal_pairs+stats.worse_pairs==stats.pairs).all(),"配对胜负计数错误")
    return back("summary")

def main():
    start = time.monotonic()
    dest = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True,exist_ok=False)
    audit = dict(status="running",experiment="Step15-6",scope="train_oof",seed=SEED,bootstrap=BOOT,
                 versions={"numpy":np.__version__,"pandas":pd.__version__,"matplotlib":matplotlib.__version__},
                 method="Within-fold pair-weighted AUC. Paired patient bootstrap stratified by fold, fixed OOF.",
                 interpretation="Exploratory analysis after Step15-5A. Conditional concordance is not classification accuracy.",
                 group_definitions={"tied":"equal vote probabilities","unanimous_B":"both have five B neighbors and equal vote",
                                    "unanimous_M":"both have five M neighbors and equal vote",
                                    "other_tied":"all remaining equal scores","untied":"unequal vote scores"},
                 scopes={"exact":"Step15-5A vote as saved","canonical":"set unanimous vote to exact 0 or 1",
                         "different_patients":"exact, exclude pairs from one patient"},
                 delta="TGRA minus reference within group, tie counts as half",
                 contribution="sum of paired ranking differences divided by all pairs in scope",
                 CI="95% patient percentile, descriptive, not multiplicity adjusted")
    def save():
        audit["seconds"] = round(time.monotonic()-start,3)
        path = dest/"audit.json"
        path.write_text(json.dumps(audit,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
        check(load(path)==audit, "审核报告回读不一致")

    print(f"输出目录 {dest}。预计 5～90 秒，实际依 CPU、磁盘而定。",flush=True)
    try:
        print("[1/5] 检查 Step15-5A 文件版本、纹理近邻及 CT、融合模型的患者折号",flush=True)
        d,v,run = inputs()
        audit.update(input_sha256={str(k):val for k,val in v.items()},source=str(run),
                     patients=d.patient_id.nunique(),nodules=len(d),
                     endpoint_changes=int(d.vote.ne(d.canonical_vote).sum()))
        pairs,i,j = pairs_for(d)
        check_reference(pairs,run)
        stats = summarize(d,pairs,i,j)
        check(stats.query("scope=='exact' and fold==0 and group=='tied' and reference=='vote'").pairs.iloc[0]>0,
              "未找到同分对，检查原始分数精度")
        print("[3/5] 分折抽患者，所有方法共用抽样权重",flush=True)
        boot = bootstrap(d,pairs,i,j)
        summary = attach_ci(stats,boot)
        print("[4/5] 生成分组、逐折、逐对、去折敏感性结果及图像",flush=True)
        plot(dest,summary)
        tables = dict(summary=summary,folds=stats[stats.fold>0],omit_fold=sensitivity(stats),
                      predictions=d,pair_details=pairs,bootstrap=boot)
        print("[5/5] 逐表回读，复算 AUC 分解、置信区间和历史文件版本",flush=True)
        saved = verify(dest,tables,run)
        check(all(sha(path)==old for path,old in v.items()), "运行期间输入已改变")
        audit.update(status="passed",rows={k:len(t) for k,t in tables.items()},
                     pairs=len(pairs),same_patient_pairs=int(pairs.same_patient.sum()))
        save()
        selected = saved[(saved.scope=="exact") & ((saved.reference=="vote") |
                         (saved.group.isin(["all","tied"])))]
        print(selected[["group","reference","pairs","patients","TGRA","delta","ci_low","ci_high",
                        "contribution"]].round(6).to_string(index=False,na_rep="NA"))
        print("delta = TGRA 减对照。contribution 是该组对全部同折 AUC 差值的贡献。")
        print(f"审核通过，总耗时 {time.monotonic()-start:.1f} 秒。结果目录 {dest}")
    except Exception as exc:
        audit.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        save()
        print(f"审核失败，请查看 {dest / 'audit.json'}")
        raise


if __name__ == "__main__":
    main()
