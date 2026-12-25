r"""Step15-5C  比较固定 0.5 与同折留一患者选阈值的分类结果
直接运行本文件。依赖 numpy、pandas、matplotlib。只分析训练集历史折外预测。
输出使用独立时间戳目录。分类约定 M=1，高可疑，B=0，低可疑。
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


ROOT = Path(r"H:\LIDC-IDRI-H1\step15")
SOURCE = ROOT / "4_prediction" / "20261226_001658_846046"
OUTPUT = ROOT / "5C_threshold"
BOOT = 2000
SEED = 42
FOLDS = [1, 2, 3, 4, 5]
MODELS = ["vote", "TGRA"]
COLORS = ["#18787A", "#C45236"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inputs():
    # 从已审核的 Step15-4 反查 Step15-1 与 Step11，避免混用其他运行目录。
    run = SOURCE
    if not (run / "audit.json").is_file():
        choices = [p.parent for p in (ROOT/"4_prediction").glob("*/audit.json")
                   if load(p).get("status") == "passed"]
        check(len(choices) == 1, "请将 SOURCE 指向要使用的 Step15-4 已审核目录")
        run = choices[0]
    a4 = load(run/"audit.json")
    check(a4["status"] == "passed" and a4["scope"] == "train_oof"
          and a4["patients"] == 370 and a4["nodules"] == 589, "Step15-4 状态或范围异常")
    v = {Path(k):h for k,h in a4["versions_input"].items()}
    v[run/"audit.json"] = digest(run/"audit.json")
    for path, old in v.items():
        check(digest(path) == old, f"历史输入文件已变化 {path}")
    def unique_file(name):
        files = [p for p in v if p.name == name]
        check(len(files) == 1, f"要求唯一文件 {name}，实际 {files}")
        return files[0]

    base = unique_file("cases.csv")
    a1 = load(base.parent/"audit.json")
    check(a1["status"] == "passed" and a1["threshold"] == .5, "Step15-1 未通过或阈值不符")
    paths = {k:Path(a1["inputs"][k]) for k in ("oof","train","folds","links")}
    for k,path in paths.items():
        check(path in v and v[path] == a1["sha256"][k], f"审核版本不一致 {k}")
    d = read(paths["oof"]).set_index("nodule_id").sort_index()
    c = read(base).set_index("nodule_id").sort_index()
    train = read(paths["train"]).set_index("nodule_id").sort_index()
    folds = read(paths["folds"]).set_index("patient_id")
    for table in (d, c, train, folds):
        check(table.index.is_unique and table.index.to_series().ne("").all(), "输入 ID 重复或为空")
    check(len(d) == 589 and d.index.equals(c.index) and d.index.equals(train.index)
          and train.split.eq("train").all() and d.patient_id.ne("").all()
          and d.patient_id.nunique() == len(folds) == 370
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and d.patient_id.map(folds.heldout_fold).eq(d.heldout_fold).all()
          and set(d.heldout_fold) == set(FOLDS), "训练样本或患者分折错误")
    for table in (c, train):
        check(d.patient_id.eq(table.patient_id).all() and d.label.eq(table.label).all(), "患者或标签不一致")
    check(d.label.isin([0,1]).all() and d.label.sum() == 285 and d.heldout_fold.eq(c.heldout_fold).all()
          and d.groupby("heldout_fold").label.nunique().eq(2).all(), "标签或折号异常")
    # 只裁掉原始投票在 0 和 1 附近的浮点尾差。
    vote = d.retrieval_vote_probability_M
    check(vote.between(-1e-6,1+1e-6).all() and d.probability_M.between(0,1).all(),
          "概率超限")
    d["vote"] = vote.clip(0,1)
    d["TGRA"] = d.probability_M
    check(np.allclose(d.vote,c.vote,rtol=0,atol=1e-12)
          and np.allclose(d.TGRA,c.probability_M,rtol=0,atol=1e-12)
          and d.TGRA.ge(.5).eq(d.predicted_label).all(), "折外概率或阈值不一致")
    links = read(paths["links"])
    q, n = links.query_nodule_id, links.neighbor_nodule_id
    check(len(links) == 5*len(d) and set(q) == set(d.index) and n.isin(d.index).all()
          and q.map(d.patient_id).eq(links.query_patient_id).all()
          and n.map(d.patient_id).eq(links.neighbor_patient_id).all()
          and q.map(d.heldout_fold).eq(links.heldout_fold).all()
          and n.map(d.heldout_fold).ne(links.heldout_fold).all()
          and links.groupby(q).neighbor_patient_id.nunique().eq(5).all()
          and n.map(d.label).eq(links.neighbor_label).all(), "检索覆盖、患者、标签或分折异常")
    w = np.exp(links.key_cosine_similarity / a1["temperature"])
    w /= w.groupby(q).transform("sum")
    rebuilt = (w*links.neighbor_label).groupby(q).sum().reindex(d.index)
    check(np.allclose(rebuilt,d.vote,atol=1e-6,rtol=0)
          and rebuilt.ge(.5).eq(d.vote.ge(.5)).all(), "投票复核失败")
    print(f"[1/4] 输入通过，{len(folds)} 位患者，{len(d)} 个结节，{len(links)} 条近邻记录", flush=True)
    return d.reset_index()[["nodule_id","patient_id","heldout_fold","label"]+MODELS], v, run


def patient_draws(d):
    # 按原折分层，有放回抽患者，患者所有结节共享抽样次数。两种方法共享权重。
    rng = np.random.default_rng(SEED)
    patients, ids = np.unique(d.patient_id.to_numpy(), return_inverse=True)
    pf = d.groupby("patient_id").heldout_fold.first().loc[patients].to_numpy()
    counts = np.zeros((BOOT,len(patients)), dtype=np.int32)
    for f in FOLDS:
        mask = pf == f
        m = int(mask.sum())
        counts[:,mask] = rng.multinomial(m, np.full(m,1/m), size=BOOT)
    check(np.all(counts.sum(axis=1) == len(patients)), "患者抽样计数异常")
    return counts[:,ids]


def progress(i, start):
    if i == 1 or i % 200 == 0 or i == BOOT:
        elapsed = time.monotonic()-start
        print(f"[3/4] 患者重采样 {i}/{BOOT}，阶段已用 {elapsed:.1f} 秒，"
              f"预计剩余 {elapsed*(BOOT-i)/i:.1f} 秒", flush=True)


def save_csv(dest, name, table):
    path = dest/(name+".csv")
    table = table.reset_index(drop=True)
    table.to_csv(path, encoding="utf-8-sig", index=False)
    back = pd.read_csv(path, encoding="utf-8-sig")
    pd.testing.assert_frame_equal(table,back,check_dtype=False,rtol=1e-11,atol=1e-12)
    return back


def save_plot(dest, name, fig):
    path = dest/(name+".png")
    fig.tight_layout()
    fig.savefig(path,dpi=200,bbox_inches="tight")
    plt.close(fig)
    image = plt.imread(path)
    check(image.shape[0] > 100 and image.std() > .001, "图像回读失败")


def main():
    start = time.monotonic()
    dest = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True,exist_ok=False)
    report = dict(status="running", experiment="Step15-5C", seed=SEED, bootstrap=BOOT,
                  scope="train_oof", unit="nodule", cluster="patient_id",
                  method="paired patient bootstrap stratified by original fold, fixed OOF predictions",
                  versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__))

    def save():
        report["elapsed_seconds"] = round(time.monotonic()-start,3)
        path = dest/"audit.json"
        path.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        check(load(path)==report, "审核报告回读不一致")

    print(f"输出目录 {dest}，预计耗时约 5～90 秒，依 CPU 而定。",flush=True)
    try:
        d, versions, run = inputs()
        report.update(source=str(run),input_sha256={str(k):v for k,v in versions.items()},
                      patients=d.patient_id.nunique(),nodules=len(d))
        print("[2/4] 比较固定 0.5 与同折留一患者选阈值的分类结果",flush=True)
        tables = analyze(d, dest, report)
        print("[4/4] 回读各表并核对区间、预测和输入版本",flush=True)
        saved = {k:save_csv(dest,k,v) for k,v in tables.items()}
        verify(d,saved)
        check(all(digest(k)==v for k,v in versions.items()), "运行期间输入已改变")
        report.update(status="passed", rows={k:len(v) for k,v in saved.items()})
        save()
        print(saved["summary"].round(6).to_string(index=False))
        print(f"审核通过，总耗时 {time.monotonic()-start:.1f} 秒，结果目录 {dest}")
    except Exception as exc:
        report.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        save()
        print(f"审核失败，详见 {dest / 'audit.json'}")
        raise


# 预先固定网格和并列规则。只最大化拟合样本的结节准确率。
GRID = np.array(sorted(range(1,100),key=lambda k:(abs(k-50), k)))/100
METRICS = ["accuracy","recall_M","specificity_B","precision_M","precision_B",
           "f1_M","f1_B","macro_f1","balanced_accuracy"]
COMPARISONS = {"fixed_gap":("TGRA_fixed","vote_fixed"),
               "tuned_gap":("TGRA_tuned","vote_tuned"),
               "TGRA_change":("TGRA_tuned","TGRA_fixed"),
               "vote_change":("vote_tuned","vote_fixed")}


def performance(counts):
    # 顺序 TN、FP、FN、TP。支持单行或多轮重采样。
    tn,fp,fn,tp = np.moveaxis(np.asarray(counts,dtype=float),-1,0)
    def ratio(a,b):
        return np.divide(a,b,out=np.zeros_like(a,dtype=float),where=b!=0)
    m = ratio(tp,tp+fn)
    b = ratio(tn,tn+fp)
    fm = ratio(2*tp,2*tp+fp+fn)
    fb = ratio(2*tn,2*tn+fp+fn)
    return np.stack([ratio(tn+tp,tn+fp+fn+tp),m,b,ratio(tp,tp+fp),ratio(tn,tn+fn),
                     fm,fb,(fm+fb)/2,(b+m)/2],axis=-1)


def prepare(part):
    patients, ids = np.unique(part.patient_id.to_numpy(),return_inverse=True)
    y = part.label.to_numpy(dtype=int)
    p = part[MODELS].to_numpy()
    correct = ((p[:,:,None]>=GRID)==y[:,None,None]).astype(np.int32)
    per_patient = np.zeros((len(patients),2,len(GRID)),dtype=np.int32)
    np.add.at(per_patient,ids,correct)
    return patients,ids,y,p,per_patient


def thresholds(pack, counts):
    # 每轮剔除目标患者的全部重复副本，剩余患者的正确数决定阈值。
    patients,ids,y,p,per_patient = pack
    check((counts.sum(axis=1,keepdims=True)-counts>0).all(), "同折可用患者不足")
    total = np.einsum("bp,pmt->bmt",counts,per_patient)
    fit = total[:,None]-counts[:,:,None,None]*per_patient[None]
    return GRID[fit.argmax(axis=-1)]


def counts_for(pack, weights):
    patients,ids,y,p,_ = pack
    cut = thresholds(pack,weights)[:,ids,:]
    cm = {}
    for j,tag in enumerate(MODELS):
        for mode,limit in [("fixed",.5),("tuned",cut[:,:,j])]:
            pred = p[None,:,j] >= limit
            index = 2*y[None,:]+pred.astype(int)
            cm[tag+"_"+mode] = np.stack([(weights[:,ids]*(index==k)).sum(axis=1)
                                         for k in range(4)],axis=-1)
    return cm


def describe(scope, part):
    rows = []
    for key in ["vote_fixed","TGRA_fixed","vote_tuned","TGRA_tuned"]:
        index = 2*part.label.to_numpy()+part[key].to_numpy()
        cm = np.bincount(index,minlength=4)
        rows.append(dict(scope=scope,method=key,nodules=len(part),patients=part.patient_id.nunique(),
                         TN=cm[0],FP=cm[1],FN=cm[2],TP=cm[3],**dict(zip(METRICS,performance(cm)))))
    return pd.DataFrame(rows)


def analyze(d, dest, report):
    packs, splits, parts = [], [], []
    for f in FOLDS:
        part = d[d.heldout_fold==f].copy()
        pack = prepare(part)
        patients,ids,y,p,_ = pack
        packs.append((part.index.to_numpy(),pack))
        chosen = thresholds(pack,np.ones((1,len(patients)),dtype=np.int32))[0]
        for j,tag in enumerate(MODELS):
            part[tag+"_threshold"] = chosen[ids,j]
            part[tag+"_fixed"] = (p[:,j]>=.5).astype(int)
            part[tag+"_tuned"] = (p[:,j]>=chosen[ids,j]).astype(int)
        for k,patient in enumerate(patients):
            test = ids == k
            train = ~test
            check(patient not in part.patient_id[train].values and train.any(), "患者进入自身拟合集")
            row = dict(patient_id=patient,heldout_fold=f,fit_patients=len(patients)-1,
                       fit_nodules=int(train.sum()),test_nodules=int(test.sum()))
            for j,tag in enumerate(MODELS):
                # 逐一枚举 99 个阈值，独立检查训练集最大准确率以及并列次序。
                scores = ((p[train,j,None]>=GRID)==y[train,None]).sum(axis=0)
                check(chosen[k,j]==GRID[scores.argmax()], "留出阈值复核失败")
                row[tag+"_threshold"] = chosen[k,j]
                row[tag+"_fit_accuracy"] = scores.max()/train.sum()
            splits.append(row)
        parts.append(part)
        print(f"[2/4] 原折 {f}/5，已逐位留出 {len(splits)} 位患者",flush=True)
    details = pd.concat(parts).sort_index()
    split = pd.DataFrame(splits)
    check(split.patient_id.is_unique and len(split)==370 and details.index.equals(d.index),
          "患者或结节留出次数异常")
    overall = describe("all",details)
    folds = pd.concat([describe(f"fold_{k}",details[details.heldout_fold==k]) for k in FOLDS])
    fig,ax = plt.subplots(figsize=(7,4))
    for j,tag in enumerate(MODELS):
        ax.hist(split[tag+"_threshold"],bins=np.arange(-.025,1.05,.05),alpha=.55,label=tag,color=COLORS[j])
    ax.axvline(.5,ls="--",color="black")
    ax.set(title="Leave-one-patient-out thresholds",xlabel="Selected threshold",ylabel="Patients",xlim=(0,1))
    ax.legend()
    save_plot(dest,"thresholds",fig)
    t0 = time.monotonic()
    weights = patient_draws(d)
    blocks = []
    for left in range(0,BOOT,32):
        right = min(BOOT,left+32)
        total = {}
        for indices,pack in packs:
            _,ids,_,_,_ = pack
            _,first = np.unique(ids,return_index=True)
            freq = weights[left:right,indices[first]]
            check(np.array_equal(freq[:,ids],weights[left:right,indices]), "患者权重不一致")
            for key,cm in counts_for(pack,freq).items():
                total[key] = total.get(key,0)+cm
        score = {k:performance(v) for k,v in total.items()}
        for name,(plus,base) in COMPARISONS.items():
            check(np.all(total[plus].sum(axis=1)==total[base].sum(axis=1)), "两种方法样本量不一致")
        blocks.append(pd.DataFrame({name+"_"+metric:score[plus][:,j]-score[base][:,j]
                                    for name,(plus,base) in COMPARISONS.items()
                                    for j,metric in enumerate(METRICS)}))
        progress(right,t0)
    boot = pd.concat(blocks,ignore_index=True)
    metrics = overall.set_index("method")
    contrasts = []
    for name,(plus,base) in COMPARISONS.items():
        for metric in METRICS:
            lo,hi = np.percentile(boot[name+"_"+metric],[2.5,97.5])
            contrasts.append(dict(comparison=name,metric=metric,plus=plus,base=base,
                                  difference_pp=100*(metrics.loc[plus,metric]-metrics.loc[base,metric]),
                                  ci_low_pp=100*lo,ci_high_pp=100*hi))
    report.update(primary="fixed threshold 0.5",exploratory="within original fold leave one patient out",
                  objective="maximize nodule accuracy on remaining patients, grid .01 to .99, step .01",
                  tie="nearest .50 then smaller",bootstrap_refit=True,zero_division=0,
                  differences="plus minus base in percentage points")
    return dict(summary=overall,folds=folds,paired_differences=pd.DataFrame(contrasts),
                predictions=details,patient_thresholds=split,bootstrap=boot)


def verify(d,t):
    pred = t["predictions"]
    cut = t["patient_thresholds"].set_index("patient_id")
    check(cut.index.is_unique and pred.nodule_id.is_unique and set(pred.nodule_id)==set(d.nodule_id)
          and pred.patient_id.map(cut.heldout_fold).eq(pred.heldout_fold).all(),"留出明细异常")
    for tag in MODELS:
        for mode in ["fixed","tuned"]:
            limit = .5 if mode=="fixed" else pred.patient_id.map(cut[tag+"_threshold"])
            check((pred[tag]>=limit).eq(pred[tag+"_"+mode]).all(),"复算分类不一致")
    metrics = t["summary"].set_index("method")
    for method,row in metrics.iterrows():
        check(abs(pred[method].eq(pred.label).mean()-row.accuracy)<1e-12
              and np.array_equal(t["folds"].loc[t["folds"].method==method,["TN","FP","FN","TP"]].sum(),
                                 row[["TN","FP","FN","TP"]].to_numpy()), "逐折分类汇总异常")
    for row in t["paired_differences"].itertuples():
        ci = 100*np.percentile(t["bootstrap"][row.comparison+"_"+row.metric],[2.5,97.5])
        check(abs(row.difference_pp-100*(metrics.loc[row.plus,row.metric]-metrics.loc[row.base,row.metric]))<1e-10
              and np.allclose(ci,[row.ci_low_pp,row.ci_high_pp],atol=1e-10,rtol=0),"配对差审核失败")


if __name__ == "__main__":
    main()
