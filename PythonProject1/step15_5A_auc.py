r"""Step15-5A  比较 TGRA 与近邻加权投票的配对 AUC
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
OUTPUT = ROOT / "5A_auc"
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
    report = dict(status="running", experiment="Step15-5A", seed=SEED, bootstrap=BOOT,
                  scope="train_oof", unit="nodule", cluster="patient_id",
                  method="paired patient bootstrap stratified by original fold, fixed OOF predictions",
                  versions=dict(numpy=np.__version__,pandas=pd.__version__,matplotlib=matplotlib.__version__))

    def save():
        report["elapsed_seconds"] = round(time.monotonic()-start,3)
        path = dest/"audit.json"
        path.write_text(json.dumps(report,indent=2,ensure_ascii=False,allow_nan=False),encoding="utf-8")
        check(load(path)==report, "审核报告回读不一致")

    print(f"输出目录 {dest}，预计耗时约 2～30 秒，依 CPU 而定。",flush=True)
    try:
        d, versions, run = inputs()
        report.update(source=str(run),input_sha256={str(k):v for k,v in versions.items()},
                      patients=d.patient_id.nunique(),nodules=len(d))
        print("[2/4] 比较 TGRA 与近邻加权投票的配对 AUC",flush=True)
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


def ordering(scores):
    # 预先登记同分组。计算 AUC 时同分正负样本对贡献 0.5。
    return np.unique(scores, return_inverse=True)[1]


def auc(y, idx, w):
    pos = np.bincount(idx, weights=w*y)
    neg = np.bincount(idx, weights=w*(1-y))
    pairs = pos.sum()*neg.sum()
    if pairs == 0:
        return np.nan
    return float(pos @ (neg.cumsum()-.5*neg) / pairs)


def curve(y, pred):
    order = np.argsort(-pred,kind="stable")
    last = np.r_[np.diff(pred[order]) != 0,True]
    tp = np.cumsum(y[order])[last]
    fp = np.cumsum(1-y[order])[last]
    x = np.r_[0.,fp/fp[-1]]
    z = np.r_[0.,tp/tp[-1]]
    area = np.sum(np.diff(x)*(z[1:]+z[:-1])*.5)
    return x,z,float(area)


def analyze(d, dest, report):
    y = d.label.to_numpy(dtype=int)
    scopes = {"pooled":np.ones(len(d),dtype=bool)}
    scopes.update({f"fold_{k}":d.heldout_fold.eq(k).to_numpy() for k in FOLDS})
    rows, curves = [], []
    fig, axis = plt.subplots(figsize=(6,5))
    orders = {}
    for key, mask in scopes.items():
        labels = y[mask]
        row = dict(scope=key,nodules=int(mask.sum()),patients=d.loc[mask,"patient_id"].nunique(),
                   pairs=int(labels.sum()*(len(labels)-labels.sum())))
        for tag,color in zip(MODELS,COLORS):
            p = d.loc[mask,tag].to_numpy()
            idx = ordering(p)
            orders[key,tag] = idx
            x, z, area = curve(labels,p)
            check(abs(auc(labels,idx,np.ones(len(labels)))-area)<1e-12, "ROC 面积复算不符")
            row[tag] = area
            curves.append(pd.DataFrame(dict(scope=key,model=tag,fpr=x,tpr=z)))
            if key == "pooled":
                axis.plot(x,z,color=color,lw=2,label=f"{tag}  AUC {area:.4f}")
        row["delta_auc"] = row["TGRA"]-row["vote"]
        rows.append(row)
    axis.plot([0,1],[0,1],"--",color="grey")
    axis.set(xlabel="False positive rate",ylabel="True positive rate",title="Training OOF ROC")
    axis.legend(loc="lower right")
    save_plot(dest,"roc",fig)
    folds = pd.DataFrame(rows[1:])
    summary = [rows[0]]
    for key,w in [("fold_mean",np.ones(5)),("within_fold_pairs",folds.pairs.to_numpy())]:
        summary.append(dict(scope=key,nodules=len(d),patients=d.patient_id.nunique(),pairs=int(folds.pairs.sum()),
                            **{col:float(np.average(folds[col],weights=w)) for col in MODELS+["delta_auc"]}))
    draws = []
    t0 = time.monotonic()
    for i,w in enumerate(patient_draws(d),1):
        diff, pairs = [], []
        for key, mask in scopes.items():
            yy, ww = y[mask],w[mask]
            diff.append(auc(yy,orders[key,"TGRA"],ww)-auc(yy,orders[key,"vote"],ww))
            pairs.append((yy @ ww)*((1-yy) @ ww))
        if np.isfinite(diff).all():
            draws.append([diff[0],np.mean(diff[1:]),np.average(diff[1:],weights=pairs[1:])])
        progress(i,t0)
    check(len(draws)>=.99*BOOT, "有效抽样比例不足 99%")
    boot = pd.DataFrame(draws,columns=[r["scope"] for r in summary])
    for row in summary:
        row["ci_low"],row["ci_high"] = np.percentile(boot[row["scope"]],[2.5,97.5])
    report.update(primary="pooled delta_auc = TGRA - vote", valid_boot=len(boot),
                  positive_folds=int((folds.delta_auc>0).sum()))
    print(f"逐折 AUC 差为正 {report['positive_folds']}/5")
    return dict(summary=pd.DataFrame(summary),folds=folds,roc_points=pd.concat(curves),
                bootstrap=boot,predictions=d)


def verify(d,t):
    # 用两两比较重新计算，独立检查并列分数及方向。
    for row in pd.concat([t["summary"].iloc[:1],t["folds"]]).itertuples():
        part = d if row.scope=="pooled" else d[d.heldout_fold==int(row.scope[-1])]
        for model in MODELS:
            a = part.loc[part.label==1,model].to_numpy()[:,None]
            b = part.loc[part.label==0,model].to_numpy()[None,:]
            check(abs(((a>b).mean()+.5*(a==b).mean())-getattr(row,model))<1e-12,"正负样本对审核失败")
    for row in t["summary"].itertuples():
        check(abs(row.TGRA-row.vote-row.delta_auc)<1e-12
              and np.allclose(np.percentile(t["bootstrap"][row.scope],[2.5,97.5]),
                              [row.ci_low,row.ci_high],atol=1e-12,rtol=0),"AUC 差值或区间审核失败")


if __name__ == "__main__":
    main()
