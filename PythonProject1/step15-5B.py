r"""Step15-5B  比较 Brier 分数、校准曲线和高置信错误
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
OUTPUT = ROOT / "5B_calibration"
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
    report = dict(status="running", experiment="Step15-5B", seed=SEED, bootstrap=BOOT,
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
        print("[2/4] 比较 Brier 分数、校准曲线和高置信错误",flush=True)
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


def bins_for(p):
    # 等宽区间 [0,0.1), ... [0.9,1]，包括 0、1 端点。
    return np.searchsorted(np.arange(1,10)/10,p,side="right")


def evaluate(y,p,w):
    n = w.sum()
    brier = w @ ((p-y)**2) / n
    residual = np.bincount(bins_for(p),weights=w*(p-y),minlength=10)
    return brier, np.abs(residual).sum()/n


def analyze(d, dest, report):
    y = d.label.to_numpy(dtype=int)
    probs = [d[k].to_numpy() for k in MODELS]
    rows, bins, extreme, errors = [], [], [], []
    fig, (ax,hist) = plt.subplots(2,1,figsize=(7,7),height_ratios=[3,1],sharex=True)
    ax.plot([0,1],[0,1],"--",color="grey",label="Ideal")
    for j,(tag,p) in enumerate(zip(MODELS,probs)):
        d[tag+"_squared_error"] = (p-y)**2
        d[tag+"_confidence"] = np.maximum(1-p,p)
        idx = bins_for(p)
        rate, centers, size = [], [], []
        for k in range(10):
            mask = idx == k
            n = int(mask.sum())
            event = int(y[mask].sum())
            avg = float(p[mask].mean()) if n else np.nan
            freq = event/n if n else np.nan
            bins.append(dict(model=tag,bin_id=k,lower=k/10,upper=(k+1)/10,nodules=n,
                             patients=d.patient_id[mask].nunique(),M=event,mean_probability=avg,
                             observed_fraction=freq,ece_part=abs(event-p[mask].sum())/len(d)))
            rate.append(freq)
            centers.append(avg)
            size.append(n)
        ax.plot(centers,rate,"o-",color=COLORS[j],label=tag)
        hist.bar(np.arange(10)/10+.05+(j-.5)*.043,size,width=.041,color=COLORS[j],label=tag)
        for side, mask in [("low",p<=.1),("high",p>=.9),("both",(p<=.1)|(p>=.9))]:
            wrong = mask & ((p>=.5)!=y)
            n = int(mask.sum())
            extreme.append(dict(model=tag,side=side,nodules=n,patients=d.patient_id[mask].nunique(),
                                errors=int(wrong.sum()),error_patients=d.patient_id[wrong].nunique(),
                                error_rate=wrong.sum()/n if n else np.nan,
                                error_brier_contribution=float(((p[wrong]-y[wrong])**2).sum()/len(d))))
            if side == "both":
                errors.append(d.loc[wrong,["patient_id","nodule_id","heldout_fold","label"]].assign(
                    model=tag,probability=p[wrong],squared_error=(p[wrong]-y[wrong])**2))
    ax.set(title="OOF reliability diagram",ylabel="Observed fraction of M",ylim=(-.03,1.03))
    ax.legend()
    hist.set(xlabel="Predicted probability of M",ylabel="Nodules",xlim=(0,1),xticks=np.arange(11)/10)
    save_plot(dest,"calibration",fig)
    for k in [0]+FOLDS:
        mask = np.ones(len(d),dtype=bool) if k == 0 else d.heldout_fold.eq(k).to_numpy()
        scores = [evaluate(y[mask],p[mask],np.ones(mask.sum())) for p in probs]
        for j,name in enumerate(["Brier","ECE10"]):
            a,b = scores[0][j],scores[1][j]
            rows.append(dict(scope="all" if k==0 else f"fold_{k}",metric=name,
                             nodules=int(mask.sum()),vote=a,TGRA=b,improvement=a-b))
    t0 = time.monotonic()
    draws = np.empty((BOOT,2))
    for i,w in enumerate(patient_draws(d)):
        draws[i] = np.subtract(evaluate(y,probs[0],w),evaluate(y,probs[1],w))
        progress(i+1,t0)
    boot = pd.DataFrame(draws,columns=["Brier","ECE10"])
    for row in rows[:2]:
        row["ci_low"],row["ci_high"] = np.percentile(boot[row["metric"]],[2.5,97.5])
    report.update(primary="Brier(vote) - Brier(TGRA)",ece="10 equal-width bins, exploratory",
                  extreme="probability <= 0.1 or >= 0.9")
    return dict(summary=pd.DataFrame(rows[:2]),folds=pd.DataFrame(rows[2:]),
                calibration_bins=pd.DataFrame(bins),high_confidence=pd.DataFrame(extreme),
                confident_errors=pd.concat(errors,ignore_index=True),bootstrap=boot,predictions=d)


def verify(d,t):
    for tag in MODELS:
        bins = t["calibration_bins"].query("model == @tag")
        check(bins.nodules.sum()==len(d) and bins.M.sum()==d.label.sum(), "分箱计数不守恒")
        total = t["high_confidence"].query("model == @tag and side == 'both'").iloc[0]
        check(total.errors == t["confident_errors"].model.eq(tag).sum(), "高置信错误计数异常")
        expected = [np.mean((d[tag]-d.label)**2),bins.ece_part.sum()]
        check(np.allclose(t["summary"][tag],expected,atol=1e-12,rtol=0), "Brier 或 ECE 复算失败")
    for row in t["summary"].itertuples():
        check(abs(row.vote-row.TGRA-row.improvement)<1e-12
              and np.allclose(np.percentile(t["bootstrap"][row.metric],[2.5,97.5]),
                              [row.ci_low,row.ci_high],atol=1e-12,rtol=0),"收益区间复算失败")


if __name__ == "__main__":
    main()
