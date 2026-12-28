"""Step15-24 | 训练集探索：在相同改判数量下，检索可靠性能否改善决策？
仅使用 Step21 已核验的 Step16 折外资源及训练清单。运行本文件即可。
不重训 CT。原五个模型分别在自己未见的患者中独立校准和评估选择器，
每折内部两组轮换，校准部分再做三折患者分组选择岭回归强度。
禁止把其他原折的 OOF 行混入本折校准，因为其他折的底模可能见过本折患者。
候选是 CT 和 uniform 分类不同的结节；采纳 = 直接使用 uniform 概率。
在每个评估块、CT与纹理票冲突状态、CT置信度区间内分配相同改判名额。
主比较是全589个结节的 Brier(base) - Brier(reliable)，正值支持可靠性。
患者配对百分位区间条件于已有预测、选择和分折，不包含重新训练不确定性。
随机对照取匹配随机抽样的精确期望，同时输出一次可复现的真实抽样及重复模拟。
仅为探索；医生轮廓需在查询时可用，禁止使用查询医生评分作为特征。
"""
import os
for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"

import sys
import hashlib
import json
import time
import traceback
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import sklearn
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import GroupKFold
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit("请使用 Step15-21 的 torch 解释器，需要 numpy pandas scikit-learn matplotlib") from exc

ROOT = Path(r"H:\LIDC-IDRI-H1")
PREP = ROOT / "step15" / "21_prepare_inference"
RUN21 = None  # 多个通过版本时填写第22步所用第21步时间戳目录的完整路径
OUTPUT = ROOT / "step15" / "24_selective_correction"
SEED = 42
DRAWS = 3000
ALPHAS = (1., 10., 100.)
BASE = ["ct_conf", "vote_margin", "conflict", "log_volume"]
STABLE = ["drop_first_flip", "drop_first_gap", "reader_vote_gap",
          "reader_flip_rate", "reader_overlap", "reader_pair_gap"]
MODELS = {"base": BASE, "reliable": BASE + STABLE}
ARMS = ["ct", "uniform", "base", "reliable", "random"]
START = time.perf_counter()


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False),
                    encoding="utf-8")
    temp.replace(path)


def log(msg):
    print(f"{msg} | 已用 {time.perf_counter()-START:.1f} 秒", flush=True)


def same(a, b, name):
    check(np.allclose(np.asarray(a, float), np.asarray(b, float), atol=1e-7, rtol=0),
          "数值不一致 "+name)


def inputs(meta):
    paths = [Path(RUN21)/"audit.json"] if RUN21 else sorted(PREP.glob("*/audit.json"))
    good = [f for f in paths if read_json(f).get("status") == "passed"]
    check(len(good) == 1, "请将 RUN21 指向唯一审核通过的推理包 "+str(good))
    audit = read_json(good[0])
    check(audit["experiment"] == "Step15-21" and audit["patient_overlap"] == 0
          and audit["replayed_models"] == 20 and audit["classification_mismatches"] == 0,
          "第21步未通过历史模型回放")
    root = good[0].parent
    meta["source21"] = str(root)
    hashes = meta["input_sha256"]
    hashes[str(good[0])] = sha(good[0])
    history = {Path(k): v for k, v in audit["input_sha256"].items()}

    def locked(path, digest, columns=None):
        check(path.is_file() and sha(path) == digest, "历史文件缺失或已变化 "+str(path))
        hashes[str(path)] = digest
        df = pd.read_csv(path, encoding="utf-8-sig", usecols=columns, keep_default_na=False)
        check(not df.empty and not df.eq("").any().any(), "输入存在空值 "+path.name)
        return df

    def source(name, cols=None):
        matches = [p for p in history if p.name == name and p.parent.parent.name.startswith("16_")]
        check(len(matches) == 1, "未能唯一确定 Step16 "+name)
        return locked(matches[0], history[matches[0]], cols)

    def saved(name):
        return locked(root/name, audit["output_sha256"][name])

    d = saved("base_replay.csv").sort_values("nodule_id").reset_index(drop=True)
    names = ["patient_id", "nodule_id", "heldout_fold"]
    roster = saved("training_roster.csv")
    train_path = ROOT/"step3_random"/"train.csv"
    tr = locked(train_path, history[train_path],
                ["patient_id", "nodule_id", "label", "split", "resampled_mask_voxels"])
    check(tr.split.eq("train").all(), "输入含非训练病例")
    ids = pd.Index(d.nodule_id)
    check(len(d) == 589 and ids.is_unique and d.patient_id.nunique() == 370
          and set(d.heldout_fold) == set(range(1, 6))
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and set(d.label) == {0, 1} and d.label.sum() == 285, "训练成员、分折或标签异常")

    def align(frame, fields):
        check(frame.nodule_id.is_unique and set(frame.nodule_id) == set(ids), "病例不完整")
        frame = frame.set_index("nodule_id").loc[ids].reset_index()
        for col in fields:
            check(np.array_equal(d[col], frame[col]), "身份不一致 "+col)
        return frame

    align(roster, ["patient_id", "heldout_fold"])
    train = align(tr, ["patient_id", "label"])
    old = align(source("oof_predictions.csv", names+["label", "p_ct_only", "p_uniform",
                "consensus_vote", "readers", "gap_vote"]), ["patient_id", "label", "heldout_fold"])
    for arm in ("ct_only", "uniform"):
        same(old["p_"+arm], d["history_"+arm], arm)
        check((d["history_"+arm].between(0, 1)).all(), "概率越界")
        check(np.array_equal(d["history_"+arm] >= .5, d["replayed_"+arm] >= .5),
              "回放分类不一致")
    links = source("retrieval_neighbors.csv").sort_values(["query_nodule_id", "rank"])
    check(len(links) == 2945 and np.array_equal(links.query_nodule_id, np.repeat(ids.to_numpy(), 5))
          and np.array_equal(links["rank"], np.tile(np.arange(1, 6), len(d))), "近邻排名错误")
    readers = source("reader_predictions.csv", names+["session", "vote"]+
                     [f"neighbor_{i}" for i in range(1, 6)])
    check(not readers.duplicated(["nodule_id", "session"]).any(), "轮廓记录重复")
    y = d.label.to_numpy()
    patient = d.patient_id.to_numpy()
    fold = d.heldout_fold.to_numpy()

    def verify(query, bank, people, folds):
        check((query >= 0).all() and (bank >= 0).all(), "近邻编号不属于训练库")
        check(np.array_equal(patient[query], people) and np.array_equal(fold[query], folds)
              and (fold[bank] != fold[query, None]).all()
              and (patient[bank] != patient[query, None]).all()
              and all(len(set(row)) == 5 for row in patient[bank]), "近邻存在患者重复或泄露")
        return y[bank].mean(axis=1)

    ref = ids.get_indexer(links.neighbor_nodule_id).reshape(-1, 5)
    vote = verify(np.arange(len(d)), ref, links.query_patient_id.to_numpy()[::5],
                  links.heldout_fold.to_numpy()[::5])
    check(np.array_equal(links.neighbor_label, y[ref].ravel())
          and np.array_equal(links.neighbor_patient_id, patient[ref].ravel())
          and np.array_equal(links.query_patient_id, np.repeat(patient, 5))
          and np.array_equal(links.heldout_fold, np.repeat(fold, 5)), "参考库标签或患者不符")
    same(vote, d.consensus_vote, "纹理投票")
    same(vote, old.consensus_vote, "历史五票")
    q = ids.get_indexer(readers.nodule_id)
    nb = np.column_stack([ids.get_indexer(readers[f"neighbor_{i}"]) for i in range(1, 6)])
    rv = verify(q, nb, readers.patient_id, readers.heldout_fold)
    same(rv, readers.vote, "单医生轮廓投票")
    readers["row_id"] = q
    features = []
    for i, g in readers.groupby("row_id", sort=True):
        idx = g.index.to_numpy()
        votes = rv[idx]
        check(2 <= len(idx) <= 4, "轮廓数异常")
        pair = np.triu_indices(len(idx), 1)
        features.append(dict(row=i, contours=len(idx),
                             reader_vote_gap=np.mean(abs(votes-vote[i])),
                             reader_flip_rate=np.mean((votes >= .5) != (vote[i] >= .5)),
                             reader_overlap=np.mean([np.isin(nb[j], ref[i]).mean() for j in idx]),
                             reader_pair_gap=np.mean(abs(votes[:, None]-votes)[pair])))
    frame = pd.DataFrame(features)
    check(np.array_equal(frame.row, np.arange(len(d))), "轮廓覆盖不足")
    same(frame.reader_pair_gap, old.gap_vote, "轮廓两两投票差")
    z = pd.concat([d[names+["label"]], frame.drop(columns="row")], axis=1)
    z["ct"] = d.history_ct_only
    z["uniform"] = d.history_uniform
    z["vote"] = vote
    z["ct_conf"] = abs(z.ct-.5)
    z["vote_margin"] = abs(vote-.5)
    z["conflict"] = ((z.ct >= .5) != (vote >= .5)).astype(int)
    check((train.resampled_mask_voxels > 0).all(), "体积异常")
    z["log_volume"] = np.log(train.resampled_mask_voxels)
    # 去掉首位后保留四票，2:2 平局回退到原多数，另记录连续票差。
    four = y[ref[:, 1:]].mean(axis=1)
    z["drop_first_vote"] = four
    z["drop_first_flip"] = ((four != .5) & ((four > .5) != (vote > .5))).astype(int)
    z["drop_first_gap"] = abs(four-vote)
    z["drop_first_tie"] = (four == .5).astype(int)
    z["eligible"] = ((z.ct >= .5) != (z.uniform >= .5)).astype(int)
    z["ct_band"] = (z.ct_conf >= .25).astype(int)
    z["gain"] = (z.ct-z.label)**2 - (z.uniform-z.label)**2
    check(np.isfinite(z[BASE+STABLE+["gain"]].to_numpy()).all(), "特征非有限")
    meta.update(nodules=len(z), patients=z.patient_id.nunique(), neighbors=len(links),
                reader_records=len(readers), candidates=int(z.eligible.sum()),
                conflicts=int(z.conflict.sum()), neighbor_patient_overlap=0)
    return z

def fit_selector(z):
    # 训练目标为全体结节采纳均匀检索的 Brier 增益，分数越高越优先。
    # 先在完整折内按患者二分。每位患者只被评估一次。
    fits, splits = [], []
    z["block"] = 0
    groups = z.patient_id.to_numpy()
    truth = z.gain.to_numpy()
    for fold in range(1, 6):
        rows = np.flatnonzero(z.heldout_fold.to_numpy() == fold)
        bank = set(groups[z.heldout_fold.to_numpy() != fold])
        for side, (i, j) in enumerate(GroupKFold(2).split(rows, groups=groups[rows]), 1):
            cal, ev = rows[i], rows[j]
            block = fold*10+side
            check(not set(groups[cal]) & set(groups[ev])
                  and not bank & set(groups[rows]) and z.loc[ev, "block"].eq(0).all(),
                  "患者隔离失败")
            z.loc[ev, "block"] = block
            inners = []
            for part, (left, right) in enumerate(GroupKFold(3).split(cal, groups=groups[cal]), 1):
                a, b = cal[left], cal[right]
                check(not set(groups[a]) & set(groups[b]) and not set(groups[ev]) & set(groups[cal]),
                      "内折患者泄露")
                inners.append((a, b))
                for role, indices in [("fit", a), ("tune", b), ("evaluate", ev)]:
                    for pid in sorted(set(groups[indices])):
                        splits.append(dict(block=block, inner=part, patient_id=pid, role=role))
            for method, columns in MODELS.items():
                x = z[columns].to_numpy(dtype=float)
                errors = []
                for alpha in ALPHAS:
                    losses = []
                    for a, b in inners:
                        model = make_pipeline(StandardScaler(), Ridge(alpha=alpha, solver="svd"))
                        model.fit(x[a], truth[a])
                        losses.extend((model.predict(x[b])-truth[b])**2)
                    errors.append(float(np.mean(losses)))
                best = ALPHAS[int(np.argmin(errors))]
                model = make_pipeline(StandardScaler(), Ridge(alpha=best, solver="svd"))
                model.fit(x[cal], truth[cal])
                z.loc[ev, "score_"+method] = model.predict(x[ev])
                fits.append(dict(block=block, method=method, calibration_patients=len(set(groups[cal])),
                                 evaluation_patients=len(set(groups[ev])), calibration_n=len(cal),
                                 evaluation_n=len(ev), alpha=best, inner_mse=json.dumps(errors),
                                 features=",".join(columns), patient_overlap=0))
            log(f"[2/5] 选择器 {len(fits)//2}/10，折 {fold} 组 {side}，预计本阶段剩余 "
                f"{(time.perf_counter()-FIT_START)*(20-len(fits))/len(fits):.1f} 秒")
    check((z.block > 0).all() and z.groupby("patient_id").block.nunique().eq(1).all()
          and np.isfinite(z[["score_base", "score_reliable"]]).all().all(), "折外选择分数缺失")
    return pd.DataFrame(fits), pd.DataFrame(splits)


def allocate(z):
    rng = np.random.default_rng(SEED)
    for arm in ["random", *MODELS]:
        z["take_"+arm] = 0
    z["random_rate"] = 0.
    z["stratum"] = "excluded"
    strata, sets = [], []
    for block, rows in z[z.eligible == 1].groupby("block"):
        groups = list(rows.groupby(["conflict", "ct_band"], sort=True))
        # 奇数组额按固定种子随机分配余数，每块合计上取整一半。
        odd = [k for k, g in groups if len(g) % 2]
        plus = set(odd[i] for i in rng.permutation(len(odd))[:(len(odd)+1)//2])
        for key, g in groups:
            size = len(g)
            k = size//2 + int(key in plus)
            title = f"{block}_{key[0]}_{key[1]}"
            z.loc[g.index, "stratum"] = title
            z.loc[g.index, "random_rate"] = k/size
            for arm in MODELS:
                order = g.sort_values(["score_"+arm, "nodule_id"], ascending=[False, True])
                z.loc[order.index[:k], "take_"+arm] = 1
            z.loc[rng.choice(g.index.to_numpy(), size=k, replace=False), "take_random"] = 1
            sets.append((g.index.to_numpy(), k))
            strata.append(dict(stratum=title, block=block, conflict=key[0], ct_band=key[1],
                               candidates=size, changes=k, rankable=int(0 < k < size)))
    for arm in ("base", "reliable", "random"):
        z[arm] = np.where(z["take_"+arm] == 1, z.uniform, z.ct)
    z["different_choices"] = (z.take_base != z.take_reliable).astype(int)
    return pd.DataFrame(strata), sets


def scores(z, cols):
    y = z.label.to_numpy()
    pred = z[cols].to_numpy()
    orig = (z.ct.to_numpy() >= .5) == y
    correct = (pred >= .5) == y[:, None]
    loss = (pred-y[:, None])**2
    table = []
    for j, arm in enumerate(cols):
        fixed = int((~orig & correct[:, j]).sum())
        harmed = int((orig & ~correct[:, j]).sum())
        table.append(dict(method=arm, n=len(y), patients=z.patient_id.nunique(),
                          changes=fixed+harmed, corrected=fixed, harmed=harmed,
                          net=fixed-harmed, accuracy=correct[:, j].mean(), brier=loss[:, j].mean(),
                          auc=roc_auc_score(y, pred[:, j]) if len(set(y)) == 2 else np.nan))
    return pd.DataFrame(table)


def compare(z):
    y = z.label.to_numpy()
    ct_loss = (z.ct.to_numpy()-y)**2
    ct_ok = ((z.ct.to_numpy() >= .5) == y).astype(float)
    expected_gain = z.random_rate.to_numpy()*z.gain.to_numpy()
    expected_acc = z.random_rate.to_numpy()*z.eligible.to_numpy()*(1-2*ct_ok)
    gains = {"matched_expectation": np.column_stack([expected_gain, expected_acc])}
    for arm in ARMS:
        prob = z[arm].to_numpy()
        gains[arm] = np.column_stack([ct_loss-(prob-y)**2, ((prob >= .5) == y)*1.-ct_ok])
    rows = []
    rng = np.random.default_rng(SEED+1)
    pairs = [("reliable", "base"), ("reliable", "matched_expectation"),
             ("base", "matched_expectation"), ("reliable", "ct"), ("reliable", "uniform")]
    scopes = {"all": np.ones(len(z), bool), "eligible": z.eligible.eq(1).to_numpy(),
              "eligible_conflict": (z.eligible.eq(1) & z.conflict.eq(1)).to_numpy()}
    for scope, keep in scopes.items():
        pid, pos = np.unique(z.patient_id.to_numpy()[keep], return_inverse=True)
        if len(pid) < 2:
            continue
        sizes = np.bincount(pos)
        counts = rng.multinomial(len(pid), np.full(len(pid), 1./len(pid)), size=DRAWS)
        denom = counts @ sizes
        for arm, ref in pairs:
            diff = (gains[arm]-gains[ref])[keep]
            for j, metric in enumerate(["brier_gain", "accuracy_gain"]):
                sums = np.bincount(pos, weights=diff[:, j])
                draws = (counts @ sums)/denom
                low, high = np.quantile(draws, [.025, .975])
                main = scope == "all" and arm == "reliable" and ref == "base" and j == 0
                rows.append(dict(scope=scope, candidate=arm, reference=ref, metric=metric,
                                 role="primary" if main else "exploratory",
                                 n=len(diff), patients=len(pid), estimate=float(diff[:, j].mean()),
                                 ci_low=low, ci_high=high, draws=DRAWS,
                                 patient_equal=float((sums/sizes).mean()),
                                 net_count_delta=float(sums.sum()) if j == 1 else ""))
    return pd.DataFrame(rows)


def random_draws(z, sets):
    rng = np.random.default_rng(SEED+2)
    y = z.label.to_numpy()
    net = 1-2*((z.ct.to_numpy() >= .5) == y).astype(int)
    rg = z.gain.to_numpy()
    result = np.zeros((DRAWS, 3))
    for ids, k in sets:
        if k == 0:
            continue
        pick = ids[np.argsort(rng.random((DRAWS, len(ids))), axis=1)[:, :k]]
        result[:, 0] += (net[pick] > 0).sum(axis=1)
        result[:, 1] += (net[pick] < 0).sum(axis=1)
        result[:, 2] += rg[pick].sum(axis=1)/len(z)
    out = pd.DataFrame(result, columns=["corrected", "harmed", "brier_gain_vs_ct"])
    out["net"] = out.corrected-out.harmed
    check((out.corrected+out.harmed).eq(z.take_base.sum()).all(), "随机预算不等")
    return out


def draw(out, results, table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), constrained_layout=True)
    data = table.set_index("method").loc[["base", "reliable", "random"]]
    ax = axes[0]
    ax.bar(["Base", "Reliability", "Random (one draw)"], data.corrected, label="Corrected", color="#247966")
    ax.bar(["Base", "Reliability", "Random (one draw)"], -data.harmed, label="Harmed", color="#b84c45")
    ax.axhline(0, color="grey", lw=.9)
    ax.legend()
    ax.set_ylabel("Nodules")
    ax.set_title("Equal number of changed decisions")
    ax = axes[1]
    sub = results[(results.scope == "all") & (results.metric == "brier_gain")]
    for i, row in enumerate(sub.itertuples()):
        ax.plot([row.ci_low, row.ci_high], [i, i], lw=2, color="#156789")
        ax.scatter(row.estimate, i, color="#b84c45")
    ax.axvline(0, color="grey", ls="--")
    ax.set_yticks(range(len(sub)))
    ax.set_yticklabels([f"{r.candidate} vs {r.reference}".replace("matched_expectation", "random mean")
                        for r in sub.itertuples()])
    ax.set_title("Brier improvement | paired 95% CI")
    ax.set_xlabel("Positive favors first method")
    fig.savefig(out/"selective_correction.png", dpi=180)
    plt.close(fig)

def review(dest, expected, hashes):
    for name, original in expected.items():
        path = dest/(name+".csv")
        frame = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, dtype=str)
        check(list(frame.columns) == list(original.columns) and len(frame) == len(original),
              "回读维度异常 "+name)
        for col in original:
            if pd.api.types.is_numeric_dtype(original[col]):
                same(frame[col], original[col], name+" "+col)
            else:
                check(frame[col].equals(original[col].astype(str).reset_index(drop=True)),
                      "回读文本不符 "+name+" "+col)
    z = pd.read_csv(dest/"case_predictions.csv", encoding="utf-8-sig")
    check(z.nodule_id.is_unique and z.patient_id.nunique() == 370 and len(z) == 589,
          "回读病例数异常")
    actual = (z.ct >= .5) != (z.uniform >= .5)
    check(np.array_equal(z.eligible, actual.astype(int)), "候选状态错误")
    check(np.array_equal(z.conflict, ((z.ct >= .5) != (z.vote >= .5)).astype(int)), "投票冲突不符")
    for arm in ("base", "reliable", "random"):
        sel = z["take_"+arm].eq(1)
        check(not (sel & ~actual).any() and np.array_equal(sel, (z[arm] >= .5) != (z.ct >= .5)),
              "改判与预算不一致 "+arm)
        same(z[arm], np.where(sel, z.uniform, z.ct), "概率 "+arm)
    for _, g in z[actual].groupby("stratum"):
        k = int(g.take_base.sum())
        check(k == g.take_random.sum() == g.take_reliable.sum(), "分层名额不一致")
        for arm in MODELS:
            idx = g.sort_values(["score_"+arm, "nodule_id"], ascending=[False, True]).index[:k]
            check(set(idx) == set(g.index[g["take_"+arm].eq(1)]), "排序与选中记录不同")
    for _, g in z[actual].groupby("block"):
        check(g.take_base.sum() == (len(g)+1)//2, "块内预算不符")
    p = pd.read_csv(dest/"primary_comparison.csv").iloc[0]
    same(p.estimate, ((z.base-z.label)**2-(z.reliable-z.label)**2).mean(), "主比较")
    check(p.ci_low <= p.ci_high and p.draws == DRAWS, "抽样失败")
    report = pd.read_csv(dest/"summary.csv").set_index("method")
    for arm in ARMS:
        same(report.loc[arm, "brier"], np.mean((z[arm]-z.label)**2), "Brier "+arm)
        same(report.loc[arm, "net"], int(((z[arm] >= .5) == z.label).sum()) -
             int(((z.ct >= .5) == z.label).sum()), "净纠错 "+arm)
    check(plt.imread(dest/"selective_correction.png").size > 0, "无法回读图像")
    for file, digest in hashes.items():
        check(sha(Path(file)) == digest, "运行中输入已更改 "+file)


def main():
    global FIT_START
    dest = OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True, exist_ok=False)
    print("Step15-24 | 预计 5～60 秒，读取历史资源较慢时可能更久。输出目录", dest, flush=True)
    meta = dict(experiment="Step15-24", status="running", input_sha256={}, seed=SEED,
                python=sys.version, numpy=np.__version__, pandas=pd.__version__, sklearn=sklearn.__version__,
                script_sha256=sha(Path(__file__)), validation_used=False, test_used=False,
                scope="exploratory train only; conditional evaluation of pre-existing OOF branches",
                primary="mean Brier(base) minus Brier(reliable) on 589 nodules; positive favors reliable",
                uncertainty="patient paired percentile bootstrap for fixed cross-fitted decisions; no model refit",
                limitation="small within-fold calibration sets; prior exploration; no external confirmation")
    audit = dest/"audit.json"
    dump(audit, meta)
    try:
        log("[1/5] 读取历史摘要、核对训练患者与近邻")
        z = inputs(meta)
        check(z.eligible.sum() > 0, "没有可改判结节")
        print(f"训练集 {len(z)} 个结节，{z.patient_id.nunique()} 人，分支分类不同 {z.eligible.sum()} 个，"
              f"其中 CT 与投票冲突 {int((z.eligible*z.conflict).sum())} 个", flush=True)
        protocol = dict(seed=SEED, arms=MODELS, original_folds=5, calibration_sides=2,
                        inner_patient_folds=3, penalties=list(ALPHAS), draws=DRAWS,
                        primary=meta["primary"], source=meta["source21"],
                        target="CT squared error minus uniform squared error; fit on all calibration rows",
                        eligibility="CT and raw uniform disagree at >=0.5",
                        quota="ceil(eligible/2) per evaluation block; rounded across conflict x CT margin >=0.25",
                        selection="highest predicted gain first; ties by nodule_id; uniform probability replaces CT",
                        drop_first="four remaining neighbors; tie keeps original majority",
                        reader="all usable individual contours, same original reference bank, no reader scores",
                        random="matched sampling without replacement; paired comparisons use exact expected loss",
                        unit="nodule weighted; paired patient cluster intervals; all secondary outcomes exploratory")
        dump(dest/"protocol.json", protocol)
        digest = sha(dest/"protocol.json")
        FIT_START = time.perf_counter()
        fits, splits = fit_selector(z)
        log("[3/5] 分配相同改判名额，模拟随机对照，按患者配对抽样")
        strata, sets = allocate(z)
        summary = scores(z, ARMS)
        results = compare(z)
        primary = results[results.role.eq("primary")]
        check(len(primary) == 1, "主比较数量异常")
        sims = random_draws(z, sets)
        z["outcome_if_adopt"] = np.where(z.eligible.eq(0), "unchanged",
                                    np.where((z.ct >= .5) == z.label, "harmed", "corrected"))
        fold_tables = []
        for f, sub in z.groupby("heldout_fold"):
            fold_tables.append(scores(sub, ARMS).assign(fold=f))
        subgroup = []
        for name, sub in [("eligible", z[z.eligible == 1]),
                          ("eligible_conflict", z[(z.eligible == 1) & (z.conflict == 1)]),
                          ("eligible_agree", z[(z.eligible == 1) & (z.conflict == 0)])]:
            if len(sub):
                subgroup.append(scores(sub, ARMS).assign(scope=name))
        tables = dict(case_predictions=z, summary=summary, paired_comparisons=results,
                      primary_comparison=primary, fold_metrics=pd.concat(fold_tables),
                      subgroup_metrics=pd.concat(subgroup), fit_audit=fits, patient_splits=splits,
                      budgets=strata, random_draws=sims)
        log("[4/5] 导出逐例决策、配对比较与图形")
        for key, frame in tables.items():
            frame.to_csv(dest/(key+".csv"), index=False, encoding="utf-8-sig", float_format="%.17g")
        draw(dest, results, summary)
        log("[5/5] 回读各表，检查实际改判数、主指标和源文件")
        review(dest, tables, meta["input_sha256"])
        check(sha(dest/"protocol.json") == digest and sha(Path(__file__)) == meta["script_sha256"],
              "方案或脚本变化")
        meta.update(status="passed", elapsed_seconds=time.perf_counter()-START,
                    patient_overlap=0, evaluation_blocks=10, draws=DRAWS,
                    changes_per_arm=int(z.take_base.sum()),
                    differing_decisions=int(z.different_choices.sum()),
                    rankable_candidates=int(strata.loc[strata.rankable.eq(1), "candidates"].sum()),
                    output_sha256={f.name: sha(f) for f in dest.iterdir() if f.is_file() and f != audit})
        dump(audit, meta)
        print(summary.round(6).to_string(index=False))
        print("主比较 Brier 改善（基础组减可靠性组，正值有利于可靠性组）")
        r = primary.iloc[0]
        print(f"{r.estimate:+.6f}  患者配对 95% CI [{r.ci_low:+.6f}, {r.ci_high:+.6f}]")
        print(f"两种学习策略的不同决定 {meta['differing_decisions']} 个，"
              f"有选择空间的候选 {meta['rankable_candidates']} 个。")
        print("随机对照的平均净纠错", round(float(sims.net.mean()), 3))
        print("结论仅限训练集探索。审核通过，结果目录", dest)
        log("处理完成")
    except Exception as exc:
        meta.update(status="failed", error=str(exc), traceback=traceback.format_exc(),
                    elapsed_seconds=time.perf_counter()-START)
        dump(audit, meta)
        print("审核失败，详见", audit, flush=True)
        raise


if __name__ == "__main__":
    main()
