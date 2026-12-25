r"""Step15-4 医生评分分歧对净纠错收益的增量预测。PyCharm 直接运行。
仅需 numpy 和 pandas。只读训练集折外数据，所有结果写入 H 盘。
每位患者只用同一外折的其余患者拟合，避免其他折参考库包含该患者。
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(r"H:\LIDC-IDRI-H1\step15")
SOURCE = ROOT / "3_adjusted" / "20261225_234809_501766"
OUTPUT = ROOT / "4_prediction"
SEED = 42
BOOT = 2000
ALPHA = 5.0
BATCH = 32
FOLDS = [1, 2, 3, 4, 5]
TARGETS = ["net_gain", "brier_gain"]
FEATURES = ["log_volume", "confidence", "log_volume_sq", "confidence_sq",
            "vote_M", "vote_4_1", "vote_3_2"]


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def indexed_cases(path):
    table = read(path).set_index("nodule_id")
    check(table.index.is_unique, f"{path.name} 结节 ID 重复")
    return table.sort_index()


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def load_data():
    a3 = load_json(SOURCE / "audit.json")
    check(a3["status"] == "passed" and a3["scope"] == "train_oof"
          and a3["primary"].startswith("M2_") and a3["primary_result"]["model"] == a3["primary"],
          "Step15-3 审核或范围不符")
    s2 = Path(a3["source"])
    a2 = load_json(s2 / "audit.json")
    check(a2["status"] == "passed" and a2["threshold"] == 0.5
          and a2["scope"] == "train_oof", "Step15-2 状态或阈值不符")
    s1 = Path(a2["source"])
    a1 = load_json(s1 / "audit.json")
    check(a1["status"] == "passed" and a1["threshold"] == 0.5, "Step15-1 未通过")
    versions = {SOURCE / "audit.json": sha(SOURCE / "audit.json")}
    for folder, hashes in [(s2, a3["input_sha256"]), (s1, a2["source_sha256"])]:
        for name, old in hashes.items():
            path = folder / name
            check(sha(path) == old, f"历史输入文件发生变化 {path}")
            versions[path] = old
    for key in ["links", "oof", "train", "folds"]:
        path = Path(a1["inputs"][key])
        check(sha(path) == a1["sha256"][key], f"原始记录发生变化 {path}")
        versions[path] = a1["sha256"][key]
    d = indexed_cases(s2 / "gain_cases.csv")
    base = indexed_cases(s1 / "cases.csv")
    pd.testing.assert_frame_equal(base, d[base.columns], check_dtype=False, atol=1e-12, rtol=0)
    if "disputed_count" not in d:
        names = d.filter(regex=r"^dis.*_count$").columns
        check(len(names) == 1, "无法定位近邻分歧数")
        d["disputed_count"] = d[names[0]]
    check(len(d) == 589 and d.patient_id.nunique() == 370 and d.patient_id.ne("").all()
          and d.index.to_series().ne("").all() and set(d.label) == {0, 1}
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and set(d.heldout_fold) == set(FOLDS), "患者、结节或分折异常")
    check(d.vote.between(0, 1).all() and d.probability_M.between(0, 1).all()
          and d.volume_mm3.between(1, 64**3).all() and d.high_count.isin(range(6)).all()
          and d.disputed_count.isin(range(6)).all()
          and np.allclose(d.confidence, 2*(d.vote-.5).abs(), atol=1e-12, rtol=0),
          "输入值异常")
    vote_err = d.vote.ge(.5).ne(d.label).astype(int)
    model_err = d.probability_M.ge(.5).ne(d.label).astype(int)
    gain = vote_err-model_err
    brier = (d.vote-d.label)**2 - (d.probability_M-d.label)**2
    check(d.net_gain.eq(gain).all() and np.allclose(d.brier_gain, brier, atol=1e-12, rtol=0)
          and (gain == 1).sum() == a3["primary_result"]["corrected"]
          and (gain == -1).sum() == a3["primary_result"]["introduced"], "收益复算不一致")
    links = read(s1 / "neighbors.csv")
    q, n = links.query_nodule_id, links.neighbor_nodule_id
    # 评分距离 neighbor_distance_to_3 不能作为二元分歧标记。
    flag = "neighbor_disputed"
    check(flag in links.columns, f"缺少医生分歧标记 {flag}，现有列 {links.columns.tolist()}")
    check(len(links) == 5*len(d) and set(q) == set(d.index), "查询覆盖或近邻总数不符")
    check(n.isin(d.index).all(), "近邻结节未出现在训练集")
    check(q.map(d.patient_id).eq(links.query_patient_id).all(), "查询患者身份不符")
    check(n.map(d.patient_id).eq(links.neighbor_patient_id).all(), "近邻患者身份不符")
    check(q.map(d.heldout_fold).eq(links.heldout_fold).all(), "查询留出折号不符")
    check(n.map(d.heldout_fold).ne(links.heldout_fold).all(), "近邻来自查询留出折")
    check(links.groupby("query_nodule_id").neighbor_patient_id.nunique().eq(5).all(),
          "每个查询必须有 5 位不同的近邻患者")
    check(n.map(d.label).eq(links.neighbor_label).all(), "近邻标签不符")
    check(links[flag].isin([0, 1]).all(), "分歧标记必须为 0 或 1")
    check(links[flag].groupby(q).sum().loc[d.index].eq(d.disputed_count).all(), "分歧数复算不符")
    check(links.neighbor_label.groupby(q).sum().loc[d.index].eq(d.high_count).all(), "票型复算不符")
    print(f"[1/4] {len(links)} 条近邻记录通过，已用 {flag} 复核 {len(d)} 个结节", flush=True)
    return d.reset_index(), versions


def raw_features(d):
    # 只允许以下部署时可获得的字段。查询真实标签及 TGRA 预测仅用于构造结果变量。
    v = np.log(d.volume_mm3.to_numpy(dtype=float))
    c = d.confidence.to_numpy(dtype=float)
    minority = np.minimum(d.high_count, 5-d.high_count)
    return np.column_stack([v, c, v*v, c*c, d.vote >= .5, minority == 1,
                            minority == 2, d.disputed_count]).astype(float)


def direct_predict(x, y, train, test):
    """直接按行拟合岭回归，作为主预测的独立复核。"""
    a, b = x[train].copy(), x[test].copy()
    for j in (0, 1):
        mean = a[:, j].mean()
        a[:, j+2] = (a[:, j]-mean)**2
        b[:, j+2] = (b[:, j]-mean)**2
    mu, sd = a.mean(axis=0), a.std(axis=0)
    sd[sd < 1e-6] = 1.0
    a, b = (a-mu)/sd, (b-mu)/sd
    target = y[train]
    center = target.mean(axis=0)
    beta = np.linalg.solve(a.T @ a + ALPHA*np.eye(a.shape[1]), a.T @ (target-center))
    return center + b @ beta


def fold_data(part):
    x = raw_features(part)
    y = part[TARGETS].to_numpy(dtype=float)
    patients, ids = np.unique(part.patient_id.to_numpy(), return_inverse=True)
    # 每患者的充分统计量，允许成簇重采样时快速重拟合。
    z = np.column_stack([np.ones(len(part)), x, y])
    moments = np.zeros((len(patients), z.shape[1], z.shape[1]))
    np.add.at(moments, ids, z[:, :, None]*z[:, None, :])
    return x, y, patients, ids, moments


def refit_batch(pack, counts):
    """counts 每行是一轮同折患者抽样的重复次数。
    一次计算所有留出患者的拟合。某患者抽到多次时同时移除该患者的全部副本。
    原始列依次为常数、log体积、置信度、两项平方、方向、两种票型、分歧数、两个结局。
    """
    x, y, patients, ids, moments = pack
    total = np.einsum("bp,pij->bij", counts, moments)
    gram = total[:, None] - counts[:, :, None, None]*moments[None]
    size = gram[..., 0, 0]
    check((size > 0).all(), "留出后无训练样本")
    # 中心化平方项与 Step15-3 一致。截距吸收常数项，连续量的均值只用拟合患者。
    linear = gram[..., 0, 1:9] / size[..., None]
    transform = np.broadcast_to(np.eye(8), (*size.shape, 8, 8)).copy()
    transform[..., 0, 2] = -2*linear[..., 0]
    transform[..., 1, 3] = -2*linear[..., 1]
    gram_x = gram[..., 1:9, 1:9] - size[..., None, None]*linear[..., :, None]*linear[..., None, :]
    gram_x = transform.swapaxes(-2, -1) @ gram_x @ transform
    center = gram[..., 0, 9:] / size[..., None]
    xy = gram[..., 1:9, 9:] - size[..., None, None]*linear[..., :, None]*center[..., None, :]
    xy = transform.swapaxes(-2, -1) @ xy
    var = np.diagonal(gram_x, axis1=-2, axis2=-1) / size[..., None]
    sd = np.sqrt(np.maximum(var, 0))
    sd[sd < 1e-6] = 1.0
    gram_x /= sd[..., :, None]*sd[..., None, :]
    xy /= sd[..., :, None]
    test = ((x[None, :, :]-linear[:, ids, :])[..., None, :] @ transform[:, ids])[..., 0, :]
    test /= sd[:, ids, :]
    predictions = []
    for k in (7, 8):
        coef = np.linalg.solve(gram_x[..., :k, :k]+ALPHA*np.eye(k), xy[..., :k, :])
        predictions.append(center[:, ids] + (test[..., None, :k] @ coef[:, ids])[..., 0, :])
    return np.stack(predictions, axis=-1)


def patient_holdout(d):
    records, packs = [], []
    pred = np.full((len(d), 2, 2), np.nan)
    seen = np.zeros(len(d), dtype=int)
    for fold in FOLDS:
        part = d[d.heldout_fold == fold]
        pack = fold_data(part)
        packs.append(pack)
        x, y, patients, ids, _ = pack
        fast = refit_batch(pack, np.ones((1, len(patients))))[0]
        for j, patient in enumerate(patients):
            test = ids == j
            train = ~test
            check(patient not in part.patient_id[train].values and train.any(), "患者进入自身拟合集")
            idx = part.index[test]
            for m, k in enumerate((7, 8)):
                pred[idx, :, m] = direct_predict(x[:, :k], y, train, test)
            seen[idx] += 1
            records.append(dict(heldout_fold=fold, patient_id=patient, test_nodules=int(test.sum()),
                                fit_patients=len(patients)-1, fit_nodules=int(train.sum())))
        check(np.allclose(pred[part.index], fast, atol=1e-8, rtol=0), f"折 {fold} 独立拟合不一致")
        print(f"[2/4] 第 {fold}/5 折，已留出 {len(records)} 位患者", flush=True)
    check((seen == 1).all() and len(records) == 370 and np.isfinite(pred).all(), "留出预测覆盖异常")
    detail = d[["nodule_id", "patient_id", "heldout_fold", "disputed_count", "high_count"] + TARGETS].copy()
    for j, target in enumerate(TARGETS):
        for m, tag in enumerate(["base", "plus"]):
            detail[target+"_"+tag] = pred[:, j, m]
            detail[target+"_se_"+tag] = (d[target]-pred[:, j, m])**2
        detail[target+"_delta"] = detail[target+"_se_base"]-detail[target+"_se_plus"]
    return detail, pd.DataFrame(records), packs


def bootstrap(packs, start):
    # 逐折抽患者，保持各折患者数。两个模型、两个结局共享同一组抽样权重。
    rng = np.random.default_rng(SEED)
    draws = np.zeros((BOOT, 2, 2))
    t0 = time.monotonic()
    for left in range(0, BOOT, BATCH):
        right = min(BOOT, left+BATCH)
        n = right-left
        numer = np.zeros((n, 2, 2))
        denom = np.zeros((n, 2))
        for pack in packs:
            x, y, patients, ids, _ = pack
            m = len(patients)
            counts = rng.multinomial(m, np.full(m, 1/m), size=n)
            pred = refit_batch(pack, counts)
            err = (pred-y[None, :, :, None])**2
            delta = err[..., 0]-err[..., 1]
            weights = counts[:, ids].astype(float)
            for j, w in enumerate([weights, weights/np.bincount(ids)[ids]]):
                numer[:, j] += (w[..., None]*delta).sum(axis=1)
                denom[:, j] += w.sum(axis=1)
        draws[left:right] = numer / denom[..., None]
        if right % (BATCH*5) == 0 or right == BOOT or left == 0:
            elapsed = time.monotonic()-t0
            print(f"[3/4] 患者重采样 {right}/{BOOT}，已用 {time.monotonic()-start:.1f} 秒，"
                  f"预计剩余 {elapsed*(BOOT-right)/right:.1f} 秒", flush=True)
    check(np.isfinite(draws).all(), "重采样出现非有限结果")
    return pd.DataFrame({unit+"_"+target: draws[:, i, j] for i, unit in enumerate(["nodule", "patient"])
                         for j, target in enumerate(TARGETS)})


def summarize(detail, draws):
    rows = []
    scopes = [("all", detail)]
    for f in FOLDS:
        scopes += [(f"fold_{f}", detail[detail.heldout_fold == f]),
                   (f"omit_{f}", detail[detail.heldout_fold != f])]
    for scope, sub in scopes:
        for unit in ["nodule", "patient"]:
            for target in TARGETS:
                errors = sub[[target+"_se_base", target+"_se_plus"]]
                if unit == "patient":
                    errors = errors.groupby(sub.patient_id).mean()
                base, plus = errors.mean().to_numpy()
                check(base > 0, "基线误差为零，无法计算相对改善")
                row = dict(scope=scope, unit=unit, target=target, patients=sub.patient_id.nunique(),
                           nodules=len(sub), mse_base=base, mse_plus=plus, delta_mse=base-plus,
                           relative_reduction_pct=100*(base-plus)/base)
                if scope == "all":
                    lo, hi = np.percentile(draws[unit+"_"+target], [2.5, 97.5])
                    row.update(ci_low=lo, ci_high=hi)
                rows.append(row)
    return pd.DataFrame(rows)


def main():
    start = time.monotonic()
    dest = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True, exist_ok=False)
    audit = dict(status="running", source=str(SOURCE), seed=SEED, boot=BOOT, alpha=ALPHA,
                 scope="train_oof", method="leave one patient out within each original heldout fold",
                 primary="nodule net_gain delta_mse = MSE(base) - MSE(plus)",
                 baseline=FEATURES, added="disputed_count", threshold=0.5,
                 bootstrap="patient resampling within fold, refit both ridge models, fixed original OOF",
                 versions={"numpy":np.__version__, "pandas":pd.__version__})

    def save():
        audit["elapsed_seconds"] = round(time.monotonic()-start, 3)
        path = dest / "audit.json"
        path.write_text(json.dumps(audit, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        check(load_json(path) == audit, "报告回读失败")

    print(f"输出目录 {dest}，预计耗时约 5～90 秒，具体依 CPU 而定。", flush=True)
    try:
        print("[1/4] 核对历史输入、患者分折、参考库和逐例收益", flush=True)
        d, versions = load_data()
        audit["versions_input"] = {str(k): v for k, v in versions.items()}
        detail, splits, packs = patient_holdout(d)
        draws = bootstrap(packs, start)
        metrics = summarize(detail, draws)
        print("[4/4] 写出、回读并复核误差和区间", flush=True)
        tables = {"predictions": detail, "patient_splits": splits, "bootstrap": draws,
                  "summary": metrics[metrics.scope == "all"],
                  "folds": metrics[metrics.scope != "all"].drop(columns=["ci_low", "ci_high"])}
        for name, frame in tables.items():
            path = dest / (name+".csv")
            frame = frame.reset_index(drop=True)
            frame.to_csv(path, index=False, encoding="utf-8-sig")
            pd.testing.assert_frame_equal(frame, read(path), check_dtype=False, atol=1e-12, rtol=1e-12)
        back = read(dest / "predictions.csv")
        saved = read(dest / "bootstrap.csv")
        for row in read(dest / "summary.csv").itertuples():
            delta = (back[row.target]-back[row.target+"_base"])**2 - (back[row.target]-back[row.target+"_plus"])**2
            if row.unit == "patient":
                delta = delta.groupby(back.patient_id).mean()
            check(abs(delta.mean()-row.delta_mse) < 1e-12, "预测误差复算失败")
            ci = np.percentile(saved[row.unit+"_"+row.target], [2.5, 97.5])
            check(np.allclose(ci, [row.ci_low, row.ci_high], atol=1e-12, rtol=0), "区间复算失败")
        check(all(sha(p) == h for p, h in versions.items()), "运行期间输入已改变")
        audit.update(status="passed", patients=len(splits), nodules=len(detail),
                     rows={k:len(v) for k,v in tables.items()}, primary_result=metrics.iloc[0].to_dict())
        save()
        print(tables["summary"].round(7).to_string(index=False))
        print(tables["folds"].query("unit == 'nodule' and target == 'net_gain'").round(7).to_string(index=False))
        print("delta_mse 为正表示加入分歧数后误差更低。omit 行只汇总剩余折已有预测。")
        print(f"审核通过，耗时 {time.monotonic()-start:.1f} 秒。结果目录 {dest}")
    except Exception as exc:
        audit.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        print(f"审核失败，详见 {dest / 'audit.json'}")
        raise


if __name__ == "__main__":
    main()
