"""Step15-14  合成轮廓扰动下的纹理检索稳健性。使用 Step4 的 PyRadiomics 环境。
仅用训练集历史 OOF。固定原体积、候选、分折、标准化和评价对。
主分析只改变查询轮廓，补充分析同时改变参考库轮廓。无模型训练。
"""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
import logging
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import freeze_support
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import radiomics
from radiomics import featureextractor

ROOT = Path(r"H:\LIDC-IDRI-H1")
OUTPUT = ROOT / "step15" / "14_mask_robustness"
RUN13 = None  # 多个审核通过的版本时，填入指定 Step15-13 时间戳目录的完整路径
WORKERS = 3  # 内存有限时可改成 1
BOOT = 2000
SEED = 42
FOLDS = range(1, 6)
SHIFT = ("z_minus", "z_plus", "y_minus", "y_plus", "x_minus", "x_plus")
MASKS = ("original", "dilate", "erode") + SHIFT
RULE = "nearest_volume"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def progress(title, n, total, start):
    elapsed = time.monotonic() - start
    print(f"{title} {n}/{total} ({100*n/total:.1f}%)，已用 {elapsed:.1f} 秒，"
          f"预计本阶段剩余 {elapsed*(total-n)/n:.1f} 秒", flush=True)


def inputs(meta):
    choices = []
    for path in (ROOT / "step15" / "13_double_size_control").glob("*/audit.json"):
        a = load(path)
        if a.get("status") == "passed" and a.get("experiment") == "Step15-13":
            choices.append(path.parent)
    if RUN13:
        choices = [p for p in choices if p.resolve() == Path(RUN13).resolve()]
    check(len(choices) == 1, f"需唯一通过审核的 Step15-13，请指定 RUN13。候选 {choices}")
    src = choices[0]
    meta["source"] = str(src)
    versions = meta["input_sha256"]

    def track(path, expected=None):
        value = sha(path)
        check(expected is None or value == expected, f"历史文件版本不一致 {path}")
        versions[str(path)] = value
        return path

    a = load(track(src / "audit.json"))
    check(a["scope"] == "train_oof" and a["rule"] == RULE and a["k"] == 5
          and a["main_limit"] == 1.25 and a["seed"] == SEED and a["bootstrap"] == BOOT,
          "Step15-13 方案不同")
    prev = Path(a["source"])
    hist = {Path(k): v for k, v in a["input_sha256"].items()}
    b = load(track(prev / "audit.json", hist[prev / "audit.json"]))
    check(b["status"] == "passed", "Step15-12 未通过")
    train = ROOT / "step3_random" / "train.csv"
    feat = ROOT / "step4_radiomics" / "full" / "train_features.csv"
    check(b["input_sha256"].get(str(feat)) == sha(feat),
          "与 Step15-12 的训练纹理文件不一致")
    tr = read(track(train, hist[train])).set_index("nodule_id")
    ft = read(track(feat, b["input_sha256"][str(feat)])).set_index("nodule_id")
    cfg = load(track(feat.parent / "radiomics_config.json"))
    cols = cfg["feature_columns"]
    check(cfg["input_csv_sha256"]["train.csv"] == sha(train) and cfg["mode"] == "full"
          and cfg["image_types"] == ["Original"] and not cfg["settings"]["force2D"]
          and cols == [c for c in ft if c.startswith("original_")] and len(cols) == 56,
          "Step4 训练配置异常")
    d = read(track(src / "query_coverage.csv")).set_index("nodule_id").sort_index()
    check(len(d) == 589 and d.index.is_unique and d.patient_id.nunique() == 370
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and set(d.heldout_fold) == set(FOLDS) and set(d.label) == {0, 1}
          and d.label.sum() == 285 and d.eligible.sum() == 583, "患者、标签或分折异常")
    for t in (tr, ft):
        check(t.index.is_unique and set(t.index) == set(d.index) and t.split.eq("train").all()
              and t.loc[d.index].patient_id.eq(d.patient_id).all()
              and t.loc[d.index].label.eq(d.label).all(), "训练清单或特征身份不符")
    tr = tr.loc[d.index]
    check(tr.output_audit.eq("passed").all() and tr.resampled_mask_voxels.eq(d.volume_mm3).all(),
          "原始 VOI 审核或体积异常")
    x = ft.loc[d.index, cols].to_numpy(float)
    check(np.isfinite(x).all(), "历史纹理异常")
    bankfile = prev / "candidate_bank_125.csv"
    bank = read(track(bankfile, hist[bankfile]))
    bank = bank[bank.rule == RULE].copy()
    linksfile = prev / "neighbors.csv"
    links = read(track(linksfile, hist[linksfile]))
    links = links[(links.rule == RULE) & (links.ratio_limit == 1.25) & (links.method == "texture")]
    ids = d.index[d.eligible == 1]
    check(set(bank.query_nodule_id) == set(ids) == set(links.query_nodule_id)
          and len(links) == 5*len(ids), "参考库或近邻清单不完整")
    old = links.pivot(index="query_nodule_id", columns="rank", values="neighbor_nodule_id")
    check(list(old.columns) == list(range(1, 6)), "近邻名次异常")
    main = read(track(src / "main_predictions.csv")).set_index("nodule_id")
    check(main.index.is_unique and set(main.index) == set(ids)
          and main.loc[ids].heldout_fold.eq(d.loc[ids].heldout_fold).all(), "历史预测异常")
    pairs = read(track(src / "pair_detail.csv"))
    hi, lo = (d.index.get_indexer(pairs[c]) for c in ("M_id", "B_id"))
    check(len(pairs) == 750 and min(hi.min(), lo.min()) >= 0, "结节对清单不符")
    f = d.heldout_fold.to_numpy()
    y = d.label.to_numpy()
    pt = d.patient_id.to_numpy()
    v = d.volume_mm3.to_numpy()
    ok = d.eligible.to_numpy() == 1
    i, j = np.where((y[:, None] == 1) & (y[None, :] == 0) & ok[:, None] & ok[None, :]
                    & (f[:, None] == f[None, :]) & (pt[:, None] != pt[None, :])
                    & (100*np.maximum.outer(v, v) <= 125*np.minimum.outer(v, v)))
    check(set(zip(i, j)) == set(zip(hi, lo)) and len(i) == len(hi)
          and np.array_equal(f[hi], pairs.heldout_fold)
          and np.array_equal(np.sign(v[hi]-v[lo]), pairs.direction), "评价对与原折不一致")
    primary = read(track(src / "primary.csv"))
    return d, tr, cfg, x, bank, old, main, pairs, hi, lo, primary


def initialize(cfg):
    global extractor, columns
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    radiomics.setVerbosity(logging.ERROR)
    columns = cfg["feature_columns"]
    groups = {}
    for c in columns:
        typ, family, name = c.split("_", 2)
        check(typ == "original", "不支持滤波特征")
        groups.setdefault(family, []).append(name)
    extractor = featureextractor.RadiomicsFeatureExtractor(**cfg["settings"])
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.disableAllFeatures()
    extractor.enableFeaturesByName(**groups)


def contours(mask):
    # zyx 数组，移出部分置零；不允许绕回或截断。
    yield "original", mask, ""
    shifts = []
    for k, name in enumerate(SHIFT):
        axis = k // 2
        a, b = [slice(None)]*3, [slice(None)]*3
        a[axis], b[axis] = slice(1, None), slice(None, -1)
        if k % 2:
            a, b = b, a
        moved = np.zeros_like(mask)
        moved[tuple(b)] = mask[tuple(a)]
        shifts.append(moved)
        yield name, moved, "outside_voi" if moved.sum() != mask.sum() else ""
    clipped = any(m.sum() != mask.sum() for m in shifts)
    yield "dilate", np.logical_or.reduce([mask]+shifts), "outside_voi" if clipped else ""
    yield "erode", np.logical_and.reduce([mask]+shifts), ""


def extract_one(row):
    nid = row["nodule_id"]
    with np.load(row["volume_path"], allow_pickle=False) as data:
        for name in ("patient_id", "nodule_id", "study_uid", "series_uid", "label"):
            check(str(data[name].item()) == str(row[name]), f"{nid} 身份异常 {name}")
        image, mask = data["image_hu"], data["mask"]
        check(image.shape == mask.shape == (64, 64, 64) and image.dtype == np.float32
              and np.isfinite(image).all() and mask.dtype == np.uint8 and mask.max() == 1
              and mask.sum() == row["resampled_mask_voxels"]
              and str(data["array_order"].item()).lower() == "zyx", f"{nid} VOI 异常")
        for arr, field in [(image, "image_sha256"), (mask, "mask_sha256")]:
            check(hashlib.sha256(np.ascontiguousarray(arr)).hexdigest() == row[field],
                  f"{nid} 数据哈希异常 {field}")
        ct = sitk.GetImageFromArray(image)
        spacing = data["spacing_xyz_mm"].astype(float).ravel()
        check(np.allclose(spacing, [1, 1, 1]), "间距不符")
        ct.SetSpacing(spacing.tolist())
        ct.SetOrigin(data["origin_lps_mm"].astype(float).ravel().tolist())
        ct.SetDirection(data["direction_lps"].astype(float).ravel().tolist())
    result = {}
    for name, roi, reason in contours(mask.astype(bool)):
        count = int(roi.sum())
        if not count:
            reason = "empty"
        elif any(np.count_nonzero(roi.any(axis=ax)) < 2 for ax in ((0, 1), (0, 2), (1, 2))):
            reason = "not_3d"
        values = np.full(len(columns), np.nan)
        if not reason:
            m = sitk.GetImageFromArray(roi.astype(np.uint8))
            m.CopyInformation(ct)
            try:
                features = extractor.execute(ct, m, voxelBased=False)
            except ValueError as exc:
                if name == "original":
                    raise
                result[name] = (count, "extraction_error: "+str(exc), values)
                continue
            values = np.array([float(features[c]) for c in columns])
            if not np.isfinite(values).all():
                reason = "nonfinite"
                values[:] = np.nan
        result[name] = (count, reason, values)
    return result


def extract(tr, cfg, x, out):
    rows = tr.reset_index().to_dict("records")
    arrays = {m: np.full_like(x, np.nan) for m in MASKS}
    records = []
    start = time.monotonic()
    max_error = 0.
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=initialize, initargs=(cfg,)) as pool:
        for i, result in enumerate(pool.map(extract_one, rows)):
            nid = rows[i]["nodule_id"]
            for name, (size, reason, vec) in result.items():
                arrays[name][i] = vec
                records.append(dict(nodule_id=nid, patient_id=rows[i]["patient_id"], mask=name,
                                    voxels=size, reason=reason, valid=int(not reason),
                                    qc_flags=rows[i]["qc_flags"]))
            orig = arrays["original"][i]
            check(np.allclose(orig, x[i], atol=1e-7, rtol=1e-6), f"{nid} 原始纹理复算失败，请检查 Step4 环境")
            max_error = max(max_error, float(np.max(np.abs(orig-x[i])/np.maximum(1, np.abs(x[i])))))
            if i == 0 or (i+1) % 20 == 0 or i+1 == len(rows):
                progress("[3/5] 复算原图及 8 种扰动", i+1, len(rows), start)
    np.savez_compressed(out/"features.npz", nodule_id=tr.index.to_numpy(str),
                        columns=np.asarray(cfg["feature_columns"]), **arrays)
    return arrays, pd.DataFrame(records), max_error

def patient_draws(d):
    rng=np.random.default_rng(SEED)
    patients,idx=np.unique(d.patient_id.to_numpy(),return_inverse=True)
    fold=d.groupby("patient_id").heldout_fold.first().reindex(patients).to_numpy()
    counts=np.zeros((BOOT,len(patients)),np.int32)
    for f in FOLDS:
        mask=fold==f
        n=int(mask.sum())
        counts[:,mask]=rng.multinomial(n,np.full(n,1/n),size=BOOT)
    check((counts.sum(axis=1)==len(patients)).all(),"患者重采样异常")
    return counts[:,idx]


def interval(a):
    keep=np.asarray(a)[np.isfinite(a)]
    if len(keep)<.95*BOOT:
        return np.nan,np.nan
    return tuple(np.percentile(keep,[2.5,97.5]))


def draw_stats(plan,mask,weights,balanced):
    """按折和方向累计。每轮患者抽样对所有方法共用。在每折内将大/小方向权重压到相等。
    两侧各取 min(n+, n-) 等效权重，同体积原权保留，缺少一侧的折只保留同体积结节对。
    """
    fc,dr=plan["f"][mask],plan["direction"][mask]
    i,j=plan["i"][mask],plan["j"][mask]
    credit=plan["score"][mask]
    count=len(weights)
    score=np.full((count,credit.shape[1]),np.nan)
    total=np.zeros(count)
    if not len(i):
        return score,total
    ix=[]
    for f in FOLDS:
        sections=[np.flatnonzero((fc==f)&(dr==k)) for k in (1,-1,0)]
        ix.append(sections)
    for first in range(0,count,50):
        last=min(count,first+50)
        w=weights[first:last]
        wt=(w[:,i]*w[:,j]).astype(float)
        if balanced:
            for larger,smaller,_ in ix:
                a,b=wt[:,larger].sum(axis=1),wt[:,smaller].sum(axis=1)
                shared=np.minimum(a,b)
                for ids,den in [(larger,a),(smaller,b)]:
                    scale=np.divide(shared,den,out=np.zeros_like(shared),where=den>0)
                    wt[:,ids]*=scale[:,None]
        den=wt.sum(axis=1)
        num=np.einsum("bi,ik->bk",wt,credit,optimize=False)
        score[first:last]=np.divide(num,den[:,None],out=np.full_like(num,np.nan),where=den[:,None]>0)
        total[first:last]=den
    return score,total



def normalize(x):
    z = x.astype(np.float32)
    return z/np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


def retrieve(d, x, bank, old, main, arrays):
    folds = d.heldout_fold.to_numpy()
    patients = d.patient_id.to_numpy()
    labels = d.label.to_numpy()
    size = d.volume_mm3.to_numpy()
    ids = d.index.to_numpy()
    pools = {}
    for qid, block in bank.groupby("query_nodule_id", sort=False):
        q = d.index.get_loc(qid)
        ref = d.index.get_indexer(block.candidate_nodule_id)
        check((ref >= 0).all() and len(ref) >= 5 and (folds[ref] != folds[q]).all()
              and (patients[ref] != patients[q]).all() and len(set(patients[ref])) == len(ref)
              and (np.maximum(size[ref], size[q])*100 <= 125*np.minimum(size[ref], size[q])).all()
              and np.array_equal(patients[ref], block.candidate_patient_id)
              and len(ref) == main.loc[qid, "pool_nodules"], f"{qid} 候选患者异常")
        pools[q] = ref, block.texture_cosine.to_numpy()
    records = []
    predictions = {}
    for fold in FOLDS:
        fit = x[folds != fold]
        keep = np.var(fit, axis=0) > 0
        mu, sd = fit[:, keep].mean(axis=0), fit[:, keep].std(axis=0)
        check((sd > 0).all(), "训练折标准化异常")

        def transform(raw):
            return normalize((raw[:, keep]-mu)/sd)

        base = transform(x)
        held = np.flatnonzero(folds == fold)
        sim = np.clip(base[held] @ base.T, -1, 1)
        for mask in (MASKS if arrays else ('original',)):
            z = base if mask == "original" else transform(arrays[mask])
            valid = np.isfinite(z).all(axis=1)
            for scope in (["baseline"] if mask == "original" else ["query", "both"]):
                key = scope + "_" + mask
                scores = predictions.setdefault(key, np.full(len(d), np.nan))
                matrix = sim if mask == "original" else np.clip(z[held] @ (z if scope == "both" else base).T, -1, 1)
                for pos, q in enumerate(held):
                    if q not in pools:
                        continue
                    ref, cosine = pools[q]
                    nid = ids[q]
                    baseline_ids = old.loc[nid].to_numpy()
                    if mask == "original":
                        check(np.allclose(sim[pos, ref], cosine, atol=4e-6, rtol=0),
                              f"{nid} 原始余弦无法复现")
                    reason = ""
                    if not valid[q]:
                        reason = "invalid_query"
                    elif scope == "both" and not valid[ref].all():
                        reason = "incomplete_bank"
                    row = dict(scope=scope, mask=mask, nodule_id=nid, heldout_fold=fold,
                               patient_id=patients[q], pool=len(ref), reason=reason,
                               original=main.at[nid, "texture"], volume=main.at[nid, "volume"])
                    if not reason:
                        similarity = matrix[pos, ref]
                        # 极接近的相似度会受 BLAS 舍入影响。原始组先核查复算排名，再沿用历史名次。
                        chosen = ref[np.argsort(-similarity, kind="stable")[:5]]
                        if mask == "original":
                            historical = d.index.get_indexer(baseline_ids)
                            check(set(historical).issubset(set(ref))
                                  and np.allclose(matrix[pos, historical], matrix[pos, chosen], atol=4e-6, rtol=0),
                                  f"{nid} 原始 Top5 无法复现")
                            row["rank_roundoff"] = int(not np.array_equal(chosen, historical))
                            chosen = historical
                        votes = labels[chosen].sum()/5.
                        scores[q] = votes
                        overlap = len(set(ids[chosen]) & set(baseline_ids))/5
                        row.update(probability=votes, overlap_at_5=overlap,
                                   changed=int(votes != row["original"]),
                                   flip=int((votes >= .5) != (row["original"] >= .5)),
                                   **{f"neighbor_{k}": val for k, val in enumerate(ids[chosen], 1)})
                    records.append(row)
        if arrays:
            print(f"[4/5] 第 {fold}/5 折检索完成", flush=True)
    check(np.allclose(predictions["baseline_original"], main.texture.reindex(d.index), equal_nan=True),
          "原始纹理投票分数与历史不符")
    return predictions, pd.DataFrame(records)


def credit(scores, i, j):
    a, b = scores[i], scores[j]
    return np.where(np.isfinite(a) & np.isfinite(b), (a > b)*1. + (a == b)*.5, np.nan)


def analyze(d, pairs, i, j, primary, predictions, cases, main):
    detail = pairs[["heldout_fold", "M_id", "B_id", "direction", "texture", "volume"]].copy()
    base = credit(predictions["baseline_original"], i, j)
    volume = credit(main.volume.reindex(d.index).to_numpy(), i, j)
    check(np.array_equal(base, pairs.texture) and np.array_equal(volume, pairs.volume),
          "原始结节对的逐对得分未复现")
    weights = np.vstack([np.ones((1, len(d)), dtype=int), patient_draws(d)])
    results, fold_rows = [], []
    start = time.monotonic()
    credits = {key: credit(val, i, j) for key, val in predictions.items()}
    for scope in (("query", "both") if len(credits) > 1 else ()):
        # 同一对须六方向均可计算。先在每对上平均排序得分，避免将平移当成独立病例。
        credits[scope+"_shift_mean"] = np.mean([credits[scope+"_"+s] for s in SHIFT], axis=0)
    for n, (key, values) in enumerate(credits.items(), 1):
        scope, mask = key.split("_", 1)
        detail[key] = values
        good = np.isfinite(values)
        plan = dict(i=i, j=j, f=pairs.heldout_fold.to_numpy(), direction=pairs.direction.to_numpy(),
                    score=np.column_stack([values, base, volume]))
        members = np.unique(np.r_[i[good], j[good]])
        sub = cases[(cases.scope == scope) & (cases["mask"].isin(SHIFT) if mask == "shift_mean"
                                              else cases["mask"].eq(mask))]
        usable = sub[sub.reason == ""]
        if mask == "shift_mean":
            counts = usable.groupby("nodule_id").size()
            usable = usable[usable.nodule_id.isin(counts[counts == 6].index)]
        for fold in FOLDS:
            use = good & (plan["f"] == fold)
            fold_rows.append(dict(scope=scope, mask=mask, fold=fold, pairs=int(use.sum()),
                                  delta_volume=np.mean(values[use]-volume[use]) if use.any() else np.nan,
                                  delta_original=np.mean(values[use]-base[use]) if use.any() else np.nan))
        for mode in ("ordinary", "balanced"):
            score, total = draw_stats(plan, good, weights, mode == "balanced")
            if not total[0]:
                score[:] = np.nan
            cur, orig, vol = score.T
            delta = cur-vol
            change = cur-orig
            low, high = interval(delta[1:])
            left, right = interval(change[1:])
            if scope == "baseline":
                hist = primary[(primary["mode"] == mode) & (primary.method == "texture")
                               & (primary.reference == "volume") & (primary.rule == RULE)]
                check(len(hist) == 1 and np.allclose([cur[0], vol[0], delta[0], low, high],
                      hist.iloc[0][["method_score", "reference_score", "delta", "ci_low", "ci_high"]].to_numpy(float),
                      atol=1e-8, rtol=0), "Step15-13 点估计或置信区间复现失败")
            row = dict(scope=scope, mask=mask, mode=mode, queries=usable.nodule_id.nunique(),
                       pairs=int(good.sum()), coverage=good.mean(), nodules=len(members),
                       patients=d.iloc[members].patient_id.nunique(), effective_weight=total[0],
                       texture=cur[0], original_same_pairs=orig[0], volume_same_pairs=vol[0],
                       delta_volume=delta[0], ci_low=low, ci_high=high,
                       delta_original=change[0], change_low=left, change_high=right,
                       valid_boot=int(np.isfinite(delta[1:]).sum()),
                       overlap_at_5=usable.overlap_at_5.mean(), flip_rate=usable.flip.mean(),
                       vote_change_rate=usable.changed.mean())
            if mode == "ordinary":
                # 所有缺失对按 0 分和 1 分处理，给出全组差值的极端界限，并非置信区间。
                row["missing_lower"] = np.nan_to_num(values, nan=0).mean()-volume.mean()
                row["missing_upper"] = np.nan_to_num(values, nan=1).mean()-volume.mean()
            results.append(row)
        if len(credits) > 1:
            progress("[5/5] 配对患者 bootstrap", n, len(credits), start)
    return pd.DataFrame(results), pd.DataFrame(fold_rows), detail


def main():
    start = time.monotonic()
    out = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"输出目录 {out}，预计约 3～20 分钟，以实测进度为准。", flush=True)
    meta = dict(status="running", experiment="Step15-14", scope="train_oof", input_sha256={},
                bootstrap=BOOT, seed=SEED, workers=WORKERS, rule=RULE, k=5, main_limit=1.25,
                versions=dict(numpy=np.__version__, pandas=pd.__version__, sitk=sitk.Version_VersionString(),
                              radiomics=radiomics.__version__),
                primary="query only, ordinary, dilation and erosion vs fixed volume, plus six-shift mean",
                secondary="both: require every original candidate and query to be valid. No substitutions.",
                transform="1 mm six-connected cross, array axes zyx. Original volume, scaling and banks frozen.",
                endpoint="Same-fold physician suspicion concordance, ties 0.5. Fixed texture voting.",
                limits="Synthetic contours, not reader disagreement. Fixed OOF, paired patient draws within fold. "
                       "Exploratory percentile intervals without multiplicity adjustment. Missing bounds are not CIs.")

    def audit():
        meta["elapsed_seconds"] = round(time.monotonic()-start, 2)
        tmp = out / "audit.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(out / "audit.json")

    audit()
    try:
        print("[1/5] 核对历史文件、患者和结节对", flush=True)
        d, tr, cfg, x, bank, old, hist, pairs, i, j, primary = inputs(meta)
        meta.update(patients=d.patient_id.nunique(), nodules=len(d), pairs=len(pairs), patient_overlap=0)
        print("[2/5] 用原始特征复核候选库、余弦和历史排序", flush=True)
        base_pred, base_cases = retrieve(d, x, bank, old, hist, {})
        analyze(d, pairs, i, j, primary, base_pred, base_cases, hist)
        print("原始排序及置信区间复现通过。开始提取。", flush=True)
        arrays, qc, error = extract(tr, cfg, x, out)
        meta["max_scaled_feature_error"] = error
        pred, cases = retrieve(d, x, bank, old, hist, arrays)
        summary, folds, detail = analyze(d, pairs, i, j, primary, pred, cases, hist)
        coverage = qc.groupby("mask").valid.agg(["size", "sum"]).reset_index()
        coverage.columns = ["mask", "total", "valid"]
        coverage["invalid"] = coverage.total-coverage.valid
        tables = dict(summary=summary, folds=folds, pair_scores=detail, predictions=cases,
                      mask_qc=qc, invalid_masks=qc[qc.valid == 0], coverage=coverage)
        check(len(qc) == len(d)*len(MASKS) and len(cases) == len(hist)*17 and len(summary) == 38
              and not cases.duplicated(["nodule_id", "scope", "mask"]).any()
              and len(detail) == 750 and len(folds) == 95, "输出计数异常")
        for name, df in tables.items():
            path = out / (name+".csv")
            df.to_csv(path, encoding="utf-8-sig", index=False)
            back = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, na_values=[""])
            pd.testing.assert_frame_equal(df.reset_index(drop=True).replace("", np.nan), back,
                                          check_dtype=False, atol=1e-10, rtol=1e-10)
        with np.load(out/"features.npz", allow_pickle=False) as archive:
            check(np.array_equal(archive["nodule_id"], d.index.to_numpy(str))
                  and list(archive["columns"]) == cfg["feature_columns"], "特征 ID 或列名不符")
            for name in MASKS:
                check(np.array_equal(archive[name], arrays[name], equal_nan=True), "特征回读不符")
        for path, digest in meta["input_sha256"].items():
            check(sha(path) == digest, f"运行中输入发生变化 {path}")
        meta.update(status="passed", rows={k: len(v) for k, v in tables.items()},
                    invalid_masks=int((qc.valid == 0).sum()),
                    output_sha256={p.name: sha(p) for p in out.iterdir() if p.suffix in (".csv", ".npz")})
        audit()
        show = summary[(summary["mode"] == "ordinary") & summary.scope.isin(["baseline","query"])
                       & summary["mask"].isin(["original","dilate","erode","shift_mean"])]
        print(show[["mask","pairs","texture","delta_volume","ci_low","ci_high",
                    "delta_original","change_low","change_high","overlap_at_5"]].to_string(index=False))
        print(f"审核通过，总耗时 {time.monotonic()-start:.1f} 秒。结果目录 {out}")
    except BaseException:
        meta.update(status="failed", error=traceback.format_exc())
        audit()
        print(f"审核失败，详见 {out/'audit.json'}")
        raise


if __name__ == "__main__":
    freeze_support()
    main()
