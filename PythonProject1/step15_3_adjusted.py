r"""Step15-3 近邻评分分歧与 TGRA 净纠错收益的调整后关联。
PyCharm 直接运行。仅依赖 numpy、pandas，输入是训练集已有的折外预测。
每个结节等权，按患者成簇重采样，固定原始预测、参考库和原分折。
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(r"H:\LIDC-IDRI-H1\step15")
SOURCE = ROOT / "2_gain" / "20261225_232523_953015"
OUTPUT = ROOT / "3_adjusted"
SEED = 42
BOOT = 2000
FOLDS = [1, 2, 3, 4, 5]
PRIMARY = "M2_vote_pattern"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False,
                       float_precision="round_trip")


def read_cases():
    audit = json.loads((SOURCE / "audit.json").read_text(encoding="utf-8-sig"))
    check(audit["status"] == "passed" and audit["scope"] == "train_oof"
          and audit["threshold"] == 0.5 and audit["unit"] == "nodule", "Step15-2 状态或范围异常")
    src = Path(audit["source"])
    for name, old in audit["source_sha256"].items():
        check(digest(src / name) == old, f"Step15-1 输入已变化 {name}")
    base = read(src / "cases.csv").set_index("nodule_id", verify_integrity=True)
    d = read(SOURCE / "gain_cases.csv").set_index("nodule_id", verify_integrity=True)
    check(len(d) == audit["rows"]["gain_cases"] == 589 and set(base.index) == set(d.index),
          "结节覆盖不一致")
    base = base.loc[d.index]
    pd.testing.assert_frame_equal(base, d[base.columns], check_dtype=False, atol=1e-12, rtol=0)
    check(d.patient_id.nunique() == 370 and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and set(d.heldout_fold) == set(FOLDS) and set(d.label) == {0, 1}, "患者分折或标签异常")
    # 兼容先前版本的列名。
    for key, pattern in [("disputed_count", r"^dis.*_count$"), ("mean_readers", r"^mean_.*ers$"),
                         ("mean_distance_to_3", r"^mean_.*_3$"),
                         ("mean_reference_log_volume", r"^mean_.*log_volume$")]:
        if key not in d:
            matches = d.filter(regex=pattern).columns
            check(len(matches) == 1, f"无法定位字段 {key}")
            d[key] = d[matches[0]]
    fields = ["vote", "probability_M", "volume_mm3", "confidence", "disputed_count",
              "high_count", "mean_readers", "mean_distance_to_3", "mean_reference_log_volume"]
    check(np.isfinite(d[fields].to_numpy(dtype=float)).all(), "输入存在非有限值")
    check(d.volume_mm3.gt(0).all() and d.vote.between(0, 1).all()
          and d.probability_M.between(0, 1).all() and d.disputed_count.isin(range(6)).all()
          and d.high_count.isin(range(6)).all()
          and np.allclose(d.confidence, 2*(d.vote-0.5).abs(), atol=1e-12, rtol=0),
          "体积、置信度、概率或近邻计数异常")
    vote_error = d.vote.ge(0.5).ne(d.label).astype(int)
    tgra_error = d.probability_M.ge(0.5).ne(d.label).astype(int)
    gain = vote_error - tgra_error
    brier = (d.vote-d.label)**2 - (d.probability_M-d.label)**2
    check(d.net_gain.eq(gain).all() and d.corrected.eq(gain == 1).all()
          and d.introduced.eq(gain == -1).all()
          and np.allclose(brier, d.brier_gain, atol=1e-12, rtol=0), "逐例收益与复算不一致")
    d["minority"] = np.minimum(d.high_count, 5-d.high_count)
    for name, subset in [("gain_all.csv", d), ("gain_3v2.csv", d[d.minority == 2])]:
        tbl = read(SOURCE / name).set_index("group", verify_integrity=True)
        for key in ["all", "0", "1", "2", "3", "4", "5"]:
            g = subset if key == "all" else subset[subset.disputed_count == int(key)]
            expected = [len(g), g.patient_id.nunique(), g.corrected.sum(), g.introduced.sum(), g.net_gain.sum()]
            cols = ["nodules", "patients", "corrected", "introduced", "net_correct"]
            check(tbl.loc[key, cols].tolist() == expected, f"分组复核失败 {name} {key}")
    return d.sort_index()


def design(d, model):
    # 分歧数作为连续变量。其他连续量中心化、标准化，仅改善数值条件。
    x = pd.DataFrame(index=d.index)
    x["intercept"] = 1.0
    if model != "M0_unadjusted":
        for name, values in [("log_volume", np.log(d.volume_mm3)), ("confidence", d.confidence)]:
            z = (values-values.mean()) / values.std(ddof=0)
            x[name] = z
            x[name+"_sq"] = z*z
        x["vote_M"] = d.vote.ge(0.5).astype(float)
        for fold in sorted(d.heldout_fold.unique())[1:]:
            x[f"fold_{fold}"] = d.heldout_fold.eq(fold).astype(float)
    if model in (PRIMARY, "M3_neighbors", "S_label"):
        x["vote_4_1"] = d.minority.eq(1).astype(float)
        x["vote_3_2"] = d.minority.eq(2).astype(float)
    if model == "M3_neighbors":
        for col in ["mean_readers", "mean_distance_to_3", "mean_reference_log_volume"]:
            x[col] = (d[col]-d[col].mean()) / d[col].std(ddof=0)
    if model == "S_label":
        # 仅检查标签构成影响。真值不可进入后续部署模型。
        x["observed_M"] = d.label
    x["disputed_count"] = d.disputed_count
    check(np.isfinite(x.to_numpy()).all(), f"{model} 设计矩阵异常")
    return x


def fit(d, model, rng, tick):
    matrix = design(d, model)
    x = matrix.to_numpy(dtype=float)
    # 第一列系数的单位为准确率差的百分点，第二列为 Brier 分数差。
    y = np.column_stack([100*d.net_gain, d.brier_gain])
    coef, _, rank, _ = np.linalg.lstsq(x, y, rcond=None)
    check(rank == x.shape[1], f"{model} 设计矩阵不满秩")
    patients, inverse = np.unique(d.patient_id.to_numpy(), return_inverse=True)
    draws = np.empty((BOOT, 2))
    valid = 0
    for i in range(BOOT):
        # 抽中一位患者时保留其所有结节。抽中多次等价于按次数重复所有行。
        ids = rng.integers(len(patients), size=len(patients))
        weight = np.sqrt(np.bincount(ids, minlength=len(patients))[inverse])[:, None]
        beta, _, r, _ = np.linalg.lstsq(x*weight, y*weight, rcond=None)
        if r == x.shape[1] and np.isfinite(beta).all():
            draws[valid] = beta[-1]
            valid += 1
        if (i+1) % 250 == 0 or i+1 == BOOT:
            tick(i+1)
    check(valid >= 0.95*BOOT, f"{model} 有效重采样过少 {valid}/{BOOT}")
    lo, hi = np.percentile(draws[:valid], [2.5, 97.5], axis=0)
    result = dict(model=model, nodules=len(d), patients=len(patients),
                  corrected=int(d.corrected.sum()), introduced=int(d.introduced.sum()),
                  gain_pp=float(coef[-1, 0]), gain_lo=float(lo[0]), gain_hi=float(hi[0]),
                  brier_gain=float(coef[-1, 1]), brier_lo=float(lo[1]), brier_hi=float(hi[1]),
                  valid_boot=valid, terms=" + ".join(matrix.columns))
    return result, pd.DataFrame(draws[:valid], columns=["gain_pp", "brier_gain"])


def descriptive(d):
    rows = []
    for scope, part in [("all", d), ("3v2", d[d.minority == 2])]:
        subsets = [("all", part), ("omit_3", part[part.heldout_fold != 3])]
        subsets += [(f"fold_{k}", part[part.heldout_fold == k]) for k in FOLDS]
        for fold, sub in subsets:
            for group, g in [("all", sub), ("0-2", sub[sub.disputed_count <= 2]),
                             ("3-5", sub[sub.disputed_count >= 3])]:
                rows.append(dict(scope=scope, fold=fold, group=group, patients=g.patient_id.nunique(),
                                 nodules=len(g), corrected=int(g.corrected.sum()),
                                 introduced=int(g.introduced.sum()), net_correct=int(g.net_gain.sum()),
                                 net_gain_pp=100*g.net_gain.mean(), brier_gain=g.brier_gain.mean(),
                                 M_count=int(g.label.sum()), mean_confidence=g.confidence.mean(),
                                 median_volume_mm3=g.volume_mm3.median()))
    return pd.DataFrame(rows)


def main():
    start = time.monotonic()
    dest = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True, exist_ok=False)
    report = dict(status="running", source=str(SOURCE), seed=SEED, boot=BOOT, primary=PRIMARY,
                  scope="train_oof", unit="nodule", cluster="patient_id",
                  method="OLS, patient pairs bootstrap, percentile 95% CI, fixed OOF predictions",
                  gain_pp="每多一个有评分分歧的近邻，净纠错率变化的百分点数",
                  brier_gain="投票平方误差减去TGRA平方误差，正值表示TGRA占优",
                  sensitivity="逐次去掉一折，S_label 额外调整真实标签，3:2 仅描述",
                  versions={"numpy": np.__version__, "pandas": pd.__version__})

    def save():
        report["elapsed_seconds"] = round(time.monotonic()-start, 3)
        path = dest / "audit.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
        check(json.loads(path.read_text(encoding="utf-8")) == report, "报告回读不一致")

    print(f"输出目录 {dest}\n预计约 5～90 秒，依 CPU 而定。", flush=True)
    try:
        print("[1/4] 核对两个步骤的输入和逐结节收益", flush=True)
        files = [SOURCE / n for n in ("audit.json", "gain_cases.csv", "gain_all.csv", "gain_3v2.csv")]
        report["input_sha256"] = {p.name: digest(p) for p in files}
        d = read_cases()
        print(f"[2/4] {len(d)} 个结节，{d.patient_id.nunique()} 位患者，生成逐折描述表", flush=True)
        summary = descriptive(d)
        models = ["M0_unadjusted", "M1_base", PRIMARY, "M3_neighbors", "S_label"]
        jobs = [(name, 0) for name in models] + [(PRIMARY, k) for k in FOLDS]
        results, boot_tables = [], []
        t0 = time.monotonic()
        for j, (name, excluded) in enumerate(jobs):
            part = d if not excluded else d[d.heldout_fold != excluded]
            rng = np.random.default_rng(SEED)

            def tick(i):
                done, total = j*BOOT+i, len(jobs)*BOOT
                elapsed = time.monotonic()-t0
                print(f"[3/4] {name} 排除折={excluded}（0表示全用） {done}/{total} "
                      f"已用 {time.monotonic()-start:.1f} 秒，预计剩余 {elapsed*(total-done)/done:.1f} 秒",
                      flush=True)

            result, draws = fit(part, name, rng, tick)
            result["excluded_fold"] = excluded
            results.append(result)
            boot_tables.append(draws.assign(model=name, excluded_fold=excluded))
        print("[4/4] 回读各表，复核主系数、置信区间和病例总数", flush=True)
        stats = pd.DataFrame(results)
        check(np.isfinite(stats.drop(columns=["model", "terms"]).to_numpy(dtype=float)).all(),
              "回归结果出现非有限值")
        main_row = results[2]
        x = design(d, PRIMARY).to_numpy()
        # 用残差回归独立验证主系数。
        resid = x[:, -1] - x[:, :-1] @ np.linalg.lstsq(x[:, :-1], x[:, -1], rcond=None)[0]
        independent = (resid @ (100*d.net_gain.to_numpy())) / (resid @ resid)
        check(abs(independent-main_row["gain_pp"]) < 1e-8, "主系数复算失败")
        tables = {"adjusted_effects": stats[stats.excluded_fold == 0],
                  "leave_one_fold_out": stats[stats.excluded_fold != 0],
                  "subgroups": summary, "bootstrap": pd.concat(boot_tables, ignore_index=True)}
        for key, table in tables.items():
            path = dest / (key+".csv")
            table = table.reset_index(drop=True)
            table.to_csv(path, index=False, encoding="utf-8-sig")
            back = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
            pd.testing.assert_frame_equal(table, back, check_dtype=False, check_exact=True)
        saved = read(dest / "bootstrap.csv")
        for row in results:
            match = saved[(saved.model == row["model"]) & (saved.excluded_fold == row["excluded_fold"])]
            check(len(match) == row["valid_boot"], "重采样次数不符")
            for col, low, high in [("gain_pp", "gain_lo", "gain_hi"), ("brier_gain", "brier_lo", "brier_hi")]:
                check(np.allclose(np.percentile(match[col], [2.5, 97.5]), [row[low], row[high]],
                                  atol=1e-10, rtol=0), "区间复算失败")
        check(report["input_sha256"] == {p.name: digest(p) for p in files}, "运行期间输入变化")
        report.update(status="passed", primary_result=main_row, patients=int(d.patient_id.nunique()),
                      nodules=len(d), rows={k: len(v) for k, v in tables.items()})
        save()
        print(stats[["model", "excluded_fold", "gain_pp", "gain_lo", "gain_hi",
                     "brier_gain", "brier_lo", "brier_hi"]].round(5).to_string(index=False))
        print(f"主分析：每多一个有分歧的近邻，净纠错率变化 {main_row['gain_pp']:+.3f} 个百分点，"
              f"95% CI [{main_row['gain_lo']:+.3f}, {main_row['gain_hi']:+.3f}]")
        print(f"审核通过，总耗时 {time.monotonic()-start:.1f} 秒。结果目录 {dest}")
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save()
        print(f"审核失败，详见 {dest / 'audit.json'}")
        raise


if __name__ == "__main__":
    main()
