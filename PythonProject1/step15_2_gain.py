r"""Step15-2：同一批训练集折外病例的配对纠错分析。
直接用 PyCharm 运行，依赖 pandas 和 numpy。只读原文件，所有输出保存到 H 盘。
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(r"H:\LIDC-IDRI-H1\step15")
SOURCE = ROOT / "1_audit" / "20261225_230557_059358"
OUTPUT = ROOT / "2_gain"
K = 5
THRESHOLD = 0.5
TOL = 1e-6


def check(ok, message):
    if not ok:
        raise ValueError(message)


def csv(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False,
                       float_precision="round_trip")


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs():
    audit = json.loads((SOURCE / "audit.json").read_text(encoding="utf-8-sig"))
    check(audit["status"] == "passed" and audit["threshold"] == THRESHOLD
          and audit["temperature"] == 0.2, "请核对 Step15-1 的状态、阈值及温度")
    for key in ("same_patient_rows", "heldout_bank_rows", "repeated_neighbor_patient_rows"):
        check(audit[key] == 0, f"Step15-1 检索异常 {key}")
    check(audit["max_weight_error"] <= TOL and audit["max_vote_error"] <= TOL,
          "Step15-1 数值复核未达标")
    paths = {k: Path(v) for k, v in audit["inputs"].items()}
    for key, path in paths.items():
        check(fingerprint(path) == audit["sha256"][key], f"审核后原文件发生变化 {path}")
    cases = csv(SOURCE / "cases.csv").set_index("nodule_id", verify_integrity=True)
    links = csv(SOURCE / "neighbors.csv")
    check(len(cases) == audit["nodules"] == 589 and cases.patient_id.nunique() == audit["patients"] == 370
          and len(links) == audit["links"] == K * len(cases), "病例或检索数量不一致")
    oof = csv(paths["oof"]).set_index("nodule_id", verify_integrity=True)
    check(set(oof.index) == set(cases.index), "折外结节集合不一致")
    oof = oof.loc[cases.index]
    for col in ("patient_id", "heldout_fold", "label", "predicted_label"):
        check(oof[col].equals(cases[col]), f"折外记录不一致 {col}")
    check(cases.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and set(cases.heldout_fold) == set(range(1, 6)) and set(cases.label) == {0, 1},
          "分折或标签异常")
    check(oof.probability_M.between(0, 1).all()
          and oof.retrieval_vote_probability_M.between(-TOL, 1+TOL).all(), "概率超限")
    for col, expected in {
        "probability_M": oof.probability_M,
        "vote": oof.retrieval_vote_probability_M.clip(0, 1),
        "confidence": 2 * (oof.retrieval_vote_probability_M.clip(0, 1) - 0.5).abs(),
    }.items():
        check(np.allclose(cases[col], expected, atol=1e-12, rtol=0), f"概率或置信度不符 {col}")
    check(cases.volume_mm3.between(1, 64**3).all(), "体积超限")
    return cases, links, paths


def verify_neighbors(cases, links, paths):
    keys = ["query_nodule_id", "rank"]
    cols = keys + ["neighbor_nodule_id", "neighbor_patient_id", "neighbor_label", "query_patient_id",
                   "heldout_fold", "key_cosine_similarity", "similarity_weight"]
    ordered = links.sort_values(keys).reset_index(drop=True)
    raw = csv(paths["links"])[cols].sort_values(keys).reset_index(drop=True)
    pd.testing.assert_frame_equal(ordered[cols], raw, check_dtype=False, atol=1e-12, rtol=0)
    q, n = ordered.query_nodule_id, ordered.neighbor_nodule_id
    check(set(q) == set(cases.index) and n.isin(cases.index).all()
          and ordered.groupby("query_nodule_id").size().eq(K).all()
          and np.array_equal(ordered["rank"], np.tile(np.arange(1, K+1), len(cases))),
          "近邻覆盖或排名异常")
    check(q.map(cases.patient_id).eq(ordered.query_patient_id).all()
          and n.map(cases.patient_id).eq(ordered.neighbor_patient_id).all()
          and n.map(cases.label).eq(ordered.neighbor_label).all()
          and q.map(cases.heldout_fold).eq(ordered.heldout_fold).all()
          and n.map(cases.heldout_fold).ne(ordered.heldout_fold).all()
          and not ordered.duplicated(["query_nodule_id", "neighbor_patient_id"]).any(),
          "近邻身份、标签或分折错误")
    # 只有作为参考病例的结节提供评分。查询自己的医生分歧不进入分组。
    ratings = csv(paths["ratings"]).set_index("nodule_id", verify_integrity=True)
    scores = ratings.loc[n.unique(), "ratings_json"].map(json.loads)
    flags = scores.map(lambda x: int(min(x) < 3 < max(x)))
    check(n.map(flags).eq(ordered.neighbor_disputed).all(), "医生分歧标记不一致")
    group = ordered.groupby("query_nodule_id")
    for col, src in [("disputed_count", "neighbor_disputed"), ("high_count", "neighbor_label")]:
        check(cases[col].eq(group[src].sum().loc[cases.index]).all(), f"汇总计数错误 {col}")
    weights = np.exp(ordered.key_cosine_similarity / 0.2)
    weights = weights / weights.groupby(q).transform("sum")
    vote = (weights * ordered.neighbor_label).groupby(q).sum().loc[cases.index]
    check((vote - cases.vote).abs().max() <= TOL and vote.ge(THRESHOLD).equals(cases.vote.ge(THRESHOLD)),
          "近邻复算与保存投票不一致")


def derive(cases):
    data = cases.reset_index().copy()
    data["vote_label"] = data.vote.ge(THRESHOLD).astype(int)
    data["tgra_label"] = data.probability_M.ge(THRESHOLD).astype(int)
    check(data.tgra_label.eq(data.predicted_label).all(), "第11步分类结果与阈值不符")
    data["vote_ok"] = data.vote_label.eq(data.label).astype(int)
    data["tgra_ok"] = data.tgra_label.eq(data.label).astype(int)
    data["net_gain"] = data.tgra_ok - data.vote_ok
    data["corrected"] = data.net_gain.eq(1).astype(int)
    data["introduced"] = data.net_gain.eq(-1).astype(int)
    data["both_correct"] = data.vote_ok * data.tgra_ok
    data["both_wrong"] = (1-data.vote_ok) * (1-data.tgra_ok)
    data["brier_gain"] = (data.vote-data.label)**2 - (data.probability_M-data.label)**2
    # 3:2 以五个近邻的原始标签票数定义，置信度仍由相似度加权概率计算。
    data["vote_pattern"] = np.array(["5:0", "4:1", "3:2"])[
        np.minimum(data.high_count, K-data.high_count).astype(int)]
    return data


def summarize(g, scope, group):
    fixed = set(g.loc[g.corrected == 1, "patient_id"])
    harmed = set(g.loc[g.introduced == 1, "patient_id"])
    count = len(g)
    correct = int(g.corrected.sum())
    added = int(g.introduced.sum())
    check(correct + added + g.both_correct.sum() + g.both_wrong.sum() == count
          and g.net_gain.sum() == g.tgra_ok.sum() - g.vote_ok.sum(), "配对计数不守恒")
    return dict(scope=scope, group=group, patients=g.patient_id.nunique(), nodules=count,
                B=int((g.label == 0).sum()), M=int((g.label == 1).sum()),
                both_correct=int(g.both_correct.sum()), both_wrong=int(g.both_wrong.sum()),
                corrected=correct, introduced=added, net_correct=correct-added,
                corrected_patients=len(fixed), introduced_patients=len(harmed),
                patients_with_both=len(fixed & harmed), changed_patients=len(fixed | harmed),
                vote_accuracy_pct=100*g.vote_ok.mean(), tgra_accuracy_pct=100*g.tgra_ok.mean(),
                net_gain_pp=100*g.net_gain.mean(), mean_brier_gain=g.brier_gain.mean(),
                mean_confidence=g.confidence.mean(), median_volume_mm3=g.volume_mm3.median())


def grouped(data, scope):
    rows = [summarize(data, scope, "all")]
    for k in range(K+1):
        rows.append(summarize(data[data.disputed_count == k], scope, str(k)))
    # 沿用此前探索性比较，不能把这个切点当作经独立验证的选模规则。
    rows.append(summarize(data[data.disputed_count <= 2], scope, "0-2"))
    rows.append(summarize(data[data.disputed_count >= 3], scope, "3-5"))
    result = pd.DataFrame(rows)
    for col in ["nodules", "corrected", "introduced", "net_correct"]:
        check(result.iloc[1:7][col].sum() == result.iloc[0][col] == result.iloc[7:][col].sum(),
              f"分组加总异常 {scope} {col}")
    return result


def main():
    start = time.monotonic()
    dest = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True, exist_ok=False)
    report = {"status": "running", "source": str(SOURCE), "threshold": THRESHOLD,
              "scope": "train_oof", "vote_3_2": "high_count in [2,3]",
              "disputed": "min(ratings) < 3 < max(ratings)", "unit": "nodule",
              "net_gain_pp": "100 * (corrected - introduced) / nodules"}

    def progress(step, message):
        elapsed = time.monotonic() - start
        eta = f"{elapsed*(5-step)/step:.1f} 秒" if step else "计算中"
        print(f"[{step}/5] {message} | 已用 {elapsed:.1f} 秒 | 预计剩余 {eta}", flush=True)

    def save_report():
        report["elapsed_seconds"] = round(time.monotonic()-start, 3)
        path = dest / "audit.json"
        path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        check(json.loads(path.read_text(encoding="utf-8")) == report, "报告回读异常")

    print(f"预计耗时约 2～15 秒。输出目录 {dest}", flush=True)
    try:
        progress(0, "读取 Step15-1 并审核输入版本")
        inputs = [SOURCE / name for name in ("audit.json", "cases.csv", "neighbors.csv")]
        report["source_sha256"] = {p.name: fingerprint(p) for p in inputs}
        cases, links, paths = load_inputs()
        progress(1, "核对每个近邻的分歧和投票")
        verify_neighbors(cases, links, paths)
        progress(2, "逐结节计算纠正、新增错误和净收益")
        data = derive(cases)
        subset = data[data.vote_pattern == "3:2"]
        progress(3, f"统计全体 {len(data)} 例及 3:2 子组 {len(subset)} 例")
        full = grouped(data, "overall")
        close = grouped(subset, "vote_3_2")
        fold_rows = []
        for fold, part in data.groupby("heldout_fold"):
            for name, g in [("overall", part), ("vote_3_2", part[part.vote_pattern == "3:2"])]:
                fold_rows.append(summarize(g, name, str(fold)))
        folds = pd.DataFrame(fold_rows).rename(columns={"group": "heldout_fold"})
        folds["heldout_fold"] = folds.heldout_fold.astype(int)
        for table in (full, close):
            by_fold = folds[folds.scope == table.scope.iloc[0]]
            for key in ["patients", "nodules", "corrected", "introduced", "net_correct"]:
                check(by_fold[key].sum() == table.iloc[0][key], f"逐折合计异常 {key}")
        progress(4, "写出 CSV 并回读核对")
        tables = {"gain_cases": data, "gain_all": full, "gain_3v2": close,
                  "gain_folds": folds, "changed_cases": data[data.net_gain != 0].copy()}
        for name, table in tables.items():
            path = dest / (name + ".csv")
            table = table.reset_index(drop=True)
            table.to_csv(path, encoding="utf-8-sig", index=False)
            back = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip",
                               dtype={"group": str})
            pd.testing.assert_frame_equal(table, back, check_dtype=False, check_exact=True)
        check(report["source_sha256"] == {p.name: fingerprint(p) for p in inputs},
              "运行期间 Step15-1 文件发生变化")
        report["rows"] = {name: len(df) for name, df in tables.items()}
        report["status"] = "passed"
        save_report()
        progress(5, "审核通过")
        cols = ["group", "patients", "nodules", "corrected", "introduced", "net_correct",
                "corrected_patients", "introduced_patients", "net_gain_pp"]
        for title, table in [("全体结节", full), ("3:2 投票结节", close)]:
            print(f"\n{title}，group 表示有医生分歧的近邻数，net_gain_pp 单位为百分点")
            print(table[cols].round(3).to_string(index=False, na_rep="NA"))
        print(f"\n结果目录 {dest}")
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        save_report()
        print(f"审核失败。请查看 {dest / 'audit.json'}")
        raise


if __name__ == "__main__":
    main()
