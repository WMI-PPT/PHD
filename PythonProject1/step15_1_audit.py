r"""Step15-1 训练集折外检索审计。依赖 pandas、numpy，直接在 PyCharm 运行。
仅核对既有记录，不训练模型。所有结果写入 H 盘独立时间戳目录。
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(r"H:\LIDC-IDRI-H1")
RUN = ROOT / "step11/cv5/texture_no_bias/20261223_220244_529644"
OUTPUT = ROOT / "step15/1_audit"
FILES = {
    "train": ROOT / "step3_random/train.csv",
    "ratings": ROOT / "step1/nodules_h1.csv",
    "summary": RUN / "cv_summary.json",
    "folds": RUN / "patient_folds.csv",
    "oof": RUN / "oof_predictions.csv",
    "links": RUN / "retrieval_neighbors.csv",
}
N, PATIENTS, K = 589, 370, 5
TEMP, TOL = 0.2, 1e-6


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(path, columns):
    table = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")
    missing = set(columns) - set(table.columns)
    check(not missing, f"{path.name} 缺少列 {sorted(missing)}")
    table = table[list(columns)].copy()
    for col in columns:
        check(table[col].str.strip().ne("").all(), f"{path.name} 的 {col} 含空值")
    return table


def fingerprints():
    return {key: hashlib.sha256(path.read_bytes()).hexdigest() for key, path in FILES.items()}


def numbers(table, col, low, high, integer=False):
    value = pd.to_numeric(table[col], errors="raise")
    valid = np.isfinite(value) & value.between(low, high)
    if integer:
        valid &= value.eq(np.floor(value))
    check(valid.all(), f"{col} 数值异常，示例行 {table.index[~valid][:3].tolist()}")
    return value.astype(int if integer else float)


def load_cases(hashes):
    meta = json.loads(FILES["summary"].read_text(encoding="utf-8-sig"))
    expected = dict(folds=5, top_k=K, temperature=TEMP, retrieval_mode="texture",
                    attention="residual_without_similarity_bias", threshold_M=0.5)
    for key, value in expected.items():
        check(meta["config"][key] == value, f"第11步参数不一致 {key}")
    check(meta["source_split"] == "train" and meta["run_state"] == "finished"
          and meta["output_audit"] == "passed", "第11步运行状态或数据范围异常")
    check(meta["input"]["train_csv_sha256"] == hashes["train"], "训练清单与第11步版本不同")
    ids = ["patient_id", "nodule_id", "label"]
    train = read(FILES["train"], ids + ["split", "resampled_mask_voxels", "output_audit"])
    check(train.split.eq("train").all() and train.output_audit.eq("passed").all(),
          "存在非训练数据或未通过文件核对的结节")
    train = train.set_index("nodule_id", verify_integrity=True)
    oof = read(FILES["oof"], ids + ["heldout_fold", "probability_M", "predicted_label",
                                   "retrieval_vote_probability_M"])
    oof = oof.set_index("nodule_id", verify_integrity=True)
    check(set(train.index) == set(oof.index) and len(train) == N
          and train.patient_id.nunique() == PATIENTS, "训练患者数、结节数或折外覆盖异常")
    train = train.loc[oof.index]
    check(train.patient_id.equals(oof.patient_id) and train.label.equals(oof.label)
          and train.label.eq("0").sum() == 304 and train.label.eq("1").sum() == 285,
          "训练标签、患者归属或类别计数异常")
    folds = read(FILES["folds"], ["patient_id", "heldout_fold", "nodules"])
    folds = folds.set_index("patient_id", verify_integrity=True)
    counts = train.groupby("patient_id").size()
    check(set(counts.index) == set(folds.index) and set(folds.heldout_fold) == set("12345")
          and (numbers(folds, "nodules", 1, N, True) == counts.loc[folds.index]).all()
          and oof.patient_id.map(folds.heldout_fold).equals(oof.heldout_fold),
          "患者分折表与折外预测不一致")
    ann = read(FILES["ratings"], ids + ["ratings_json", "n_valid_scores", "median_malignancy",
                                       "cross_class_disagreement"]).set_index("nodule_id", verify_integrity=True)
    check(train.index.isin(ann.index).all(), "第1步缺少训练结节")
    ann = ann.loc[train.index]
    check(ann.patient_id.equals(train.patient_id) and ann.label.equals(train.label),
          "第1步和第3步患者或标签不一致")
    # 逐例重算评分。每个结节作为近邻时才可向查询提供分歧信息。
    flags = {}
    for nid, row in ann.iterrows():
        scores = json.loads(row.ratings_json)
        check(isinstance(scores, list) and len(scores) in (3, 4)
              and all(type(v) in (int, float) and v in (1, 2, 3, 4, 5) for v in scores),
              f"{nid} 有效评分异常")
        med = float(np.median(scores))
        flags[nid] = int(min(scores) < 3 < max(scores))
        check(len(scores) == float(row.n_valid_scores) and med == float(row.median_malignancy)
              and med != 3 and int(med > 3) == int(row.label)
              and flags[nid] == float(row.cross_class_disagreement), f"{nid} 评分复核失败")
    # 第2步重采样间距 1×1×1 mm，每个前景体素对应 1 mm³。
    oof["volume_mm3"] = numbers(train, "resampled_mask_voxels", 1, 64**3, True)
    oof["label"] = oof.label.astype(int)
    oof["probability_M"] = numbers(oof, "probability_M", 0, 1)
    oof["predicted_label"] = numbers(oof, "predicted_label", 0, 1, True)
    check(oof.predicted_label.eq((oof.probability_M >= 0.5).astype(int)).all(), "第11步分类阈值不符")
    oof["retrieval_vote_probability_M"] = numbers(oof, "retrieval_vote_probability_M", -TOL, 1+TOL)
    return oof, ann, flags


def audit_links(oof, ann, flags, report):
    links = read(FILES["links"], ["query_patient_id", "query_nodule_id", "heldout_fold", "rank",
                                 "neighbor_patient_id", "neighbor_nodule_id", "neighbor_label",
                                 "key_cosine_similarity", "similarity_weight"])
    q, ref = links.query_nodule_id, links.neighbor_nodule_id
    check(len(links) == N*K and set(q) == set(oof.index) and ref.isin(oof.index).all(),
          "查询或参考结节集合、记录数异常")
    check(q.map(oof.patient_id).equals(links.query_patient_id)
          and ref.map(oof.patient_id).equals(links.neighbor_patient_id)
          and q.map(oof.heldout_fold).equals(links.heldout_fold)
          and ref.map(ann.label).equals(links.neighbor_label), "患者、折号或近邻标签错配")
    links["neighbor_fold"] = ref.map(oof.heldout_fold)
    report["same_patient_rows"] = int(links.query_patient_id.eq(links.neighbor_patient_id).sum())
    report["heldout_bank_rows"] = int(links.heldout_fold.eq(links.neighbor_fold).sum())
    report["repeated_neighbor_patient_rows"] = int(links.duplicated(
        ["query_nodule_id", "neighbor_patient_id"]).sum())
    check(not any(report[k] for k in ("same_patient_rows", "heldout_bank_rows",
                                     "repeated_neighbor_patient_rows")), "近邻患者重复或留出折泄漏")
    links["rank"] = numbers(links, "rank", 1, K, True)
    links["neighbor_label"] = links.neighbor_label.astype(int)
    links["neighbor_disputed"] = ref.map(flags)
    links["neighbor_readers"] = ref.map(ann.n_valid_scores.astype(int))
    links["neighbor_distance_to_3"] = ref.map((ann.median_malignancy.astype(float) - 3).abs())
    links["neighbor_volume_mm3"] = ref.map(oof.volume_mm3)
    links["key_cosine_similarity"] = numbers(links, "key_cosine_similarity", -1-TOL, 1+TOL)
    links["similarity_weight"] = numbers(links, "similarity_weight", 0, 1)
    links = links.sort_values(["query_nodule_id", "rank"]).reset_index(drop=True)
    check(np.array_equal(links["rank"], np.tile(np.arange(1, K+1), N))
          and links.groupby("query_nodule_id").size().eq(K).all(), "每个查询须有排名1至5各一次")
    return links


def verify_votes(oof, links, report):
    # 按排名排序后按查询 ID 回填，避免 OOF 与检索文件行序不同造成错配。
    sim = links.key_cosine_similarity.to_numpy().reshape(N, K)
    check((np.diff(sim, axis=1) <= TOL).all(), "余弦相似度与近邻排名不一致")
    weights = np.exp((sim - sim.max(axis=1, keepdims=True)) / TEMP)
    weights /= weights.sum(axis=1, keepdims=True)
    links["weight_recomputed"] = weights.ravel()
    report["max_weight_error"] = float((links.similarity_weight - links.weight_recomputed).abs().max())
    check(report["max_weight_error"] <= TOL, "余弦相似度复算投票权重失败")
    high = links.neighbor_label.to_numpy().reshape(N, K)
    reconstructed = pd.Series((weights * high).sum(axis=1), index=links.query_nodule_id.unique())
    oof["vote_recomputed"] = reconstructed.reindex(oof.index)
    raw = oof.retrieval_vote_probability_M
    report["max_vote_error"] = float((raw - oof.vote_recomputed).abs().max())
    check(report["max_vote_error"] <= TOL and raw.ge(0.5).equals(oof.vote_recomputed.ge(0.5)),
          "加权投票复算误差超限或分类不一致")
    oof["vote"] = raw.clip(0, 1)
    oof["confidence"] = 2 * (oof.vote - 0.5).abs()
    oof["tgra"] = oof.probability_M
    group = links.groupby("query_nodule_id")
    oof["disputed_count"] = group.neighbor_disputed.sum()
    oof["high_count"] = group.neighbor_label.sum()
    oof["mean_readers"] = group.neighbor_readers.mean()
    oof["mean_distance_to_3"] = group.neighbor_distance_to_3.mean()
    oof["mean_reference_log_volume"] = np.log(links.neighbor_volume_mm3).groupby(links.query_nodule_id).mean()
    check(np.isfinite(oof.drop(columns=["patient_id", "heldout_fold"]).to_numpy(dtype=float)).all(),
          "汇总表含空值或非有限值")
    return oof.reset_index()


def save_checked(path, table):
    table.to_csv(path, encoding="utf-8-sig", index=False)
    back = pd.read_csv(path, dtype={"heldout_fold": str, "neighbor_fold": str},
                       encoding="utf-8-sig", float_precision="round_trip")
    pd.testing.assert_frame_equal(table, back, check_dtype=False, check_exact=True)


def main():
    start = time.monotonic()
    dest = OUTPUT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    dest.mkdir(parents=True, exist_ok=False)
    audit = dest / "audit.json"
    report = {"status": "running", "inputs": {k: str(v) for k, v in FILES.items()},
              "temperature": TEMP, "tolerance": TOL, "threshold": 0.5}

    def progress(done, message):
        used = time.monotonic() - start
        eta = f"{used * (5-done)/done:.1f} 秒" if done else "计算中"
        print(f"[{done}/5] {message} | 已用 {used:.1f} 秒 | 预计剩余 {eta}", flush=True)

    def write_report():
        report["elapsed_seconds"] = round(time.monotonic() - start, 3)
        audit.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        check(json.loads(audit.read_text(encoding="utf-8")) == report, "审计报告回读不一致")

    print(f"输出目录 {dest}，预计耗时约 2～15 秒，取决于磁盘和环境。")
    try:
        progress(0, "读取输入文件并记录版本")
        report["sha256"] = fingerprints()
        progress(1, "核对患者分折、结节、医生评分与标签")
        oof, ann, flags = load_cases(report["sha256"])
        progress(2, "检查近邻身份、排名和留出折泄漏")
        links = audit_links(oof, ann, flags, report)
        progress(3, "复算相似度权重和加权投票")
        cases = verify_votes(oof, links, report)
        folds = cases.groupby("heldout_fold").agg(patients=("patient_id", "nunique"),
                                                  nodules=("nodule_id", "size"), M=("label", "sum"))
        folds["B"] = folds.nodules - folds.M
        folds["links"] = links.groupby("heldout_fold").size()
        progress(4, "写出并逐项回读表格，复核输入文件版本")
        save_checked(dest / "cases.csv", cases)
        save_checked(dest / "neighbors.csv", links)
        save_checked(dest / "folds.csv", folds.reset_index())
        check(fingerprints() == report["sha256"], "审核期间输入文件有变动")
        report.update(patients=int(cases.patient_id.nunique()), nodules=len(cases), links=len(links),
                      unique_reference_nodules=int(links.neighbor_nodule_id.nunique()), status="passed")
        write_report()
        progress(5, "审核通过")
        print(folds.to_string())
        print(json.dumps(report, ensure_ascii=False, indent=2))
    except Exception as exc:
        report.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        write_report()
        print(f"审核失败，详见 {audit}。本目录中的表格不可用于下一步。")
        raise


if __name__ == "__main__":
    main()
