r"""H1 第 14 步，测试第 8 组：第 11 步纹理近邻加权投票。
在 PyCharm 选择 D:\conda-envs\torch\python.exe，单独运行此文件。
结果目录 H:\LIDC-IDRI-H1\step14_test\texture_vote
固定原 5 折及 0.5 阈值。八组完成后自动汇总并给出四项患者级配对 AUC 比较。
"""

import csv
import hashlib
import json
import math
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import monotonic

try:
    import matplotlib
    import numpy as np
    import torch
    from sklearn.metrics import (
        accuracy_score,
        confusion_matrix,
        precision_recall_fscore_support,
        roc_auc_score,
        roc_curve,
    )
except ImportError as exc:
    raise SystemExit(
        "请在 PyCharm 选择 D:\\conda-envs\\torch\\python.exe。"
        f" 需要 PyTorch、NumPy、scikit-learn 和 matplotlib。原始错误：{exc}"
    ) from exc

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(r"H:\LIDC-IDRI-H1")
SPLIT_DIR = ROOT / "step3_random"
TEXTURE_DIR = ROOT / "step4_radiomics" / "full"
SOURCE = ROOT / "step11" / "cv5" / "texture_no_bias" / "20261223_220244_529644"
OUTPUT_ROOT = ROOT / "step14_test"
FOLDS = 5
TOP_K = 5
TEMPERATURE = 0.2
THRESHOLD_M = 0.5
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42
FEATURE_COUNTS = {"glcm": 24, "glrlm": 16, "glszm": 16}
FOLD_PROB_COLUMNS = tuple(f"fold_{fold:02d}_probability_M" for fold in range(1, FOLDS + 1))
PREDICTION_COLUMNS = (
    "patient_id", "nodule_id", "label", "probability_M", "predicted_label", *FOLD_PROB_COLUMNS,
)
NEIGHBOR_COLUMNS = (
    "bank_fold", "query_patient_id", "query_nodule_id", "rank", "neighbor_patient_id",
    "neighbor_nodule_id", "neighbor_label", "key_cosine_similarity", "similarity_weight",
)
METRIC_COLUMNS = ("metric", "estimate", "ci95_low", "ci95_high")


def duration(seconds):
    hours, seconds = divmod(round(seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


class Progress:
    def __init__(self, caption, total):
        self.caption = caption
        self.total = total
        self.started = self.last_report = monotonic()
        print(f"{caption} 开始，共 {total}", flush=True)

    def update(self, done):
        now = monotonic()
        if done == 1 or done == self.total or now - self.last_report >= 5:
            elapsed = now - self.started
            remaining = elapsed * (self.total - done) / done
            print(f"{self.caption} {done}/{self.total}（{done / self.total:.1%}），"
                  f"已用 {duration(elapsed)}，预计本阶段剩余 {duration(remaining)}", flush=True)
            self.last_report = now


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = tuple(reader.fieldnames or ())
        rows = list(reader)
    if not fields or len(fields) != len(set(fields)) or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"CSV 列名或行格式错误：{path}")
    return fields, rows


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, content):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def write_checked_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    fields, recorded = read_csv(path)
    expected = [{name: str(row[name]) for name in columns} for row in rows]
    if fields != columns or recorded != expected:
        raise ValueError(f"CSV 回读结果不一致：{path.name}")


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_split_manifests(split_summary):
    train_csv, test_csv = SPLIT_DIR / "train.csv", SPLIT_DIR / "test.csv"
    train_rows, test_rows = read_csv(train_csv)[1], read_csv(test_csv)[1]
    patient_roster = read_csv(SPLIT_DIR / "patient_split.csv")[1]
    split_by_patient = {row["patient_id"]: row["split"] for row in patient_roster}
    if len(split_by_patient) != len(patient_roster) or len(patient_roster) != 528:
        raise ValueError("第 3 步患者分配表出现重复或缺失患者")
    audit = read_json(SPLIT_DIR / "leakage_audit.json")
    disjoint_fields = ("patient_id", "nodule_id", "study_uid", "series_uid", "image_sha256", "volume_path")
    if (split_summary["status"] != "passed" or split_summary["seed"] != 42
            or split_summary["split_method"] != "simple_random_patient_shuffle"
            or audit["status"] != "passed"
            or any(audit["cross_split_counts"].get(key) != 0 for key in disjoint_fields)):
        raise ValueError("第 3 步患者级划分审核不匹配")
    for split, rows in (("train", train_rows), ("test", test_rows)):
        patients = {row["patient_id"] for row in rows}
        assigned = {patient for patient, part in split_by_patient.items() if part == split}
        expected = split_summary["splits"][split]
        if (len(rows) != expected["nodules"] or len({row["nodule_id"] for row in rows}) != len(rows)
                or patients != assigned or len(patients) != expected["patients"]
                or Counter(row["label"] for row in rows) !=
                {"0": expected["low_suspicion"], "1": expected["high_suspicion"]}
                or any(row["split"] != split or row["output_audit"] != "passed" for row in rows)):
            raise ValueError(f"患者归属、标签或结节数与 {split}.csv 的划分记录不一致")
    for field in disjoint_fields:
        if {row[field] for row in train_rows} & {row[field] for row in test_rows}:
            raise ValueError(f"训练集与测试集存在重复 {field}")

    if len(train_rows) != 589 or len(test_rows) != 134 or len({r["patient_id"] for r in test_rows}) != 79:
        raise ValueError("预期为原患者划分的 589 个训练结节、79 位测试患者及 134 个测试结节")
    validation_rows = read_csv(SPLIT_DIR / "val.csv")[1]
    expected_val = {p for p, part in split_by_patient.items() if part == "val"}
    if (len(validation_rows) != 141 or len(expected_val) != 79
            or {row["patient_id"] for row in validation_rows} != expected_val
            or any(row["split"] != "val" for row in validation_rows)):
        raise ValueError("第 3 步预留验证清单与患者分配表不一致")
    for field in disjoint_fields:
        validation_ids = {row[field] for row in validation_rows}
        if validation_ids.intersection(row[field] for row in train_rows + test_rows):
            raise ValueError(f"验证清单与训练或测试清单存在重复 {field}")
    return train_rows, test_rows


def read_features(path, manifest, columns):
    fields, rows = read_csv(path)
    if tuple(name for name in fields if name.startswith("original_")) != columns:
        raise ValueError(f"纹理字段不匹配：{path.name}")
    lookup = {row["nodule_id"]: row for row in rows}
    if len(lookup) != len(rows) or lookup.keys() != {row["nodule_id"] for row in manifest}:
        raise ValueError(f"纹理和清单的结节不匹配：{path.name}")
    identity_fields = ("split", "patient_id", "study_uid", "series_uid", "volume_path")
    matrix = []
    for expected in manifest:
        row = lookup[expected["nodule_id"]]
        if any(row[key] != expected[key] for key in identity_fields):
            raise ValueError(f"纹理与清单的结节元数据不匹配：{row['nodule_id']}")
        matrix.append([float(row[name]) for name in columns])
    matrix = np.asarray(matrix, dtype=np.float64)
    if not np.isfinite(matrix).all():
        raise ValueError(f"纹理表发现非有限数值：{path.name}")
    return matrix


def load_inputs():
    split = read_json(SPLIT_DIR / "split_summary.json")
    train_rows, test_rows = load_split_manifests(split)
    config = read_json(TEXTURE_DIR / "radiomics_config.json")
    audit = read_json(TEXTURE_DIR / "radiomics_audit.json")
    source = read_json(SOURCE / "cv_summary.json")
    settings = source["config"]
    expected_settings = {
        "architecture": "ct_resnet18_tgra_residual_cross_attention_no_similarity_bias",
        "folds": FOLDS, "seed": 42, "top_k": TOP_K, "temperature": TEMPERATURE,
        "retrieval_mode": "texture", "retrieval_key": "fold_standardized_3d_radiomics",
        "one_nodule_per_neighbor_patient": True,
    }
    if (source["run_state"] != "finished" or source["output_audit"] != "passed"
            or source["source_split"] != "train"
            or source["oof_prediction_rows_verified"] != len(train_rows)
            or source["step9_heldout_links_matched"] != len(train_rows) * TOP_K
            or any(settings.get(key) != value for key, value in expected_settings.items())):
        raise ValueError("第 11 步运行状态、来源或检索配置不匹配")
    columns = tuple(config["feature_columns"])
    counts = Counter(name.split("_")[1] for name in columns if name.startswith("original_"))
    if (len(columns) != 56 or len(set(columns)) != 56 or counts != FEATURE_COUNTS
            or tuple(source["input"]["texture_columns"]) != columns):
        raise ValueError("预期使用第 11 步的 56 项 GLCM、GLRLM、GLSZM 特征")
    paths = {
        "train_csv": SPLIT_DIR / "train.csv", "test_csv": SPLIT_DIR / "test.csv",
        "train_features": TEXTURE_DIR / "train_features.csv", "test_features": TEXTURE_DIR / "test_features.csv",
    }
    fingerprints = {name: sha256_file(path) for name, path in paths.items()}
    if (audit["status"] != "passed" or audit["mode"] != "full" or audit["failed_nodules"] != 0
            or any(audit["split_counts"][name] != len(rows)
                   for name, rows in (("train", train_rows), ("test", test_rows)))
            or not {"train_features.csv", "test_features.csv"}.issubset(audit["csv_files_verified"])
            or fingerprints["train_csv"] != config["input_csv_sha256"]["train.csv"]
            or fingerprints["test_csv"] != config["input_csv_sha256"]["test.csv"]
            or fingerprints["train_csv"] != source["input"]["train_csv_sha256"]
            or fingerprints["train_features"] != source["input"]["texture_csv_sha256"]):
        raise ValueError("训练或测试数据指纹与第 4 步、第 11 步审计记录不一致")
    train_texture = read_features(paths["train_features"], train_rows, columns)
    test_texture = read_features(paths["test_features"], test_rows, columns)

    roster = read_csv(SOURCE / "patient_folds.csv")[1]
    train_folds = {row["patient_id"]: int(row["heldout_fold"]) for row in roster}
    if (len(train_folds) != len(roster) or train_folds.keys() != {row["patient_id"] for row in train_rows}
            or set(train_folds.values()) != set(range(1, FOLDS + 1))
            or {row["patient_id"] for row in test_rows} & train_folds.keys()):
        raise ValueError("第 11 步患者分折表与训练、测试患者归属不一致")
    return train_rows, test_rows, train_texture, test_texture, train_folds, columns, source, paths, fingerprints


def texture_keys(features, kept, mean, scale):
    standardized = ((features[:, kept] - mean) / scale).astype(np.float32)
    if not np.isfinite(standardized).all():
        raise ValueError("标准化后出现非有限纹理值")
    norms = np.linalg.norm(standardized, axis=1, keepdims=True)
    return (standardized / np.maximum(norms, 1e-12)).astype(np.float32)


def load_bank(fold, train_rows, train_texture, train_folds, columns, source):
    directory = SOURCE / f"fold_{fold:02d}"
    fit = np.asarray([train_folds[row["patient_id"]] != fold for row in train_rows])
    expected = [row for row, keep in zip(train_rows, fit) if keep]
    with np.load(directory / "retrieval_bank.npz", allow_pickle=False) as archive:
        bank = {name: archive[name] for name in ("nodule_id", "patient_id", "label", "retrieval_key")}
    if (not np.array_equal(bank["nodule_id"], [row["nodule_id"] for row in expected])
            or not np.array_equal(bank["patient_id"], [row["patient_id"] for row in expected])
            or not np.array_equal(bank["label"], [int(row["label"]) for row in expected])):
        raise ValueError(f"第 {fold} 折病例库的结节、顺序或标签与训练清单不一致")

    # 只读取 checkpoint 的纹理预处理元数据。mmap 避免把网络权重载入内存。
    checkpoint = torch.load(directory / "tgra_last.pt", map_location="cpu", weights_only=True, mmap=True)
    if (checkpoint["fold"] != fold or checkpoint["architecture"] != source["config"]["architecture"]
            or checkpoint["config"] != source["config"]):
        raise ValueError(f"第 {fold} 折 checkpoint 与第 11 步汇总不一致")
    prep = checkpoint["texture_preprocessing"]
    kept = np.asarray(prep["kept_indices"], dtype=np.int64)
    mean = np.asarray(prep["mean"], dtype=np.float64)
    scale = np.asarray(prep["scale"], dtype=np.float64)
    if (tuple(prep["input_feature_columns"]) != columns or prep["fit_nodules"] != len(expected)
            or kept.ndim != 1 or not kept.size or len(np.unique(kept)) != kept.size
            or np.any((kept < 0) | (kept >= len(columns))) or mean.shape != kept.shape or scale.shape != kept.shape
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError(f"第 {fold} 折保存的纹理标准化参数无效")
    expected_keys = texture_keys(train_texture[fit], kept, mean, scale)
    if (bank["retrieval_key"].shape != expected_keys.shape
            or not np.allclose(bank["retrieval_key"], expected_keys, rtol=0.0, atol=1e-7)):
        raise ValueError(f"第 {fold} 折保存的训练纹理向量无法复现")
    return bank, kept, mean, scale


def vote_from_bank(fold, queries, query_keys, bank):
    cosine = np.clip(query_keys @ bank["retrieval_key"].T, -1.0, 1.0)
    if not np.isfinite(cosine).all():
        raise ValueError(f"第 {fold} 折相似度中出现非有限值")
    rankings = np.argsort(-cosine, axis=1, kind="stable")
    selected = np.empty((len(queries), TOP_K), dtype=np.int64)
    for i, query in enumerate(queries):
        used_patients = {query["patient_id"]}
        picked = []
        for index in rankings[i]:
            patient = bank["patient_id"][index]
            if patient in used_patients:
                continue
            used_patients.add(patient)
            picked.append(index)
            if len(picked) == TOP_K:
                break
        if len(picked) != TOP_K:
            raise ValueError(f"第 {fold} 折的合格参考患者不足：{query['nodule_id']}")
        selected[i] = picked
    selected_cosine = np.take_along_axis(cosine, selected, axis=1)
    logits = selected_cosine.astype(np.float64) / TEMPERATURE
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    weights /= weights.sum(axis=1, keepdims=True)
    votes = np.clip((weights * bank["label"][selected]).sum(axis=1), 0.0, 1.0)

    links = []
    for i, query in enumerate(queries):
        for position, index in enumerate(selected[i]):
            links.append({
                "bank_fold": fold, "query_patient_id": query["patient_id"], "query_nodule_id": query["nodule_id"],
                "rank": position + 1, "neighbor_patient_id": str(bank["patient_id"][index]),
                "neighbor_nodule_id": str(bank["nodule_id"][index]), "neighbor_label": int(bank["label"][index]),
                "key_cosine_similarity": float(selected_cosine[i, position]),
                "similarity_weight": float(weights[i, position]),
            })
    return votes, links


def scores(labels, probability, prediction, weights=None):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, prediction, labels=[0, 1], sample_weight=weights, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(labels, prediction, sample_weight=weights)),
        "precision_B": float(precision[0]), "precision_M": float(precision[1]),
        "recall_B": float(recall[0]), "recall_M": float(recall[1]),
        "f1_B": float(f1[0]), "f1_M": float(f1[1]), "f1_macro": float(f1.mean()),
        "roc_auc": float(roc_auc_score(labels, probability, sample_weight=weights)),
    }


def bootstrap_metrics(labels, probability, prediction, test_rows):
    points = scores(labels, probability, prediction)
    patients, inverse = np.unique([row["patient_id"] for row in test_rows], return_inverse=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    samples = []
    progress = Progress("[3/4] 按患者重采样计算 95% CI", BOOTSTRAP_REPLICATES)
    for i in range(1, BOOTSTRAP_REPLICATES + 1):
        sampled = rng.integers(0, len(patients), size=len(patients))
        weights = np.bincount(sampled, minlength=len(patients))[inverse]
        if weights[labels == 0].sum() and weights[labels == 1].sum():
            samples.append(list(scores(labels, probability, prediction, weights).values()))
        progress.update(i)
    if len(samples) < math.ceil(0.95 * BOOTSTRAP_REPLICATES):
        raise ValueError("同时包含两类结节的患者重采样次数不足")
    low, high = np.quantile(samples, (0.025, 0.975), axis=0)
    metrics = [
        {"metric": name, "estimate": point, "ci95_low": float(lo), "ci95_high": float(hi)}
        for (name, point), lo, hi in zip(points.items(), low, high)
    ]
    return metrics, len(samples)


def audit_neighbors(links, train_rows, test_rows, train_folds, fold_probabilities):
    train_cases = {row["nodule_id"]: row for row in train_rows}
    test_cases = {row["nodule_id"]: row for row in test_rows}
    grouped = {}
    for link in links:
        fold, query_id = int(link["bank_fold"]), link["query_nodule_id"]
        query = test_cases[query_id]
        reference = train_cases[link["neighbor_nodule_id"]]
        if (reference["patient_id"] == query["patient_id"] or train_folds[reference["patient_id"]] == fold
                or link["query_patient_id"] != query["patient_id"]
                or link["neighbor_patient_id"] != reference["patient_id"]
                or int(link["neighbor_label"]) != int(reference["label"])):
            raise ValueError(f"发现跨折或同患者参考病例：{query_id}")
        grouped.setdefault((fold, query_id), []).append(link)
    if len(links) != len(test_rows) * FOLDS * TOP_K or len(grouped) != len(test_rows) * FOLDS:
        raise ValueError("参考病例记录数与预期不一致")
    for fold in range(1, FOLDS + 1):
        for i, query in enumerate(test_rows):
            neighbors = grouped[(fold, query["nodule_id"])]
            weights = np.asarray([float(row["similarity_weight"]) for row in neighbors])
            votes = np.asarray([int(row["neighbor_label"]) for row in neighbors])
            if ([int(row["rank"]) for row in neighbors] != list(range(1, TOP_K + 1))
                    or len({row["neighbor_patient_id"] for row in neighbors}) != TOP_K
                    or not np.isfinite(weights).all() or np.any(weights < 0)
                    or not np.isclose(weights.sum(), 1, atol=1e-12)
                    or not np.isclose((weights * votes).sum(), fold_probabilities[fold - 1, i], atol=1e-12)):
                raise ValueError(f"近邻排序、患者唯一性或投票回读不一致：{query['nodule_id']}")


def save_figures(output, labels, probability, prediction, auc):
    false_positive, true_positive, _ = roc_curve(labels, probability)
    fig, axis = plt.subplots(figsize=(5.4, 5.2), layout="constrained")
    axis.plot(false_positive, true_positive, lw=2.2, color="#156185", label=f"5-bank ensemble AUC {auc:.3f}")
    axis.plot((0, 1), (0, 1), "--", color="#777777", linewidth=1, label="Chance")
    axis.set(xlim=(0, 1), ylim=(0, 1.015), xlabel="False positive rate", ylabel="True positive rate",
             title="Texture neighbor vote | test ROC")
    axis.set_aspect("equal", adjustable="box")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower right", frameon=False)
    fig.savefig(output / "test_roc.png", dpi=300, facecolor="white")
    plt.close(fig)

    matrix = confusion_matrix(labels, prediction, labels=[0, 1])
    if matrix.sum() != len(labels):
        raise ValueError("测试集混淆矩阵与评估样本数不一致")
    matrix_rows = [
        {"true_label": name, "predicted_B": int(row[0]), "predicted_M": int(row[1])}
        for name, row in zip(("B", "M"), matrix)
    ]
    write_checked_csv(output / "test_confusion_matrix.csv", ("true_label", "predicted_B", "predicted_M"), matrix_rows)
    fig, axis = plt.subplots(figsize=(4.8, 4.4), layout="constrained")
    maximum = max(1, int(matrix.max()))
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum, interpolation="nearest")
    axis.set_xticks((0, 1), ("B (0)", "M (1)"))
    axis.set_yticks((0, 1), ("B (0)", "M (1)"))
    axis.set(xlabel="Predicted label", ylabel="True label", title=f"Validation confusion matrix (n = {len(labels)})")
    for (row, column), count in np.ndenumerate(matrix):
        color = "white" if count > 0.55 * maximum else "#18263b"
        axis.text(column, row, str(count), ha="center", va="center", color=color, fontsize=18)
    fig.savefig(output / "test_confusion_matrix.png", dpi=300, facecolor="white")
    plt.close(fig)
    for filename in ("test_roc.png", "test_confusion_matrix.png"):
        with (output / filename).open("rb") as stream:
            if stream.read(8) != bytes.fromhex("89504e470d0a1a0a"):
                raise ValueError(f"{filename} 未正确保存为 PNG")
    return matrix.tolist()


# 各组用同一批患者进行配对，固定 5 折预测，按患者而非结节抽样。
TEST_GROUPS = (
    "ct_resnet18", "texture_logistic", "ct_texture_fusion", "ct_texture_guided",
    "tgra_texture_no_bias", "tgra_ct_no_bias", "tgra_random_no_bias", "texture_vote",
)
PRIMARY = "tgra_texture_no_bias"
COMPARATORS = ("tgra_ct_no_bias", "tgra_random_no_bias", "texture_vote", "texture_logistic")


def paired_auc_intervals(labels, patient_ids, probabilities):
    unique_ids, index = np.unique(patient_ids, return_inverse=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    patient_count = len(unique_ids)
    draws = rng.integers(0, patient_count, size=(BOOTSTRAP_REPLICATES, patient_count))
    weights = np.array([np.bincount(draw, minlength=patient_count)[index] for draw in draws])
    pos = weights[:, labels == 1]
    neg = weights[:, labels == 0]
    denominators = pos.sum(axis=1) * neg.sum(axis=1)
    valid = denominators > 0
    if valid.sum() < math.ceil(BOOTSTRAP_REPLICATES * 0.95):
        raise ValueError("配对重采样有效次数不足")
    # 每次抽到同一位患者时保留该患者的全部结节。并列分值按半分计入 AUC。
    def bootstrap_auc(p):
        positive = p[labels == 1, None]
        negative = p[None, labels == 0]
        pair_scores = (positive > negative).astype(float) + 0.5 * (positive == negative)
        numerator = ((pos[valid] @ pair_scores) * neg[valid]).sum(axis=1)
        return numerator / denominators[valid]

    primary_values = bootstrap_auc(probabilities[PRIMARY])
    primary_auc = float(roc_auc_score(labels, probabilities[PRIMARY]))
    rows = []
    for method in COMPARATORS:
        reference_auc = float(roc_auc_score(labels, probabilities[method]))
        differences = primary_values - bootstrap_auc(probabilities[method])
        low, high = np.quantile(differences, (0.025, 0.975))
        rows.append({
            "method_A": PRIMARY, "method_B": method, "auc_A": primary_auc, "auc_B": reference_auc,
            "auc_A_minus_B": primary_auc - reference_auc, "ci95_low": float(low), "ci95_high": float(high),
            "patients": patient_count, "valid_replicates": int(valid.sum()), "seed": BOOTSTRAP_SEED,
        })
    return rows


def compare_completed_groups(base, cases, manifest_hash):
    # 按时间选每组首份审核通过的结果，杜绝按分数挑选重复运行。
    runs = {}
    for method in TEST_GROUPS:
        for summary_file in sorted((base / method).glob("*/test_summary.json")):
            report = read_json(summary_file)
            if report.get("run_state") == "finished" and report.get("output_audit") == "passed":
                runs[method] = (summary_file.parent, report)
                break
    print(f"已完成 {len(runs)}/{len(TEST_GROUPS)} 组测试。", flush=True)
    if len(runs) < len(TEST_GROUPS):
        return
    print("8 组均已完成，核对逐结节预测并计算患者级配对 AUC 差值。", flush=True)
    ids = [row["nodule_id"] for row in cases]
    patient_ids = [row["patient_id"] for row in cases]
    labels = np.asarray([int(row["label"]) for row in cases], dtype=np.int64)
    results, probabilities = [], {}
    for method, (directory, report) in runs.items():
        if (report["source_split"] != "test" or report["method"] != method
                or report["threshold_M"] != THRESHOLD_M or report["folds"] != FOLDS
                or report["inputs"]["test_csv"]["sha256"] != manifest_hash):
            raise ValueError(f"{method} 的测试来源、阈值或折数不一致")
        _, saved = read_csv(directory / "test_predictions.csv")
        lookup = {row["nodule_id"]: row for row in saved}
        if len(saved) != len(ids) or set(lookup) != set(ids):
            raise ValueError(f"{method} 的测试结节存在重复或缺失")
        ordered = [lookup[nodule] for nodule in ids]
        if any(row["patient_id"] != case["patient_id"] or row["label"] != case["label"]
               for row, case in zip(ordered, cases)):
            raise ValueError(f"{method} 的测试患者或真实标签发生变化")
        p = np.asarray([float(row["probability_M"]) for row in ordered])
        per_fold = np.asarray([[float(row[name]) for name in FOLD_PROB_COLUMNS] for row in ordered])
        prediction = (p >= THRESHOLD_M).astype(np.int64)
        if (not np.isfinite(per_fold).all() or np.any((per_fold < 0) | (per_fold > 1))
                or not np.allclose(p, per_fold.mean(axis=1), rtol=0.0, atol=1e-10)
                or not np.array_equal(prediction, [int(row["predicted_label"]) for row in ordered])):
            raise ValueError(f"{method} 的折均值或预测标签不一致")
        points = scores(labels, p, prediction)
        recorded = {row["metric"]: row for row in report["test_metrics"]}
        if any(abs(estimate - recorded[key]["estimate"]) > 1e-10 for key, estimate in points.items()):
            raise ValueError(f"{method} 的回读指标与报告不一致")
        probabilities[method] = p
        results.append({
            "method": method, **points, "auc_ci95_low": recorded["roc_auc"]["ci95_low"],
            "auc_ci95_high": recorded["roc_auc"]["ci95_high"], "source_run": str(directory),
        })
    paired = paired_auc_intervals(labels, patient_ids, probabilities)
    comparison_dir = base / "comparison" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    comparison_dir.mkdir(parents=True, exist_ok=False)
    write_checked_csv(comparison_dir / "test_comparison.csv", tuple(results[0]), results)
    write_checked_csv(comparison_dir / "test_paired_auc.csv", tuple(paired[0]), paired)
    for row in paired:
        print(f"纹理 TGRA 减 {row['method_B']} 的 AUC 差值 {row['auc_A_minus_B']:+.4f} "
              f"配对 95% CI [{row['ci95_low']:+.4f}, {row['ci95_high']:+.4f}]", flush=True)
    print(f"8 组汇总目录 {comparison_dir}", flush=True)


def main():
    if not math.isfinite(TEMPERATURE) or TEMPERATURE <= 0 or not 0 <= THRESHOLD_M <= 1:
        raise SystemExit("投票温度必须为有限正数，分类阈值必须在 [0, 1] 内")
    if TOP_K < 1 or BOOTSTRAP_REPLICATES < 100:
        raise SystemExit("TOP_K 必须为正，重采样次数至少为 100")
    started = monotonic()
    print("预留测试集推理 | 五折等权平均 | 固定阈值 0.5 | 按患者计算置信区间", flush=True)
    output = OUTPUT_ROOT / "texture_vote" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    summary_path = output / "test_summary.json"
    summary = {
        "run_state": "in_progress", "source_split": "test", "source_step11": str(SOURCE),
        "method": "texture_vote", "vote_rule": "texture_cosine_weighted_neighbor_vote", "ensemble": "mean_of_five_training_banks",
        "folds": FOLDS, "neighbors_per_bank": TOP_K, "temperature": TEMPERATURE, "threshold_M": THRESHOLD_M,
    }
    write_json(summary_path, summary)
    print(f"结果目录 {output}", flush=True)
    try:
        print("[1/4] 核对训练集、预留测试集、56 项纹理和参考运行", flush=True)
        train_rows, test_rows, train_texture, test_texture, train_folds, columns, source, paths, hashes = load_inputs()
        test_patients = {row["patient_id"] for row in test_rows}
        print(f"[1/4] 测试集 {len(test_patients)} 位患者、{len(test_rows)} 个结节", flush=True)
        progress = Progress("[2/4] 逐折核对训练病例库并对测试集投票", FOLDS)
        fold_votes, links = [], []
        for fold in range(1, FOLDS + 1):
            bank, kept, mean, scale = load_bank(fold, train_rows, train_texture, train_folds, columns, source)
            if test_patients & set(bank["patient_id"]):
                raise ValueError(f"第 {fold} 折病例库出现测试患者")
            keys = texture_keys(test_texture, kept, mean, scale)
            votes, records = vote_from_bank(fold, test_rows, keys, bank)
            fold_votes.append(votes)
            links.extend(records)
            progress.update(fold)
        fold_probabilities = np.asarray(fold_votes)
        probability = fold_probabilities.mean(axis=0)
        prediction = (probability >= THRESHOLD_M).astype(np.int64)
        labels = np.asarray([int(row["label"]) for row in test_rows], dtype=np.int64)
        metrics, valid_bootstrap = bootstrap_metrics(labels, probability, prediction, test_rows)
        per_bank = [
            {"bank_fold": fold, **scores(labels, votes, (votes >= THRESHOLD_M).astype(np.int64))}
            for fold, votes in enumerate(fold_probabilities, start=1)
        ]
        predictions = [
            {"patient_id": row["patient_id"], "nodule_id": row["nodule_id"], "label": int(labels[i]),
             "probability_M": float(probability[i]), "predicted_label": int(prediction[i]),
             **{name: float(fold_probabilities[bank, i]) for bank, name in enumerate(FOLD_PROB_COLUMNS)}}
            for i, row in enumerate(test_rows)
        ]

        print("[4/4] 输出测试指标、ROC、混淆矩阵和近邻明细并回读审核", flush=True)
        write_checked_csv(output / "test_predictions.csv", PREDICTION_COLUMNS, predictions)
        write_checked_csv(output / "test_metrics.csv", METRIC_COLUMNS, metrics)
        write_checked_csv(output / "test_bank_metrics.csv", tuple(per_bank[0]), per_bank)
        write_checked_csv(output / "test_retrieval_neighbors.csv", NEIGHBOR_COLUMNS, links)
        _, readback_links = read_csv(output / "test_retrieval_neighbors.csv")
        audit_neighbors(readback_links, train_rows, test_rows, train_folds, fold_probabilities)
        auc = next(row["estimate"] for row in metrics if row["metric"] == "roc_auc")
        matrix = save_figures(output, labels, probability, prediction, auc)
        if any(sha256_file(path) != hashes[name] for name, path in paths.items()):
            raise ValueError("源清单或纹理表在运行中发生变化")
        summary.update(
            run_state="finished", output_audit="passed", test_patients=len(test_patients),
            test_nodules=len(test_rows), label_counts={
                "low_suspicion": int((labels == 0).sum()), "high_suspicion": int((labels == 1).sum()),
            },
            validation_overlap_patients=0, cross_split_patient_overlap=0, retrieval_links_verified=len(links), test_metrics=metrics,
            bank_metrics_same_test_cases=per_bank, confusion_matrix_labels_B_M=matrix,
            inputs={name: {"path": str(path), "sha256": hashes[name]} for name, path in paths.items()},
            confidence_intervals={
                "method": "patient_cluster_bootstrap_percentile", "confidence_level": 0.95,
                "seed": BOOTSTRAP_SEED, "requested_replicates": BOOTSTRAP_REPLICATES,
                "valid_replicates": valid_bootstrap,
            },
        )
    except Exception as exc:
        summary.update(run_state="failed", output_audit="failed", detail=f"{type(exc).__name__}: {exc}",
                       elapsed_seconds=round(monotonic() - started, 2))
        write_json(summary_path, summary)
        raise
    summary["elapsed_seconds"] = round(monotonic() - started, 2)
    write_json(summary_path, summary)
    for row in metrics:
        print(f"{row['metric']:<12} TEST {row['estimate']:.4f} "
              f"95% CI [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]", flush=True)
    print(f"测试审核通过，{len(test_rows)} 个预测、{len(links)} 条训练近邻记录。"
          f"总用时 {duration(summary['elapsed_seconds'])}。", flush=True)
    print(f"输出目录 {output}", flush=True)
    compare_completed_groups(OUTPUT_ROOT, test_rows, hashes["test_csv"])


if __name__ == "__main__":
    main()
