r"""H1 预留验证集：第 11 步纹理近邻加权投票。

PyCharm 解释器：D:\conda-envs\torch\python.exe
读取第 11 步保存的训练病例库及其纹理标准化参数。
每折用纹理余弦相似度选 5 位不同训练患者的参考结节，按相似度投票。
对每个验证结节平均 5 折的投票分数。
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
OUTPUT_ROOT = ROOT / "step13_validation" / "texture_vote"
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
    train_csv, val_csv = SPLIT_DIR / "train.csv", SPLIT_DIR / "val.csv"
    train_rows, val_rows = read_csv(train_csv)[1], read_csv(val_csv)[1]
    split_by_patient = {row["patient_id"]: row["split"] for row in read_csv(SPLIT_DIR / "patient_split.csv")[1]}
    audit = read_json(SPLIT_DIR / "leakage_audit.json")
    disjoint_fields = ("patient_id", "nodule_id", "study_uid", "series_uid", "image_sha256", "volume_path")
    if (split_summary["status"] != "passed" or split_summary["seed"] != 42
            or split_summary["split_method"] != "simple_random_patient_shuffle"
            or audit["status"] != "passed"
            or any(audit["cross_split_counts"].get(key) != 0 for key in disjoint_fields)):
        raise ValueError("第 3 步患者级划分审核不匹配")
    for split, rows in (("train", train_rows), ("val", val_rows)):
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
        if {row[field] for row in train_rows} & {row[field] for row in val_rows}:
            raise ValueError(f"训练集与验证集存在重复 {field}")
    return train_rows, val_rows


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
    train_rows, val_rows = load_split_manifests(split)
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
        "train_csv": SPLIT_DIR / "train.csv", "val_csv": SPLIT_DIR / "val.csv",
        "train_features": TEXTURE_DIR / "train_features.csv", "val_features": TEXTURE_DIR / "val_features.csv",
    }
    fingerprints = {name: sha256_file(path) for name, path in paths.items()}
    if (audit["status"] != "passed" or audit["mode"] != "full" or audit["failed_nodules"] != 0
            or any(audit["split_counts"][name] != len(rows)
                   for name, rows in (("train", train_rows), ("val", val_rows)))
            or not {"train_features.csv", "val_features.csv"}.issubset(audit["csv_files_verified"])
            or fingerprints["train_csv"] != config["input_csv_sha256"]["train.csv"]
            or fingerprints["val_csv"] != config["input_csv_sha256"]["val.csv"]
            or fingerprints["train_csv"] != source["input"]["train_csv_sha256"]
            or fingerprints["train_features"] != source["input"]["texture_csv_sha256"]):
        raise ValueError("训练或验证数据指纹与第 4 步、第 11 步审计记录不一致")
    train_texture = read_features(paths["train_features"], train_rows, columns)
    val_texture = read_features(paths["val_features"], val_rows, columns)

    roster = read_csv(SOURCE / "patient_folds.csv")[1]
    train_folds = {row["patient_id"]: int(row["heldout_fold"]) for row in roster}
    if (len(train_folds) != len(roster) or train_folds.keys() != {row["patient_id"] for row in train_rows}
            or set(train_folds.values()) != set(range(1, FOLDS + 1))
            or {row["patient_id"] for row in val_rows} & train_folds.keys()):
        raise ValueError("第 11 步患者分折表与训练、验证患者归属不一致")
    return train_rows, val_rows, train_texture, val_texture, train_folds, columns, source, paths, fingerprints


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


def bootstrap_metrics(labels, probability, prediction, val_rows):
    points = scores(labels, probability, prediction)
    patients, inverse = np.unique([row["patient_id"] for row in val_rows], return_inverse=True)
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


def audit_neighbors(links, train_rows, val_rows, train_folds, fold_probabilities):
    train_cases = {row["nodule_id"]: row for row in train_rows}
    val_cases = {row["nodule_id"]: row for row in val_rows}
    grouped = {}
    for link in links:
        fold, query_id = int(link["bank_fold"]), link["query_nodule_id"]
        query = val_cases[query_id]
        reference = train_cases[link["neighbor_nodule_id"]]
        if (reference["patient_id"] == query["patient_id"] or train_folds[reference["patient_id"]] == fold
                or link["query_patient_id"] != query["patient_id"]
                or link["neighbor_patient_id"] != reference["patient_id"]
                or int(link["neighbor_label"]) != int(reference["label"])):
            raise ValueError(f"发现跨折或同患者参考病例：{query_id}")
        grouped.setdefault((fold, query_id), []).append(link)
    if len(links) != len(val_rows) * FOLDS * TOP_K or len(grouped) != len(val_rows) * FOLDS:
        raise ValueError("参考病例记录数与预期不一致")
    for fold in range(1, FOLDS + 1):
        for i, query in enumerate(val_rows):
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
             title="Texture neighbor vote | validation ROC")
    axis.set_aspect("equal", adjustable="box")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower right", frameon=False)
    fig.savefig(output / "val_roc.png", dpi=300, facecolor="white")
    plt.close(fig)

    matrix = confusion_matrix(labels, prediction, labels=[0, 1])
    if matrix.sum() != len(labels):
        raise ValueError("验证集混淆矩阵与评估样本数不一致")
    matrix_rows = [
        {"true_label": name, "predicted_B": int(row[0]), "predicted_M": int(row[1])}
        for name, row in zip(("B", "M"), matrix)
    ]
    write_checked_csv(output / "val_confusion_matrix.csv", ("true_label", "predicted_B", "predicted_M"), matrix_rows)
    fig, axis = plt.subplots(figsize=(4.8, 4.4), layout="constrained")
    maximum = max(1, int(matrix.max()))
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum, interpolation="nearest")
    axis.set_xticks((0, 1), ("B (0)", "M (1)"))
    axis.set_yticks((0, 1), ("B (0)", "M (1)"))
    axis.set(xlabel="Predicted label", ylabel="True label", title=f"Validation confusion matrix (n = {len(labels)})")
    for (row, column), count in np.ndenumerate(matrix):
        color = "white" if count > 0.55 * maximum else "#18263b"
        axis.text(column, row, str(count), ha="center", va="center", color=color, fontsize=18)
    fig.savefig(output / "val_confusion_matrix.png", dpi=300, facecolor="white")
    plt.close(fig)
    for filename in ("val_roc.png", "val_confusion_matrix.png"):
        with (output / filename).open("rb") as stream:
            if stream.read(8) != bytes.fromhex("89504e470d0a1a0a"):
                raise ValueError(f"{filename} 未正确保存为 PNG")
    return matrix.tolist()


def main():
    if not math.isfinite(TEMPERATURE) or TEMPERATURE <= 0 or not 0 <= THRESHOLD_M <= 1:
        raise SystemExit("投票温度必须为有限正数，分类阈值必须在 [0, 1] 内")
    if TOP_K < 1 or BOOTSTRAP_REPLICATES < 100:
        raise SystemExit("TOP_K 必须为正，重采样次数至少为 100")
    started = monotonic()
    output = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    summary_path = output / "val_summary.json"
    summary = {
        "run_state": "in_progress", "source_split": "val", "source_step11": str(SOURCE),
        "method": "texture_cosine_weighted_neighbor_vote", "ensemble": "mean_of_five_training_banks",
        "folds": FOLDS, "neighbors_per_bank": TOP_K, "temperature": TEMPERATURE, "threshold_M": THRESHOLD_M,
    }
    write_json(summary_path, summary)
    print(f"结果目录 {output}", flush=True)
    try:
        print("[1/4] 核对训练集、预留验证集、56 项纹理和参考运行", flush=True)
        train_rows, val_rows, train_texture, val_texture, train_folds, columns, source, paths, hashes = load_inputs()
        val_patients = {row["patient_id"] for row in val_rows}
        print(f"[1/4] 验证集 {len(val_patients)} 位患者、{len(val_rows)} 个结节", flush=True)
        progress = Progress("[2/4] 逐折核对训练病例库并对验证集投票", FOLDS)
        fold_votes, links = [], []
        for fold in range(1, FOLDS + 1):
            bank, kept, mean, scale = load_bank(fold, train_rows, train_texture, train_folds, columns, source)
            if val_patients & set(bank["patient_id"]):
                raise ValueError(f"第 {fold} 折病例库出现验证患者")
            keys = texture_keys(val_texture, kept, mean, scale)
            votes, records = vote_from_bank(fold, val_rows, keys, bank)
            fold_votes.append(votes)
            links.extend(records)
            progress.update(fold)
        fold_probabilities = np.asarray(fold_votes)
        probability = fold_probabilities.mean(axis=0)
        prediction = (probability >= THRESHOLD_M).astype(np.int64)
        labels = np.asarray([int(row["label"]) for row in val_rows], dtype=np.int64)
        metrics, valid_bootstrap = bootstrap_metrics(labels, probability, prediction, val_rows)
        per_bank = [
            {"bank_fold": fold, **scores(labels, votes, (votes >= THRESHOLD_M).astype(np.int64))}
            for fold, votes in enumerate(fold_probabilities, start=1)
        ]
        predictions = [
            {"patient_id": row["patient_id"], "nodule_id": row["nodule_id"], "label": int(labels[i]),
             "probability_M": float(probability[i]), "predicted_label": int(prediction[i]),
             **{name: float(fold_probabilities[bank, i]) for bank, name in enumerate(FOLD_PROB_COLUMNS)}}
            for i, row in enumerate(val_rows)
        ]

        print("[4/4] 输出验证指标、ROC、混淆矩阵和近邻明细并回读审核", flush=True)
        write_checked_csv(output / "val_predictions.csv", PREDICTION_COLUMNS, predictions)
        write_checked_csv(output / "val_metrics.csv", METRIC_COLUMNS, metrics)
        write_checked_csv(output / "val_bank_metrics.csv", tuple(per_bank[0]), per_bank)
        write_checked_csv(output / "val_retrieval_neighbors.csv", NEIGHBOR_COLUMNS, links)
        _, readback_links = read_csv(output / "val_retrieval_neighbors.csv")
        audit_neighbors(readback_links, train_rows, val_rows, train_folds, fold_probabilities)
        auc = next(row["estimate"] for row in metrics if row["metric"] == "roc_auc")
        matrix = save_figures(output, labels, probability, prediction, auc)
        if any(sha256_file(path) != hashes[name] for name, path in paths.items()):
            raise ValueError("源清单或纹理表在运行中发生变化")
        summary.update(
            run_state="finished", output_audit="passed", validation_patients=len(val_patients),
            validation_nodules=len(val_rows), label_counts={
                "low_suspicion": int((labels == 0).sum()), "high_suspicion": int((labels == 1).sum()),
            },
            cross_split_patient_overlap=0, retrieval_links_verified=len(links), validation_metrics=metrics,
            bank_metrics_same_validation_cases=per_bank, confusion_matrix_labels_B_M=matrix,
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
        print(f"{row['metric']:<12} VAL {row['estimate']:.4f} "
              f"95% CI [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}]", flush=True)
    print(f"验证审核通过，{len(val_rows)} 个预测、{len(links)} 条训练近邻记录。"
          f"总用时 {duration(summary['elapsed_seconds'])}。", flush=True)
    print(f"输出目录 {output}", flush=True)


if __name__ == "__main__":
    main()
