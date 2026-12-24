r"""H1 第 14 步，测试第 5 组：第 11 步无偏置纹理检索 TGRA。
在 PyCharm 选择 D:\conda-envs\torch\python.exe，单独运行此文件。
结果目录 H:\LIDC-IDRI-H1\step14_test\tgra_texture_no_bias
固定原 5 折及 0.5 阈值。八组完成后自动汇总并给出四项患者级配对 AUC 比较。
"""

import csv
import hashlib
import json
import math
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from time import monotonic

try:
    import joblib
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
    from torch import nn
    from torch.nn import functional as F
except ImportError as exc:
    raise SystemExit(
        "请在 PyCharm 选择 D:\\conda-envs\\torch\\python.exe。"
        f" 需要 PyTorch、NumPy、scikit-learn、joblib 和 matplotlib。原始错误：{exc}"
    ) from exc

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(r"H:\LIDC-IDRI-H1")
SPLIT_DIR = ROOT / "step3_random"
TEXTURE_DIR = ROOT / "step4_radiomics" / "full"
OUTPUT_ROOT = ROOT / "step14_test"
FOLDS = 5
TOP_K = 5
SEED = 42
BATCH_SIZE = 8
THRESHOLD_M = 0.5
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42
SHAPE_ZYX = (64, 64, 64)
HU_WINDOW = (-1000.0, 400.0)
TGRA_ARCHITECTURE = "ct_resnet18_tgra_residual_cross_attention_no_similarity_bias"
FOLD_PROB_COLUMNS = tuple(f"fold_{fold:02d}_probability_M" for fold in range(1, FOLDS + 1))
PREDICTION_COLUMNS = (
    "patient_id", "nodule_id", "label", "probability_M", "predicted_label", *FOLD_PROB_COLUMNS,
)
NEIGHBOR_COLUMNS = (
    "bank_fold", "query_patient_id", "query_nodule_id", "rank", "neighbor_patient_id",
    "neighbor_nodule_id", "neighbor_label", "key_cosine_similarity", "attention_weight",
)
METRIC_COLUMNS = ("metric", "estimate", "ci95_low", "ci95_high")


@dataclass(frozen=True)
class ModelSpec:
    title: str
    source: str
    checkpoint: str
    architecture: str | None
    uses_ct: bool = True
    uses_texture: bool = False
    retrieval: str | None = None


MODELS = {
    "ct_resnet18": ModelSpec(
        "CT ResNet18", "step5_ct_resnet18/cv5/20261221_192830_739980",
        "resnet18_3d_last.pt", "ct_resnet18_3d",
    ),
    "texture_logistic": ModelSpec(
        "Texture logistic regression", "step6_texture_logistic/cv5/20261221_235155_951290",
        "texture_logistic.joblib", None, uses_ct=False, uses_texture=True,
    ),
    "ct_texture_fusion": ModelSpec(
        "CT + texture concatenation", "step7_ct_texture_fusion/cv5/20261222_002424_142439",
        "resnet18_3d_fusion_last.pt", "ct_texture_concat_resnet18_3d", uses_texture=True,
    ),
    "ct_texture_guided": ModelSpec(
        "CT with auxiliary texture supervision", "step8_texture_guided/cv5/20261222_154908_324851",
        "resnet18_3d_texture_guided_last.pt", "ct_resnet18_3d_aux_texture_prediction",
    ),
    "tgra_texture_no_bias": ModelSpec(
        "TGRA texture retrieval, no bias", "step11/cv5/texture_no_bias/20261223_220244_529644",
        "tgra_last.pt", TGRA_ARCHITECTURE, uses_texture=True, retrieval="texture",
    ),
    "tgra_ct_no_bias": ModelSpec(
        "TGRA CT retrieval, no bias", "step10-1/cv5/ct_no_bias/20261223_235958_907998",
        "tgra_last.pt", TGRA_ARCHITECTURE, retrieval="ct",
    ),
    "tgra_random_no_bias": ModelSpec(
        "TGRA random retrieval, no bias", "step12/cv5/random_no_bias/20261223_224003_272519",
        "tgra_last.pt", TGRA_ARCHITECTURE, retrieval="random",
    ),
}


class BasicBlock3D(nn.Module):
    def __init__(self, in_channels, channels, stride):
        super().__init__()
        self.conv1 = nn.Conv3d(in_channels, channels, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm3d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.skip = nn.Identity()
        if stride != 1 or in_channels != channels:
            self.skip = nn.Sequential(
                nn.Conv3d(in_channels, channels, 1, stride=stride, bias=False),
                nn.BatchNorm3d(channels),
            )

    def forward(self, image):
        features = self.relu(self.bn1(self.conv1(image)))
        features = self.bn2(self.conv2(features))
        return self.relu(features + self.skip(image))


class CTBackbone(nn.Module):
    def __init__(self, classifier_features=512):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv3d(1, 64, 7, stride=2, padding=3, bias=False),
            nn.BatchNorm3d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool3d(3, stride=2, padding=1),
        )
        self.layer1 = self.make_stage(64, 64, 1)
        self.layer2 = self.make_stage(64, 128, 2)
        self.layer3 = self.make_stage(128, 256, 2)
        self.layer4 = self.make_stage(256, 512, 2)
        self.pool = nn.AdaptiveAvgPool3d(1)
        self.classifier = nn.Linear(classifier_features, 1)

    @staticmethod
    def make_stage(in_channels, channels, stride):
        return nn.Sequential(BasicBlock3D(in_channels, channels, stride), BasicBlock3D(channels, channels, 1))

    def encode(self, image):
        image = self.stem(image)
        image = self.layer1(image)
        image = self.layer2(image)
        image = self.layer3(image)
        image = self.layer4(image)
        return self.pool(image).flatten(1)

    def forward(self, image):
        return self.classifier(self.encode(image)).squeeze(1)


class FusionModel(CTBackbone):
    def __init__(self, texture_features):
        super().__init__(512 + texture_features)

    def forward(self, image, texture):
        return self.classifier(torch.cat((self.encode(image), texture), dim=1)).squeeze(1)


class GuidedModel(CTBackbone):
    def __init__(self, texture_features):
        super().__init__()
        self.texture_head = nn.Linear(512, texture_features)


class TGRA(CTBackbone):
    def __init__(self):
        super().__init__()
        self.query_norm = nn.LayerNorm(512)
        self.reference_norm = nn.LayerNorm(512)
        self.query_projection = nn.Linear(512, 64, bias=False)
        self.key_projection = nn.Linear(512, 64, bias=False)
        self.value_projection = nn.Linear(514, 128)
        self.context_projection = nn.Linear(128, 512)

    def forward(self, image, reference_embeddings, reference_labels):
        vector = self.encode(image)
        references = self.reference_norm(reference_embeddings)
        query = self.query_projection(self.query_norm(vector))
        keys = self.key_projection(references)
        classes = F.one_hot(reference_labels.long(), num_classes=2).to(references.dtype)
        values = self.value_projection(torch.cat((references, classes), dim=-1))
        logits = torch.einsum("bd,bkd->bk", query, keys).float() / math.sqrt(64)
        attention = torch.softmax(logits, dim=1)
        context = torch.sum(attention.unsqueeze(-1) * values, dim=1)
        augmented = vector + self.context_projection(context)
        return self.classifier(augmented).squeeze(1), attention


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


def save_figures(output, labels, probability, prediction, auc, title):
    false_positive, true_positive, _ = roc_curve(labels, probability)
    fig, axis = plt.subplots(figsize=(5.4, 5.2), layout="constrained")
    axis.plot(false_positive, true_positive, lw=2.2, color="#156185", label=f"5-fold ensemble AUC {auc:.3f}")
    axis.plot((0, 1), (0, 1), "--", color="#777777", linewidth=1, label="Chance")
    axis.set(xlim=(0, 1), ylim=(0, 1.015), xlabel="False positive rate", ylabel="True positive rate",
             title=f"{title} | test ROC")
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


def read_source(spec, train_rows, train_hash):
    directory = ROOT / spec.source
    report = read_json(directory / "cv_summary.json")
    config = report["config"]
    source_hash = report["input"].get("train_csv_sha256", report["input"].get("sha256"))
    if (report["run_state"] != "finished" or report["source_split"] != "train"
            or report["output_audit"] != "passed" or report["oof_prediction_rows_verified"] != len(train_rows)
            or source_hash != train_hash or config["folds"] != FOLDS or config["seed"] != SEED
            or config["threshold_M"] != THRESHOLD_M):
        raise ValueError(f"参考训练运行的审核、划分或配置不一致：{directory}")
    if spec.architecture is None:
        if config["model"] != "texture_only_logistic_regression":
            raise ValueError(f"预期第 6 步纯纹理逻辑回归模型：{directory}")
    elif (config["architecture"] != spec.architecture or tuple(config["shape_zyx"]) != SHAPE_ZYX
          or tuple(config["hu_window"]) != HU_WINDOW):
        raise ValueError(f"模型结构或 CT 输入配置不一致：{directory}")
    if spec.retrieval is not None and (
        config["retrieval_mode"] != spec.retrieval or config["attention"] != "residual_without_similarity_bias"
        or config["top_k"] != TOP_K or not config["one_nodule_per_neighbor_patient"]
        or report["retrieved_heldout_links_verified"] != len(train_rows) * TOP_K
    ):
        raise ValueError(f"TGRA 检索模式或近邻审核不一致：{directory}")

    fields, roster = read_csv(directory / "patient_folds.csv")
    folds_by_patient = {row["patient_id"]: int(row["heldout_fold"]) for row in roster}
    nodule_counts = Counter(row["patient_id"] for row in train_rows)
    if (fields != ("patient_id", "heldout_fold", "nodules") or len(roster) != len(folds_by_patient)
            or folds_by_patient.keys() != nodule_counts.keys()
            or any(int(row["nodules"]) != nodule_counts[row["patient_id"]] for row in roster)
            or set(folds_by_patient.values()) != set(range(1, FOLDS + 1))):
        raise ValueError(f"患者分折表与训练清单不一致：{directory}")
    for fold in range(1, FOLDS + 1):
        checkpoint = directory / f"fold_{fold:02d}" / spec.checkpoint
        if not checkpoint.is_file() or checkpoint.stat().st_size == 0:
            raise FileNotFoundError(f"模型文件不存在或为空：{checkpoint}")
    return report, folds_by_patient


def read_test_texture(test_rows, train_count, hashes, source):
    config = read_json(TEXTURE_DIR / "radiomics_config.json")
    audit = read_json(TEXTURE_DIR / "radiomics_audit.json")
    columns = tuple(config["feature_columns"])
    counts = Counter(name.split("_")[1] for name in columns if name.startswith("original_"))
    if (len(columns) != 56 or len(set(columns)) != 56
            or counts != {"glcm": 24, "glrlm": 16, "glszm": 16}):
        raise ValueError("第 4 步纹理配置与原训练使用的 56 列不匹配")
    recorded_columns = source["input"].get("texture_columns", source["input"].get("feature_columns", columns))
    if (audit["status"] != "passed" or audit["mode"] != "full" or audit["failed_nodules"] != 0
            or audit["split_counts"]["train"] != train_count or audit["split_counts"]["test"] != len(test_rows)
            or "test_features.csv" not in audit["csv_files_verified"] or tuple(recorded_columns) != columns
            or source["input"]["texture_csv_sha256"] != hashes["train_features"]
            or any(config["input_csv_sha256"][f"{split}.csv"] != hashes[f"{split}_csv"] for split in ("train", "test"))):
        raise ValueError("纹理清单、患者划分或训练特征指纹与参考运行不一致")
    return read_features(TEXTURE_DIR / "test_features.csv", test_rows, columns), columns


def read_ct_images(rows):
    images = np.empty((len(rows), 1, *SHAPE_ZYX), dtype=np.float32)
    low, high = HU_WINDOW
    progress = Progress("[1/4] 读取并核对测试 CT VOI", len(rows))
    for i, row in enumerate(rows):
        with np.load(row["volume_path"], allow_pickle=False) as archive:
            for name in ("patient_id", "study_uid", "series_uid", "nodule_id", "label"):
                if str(archive[name].item()) != row[name]:
                    raise ValueError(f"CT VOI 的 {name} 与清单不一致：{row['nodule_id']}")
            ct = archive["image_hu"]
            if (ct.shape != SHAPE_ZYX or ct.dtype != np.float32 or not np.isfinite(ct).all()
                    or str(archive["array_order"].item()) != "zyx"
                    or not np.allclose(archive["spacing_xyz_mm"], (1.0, 1.0, 1.0), atol=1e-6, rtol=0.0)):
                raise ValueError(f"CT VOI 的尺寸、体素间距或 HU 数据错误：{row['nodule_id']}")
        if hashlib.sha256(np.ascontiguousarray(ct)).hexdigest() != row["image_sha256"]:
            raise ValueError(f"CT VOI 指纹与第 3 步清单不一致：{row['nodule_id']}")
        np.clip(ct, low, high, out=images[i, 0])
        images[i, 0] -= low
        images[i, 0] *= 2.0 / (high - low)
        images[i, 0] -= 1.0
        progress.update(i + 1)
    return torch.from_numpy(images)


def read_checkpoint(spec, source, fold):
    path = ROOT / spec.source / f"fold_{fold:02d}" / spec.checkpoint
    payload = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if (payload["fold"] != fold or payload["architecture"] != spec.architecture
            or payload["config"] != source["config"] or payload["epoch"] != source["config"]["epochs_per_fold"]):
        raise ValueError(f"模型权重元数据与训练汇总不一致：{path}")
    return payload


def trained_model(spec, payload, device):
    if spec.retrieval is not None:
        model = TGRA()
    elif spec.architecture == "ct_texture_concat_resnet18_3d":
        model = FusionModel(len(payload["texture_preprocessing"]["kept_indices"]))
    elif spec.architecture == "ct_resnet18_3d_aux_texture_prediction":
        model = GuidedModel(len(payload["texture_preprocessing"]["kept_indices"]))
    else:
        model = CTBackbone()
    model.load_state_dict(payload["model_state_dict"], strict=True, assign=True)
    return model.to(device).eval()


def apply_texture_preprocessing(features, columns, preprocessing, fit_count):
    kept = np.asarray(preprocessing["kept_indices"], dtype=np.int64)
    mean = np.asarray(preprocessing["mean"], dtype=np.float64)
    scale = np.asarray(preprocessing["scale"], dtype=np.float64)
    if (tuple(preprocessing["input_feature_columns"]) != columns or preprocessing["fit_nodules"] != fit_count
            or kept.ndim != 1 or not kept.size or len(np.unique(kept)) != kept.size
            or np.any((kept < 0) | (kept >= len(columns))) or mean.shape != kept.shape or scale.shape != kept.shape
            or not np.isfinite(mean).all() or not np.isfinite(scale).all() or np.any(scale <= 0)):
        raise ValueError("每折保存的纹理标准化参数与该折训练范围不一致")
    scaled = ((features[:, kept] - mean) / scale).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("使用保存的纹理参数后出现非有限数值")
    return scaled


def predict_logistic(spec, fold, features, columns, fit_count):
    path = ROOT / spec.source / f"fold_{fold:02d}" / spec.checkpoint
    payload = joblib.load(path)
    pipeline = payload["pipeline"]
    if (payload["fold"] != fold or tuple(payload["feature_columns"]) != columns
            or list(pipeline.classes_) != [0, 1]
            or not np.all(pipeline.named_steps["scaler"].n_samples_seen_ == fit_count)):
        raise ValueError(f"逻辑回归模型的类别、纹理列或拟合范围不一致：{path}")
    return pipeline.predict_proba(features)[:, 1]


@torch.inference_mode()
def infer_torch(model, inputs, device, caption, return_embeddings=False):
    total = inputs[0].shape[0]
    batches = math.ceil(total / BATCH_SIZE)
    progress = Progress(caption, batches)
    values, attention = [], []
    for batch, start in enumerate(range(0, total, BATCH_SIZE), start=1):
        subset = [tensor[start:start + BATCH_SIZE].to(device) for tensor in inputs]
        if return_embeddings:
            result = model.encode(subset[0])
        else:
            result = model(*subset)
            if isinstance(result, tuple):
                result, weights = result
                attention.append(weights.float().cpu().numpy())
            result = torch.sigmoid(result.float())
        values.append(result.float().cpu().numpy())
        progress.update(batch)
    values = np.concatenate(values)
    if not np.isfinite(values).all():
        raise ValueError("模型推理出现非有限数值")
    return values, np.concatenate(attention) if attention else None


def load_bank(spec, fold, fit_rows, test_patients):
    path = ROOT / spec.source / f"fold_{fold:02d}" / "retrieval_bank.npz"
    fields = ("nodule_id", "patient_id", "label", "ct_embedding")
    if spec.retrieval != "random":
        fields += ("retrieval_key",)
    with np.load(path, allow_pickle=False) as archive:
        bank = {name: archive[name] for name in fields}
    if (not np.array_equal(bank["nodule_id"], [row["nodule_id"] for row in fit_rows])
            or not np.array_equal(bank["patient_id"], [row["patient_id"] for row in fit_rows])
            or not np.array_equal(bank["label"], [int(row["label"]) for row in fit_rows])
            or test_patients.intersection(bank["patient_id"])):
        raise ValueError(f"病例库与本折训练范围不一致，或包含测试患者：{path}")
    embeddings = bank["ct_embedding"]
    if (embeddings.shape != (len(fit_rows), 512) or embeddings.dtype != np.float32
            or not np.isfinite(embeddings).all()):
        raise ValueError(f"病例库 CT 表征无效：{path}")
    return bank


def normalized_keys(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)


def similarity_neighbors(query_keys, bank_keys, bank_patients):
    if (bank_keys.ndim != 2 or bank_keys.shape != (len(bank_patients), query_keys.shape[1])
            or bank_keys.dtype != np.float32 or not np.isfinite(bank_keys).all()):
        raise ValueError("检索向量维度、类型或数值不一致")
    similarity = np.clip(query_keys @ bank_keys.T, -1.0, 1.0)
    if not np.isfinite(similarity).all():
        raise ValueError("检索相似度中出现非有限值")
    ranked = np.argsort(-similarity, axis=1, kind="stable")
    selected = np.empty((len(query_keys), TOP_K), dtype=np.int64)
    for i, ranking in enumerate(ranked):
        used_patients = set()
        picked = []
        for index in ranking:
            patient = bank_patients[index]
            if patient in used_patients:
                continue
            used_patients.add(patient)
            picked.append(index)
            if len(picked) == TOP_K:
                break
        if len(picked) != TOP_K:
            raise ValueError("有效的训练参考患者数不足")
        selected[i] = picked
    return selected, np.take_along_axis(similarity, selected, axis=1)


def random_neighbors(bank_patients, query_count, fold):
    bank_rows_by_patient = {}
    for bank_row, patient in enumerate(bank_patients):
        bank_rows_by_patient.setdefault(patient, []).append(bank_row)
    eligible = np.asarray(sorted(bank_rows_by_patient))
    if len(eligible) < TOP_K:
        raise ValueError("随机检索可用的训练患者不足")
    rng = np.random.default_rng(SEED + fold)
    selected = np.empty((query_count, TOP_K), dtype=np.int64)
    for i in range(query_count):
        chosen = rng.choice(eligible, size=TOP_K, replace=False)
        selected[i] = [rng.choice(bank_rows_by_patient[patient]) for patient in chosen]
    return selected


def predict_retrieval_fold(spec, fold, model, payload, images, features, columns, bank,
                           test_rows, guided_report, device):
    if spec.retrieval == "random":
        neighbors = random_neighbors(bank["patient_id"], len(test_rows), fold)
        similarity = None
    else:
        if spec.retrieval == "texture":
            scaled = apply_texture_preprocessing(
                features, columns, payload["texture_preprocessing"], len(bank["label"]),
            )
            query_keys = normalized_keys(scaled)
        else:
            guided = MODELS["ct_texture_guided"]
            expected_path = ROOT / guided.source / f"fold_{fold:02d}" / guided.checkpoint
            if Path(payload["reference_checkpoint"]) != expected_path:
                raise ValueError(f"第 {fold} 折 CT 检索编码器与原训练不一致")
            encoder_payload = read_checkpoint(guided, guided_report, fold)
            encoder = trained_model(guided, encoder_payload, device)
            embeddings, _ = infer_torch(
                encoder, [images], device, f"[2/4] 第 {fold}/{FOLDS} 折编码查询 CT",
                return_embeddings=True,
            )
            query_keys = normalized_keys(embeddings)
            del encoder, encoder_payload
            if not np.allclose(bank["retrieval_key"], normalized_keys(bank["ct_embedding"]), atol=1e-7, rtol=0.0):
                raise ValueError(f"第 {fold} 折 CT 检索向量与保存的病例表征不一致")
        neighbors, similarity = similarity_neighbors(query_keys, bank["retrieval_key"], bank["patient_id"])

    reference_embeddings = torch.from_numpy(bank["ct_embedding"][neighbors])
    reference_labels = torch.from_numpy(bank["label"][neighbors])
    probabilities, attention = infer_torch(
        model, [images, reference_embeddings, reference_labels], device, f"[2/4] 第 {fold}/{FOLDS} 折 TGRA 推理",
    )
    if (attention is None or attention.shape != neighbors.shape
            or not np.isfinite(attention).all() or np.any(attention < 0)
            or not np.allclose(attention.sum(axis=1), 1.0, atol=1e-6, rtol=0.0)):
        raise ValueError(f"第 {fold} 折注意力权重无效")
    links = []
    for i, row in enumerate(test_rows):
        for position, index in enumerate(neighbors[i]):
            links.append({
                "bank_fold": fold, "query_patient_id": row["patient_id"], "query_nodule_id": row["nodule_id"],
                "rank": position + 1, "neighbor_patient_id": str(bank["patient_id"][index]),
                "neighbor_nodule_id": str(bank["nodule_id"][index]), "neighbor_label": int(bank["label"][index]),
                "key_cosine_similarity": "" if similarity is None else float(similarity[i, position]),
                "attention_weight": float(attention[i, position]),
            })
    return probabilities, links


def audit_links(links, train_rows, test_rows, folds_by_patient, retrieval):
    train_cases = {row["nodule_id"]: row for row in train_rows}
    test_cases = {row["nodule_id"]: row for row in test_rows}
    grouped = {}
    test_patients = {row["patient_id"] for row in test_rows}
    for link in links:
        fold, query_id = int(link["bank_fold"]), link["query_nodule_id"]
        query = test_cases[query_id]
        reference = train_cases[link["neighbor_nodule_id"]]
        if (reference["patient_id"] in test_patients or folds_by_patient[reference["patient_id"]] == fold
                or link["query_patient_id"] != query["patient_id"]
                or link["neighbor_patient_id"] != reference["patient_id"]
                or link["neighbor_label"] != reference["label"]):
            raise ValueError(f"发现跨折、跨集合或患者信息不匹配的参考病例：{query_id}")
        grouped.setdefault((fold, query_id), []).append(link)
    if len(links) != len(test_rows) * FOLDS * TOP_K or len(grouped) != len(test_rows) * FOLDS:
        raise ValueError("逐结节近邻记录数与预期不一致")
    for fold in range(1, FOLDS + 1):
        for query in test_rows:
            neighbors = grouped[(fold, query["nodule_id"])]
            weights = np.asarray([float(link["attention_weight"]) for link in neighbors])
            if ([int(link["rank"]) for link in neighbors] != list(range(1, TOP_K + 1))
                    or len({link["neighbor_patient_id"] for link in neighbors}) != TOP_K
                    or np.any(weights < 0) or not np.isclose(weights.sum(), 1, atol=1e-6, rtol=0.0)):
                raise ValueError(f"近邻排序、患者唯一性或注意力权重无效：{query['nodule_id']}")
            if retrieval != "random":
                cosine = np.asarray([float(link["key_cosine_similarity"]) for link in neighbors])
                if not np.isfinite(cosine).all() or np.any(np.abs(cosine) > 1) or np.any(np.diff(cosine) > 1e-6):
                    raise ValueError(f"余弦相似度的范围或排序无效：{query['nodule_id']}")
            elif any(link["key_cosine_similarity"] for link in neighbors):
                raise ValueError("随机检索的余弦相似度字段应为空")


def predict_group(spec, source, train_rows, test_rows, folds_by_patient, images, features, columns,
                  guided_report, device):
    test_patients = {row["patient_id"] for row in test_rows}
    fold_predictions, links = [], []
    progress = Progress(f"[2/4] {spec.title} 推理", FOLDS)
    for fold in range(1, FOLDS + 1):
        fit_rows = [row for row in train_rows if folds_by_patient[row["patient_id"]] != fold]
        if test_patients.intersection(row["patient_id"] for row in fit_rows):
            raise ValueError(f"第 {fold} 折的训练患者与预留测试集重叠")
        if not spec.uses_ct:
            probabilities = predict_logistic(spec, fold, features, columns, len(fit_rows))
        else:
            payload = read_checkpoint(spec, source, fold)
            model = trained_model(spec, payload, device)
            if spec.retrieval is not None:
                bank = load_bank(spec, fold, fit_rows, test_patients)
                probabilities, records = predict_retrieval_fold(
                    spec, fold, model, payload, images, features, columns, bank, test_rows, guided_report, device,
                )
                links.extend(records)
            else:
                inputs = [images]
                if spec.uses_texture:
                    texture = apply_texture_preprocessing(
                        features, columns, payload["texture_preprocessing"], len(fit_rows),
                    )
                    inputs.append(torch.from_numpy(texture))
                probabilities, _ = infer_torch(model, inputs, device, f"[2/4] 第 {fold}/{FOLDS} 折推理")
            del model, payload
        if (probabilities.shape != (len(test_rows),) or not np.isfinite(probabilities).all()
                or np.any((probabilities < 0) | (probabilities > 1))):
            raise ValueError(f"第 {fold} 折的测试预测数量或数值不正确")
        fold_predictions.append(np.asarray(probabilities, dtype=np.float64))
        progress.update(fold)
    return np.asarray(fold_predictions), links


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


def main(model_name):
    spec = MODELS[model_name]
    started = monotonic()
    print("预留测试集推理 | 五折等权平均 | 固定阈值 0.5 | 按患者计算置信区间", flush=True)
    output = OUTPUT_ROOT / model_name / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    summary_path = output / "test_summary.json"
    summary = {
        "run_state": "in_progress", "source_split": "test", "method": model_name,
        "source_training_run": str(ROOT / spec.source), "folds": FOLDS,
        "ensemble": "mean_of_five_fold_probabilities", "threshold_M": THRESHOLD_M,
        "retrieval_mode": spec.retrieval,
    }
    write_json(summary_path, summary)
    print(f"测试组别 {spec.title} | 输出目录 {output}", flush=True)
    try:
        print("[1/4] 核对患者划分、输入清单和训练文件", flush=True)
        input_paths = {"train_csv": SPLIT_DIR / "train.csv", "test_csv": SPLIT_DIR / "test.csv"}
        if spec.uses_texture:
            input_paths.update(train_features=TEXTURE_DIR / "train_features.csv",
                               test_features=TEXTURE_DIR / "test_features.csv")
        hashes = {name: sha256_file(path) for name, path in input_paths.items()}
        train_rows, test_rows = load_split_manifests(read_json(SPLIT_DIR / "split_summary.json"))
        source, folds_by_patient = read_source(spec, train_rows, hashes["train_csv"])
        test_patients = {row["patient_id"] for row in test_rows}
        if test_patients.intersection(folds_by_patient):
            raise ValueError("训练分折表与预留测试集出现相同患者")
        print(f"[1/4] 测试集 {len(test_patients)} 位患者、{len(test_rows)} 个结节", flush=True)
        guided_report = None
        if spec.retrieval == "ct":
            guided = MODELS["ct_texture_guided"]
            guided_report, guided_folds = read_source(guided, train_rows, hashes["train_csv"])
            if (guided_folds != folds_by_patient
                    or Path(source["input"]["guided_reference"]) != ROOT / guided.source):
                raise ValueError("CT 检索编码器的来源或患者分折与 TGRA 主模型不一致")
        features, columns = None, ()
        if spec.uses_texture:
            features, columns = read_test_texture(test_rows, len(train_rows), hashes, source)
        images = read_ct_images(test_rows) if spec.uses_ct else None
        device = torch.device("cuda" if spec.uses_ct and torch.cuda.is_available() else "cpu")
        if device.type == "cuda":
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        print(f"设备 {device_name} | 使用保存的 5 折模型做测试推理", flush=True)
        fold_probabilities, links = predict_group(
            spec, source, train_rows, test_rows, folds_by_patient, images, features, columns, guided_report, device,
        )
        probability = fold_probabilities.mean(axis=0)
        prediction = (probability >= THRESHOLD_M).astype(np.int64)
        labels = np.asarray([int(row["label"]) for row in test_rows], dtype=np.int64)
        metrics, valid_bootstrap = bootstrap_metrics(labels, probability, prediction, test_rows)
        per_fold = [
            {"model_fold": fold, **scores(labels, values, (values >= THRESHOLD_M).astype(np.int64))}
            for fold, values in enumerate(fold_probabilities, 1)
        ]
        predictions = [
            {"patient_id": row["patient_id"], "nodule_id": row["nodule_id"], "label": int(labels[i]),
             "probability_M": float(probability[i]), "predicted_label": int(prediction[i]),
             **{name: float(fold_probabilities[fold, i]) for fold, name in enumerate(FOLD_PROB_COLUMNS)}}
            for i, row in enumerate(test_rows)
        ]
        print("[4/4] 写出指标、预测、ROC、混淆矩阵并回读审核", flush=True)
        write_checked_csv(output / "test_predictions.csv", PREDICTION_COLUMNS, predictions)
        write_checked_csv(output / "test_metrics.csv", METRIC_COLUMNS, metrics)
        write_checked_csv(output / "test_fold_metrics.csv", tuple(per_fold[0]), per_fold)
        if spec.retrieval is not None:
            write_checked_csv(output / "test_retrieval_neighbors.csv", NEIGHBOR_COLUMNS, links)
            _, recorded_links = read_csv(output / "test_retrieval_neighbors.csv")
            audit_links(recorded_links, train_rows, test_rows, folds_by_patient, spec.retrieval)
        auc = next(row["estimate"] for row in metrics if row["metric"] == "roc_auc")
        matrix = save_figures(output, labels, probability, prediction, auc, spec.title)
        if any(sha256_file(path) != hashes[name] for name, path in input_paths.items()):
            raise ValueError("源清单或特征文件在运行过程中发生变化")
        summary.update(
            run_state="finished", output_audit="passed", inference_device=device_name,
            test_patients=len(test_patients), test_nodules=len(test_rows), label_counts={
                "low_suspicion": int((labels == 0).sum()), "high_suspicion": int((labels == 1).sum()),
            },
            validation_overlap_patients=0, cross_split_patient_overlap=0, retrieval_links_verified=len(links), test_metrics=metrics,
            fold_metrics_same_test_cases=per_fold, confusion_matrix_labels_B_M=matrix,
            inputs={name: {"path": str(path), "sha256": hashes[name]} for name, path in input_paths.items()},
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
    print(f"审核通过，{len(test_rows)} 个测试预测，{len(links)} 条检索记录。"
          f"总用时 {duration(summary['elapsed_seconds'])}。", flush=True)
    print(f"输出目录 {output}", flush=True)
    compare_completed_groups(OUTPUT_ROOT, test_rows, hashes["test_csv"])


if __name__ == "__main__":
    main("tgra_texture_no_bias")
