r"""H1 第 11 步：固定第 9 步的 5 折纹理近邻，关闭注意力里的相似度偏置。

PyCharm 解释器：D:\conda-envs\torch\python.exe
复用第 9 步同一折的病例库，训练前逐条核对第 9 步保存的折外近邻和顺序。
所有结果写到 H:\LIDC-IDRI-H1\step11\cv5\texture_no_bias 的时间戳目录。
"""

import csv
import hashlib
import json
import math
import random
from collections import Counter
from datetime import datetime
from pathlib import Path
from time import monotonic

try:
    import matplotlib
    import numpy as np
    import sklearn
    import torch
    from sklearn.feature_selection import VarianceThreshold
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve
    from sklearn.preprocessing import StandardScaler
    from torch import nn
    from torch.nn import functional as F
    from torch.utils.data import DataLoader, Subset, TensorDataset
except ImportError as exc:
    raise SystemExit(
        "请在 PyCharm 选择 D:\\conda-envs\\torch\\python.exe。"
        f" 需要 PyTorch、NumPy、scikit-learn 和 matplotlib。原始错误：{exc}"
    ) from exc

matplotlib.use("Agg")
import matplotlib.pyplot as plt


FOLDS = 5
TOP_K = 5
TEMPERATURE = 0.2
ROOT = Path(r"H:\LIDC-IDRI-H1")
SPLIT_DIR = ROOT / "step3_random"
TEXTURE_DIR = ROOT / "step4_radiomics" / "full"
STEP9_RUN_DIR = ROOT / "step9_tgra" / "cv5" / "texture" / "20261222_202507_271300"
OUTPUT_ROOT = ROOT / "step11" / f"cv{FOLDS}" / "texture_no_bias"
SEED = 42
EPOCHS = 30
BATCH_SIZE = 8
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 0.0001
HU_WINDOW = (-1000.0, 400.0)
THRESHOLD_M = 0.5
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 42
AMP_CUDA = True
SHAPE_ZYX = (64, 64, 64)
TEXTURE_COUNTS = {"glcm": 24, "glrlm": 16, "glszm": 16}
ARCHITECTURE = "ct_resnet18_tgra_residual_cross_attention_no_similarity_bias"
PREDICTION_COLUMNS = (
    "patient_id", "nodule_id", "label", "heldout_fold", "probability_M", "predicted_label",
    "step8_probability_M", "retrieval_vote_probability_M",
)
METRIC_COLUMNS = ("metric", "estimate", "ci95_low", "ci95_high", "fold_mean", "fold_sd")
PATIENT_COLUMNS = ("patient_id", "heldout_fold", "nodules")
HISTORY_COLUMNS = ("epoch", "train_loss", "samples", "seconds")
NEIGHBOR_COLUMNS = (
    "heldout_fold", "query_patient_id", "query_nodule_id", "rank", "neighbor_patient_id",
    "neighbor_nodule_id", "neighbor_label", "key_cosine_similarity", "similarity_weight", "attention_weight",
)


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

    def forward(self, x):
        features = self.relu(self.bn1(self.conv1(x)))
        features = self.bn2(self.conv2(features))
        return self.relu(features + self.skip(x))


class CTBackbone(nn.Module):
    def __init__(self):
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
        self.classifier = nn.Linear(512, 1)
        for module in self.modules():
            if isinstance(module, nn.Conv3d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")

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
        # 训练病例类别编码为两维，和该病例的 CT 表征共同提供上下文。
        categories = F.one_hot(reference_labels.long(), num_classes=2).to(references.dtype)
        values = self.value_projection(torch.cat((references, categories), dim=-1))
        logits = torch.einsum("bd,bkd->bk", query, keys).float() / math.sqrt(64)
        # 纹理相似度决定近邻名单，注意力分数由查询 CT 与近邻 CT 学得。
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

    def update(self, done, detail=""):
        now = monotonic()
        if done == 1 or done == self.total or now - self.last_report >= 5:
            elapsed = now - self.started
            remaining = elapsed * (self.total - done) / done
            print(f"{self.caption} {done}/{self.total}（{done / self.total:.1%}）{detail}，"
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


def write_csv(path, columns, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, content):
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def configure_device():
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        return torch.device("cuda")
    return torch.device("cpu")


def load_training_manifest():
    manifest = SPLIT_DIR / "train.csv"
    summary = read_json(SPLIT_DIR / "split_summary.json")
    audit = read_json(SPLIT_DIR / "leakage_audit.json")
    audit_keys = ("patient_id", "study_uid", "series_uid", "nodule_id",
                  "volume_path", "qc_image_path", "image_sha256")
    if (summary["status"] != "passed" or summary["split_method"] != "simple_random_patient_shuffle"
            or summary["seed"] != 42 or audit["status"] != "passed"
            or any(audit["cross_split_counts"].get(key) != 0 for key in audit_keys)
            or audit["npz_files_verified"] != summary["nodules_total"]):
        raise ValueError("第 3 步随机划分审核不符合 H1 训练输入要求")
    fingerprint = sha256_file(manifest)
    fields, rows = read_csv(manifest)
    required = {"split", "patient_id", "nodule_id", "label", "study_uid", "series_uid",
                "volume_path", "image_sha256", "output_audit"}
    if not required.issubset(fields):
        raise ValueError("train.csv 缺少必需字段")
    roster = read_csv(SPLIT_DIR / "patient_split.csv")[1]
    assignments = {row["patient_id"].strip().upper(): row["split"] for row in roster}
    if len(assignments) != len(roster) or any(row["split"] != "train" for row in rows):
        raise ValueError("患者归属表有重复患者，或训练清单包含其他集合")
    patients = {row["patient_id"].strip().upper() for row in rows}
    labels = Counter(row["label"] for row in rows)
    expected = summary["splits"]["train"]
    nodules = {row["nodule_id"] for row in rows}
    if (not rows or "" in patients or "" in nodules or len(nodules) != len(rows)
            or patients != {patient for patient, split in assignments.items() if split == "train"}
            or any(row["output_audit"] != "passed" for row in rows)
            or len(rows) != expected["nodules"] or len(patients) != expected["patients"]
            or set(labels) != {"0", "1"}
            or labels["0"] != expected["low_suspicion"] or labels["1"] != expected["high_suspicion"]):
        raise ValueError("训练集结节、标签或患者归属与第 3 步审核结果不一致")
    if sha256_file(manifest) != fingerprint:
        raise ValueError("训练清单在读取期间发生变化")
    return rows, fingerprint


def load_ct_dataset(rows):
    images = np.empty((len(rows), 1, *SHAPE_ZYX), dtype=np.float32)
    low, high = HU_WINDOW
    progress = Progress("[1/5] 读取和核对训练 CT VOI", len(rows))
    for i, row in enumerate(rows):
        with np.load(row["volume_path"], allow_pickle=False) as archive:
            for key in ("patient_id", "study_uid", "series_uid", "nodule_id", "label"):
                if str(archive[key].item()) != row[key]:
                    raise ValueError(f"训练 VOI 与清单的 {key} 不符：{row['nodule_id']}")
            ct = archive["image_hu"]
            if (ct.shape != SHAPE_ZYX or ct.dtype != np.float32 or not np.isfinite(ct).all()
                    or str(archive["array_order"].item()) != "zyx"
                    or not np.allclose(archive["spacing_xyz_mm"], (1.0, 1.0, 1.0), rtol=0.0, atol=1e-6)):
                raise ValueError(f"训练 VOI 的数据、维度或体素间距错误：{row['nodule_id']}")
        if hashlib.sha256(np.ascontiguousarray(ct)).hexdigest() != row["image_sha256"]:
            raise ValueError(f"训练 VOI 影像指纹不符：{row['nodule_id']}")
        np.clip(ct, low, high, out=images[i, 0])
        images[i, 0] -= low
        images[i, 0] *= 2.0 / (high - low)
        images[i, 0] -= 1.0
        progress.update(i + 1)
    labels = torch.tensor([int(row["label"]) for row in rows], dtype=torch.float32)
    return TensorDataset(torch.from_numpy(images), labels)


def load_texture_matrix(train_rows, training_hash):
    path = TEXTURE_DIR / "train_features.csv"
    audit = read_json(TEXTURE_DIR / "radiomics_audit.json")
    config = read_json(TEXTURE_DIR / "radiomics_config.json")
    if (audit["status"] != "passed" or audit["mode"] != "full"
            or audit["failed_nodules"] != 0 or audit["split_counts"]["train"] != len(train_rows)
            or path.name not in audit["csv_files_verified"]
            or config["input_csv_sha256"]["train.csv"] != training_hash):
        raise ValueError("第 4 步全量纹理审核、训练集或源清单指纹不一致")
    columns = tuple(config["feature_columns"])
    counts = Counter(name.split("_")[1] for name in columns if name.startswith("original_"))
    if (len(columns) != 56 or len(set(columns)) != 56 or counts != TEXTURE_COUNTS
            or config["feature_counts"] != TEXTURE_COUNTS):
        raise ValueError("预期只使用 24 项 GLCM、16 项 GLRLM、16 项 GLSZM")
    fingerprint = sha256_file(path)
    fields, rows = read_csv(path)
    if tuple(name for name in fields if name.startswith("original_")) != columns:
        raise ValueError("训练特征 CSV 中的纹理列与第 4 步配置不一致")
    by_id = {row["nodule_id"]: row for row in rows}
    if len(by_id) != len(rows) or by_id.keys() != {row["nodule_id"] for row in train_rows}:
        raise ValueError("第 3 步和第 4 步训练结节 ID 不一致或存在重复")
    metadata = ("split", "patient_id", "nodule_id", "study_uid", "series_uid", "label", "qc_flags", "volume_path")
    features = np.empty((len(train_rows), len(columns)), dtype=np.float64)
    for i, record in enumerate(train_rows):
        feature_row = by_id[record["nodule_id"]]
        if any(feature_row[key] != record[key] for key in metadata):
            raise ValueError(f"纹理表与训练清单的元数据不符：{record['nodule_id']}")
        features[i] = [float(feature_row[key]) for key in columns]
        if not np.isfinite(features[i]).all():
            raise ValueError(f"纹理列包含 NaN 或 Inf：{record['nodule_id']}")
    return features, columns, path, fingerprint


def scores(labels, probability, prediction, weights=None):
    precision, recall, f1, _ = precision_recall_fscore_support(
        labels, prediction, labels=[0, 1], sample_weight=weights, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(labels, prediction, sample_weight=weights)),
        "precision_B": float(precision[0]), "precision_M": float(precision[1]),
        "recall_B": float(recall[0]), "recall_M": float(recall[1]),
        "f1_B": float(f1[0]), "f1_M": float(f1[1]), "f1_macro": float(f1.mean()),
        "roc_auc": float(roc_auc_score(labels, probability, sample_weight=weights)),
    }


def bootstrap_intervals(labels, probability, prediction, patient_ids, estimate, step9_probability):
    patients, inverse = np.unique(patient_ids, return_inverse=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    results = []
    auc_differences = []
    progress = Progress("[4/5] 按患者重采样计算 95% 置信区间", BOOTSTRAP_REPLICATES)
    for iteration in range(1, BOOTSTRAP_REPLICATES + 1):
        sampled = rng.integers(0, len(patients), size=len(patients))
        weights = np.bincount(sampled, minlength=len(patients))[inverse]
        # 只有当两个真实类别均被抽到时，才计算这一轮的 ROC-AUC。
        if weights[labels == 0].sum() and weights[labels == 1].sum():
            metrics = scores(labels, probability, prediction, weights)
            results.append([metrics[key] for key in estimate])
            reference_auc = roc_auc_score(labels, step9_probability, sample_weight=weights)
            auc_differences.append(metrics["roc_auc"] - reference_auc)
        progress.update(iteration)
    if len(results) < math.ceil(0.95 * BOOTSTRAP_REPLICATES):
        raise ValueError("含两类标签的患者重采样次数不足，无法稳定输出预设置信区间")
    lower, upper = np.quantile(np.asarray(results), [0.025, 0.975], axis=0)
    metrics = [
        {"metric": name, "estimate": point, "ci95_low": float(lo), "ci95_high": float(hi)}
        for (name, point), lo, hi in zip(estimate.items(), lower, upper)
    ]
    step9_auc = float(roc_auc_score(labels, step9_probability))
    delta_low, delta_high = np.quantile(auc_differences, [0.025, 0.975])
    comparison = {
        "direction": "step11_minus_step9",
        "step9_oof_auc": step9_auc,
        "step11_oof_auc": estimate["roc_auc"],
        "auc_difference": estimate["roc_auc"] - step9_auc,
        "ci95_low": float(delta_low),
        "ci95_high": float(delta_high),
    }
    return metrics, len(results), comparison


def make_patient_folds(rows):
    patients = [row["patient_id"].strip().upper() for row in rows]
    ordered = sorted(set(patients))
    if len(ordered) < FOLDS:
        raise ValueError(f"患者数不足以分成 {FOLDS} 折")
    random.Random(SEED).shuffle(ordered)
    assignment = {
        str(patient): fold
        for fold, group in enumerate(np.array_split(ordered, FOLDS), start=1)
        for patient in group
    }
    counts = Counter(patients)
    patient_rows = [
        {"patient_id": patient, "heldout_fold": assignment[patient], "nodules": counts[patient]}
        for patient in sorted(assignment)
    ]
    nodule_folds = np.asarray([assignment[patient] for patient in patients], dtype=np.int64)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    for fold in range(1, FOLDS + 1):
        fit = nodule_folds != fold
        heldout = ~fit
        fit_patients = {patients[index] for index in np.flatnonzero(fit)}
        heldout_patients = {patients[index] for index in np.flatnonzero(heldout)}
        if fit_patients & heldout_patients or set(labels[fit]) != {0, 1} or set(labels[heldout]) != {0, 1}:
            raise ValueError(f"第 {fold} 折患者隔离或两类标签完整性检查失败")
    return patients, patient_rows, labels, nodule_folds


def fit_texture_transform(features, fit, columns):
    training = features[fit]
    selector = VarianceThreshold(threshold=0.0).fit(training)
    kept = selector.get_support(indices=True)
    scaler = StandardScaler().fit(training[:, kept])
    return {
        "input_feature_columns": list(columns), "kept_indices": kept.tolist(),
        "mean": scaler.mean_.tolist(), "scale": scaler.scale_.tolist(),
        "fit_nodules": int(scaler.n_samples_seen_),
    }


def apply_texture_transform(features, preprocessing):
    selected = features[:, preprocessing["kept_indices"]]
    scaled = ((selected - preprocessing["mean"]) / preprocessing["scale"]).astype(np.float32)
    if not np.isfinite(scaled).all():
        raise ValueError("标准化后的纹理特征包含非有限值")
    return torch.from_numpy(scaled)


def read_step9_reference(train_rows, patient_rows, training_hash, texture_hash, config):
    report = read_json(STEP9_RUN_DIR / "cv_summary.json")
    previous = report["config"]
    matched_settings = (
        "folds", "seed", "epochs_per_fold", "batch_size", "retrieval_mode", "top_k", "temperature",
        "retrieval_key", "bank_encoder", "query_encoder", "bank_labels", "inference_input",
        "one_nodule_per_neighbor_patient", "optimizer", "learning_rate", "weight_decay", "loss",
        "threshold_M", "hu_window", "shape_zyx", "amp_cuda",
    )
    differing = [name for name in matched_settings if previous.get(name) != config[name]]
    if differing:
        raise ValueError(f"本次消融和第 9 步的共同配置不一致：{', '.join(differing)}")
    if (report["output_audit"] != "passed" or report["run_state"] != "finished"
            or report["source_split"] != "train"
            or previous["architecture"] != "ct_resnet18_tgra_residual_cross_attention"
            or previous["attention"] != "residual_with_similarity_bias"
            or report["input"]["train_csv_sha256"] != training_hash
            or report["input"]["texture_csv_sha256"] != texture_hash):
        raise ValueError("第 9 步未通过审核，或其模型和源输入与本次消融不匹配")
    fields, recorded = read_csv(STEP9_RUN_DIR / "patient_folds.csv")
    if fields != PATIENT_COLUMNS or recorded != [
            {name: str(row[name]) for name in PATIENT_COLUMNS} for row in patient_rows]:
        raise ValueError("本次分折与第 9 步患者分折不一致")
    fields, predictions = read_csv(STEP9_RUN_DIR / "oof_predictions.csv")
    lookup = {row["nodule_id"]: row for row in predictions}
    if (fields != PREDICTION_COLUMNS or len(lookup) != len(predictions)
            or lookup.keys() != {row["nodule_id"] for row in train_rows}):
        raise ValueError("第 9 步折外预测包含重复或缺失结节")
    fold_by_patient = {row["patient_id"]: row["heldout_fold"] for row in patient_rows}
    for row in train_rows:
        prior = lookup[row["nodule_id"]]
        patient = row["patient_id"].strip().upper()
        if (prior["label"] != row["label"] or prior["patient_id"] != row["patient_id"]
                or int(prior["heldout_fold"]) != fold_by_patient[patient]):
            raise ValueError(f"第 9 步折外记录不匹配：{row['nodule_id']}")
    probabilities = np.asarray([
        [float(lookup[row["nodule_id"]][name]) for row in train_rows]
        for name in ("probability_M", "step8_probability_M", "retrieval_vote_probability_M")
    ])
    model_probabilities, votes = probabilities[:2], probabilities[2]
    # 第 9 步用 float32 累加相似度权重，全票同类时允许末位舍入误差。
    if (not np.isfinite(probabilities).all()
            or np.any((model_probabilities < 0) | (model_probabilities > 1))
            or np.any((votes < -1e-6) | (votes > 1 + 1e-6))):
        raise ValueError("第 9 步折外概率包含无效值")
    fields, links = read_csv(STEP9_RUN_DIR / "retrieval_neighbors.csv")
    links_by_fold = {fold: [] for fold in range(1, FOLDS + 1)}
    if fields != NEIGHBOR_COLUMNS or len(links) != len(train_rows) * TOP_K:
        raise ValueError("第 9 步近邻清单的字段或记录数不一致")
    for link in links:
        links_by_fold[int(link["heldout_fold"])].append(link)
    return report, probabilities, links_by_fold


def normalized_rows(matrix):
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.maximum(norms, 1e-12)).astype(np.float32)


def select_neighbors(keys, patients, bank_indices):
    bank_patients = patients[bank_indices]
    similarities = np.clip(keys @ keys[bank_indices].T, -1.0, 1.0)
    if not np.isfinite(similarities).all():
        raise ValueError("检索相似度包含非有限值")
    order = np.argsort(-similarities, axis=1, kind="stable")
    neighbors = np.empty((len(patients), TOP_K), dtype=np.int64)
    for row, query_patient in enumerate(patients):
        used_patients = {query_patient}
        chosen = []
        for bank_index in order[row]:
            neighbor_patient = bank_patients[bank_index]
            if neighbor_patient in used_patients:
                continue
            used_patients.add(neighbor_patient)
            chosen.append(bank_index)
            if len(chosen) == TOP_K:
                break
        if len(chosen) != TOP_K:
            raise ValueError(f"患者 {query_patient} 的合格检索病例不足 {TOP_K} 个")
        neighbors[row] = chosen
    chosen_indices = bank_indices[neighbors]
    if np.any(chosen_indices == np.arange(len(patients))[:, None]):
        raise ValueError("检索出现查询结节自身")
    if np.any(patients[chosen_indices] == patients[:, None]):
        raise ValueError("检索出现同一患者的结节")
    if any(len(set(patient_ids)) != TOP_K for patient_ids in patients[chosen_indices]):
        raise ValueError("同一次检索出现重复患者")
    return neighbors, np.take_along_axis(similarities, neighbors, axis=1).astype(np.float32)


def materials_dataset(ct_dataset, bank_embeddings, bank_labels, neighbors):
    ct, targets = ct_dataset.tensors
    return TensorDataset(
        ct, torch.from_numpy(bank_embeddings[neighbors]), torch.from_numpy(bank_labels[neighbors]),
        targets,
    )


def fit_model(model, loader, device, use_amp, history_path, fold):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    progress = Progress(f"[3/5] 第 {fold}/{FOLDS} 折训练 TGRA", EPOCHS * len(loader))
    with history_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for epoch in range(1, EPOCHS + 1):
            started = monotonic()
            model.train()
            running, count = 0.0, 0
            for batch, tensors in enumerate(loader, start=1):
                images, bank_images, bank_labels, targets = (
                    tensor.to(device, non_blocking=use_amp) for tensor in tensors
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits, _ = model(images, bank_images, bank_labels)
                    loss = criterion(logits, targets)
                value = loss.item()
                if not math.isfinite(value):
                    raise ValueError(f"第 {fold} 折第 {epoch} 轮损失为非有限值")
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                count += targets.numel()
                running += value * targets.numel()
                progress.update((epoch - 1) * len(loader) + batch,
                                f" | epoch {epoch}/{EPOCHS} | loss {running / count:.4f}")
            if count != len(loader.dataset):
                raise ValueError(f"第 {fold} 折第 {epoch} 轮未覆盖所有训练结节")
            mean_loss = running / count
            seconds = monotonic() - started
            writer.writerow(dict(epoch=epoch, train_loss=mean_loss, samples=count, seconds=round(seconds, 2)))
            stream.flush()
            print(f"第 {fold}/{FOLDS} 折 | 第 {epoch}/{EPOCHS} 轮 | loss {mean_loss:.6f} | {duration(seconds)}", flush=True)


@torch.inference_mode()
def predict_tgra(model, loader, device):
    model.eval()
    labels, probabilities, weights = [], [], []
    for tensors in loader:
        images, references, reference_labels, targets = (tensor.to(device) for tensor in tensors)
        logits, attention = model(images, references, reference_labels)
        labels.extend(targets.int().cpu().tolist())
        probabilities.append(torch.sigmoid(logits.float()).cpu().numpy())
        weights.append(attention.float().cpu().numpy())
    probability = np.concatenate(probabilities)
    attention = np.concatenate(weights)
    if (not np.isfinite(probability).all() or not np.isfinite(attention).all()
            or np.any((probability < 0) | (probability > 1))
            or not np.allclose(attention.sum(axis=1), 1, atol=1e-6, rtol=0)):
        raise ValueError("折外概率或检索注意力无效")
    return np.asarray(labels, dtype=np.int64), probability, attention


def write_bank(path, rows, patients, labels, indices, bank, bank_keys):
    state = {
        "nodule_id": np.asarray([rows[index]["nodule_id"] for index in indices]),
        "patient_id": patients[indices], "label": labels[indices],
        "ct_embedding": bank, "retrieval_key": bank_keys,
    }
    np.savez_compressed(path, **state)
    with np.load(path, allow_pickle=False) as stored:
        if set(stored.files) != state.keys() or any(not np.array_equal(stored[key], data) for key, data in state.items()):
            raise ValueError(f"病例库回读审核失败：{path}")


def neighbor_rows(rows, patient_ids, labels, fold, heldout_indices, bank_indices, neighbors, similarities):
    result = []
    logits = similarities[heldout_indices] / TEMPERATURE
    prior = np.exp(logits - logits.max(axis=1, keepdims=True))
    prior /= prior.sum(axis=1, keepdims=True)
    neighbor_indices = bank_indices[neighbors[heldout_indices]]
    votes = np.sum(prior * labels[neighbor_indices], axis=1)
    for i, query_index in enumerate(heldout_indices):
        for j, neighbor_index in enumerate(neighbor_indices[i]):
            result.append({
                "heldout_fold": fold, "query_patient_id": patient_ids[query_index],
                "query_nodule_id": rows[query_index]["nodule_id"], "rank": j + 1,
                "neighbor_patient_id": patient_ids[neighbor_index], "neighbor_nodule_id": rows[neighbor_index]["nodule_id"],
                "neighbor_label": int(labels[neighbor_index]),
                "key_cosine_similarity": float(similarities[query_index, j]),
                "similarity_weight": float(prior[i, j]),
            })
    return result, votes


def load_fixed_retrieval(rows, texture, columns, patients, labels, folds, recorded_links, recorded_votes):
    patient_ids = np.asarray(patients)
    nodule_ids = np.asarray([row["nodule_id"] for row in rows])
    rank_fields = NEIGHBOR_COLUMNS[:7]
    score_fields = ("key_cosine_similarity", "similarity_weight")
    plans = {}
    progress = Progress("[2/5] 复用第 9 步病例库并核对近邻顺序", FOLDS)
    for fold in range(1, FOLDS + 1):
        fit_mask = folds != fold
        fit_indices, heldout_indices = np.flatnonzero(fit_mask), np.flatnonzero(~fit_mask)
        bank_path = STEP9_RUN_DIR / f"fold_{fold:02d}" / "retrieval_bank.npz"
        with np.load(bank_path, allow_pickle=False) as stored:
            if (not np.array_equal(stored["nodule_id"], nodule_ids[fit_indices])
                    or not np.array_equal(stored["patient_id"], patient_ids[fit_indices])
                    or not np.array_equal(stored["label"], labels[fit_indices])):
                raise ValueError(f"第 {fold} 折病例库的结节、顺序或标签与训练折不一致")
            bank = stored["ct_embedding"]
            bank_keys = stored["retrieval_key"]
        if bank.shape != (len(fit_indices), 512) or bank.dtype != np.float32 or not np.isfinite(bank).all():
            raise ValueError(f"第 {fold} 折保存的 CT 表征无效")

        # 训练时的近邻来自同一病例库，按第 9 步的标准化和排序规则复现。
        preprocessing = fit_texture_transform(texture, fit_mask, columns)
        keys = normalized_rows(apply_texture_transform(texture, preprocessing).numpy())
        if bank_keys.shape != keys[fit_indices].shape or not np.allclose(
                keys[fit_indices], bank_keys, rtol=0.0, atol=1e-7):
            raise ValueError(f"第 {fold} 折训练纹理检索向量与第 9 步不一致")
        keys[fit_indices] = bank_keys
        neighbors, similarities = select_neighbors(keys, patient_ids, fit_indices)
        links, local_votes = neighbor_rows(
            rows, patient_ids, labels, fold, heldout_indices, fit_indices, neighbors, similarities,
        )
        original = recorded_links[fold]
        if len(links) != len(original):
            raise ValueError(f"第 {fold} 折近邻记录数与第 9 步不一致")
        for link, previous in zip(links, original):
            if (any(str(link[field]) != previous[field] for field in rank_fields)
                    or not np.allclose([link[field] for field in score_fields],
                                       [float(previous[field]) for field in score_fields], rtol=0.0, atol=1e-6)):
                raise ValueError(f"第 {fold} 折结节 {link['query_nodule_id']} 的第 {link['rank']} 个近邻与第 9 步不一致")
        if not np.allclose(local_votes, recorded_votes[heldout_indices], rtol=0.0, atol=1e-6):
            raise ValueError(f"第 {fold} 折近邻加权投票与第 9 步不一致")
        plans[fold] = {
            "bank_path": str(bank_path), "bank": bank, "bank_keys": bank_keys,
            "preprocessing": preprocessing, "neighbors": neighbors, "links": links,
            "votes": local_votes,
        }
        progress.update(fold, f" | 核对 {len(links)} 条折外近邻")
    return plans


def run_folds(rows, ct_dataset, patients, labels, folds, fixed_retrieval, reference_checkpoints,
              device, use_amp, config, output):
    patient_ids = np.asarray(patients)
    probability = np.full(len(rows), np.nan)
    votes = np.full(len(rows), np.nan)
    fold_results, neighbor_records, audits = [], [], []
    started = monotonic()
    for fold in range(1, FOLDS + 1):
        holdout = folds == fold
        fit_mask = ~holdout
        fit_indices = np.flatnonzero(fit_mask)
        heldout_indices = np.flatnonzero(holdout)
        fit_patients = set(patient_ids[fit_mask])
        heldout_patients = set(patient_ids[holdout])
        if fit_patients & heldout_patients:
            raise ValueError(f"第 {fold} 折患者发生重叠")
        print(f"[3/5] 第 {fold}/{FOLDS} 折 | 库 {len(fit_patients)} 位患者、{len(fit_indices)} 个结节 | "
              f"留出 {len(heldout_patients)} 位患者、{len(heldout_indices)} 个结节", flush=True)
        plan = fixed_retrieval[fold]
        bank = plan["bank"]
        bank_labels = labels[fit_indices]
        dataset = materials_dataset(ct_dataset, bank, bank_labels, plan["neighbors"])
        fold_path = output / f"fold_{fold:02d}"
        fold_path.mkdir()
        write_bank(fold_path / "retrieval_bank.npz", rows, patient_ids, labels, fit_indices, bank, plan["bank_keys"])
        configure_device()
        model = TGRA().to(device)
        training_loader = DataLoader(Subset(dataset, fit_indices.tolist()), batch_size=BATCH_SIZE, shuffle=True,
                                     generator=torch.Generator().manual_seed(SEED), num_workers=0, pin_memory=device.type == "cuda")
        heldout_loader = DataLoader(Subset(dataset, heldout_indices.tolist()), batch_size=BATCH_SIZE, shuffle=False,
                                    num_workers=0, pin_memory=device.type == "cuda")
        fit_model(model, training_loader, device, use_amp, fold_path / "train_history.csv", fold)
        checkpoint_path = fold_path / "tgra_last.pt"
        torch.save({
            "architecture": ARCHITECTURE, "epoch": EPOCHS, "fold": fold, "config": config,
            "reference_checkpoint": reference_checkpoints[fold], "texture_preprocessing": plan["preprocessing"],
            "step9_bank": plan["bank_path"],
            "model_state_dict": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        }, checkpoint_path)
        observed, predicted, attention = predict_tgra(model, heldout_loader, device)
        del model
        if not np.array_equal(observed, labels[holdout]) or np.isfinite(probability[holdout]).any():
            raise ValueError(f"第 {fold} 折标签或唯一折外覆盖检查失败")
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if saved["architecture"] != ARCHITECTURE or saved["epoch"] != EPOCHS or saved["fold"] != fold:
            raise ValueError(f"第 {fold} 折保存模型元数据异常")
        replay_model = TGRA().to(device)
        replay_model.load_state_dict(saved["model_state_dict"], strict=True)
        _, replayed, replay_attention = predict_tgra(replay_model, heldout_loader, device)
        del replay_model
        if (not np.allclose(predicted, replayed, atol=1e-6, rtol=1e-6)
                or not np.allclose(attention, replay_attention, atol=1e-6, rtol=1e-6)):
            raise ValueError(f"第 {fold} 折重载权重后预测或注意力不一致")
        neighbor_records.extend(
            {**link, "attention_weight": float(weight)}
            for link, weight in zip(plan["links"], attention.ravel())
        )
        probability[holdout] = predicted
        votes[holdout] = plan["votes"]
        points = scores(observed, predicted, (predicted >= THRESHOLD_M).astype(np.int64))
        low, high = np.bincount(observed, minlength=2)
        fold_results.append({
            "fold": fold, "training_patients": len(fit_patients), "training_nodules": len(fit_indices),
            "heldout_patients": len(heldout_patients), "heldout_nodules": len(heldout_indices),
            "heldout_B": int(low), "heldout_M": int(high), **points,
        })
        audits.append({
            "fold": fold, "train_queries_checked": len(fit_indices), "heldout_queries_checked": len(heldout_indices),
            "neighbor_links_checked": len(rows) * TOP_K, "same_patient_links": 0, "heldout_cases_in_bank": 0,
            "checkpoint_replay_max_absolute_difference": float(np.max(np.abs(predicted - replayed))),
            "reference_checkpoint": reference_checkpoints[fold],
            "step9_bank": plan["bank_path"], "step9_heldout_links_matched": len(plan["links"]),
        })
        left = (monotonic() - started) * (FOLDS - fold) / fold
        print(f"第 {fold}/{FOLDS} 折完成 | AUC {points['roc_auc']:.4f} | 预计剩余折用时 {duration(left)}", flush=True)
    if not np.isfinite(probability).all() or not np.isfinite(votes).all():
        raise ValueError("存在缺失的折外预测或检索投票")
    return probability, votes, fold_results, neighbor_records, audits


def save_roc(path, labels, probability, nodule_folds, auc, fold_results):
    fig, axis = plt.subplots(figsize=(7.4, 6.4), layout="constrained")
    fpr, tpr, _ = roc_curve(labels, probability, pos_label=1)
    pooled_label = f"Pooled OOF {auc['estimate']:.3f} (95% CI {auc['ci95_low']:.3f}–{auc['ci95_high']:.3f})"
    axis.plot(fpr, tpr, linewidth=2.4, color="#163962", label=pooled_label, zorder=4)
    colors = plt.get_cmap("tab10").colors
    for result in fold_results:
        fold = result["fold"]
        mask = nodule_folds == fold
        fpr, tpr, _ = roc_curve(labels[mask], probability[mask], pos_label=1)
        axis.plot(fpr, tpr, linewidth=1.15, color=colors[(fold - 1) % len(colors)], alpha=0.85,
                  label=f"Fold {fold} AUC {result['roc_auc']:.3f}", zorder=2)
    axis.plot((0, 1), (0, 1), "--", color="#777777", linewidth=1, label="Chance")
    axis.set(xlim=(0, 1), ylim=(0, 1.015), xlabel="False positive rate", ylabel="True positive rate",
             title=f"TGRA (no similarity bias) | {FOLDS}-fold ROC")
    axis.set_aspect("equal", adjustable="box")
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="lower right", frameon=False, fontsize=8)
    fig.savefig(path, dpi=300, facecolor="white")
    plt.close(fig)


def save_confusion_matrix(stem, labels, prediction, title):
    matrix = confusion_matrix(labels, prediction, labels=[0, 1])
    columns = ("true_label", "predicted_B", "predicted_M")
    counts = [
        {"true_label": name, "predicted_B": str(row[0]), "predicted_M": str(row[1])}
        for name, row in zip(("B", "M"), matrix)
    ]
    csv_path = stem.with_suffix(".csv")
    write_csv(csv_path, columns, counts)
    header, readback = read_csv(csv_path)
    if header != columns or readback != counts or matrix.sum() != len(labels):
        raise ValueError(f"{csv_path.name} 混淆矩阵回读核对失败")

    fig, axis = plt.subplots(figsize=(4.8, 4.4), layout="constrained")
    maximum = max(1, int(matrix.max()))
    axis.imshow(matrix, cmap="Blues", vmin=0, vmax=maximum, interpolation="nearest")
    axis.set_xticks((0, 1), ("B (0)", "M (1)"))
    axis.set_yticks((0, 1), ("B (0)", "M (1)"))
    axis.set(xlabel="Predicted label", ylabel="True label", title=f"{title} (n = {len(labels)})")
    for (row, column), count in np.ndenumerate(matrix):
        color = "white" if count > 0.55 * maximum else "#18263b"
        axis.text(column, row, str(count), ha="center", va="center", color=color, fontsize=18)
    png_path = stem.with_suffix(".png")
    fig.savefig(png_path, dpi=300, facecolor="white")
    plt.close(fig)
    with png_path.open("rb") as stream:
        if stream.read(8) != bytes.fromhex("89504e470d0a1a0a"):
            raise ValueError(f"{png_path.name} 未正确保存为 PNG")


def save_cv_confusion_matrices(output, labels, prediction, nodule_folds):
    save_confusion_matrix(output / "oof_confusion_matrix", labels, prediction, "Pooled OOF confusion matrix")
    for fold in range(1, FOLDS + 1):
        keep = nodule_folds == fold
        stem = output / f"fold_{fold:02d}" / "confusion_matrix"
        save_confusion_matrix(stem, labels[keep], prediction[keep], f"Fold {fold:02d} confusion matrix")
    print(f"已保存 {FOLDS} 折和汇总折外混淆矩阵，每个矩阵包括 CSV 和 PNG。", flush=True)


def verify_reports(output, tables, fold_results, rows, folds):
    for name, fields, contents in tables:
        header, actual = read_csv(output / name)
        expected = [{name: str(record[name]) for name in fields} for record in contents]
        if header != fields or actual != expected:
            raise ValueError(f"{name} 回读结果不一致")
    by_id = {row["nodule_id"]: (row, int(fold)) for row, fold in zip(rows, folds)}
    _, links = read_csv(output / "retrieval_neighbors.csv")
    counted = Counter()
    for link in links:
        query, fold = by_id[link["query_nodule_id"]]
        retrieved, retrieval_fold = by_id[link["neighbor_nodule_id"]]
        if (fold != int(link["heldout_fold"]) or fold == retrieval_fold
                or query["patient_id"].strip().upper() == retrieved["patient_id"].strip().upper()
                or retrieved["label"] != link["neighbor_label"]):
            raise ValueError("折外检索审计表发现非训练来源或同患者病例")
        counted[link["query_nodule_id"]] += 1
    if counted != Counter({nodule: TOP_K for nodule in by_id}):
        raise ValueError("逐结节检索病例的数量不完整")
    for result in fold_results:
        directory = output / f"fold_{result['fold']:02d}"
        fields, history = read_csv(directory / "train_history.csv")
        if (fields != HISTORY_COLUMNS or len(history) != EPOCHS
                or any(int(row["epoch"]) != i or int(row["samples"]) != result["training_nodules"]
                       or not math.isfinite(float(row["train_loss"])) for i, row in enumerate(history, start=1))):
            raise ValueError(f"第 {result['fold']} 折训练历史回读不一致")
    with (output / "oof_roc.png").open("rb") as stream:
        if stream.read(8) != bytes.fromhex("89504e470d0a1a0a"):
            raise ValueError("ROC 图未正确保存为 PNG")


def main():
    if not math.isfinite(TEMPERATURE) or TEMPERATURE <= 0 or TOP_K < 1:
        raise SystemExit("检索温度必须是有限正数，TOP_K 必须为正。")
    if EPOCHS < 1 or BATCH_SIZE < 1 or BOOTSTRAP_REPLICATES < 100:
        raise SystemExit("训练轮数、批大小必须为正，并至少重采样 100 次。")
    start = monotonic()
    output = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    output.mkdir(parents=True, exist_ok=False)
    summary_path = output / "cv_summary.json"
    summary = {"run_state": "in_progress", "source_split": "train", "scope": "patient_grouped_out_of_fold"}
    write_json(summary_path, summary)
    try:
        device = configure_device()
        use_amp = device.type == "cuda" and AMP_CUDA
        device_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU"
        config = {
            "architecture": ARCHITECTURE, "folds": FOLDS, "seed": SEED, "epochs_per_fold": EPOCHS,
            "batch_size": BATCH_SIZE, "retrieval_mode": "texture", "top_k": TOP_K, "temperature": TEMPERATURE,
            "retrieval_key": "fold_standardized_3d_radiomics", "temperature_used_for": "retrieval_vote_only",
            "bank_encoder": "frozen_step8_same_fold", "query_encoder": "new_trainable_ct_resnet18",
            "bank_labels": "training_only_B_M_one_hot", "attention": "residual_without_similarity_bias",
            "inference_input": "ct_and_mask_derived_radiomics",
            "one_nodule_per_neighbor_patient": True,
            "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "loss": "BCEWithLogitsLoss", "threshold_M": THRESHOLD_M, "hu_window": list(HU_WINDOW),
            "shape_zyx": list(SHAPE_ZYX), "device": device_name, "amp_cuda": use_amp,
            "versions": {"torch": str(torch.__version__), "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        }
        summary["config"] = config
        print(f"结果目录 {output}", flush=True)
        print(f"设备 {device_name} | {FOLDS} 折、每折 {EPOCHS} 轮 | 固定纹理近邻 K={TOP_K} | 注意力相似度偏置已关闭",
              flush=True)
        print("[1/5] 核对训练清单、纹理和 CT", flush=True)
        rows, training_hash = load_training_manifest()
        texture, columns, texture_file, texture_hash = load_texture_matrix(rows, training_hash)
        ct_dataset = load_ct_dataset(rows)
        patients, patient_rows, labels, folds = make_patient_folds(rows)
        print("[2/5] 核对第 9 步患者分折、配置和折外清单", flush=True)
        step9_report, previous_probabilities, recorded_links = read_step9_reference(
            rows, patient_rows, training_hash, texture_hash, config,
        )
        step9_prob, reference_prob, step9_votes = previous_probabilities
        reference_checkpoints = {
            entry["fold"]: entry["reference_checkpoint"] for entry in step9_report["retrieval_audits"]
        }
        fixed_retrieval = load_fixed_retrieval(
            rows, texture, columns, patients, labels, folds, recorded_links, step9_votes,
        )
        print(f"[2/5] 第 9 步的 {len(rows) * TOP_K} 条折外近邻及顺序全部吻合，"
              f"参考运行用时 {duration(step9_report['elapsed_seconds'])}", flush=True)
        summary["input"] = {
            "training_patients": len(patient_rows), "training_nodules": len(rows),
            "train_csv": str(SPLIT_DIR / "train.csv"), "train_csv_sha256": training_hash,
            "texture_csv": str(texture_file), "texture_csv_sha256": texture_hash,
            "guided_reference": step9_report["input"]["guided_reference"], "texture_columns": list(columns),
            "step9_reference": str(STEP9_RUN_DIR),
        }
        write_csv(output / "patient_folds.csv", PATIENT_COLUMNS, patient_rows)
        write_json(summary_path, summary)
        probability, votes, fold_results, neighbors, audits = run_folds(
            rows, ct_dataset, patients, labels, folds, fixed_retrieval, reference_checkpoints,
            device, use_amp, config, output,
        )
        predictions = (probability >= THRESHOLD_M).astype(np.int64)
        pooled = scores(labels, probability, predictions)
        metrics, valid_bootstrap, comparison = bootstrap_intervals(
            labels, probability, predictions, patients, pooled, step9_prob,
        )
        for record in metrics:
            values = [fold[record["metric"]] for fold in fold_results]
            record.update(fold_mean=float(np.mean(values)), fold_sd=float(np.std(values, ddof=1)))
        oof = [
            {"patient_id": row["patient_id"], "nodule_id": row["nodule_id"], "label": int(label),
             "heldout_fold": int(fold), "probability_M": float(p), "predicted_label": int(pred),
             "step8_probability_M": float(base), "retrieval_vote_probability_M": float(vote)}
            for row, label, fold, p, pred, base, vote in zip(rows, labels, folds, probability, predictions, reference_prob, votes)
        ]
        print("[5/5] 写出逐折与折外指标、ROC、混淆矩阵及检索证据并回读", flush=True)
        tables = (
            ("oof_predictions.csv", PREDICTION_COLUMNS, oof),
            ("oof_metrics.csv", METRIC_COLUMNS, metrics),
            ("fold_metrics.csv", tuple(fold_results[0]), fold_results),
            ("patient_folds.csv", PATIENT_COLUMNS, patient_rows),
            ("retrieval_neighbors.csv", NEIGHBOR_COLUMNS, neighbors),
        )
        for name, fields, contents in tables:
            write_csv(output / name, fields, contents)
        save_roc(output / "oof_roc.png", labels, probability, folds,
                 next(record for record in metrics if record["metric"] == "roc_auc"), fold_results)
        save_cv_confusion_matrices(output, labels, predictions, folds)
        verify_reports(output, tables, fold_results, rows, folds)
        if sha256_file(SPLIT_DIR / "train.csv") != training_hash or sha256_file(texture_file) != texture_hash:
            raise ValueError("源训练清单或纹理表在运行中发生变化")
        summary.update(
            run_state="finished", output_audit="passed", oof_prediction_rows_verified=len(oof),
            retrieved_heldout_links_verified=len(neighbors), retrieval_audits=audits,
            oof_metrics=metrics, fold_metrics=fold_results, paired_auc_vs_step9=comparison,
            step9_heldout_links_matched=sum(entry["step9_heldout_links_matched"] for entry in audits),
            step8_reference_oof_auc=float(roc_auc_score(labels, reference_prob)),
            retrieval_vote_only_oof_auc=float(roc_auc_score(labels, votes)),
            oof_confusion_matrix_labels_B_M=confusion_matrix(labels, predictions, labels=[0, 1]).tolist(),
            confidence_intervals={
                "confidence_level": 0.95, "method": "patient_cluster_bootstrap_percentile",
                "scope": "fixed_pooled_out_of_fold_predictions", "seed": BOOTSTRAP_SEED,
                "requested_replicates": BOOTSTRAP_REPLICATES, "valid_replicates": valid_bootstrap,
            },
        )
    except Exception as exc:
        summary.update(run_state="failed", output_audit="failed", detail=f"{type(exc).__name__}: {exc}",
                       elapsed_seconds=round(monotonic() - start, 2))
        write_json(summary_path, summary)
        raise
    summary["elapsed_seconds"] = round(monotonic() - start, 2)
    write_json(summary_path, summary)
    for row in metrics:
        print(f"{row['metric']:<12} OOF {row['estimate']:.4f} "
              f"95% CI [{row['ci95_low']:.4f}, {row['ci95_high']:.4f}] "
              f"逐折均值 ± SD {row['fold_mean']:.4f} ± {row['fold_sd']:.4f}", flush=True)
    print(f"AUC 差值（第 11 步减第 9 步） {comparison['auc_difference']:+.4f} "
          f"配对 95% CI [{comparison['ci95_low']:+.4f}, {comparison['ci95_high']:+.4f}]", flush=True)
    print(f"TGRA {FOLDS} 折审核通过，{len(oof)} 条折外预测，{len(neighbors)} 条检索记录。"
          f"总用时 {duration(summary['elapsed_seconds'])}。", flush=True)
    print(f"输出目录 {output}", flush=True)


if __name__ == "__main__":
    main()
