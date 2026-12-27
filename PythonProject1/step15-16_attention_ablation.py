"""Step15-16：训练集患者级五折交叉验证，同一纹理 Top-5 下的检索与注意力消融。
在 Step11 的 PyTorch 环境中直接运行。一个文件包含四组训练、折外预估、逐例分析和回读审核。
不更新 Step9/11/15 的任何历史文件。固定末轮，不以留出折选 epoch。
第一项预设对比 attention - similarity，第二项 attention - uniform，其余为探索。
轮廓敏感性只替换查询的检索键，CT、候选库、模型、训练折预处理保持不变。
分数标签为影像可疑度。B/M 是历史清单中的 0/1。置信区间条件于当前训练结果。
"""
import sys
import os
import gc
import shutil
import platform
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import traceback
from itertools import combinations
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
STEP9_RUN_DIR = ROOT / "step9_tgra" / "cv5" / "texture" / "20261222_202507_271300"  # 与 Step11 对应的纹理库，脚本核对历史版本
OUTPUT_ROOT = ROOT / "step15" / "16_attention_ablation"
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

READER_DIR = None  # 同时存在多次审核通过的 Step15-15 时指定完整时间戳目录
MODES = ("ct_only", "uniform", "similarity", "attention")
# 预先规定：医生轮廓间五票平均绝对差至少一票为“高波动”，仅作探索性分层。
VOTE_LIMIT = 1.0 / TOP_K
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



    def aggregate(self, vector, reference_embeddings, reference_labels, similarities, mode):
        if mode == "ct_only":
            return self.classifier(vector).squeeze(1), torch.zeros_like(similarities)
        references = self.reference_norm(reference_embeddings)
        categories = F.one_hot(reference_labels.long(), num_classes=2).to(references.dtype)
        values = self.value_projection(torch.cat((references, categories), dim=-1))
        if mode == "uniform":
            attention = torch.full_like(similarities, 1.0 / TOP_K)
        elif mode == "similarity":
            attention = torch.softmax(similarities.float() / TEMPERATURE, dim=1)
        elif mode == "attention":
            query = self.query_projection(self.query_norm(vector))
            keys = self.key_projection(references)
            logits = torch.einsum("bd,bkd->bk", query, keys).float() / math.sqrt(64)
            attention = torch.softmax(logits, dim=1)
        else:
            raise ValueError(mode)
        context = torch.sum(attention.unsqueeze(-1) * values, dim=1)
        augmented = vector + self.context_projection(context)
        return self.classifier(augmented).squeeze(1), attention

    def forward(self, image, reference_embeddings, reference_labels, similarities):
        return self.aggregate(self.encode(image), reference_embeddings, reference_labels, similarities, self.mode)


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



def fit_model(model, loader, device, use_amp, history_path, fold):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    criterion = nn.BCEWithLogitsLoss()
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    progress = Progress(f"[3/5] 第 {fold}/{FOLDS} 折训练 {model.mode}", EPOCHS * len(loader))
    with history_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for epoch in range(1, EPOCHS + 1):
            started = monotonic()
            model.train()
            running, count = 0.0, 0
            for batch, tensors in enumerate(loader, start=1):
                images, bank_images, bank_labels, similarity, targets = (
                    tensor.to(device, non_blocking=use_amp) for tensor in tensors
                )
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                    logits, _ = model(images, bank_images, bank_labels, similarity)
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
            "votes": local_votes, "sim": similarities,
        }
        progress.update(fold, f" | 核对 {len(links)} 条折外近邻")
    return plans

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
             title=f"Step15-16 | {FOLDS}-fold ROC")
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




import pandas as pd


def require(condition, message):
    if not condition:
        raise ValueError(message)


def table(out, name, obj):
    df = obj if isinstance(obj, pd.DataFrame) else pd.DataFrame(obj)
    path = out / (name + ".csv")
    df.to_csv(path, encoding="utf-8-sig", index=False, float_format="%.17g")
    saved = pd.read_csv(path, encoding="utf-8-sig", float_precision="round_trip")
    require(saved.shape == df.shape and list(saved) == list(df), f"{name} 回读形状错误")
    for col in df.columns:
        if pd.api.types.is_numeric_dtype(df[col]):
            require(np.allclose(saved[col].to_numpy(float), df[col].to_numpy(float),
                                atol=1e-10, rtol=1e-10, equal_nan=True), f"{name} 回读失败 {col}")
        else:
            require(saved[col].fillna("").astype(str).tolist() == df[col].fillna("").astype(str).tolist(),
                    f"{name} 文本回读错误 {col}")
    return saved


def historical_readers(rows, columns, training_hash, texture_hash, audit):
    base = ROOT / "step15" / "15_reader_robustness"
    files = [Path(READER_DIR)/"audit.json"] if READER_DIR else sorted(base.glob("*/audit.json"))
    good = []
    for path in files:
        a = read_json(path)
        if (a.get("status") == "passed" and a.get("experiment") == "Step15-15"
                and a.get("scope") == "train_oof" and a.get("patient_overlap") == 0):
            good.append((path, a))
    require(len(good) == 1, f"需唯一通过的 Step15-15，可在 READER_DIR 指定。找到 {len(good)} 份")
    path, a = good[0]
    versions = {Path(k).name: v for k, v in a["input_sha256"].items()}
    require(versions.get("train.csv") == training_hash and versions.get("train_features.csv") == texture_hash,
            "Step15-15 的训练清单或纹理历史版本不符")
    audit["reader_source"] = str(path.parent)
    for name in ("reader_qc.csv", "reader_features.npz"):
        f = path.parent/name
        require(sha256_file(f) == a["output_sha256"][name], name+" 文件版本不同")
        audit["input_sha256"][str(f)] = a["output_sha256"][name]
    audit["input_sha256"][str(path)] = sha256_file(path)
    qc = pd.read_csv(path.parent/"reader_qc.csv", encoding="utf-8-sig", keep_default_na=False)
    ids = pd.Index([r["nodule_id"] for r in rows])
    require(set(ids) == set(qc.nodule_id) and not qc.duplicated(["nodule_id", "slot"]).any()
            and not qc.duplicated(["nodule_id", "session"]).any()
            and set(qc.valid) <= {0, 1}, "阅读会话缺失、无效或重复")
    qc["q"] = ids.get_indexer(qc.nodule_id)
    for t in qc.itertuples():
        require(rows[t.q]["patient_id"] == t.patient_id and int(rows[t.q]["label"]) == t.original_label,
                "单人轮廓身份不一致")
    lookup = {}
    with np.load(path.parent/"reader_features.npz", allow_pickle=False) as data:
        index = pd.Index(data["ids"].astype(str))
        require(index.is_unique and set(index) == set(ids) and tuple(data["columns"].tolist()) == tuple(columns),
                "单人纹理的 ID 或列名与 Step4 不一致")
        for slot in sorted(set(qc.slot)):
            x = data[slot][index.get_indexer(ids)]
            good_mask = np.isfinite(x).all(axis=1)
            use = qc[(qc.slot == slot) & (qc.valid == 1)]
            require(x.shape == (len(ids),len(columns)) and set(np.flatnonzero(good_mask)) == set(use.q),
                    "有效轮廓与特征行不符 "+slot)
            for item in use.itertuples():
                lookup.setdefault(item.q, []).append((int(item.session), x[item.q].copy()))
    require(sum(map(len, lookup.values())) == int(qc.valid.sum()), "有效医生轮廓计数异常")
    audit.update(reader_records=len(qc), valid_reader_masks=int(qc.valid.sum()),
                 excluded_reader_masks=int((1-qc.valid).sum()))
    return lookup


def requery(fold, plan, fit, held, people, y, ids, reader_bank):
    # Step15-15 排序使用了体积匹配库。此处只取原始单人纹理，在 Step9 全折训练库重新检索。
    owner, sessions, features = [], [], []
    for q in held:
        for sid, feature in reader_bank.get(q, []):
            owner.append(q)
            sessions.append(sid)
            features.append(feature)
    require(len(owner) > 0, "本折没有有效轮廓")
    owner = np.array(owner, dtype=int)
    keys = normalized_rows(apply_texture_transform(np.stack(features), plan["preprocessing"]).numpy())
    cosine = np.clip(keys @ plan["bank_keys"].T, -1, 1)
    local = []
    for q, sims in zip(owner, cosine):
        used = {people[q]}
        selected = []
        for pos in np.argsort(-sims, kind="stable"):
            pid = people[fit[pos]]
            if pid not in used:
                selected.append(pos)
                used.add(pid)
            if len(selected) == TOP_K:
                break
        require(len(selected) == TOP_K and len(used) == TOP_K+1, "单人轮廓候选数量或患者异常")
        local.append(selected)
    local = np.asarray(local)
    ref = fit[local]
    chosen = np.take_along_axis(cosine, local, axis=1)
    require(np.isfinite(chosen).all() and not np.isin(ref, held).any()
            and not np.isin(people[ref], people[held]).any(), "轮廓检索跨折")
    report = []
    for k, q in enumerate(owner):
        votes = float(np.mean(y[ref[k]]))
        report.append(dict(q=int(q), patient_id=people[q], nodule_id=ids[q], heldout_fold=fold,
                           session=sessions[k], vote=votes,
                           **{f"neighbor_{j+1}":ids[r] for j,r in enumerate(ref[k])}))
    return dict(local=local, sim=chosen, owner=owner, records=report)


def make_dataset(ct, plan, labels, fit):
    images, targets = ct.tensors
    ref = plan["neighbors"]
    return TensorDataset(images, torch.from_numpy(plan["bank"][ref]), torch.from_numpy(labels[fit][ref]),
                         torch.from_numpy(plan["sim"]), targets)


def new_model(mode, device):
    # 初始化所有分支，再按模式关闭不使用的层，保证共有参数和起始随机数流一致。
    configure_device()
    model = TGRA()
    model.mode = mode
    for name, param in model.named_parameters():
        if mode == "ct_only" and name.startswith(("query_", "reference_", "key_", "value_", "context_")):
            param.requires_grad_(False)
        elif mode != "attention" and name.startswith(("query_", "key_")):
            param.requires_grad_(False)
    return model.to(device)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    ys, prob, weights, vectors = [], [], [], []
    for images, refs, labs, sim, y in loader:
        vec = model.encode(images.to(device))
        logit, a = model.aggregate(vec, refs.to(device), labs.to(device), sim.to(device), model.mode)
        ys.append(y.numpy())
        prob.append(torch.sigmoid(logit.float()).cpu().numpy())
        weights.append(a.cpu().numpy())
        vectors.append(vec.cpu().numpy())
    return tuple(np.concatenate(z) for z in (ys, prob, weights, vectors))


@torch.inference_mode()
def replay_context(model, vectors, bank, bank_labels, local, sim, device, mode):
    # 固定查询 CT 表征，仅替换检索分支；部分模式也用于同一检查点的诊断性干预。
    probs = []
    model.eval()
    for pos in range(0,len(vectors),BATCH_SIZE):
        sl = slice(pos, pos+BATCH_SIZE)
        ref = local[sl]
        args = (vectors[sl], bank[ref], bank_labels[ref], sim[sl])
        vec, enc, labs, keys = (torch.as_tensor(z, device=device) for z in args)
        logits, _ = model.aggregate(vec, enc, labs, keys, mode)
        probs.append(torch.sigmoid(logits.float()).cpu().numpy())
    p = np.concatenate(probs)
    require(np.isfinite(p).all() and np.all((0 <= p) & (p <= 1)), "轮廓预测非有限")
    return p


def train_and_score(mode, fold, dataset, fit, held, plan, reader, labels, device, amp, folder, config, token):
    folder.mkdir(exist_ok=False, parents=True)
    model = new_model(mode, device)
    initial = hashlib.sha256()
    for param in model.state_dict().values():
        initial.update(param.detach().cpu().contiguous().numpy().tobytes())
    train_loader = DataLoader(Subset(dataset, fit.tolist()), batch_size=BATCH_SIZE, shuffle=True,
                              generator=torch.Generator().manual_seed(SEED), num_workers=0,
                              pin_memory=device.type == "cuda")
    eval_loader = DataLoader(Subset(dataset, held.tolist()), batch_size=BATCH_SIZE, shuffle=False,
                             num_workers=0, pin_memory=device.type == "cuda")
    fit_model(model, train_loader, device, amp, folder/"train_history.csv", fold)
    observed, pred, att, _ = evaluate(model, eval_loader, device)
    require(np.array_equal(labels[held], observed) and np.isfinite(pred).all(), "留出折顺序或分数错误")
    file = folder/"last.pt"
    torch.save(dict(model_state_dict={k:v.detach().cpu() for k,v in model.state_dict().items()},
                    mode=mode, fold=int(fold), epoch=EPOCHS, bank_path=plan["bank_path"],
                    bank_sha256=token, config=config, preprocessing=plan["preprocessing"],
                    train_indices=fit.tolist(), heldout_indices=held.tolist()), file)
    del model, train_loader
    saved = torch.load(file, map_location="cpu", weights_only=True)
    require(saved["mode"] == mode and saved["epoch"] == EPOCHS and saved["fold"] == fold
            and saved["bank_sha256"] == token and saved["heldout_indices"] == held.tolist(), "权重信息不一致")
    replay = new_model(mode, device)
    replay.load_state_dict(saved["model_state_dict"], strict=True)
    yy, prob, att2, vector = evaluate(replay, eval_loader, device)
    error = float(np.max(np.abs(prob-pred)))
    require(np.array_equal(observed, yy) and error <= 1e-6 and np.allclose(att, att2, rtol=0, atol=1e-6),
            "模型重载未能复现")
    require(np.isfinite(att).all() and np.min(att) >= 0 and
            np.allclose(att.sum(1), float(mode != "ct_only"), atol=1e-6), "权重和异常")
    if mode == "uniform":
        require(np.allclose(att, 1./TOP_K), "平均权重异常")
    if mode == "similarity":
        require(np.allclose(att.ravel(), [r["similarity_weight"] for r in plan["links"]], atol=2e-6),
                "纹理权重与历史不符")
    pos = np.searchsorted(held, reader["owner"])
    require(np.array_equal(held[pos], reader["owner"]), "医生查询折错误")
    variant = replay_context(replay, vector[pos], plan["bank"], labels[fit],
                             reader["local"], reader["sim"], device, mode)
    if mode == "ct_only":
        require(np.allclose(variant, prob[pos], atol=2e-6), "关闭检索时结果仍随查询轮廓变化")
    frozen = {}
    if mode == "attention":
        for candidate in MODES[:-1]:
            frozen[candidate] = replay_context(replay, vector, plan["bank"], labels[fit],
                                               plan["neighbors"][held], plan["sim"][held], device, candidate)
    history = read_csv(folder/"train_history.csv")[1]
    require(len(history)==EPOCHS and all(int(v["samples"])==len(fit) for v in history), "训练日志不完整")
    return prob, att, variant, frozen, dict(mode=mode, fold=fold, replay_error=error,
            init_sha256=initial.hexdigest(), checkpoint_sha256=sha256_file(file),
            train_n=len(fit), heldout_n=len(held), trainable=sum(p.numel() for p in replay.parameters() if p.requires_grad))




def votes_analysis(rows, labels, folds, predictions, patients, consensus_vote, detail):
    # 按结节汇总医生两两比较，不把轮廓组合当成独立样本。
    grouped = {}
    for rec in detail:
        grouped.setdefault(rec["q"], []).append(rec)
    cases = []
    for q,r in enumerate(rows):
        one = grouped.get(q, [])
        item = dict(patient_id=patients[q], nodule_id=r["nodule_id"], heldout_fold=int(folds[q]),
                    label=int(labels[q]), readers=len(one), consensus_vote=consensus_vote[q])
        for method in MODES:
            p = float(predictions[method][q])
            item["p_"+method] = p
            item["pred_"+method] = int(p >= THRESHOLD_M)
            item["error_"+method] = int(item["pred_"+method] != labels[q])
            item["brier_"+method] = (labels[q]-p)**2
        item["vote_margin"] = abs(consensus_vote[q]-.5)
        item["ct_vote_disagree"] = int(item["pred_ct_only"] != (consensus_vote[q]>=THRESHOLD_M))
        if len(one) >= 2:
            pairs = list(combinations(range(len(one)), 2))
            refs = [{rec[f"neighbor_{k}"] for k in range(1,TOP_K+1)} for rec in one]
            item["overlap_at_5"] = np.mean([len(refs[a]&refs[b])/TOP_K for a,b in pairs])
            for name in ("vote", *MODES):
                values = np.asarray([rec[name] for rec in one])
                item["gap_"+name] = np.mean([abs(values[a]-values[b]) for a,b in pairs])
                item["flip_"+name] = np.mean([(values[a]>=THRESHOLD_M)!=(values[b]>=THRESHOLD_M) for a,b in pairs])
            item["instability"] = "high" if item["gap_vote"] >= VOTE_LIMIT-1e-10 else "low"
        else:
            item["instability"] = "insufficient"
        cases.append(item)
    return pd.DataFrame(cases)


def patient_weights(patients, folds):
    # 同一轮给同一患者的全部结节相同权重。四组共用抽样；分折及参考库不重拟合。
    unique, ix = np.unique(patients, return_inverse=True)
    pf = np.array([folds[np.flatnonzero(ix==pid)[0]] for pid in range(len(unique))])
    require(np.array_equal(pf[ix], folds), "患者分折复核失败")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.zeros((BOOTSTRAP_REPLICATES, len(unique)), np.int32)
    for f in range(1,FOLDS+1):
        block = pf == f
        m = int(block.sum())
        draws[:,block] = rng.multinomial(m, np.full(m,1/m),size=len(draws))
    require((draws.sum(axis=1) == len(unique)).all(), "患者重抽样计数错误")
    return np.vstack([np.ones(len(ix),np.int32),draws[:,ix]])


def limits(z):
    v = np.asarray(z[1:])
    v = v[np.isfinite(v)]
    if len(v) < .95*BOOTSTRAP_REPLICATES:
        return np.nan, np.nan, len(v)
    low, high = np.percentile(v, [2.5,97.5])
    return float(low), float(high), len(v)


def ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(num), np.nan), where=den>0)


def auc_draws(y, p, weights):
    # 对分数平局给半分。患者重复抽到相当于该患者每个结节重复同样次数。
    order = np.argsort(p, kind="stable")
    starts = np.flatnonzero(np.r_[True, np.diff(p[order]) != 0])
    result = []
    for first in range(0,len(weights),100):
        w = weights[first:first+100,order].astype(float)
        pos = np.add.reduceat(w*y[order], starts, axis=1)
        neg = np.add.reduceat(w*(1-y[order]), starts, axis=1)
        hits = (pos*(np.cumsum(neg,axis=1)-.5*neg)).sum(axis=1)
        count = pos.sum(axis=1)*neg.sum(axis=1)
        result.append((hits,count))
    return np.vstack([np.column_stack(t) for t in result]).T


def measure(y,p):
    m = scores(y,p,(p>=THRESHOLD_M).astype(int))
    m["brier"] = float(np.mean((y-p)**2))
    return m


def replicate_metrics(y, p, folds, weights):
    guess = (p>=THRESHOLD_M).astype(int)
    tp = weights @ (guess*y)
    fp = weights @ (guess*(1-y))
    tn = weights @ ((1-guess)*(1-y))
    fn = weights @ ((1-guess)*y)
    def div(a,b):
        return np.divide(a,b,out=np.zeros(len(a),float),where=b!=0)
    pos = div(2*tp,2*tp+fp+fn)
    neg = div(2*tn,2*tn+fp+fn)
    ua, ub = auc_draws(y,p,weights)
    by_fold = []
    for f in range(1,FOLDS+1):
        test = folds == f
        hits,pairs = auc_draws(y[test],p[test],weights[:,test])
        by_fold.append(ratio(hits,pairs))
    return dict(accuracy=div(tp+tn,tp+tn+fp+fn),precision_B=div(tn,tn+fn),precision_M=div(tp,tp+fp),
                recall_B=div(tn,tn+fp),recall_M=div(tp,tp+fn),f1_B=neg,f1_M=pos,f1_macro=(neg+pos)/2,
                roc_auc=ratio(ua,ub),mean_fold_auc=np.mean(by_fold,axis=0),
                brier=ratio(weights @ ((y-p)**2),weights.sum(axis=1)))


def transitions(cases, weights, out, changes, prefix):
    # 两个独立重训策略的配对比较。附加的同一模型冻结对照只用于诊断，不能替代 CT 重训。
    records, strata, risk = [], [], []
    high = cases.instability.eq("high").to_numpy()
    low = cases.instability.eq("low").to_numpy()
    require(high.any() and low.any(), "未获得两个波动层，核查轮廓数据")
    patient_ids = cases.patient_id.to_numpy()
    for contrast, (base, new) in changes.items():
        bad_a = ((base >= THRESHOLD_M) != cases.label.to_numpy())
        bad_b = ((new >= THRESHOLD_M) != cases.label.to_numpy())
        fixed = bad_a & ~bad_b
        harmed = ~bad_a & bad_b
        state = np.select([fixed,harmed,bad_a],["corrected","harmed","both_wrong"],default="both_correct")
        records.append(pd.DataFrame(dict(contrast=contrast, nodule_id=cases.nodule_id,
                       patient_id=cases.patient_id, heldout_fold=cases.heldout_fold, label=cases.label,
                       baseline_p=base, candidate_p=new, decision=state, instability=cases.instability,
                       brier_gain=(base-cases.label.to_numpy())**2-(new-cases.label.to_numpy())**2)))
        sub = {}
        for group, mask in (("all", np.ones(len(cases),bool)), ("high",high), ("low",low)):
            w = weights[:,mask]
            n = w.sum(axis=1)
            err = w @ bad_a[mask].astype(int)
            fixes = w @ fixed[mask].astype(int)
            harms = w @ harmed[mask].astype(int)
            rates = dict(net_accuracy=ratio(fixes-harms,n), harm_given_correct=ratio(harms,n-err),
                         correction_given_wrong=ratio(fixes,err), error_rate=ratio(w@bad_b[mask].astype(int),n),
                         brier_gain=ratio(w @ records[-1].brier_gain.to_numpy()[mask],n))
            sub[group] = rates
            row = dict(contrast=contrast, group=group, patients=len(set(patient_ids[mask])),
                       nodules=int(n[0]), base_correct=int(n[0]-err[0]),base_wrong=int(err[0]),
                       corrected=int(fixes[0]), harmed=int(harms[0]), net=int(fixes[0]-harms[0]))
            for metric, vals in rates.items():
                lo, hi, count = limits(vals)
                row.update({metric: vals[0], metric+"_low":lo,metric+"_high":hi,metric+"_draws":count})
            strata.append(row)
        for metric in sub["high"]:
            diff = sub["high"][metric]-sub["low"][metric]
            left,right,num = limits(diff)
            risk.append(dict(contrast=contrast, metric=metric, high=sub["high"][metric][0],
                             low=sub["low"][metric][0], high_minus_low=diff[0],
                             ci95_low=left, ci95_high=right, valid_boot=num))
    full = pd.concat(records, ignore_index=True)
    check_rows = table(out,prefix+"case_transitions",full)
    require(not check_rows.duplicated(["contrast","nodule_id"]).any(), "重复结节纠错记录")
    res = table(out,prefix+"corrections",strata)
    table(out,prefix+"volatility_contrasts",risk)
    return res


def analysis(out, y, folds, people, prob, cats, frozen):
    weights = patient_weights(people, folds)
    stats, metrics, fold_table = {}, [], []
    chart, axes = plt.subplots(1,2,figsize=(11,4.8),layout="constrained")
    for mode,p in prob.items():
        saved = out/mode
        saved.mkdir(exist_ok=True)
        stats[mode] = replicate_metrics(y,p,folds,weights)
        per_fold = []
        guess = (p>=THRESHOLD_M).astype(int)
        for f in range(1,FOLDS+1):
            take = folds == f
            row = dict(mode=mode,fold=f,nodules=int(take.sum()),patients=len(set(people[take])),
                       **measure(y[take],p[take]))
            per_fold.append(row)
            save_confusion_matrix(saved/f"fold_{f:02d}_cm",y[take],guess[take],f"{mode} / fold {f}")
        fold_table.extend(per_fold)
        actual = measure(y,p)
        actual["mean_fold_auc"] = np.mean([r["roc_auc"] for r in per_fold])
        for key,z in stats[mode].items():
            require(abs(z[0]-actual[key]) < 1e-10,"患者抽样点估计与 sklearn 不符 "+key)
            lo,hi,b = limits(z)
            require(b>=.95*BOOTSTRAP_REPLICATES, "有效患者抽样过少")
            foldscores = [r["roc_auc" if key=="mean_fold_auc" else key] for r in per_fold]
            metrics.append(dict(mode=mode,metric=key,estimate=z[0],ci95_low=lo,ci95_high=hi,
                                fold_mean=np.mean(foldscores),fold_sd=np.std(foldscores,ddof=1),valid_boot=b))
        auc = next(r for r in metrics if r["mode"]==mode and r["metric"]=="roc_auc")
        save_roc(saved/"oof_roc.png",y,p,folds,auc,per_fold)
        save_confusion_matrix(saved/"oof_confusion_matrix",y,guess,mode)
        fpr,tpr,_ = roc_curve(y,p)
        axes[0].plot(fpr,tpr,label=f"{mode}  {auc['estimate']:.3f}")
        print(f"{mode:12s} OOF AUC {auc['estimate']:.4f} [{auc['ci95_low']:.4f}, {auc['ci95_high']:.4f}] "
              f" Brier {actual['brier']:.4f}  Accuracy {actual['accuracy']:.4f}",flush=True)
    table(out,"oof_metrics",metrics)
    table(out,"fold_metrics",fold_table)
    ordered = [("attention","similarity"),("attention","uniform"),("similarity","uniform")]
    ordered += [(m,"ct_only") for m in MODES[1:]]
    paired = []
    for a,b in ordered:
        for key in ("roc_auc","mean_fold_auc","brier","accuracy","f1_macro"):
            delta = stats[a][key]-stats[b][key]
            lo,hi,total = limits(delta)
            paired.append(dict(candidate=a,reference=b,metric=key,delta=delta[0],ci95_low=lo,
                               ci95_high=hi,valid_boot=total,better_if="negative" if key=="brier" else "positive"))
    df = table(out,"paired_differences",paired)
    draws = {m+"_"+k:v[1:] for m,t in stats.items() for k,v in t.items()}
    np.savez_compressed(out/"paired_bootstrap.npz",**draws)
    with np.load(out/"paired_bootstrap.npz",allow_pickle=False) as history:
        require(all(np.array_equal(history[k],v, equal_nan=True) for k,v in draws.items()), "Bootstrap 回读失败")
    changes = {a+"_vs_"+b:(prob[b],prob[a]) for a,b in ordered}
    summary = transitions(cats,weights,out,changes,"")
    transitions(cats,weights,out,{"attention_vs_forced_"+b:(p,prob["attention"]) for b,p in frozen.items()},"frozen_")
    axes[0].plot([0,1],[0,1],"--",color="grey")
    axes[0].set(xlabel="False positive rate",ylabel="True positive rate",title="Patient-grouped OOF ROC")
    axes[0].legend(fontsize=8, loc="lower right")
    sub = summary[(summary.group=="all") & summary.contrast.str.endswith("_vs_ct_only")]
    idx = np.arange(len(sub))
    axes[1].bar(idx-.18,sub.corrected,.36,label="Corrected",color="#218977")
    axes[1].bar(idx+.18,sub.harmed,.36,label="Made incorrect",color="#c27649")
    axes[1].set(xticks=idx,xticklabels=sub.contrast.str.split("_vs_").str[0],ylabel="Nodules",title="Compared with CT alone")
    axes[1].legend()
    chart.savefig(out/"attention_comparison.png",dpi=230)
    plt.close(chart)
    print(df[df.metric.isin(["mean_fold_auc","brier"])].head(6).to_string(index=False))
    print(sub[["contrast","corrected","harmed","net"]].to_string(index=False))
    return df.iloc[0].to_dict()




def baseline_checks(meta, report, rows, labels, folds, people, plans):
    # 验证每个保存的银行来自折内训练患者。影像指纹、近邻顺序由历史代码另外复算。
    stable_keys = ("patient_id","study_uid","series_uid","nodule_id","image_sha256","volume_path")
    for field in stable_keys:
        owner = {}
        for case, fold in zip(rows, folds):
            token = case[field].strip().upper()
            require(token and owner.setdefault(token, int(fold)) == fold, f"{field} 跨折或缺失")
    versions = meta["input_sha256"]
    for name in ("cv_summary.json","oof_predictions.csv","patient_folds.csv","retrieval_neighbors.csv"):
        path = STEP9_RUN_DIR/name
        versions[str(path)] = sha256_file(path)
    bank_digests = {}
    for f,plan in plans.items():
        fit,held = np.flatnonzero(folds!=f),np.flatnonzero(folds==f)
        require(not set(people[fit]) & set(people[held]),"折内患者重复")
        ref = fit[plan["neighbors"]]
        require(ref.shape==(len(rows),TOP_K) and np.all(folds[ref]!=f)
                and np.all(people[ref]!=people[:,None]) and
                all(len(set(group))==TOP_K for group in people[ref]),"检索患者重复")
        require(plan["preprocessing"]["fit_nodules"] == len(fit), "训练折标准化计数不符")
        require(np.isfinite(plan["sim"]).all() and plan["sim"].dtype==np.float32,"近邻相似度异常")
        require(len(plan["links"])==TOP_K*len(held) and
                all(link["query_nodule_id"]==rows[q]["nodule_id"]
                    and link["neighbor_nodule_id"]==rows[j]["nodule_id"]
                    and link["neighbor_label"]==int(labels[j])
                    for link,(q,j) in zip(plan["links"],((q,j) for q in held for j in ref[q]))),
                "留出折和检索参考标签不匹配")
        bank_digests[f] = sha256_file(Path(plan["bank_path"]))
        versions[plan["bank_path"]] = bank_digests[f]
    return bank_digests


def run(out, audit, began):
    device = configure_device()
    use_amp = device.type == "cuda" and AMP_CUDA
    device_name = torch.cuda.get_device_name(device) if device.type=="cuda" else "CPU"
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
    config.update(architecture="step15_16_four_arms", modes=list(MODES),
                  temperature_used_for="similarity_context_and_diagnostic_vote_only",
                  attention="learned query-key, no similarity bias; other projections as Step11",
                  python=platform.python_version(), seed=SEED)
    audit["config"] = config
    print(f"输出目录 {out}\n设备 {device_name} | 4 组 × {FOLDS} 折 × {EPOCHS} 轮 | batch={BATCH_SIZE}",
          flush=True)
    require(TOP_K==5 and FOLDS==5 and EPOCHS==30 and SEED==42 and BATCH_SIZE==8 and
            abs(TEMPERATURE-.2)<1e-10 and THRESHOLD_M==.5, "历史方案不同，禁止混用")
    reserve = 4 * 1024**3
    require(shutil.disk_usage(out).free >= reserve, "20 个模型权重和图表请在 H 盘预留至少 4 GiB")
    print("[1/5] 读取原始训练清单与已审核的单人轮廓纹理，只用 train 的患者级 OOF",flush=True)
    rows, training_hash = load_training_manifest()
    texture, columns, texture_file, texture_hash = load_texture_matrix(rows,training_hash)
    patient_list, patient_rows, y, folds = make_patient_folds(rows)
    people = np.asarray(patient_list)
    ids = np.asarray([r["nodule_id"] for r in rows])
    require(len(ids)==589 and len(patient_rows)==370 and int(y.sum())==285, "训练清单和历史样本不同")
    audit.update(training_patients=len(patient_rows), training_nodules=len(rows), source_step9=str(STEP9_RUN_DIR))
    audit["input_sha256"].update({str(SPLIT_DIR/"train.csv"):training_hash,str(texture_file):texture_hash})
    readers = historical_readers(rows,columns,training_hash,texture_hash,audit)
    historical, previous, reference_links = read_step9_reference(rows,patient_rows,training_hash,texture_hash,config)
    plans = load_fixed_retrieval(rows,texture,columns,patient_list,y,folds,reference_links,previous[2])
    tokens = baseline_checks(audit,historical,rows,y,folds,people,plans)
    write_csv(out/"patient_folds.csv",PATIENT_COLUMNS,patient_rows)
    require(read_csv(out/"patient_folds.csv")[1] == [{k:str(v) for k,v in row.items()} for row in patient_rows],
            "患者表回读不符")
    ct = load_ct_dataset(rows)
    audit.update(patient_overlap=0, matched_oof_neighbors=len(rows)*TOP_K, bank_sha256=tokens)
    print("[2/5] 已复核共识近邻，按 Step9 的训练库重新检索每个医生轮廓",flush=True)
    variants, reference_rows = {}, []
    vote = np.full(len(rows),np.nan)
    for f,plan in plans.items():
        fit, held = np.flatnonzero(folds!=f), np.flatnonzero(folds==f)
        variants[f] = requery(f,plan,fit,held,people,y,ids,readers)
        vote[held] = y[fit[plan["neighbors"][held]]].mean(axis=1)
        reference_rows.extend([dict(row) for row in plan["links"]])
    require(len(reference_rows)==len(rows)*TOP_K and np.isfinite(vote).all(), "近邻计数失败")
    require(sum(len(r["records"]) for r in variants.values())==audit["valid_reader_masks"],
            "单人检索记录不完整")
    write_json(out/"audit.json",audit)
    p = {mode:np.full(len(rows),np.nan,dtype=float) for mode in MODES}
    frozen = {mode:np.full(len(rows),np.nan,dtype=float) for mode in MODES[:-1]}
    weights = {mode:np.full((len(rows),TOP_K),np.nan) for mode in MODES}
    records, checks, coverage = [], [], np.zeros((len(MODES),len(rows)),np.int8)
    start = monotonic()
    for f in range(1,FOLDS+1):
        fit, held = np.flatnonzero(folds!=f), np.flatnonzero(folds==f)
        plan, variant = plans[f],variants[f]
        dataset = make_dataset(ct,plan,y,fit)
        for k,mode in enumerate(MODES):
            t0 = monotonic()
            print(f"[3/5] 训练 {mode}，折 {f}/5 | 拟合 {len(fit)}，留出 {len(held)}", flush=True)
            result = train_and_score(mode,f,dataset,fit,held,plan,variant,y,device,use_amp,
                                     out/mode/f"fold_{f:02d}",config,tokens[f])
            z,att,reader_prob,intervention,log = result
            require((coverage[k,held]==0).all(), "重复折外预测")
            coverage[k,held] += 1
            p[mode][held],weights[mode][held] = z,att
            for alt,val in intervention.items():
                frozen[alt][held] = val
            for item, val in zip(variant["records"],reader_prob):
                item[mode] = float(val)
            log.update(seconds=round(monotonic()-t0,3))
            checks.append(log)
            done = len(checks)
            eta = (monotonic()-start)*(FOLDS*len(MODES)-done)/done
            audit.update(finished_models=done, elapsed_seconds=round(monotonic()-began,2))
            write_json(out/"audit.json",audit)
            print(f"已完成 {done}/{FOLDS*len(MODES)}，预计训练剩余 {duration(eta)}，"
                  f"总计已用 {duration(monotonic()-began)}",flush=True)
            gc.collect()
            if device.type=="cuda":
                torch.cuda.empty_cache()
        records.extend(variant["records"])
        del dataset
    require((coverage==1).all() and len(set(t["init_sha256"] for t in checks))==1, "初始化或 OOF 覆盖异常")
    for arr in list(p.values())+list(frozen.values()):
        require(np.isfinite(arr).all() and ((0<=arr)&(arr<=1)).all(), "预测缺失或范围错误")
    check_table = table(out,"model_audit",checks)
    require(len(check_table)==20 and len(list(out.glob("*/fold_*/last.pt")))==20, "模型数目不符")
    print("[4/5] 写出逐例分数、医生轮廓敏感性及近邻权重",flush=True)
    reader_file = table(out,"reader_predictions",pd.DataFrame(records).drop(columns="q"))
    require(len(reader_file)==audit["valid_reader_masks"] and not reader_file.duplicated(
        ["nodule_id","session"]).any(),"有效轮廓记录重复或遗漏")
    lookup = {id_:q for q,id_ in enumerate(ids)}
    for link in reference_rows:
        q = lookup[link["query_nodule_id"]]
        rank = link["rank"]-1
        for mode in MODES:
            link["weight_"+mode] = weights[mode][q,rank]
    links = table(out,"retrieval_neighbors",reference_rows)
    require(len(links)==len(rows)*TOP_K and links.query_nodule_id.nunique()==len(rows)
            and not links.duplicated(["query_nodule_id","rank"]).any()
            and links.groupby("query_nodule_id").neighbor_patient_id.nunique().eq(TOP_K).all()
            and not links.query_patient_id.eq(links.neighbor_patient_id).any(), "回读检索隔离检查失败")
    consensus = votes_analysis(rows,y,folds,p,people,vote,records)
    consensus["weighted_vote"] = previous[2]
    consensus["attention_effective_neighbors"] = 1./np.sum(weights["attention"]**2,axis=1)
    for mode,forced in frozen.items():
        consensus["attention_forced_"+mode] = forced
    back = table(out,"oof_predictions",consensus)
    require(back.nodule_id.is_unique and np.array_equal(back.nodule_id,ids)
            and np.array_equal(back.label,y) and np.array_equal(back.heldout_fold,folds)
            and back.groupby("patient_id").heldout_fold.nunique().eq(1).all(), "折外身份回读失败")
    for mode in MODES:
        require(np.array_equal(back["pred_"+mode], (p[mode]>=THRESHOLD_M).astype(int)), "阈值回读不符")
    stability_rows = []
    for group in ("all","high","low"):
        current = consensus[consensus.readers>=2]
        if group!="all":
            current = current[current.instability==group]
        for name in ("vote",*MODES):
            stability_rows.append(dict(group=group,method=name,nodules=len(current),
                                       patients=current.patient_id.nunique(),mean_gap=current["gap_"+name].mean(),
                                       mean_flip=current["flip_"+name].mean(),mean_overlap=current.overlap_at_5.mean()))
    table(out,"reader_stability",stability_rows)
    print(f"[5/5] 计算配对患者区间 {BOOTSTRAP_REPLICATES} 次，保存 ROC 和混淆矩阵，预计 10–90 秒",flush=True)
    contrast = analysis(out,y,folds,people,p,consensus,frozen)
    for path, digest in audit["input_sha256"].items():
        require(sha256_file(Path(path))==digest,"运行期间输入发生改变 "+path)
    for path in out.rglob("*.png"):
        require(path.read_bytes()[:8]==b"\x89PNG\r\n\x1a\n", "PNG 审核失败")
    for model in checks:
        filename=out/model["mode"]/f"fold_{model['fold']:02d}"/"last.pt"
        require(sha256_file(filename)==model["checkpoint_sha256"],"模型在运行中被改动")
    audit.update(primary_comparison=contrast, output_sha256={
        str(path.relative_to(out)):sha256_file(path) for path in out.rglob("*")
        if path.is_file() and path.name!="audit.json" and path.suffix not in (".pt",".tmp")})
    audit.update(status="passed",run_state="finished",elapsed_seconds=round(monotonic()-began,2))
    write_json(out/"audit.json",audit)
    require(read_json(out/"audit.json")["status"]=="passed", "审核报告回读失败")
    print(f"Step15-16 审核通过。4 组 × 5 折，{len(rows)} 个结节每组恰好一次 OOF。"
          f"总用时 {duration(monotonic()-began)}。结果目录 {out}",flush=True)


def main():
    began = monotonic()
    out = OUTPUT_ROOT / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    audit = dict(status="running",experiment="Step15-16",source_split="train",scope="train_oof",
                 script_sha256=sha256_file(Path(__file__)),input_sha256={},finished_models=0,
                 primary="Paired OOF AUC: attention minus similarity. Secondary: attention minus uniform.",
                 notes=["20 new fits. Matched initial state, batches, optimization, preprocessing, five distinct training patients.",
                        "ct_only bypasses retrieval. Other arms share the same residual value/output projections and label inputs.",
                        "Reader queries use Step15-15 raw feature rows, not its volume-restricted pool; CT and training banks fixed.",
                        "High volatility = mean pairwise absolute difference of unweighted five-vote scores >= 0.2.",
                        "Training-only patient grouped fixed OOF bootstrap; 2000 paired resamples; exploratory, no multiplicity correction.",
                        "Frozen contrasts reuse attention weights of the trained model parameters, replacing aggregation at inference.",
                        "Higher delta is better except Brier. Correction rates condition on baseline errors; harm on baseline correct.",
                        "Classification means low/high suspicion. Analysis does not establish a causal or pathological endpoint."])
    write_json(out/"audit.json",audit)
    print(f"输出目录 {out}。预计 GPU 约 12～50 分钟，CPU 可能数小时。每个模型实时更新预计剩余时间。",flush=True)
    try:
        run(out,audit,began)
    except BaseException:
        audit.update(status="failed",run_state="failed",error=traceback.format_exc(),
                     elapsed_seconds=round(monotonic()-began,2))
        write_json(out/"audit.json",audit)
        print(f"运行失败，详见 {out/'audit.json'}",flush=True)
        raise


if __name__ == "__main__":
    main()
