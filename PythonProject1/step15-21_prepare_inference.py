"""Step15-21 | PyCharm 在 Step15-16 的 torch 环境下直接运行本文件。
只读取原训练患者的数据和历史结果，逐例复现 4 个基础分支的 5 折预测。
复核第17～20步的患者排除、预测和检索，导出新患者适用的每折融合系数。
不改原权重，不重训神经网络，不读取验证或测试病例，不生成新患者的评价指标。
同一分支每折先融合概率再平均。新参数的拟合内结果不能作为新的准确率证据。
"""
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


NFOLD = 5
TOP_K = 5
TEMPERATURE = 0.2
ROOT = Path(r"H:\LIDC-IDRI-H1")
SPLIT_DIR = ROOT / "step3_random"
TEXTURE_DIR = ROOT / "step4_radiomics" / "full"
STEP9_RUN_DIR = None  # 来自已核对的 Step16 审核记录
OUTPUT_ROOT = ROOT / "step15" / "21_prepare_inference"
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

RUN20 = None  # 多份通过审核的 Step15-20 时，填入所选的完整时间戳目录
PROB_TOL = 1e-5
WEIGHT_TOL = 1e-5
CT_VOLUME_COLUMN = "resampled_mask_voxels"
import pandas as pd
import scipy
import sys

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


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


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
    progress = Progress("[3/6] 读取和核对训练 CT VOI", len(rows))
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


def make_patient_folds(rows):
    patients = [row["patient_id"].strip().upper() for row in rows]
    ordered = sorted(set(patients))
    if len(ordered) < NFOLD:
        raise ValueError(f"患者数不足以分成 {NFOLD} 折")
    random.Random(SEED).shuffle(ordered)
    assignment = {
        str(patient): fold
        for fold, group in enumerate(np.array_split(ordered, NFOLD), start=1)
        for patient in group
    }
    counts = Counter(patients)
    patient_rows = [
        {"patient_id": patient, "heldout_fold": assignment[patient], "nodules": counts[patient]}
        for patient in sorted(assignment)
    ]
    nodule_folds = np.asarray([assignment[patient] for patient in patients], dtype=np.int64)
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int64)
    for fold in range(1, NFOLD + 1):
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
    links_by_fold = {fold: [] for fold in range(1, NFOLD + 1)}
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
    progress = Progress("[1/6] 复用第 9 步病例库并核对近邻顺序", NFOLD)
    for fold in range(1, NFOLD + 1):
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

def require(condition, message):
    if not condition:
        raise ValueError(message)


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



THRESHOLD = .5
GATE_L2 = .10
BASE = ["ct_confidence", "vote_margin", "ct_vote_disagree", "log_volume"]
FOLDS = range(1,6)
BRANCHES = ("attention","uniform","similarity")
POLICIES = ("global_fit","two","binary","without","gate")
ARMS = ("ct_only", *BRANCHES, *(policy+"_"+branch for branch in BRANCHES for policy in POLICIES))
GATES = tuple("gate_"+name for name in BRANCHES)
START = 0

def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(1<<20), b""):
            h.update(chunk)
    return h.hexdigest()


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def load(path):
    return Path(path).read_text(encoding="utf-8-sig")


def tick(title, n, total, start):
    elapsed = monotonic()-start
    print(f"{title} {n}/{total} ({100*n/total:.1f}%)，总已用 {monotonic()-START:.1f} 秒，"
          f"预计本阶段剩余 {elapsed*(total-n)/n:.1f} 秒", flush=True)


def save(out, name, data):
    df = pd.DataFrame(data).reset_index(drop=True)
    file = out/(name+".csv")
    df.to_csv(file, index=False, encoding="utf-8-sig", float_format="%.17g")
    other = pd.read_csv(file, encoding="utf-8-sig")
    check(df.shape==other.shape and list(df)==list(other), "表格结构异常 "+name)
    for k in df:
        if pd.api.types.is_numeric_dtype(df[k]):
            check(np.allclose(df[k].to_numpy(float), other[k].to_numpy(float), atol=1e-10,
                              rtol=1e-10, equal_nan=True), f"{name} 数值回读不符 {k}")
        else:
            check(df[k].fillna("").astype(str).tolist()==other[k].fillna("").astype(str).tolist(),
                  f"{name} 文字回读不符 {k}")
    return other


def inputs(report):
    root20 = ROOT/"step15"/"20_conflict_gate"
    candidates=[Path(RUN20)/"audit.json"] if RUN20 else sorted(root20.glob("*/audit.json"))
    matches=[]
    for audit in candidates:
        obj=json.loads(load(audit))
        if obj.get("status")=="passed" and obj.get("experiment")=="Step15-20" and obj.get("scope")=="exploratory_train_oof":
            matches.append((audit,obj))
    check(len(matches)==1,"请在 RUN20 中填写唯一审核通过的第20步时间戳目录，候选 "+str([str(v[0].parent) for v in matches]))
    audit20,meta20=matches[0]
    check(meta20["features_base"]==BASE and meta20["gate_l2"]==GATE_L2 and meta20["threshold"]==THRESHOLD
          and meta20["patient_overlap"]==0 and meta20["fits"]==1110 and meta20["replay_max_error"]<1e-8,"第20步配置或审核记录异常")
    runs=[Path(meta20["source19"])/"audit.json"]
    passed = []
    for fp in runs:
        record = json.loads(load(fp))
        if (record.get("experiment")=="Step15-19" and record.get("status")=="passed"
                and record.get("scope")=="exploratory_train_oof"):
            passed.append((fp,record))
    check(len(passed)==1, "请将 第20步的source19 指向唯一审核通过的 Step15-19 运行目录。候选："+str([str(x[0].parent) for x in passed]))
    audit19,hist19=passed[0]
    check(hist19["features_base"]==BASE and hist19["patient_overlap"]==0 and hist19["patient_exclusions"]==370
          and hist19["fits"]==1110 and hist19["replay_max_error"]<1e-8 and hist19["gate_l2"]==GATE_L2,
          "Step15-19 训练布局、历史复现或版本异常")
    root18 = ROOT/"step15"/"18_fixed_vs_adaptive"
    files = [Path(hist19["source18"])/"audit.json"]
    good = []
    for path in files:
        r = json.loads(load(path))
        if (r.get("status")=="passed" and r.get("experiment")=="Step15-18"
                and r.get("scope")=="exploratory_train_oof"):
            good.append((path,r))
    check(len(good)==1, f"需唯一通过审核的 Step15-18，请核查第19步记录的源目录。候选 {[str(item[0]) for item in good]}")
    audit18,hist18 = good[0]
    check(hist18["patient_overlap"]==0 and hist18["patient_exclusions"]==370
          and hist18["gate_l2"]==GATE_L2 and hist18["features_base"]==BASE
          and hist18["replay_max_error"]<1e-8, "第18步审核或配置不符")
    audit17 = Path(hist18["source17"])/"audit.json"
    hist17 = json.loads(load(audit17))
    check(hist17["status"]=="passed" and hist17["experiment"]=="Step15-17","第17步审核不通过")
    check(hist17["features_base"]==BASE and hist17["gate_l2"]==GATE_L2 and hist17["threshold"]==THRESHOLD
          and hist17["patient_exclusions"]==370 and hist17["fits"]==1480, "Step15-17 配置非预期")
    path = Path(hist17["source"])/"audit.json"
    a = json.loads(load(path))
    check(a.get("status")=="passed" and a.get("experiment")=="Step15-16" and
          a.get("scope")=="train_oof" and a.get("source_split")=="train", "历史 Step15-16 未通过")
    folder = path.parent
    check(a["finished_models"]==20 and a["patient_overlap"]==0 and a["matched_oof_neighbors"]==2945
          and a["config"]["top_k"]==5 and a["config"]["folds"]==5
          and a["config"]["threshold_M"]==.5, "历史实验设置不一致")
    report.update(source=str(folder),input_sha256={str(path):sha(path)})
    report["source17"] = str(audit17.parent)
    report["input_sha256"][str(audit17)] = sha(audit17)
    hist = {Path(p):v for p,v in a["input_sha256"].items()}

    def locked(p,expected):
        check(p.is_file() and sha(p)==expected,"输入文件版本不同或缺失 "+str(p))
        report["input_sha256"][str(p)] = expected
        return read(p)

    def prior(name):
        return locked(folder/name,a["output_sha256"][name])

    d = prior("oof_predictions.csv").sort_values("nodule_id").reset_index(drop=True)
    roster = prior("patient_folds.csv").set_index("patient_id")
    links = prior("retrieval_neighbors.csv")
    doctors = prior("reader_predictions.csv")
    checks = prior("model_audit.csv")
    tr_path = ROOT/"step3_random"/"train.csv"
    tr = locked(tr_path,hist[tr_path]).set_index("nodule_id")
    qc_path = Path(a["reader_source"])/"reader_qc.csv"
    qc = locked(qc_path,hist[qc_path])
    ids = pd.Index(d.nodule_id)
    check(ids.is_unique and len(ids)==589 and d.patient_id.nunique()==370
          and set(d.label)=={0,1} and d.label.sum()==285 and set(d.heldout_fold)==set(FOLDS)
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and d.groupby("heldout_fold").label.nunique().eq(2).all(), "训练结节、标签或分折异常")
    check(set(roster.index)==set(d.patient_id) and roster.index.is_unique and
          np.array_equal(roster.loc[d.patient_id].heldout_fold,d.heldout_fold)
          and np.array_equal(roster.nodules,d.groupby("patient_id").size().reindex(roster.index)),
          "患者分折表无法复现")
    check(set(tr.index)==set(ids) and tr.index.is_unique and tr.split.eq("train").all(), "训练清单异常")
    tr = tr.loc[ids].reset_index()
    check(tr.patient_id.equals(d.patient_id) and tr.label.equals(d.label), "训练样本未对齐")
    for field in ("patient_id","study_uid","series_uid","image_sha256","volume_path"):
        check(d.groupby(tr[field]).heldout_fold.nunique().eq(1).all() and tr[field].ne("").all(),
              field+" 缺失或跨折")
    check(len(checks)==20 and set(checks["mode"])=={"ct_only","attention","uniform","similarity"}
          and checks.groupby("mode").fold.nunique().eq(5).all(), "历史检查点不全")
    d["volume_mm3"] = tr.resampled_mask_voxels.astype(float)
    check((d.volume_mm3>0).all() and np.isfinite(d.volume_mm3).all(), "体积非法")
    d["log_volume"] = np.log(d.volume_mm3)
    d["ct_confidence"] = abs(d.p_ct_only-.5)
    for method in ARMS[:4]:
        p = d["p_"+method]
        pred = p.ge(.5).astype(int)
        check(p.between(0,1).all() and pred.equals(d["pred_"+method])
              and np.array_equal((pred!=d.label).astype(int),d["error_"+method]),method+" 历史预测不符")
    labels = d.label.to_numpy()
    patients = d.patient_id.to_numpy()
    folds = d.heldout_fold.to_numpy()
    check(len(links)==len(d)*5 and not links.duplicated(["query_nodule_id","rank"]).any(),
          "共识检索行数或排名不完整")
    links = links.sort_values(["query_nodule_id","rank"])
    check(np.array_equal(links.query_nodule_id,np.repeat(ids,5))
          and np.array_equal(links["rank"],np.tile(np.arange(1,6),len(d))), "Top-5 排名异常")

    def verify(query,ref):
        check((query>=0).all() and (ref>=0).all() and len(query)==len(ref)
              and (folds[ref]!=folds[query,None]).all() and (patients[ref]!=patients[query,None]).all()
              and all(len(set(g))==5 for g in patients[ref]),"检索存在跨折泄露、自身或重复患者")
        return labels[ref].mean(axis=1)

    ref = ids.get_indexer(links.neighbor_nodule_id).reshape(-1,5)
    votes = verify(np.arange(len(ids)),ref)
    check(np.array_equal(labels[ref].ravel(),links.neighbor_label)
          and np.array_equal(patients[ref].ravel(),links.neighbor_patient_id)
          and np.array_equal(links.heldout_fold,np.repeat(folds,5))
          and np.array_equal(links.query_patient_id,np.repeat(patients,5)), "共识参考身份或标签异常")
    check(np.allclose(votes,d.consensus_vote) and np.allclose(abs(votes-.5),d.vote_margin)
          and np.array_equal((votes>=.5)!=(d.p_ct_only>=.5),d.ct_vote_disagree),"共识投票复核失败")
    qc = qc[qc.valid==1]
    key = ["nodule_id","session"]
    check(len(qc)==len(doctors)==a["valid_reader_masks"] and not doctors.duplicated(key).any()
          and not qc.duplicated(key).any() and set(map(tuple,doctors[key].values))==set(map(tuple,qc[key].values)),
          "医生轮廓会话不匹配")
    q = ids.get_indexer(doctors.nodule_id)
    nb = np.column_stack([ids.get_indexer(doctors[f"neighbor_{k}"]) for k in range(1,6)])
    rv = verify(q,nb)
    check(np.array_equal(doctors.patient_id,patients[q]) and np.array_equal(doctors.heldout_fold,folds[q])
          and np.allclose(doctors.ct_only,d.p_ct_only.to_numpy()[q],atol=2e-6,rtol=0)
          and np.allclose(rv,doctors.vote), "单人轮廓分数或身份核对失败")
    diffs = []
    for nid,g in doctors.assign(replay_vote=rv).groupby("nodule_id"):
        vals = g.replay_vote.to_numpy()
        if len(vals)>=2:
            diffs.append(dict(nodule_id=nid,num=len(vals),
                              gap=np.mean([abs(u-v) for u,v in combinations(vals,2)])))
    detail = pd.DataFrame(diffs).set_index("nodule_id").reindex(ids)
    check(detail.gap.notna().all() and np.allclose(detail.gap,d.gap_vote)
          and np.array_equal(detail.num,d.readers)
          and np.array_equal(np.where(detail.gap>=.2-1e-10,"high","low"),d.instability),
          "投票波动复现失败")
    # 只用其他患者参考标签计算的医生投票差。医生本人的可疑度评分不进入模型。
    d["gap_vote"] = detail.gap.to_numpy()
    d["vote_margin"] = abs(votes-.5)
    d["gap_per_vote"] = d.gap_vote/.2
    d["ct_correct"] = 1-d.error_ct_only
    d["harm"] = (d.ct_correct.eq(1)&d.error_attention.eq(1)).astype(int)
    d["corrected"] = (d.ct_correct.eq(0)&d.error_attention.eq(0)).astype(int)
    check(d.harm.sum()==34 and d.corrected.sum()==69 and d.ct_correct.sum()==469
          and d.instability.eq("high").sum()==126, "与该次 Step15-16 基线不符，请检查运行版本")
    report.update(patient_overlap=0,patients=d.patient_id.nunique(),nodules=len(d),reader_masks=len(doctors),
                  original_harmed=int(d.harm.sum()),original_corrected=int(d.corrected.sum()))
    # 按 ID 对齐历史折外结果，仅用于复现核对，所有新权重均重新估计。
    hist_pred = locked(audit17.parent/"case_predictions.csv", hist17["output_sha256"]["case_predictions.csv"])
    hist_fit = locked(audit17.parent/"fit_audit.csv", hist17["output_sha256"]["fit_audit.csv"])
    check(len(hist_pred)==len(d) and hist_pred.nodule_id.is_unique and set(hist_pred.nodule_id)==set(d.nodule_id),
          "第17步缺少患者或结节")
    hist_pred = hist_pred.set_index("nodule_id").loc[d.nodule_id].reset_index()
    for col in ["patient_id","label","heldout_fold",*BASE,"p_ct_only","p_attention","p_uniform","p_similarity"]:
        if col=="patient_id":
            check(np.array_equal(d[col],hist_pred[col]),"历史患者不符")
        else:
            check(np.allclose(d[col],hist_pred[col],rtol=0,atol=1e-10),"历史数据不符 "+col)
    base_fit = hist_fit[(hist_fit.task=="gate")&(hist_fit.model=="base")].set_index("excluded_patient")
    check(base_fit.index.is_unique and set(base_fit.index)==set(d.patient_id)
          and base_fit.patient_overlap.eq(0).all(), "历史排除记录异常")
    report["source18"]=str(audit18.parent)
    for old_file,old_sha in report["input_sha256"].items():
        check(hist18["input_sha256"].get(old_file)==old_sha,"与第18步历史链不一致 "+old_file)
    report["input_sha256"][str(audit18)]=sha(audit18)
    reference=locked(audit18.parent/"case_predictions.csv", hist18["output_sha256"]["case_predictions.csv"])
    check(len(reference)==len(d) and set(reference.nodule_id)==set(d.nodule_id),"Step18 结节不匹配")
    reference=reference.set_index("nodule_id").loc[d.nodule_id].reset_index()
    check(reference.patient_id.equals(d.patient_id) and np.array_equal(reference.label,d.label)
          and np.array_equal(reference.heldout_fold,d.heldout_fold),"Step18 结节身份不一致")
    for k in [*BASE,"p_ct_only","p_uniform","p_similarity","p_attention"]:
        check(np.allclose(d[k],reference[k],rtol=0,atol=1e-10),"Step18 共同字段不同 "+k)
    for source_file,source_hash in report["input_sha256"].items():
        check(hist19["input_sha256"].get(source_file)==source_hash,"历史输入与 Step19 不同 "+source_file)
    report["source19"]=str(audit19.parent)
    report["input_sha256"][str(audit19)]=sha(audit19)
    old19=locked(audit19.parent/"case_predictions.csv", hist19["output_sha256"]["case_predictions.csv"])
    check(old19.nodule_id.is_unique and set(old19.nodule_id)==set(d.nodule_id),"Step19 ID 异常")
    old19=old19.set_index("nodule_id").loc[d.nodule_id].copy().reset_index()
    check(np.array_equal(old19.patient_id,d.patient_id) and np.array_equal(old19.label,d.label)
          and np.array_equal(old19.heldout_fold,d.heldout_fold),"Step19 身份、标签或分折不一致")
    for k in [*BASE,"p_ct_only","p_uniform","p_similarity","p_attention"]:
        check(np.allclose(d[k],old19[k],atol=1e-10,rtol=0),"Step19 输入复核不符 "+k)
    for prior_file,h in report["input_sha256"].items():
        check(meta20["input_sha256"].get(prior_file)==h,"第20步历史链不一致 "+prior_file)
    report["input_sha256"][str(audit20)]=sha(audit20)
    report["source20"]=str(audit20.parent)
    data_file=audit20.parent/"case_predictions.csv"
    check(sha(data_file)==meta20["output_sha256"][data_file.name],"第20步历史预测文件哈希不符")
    report["input_sha256"][str(data_file)]=sha(data_file)
    hist20=read(data_file)
    check(hist20.nodule_id.is_unique and set(hist20.nodule_id)==set(d.nodule_id),"第20步身份清单异常")
    hist20=hist20.set_index("nodule_id").loc[d.nodule_id].copy().reset_index()
    return d,old19,hist20,a


def standardize(raw,fit,test):
    mu = raw[fit].mean(0)
    sd = raw[fit].std(0)
    sd[sd<1e-10] = 1.
    z = (raw-mu)/sd
    return np.c_[np.ones(len(fit)),z[fit]], np.c_[np.ones(len(test)),z[test]], mu, sd


def fit_gate(X,y,ct,attention):
    # 直接最小化平方误差。模型只见可用输入，CT 是否判对仅用于分析。
    # g=clip(0.5+Xb,0,1)，以 CT 为起点。正则约束整个修正（含常数），固定强度。
    delta = attention-ct
    a = X*delta[:,None]
    target = y-ct-.5*delta
    return np.linalg.solve(a.T@a + GATE_L2*np.eye(X.shape[1]),a.T@target)






FLAG = BASE[2]
check(FLAG.startswith("ct_vote_") and len(BASE)==4, "四项配置异常")
COLS = {"gate":BASE, "binary":[FLAG], "without":[k for k in BASE if k!=FLAG]}
CONTRASTS = [
    ("gate_attention","two_attention","primary"),
    ("gate_attention","binary_attention","matched_penalty"),
    ("gate_attention","without_attention","remove_conflict"),
    ("two_attention","global_fit_attention","conflict_value"),
    ("gate_uniform","two_uniform","replication"),
    ("gate_similarity","two_similarity","replication")]
for br in BRANCHES:
    for m,ref,tag in (("gate","binary","matched_penalty"),("gate","without","remove_conflict"),
                      ("two","global_fit","conflict_value"),("binary","two","penalty"),
                      ("gate","global_fit","adaptive"),("gate","raw","branch_baseline"),
                      ("gate","two","replication"),("gate","ct_only","ct_baseline")):
        a=m+"_"+br
        b=br if ref=="raw" else (ref if ref=="ct_only" else ref+"_"+br)
        if not any((a,b)==r[:2] for r in CONTRASTS):
            CONTRASTS.append((a,b,tag))
for strategy in ("two","binary","gate"):
    for alt in BRANCHES[1:]:
        CONTRASTS.append((strategy+"_attention",strategy+"_"+alt,"between_branches"))


def fit_all(d,old,report):
    pt=d.patient_id.to_numpy()
    f=d.heldout_fold.to_numpy()
    y=d.label.to_numpy(float)
    ct=d.p_ct_only.to_numpy(float)
    conflict=d[FLAG].to_numpy(int)
    check(np.array_equal(conflict,(ct>=.5)!=(d.consensus_vote.to_numpy()>=.5)), "冲突标记不一致")
    check(set(conflict)=={0,1},"缺少一致或冲突组")
    # 两档只读取原始查询 CT 与训练库五近邻多数票。医生波动、查询标签和 CT 正误不进入输入。
    raw={k:d[cols].to_numpy(float) for k,cols in COLS.items()}
    check(all(np.isfinite(v).all() for v in raw.values()),"门控输入存在无效值")
    arms={m:np.full(len(d),np.nan) for m in ARMS[4:]}
    records=[]
    done=0
    start=monotonic()
    hits=np.zeros(len(d),int)
    for fold in FOLDS:
        group=np.unique(pt[f==fold])
        for patient in group:
            held=np.flatnonzero(pt==patient)
            fit=np.flatnonzero((pt!=patient)&(f==fold))
            check(len(held)>0 and (f[held]==fold).all() and set(f[fit])=={fold} and
                  set(pt[fit])==set(group)-{patient} and not set(pt[held])&set(pt[fit]),"患者隔离失败")
            blocks=[fit[conflict[fit]==v] for v in (0,1)]
            std={model:standardize(values,fit,held) for model,values in raw.items()}
            for br in BRANCHES:
                score=d["p_"+br].to_numpy(float)
                rec=dict(branch=br,heldout_fold=fold,excluded_patient=patient,patient_overlap=0,
                         fit_patients=len(group)-1,fit_nodules=len(fit),held_nodules=len(held))
                def constant(ix):
                    # 最小化该组平方误差，分母为零时两模型相同，返回缺失由上一级兜底。
                    change=score[ix]-ct[ix]
                    den=float(change@change)
                    num=float(change@(y[ix]-ct[ix]))
                    return (float(np.clip(num/den,0.,1.)) if den>1e-14 else None),num,den
                g,_,_=constant(fit)
                g=.5 if g is None else g
                rec["global_fit"]=g
                arms["global_fit_"+br][held]=g
                levels=[]
                for name,ix in zip(("agree","conflict"),blocks):
                    w,num,den=constant(ix)
                    fallback=w is None
                    if fallback:
                        w=g
                    levels.append(w)
                    rec.update({name+"_n":len(ix),name+"_patients":len(set(pt[ix])),
                                name+"_weight":w,name+"_numerator":num,name+"_denominator":den,
                                name+"_fallback":int(fallback)})
                    if len(ix):
                        err=y[ix]-ct[ix]
                        z=score[ix]-ct[ix]
                        check(all(np.sum((err-w*z)**2)<=np.sum((err-v*z)**2)+1e-10 for v in (.0,.5,1.,g)),
                              "两档权重拟合检查失败")
                arms["two_"+br][held]=np.asarray(levels)[conflict[held]]
                for model,columns in COLS.items():
                    X,test,mean,sd=std[model]
                    beta=fit_gate(X,y[fit],ct[fit],score[fit])
                    value=np.clip(.5+test@beta,0.,1.)
                    arms[model+"_"+br][held]=value
                    rec[model+"_intercept"]=beta[0]
                    for k,v,m0,s0 in zip(columns,beta[1:],mean,sd):
                        rec[model+"_coef_"+k]=v
                        rec[model+"_mean_"+k]=m0
                        rec[model+"_sd_"+k]=s0
                rec["conflict_minus_agree"]=levels[1]-levels[0]
                records.append(rec)
            hits[held]+=1
            done+=1
            if done==1 or done%50==0 or done==len(set(pt)):
                tick("[2/6] 同折排除当前患者，拟合三分支及权重对照",done,len(set(pt)),start)
    check(np.all(hits==1) and len(records)==1110,"折外覆盖不完整")
    replay={}
    fields={}
    for m,v in arms.items():
        check(np.isfinite(v).all() and ((0<=v)&(v<=1)).all(),"权重越界 "+m)
        branch=m.split("_")[-1]
        fields["weight_"+m]=v
        fields["p_"+m]=np.clip(ct+v*(d["p_"+branch].to_numpy()-ct),0.,1.)
        if m.startswith(("global_fit_","gate_")):
            for k in ("p_"+m,"weight_"+m):
                replay[k]=float(np.max(np.abs(old[k].to_numpy()-fields[k])))
                check(replay[k]<=2e-9, "第19步复算失败 "+k)
            check(np.array_equal(fields["p_"+m]>=THRESHOLD,old["pred_"+m]),"第19步分类不同 "+m)
    for method in ARMS:
        p=fields["p_"+method] if "p_"+method in fields else d["p_"+method].to_numpy(float)
        check(np.isfinite(p).all() and np.all((0<=p)&(p<=1)),"无效概率 "+method)
        pred=(p>=THRESHOLD).astype(int)
        fields["pred_"+method]=pred
        fields["brier_"+method]=(p-y)**2
        fields["corrected_"+method]=((pred==y)&(d.ct_correct.to_numpy()==0)).astype(int)
        fields["harmed_"+method]=((pred!=y)&(d.ct_correct.to_numpy()==1)).astype(int)
    core=["patient_id","nodule_id","heldout_fold","label","ct_correct","consensus_vote",*BASE,
          "gap_vote","instability",*["p_"+m for m in ARMS[:4]]]
    d=pd.concat([d[core],pd.DataFrame(fields,index=d.index)],axis=1)
    audit=pd.DataFrame(records)
    check(not audit.duplicated(["branch","excluded_patient"]).any() and
          audit.groupby("excluded_patient").branch.nunique().eq(3).all(),"患者被重复评价")
    for col in ["heldout_fold","fit_patients","fit_nodules","agree_n","conflict_n","held_nodules"]:
        check(audit.groupby("excluded_patient")[col].nunique().eq(1).all(),"三分支训练布局不同 "+col)
    report.update(fits=len(records),patient_exclusions=done,patient_overlap=0,replay_max_error=max(replay.values()),
                  replay_errors=replay,conflicts=int(conflict.sum()),agreements=int((conflict==0).sum()),
                  fallback_groups=int(audit.agree_fallback.sum()+audit.conflict_fallback.sum()))
    return d,audit





# Step16 历史读写协议和文件名。可选项仅控制导出方式，不调模型。
COPY_ASSETS = False  # True 额外复制 20 份模型及 5 个检索库，需要约 4 GiB；默认用只读绝对路径与指纹。
WEIGHT_FILE = "last.pt"
STATE_KEY = "model_state_dict"
PREP_KEY, FIT_KEY, HELD_KEY, BANK_HASH_KEY = ["preprocessing","train_indices","heldout_indices","bank_sha256"]
BANK_VECS, BANK_TEXTURE = "ct_embedding", "retrieval_key"
CT_KEY = "image_hu"
MODEL_TABLE = "model_audit.csv"
normalize_query = normalized_rows



import time


def serial(value):
    """仅接受可精确记录的参数；拒绝把 NaN 当作可部署的权重。"""
    if isinstance(value,Path):
        return str(value)
    if isinstance(value,np.ndarray):
        return value.tolist()
    if isinstance(value,np.generic):
        return value.item()
    raise TypeError("不可序列化 "+str(type(value)))


def dump(path, payload):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload,ensure_ascii=False,indent=2,allow_nan=False,default=serial),encoding="utf-8")
    tmp.replace(path)


def track(report,file,expected=None):
    f=Path(file).resolve()
    check(f.is_file(),f"历史文件缺失 {f}")
    h=sha(f)
    if expected is not None:
        check(h.lower()==str(expected).lower(),f"历史文件指纹与原运行不同 {f}")
    check(report["input_sha256"].setdefault(str(f),h)==h,"同一输入多版本 "+str(f))
    return h


def keep(out,report,source,relative,expected):
    src=Path(source).resolve()
    h=track(report,src,expected)
    target=src
    if COPY_ASSETS:
        target=out/relative
        target.parent.mkdir(exist_ok=True,parents=True)
        shutil.copyfile(src,target)
        check(sha(target)==h,"复制后指纹异常 "+str(target))
    return dict(file=str(relative) if COPY_ASSETS else str(src),sha256=h)


def resolve_asset(directory,item):
    file=Path(item["file"])
    if not file.is_absolute():
        file=Path(directory)/file
    check(file.is_file() and sha(file)==item["sha256"],"模型或病例库已变动 "+str(file))
    return file


def probability_check(v,title):
    p=np.asarray(v,float)
    check(np.isfinite(p).all() and ((0<=p)&(p<=1)).all(), title+" 概率超界或无效")
    return p


def build_features(ct,vote,volume):
    p=probability_check(ct,"CT")
    u=probability_check(vote,"Top5")
    size=np.asarray(volume,dtype=np.float64)
    check(np.isfinite(size).all() and (size>0).all() and size.shape==p.shape==u.shape
          and p.ndim==1 and np.allclose(u*TOP_K,np.round(u*TOP_K),rtol=0,atol=1e-8),"门控输入异常")
    return np.column_stack((abs(p-.5),abs(u-.5),((p>=.5)!=(u>=.5)).astype(float),np.log(size)))


def freeze_params(d,fold):
    # 当前折的留出病例都由同一组未见过他们的基础网络生成。
    # 用这些 OOF 病例全部拟合一次，包括所有标准化统计量，只能应用于新患者。
    cover=np.flatnonzero(d.heldout_fold.to_numpy()==fold)
    raw=d[BASE].to_numpy(float)
    ct=d.p_ct_only.to_numpy(float)
    labels=d.label.to_numpy(float)
    flags=raw[:,2].astype(int)
    index_by_state=[cover[flags[cover]==state] for state in (0,1)]
    check(set(labels[cover])=={0,1} and all(len(z)>0 for z in index_by_state),
          f"折 {fold} 的标签或冲突组缺失")
    X,_,mu,sd=standardize(raw,cover,cover)
    check(np.isfinite(X).all() and np.all(sd>0),"标准化失败")
    package=dict(fold=int(fold),calibration_patients=int(d.patient_id.iloc[cover].nunique()),
                 calibration_nodules=len(cover),agree=len(index_by_state[0]),conflict=len(index_by_state[1]),
                 features=list(BASE),mean=mu.tolist(),sd=sd.tolist(),regularization=GATE_L2,branches={})
    flat=[]
    for br in BRANCHES:
        score=d["p_"+br].to_numpy(float)
        change=score-ct
        def fitted(idx):
            v=change[idx]
            denom=float(v@v)
            numerator=float(v@(labels[idx]-ct[idx]))
            value=float(np.clip(numerator/denom,0.,1.)) if denom>1e-14 else None
            return value,denom
        const,_=fitted(cover)
        check(const is not None,"CT 与参考模型完全相同，无法拟合全局权重")
        two={}
        for tag,group in zip(("agree","conflict"),index_by_state):
            val,den=fitted(group)
            check(val is not None, f"{br}/{fold}/{tag} 权重无法识别，禁止默认回退")
            two[tag]=val
            residual=labels[group]-ct[group]
            check(all(np.sum((residual-change[group]*val)**2)<=np.sum((residual-change[group]*x)**2)+1e-9
                      for x in (0.,.5,1.,const)), "两档权重未达到组内最小平方误差")
        beta=fit_gate(X,labels[cover],ct[cover],score[cover])
        # 用增广最小二乘独立复算第20步的正则线性解。
        A=X*change[cover,None]
        rhs=labels[cover]-ct[cover]-.5*change[cover]
        alt=np.linalg.lstsq(np.vstack([A,np.sqrt(GATE_L2)*np.eye(X.shape[1])]),
                            np.r_[rhs,np.zeros(X.shape[1])],rcond=None)[0]
        check(np.isfinite(beta).all() and np.allclose(beta,alt,atol=1e-9,rtol=0),"岭回归复算不一致")
        package["branches"][br]=dict(global_fit=const,two=two,gate_coef=beta.tolist())
        flat.append(dict(fold=int(fold),branch=br,fit_patients=package["calibration_patients"],
                         fit_nodules=len(cover),agree_n=package["agree"],conflict_n=package["conflict"],
                         weight_agree=two["agree"],weight_conflict=two["conflict"],global_fit=const,
                         gate_intercept=beta[0],**{"coef_"+k:v for k,v in zip(BASE,beta[1:])},
                         **{"mean_"+k:v for k,v in zip(BASE,mu)},**{"sd_"+k:v for k,v in zip(BASE,sd)}))
    return package,flat


def fuse_fold(package,probabilities,vote,volume_mm3):
    """单折推理，输入只有 4 组基础概率、五个参考病例的平均票、查询体积。无查询标签。"""
    check(package["features"]==BASE and set(package["branches"])==set(BRANCHES),"门控版本不同")
    ct=probability_check(probabilities["ct_only"],"ct_only")
    raw=build_features(ct,vote,volume_mm3)
    mean=np.asarray(package["mean"],float)
    scale=np.asarray(package["sd"],float)
    check(mean.shape==scale.shape==(4,) and np.all(scale>0) and np.isfinite(mean).all() and np.isfinite(scale).all(),
          "门控标准化参数异常")
    x=np.c_[np.ones(len(ct)),(raw-mean)/scale]
    ans=dict(ct_only=ct)
    for br in BRANCHES:
        pred=probability_check(probabilities[br],br)
        check(pred.shape==ct.shape,"分支长度不一致")
        lim=package["branches"][br]
        levels=lim["two"]
        adaptive=np.clip(.5+x@np.asarray(lim["gate_coef"],float),0.,1.)
        for policy,weight in (("two",np.where(raw[:,2]==1,levels["conflict"],levels["agree"])),
                              ("gate",adaptive),("global_fit",float(lim["global_fit"]))):
            ans[policy+"_"+br]=probability_check(ct+weight*(pred-ct),br)
    return ans


def fuse_five(bundle,base_probs,votes,volumes):
    """Step15-22 可复用。参数按 1..5 的折顺序排列。禁止对训练患者调用最终集成评价。"""
    check(len(bundle)==len(base_probs)==len(votes)==NFOLD and [p["fold"] for p in bundle]==list(FOLDS),
          "五折参数数量或顺序错误")
    per=[fuse_fold(pack,pr,vt,volumes) for pack,pr,vt in zip(bundle,base_probs,votes)]
    check(all(per[i][name].shape==per[0]["ct_only"].shape for i in range(NFOLD) for name in per[0]),
          "新病例折间数量异常")
    return {k:np.stack([r[k] for r in per]).mean(axis=0) for k in per[0]}


def check_coefficients(package,fold_rows):
    """回读 JSON，不依赖历史新门控输出或验证标签，重算训练折上的数学一致性。"""
    check(len(fold_rows)==package["calibration_nodules"] and fold_rows.patient_id.nunique()==package["calibration_patients"]
          and fold_rows.heldout_fold.eq(package["fold"]).all(),"参数来源异常")
    base={mode:fold_rows["p_"+mode].to_numpy() for mode in MODES}
    ans=fuse_fold(package,base,fold_rows.consensus_vote,fold_rows.volume_mm3)
    x=fold_rows[BASE].to_numpy(float)
    check(np.allclose(x.mean(0),package["mean"],rtol=0,atol=1e-10),"中心值无法回读")
    scale=x.std(axis=0)
    scale[scale<1e-10]=1.
    check(np.allclose(scale,package["sd"],atol=1e-10,rtol=0),"尺度无法回读")
    for br in BRANCHES:
        model=package["branches"][br]
        z=np.full(len(x),.5+model["gate_coef"][0])
        for i,k in enumerate(BASE):
            z+=(x[:,i]-package["mean"][i])/package["sd"][i]*model["gate_coef"][i+1]
        delta=base[br]-base["ct_only"]
        check(np.allclose(ans["gate_"+br],base["ct_only"]+np.clip(z,0,1)*delta,atol=1e-10,rtol=0),
              "门控回算不一致")
        for value,key in enumerate(("agree","conflict")):
            use=x[:,2]==value
            check(use.sum()==package[key] and np.allclose(ans["two_"+br][use],base["ct_only"][use]+
                  delta[use]*model["two"][key],atol=1e-10,rtol=0),"两档规则回算失败")


def preflight(report):
    """复算训练折近邻，核对 20 个末轮检查点及各自引用的检索库。"""
    global STEP9_RUN_DIR
    d,old19,old20,meta16=inputs(report)
    check(meta16["source_step9"],"第16步没有记录检索库")
    STEP9_RUN_DIR=Path(meta16["source_step9"])
    root16=Path(report["source"])
    model_table=root16/MODEL_TABLE
    track(report,model_table,meta16["output_sha256"][MODEL_TABLE])
    registry=read(model_table).set_index(["mode","fold"])
    check(len(registry)==20 and registry.index.is_unique,"历史权重清单异常")
    check(set(registry.index)=={(mode,f) for mode in MODES for f in FOLDS},"分支或折号异常")
    device_name=meta16["config"]["device"]
    use_amp=bool(meta16["config"]["amp_cuda"])
    config = {
        "architecture": ARCHITECTURE, "folds": NFOLD, "seed": SEED, "epochs_per_fold": EPOCHS,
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

    rows, training_hash = load_training_manifest()
    texture, columns, texture_file, texture_hash = load_texture_matrix(rows,training_hash)
    patient_list, patient_rows, y, folds = make_patient_folds(rows)
    people = np.asarray(patient_list)
    ids = np.asarray([r["nodule_id"] for r in rows])
    require(len(ids)==589 and len(patient_rows)==370 and int(y.sum())==285, "训练清单和历史样本不同")
    report.update(training_patients=len(patient_rows), training_nodules=len(rows), source_step9=str(STEP9_RUN_DIR))
    report["input_sha256"].update({str(SPLIT_DIR/"train.csv"):training_hash,str(texture_file):texture_hash})

    check(meta16["config"]["modes"]==list(MODES) and meta16["config"]["architecture"]==config["architecture"],
          "第16步分支或架构异常")
    check(set(d.nodule_id)==set(ids),"训练清单未对齐")
    d=d.set_index("nodule_id").loc[ids].reset_index()
    old19=old19.set_index("nodule_id").loc[ids].copy().reset_index()
    old20=old20.set_index("nodule_id").loc[ids].copy().reset_index()
    check(np.array_equal(people,d.patient_id) and np.array_equal(folds,d.heldout_fold)
          and np.array_equal(y,d.label),"训练清单与历史记录不符")
    check(d.volume_mm3.eq(np.asarray([float(case[CT_VOLUME_COLUMN]) for case in rows])).all(),
          "第17步与本次训练体积不匹配")
    print("[1/6] 复算第9步纹理标准化、近邻排序并核对所有训练库",flush=True)
    historical, previous, reference_links = read_step9_reference(rows,patient_rows,training_hash,texture_hash,config)
    plans = load_fixed_retrieval(rows,texture,columns,patient_list,y,folds,reference_links,previous[2])
    tokens = baseline_checks(report,historical,rows,y,folds,people,plans)

    for fp,digest in meta16["input_sha256"].items():
        if fp in report["input_sha256"]:
            check(report["input_sha256"][fp]==digest,"Step16 输入指纹不匹配 "+fp)
    check(len(tokens)==5,"参考库数量错误")
    for f in FOLDS:
        plan=plans[f]
        check(tokens[f]==meta16["bank_sha256"][str(f)],"训练参考库版本不一致")
        for mode in MODES:
            path=root16/mode/f"fold_{f:02d}"/WEIGHT_FILE
            row=registry.loc[(mode,f)]
            check(int(row.train_n)==int((folds!=f).sum()) and int(row.heldout_n)==int((folds==f).sum()),
                  "权重历史训练计数错误")
            track(report,path,row.checkpoint_sha256)
    report.update(bank_sha256=tokens,train_patients=len(set(people)),train_nodules=len(rows),
                  model_count=len(registry),source16=str(root16),input_columns=list(columns))
    return d,old19,old20,meta16,rows,texture,columns,people,y,folds,plans,registry



def load_network(file,entry,mode,fold,device):
    check(sha(file)==entry["sha256"],"模型哈希变化 "+str(file))
    # 仅安全读取纯权重和基本类型元数据；禁止反序列化任意模型对象。
    packet=torch.load(file,map_location="cpu",weights_only=True)
    check(packet["mode"]==mode and int(packet["epoch"])==EPOCHS and int(packet["fold"])==fold,
          "权重折号、架构或轮次不一致")
    network=new_model(mode,device)
    network.load_state_dict(packet[STATE_KEY],strict=True)
    network.eval()
    del packet[STATE_KEY]
    return network,packet


def verify_checkpoint(info,ref,fit,held,plan,bank_hash):
    check(np.array_equal(info[FIT_KEY],fit) and np.array_equal(info[HELD_KEY],held),"模型训练或留出索引不同")
    check(info[BANK_HASH_KEY]==bank_hash and Path(info["bank_path"]).resolve()==Path(plan["bank_path"]).resolve(),
          "原权重引用了不同检索库")
    check(info["config"]==ref["config"],"第16步权重和架构设置不一致")
    check(json.dumps(info[PREP_KEY],default=serial,sort_keys=True)==
          json.dumps(plan["preprocessing"],default=serial,sort_keys=True),"折内纹理缩放器不一致")


def read_reference(directory,entry):
    """单折固定参考库。只存训练库，不添加任何新的查询。"""
    file=resolve_asset(directory,entry["bank"])
    with np.load(file,allow_pickle=False) as archive:
        ids=archive["nodule_id"].astype(str)
        people=archive["patient_id"].astype(str)
        labels=archive["label"]
        emb=archive[BANK_VECS]
        keys=archive[BANK_TEXTURE]
    check(len(ids)==entry["bank_n"] and len(set(ids))==len(ids) and set(labels)=={0,1}
          and len(set(people))==entry["bank_patients"] and keys.shape[0]==len(ids)
          and np.isfinite(emb).all() and np.isfinite(keys).all() and emb.shape==(len(ids),512),
          "病例库结构或数值不正确")
    return ids,people,labels,emb,keys


def find_references(texture,preprocessing,keys,people,query_patients):
    # 先按余弦值排序；并列保留历史库的行序。每个查询只保留来自五名不同患者的结节。
    raw=np.asarray(texture,dtype=np.float64)
    check(raw.ndim==2 and len(raw)==len(query_patients) and np.isfinite(raw).all(),"单折查询特征不正确")
    query=normalize_query(apply_texture_transform(raw,preprocessing).numpy())
    check(not set(map(str.upper,map(str,query_patients)))&set(map(str.upper,map(str,people))),
          "外部查询包含参考库训练患者，已拦截")
    sim=np.clip(query@keys.T,-1.,1.)
    local=np.empty((len(raw),TOP_K),np.int64)
    for i,ranking in enumerate(np.argsort(-sim,axis=1,kind="stable")):
        selected=[]
        used=set()
        for candidate in ranking:
            person=people[candidate]
            if person in used:
                continue
            used.add(person)
            selected.append(int(candidate))
            if len(selected)==TOP_K:
                break
        check(len(selected)==TOP_K,"参考库患者不足")
        local[i]=selected
    return local,np.take_along_axis(sim,local,axis=1).astype(np.float32)


def check_full_history(d,old19,old20,report,out):
    log={}
    replayed,exclusions=fit_all(d.copy(),old19,log)
    check(len(exclusions)==1110 and len(replayed)==589,"旧门控交叉拟合未覆盖")
    diffs={}
    for arm in ARMS:
        for stem in (["p_","weight_"] if arm not in ARMS[:4] else ["p_"]):
            k=stem+arm
            err=float(np.max(np.abs(replayed[k].to_numpy()-old20[k].to_numpy())))
            check(err<2e-8,"复现第 20 步失败 "+k)
            diffs[k]=err
        check(np.array_equal(old20["pred_"+arm],replayed["pred_"+arm]),"历史分类有变化 "+arm)
    check(np.allclose(build_features(d.p_ct_only,d.consensus_vote,d.volume_mm3),d[BASE].to_numpy(float),
                      rtol=0,atol=1e-10),"历史查询的四项门控输入未复现")
    report.update(step20_max_error=max(diffs.values()),historical_replay_errors=diffs,excluded_fit_replays=len(exclusions))
    save(out,"historical_replay",[dict(field=k,max_error=v) for k,v in diffs.items()])
    return replayed


def replay_bases(d,rows,texture,people,y,folds,plans,registry,device,report,out):
    root16=Path(report["source16"])
    positions={r["nodule_id"]:q for q,r in enumerate(rows)}
    links=read(root16/"retrieval_neighbors.csv")
    links["index_q"]=links.query_nodule_id.map(positions)
    links=links.sort_values(["index_q","rank"])
    check(len(links)==len(rows)*TOP_K and np.array_equal(links.index_q,np.repeat(np.arange(len(rows)),TOP_K)),
          "训练近邻顺序或数量不同")
    embeddings=load_ct_dataset(rows)
    check(np.array_equal(embeddings.tensors[1].numpy(),y),"影像身份与标签错位")
    step16meta=read_json(root16/"audit.json")
    replay_rows=[]
    packages=[]
    exclusion=[]
    probs={k:np.full(len(rows),np.nan) for k in MODES}
    coverage=np.zeros((len(MODES),len(rows)),dtype=np.int8)
    vote=np.full(len(rows),np.nan)
    start=monotonic()
    for f in FOLDS:
        fit=np.flatnonzero(folds!=f)
        held=np.flatnonzero(folds==f)
        plan=plans[f]
        fold_name=f"fold_{f:02d}"
        folder=out/fold_name
        folder.mkdir(exist_ok=False)
        bankfile=Path(plan["bank_path"])
        bank_entry=keep(out,report,bankfile,Path(fold_name)/bankfile.name,report["bank_sha256"][f])
        entry=dict(fold=int(f),bank=bank_entry,bank_n=len(fit),bank_patients=len(set(people[fit])),
                   preprocessing=plan["preprocessing"],models={},bank_index_order="preserve_npz_order")
        ids,bank_pat,bank_y,vec,keys=read_reference(out,entry)
        check(np.array_equal(ids,d.nodule_id.iloc[fit].to_numpy()) and np.array_equal(bank_y,y[fit])
              and np.array_equal(people[fit],bank_pat) and np.array_equal(vec,plan["bank"]),
              "病例库的 CT 向量、身份或标签顺序不同")
        check(not set(people[held])&set(bank_pat),"校准患者出现在当前参考库")
        target=plan["neighbors"][held]
        new_idx,new_sim=find_references(texture[held],entry["preprocessing"],keys,bank_pat,people[held])
        check(np.array_equal(target,new_idx) and np.allclose(new_sim,plan["sim"][held],atol=2e-6,rtol=0),
              "单独查询复算近邻顺序不同；核查纹理标准化、BLAS 版本及余弦并列")
        vote[held]=bank_y[target].mean(1)
        check(np.allclose(vote[held],d.consensus_vote.iloc[held],atol=1e-9,rtol=0),"体素病例库票型变化")
        # 保持第16步的推理精度与留出顺序，采用未开启自动混合精度的推理。
        dataset=make_dataset(embeddings,plan,y,fit)
        loader=DataLoader(Subset(dataset,held.tolist()),batch_size=BATCH_SIZE,shuffle=False,
                          num_workers=0,pin_memory=device.type=="cuda")
        for idx,mode in enumerate(MODES):
            t=monotonic()
            file=root16/mode/fold_name/WEIGHT_FILE
            row=registry.loc[(mode,f)]
            spec=keep(out,report,file,Path(fold_name)/mode/WEIGHT_FILE,row.checkpoint_sha256)
            source=out/spec["file"] if COPY_ASSETS else Path(spec["file"])
            model,params=load_network(source,spec,mode,f,device)
            verify_checkpoint(params,step16meta,fit,held,plan,bank_entry["sha256"])
            observed,p,att,_=evaluate(model,loader,device)
            require(np.array_equal(observed,y[held]) and p.shape==(len(held),) and
                    att.shape==(len(held),TOP_K) and np.isfinite(att).all()
                    and (att>=0).all() and np.allclose(att.sum(1),float(mode!="ct_only"),rtol=0,atol=1e-6),
                    "标签、权重范围或模型输出结构错误")
            expected=d["p_"+mode].to_numpy()[held]
            err=float(np.max(np.abs(probability_check(p,mode)-expected)))
            old_weights=links["weight_"+mode].to_numpy(float).reshape(-1,TOP_K)[held]
            ew=float(np.max(np.abs(att-old_weights)))
            count=int(((p>=.5)!=(expected>=.5)).sum())
            check(err<=PROB_TOL and ew<=WEIGHT_TOL and count==0,
                  f"第{f}折 {mode} 历史预测未复现，概率误差 {err:.9g}，近邻权重误差 {ew:.9g}，分类改变 {count}。"
                  "请核对 PyTorch、CUDA/cuDNN、影像与权重，勿直接放宽容差")
            entry["models"][mode]=spec
            coverage[idx,held]+=1
            probs[mode][held]=p
            replay_rows.append(dict(fold=f,mode=mode,bank_n=len(fit),held_n=len(held),held_patients=len(set(people[held])),
                       probability_error=err,weight_error=ew,class_changes=count,patient_overlap=0,
                       checkpoint_sha256=spec["sha256"],bank_sha256=bank_entry["sha256"],seconds=monotonic()-t))
            tick(f"[3/6] 第 {f} 折 {mode} 概率及检索权重复算通过",len(replay_rows),20,start)
            del model,params
            if device.type=="cuda":
                torch.cuda.empty_cache()
        del dataset,loader
        for pid in sorted(set(people[held])):
            exclusion.append(dict(fold=f,patient_id=pid,calibration_n=int(sum(people[held]==pid)),
                                 in_bank=0,base_in_sample=0))
        dump(folder/"resources.json",entry)
        packages.append(entry)
        gc.collect()
    del embeddings
    check((coverage==1).all() and len(exclusion)==370 and len(replay_rows)==20,"历史留出重播覆盖失败")
    save(out,"model_replay",replay_rows)
    save(out,"calibration_patients",exclusion)
    oof=d[["patient_id","nodule_id","heldout_fold","label"]].copy()
    oof["consensus_vote"]=vote
    for m in MODES:
        oof["history_"+m]=d["p_"+m]
        oof["replayed_"+m]=probs[m]
        oof["abs_error_"+m]=abs(oof["replayed_"+m]-oof["history_"+m])
    save(out,"base_replay",oof)
    report.update(replayed_models=20,oof_predictions_checked=len(rows)*4,
                  oof_top5_checked=TOP_K*len(rows),max_base_error=max(t["probability_error"] for t in replay_rows),
                  max_neighbor_weight_error=max(t["weight_error"] for t in replay_rows),
                  classification_mismatches=sum(t["class_changes"] for t in replay_rows))
    return packages



def query_images(hu):
    # 后续新患者的统一输入转换。与第16步训练历史完全相同。
    x=np.asarray(hu)
    check(x.ndim==4 and len(x)>0 and x.shape[1:]==SHAPE_ZYX and x.dtype==np.float32 and np.isfinite(x).all(),
          "新查询必须为 N×64×64×64 的 float32 原始 HU")
    low,high=HU_WINDOW
    x=np.clip(x,low,high).astype(np.float32,copy=True)
    x-=low
    x*=2./(high-low)
    x-=1.
    return torch.from_numpy(x[:,None])


@torch.inference_mode()
def query_one_fold(directory,entry,images,texture,query_ids,device):
    """供 Step15-22 复用。不提供任何新病例标签，只接受已排除训练患者的查询。"""
    fold=entry["fold"]
    n=len(query_ids)
    check(n>0 and len(images)==n and len(texture)==n,"查询数不同")
    ids,patients,labels,bank,keys=read_reference(directory,entry)
    ref,sim=find_references(texture,entry["preprocessing"],keys,patients,query_ids)
    check(ref.shape==(n,TOP_K) and np.isfinite(sim).all(),"查询参考库错误")
    vote=labels[ref].mean(axis=1)
    result={}
    for mode in MODES:
        checkpoint=entry["models"][mode]
        network,metadata=load_network(resolve_asset(directory,checkpoint),checkpoint,mode,fold,device)
        check(metadata[BANK_HASH_KEY]==entry["bank"]["sha256"] and
              json.dumps(metadata[PREP_KEY],sort_keys=True,default=serial)==json.dumps(entry["preprocessing"],sort_keys=True),
              "模型资源清单不一致")
        blocks=[]
        for i in range(0,n,BATCH_SIZE):
            sl=slice(i,i+BATCH_SIZE)
            batch=(images[sl],torch.from_numpy(bank[ref[sl]]),torch.from_numpy(labels[ref[sl]]),torch.from_numpy(sim[sl]))
            logits,att=network(*(z.to(device) for z in batch))
            blocks.append(torch.sigmoid(logits.float()).cpu().numpy())
        result[mode]=probability_check(np.concatenate(blocks),mode)
        del network
    return result,vote,ids[ref]


def use_locked_bundle(directory,hu,feature_table,volume_mm3,patient_ids,device=None):
    """留给后续脚本调用。只接受新人；feature_table 为与原训练纹理相同的列名和顺序。
    hu 必须已按 Step2 重采样至 1mm 并在共识框中点裁出 64^3，体积为实测掩膜体素数。
    每折重新选邻居，先融合再平均。调用者仍须检查原始 study、series 和影像去重。
    """
    folder=Path(directory)
    history=read_json(folder/"audit.json")
    check(history["status"]=="passed" and history["experiment"]=="Step15-21","仅可调用审核通过的推理包")
    for item,digest in history["output_sha256"].items():
        check(sha(folder/item)==digest,"推理包内容变化 "+item)
    manifest=read_json(folder/"manifest.json")
    check(sha(__file__)==manifest["script_sha256"] and list(feature_table)==manifest["texture_columns"]
          and manifest["threshold"]==THRESHOLD and manifest["top_k"]==TOP_K
          and manifest["hu_window"]==list(HU_WINDOW) and manifest["temperature"]==TEMPERATURE,
          "脚本或输入纹理版本已变")
    query_ids=np.asarray([str(p).strip().upper() for p in patient_ids])
    known=set(read(folder/"training_roster.csv").patient_id.str.strip().str.upper())
    check(not known&set(query_ids) and len(query_ids)>0 and all(query_ids),"检出训练患者或空身份")
    images=query_images(hu)
    device=configure_device() if device is None else torch.device(device)
    feature_array=feature_table.to_numpy(np.float64)
    configs,outputs,votes,neighbors=[],[],[],[]
    for item in manifest["folds"]:
        base=read_json(folder/item["resources"])
        bundle=read_json(folder/item["fusion"])
        check(base["fold"]==bundle["fold"]==item["fold"],"折内资源号不符")
        pred,vt,nnids=query_one_fold(folder,base,images,feature_array,query_ids,device)
        configs.append(bundle)
        outputs.append(pred)
        votes.append(vt)
        neighbors.append(nnids)
    mean=fuse_five(configs,outputs,votes,np.asarray(volume_mm3,float))
    return dict(probabilities=mean,per_fold_raw=outputs,per_fold_unweighted_votes=votes,
                per_fold_neighbors=neighbors,per_fold_fused=[fuse_fold(b,p,v,volume_mm3)
                for b,p,v in zip(configs,outputs,votes)])


def export_parameters(out,d,packages,report):
    check(len(packages)==NFOLD and len(set(d.nodule_id))==len(d),"生成包病例清单异常")
    contract=dict(experiment="Step15-21",version=1,script_sha256=report["script_sha256"],
            feature_columns=BASE,texture_columns=report["input_columns"],
            top_k=TOP_K,temperature=TEMPERATURE,threshold=THRESHOLD,hu_window=list(HU_WINDOW),
            gate_penalty=GATE_L2,branches=list(BRANCHES),modes=list(MODES),shape_zyx=list(SHAPE_ZYX),
            ct_normalization="clip HU to hu_window, subtract low, multiply by 2/(high-low), subtract one",
            voxel_spacing_mm=[1,1,1],roi="Step2 consensus mask midpoint and resampled VOI, Step4 original texture",
            external_exclusion="Do not query any patient used in Step3/train.csv. Never add heldout queries to the bank.",
            retrieval="Training-only bank, standardized radiomics, L2 normalization, cosine descending stable order, "
                      "unique five reference patients. Use bank order for ties. Raw unweighted 5-label fraction drives ALL gates.",
            formula="CT and retrieval probability per fold. Features in order: abs(p_CT-0.5), abs(vote-0.5), "
                    "1[CT>=.5 XOR vote>=.5], ln(consensus mask volume mm^3). Weight refers to retrieval. "
                    "gate=clip(.5+[1,(features-mean)/sd] dot gate_coef,0,1). two=agree or conflict weight. "
                    "p_fold=CT+w*(retrieval-CT). Ensemble = average the 5 fused probabilities, threshold >=0.5.",
            proposed_outputs=["ct_only","two_uniform","two_attention","gate_attention"],
            additional_controls="Global constant and similarity options are stored separately. No selection using new cases.",
            model_source="Each fold: Step16 ct_only, uniform, similarity, attention. Same Step9 fixed bank with saved same-fold "
                         "Step8 CT embeddings. No Step5 or external CT replacement. Checkpoint order exactly as training.",
            protocol="Each export uses that fold's entire training OOF calibration set and no other fold. Per-patient historical "
                     "exclusion reproduces previous OOF only. Full-calibration predictions are never scored as new OOF.",
            truth="Radiologist low/high suspicion. No disease-confirmation claim.",
            copied_assets=bool(COPY_ASSETS),folds=[])
    fitting,summary,packages_back=[],[],[]
    for entry in packages:
        f=entry["fold"]
        root=f"fold_{f:02d}"
        path=out/root/"fusion.json"
        pack,rows=freeze_params(d,f)
        summary.extend(rows)
        subset=d[d.heldout_fold==f]
        for record in subset.itertuples():
            fitting.append(dict(fold=f,patient_id=record.patient_id,nodule_id=record.nodule_id,
                  in_fold_bank=0,base_model_saw_patient=0,used_for_gate_fit=1))
        dump(path,pack)
        back=read_json(path)
        check_coefficients(back,subset)
        packages_back.append(back)
        contract["folds"].append(dict(fold=f,fusion=root+"/fusion.json",resources=root+"/resources.json",
                                      fusion_sha256=sha(path),resources_sha256=sha(out/root/"resources.json")))
        print(f"[5/6] 第 {f} 折：{len(subset)} 个折外校准结节；一致 {pack['agree']}，冲突 {pack['conflict']}。",flush=True)
    save(out,"fusion_parameters",summary)
    membership=save(out,"fusion_calibration_membership",fitting)
    check(len(summary)==15 and len(membership)==589 and membership.nodule_id.nunique()==589
          and membership.groupby("patient_id").fold.nunique().eq(1).all(),"融合参数拟合病例不完整")
    # 对没有标签的人工输入独立验证先融合再平均的运算顺序。只核对代数，不计算训练内表现。
    rng=np.random.default_rng(SEED)
    probs=[{m:rng.uniform(0.,1.,12) for m in MODES} for _ in FOLDS]
    votes=[rng.integers(0,6,size=12)/5. for _ in FOLDS]
    volumes=np.exp(np.linspace(2.,9.,12))
    check(build_features(np.array([.5,.49999]),np.array([.4,.6]),np.array([1.,10.]))[:,2].tolist()==[1.,1.],
          "冲突比较边界不符合历史")
    result=fuse_five(packages_back,probs,votes,volumes)
    for k in result:
        direct=sum(fuse_fold(packages_back[i],probs[i],votes[i],volumes)[k] for i in range(NFOLD))/NFOLD
        check(np.allclose(result[k],direct,rtol=0,atol=1e-12),"五折融合方案有误")
    dump(out/"manifest.json",contract)
    report.update(fusion_parameter_files=5,fold_branch_coefficients=15,calibration_nodules=len(membership),
                  manifest_sha256=sha(out/"manifest.json"))
    return contract


def final_review(out,report,contract):
    loaded=read_json(out/"manifest.json")
    check(loaded==contract and len(loaded["folds"])==5 and len(read(out/"fusion_parameters.csv"))==15,
          "配置文件复核失败")
    seen=set()
    for entry in loaded["folds"]:
        for name in ("fusion","resources"):
            check(sha(out/entry[name])==entry[name+"_sha256"],"参数或资源在运行中变化")
        pkg=read_json(out/entry["resources"])
        check(set(pkg["models"])==set(MODES) and pkg["fold"]==entry["fold"],"模型未覆盖")
        for spec in (pkg["bank"],*pkg["models"].values()):
            seen.add(resolve_asset(out,spec))
    check(len(seen)==25,"需 20 个不同的权重及 5 个不同的库")
    for key,digest in report["input_sha256"].items():
        check(sha(key)==digest,"历史输入在运行期间发生变化 "+key)
    table=read(out/"model_replay.csv")
    detailed=read(out/"base_replay.csv")
    check(len(table)==20 and len(detailed)==589 and detailed.nodule_id.is_unique
          and len(read(out/"calibration_patients.csv"))==370,"基础复算回读异常")
    for mode in MODES:
        check(np.max(np.abs(detailed["history_"+mode]-detailed["replayed_"+mode]))<=PROB_TOL,
              "基础概率回读异常 "+mode)
    for f in FOLDS:
        check(len(detailed[detailed.heldout_fold==f])==int(table.loc[table.fold==f,"held_n"].iloc[0]),
              "留出折计数异常")


def main():
    global START
    START=monotonic()
    out=OUTPUT_ROOT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    report=dict(experiment="Step15-21",scope="train_only_preparation",status="running",
                script_sha256=sha(__file__),seed=SEED,threshold=THRESHOLD,gate_l2=GATE_L2,features_base=BASE,
                torch=str(torch.__version__),numpy=np.__version__,sklearn=sklearn.__version__,
                python=platform.python_version(),sha_check=True,full_precision_eval=True,copy_assets=bool(COPY_ASSETS),
                prediction_tolerance=PROB_TOL,weight_tolerance=WEIGHT_TOL,
                warnings="Training calibration only. Frozen weights and gate files for unseen patients. No model selection, "
                         "no validation/test inference. Step3/4 summaries, splits and aggregate audits are checked for consistency. "
                         "Does not retrain the Step8 encoder used to create historical Step9 banks. "
                         "Export does not validate the segmentation process or simulate an independent external cohort.")
    def audit():
        report["elapsed_seconds"]=round(monotonic()-START,3)
        dump(out/"audit.json",report)
    print(f"Step15-21 新目录 {out}。预计 GPU 2～12 分钟，CPU 可能更久。每阶段有进度。",flush=True)
    audit()
    try:
        device=configure_device()
        report["device"]=str(device)
        if device.type=="cuda":
            report["gpu"]=torch.cuda.get_device_name(device)
        else:
            print("当前仅检测到 CPU。历史为 CUDA，若数值复现失败请用原 GPU 和 torch 环境。",flush=True)
        if COPY_ASSETS:
            check(shutil.disk_usage(out).free>=4*1024**3,"启用复制模式请预留至少 4 GiB")
        print("[1/6] 只读核对训练清单、患者分折、历史审计及模型来源",flush=True)
        d,previous,ref,a16,rows,texture,columns,people,y,folds,plans,registry=preflight(report)
        audit()
        print("[2/6] 复原历史排除拟合，禁止把部署系数当作历史折外表现",flush=True)
        check_full_history(d,previous,ref,report,out)
        audit()
        print("[3/6] 检查 CT 哈希、20 个检查点、5 份标准化参数和 5 个库，逐折重播训练折外预测",flush=True)
        bank_info=replay_bases(d,rows,texture,people,y,folds,plans,registry,device,report,out)
        audit()
        print("[4/6] 固定训练成员和纹理列顺序，准备新患者的参考库指纹",flush=True)
        roster=["patient_id","study_uid","series_uid","nodule_id","image_sha256","volume_path","heldout_fold"]
        save(out,"training_roster",[dict(**{k:r[k] for k in roster[:-1]},heldout_fold=int(f)) for r,f in zip(rows,folds)])
        save(out,"feature_order",[dict(position=k+1,column=col) for k,col in enumerate(columns)])
        print("[5/6] 按已复现的历史 OOF 分数拟合每折一套部署系数，并复算闭式解",flush=True)
        manifest=export_parameters(out,d,bank_info,report)
        print("[6/6] 回读参数及资源；复检指纹，预计 5～60 秒",flush=True)
        copied=out/"step15_21_prepare_inference.py"
        shutil.copyfile(__file__,copied)
        check(sha(copied)==report["script_sha256"],"源代码备份不符")
        final_review(out,report,manifest)
        report.update(status="passed",ready_for_new_patients=True,output_sha256={
            str(p.relative_to(out)):sha(p) for p in out.rglob("*") if p.is_file() and p.name!="audit.json"})
        audit()
        check(read_json(out/"audit.json")["status"]=="passed","最终审计未回读")
        print("\n审核通过：20 个模型，5 个训练参考库，589 个结节每组各一次折外预测。")
        print(f"最大历史基础概率误差 {report['max_base_error']:.3g}，第20步复算误差 {report['step20_max_error']:.3g}。")
        print(f"已生成 5 套新患者融合参数。总耗时 {monotonic()-START:.1f} 秒。结果目录 {out}",flush=True)
    except BaseException:
        report.update(status="failed",ready_for_new_patients=False,error=traceback.format_exc())
        audit()
        print(f"审核失败。请查看 {out/'audit.json'}。失败目录禁止用于验证。",flush=True)
        raise


if __name__=="__main__":
    main()
