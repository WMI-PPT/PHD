r"""H1 第 10-1 步：TGRA 5 折 CT 检索，关闭注意力里的相似度偏置。

PyCharm 解释器：D:\conda-envs\torch\python.exe
复用第 10 步同一折的 CT 病例库和折外近邻，训练近邻从原 CT 向量复现。
配对比较第 10 步有偏置 CT 检索和第 11 步无偏置纹理检索。
结果保存到 H:\LIDC-IDRI-H1\step10-1\cv5\ct_no_bias 的时间戳目录。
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
    from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support, roc_auc_score, roc_curve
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
STEP10_RUN_DIR = ROOT / "step10" / "cv5" / "ct" / "20261223_203838_646631"
STEP11_RUN_DIR = ROOT / "step11" / "cv5" / "texture_no_bias" / "20261223_220244_529644"
OUTPUT_ROOT = ROOT / "step10-1" / f"cv{FOLDS}" / "ct_no_bias"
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
        # CT 余弦相似度只决定近邻名单，注意力分数由查询 CT 与近邻 CT 学得。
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


def bootstrap_intervals(labels, probability, prediction, patient_ids, estimate, references):
    patients, inverse = np.unique(patient_ids, return_inverse=True)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    results = []
    auc_differences = {name: [] for name in references}
    progress = Progress("[4/5] 按患者重采样计算 95% 置信区间", BOOTSTRAP_REPLICATES)
    for iteration in range(1, BOOTSTRAP_REPLICATES + 1):
        sampled = rng.integers(0, len(patients), size=len(patients))
        weights = np.bincount(sampled, minlength=len(patients))[inverse]
        # 只有当两个真实类别均被抽到时，才计算这一轮的 ROC-AUC。
        if weights[labels == 0].sum() and weights[labels == 1].sum():
            metrics = scores(labels, probability, prediction, weights)
            results.append([metrics[key] for key in estimate])
            for name, reference in references.items():
                reference_auc = roc_auc_score(labels, reference, sample_weight=weights)
                auc_differences[name].append(metrics["roc_auc"] - reference_auc)
        progress.update(iteration)
    if len(results) < math.ceil(0.95 * BOOTSTRAP_REPLICATES):
        raise ValueError("含两类标签的患者重采样次数不足，无法稳定输出预设置信区间")
    lower, upper = np.quantile(np.asarray(results), [0.025, 0.975], axis=0)
    metrics = [
        {"metric": name, "estimate": point, "ci95_low": float(lo), "ci95_high": float(hi)}
        for (name, point), lo, hi in zip(estimate.items(), lower, upper)
    ]
    comparisons = {}
    for name, reference in references.items():
        reference_auc = float(roc_auc_score(labels, reference))
        delta_low, delta_high = np.quantile(auc_differences[name], [0.025, 0.975])
        comparisons[name] = {
            "direction": f"step10-1_minus_{name}",
            "reference_oof_auc": reference_auc,
            "step10_1_oof_auc": estimate["roc_auc"],
            "auc_difference": estimate["roc_auc"] - reference_auc,
            "ci95_low": float(delta_low),
            "ci95_high": float(delta_high),
        }
    return metrics, len(results), comparisons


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


def read_reference(run_dir, expected_model, train_rows, patient_rows, training_hash, config):
    report = read_json(run_dir / "cv_summary.json")
    previous = report["config"]
    matched_settings = (
        "folds", "seed", "epochs_per_fold", "batch_size", "top_k", "temperature",
        "bank_encoder", "query_encoder", "bank_labels",
        "one_nodule_per_neighbor_patient", "optimizer", "learning_rate", "weight_decay", "loss",
        "threshold_M", "hu_window", "shape_zyx", "amp_cuda",
    )
    differing = [name for name in matched_settings if previous.get(name) != config[name]]
    if differing:
        raise ValueError(f"共同配置不一致 {run_dir}：{', '.join(differing)}")
    if (report["output_audit"] != "passed" or report["run_state"] != "finished"
            or report["source_split"] != "train"
            or any(previous.get(key) != value for key, value in expected_model.items())
            or report["oof_prediction_rows_verified"] != len(train_rows)
            or report["retrieved_heldout_links_verified"] != len(train_rows) * TOP_K
            or report["input"]["train_csv_sha256"] != training_hash):
        raise ValueError(f"参考运行的审核、模型设置或训练清单不一致：{run_dir}")
    fields, recorded = read_csv(run_dir / "patient_folds.csv")
    if fields != PATIENT_COLUMNS or recorded != [
            {name: str(row[name]) for name in PATIENT_COLUMNS} for row in patient_rows]:
        raise ValueError(f"患者分折与参考运行不一致：{run_dir}")
    fields, predictions = read_csv(run_dir / "oof_predictions.csv")
    lookup = {row["nodule_id"]: row for row in predictions}
    if (fields != PREDICTION_COLUMNS or len(lookup) != len(predictions)
            or lookup.keys() != {row["nodule_id"] for row in train_rows}):
        raise ValueError(f"参考运行折外预测包含重复或缺失结节：{run_dir}")
    fold_by_patient = {row["patient_id"]: row["heldout_fold"] for row in patient_rows}
    for row in train_rows:
        prior = lookup[row["nodule_id"]]
        patient = row["patient_id"].strip().upper()
        if (prior["label"] != row["label"] or prior["patient_id"] != row["patient_id"]
                or int(prior["heldout_fold"]) != fold_by_patient[patient]):
            raise ValueError(f"参考运行折外记录不匹配：{row['nodule_id']} | {run_dir}")
    probabilities = np.asarray([
        [float(lookup[row["nodule_id"]][name]) for row in train_rows]
        for name in ("probability_M", "step8_probability_M", "retrieval_vote_probability_M")
    ])
    # 全票同类时，源文件里的 float32 投票权重可能含有末位舍入误差。
    if not np.isfinite(probabilities).all() or np.any((probabilities < -1e-6) | (probabilities > 1 + 1e-6)):
        raise ValueError(f"参考运行折外概率包含无效值：{run_dir}")
    return report, probabilities


def training_neighbors(patients, fit_indices, bank_keys):
    bank_patients = patients[fit_indices]
    query_keys = np.zeros((len(patients), bank_keys.shape[1]), dtype=np.float32)
    query_keys[fit_indices] = bank_keys
    # 使用第 10 步的矩阵形状和稳定排序；留出近邻会直接从第 10 步记录载入。
    similarities = np.clip(query_keys @ bank_keys.T, -1.0, 1.0)
    ranked = np.argsort(-similarities[fit_indices], axis=1, kind="stable")
    neighbors = np.full((len(patients), TOP_K), -1, dtype=np.int64)
    for query, ranking in zip(fit_indices, ranked):
        used_patients = {patients[query]}
        chosen = []
        for bank_row in ranking:
            patient = bank_patients[bank_row]
            if patient in used_patients:
                continue
            used_patients.add(patient)
            chosen.append(bank_row)
            if len(chosen) == TOP_K:
                break
        if len(chosen) != TOP_K:
            raise ValueError(f"患者 {patients[query]} 的合格训练近邻不足 {TOP_K} 个")
        neighbors[query] = chosen
    return neighbors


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


def reuse_heldout_neighbors(records, neighbors, fit_indices, heldout_indices, nodule_ids, patient_ids, labels, votes):
    bank_rows = {nodule_ids[index]: pos for pos, index in enumerate(fit_indices)}
    if len(records) != len(heldout_indices) * TOP_K:
        raise ValueError("第 10 步本折近邻记录数与留出结节数量不一致")
    for i, link in enumerate(records):
        query_offset, rank = divmod(i, TOP_K)
        query = heldout_indices[query_offset]
        bank_row = bank_rows.get(link["neighbor_nodule_id"])
        if bank_row is None:
            raise ValueError("第 10 步记录的参考结节不在该折训练病例库")
        neighbor = fit_indices[bank_row]
        if (link["query_nodule_id"] != nodule_ids[query] or int(link["rank"]) != rank + 1
                or link["query_patient_id"] != patient_ids[query]
                or link["neighbor_patient_id"] != patient_ids[neighbor]
                or int(link["neighbor_label"]) != labels[neighbor]):
            raise ValueError(f"第 10 步近邻顺序或病例元数据错误：{nodule_ids[query]} 第 {rank + 1} 位")
        neighbors[query, rank] = bank_row
    chosen = fit_indices[neighbors]
    if (np.any(patient_ids[chosen] == patient_ids[:, None])
            or any(len(set(group)) != TOP_K for group in patient_ids[chosen])):
        raise ValueError("训练或留出检索发现同一患者的结节或重复参考患者")
    cosine = np.asarray([float(link["key_cosine_similarity"]) for link in records]).reshape(-1, TOP_K)
    weights = np.asarray([float(link["similarity_weight"]) for link in records]).reshape(-1, TOP_K)
    if not np.isfinite(cosine).all() or np.any(np.abs(cosine) > 1) or np.any(np.diff(cosine, axis=1) > 1e-6):
        raise ValueError("第 10 步记录的 CT 余弦相似度或排序无效")
    logits = cosine / TEMPERATURE
    expected_weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    expected_weights /= expected_weights.sum(axis=1, keepdims=True)
    if (not np.allclose(weights, expected_weights, rtol=0.0, atol=1e-6)
            or not np.allclose((weights * labels[chosen[heldout_indices]]).sum(axis=1), votes, rtol=0.0, atol=1e-6)):
        raise ValueError("第 10 步的近邻权重或投票基线与原记录不一致")


def load_fixed_retrieval(rows, patients, labels, folds, recorded_votes):
    patient_ids = np.asarray(patients)
    nodule_ids = np.asarray([row["nodule_id"] for row in rows])
    fields, records = read_csv(STEP10_RUN_DIR / "retrieval_neighbors.csv")
    if fields != NEIGHBOR_COLUMNS or len(records) != len(rows) * TOP_K:
        raise ValueError("第 10 步折外近邻文件的字段或记录数不一致")
    links_by_fold = {fold: [] for fold in range(1, FOLDS + 1)}
    for record in records:
        links_by_fold[int(record["heldout_fold"])].append(record)
    plans = {}
    progress = Progress("[2/5] 核对训练病例库并复用第 10 步 CT 近邻", FOLDS)
    for fold in range(1, FOLDS + 1):
        fit_mask = folds != fold
        fit_indices, heldout_indices = np.flatnonzero(fit_mask), np.flatnonzero(~fit_mask)
        relative = Path(f"fold_{fold:02d}") / "retrieval_bank.npz"
        bank_path = STEP10_RUN_DIR / relative
        with np.load(bank_path, allow_pickle=False) as stored:
            if (not np.array_equal(stored["nodule_id"], nodule_ids[fit_indices])
                    or not np.array_equal(stored["patient_id"], patient_ids[fit_indices])
                    or not np.array_equal(stored["label"], labels[fit_indices])):
                raise ValueError(f"第 {fold} 折病例库的结节、顺序或标签与训练折不一致")
            bank = stored["ct_embedding"]
            bank_keys = stored["retrieval_key"]
        if bank.shape != (len(fit_indices), 512) or bank.dtype != np.float32 or not np.isfinite(bank).all():
            raise ValueError(f"第 {fold} 折保存的 CT 表征无效")
        norms = np.linalg.norm(bank, axis=1, keepdims=True)
        if (bank_keys.shape != bank.shape or bank_keys.dtype != np.float32
                or not np.allclose(bank_keys, bank / np.maximum(norms, 1e-12), rtol=0.0, atol=1e-7)):
            raise ValueError(f"第 {fold} 折保存的 CT 检索向量无效")
        with np.load(STEP11_RUN_DIR / relative, allow_pickle=False) as texture_bank:
            expected = {"nodule_id": nodule_ids[fit_indices], "patient_id": patient_ids[fit_indices],
                        "label": labels[fit_indices], "ct_embedding": bank}
            if any(not np.array_equal(texture_bank[key], value) for key, value in expected.items()):
                raise ValueError(f"第 {fold} 折的 CT 病例库与第 11 步不一致")
        neighbors = training_neighbors(patient_ids, fit_indices, bank_keys)
        links, local_votes = links_by_fold[fold], recorded_votes[heldout_indices]
        reuse_heldout_neighbors(
            links, neighbors, fit_indices, heldout_indices, nodule_ids, patient_ids, labels, local_votes,
        )
        plans[fold] = {
            "bank_path": str(bank_path), "bank": bank, "bank_keys": bank_keys, "neighbors": neighbors,
            "links": links, "votes": local_votes,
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
            "reference_checkpoint": reference_checkpoints[fold], "step10_bank": plan["bank_path"],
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
            "step10_bank": plan["bank_path"], "step10_heldout_links_reused": len(plan["links"]),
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
             title=f"TGRA (CT retrieval, no similarity bias) | {FOLDS}-fold ROC")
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
    linked_patients = {nodule: set() for nodule in by_id}
    for link in links:
        nodule_id = link["query_nodule_id"]
        query, fold = by_id[nodule_id]
        retrieved, retrieval_fold = by_id[link["neighbor_nodule_id"]]
        query_patient = query["patient_id"].strip().upper()
        neighbor_patient = retrieved["patient_id"].strip().upper()
        if (fold != int(link["heldout_fold"]) or fold == retrieval_fold
                or query_patient != link["query_patient_id"] or neighbor_patient != link["neighbor_patient_id"]
                or query_patient == neighbor_patient or neighbor_patient in linked_patients[nodule_id]
                or int(link["rank"]) != counted[nodule_id] + 1
                or retrieved["label"] != link["neighbor_label"]):
            raise ValueError("折外检索审计表发现非训练来源或同患者病例")
        counted[nodule_id] += 1
        linked_patients[nodule_id].add(neighbor_patient)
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
        raise SystemExit("检索投票温度必须是有限正数，TOP_K 必须为正。")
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
            "batch_size": BATCH_SIZE, "retrieval_mode": "ct", "top_k": TOP_K, "temperature": TEMPERATURE,
            "retrieval_key": "frozen_step8_ct_embedding", "temperature_used_for": "retrieval_vote_only",
            "bank_encoder": "frozen_step8_same_fold", "query_encoder": "new_trainable_ct_resnet18",
            "bank_labels": "training_only_B_M_one_hot", "attention": "residual_without_similarity_bias",
            "inference_input": "ct",
            "one_nodule_per_neighbor_patient": True,
            "optimizer": "AdamW", "learning_rate": LEARNING_RATE, "weight_decay": WEIGHT_DECAY,
            "loss": "BCEWithLogitsLoss", "threshold_M": THRESHOLD_M, "hu_window": list(HU_WINDOW),
            "shape_zyx": list(SHAPE_ZYX), "device": device_name, "amp_cuda": use_amp,
            "versions": {"torch": str(torch.__version__), "numpy": np.__version__, "scikit_learn": sklearn.__version__},
        }
        summary["config"] = config
        print(f"结果目录 {output}", flush=True)
        print(f"设备 {device_name} | {FOLDS} 折、每折 {EPOCHS} 轮 | 固定 CT 近邻 K={TOP_K} | 注意力相似度偏置已关闭",
              flush=True)
        print("[1/5] 核对训练清单和 CT", flush=True)
        rows, training_hash = load_training_manifest()
        ct_dataset = load_ct_dataset(rows)
        patients, patient_rows, labels, folds = make_patient_folds(rows)
        print("[2/5] 核对第 10 步和第 11 步患者分折、配置与折外清单", flush=True)
        step10_report, step10_predictions = read_reference(
            STEP10_RUN_DIR,
            {"retrieval_mode": "ct", "architecture": "ct_resnet18_tgra_residual_cross_attention",
             "attention": "residual_with_similarity_bias", "retrieval_key": "frozen_step8_ct_embedding"},
            rows, patient_rows, training_hash, config,
        )
        step11_report, step11_predictions = read_reference(
            STEP11_RUN_DIR,
            {"retrieval_mode": "texture", "architecture": ARCHITECTURE,
             "attention": config["attention"], "retrieval_key": "fold_standardized_3d_radiomics"},
            rows, patient_rows, training_hash, config,
        )
        step10_prob, reference_prob, step10_votes = step10_predictions
        if (not np.array_equal(reference_prob, step11_predictions[1])
                or step10_report["input"]["guided_reference"] != step11_report["input"]["guided_reference"]):
            raise ValueError("第 10 步和第 11 步的第 8 步参考结果不一致")
        references = {"step10": step10_prob, "step11": step11_predictions[0]}
        reference_checkpoints = {
            entry["fold"]: entry["reference_checkpoint"] for entry in step10_report["retrieval_audits"]
        }
        fixed_retrieval = load_fixed_retrieval(rows, patients, labels, folds, step10_votes)
        print(f"[2/5] {FOLDS} 折病例库核对通过，固定第 10 步 {len(rows) * TOP_K} 条留出近邻，"
              f"参考运行用时 {duration(step10_report['elapsed_seconds'])}",
              flush=True)
        summary["input"] = {
            "training_patients": len(patient_rows), "training_nodules": len(rows),
            "train_csv": str(SPLIT_DIR / "train.csv"), "train_csv_sha256": training_hash,
            "guided_reference": step10_report["input"]["guided_reference"],
            "step10_reference": str(STEP10_RUN_DIR),
            "step11_reference": str(STEP11_RUN_DIR),
        }
        write_csv(output / "patient_folds.csv", PATIENT_COLUMNS, patient_rows)
        write_json(summary_path, summary)
        probability, votes, fold_results, neighbors, audits = run_folds(
            rows, ct_dataset, patients, labels, folds, fixed_retrieval, reference_checkpoints,
            device, use_amp, config, output,
        )
        predictions = (probability >= THRESHOLD_M).astype(np.int64)
        pooled = scores(labels, probability, predictions)
        metrics, valid_bootstrap, comparisons = bootstrap_intervals(
            labels, probability, predictions, patients, pooled, references,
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
        if sha256_file(SPLIT_DIR / "train.csv") != training_hash:
            raise ValueError("源训练清单在运行中发生变化")
        summary.update(
            run_state="finished", output_audit="passed", oof_prediction_rows_verified=len(oof),
            retrieved_heldout_links_verified=len(neighbors), retrieval_audits=audits,
            oof_metrics=metrics, fold_metrics=fold_results,
            step10_heldout_links_reused=sum(entry["step10_heldout_links_reused"] for entry in audits),
            paired_auc_vs_step10=comparisons["step10"], paired_auc_vs_step11=comparisons["step11"],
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
    for step in (10, 11):
        comparison = comparisons[f"step{step}"]
        print(f"AUC 差值（第 10-1 步减第 {step} 步） {comparison['auc_difference']:+.4f} "
              f"配对 95% CI [{comparison['ci95_low']:+.4f}, {comparison['ci95_high']:+.4f}]", flush=True)
    print(f"TGRA {FOLDS} 折审核通过，{len(oof)} 条折外预测，{len(neighbors)} 条检索记录。"
          f"总用时 {duration(summary['elapsed_seconds'])}。", flush=True)
    print(f"输出目录 {output}", flush=True)


if __name__ == "__main__":
    main()
