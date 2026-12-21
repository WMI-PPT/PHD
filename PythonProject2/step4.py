r"""Extract and audit H1 nodule textures with PyRadiomics 3.1.0.

PyCharm interpreter: D:\conda-envs\pyrad39\python.exe
Run MODE = "pilot" first. After reviewing its audit, use MODE = "full".
The step 2 VOIs and step 3 split manifests are read-only inputs.
"""

import csv
import hashlib
import json
import logging
import math
import platform
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic
from zipfile import BadZipFile

try:
    import numpy as np
    import SimpleITK as sitk
    import radiomics
    from radiomics import featureextractor
except ImportError as exc:
    raise SystemExit(
        "缺少纹理提取依赖。请在 PyCharm 选择 D:\\conda-envs\\pyrad39\\python.exe。"
        f" 原始错误：{exc}"
    ) from exc


MODE = "pilot"  # pilot：试提取训练集 20 例。full：按已审核的划分提取全部结节。
PILOT_NODULES = 20
EXPERIMENT_ROOT = Path(r"H:\LIDC-IDRI-H1")
SPLIT_DIR = EXPERIMENT_ROOT / "step3_random"
OUTPUT_ROOT = EXPERIMENT_ROOT / "step4_radiomics"
SPLITS = ("train", "val", "test")
FEATURE_COUNTS = {"glcm": 24, "glrlm": 16, "glszm": 16}
SETTINGS = {
    "label": 1,
    "force2D": False,
    "minimumROIDimensions": 3,
    "binWidth": 25.0,
    "distances": [1],
    "symmetricalGLCM": True,
    "weightingNorm": None,
    "normalize": False,
    "resampledPixelSpacing": None,
    "resegmentRange": None,
    "additionalInfo": False,
}
IDENTITY = ("patient_id", "nodule_id", "study_uid", "series_uid", "label")
METADATA = ("split", *IDENTITY, "qc_flags", "volume_path")
QC_FIELDS = (*METADATA, "status", "mask_voxels", "mask_extent_zyx", "features_written", "detail")
CASE_ERRORS = (OSError, EOFError, ValueError, RuntimeError, TypeError, KeyError, BadZipFile)


def duration(seconds):
    hours, seconds = divmod(round(seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def progress(items, name):
    total = len(items)
    started = last_report = monotonic()
    print(f"{name} 开始，共 {total} 例", flush=True)
    for done, item in enumerate(items, start=1):
        yield item
        now = monotonic()
        if done == 1 or done == total or now - last_report >= 5:
            elapsed = now - started
            remaining = elapsed * (total - done) / done
            print(f"{name} {done}/{total}（{done / total:.1%}），"
                  f"已用 {duration(elapsed)}，预计本阶段剩余 {duration(remaining)}", flush=True)
            last_report = now


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = tuple(reader.fieldnames or ())
        rows = list(reader)
    if not fields or len(fields) != len(set(fields)) or any(None in row or None in row.values() for row in rows):
        raise ValueError(f"CSV 缺少列名或存在格式错误：{path}")
    return fields, rows


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def array_hash(array):
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def load_split():
    summary = read_json(SPLIT_DIR / "split_summary.json")
    audit = read_json(SPLIT_DIR / "leakage_audit.json")
    checked_keys = ("patient_id", "study_uid", "series_uid", "nodule_id",
                    "volume_path", "qc_image_path", "image_sha256")
    if (summary["status"] != "passed" or summary["split_method"] != "simple_random_patient_shuffle"
            or summary["seed"] != 42 or audit["status"] != "passed"
            or any(audit["cross_split_counts"].get(key) != 0 for key in checked_keys)):
        raise ValueError("第 3 步的随机划分审核未通过或版本不一致")

    csv_names = ["nodules_split.csv", *(f"{split}.csv" for split in SPLITS)]
    input_hashes = {name: file_hash(SPLIT_DIR / name) for name in csv_names}
    _, combined = read_csv(SPLIT_DIR / "nodules_split.csv")
    reference = {row["nodule_id"]: row for row in combined}
    all_rows = {}
    patient_split = {}
    for split in SPLITS:
        fields, rows = read_csv(SPLIT_DIR / f"{split}.csv")
        required = {*METADATA, "image_sha256", "mask_sha256", "resampled_mask_voxels", "output_audit"}
        if not required.issubset(fields):
            raise ValueError(f"{split}.csv 缺少第 3 步清单字段")
        if len(rows) != summary["splits"][split]["nodules"]:
            raise ValueError(f"{split}.csv 的结节数与第 3 步汇总不同")
        for row in rows:
            patient = row["patient_id"].strip().upper()
            nodule = row["nodule_id"]
            if patient_split.setdefault(patient, split) != split:
                raise ValueError(f"患者跨集合：{patient}")
            if (not patient or not nodule or row["split"] != split or nodule in all_rows
                    or row != reference.get(nodule) or row["label"] not in {"0", "1"}
                    or row["output_audit"] != "passed"):
                raise ValueError(f"结节的集合、标签、重复或来源核对失败：{nodule}")
            all_rows[nodule] = row
    if (len(all_rows) != len(combined) or all_rows.keys() != reference.keys()
            or len(all_rows) != summary["nodules_total"] or len(all_rows) != audit["npz_files_verified"]
            or len(patient_split) != summary["patients_total"]):
        raise ValueError("第 3 步清单覆盖的患者或结节数与审核记录不同")
    return list(all_rows.values()), input_hashes


def choose_cases(rows, limit):
    """Cover a range of mask sizes and include flagged examples when available."""
    ordered = sorted(rows, key=lambda row: (int(row["resampled_mask_voxels"]), row["nodule_id"]))
    if len(ordered) <= limit:
        return ordered
    flagged = [row for row in ordered if row["qc_flags"]][:min(2, limit // 4)]
    flagged_ids = {row["nodule_id"] for row in flagged}
    others = [row for row in ordered if row["nodule_id"] not in flagged_ids]
    count = limit - len(flagged)
    indices = [i * (len(others) - 1) // max(1, count - 1) for i in range(count)]
    return sorted([*flagged, *(others[index] for index in indices)], key=lambda row: row["nodule_id"])


def make_extractor():
    radiomics.setVerbosity(logging.ERROR)
    extractor = featureextractor.RadiomicsFeatureExtractor(**SETTINGS)
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.disableAllFeatures()
    columns = []
    classes = radiomics.getFeatureClasses()
    for family, expected in FEATURE_COUNTS.items():
        names = sorted(name for name, deprecated in classes[family].getFeatureNames().items() if not deprecated)
        if len(names) != expected:
            raise ValueError(f"{family} 有 {len(names)} 个启用特征，期望 {expected}。请检查 PyRadiomics 版本。")
        extractor.enableFeaturesByName(**{family: names})
        columns.extend(f"original_{family}_{name}" for name in names)
    return extractor, tuple(columns)


def calculate(extractor, columns, image, mask):
    result = extractor.execute(image, mask, voxelBased=False)
    if set(result) != set(columns):
        missing = sorted(set(columns) - set(result))
        extra = sorted(set(result) - set(columns))
        raise ValueError(f"特征列不符。缺少 {missing}，多出 {extra}。")
    features = {key: float(result[key]) for key in columns}
    invalid = [key for key, value in features.items() if not math.isfinite(value)]
    if invalid:
        raise ValueError(f"存在 NaN 或 Inf：{invalid}")
    return features


def verify_known_texture(extractor, columns):
    # 5x5x5 的均匀立方体，周围背景刻意用另一种 HU。
    array = np.full((9, 9, 9), -900, dtype=np.float32)
    roi = np.zeros(array.shape, dtype=np.uint8)
    roi[2:7, 2:7, 2:7] = 1
    array[roi == 1] = -100
    values = calculate(extractor, columns, sitk.GetImageFromArray(array), sitk.GetImageFromArray(roi))
    expected = {
        "original_glcm_Contrast": 0.0,
        "original_glcm_JointEnergy": 1.0,
        "original_glrlm_GrayLevelVariance": 0.0,
        "original_glszm_ZonePercentage": 1.0 / 125,
    }
    for name, value in expected.items():
        if not math.isclose(values[name], value, rel_tol=1e-10, abs_tol=1e-12):
            raise ValueError(f"已知纹理自检失败：{name} 得到 {values[name]}，预期 {value}")
    # 每张切片内部均匀，但相邻切片相差一个灰度箱。
    # 3D 距离 1 的 13 个对称方向中，9 个跨切片，因此平均 Contrast 为 9/13。
    array[3:7:2, 2:7, 2:7] = -75
    alternating = calculate(extractor, columns, sitk.GetImageFromArray(array), sitk.GetImageFromArray(roi))
    cross_slice_contrast = alternating["original_glcm_Contrast"]
    if not math.isclose(cross_slice_contrast, 9.0 / 13.0, rel_tol=1e-10, abs_tol=1e-12):
        raise ValueError(f"跨切片 3D 纹理自检失败：Contrast 为 {cross_slice_contrast}，预期 9/13")
    return {"uniform_mask": {name: values[name] for name in expected},
            "alternating_slice_glcm_contrast": cross_slice_contrast}


def load_voi(row):
    with np.load(row["volume_path"], allow_pickle=False) as archive:
        for key in IDENTITY:
            if str(archive[key].item()) != row[key]:
                raise ValueError(f"VOI 和清单的 {key} 不一致")
        if str(archive["array_order"].item()) != "zyx":
            raise ValueError("VOI 数组轴顺序应为 zyx")
        ct = archive["image_hu"]
        roi = archive["mask"]
        spacing = archive["spacing_xyz_mm"]
        origin = archive["origin_lps_mm"]
        direction = archive["direction_lps"]
    if ct.shape != (64, 64, 64) or roi.shape != ct.shape or ct.dtype != np.float32 or not np.isfinite(ct).all():
        raise ValueError("CT 或掩膜尺寸、HU 数据类型或数值不正确")
    if roi.dtype != np.uint8 or not np.isin(roi, (0, 1)).all():
        raise ValueError("掩膜必须是 0/1 的 uint8 数组")
    if array_hash(ct) != row["image_sha256"] or array_hash(roi) != row["mask_sha256"]:
        raise ValueError("CT 或掩膜哈希与第 2 步审核记录不符")
    locations = np.argwhere(roi)
    count = len(locations)
    if count == 0 or count != int(row["resampled_mask_voxels"]):
        raise ValueError("掩膜为空或体素数与清单不一致")
    extent = locations.max(axis=0) - locations.min(axis=0) + 1
    if min(extent) < 2:
        raise ValueError("掩膜在至少一个轴上只有一个体素厚，无法按三维 ROI 提取")
    if (spacing.shape != (3,) or not np.allclose(spacing, [1.0, 1.0, 1.0], rtol=0, atol=1e-6)
            or origin.shape != (3,) or not np.isfinite(origin).all()
            or direction.shape != (3, 3) or not np.allclose(direction.T @ direction, np.eye(3), atol=1e-5)):
        raise ValueError("VOI 体素间距、原点或方向矩阵不正确")
    image = sitk.GetImageFromArray(ct)
    image.SetSpacing(tuple(float(x) for x in spacing))
    image.SetOrigin(tuple(float(x) for x in origin))
    image.SetDirection(tuple(float(x) for x in direction.ravel()))
    mask = sitk.GetImageFromArray(roi)
    mask.CopyInformation(image)
    return image, mask, count, tuple(int(x) for x in extent)


def extract_cases(rows, extractor, columns):
    features = {}
    qc = []
    for row in progress(rows, "[3/4] 提取 3D 纹理"):
        metadata = {key: row[key] for key in METADATA}
        record = dict(metadata, status="failed", mask_voxels="", mask_extent_zyx="", features_written=0, detail="")
        try:
            image, mask, count, extent = load_voi(row)
            record.update(mask_voxels=count, mask_extent_zyx="x".join(map(str, extent)))
            values = calculate(extractor, columns, image, mask)
            features[row["nodule_id"]] = {**metadata, **values}
            record.update(status="passed", features_written=len(values))
        except CASE_ERRORS as exc:
            record["detail"] = f"{type(exc).__name__}: {exc}"
            print(f"提取失败 {row['nodule_id']} | {record['detail']}", flush=True)
        qc.append(record)
    return features, qc


def verify_table(path, columns, expected):
    fields, rows = read_csv(path)
    if fields != (*METADATA, *columns):
        raise ValueError(f"{path.name} 的表头和预设的 56 列纹理特征不一致")
    by_id = {row["nodule_id"]: row for row in rows}
    if len(by_id) != len(rows) or by_id.keys() != expected.keys():
        raise ValueError(f"{path.name} 有结节遗漏、重复或集合归属错误")
    for nodule, row in by_id.items():
        source = expected[nodule]
        if any(row[key] != source[key] for key in METADATA):
            raise ValueError(f"{path.name} 的结节元数据不符：{nodule}")
        for feature in columns:
            value = float(row[feature])
            if not math.isfinite(value) or value != source[feature]:
                raise ValueError(f"{path.name} 回读数值错误：{nodule} / {feature}")
    return by_id


def verify_reextraction(rows, written, extractor, columns):
    max_difference = 0.0
    for row in progress(rows, "[4/4] 从 VOI 和掩膜复算 56 项特征"):
        nodule = row["nodule_id"]
        image, mask, _, _ = load_voi(row)
        fresh = calculate(extractor, columns, image, mask)
        # 改写掩膜外的 HU，掩膜内纹理应保持一致。
        background_changed = sitk.GetArrayFromImage(image)
        background_changed[sitk.GetArrayViewFromImage(mask) == 0] = 750.0
        modified = sitk.GetImageFromArray(background_changed)
        modified.CopyInformation(image)
        masked = calculate(extractor, columns, modified, mask)
        for feature in columns:
            saved = float(written[nodule][feature])
            for value in (fresh[feature], masked[feature]):
                difference = abs(saved - value)
                max_difference = max(max_difference, difference)
                if not math.isclose(saved, value, rel_tol=1e-10, abs_tol=1e-10):
                    raise ValueError(f"原始 VOI 复算或掩膜外背景测试数值不一致：{nodule} / {feature}")
    return max_difference


def main():
    if MODE not in {"pilot", "full"} or PILOT_NODULES < 1:
        raise SystemExit('MODE 必须是 "pilot" 或 "full"，且 PILOT_NODULES 必须为正。')
    start = monotonic()
    output = OUTPUT_ROOT / MODE
    output.mkdir(parents=True, exist_ok=True)
    audit_path = output / "radiomics_audit.json"
    audit = {"status": "in_progress", "mode": MODE}
    write_json(audit_path, audit)
    try:
        print("[1/4] 读取并检查第 3 步患者级随机划分", flush=True)
        all_rows, input_hashes = load_split()
        rows = choose_cases([row for row in all_rows if row["split"] == "train"], PILOT_NODULES) if MODE == "pilot" else all_rows
        if not rows:
            raise ValueError("没有可提取的结节")
        audit.update(expected_nodules=len(rows), feature_counts=FEATURE_COUNTS)
        print("[2/4] 初始化 Original 3D 提取器并核对已知纹理", flush=True)
        extractor, columns = make_extractor()
        audit["expected_features_per_nodule"] = len(columns)
        versions = {"python": platform.python_version(), "numpy": np.__version__,
                    "SimpleITK": sitk.Version_VersionString(), "PyRadiomics": radiomics.__version__}
        write_json(output / "radiomics_config.json", {
            "mode": MODE, "software": versions, "input_directory": str(SPLIT_DIR),
            "input_csv_sha256": input_hashes, "image_types": ["Original"], "settings": SETTINGS,
            "intensity_input": "Step 2 HU as stored, without additional clipping or scaling",
            "feature_counts": FEATURE_COUNTS, "feature_columns": list(columns),
        })
        audit["synthetic_reference_values"] = verify_known_texture(extractor, columns)
        features, qc = extract_cases(rows, extractor, columns)
        write_csv(output / "radiomics_qc.csv", QC_FIELDS, qc)
        _, qc_readback = read_csv(output / "radiomics_qc.csv")
        if qc_readback != [{key: str(record[key]) for key in QC_FIELDS} for record in qc]:
            raise ValueError("质控明细回读与提取记录不一致")
        audit.update(extracted_nodules=len(features), failed_nodules=len(rows) - len(features),
                     split_counts=dict(Counter(record["split"] for record in features.values())))
        if len(features) != len(rows):
            raise ValueError("有结节提取失败，具体 ID 和原因见 radiomics_qc.csv")

        print("[4/4] 写入临时特征 CSV 并回读核对", flush=True)
        files = {"radiomics_features.csv": features}
        if MODE == "full":
            for split in SPLITS:
                files[f"{split}_features.csv"] = {key: row for key, row in features.items() if row["split"] == split}
        with TemporaryDirectory(prefix="feature-audit-", dir=output) as temp:
            directory = Path(temp)
            verified = {}
            for name, expected in files.items():
                write_csv(directory / name, (*METADATA, *columns), expected.values())
                verified[name] = verify_table(directory / name, columns, expected)
            audit["csv_nodules_verified"] = len(verified["radiomics_features.csv"])
            audit["csv_files_verified"] = list(verified)
            samples = rows if MODE == "pilot" else [
                row for split in SPLITS for row in choose_cases([r for r in rows if r["split"] == split], 4)
            ]
            audit["reextraction_max_absolute_difference"] = verify_reextraction(
                samples, verified["radiomics_features.csv"], extractor, columns
            )
            audit["reextraction_checked_nodules"] = len(samples)
            audit["background_perturbation_checked_nodules"] = len(samples)
            audit["reextraction_nodule_ids"] = [row["nodule_id"] for row in samples]
            if any(file_hash(SPLIT_DIR / name) != checksum for name, checksum in input_hashes.items()):
                raise ValueError("第 3 步源清单在运行中发生变化")
            for name in files:
                (directory / name).replace(output / name)
        audit["status"] = "passed"
    except CASE_ERRORS as exc:
        audit.update(status="failed", detail=f"{type(exc).__name__}: {exc}")
        audit["elapsed_seconds"] = round(monotonic() - start, 2)
        write_json(audit_path, audit)
        raise SystemExit(f"提取或审核失败。{audit['detail']}。报告：{audit_path}") from exc
    audit["elapsed_seconds"] = round(monotonic() - start, 2)
    write_json(audit_path, audit)
    print(f"审核通过。{len(rows)}/{len(rows)} 个结节，每例 {len(columns)} 个有限纹理值。"
          f"抽查复算 {len(samples)} 例。总用时 {duration(audit['elapsed_seconds'])}。", flush=True)
    print(f"输出目录 {output}", flush=True)


if __name__ == "__main__":
    main()
