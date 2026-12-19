"""Create and audit one patient-level train/validation/test assignment for H1.

Run with the same PyCharm interpreter used for step 2. Requires NumPy.
Only CSV and JSON manifests are written. CT and mask volumes stay in step 2.
"""

import csv
import json
import os
import random
from collections import Counter, defaultdict
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from time import monotonic
from zipfile import BadZipFile

import numpy as np


EXPERIMENT_ROOT = Path(r"H:\LIDC-IDRI-H1")
H1_MANIFEST = EXPERIMENT_ROOT / "step1" / "nodules_h1.csv"
VOI_MANIFEST = EXPERIMENT_ROOT / "step2" / "main" / "voi_inventory.csv"
VOI_SUMMARY = VOI_MANIFEST.with_name("summary.json")
OUTPUT_DIR = EXPERIMENT_ROOT / "step3"

# 比例按患者数计算。固定种子和清单可重现同一划分。
SPLITS = ("train", "val", "test")
RATIO = (70, 15, 15)
SEED = 42
BALANCE_TRIALS = 300
PROGRESS_INTERVAL_SECONDS = 5

PATIENT_FIELDS = ["patient_id", "split", "n_nodules", "low_suspicion", "high_suspicion", "label_profile"]
IDENTITY_FIELDS = ("nodule_id", "patient_id", "study_uid", "series_uid", "label", "median_malignancy", "n_valid_scores")
SPLIT_FILES = ["patient_split.csv", "nodules_split.csv", "train.csv", "val.csv", "test.csv", "split_summary.json"]


class InputError(ValueError):
    pass


def duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def progress(items, stage, unit):
    total = len(items)
    started = last_report = monotonic()
    print(f"{stage} 开始，共 {total:,} {unit}", flush=True)
    for done, item in enumerate(items, start=1):
        yield item
        now = monotonic()
        if done < total and now - last_report >= PROGRESS_INTERVAL_SECONDS:
            elapsed = now - started
            eta = elapsed * (total - done) / done
            print(f"{stage} {done:,}/{total:,}（{done / total:.1%}），"
                  f"已用 {duration(elapsed)}，预计本阶段剩余 {duration(eta)}", flush=True)
            last_report = now
    print(f"{stage} 完成，用时 {duration(monotonic() - started)}", flush=True)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        rows = list(reader)
    if not fields or len(fields) != len(set(fields)):
        raise InputError(f"Invalid or duplicate column names: {path.name}")
    if any(None in row or None in row.values() for row in rows):
        raise InputError(f"Malformed row in {path.name}")
    return fields, rows


def write_csv(path, fields, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path, data):
    staged = None
    try:
        with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", suffix=".tmp", delete=False) as handle:
            staged = Path(handle.name)
            json.dump(data, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def patient_key(row):
    return row["patient_id"].strip().upper()


def load_inputs():
    print("[1/4] 读取 H1 和已通过文件核对的 VOI 清单", flush=True)
    _, h1_rows = read_csv(H1_MANIFEST)
    voi_fields, voi_rows = read_csv(VOI_MANIFEST)
    summary = json.loads(VOI_SUMMARY.read_text(encoding="utf-8-sig"))
    required = set(IDENTITY_FIELDS) | {"status", "qc_flags", "volume_path", "qc_image_path", "image_sha256", "output_audit"}
    if not required.issubset(voi_fields) or "split" in voi_fields:
        raise InputError("The step 2 VOI inventory has unexpected columns")
    h1 = {row["nodule_id"]: row for row in h1_rows}
    voi = {row["nodule_id"]: row for row in voi_rows}
    if not h1 or len(h1) != len(h1_rows) or len(voi) != len(voi_rows) or h1.keys() != voi.keys():
        raise InputError("H1 and VOI inventories must contain the same unique nodule IDs")
    h1_digest = sha256(H1_MANIFEST.read_bytes()).hexdigest()
    voi_digest = sha256(VOI_MANIFEST.read_bytes()).hexdigest()
    if (summary.get("run_state") != "finished" or summary.get("mode") != "main"
            or summary.get("input_manifest_sha256") != h1_digest
            or summary.get("planned_nodules") != len(h1)
            or summary.get("extracted_nodules") != len(h1)
            or summary.get("output_audit_counts", {}).get("passed") != len(h1)):
        raise InputError("The step 2 summary must describe a complete, audited run of this H1 manifest")

    patients = defaultdict(Counter)
    for nodule_id, row in voi.items():
        if any(row[key] != h1[nodule_id][key] for key in IDENTITY_FIELDS):
            raise InputError(f"Step 1 and step 2 identifiers or labels differ for {nodule_id}")
        if (not patient_key(row) or not all(row[key].strip() for key in ("study_uid", "series_uid", "nodule_id"))
                or row["label"] not in {"0", "1"} or h1[nodule_id]["main_h1"] != "1"
                or row["output_audit"] != "passed"
                or row["status"] not in {"awaiting_visual_review", "flagged_for_review"}):
            raise InputError(f"Invalid H1 eligibility, label, identifier or VOI audit for {nodule_id}")
        patients[patient_key(row)][row["label"]] += 1
    print(f"[1/4] 读取到 {len(patients):,} 位患者，{len(voi):,} 个结节", flush=True)
    return voi_fields, voi, patients, summary, h1_digest, voi_digest


def patient_profile(labels):
    if labels["0"] and labels["1"]:
        return "mixed"
    return "low_only" if labels["0"] else "high_only"


def split_patient_counts(total):
    counts = [total * part // 100 for part in RATIO]
    remainder = sorted(range(len(RATIO)), key=lambda k: (-(total * RATIO[k] % 100), k))
    for k in remainder[:total - sum(counts)]:
        counts[k] += 1
    return counts


def stratified_quotas(strata, totals):
    quotas = [[len(group) * part // 100 for part in RATIO] for group in strata]
    row_needs = [len(group) - sum(counts) for group, counts in zip(strata, quotas)]
    split_needs = [target - sum(counts[col] for counts in quotas) for col, target in enumerate(totals)]
    while any(row_needs):
        strat, col = max(
            ((i, j) for i, count in enumerate(row_needs) for j, needed in enumerate(split_needs)
             if count > 0 and needed > 0),
            key=lambda ij: len(strata[ij[0]]) * RATIO[ij[1]] - 100 * quotas[ij[0]][ij[1]],
        )
        quotas[strat][col] += 1
        row_needs[strat] -= 1
        split_needs[col] -= 1
    return quotas


def assign_patients(patients):
    totals = split_patient_counts(len(patients))
    profiles = ("low_only", "high_only", "mixed")
    grouped = {profile: [] for profile in profiles}
    for key in sorted(patients):
        grouped[patient_profile(patients[key])].append(key)
    strata = [grouped[profile] for profile in profiles]
    quotas = stratified_quotas(strata, totals)
    label_totals = {label: sum(count[label] for count in patients.values()) for label in ("0", "1")}
    rng = random.Random(SEED)
    best = None
    best_score = float("inf")
    for _ in progress(range(BALANCE_TRIALS), "[2/4] 按患者类别构成分层并平衡结节数", "次候选划分"):
        assignment = {}
        counts_by_split = [Counter() for _ in SPLITS]
        for group, allocation in zip(strata, quotas):
            shuffled = group[:]
            rng.shuffle(shuffled)
            start = 0
            for col, (split, count) in enumerate(zip(SPLITS, allocation)):
                for key in shuffled[start:start + count]:
                    assignment[key] = split
                    counts_by_split[col].update(patients[key])
                start += count
        if any(not counts[label] for counts in counts_by_split for label in ("0", "1")):
            continue
        score = 0.0
        for col, counts in enumerate(counts_by_split):
            for label, total in label_totals.items():
                target = total * RATIO[col] / 100
                score += (counts[label] - target) ** 2 / max(1.0, target)
        if score < best_score:
            best, best_score = assignment, score
    if best is None:
        raise InputError("No valid split with both labels in all three patient-level sets")
    return best, dict(zip(SPLITS, totals))


def write_split_tables(stage, fields, voi, patients, assignment):
    rows = [dict(row, split=assignment[patient_key(row)]) for row in voi.values()]
    columns = ["split", *fields]
    write_csv(stage / "nodules_split.csv", columns, rows)
    for split in SPLITS:
        write_csv(stage / f"{split}.csv", columns, (row for row in rows if row["split"] == split))
    write_csv(stage / "patient_split.csv", PATIENT_FIELDS, (
        {"patient_id": key, "split": assignment[key], "n_nodules": sum(patients[key].values()),
         "low_suspicion": patients[key]["0"], "high_suspicion": patients[key]["1"],
         "label_profile": patient_profile(patients[key])}
        for key in sorted(patients)
    ))


def validate_npz(row, expected_shape):
    volume = Path(row["volume_path"]).resolve(strict=True)
    overlay = Path(row["qc_image_path"]).resolve(strict=True)
    if not volume.is_file() or not overlay.is_file():
        raise InputError("NPZ or QC PNG path does not point to a file")
    with np.load(volume, allow_pickle=False) as data:
        for key in ("patient_id", "nodule_id", "study_uid", "series_uid", "label"):
            if str(data[key].item()) != row[key]:
                raise InputError(f"NPZ {key} differs from the split manifest")
        image = data["image_hu"]
        if image.shape != expected_shape or image.dtype != np.float32:
            raise InputError("Unexpected NPZ image shape or dtype")
        digest = sha256(np.ascontiguousarray(image)).hexdigest()
        if digest != row["image_sha256"]:
            raise InputError("CT voxel digest differs from the audited step 2 output")
    return os.path.normcase(str(volume)), os.path.normcase(str(overlay)), digest


def audit_written_split(stage, voi, patients, assignment, goals, expected_shape):
    issues = []
    per_split = {}
    all_rows = []
    identifiers = {key: defaultdict(set) for key in (
        "patient_id", "study_uid", "series_uid", "nodule_id", "volume_path", "qc_image_path", "image_sha256"
    )}
    for split in SPLITS:
        _, rows = read_csv(stage / f"{split}.csv")
        per_split[split] = rows
        all_rows.extend((split, row) for row in rows)

    if Counter(row["nodule_id"] for _, row in all_rows) != Counter(list(voi)):
        issues.append({"type": "nodule_coverage_mismatch", "detail": "Split files must account for each H1 nodule exactly once"})
    _, combined = read_csv(stage / "nodules_split.csv")
    expected_combined = {row["nodule_id"]: row for _, row in all_rows}
    if (len(combined) != len(all_rows) or len(expected_combined) != len(all_rows)
            or {row["nodule_id"]: row for row in combined} != expected_combined):
        issues.append({"type": "combined_manifest_mismatch", "detail": "Combined and per-split CSVs differ"})

    _, patient_rows = read_csv(stage / "patient_split.csv")
    if Counter(patient_key(row) for row in patient_rows) != Counter(list(patients)):
        issues.append({"type": "patient_coverage_mismatch", "detail": "Patient manifest must account for each patient exactly once"})
    for row in patient_rows:
        key = patient_key(row)
        counts = patients.get(key)
        if (counts is None or row["split"] != assignment.get(key)
                or row["low_suspicion"] != str(counts["0"]) or row["high_suspicion"] != str(counts["1"])
                or row["n_nodules"] != str(sum(counts.values())) or row["label_profile"] != patient_profile(counts)):
            issues.append({"type": "patient_row_mismatch", "patient_id": key})

    checked = 0
    for split, row in progress(all_rows, "[4/4] 回读各集合并核对患者、影像和跨集合重复", "个结节"):
        nodule_id = row["nodule_id"]
        source = voi.get(nodule_id)
        if (source is None or {k: v for k, v in row.items() if k != "split"} != source
                or row["split"] != split or assignment.get(patient_key(row)) != split):
            issues.append({"type": "nodule_row_or_split_mismatch", "nodule_id": nodule_id, "file_split": split})
        for key in ("patient_id", "study_uid", "series_uid", "nodule_id"):
            value = patient_key(row) if key == "patient_id" else row[key].strip()
            identifiers[key][value].add(split)
        try:
            path, preview, digest = validate_npz(row, expected_shape)
            identifiers["volume_path"][path].add(split)
            identifiers["qc_image_path"][preview].add(split)
            identifiers["image_sha256"][digest].add(split)
            checked += 1
        except (OSError, ValueError, TypeError, KeyError, EOFError, BadZipFile) as exc:
            issues.append({"type": "voi_readback_failed", "nodule_id": nodule_id, "detail": str(exc)})

    cross = {key: {value: sorted(splits) for value, splits in groups.items() if len(splits) > 1}
             for key, groups in identifiers.items()}
    sizes = {}
    for split, rows in per_split.items():
        split_patients = {patient_key(row) for row in rows}
        labels = Counter(row["label"] for row in rows)
        if len(split_patients) != goals[split] or not labels["0"] or not labels["1"]:
            issues.append({"type": "split_size_or_label_failure", "split": split})
        sizes[split] = {
            "patients": len(split_patients), "nodules": len(rows),
            "low_suspicion": labels["0"], "high_suspicion": labels["1"],
            "patients_by_label_profile": dict(Counter(patient_profile(patients[key]) for key in split_patients if key in patients)),
            "geometry_flagged_nodules": sum(bool(row["qc_flags"]) for row in rows),
        }
    audit = {
        "status": "failed" if issues or any(cross.values()) else "passed",
        "expected_nodules": len(voi), "split_nodule_rows_checked": len(all_rows), "npz_files_verified": checked,
        "cross_split_counts": {key: len(conflicts) for key, conflicts in cross.items()},
        "cross_split_conflicts": cross, "integrity_issues": issues,
    }
    return audit, sizes


def main():
    started = monotonic()
    if len(RATIO) != len(SPLITS) or sum(RATIO) != 100 or min(RATIO) <= 0 or BALANCE_TRIALS <= 0:
        raise SystemExit("Use positive integer split percentages totalling 100 and a positive BALANCE_TRIALS")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    audit_path = OUTPUT_DIR / "leakage_audit.json"
    write_json(audit_path, {"status": "in_progress"})
    try:
        fields, voi, patients, voi_summary, h1_digest, voi_digest = load_inputs()
        assignment, goals = assign_patients(patients)
        print("[3/4] 写出待审核的患者表和结节清单", flush=True)
        with TemporaryDirectory(prefix="split-check-", dir=OUTPUT_DIR) as directory:
            stage = Path(directory).resolve()
            write_split_tables(stage, fields, voi, patients, assignment)
            audit, sizes = audit_written_split(stage, voi, patients, assignment, goals, tuple(voi_summary["shape_zyx"]))
            if (sha256(H1_MANIFEST.read_bytes()).hexdigest() != h1_digest
                    or sha256(VOI_MANIFEST.read_bytes()).hexdigest() != voi_digest):
                audit["status"] = "failed"
                audit["integrity_issues"].append({"type": "input_manifest_changed_during_run"})
            audit["elapsed_seconds"] = round(monotonic() - started, 2)
            if audit["status"] == "failed":
                write_json(audit_path, audit)
                raise SystemExit("划分审核失败，详见 leakage_audit.json。请核对记录后重新生成清单。")

            summary = {
                "status": "passed", "unit": "patient", "target_patient_percentages": dict(zip(SPLITS, RATIO)),
                "seed": SEED, "balance_trials": BALANCE_TRIALS,
                "stratification": "low-only, high-only, and mixed patient label profiles",
                "input_h1_manifest": str(H1_MANIFEST), "input_h1_sha256": h1_digest,
                "input_voi_manifest": str(VOI_MANIFEST), "input_voi_sha256": voi_digest,
                "patients_total": len(patients), "nodules_total": len(voi), "splits": sizes,
                "elapsed_seconds": audit["elapsed_seconds"],
            }
            write_json(stage / "split_summary.json", summary)
            for name in SPLIT_FILES:
                (stage / name).replace(OUTPUT_DIR / name)
        write_json(audit_path, audit)
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        write_json(audit_path, {"status": "failed", "detail": f"{type(exc).__name__}: {exc}"})
        raise SystemExit(f"患者级划分失败。请查看 {audit_path}") from exc

    for split in SPLITS:
        counts = sizes[split]
        print(f"{split:<5} {counts['patients']:>3} 位患者，{counts['nodules']:>3} 个结节，"
              f"低可疑 {counts['low_suspicion']}，高可疑 {counts['high_suspicion']}", flush=True)
    print(f"审核通过，患者、UID、结节和影像的跨集合重复数均为 0。总用时 {duration(monotonic() - started)}。", flush=True)
    print(f"输出目录 {OUTPUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
