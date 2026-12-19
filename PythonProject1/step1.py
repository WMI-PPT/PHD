"""Index local LIDC-IDRI CT/XML files and generate H1 nodule labels.

Run with Python 3.10+ and install pydicom, numpy, and scipy first.
Only DICOM headers, XML, and annotation geometry are used in this step.
"""

import csv
import json
import os
import statistics
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from collections.abc import Sized
from contextlib import ExitStack
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import NamedTuple
from zipfile import BadZipFile, ZipFile, ZipInfo

import numpy as np
import pydicom
from pydicom.errors import InvalidDicomError
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree


# 原始 LIDC-IDRI 数据从 F 盘读取。脚本同时查找独立 XML 和指定的 ZIP。
DATA_ROOT = Path(r"F:\LIDC-IDRI")
XML_ROOT = DATA_ROOT
XML_ARCHIVE = DATA_ROOT / "LIDC-XML-only.zip"

# 实验生成的数据和表格统一保存在 H 盘。本步骤将标签和审计表写入 step1。
EXPERIMENT_ROOT = Path(r"H:\LIDC-IDRI-H1")
OUTPUT_DIR = EXPERIMENT_ROOT / "step1"
ANNOTATIONS_DIR = OUTPUT_DIR / "annotations"

# TCIA 公布了 LIDC-IDRI-0101 的修订 XML，原版也保存在同一个压缩包中。
TCIA_CORRECTION_PATIENT = "LIDC-IDRI-0101"
TCIA_CORRECTION_NAME = "161-resubmitted-correction-3-9-12.xml"
XML_READ_ERRORS = (OSError, ET.ParseError, LookupError, BadZipFile, RuntimeError)

# 长任务每约 5 秒报告一次进度，阶段开始和结束时也会打印。
PROGRESS_INTERVAL_SECONDS = 5

DICOM_TAGS = [
    "Modality", "ImageType", "PatientID", "StudyInstanceUID",
    "SeriesInstanceUID", "SOPInstanceUID", "ImagePositionPatient",
    "ImageOrientationPatient", "PixelSpacing", "Rows", "Columns",
    "SliceThickness", "Manufacturer", "ManufacturerModelName",
    "ConvolutionKernel", "NumberOfFrames",
]
SERIES_FIELDS = [
    "patient_id", "study_uid", "series_uid", "slice_count", "dicom_dirs_json",
    "slice_thickness_mm", "pixel_spacing_mm_json", "manufacturer",
    "scanner_model", "reconstruction_kernel", "xml_path", "xml_source", "status",
]
NODULE_FIELDS = [
    "patient_id", "study_uid", "series_uid", "nodule_id", "xml_path", "xml_source",
    "n_readers", "n_valid_scores", "ratings_json", "reader_annotations_json",
    "median_malignancy", "label", "label_name", "main_h1", "sensitivity_ge2",
    "boundary_half_score", "cross_class_disagreement", "cluster_tolerance_mm",
    "linked_via_other_annotations", "status",
]


class Slice(NamedTuple):
    path: Path
    origin: np.ndarray
    orientation: np.ndarray
    spacing: np.ndarray
    rows: int
    columns: int


class ReaderAnnotation(NamedTuple):
    reader: int
    xml_index: int
    xml_id: str
    rating: int | None
    points_mm: np.ndarray


class XmlSource(NamedTuple):
    path: Path
    member: ZipInfo | None = None

    @property
    def description(self):
        return str(self.path) if self.member is None else f"{self.path}!/{self.member.filename}"

    @property
    def name(self):
        return self.path.name if self.member is None else self.member.filename.rsplit("/", 1)[-1]

    def read(self, archive):
        if self.member is None:
            return self.path.read_bytes()
        return archive.read(self.member)


def format_duration(seconds):
    hours, seconds = divmod(round(seconds), 3600)
    minutes, seconds = divmod(seconds, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def track(items, stage, unit):
    """Report completed work and estimate remaining time from this stage's speed."""
    total = len(items) if isinstance(items, Sized) else None
    target = f"，共 {total:,} {unit}" if total is not None else ""
    print(f"{stage} 开始{target}", flush=True)
    started = last_report = monotonic()
    completed = 0
    for item in items:
        yield item
        completed += 1
        now = monotonic()
        if now - last_report < PROGRESS_INTERVAL_SECONDS or completed == total:
            continue
        elapsed = now - started
        progress = f"已处理 {completed:,} {unit}"
        eta = ""
        if total is not None:
            progress = f"{completed:,}/{total:,} {unit}（{completed / total:.1%}）"
            remaining = elapsed * (total - completed) / completed
            eta = f"，预计本阶段剩余 {format_duration(remaining)}"
        print(f"{stage} {progress}，已用 {format_duration(elapsed)}{eta}", flush=True)
        last_report = now
    print(f"{stage} 完成，共 {completed:,} {unit}，用时 {format_duration(monotonic() - started)}", flush=True)


def files_below(root, suffixes, issues):
    def report_walk_error(error):
        issues.append(("folder_read_error", str(error.filename), str(error)))

    folders = os.walk(root, onerror=report_walk_error)
    for folder, directories, filenames in track(folders, f"[1/5] 扫描 {root}", "个目录"):
        directories.sort()
        for filename in sorted(filenames):
            path = Path(folder) / filename
            if path.suffix.lower() in suffixes:
                yield path


def index_ct(paths, issues):
    scans = {}
    for path in track(paths, "[3/5] 读取 CT 文件头", "个文件"):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=DICOM_TAGS)
        except InvalidDicomError as error:
            if path.suffix:  # Extensionless files can also be non-DICOM sidecars.
                issues.append(("dicom_read_error", str(path), str(error)))
            continue
        except (OSError, ValueError, EOFError) as error:
            issues.append(("dicom_read_error", str(path), str(error)))
            continue

        if ds.get("Modality") != "CT":
            continue
        image_type = str(ds.get("ImageType", "")).upper()
        if "LOCALIZER" in image_type or "SCOUT" in image_type:
            continue

        try:
            patient = str(ds.PatientID).strip()
            study, series, sop = (str(ds[tag].value).strip() for tag in (
                "StudyInstanceUID", "SeriesInstanceUID", "SOPInstanceUID"
            ))
            origin = np.asarray(ds.ImagePositionPatient, dtype=float)
            orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
            spacing = np.asarray(ds.PixelSpacing, dtype=float)
            rows, columns = int(ds.Rows), int(ds.Columns)
            if not all((patient, study, series, sop)):
                raise ValueError("Missing PatientID or UID")
            if origin.shape != (3,) or orientation.shape != (6,) or spacing.shape != (2,):
                raise ValueError("Unexpected DICOM geometry shape")
            if not np.isfinite(np.concatenate([origin, orientation, spacing])).all():
                raise ValueError("Non-finite DICOM geometry")
            directions = orientation.reshape(2, 3)
            if not np.allclose(directions @ directions.T, np.eye(2), atol=0.005):
                raise ValueError("Invalid image orientation")
            if min(spacing) <= 0 or min(rows, columns) <= 0:
                raise ValueError("Invalid pixel spacing or image size")
            if int(ds.get("NumberOfFrames", 1)) != 1:
                raise ValueError("Expected a single-frame CT slice")
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            issues.append(("invalid_ct_header", str(path), str(error)))
            continue

        key = (study, series)
        if key not in scans:
            scans[key] = {
                "patient": patient,
                "slices": {},
                "conflict": False,
                "thickness": str(ds.get("SliceThickness", "")),
                "manufacturer": str(ds.get("Manufacturer", "")),
                "scanner": str(ds.get("ManufacturerModelName", "")),
                "kernel": str(ds.get("ConvolutionKernel", "")),
            }
        scan = scans[key]
        if patient != scan["patient"]:
            scan["conflict"] = True
            issues.append(("series_patient_conflict", str(path), series))
            continue
        if sop in scan["slices"]:
            previous = scan["slices"][sop]
            same_geometry = (
                np.allclose(previous.origin, origin)
                and np.allclose(previous.orientation, orientation)
                and np.allclose(previous.spacing, spacing)
                and (previous.rows, previous.columns) == (rows, columns)
            )
            scan["conflict"] |= not same_geometry
            issue = "duplicate_sop_uid" if same_geometry else "conflicting_sop_geometry"
            issues.append((issue, str(path), f"{sop} | first file: {previous.path}"))
            continue
        scan["slices"][sop] = Slice(path, origin, orientation, spacing, rows, columns)
    return scans


def parse_xml(content):
    root = ET.fromstring(content)
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1].lower()
    return root


def xml_index(paths, archive, issues):
    annotations_by_series = defaultdict(list)
    sources = [XmlSource(path) for path in paths]
    if archive is not None:
        sources.extend(
            XmlSource(XML_ARCHIVE, entry)
            for entry in archive.infolist()
            if not entry.is_dir() and entry.filename.lower().endswith(".xml")
        )
    for source in track(sources, "[2/5] 解析独立 XML 和 ZIP 标注", "个文件"):
        try:
            root = parse_xml(source.read(archive))
        except XML_READ_ERRORS as error:
            issues.append(("xml_read_error", source.description, str(error)))
            continue
        if root.tag != "lidcreadmessage" and root.find("readingsession") is None:
            continue  # Ignore unrelated XML files.
        study = root.findtext("responseheader/studyinstanceuid", "").strip()
        series = root.findtext("responseheader/seriesinstanceuid", "").strip()
        if not study or not series:
            issues.append(("missing_xml_series_uid", source.description, ""))
            continue
        annotations_by_series[study, series].append(source)
    return annotations_by_series


def reader_nodule_content(root):
    # Compare the per-reader nodule records used by this pipeline. Response
    # metadata can differ across XML copies while ratings and contours match.
    return tuple(
        tuple(
            ET.canonicalize(ET.tostring(nodule, encoding="unicode"), strip_text=True)
            for nodule in session.findall("unblindedreadnodule")
        )
        for session in root.findall("readingsession")
    )


def select_xml(sources, patient_id, archive, issues):
    if patient_id == TCIA_CORRECTION_PATIENT:
        corrected = [source for source in sources if source.name.lower() == TCIA_CORRECTION_NAME]
        if corrected and len(corrected) < len(sources):
            issues.append(("tcia_corrected_xml_selected", corrected[0].description, patient_id))
            sources = corrected

    selected, *alternatives = sources
    content = selected.read(archive)
    root = parse_xml(content)
    if alternatives:
        expected = reader_nodule_content(root)
        for source in alternatives:
            other_content = source.read(archive)
            if other_content != content and reader_nodule_content(parse_xml(other_content)) != expected:
                return None
        for source in alternatives:
            issues.append(("duplicate_xml_annotation", source.description, selected.description))
    return selected, content, root


def save_selected_xml(source, content):
    if source.member is None:
        return source.path
    # A content-based filename avoids collisions and keeps archive paths out of H:.
    ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
    path = ANNOTATIONS_DIR / f"{sha256(content).hexdigest()}.xml"
    if path.is_file() and path.read_bytes() == content:
        return path
    staged = None
    try:
        with NamedTemporaryFile(dir=ANNOTATIONS_DIR, suffix=".tmp", delete=False) as handle:
            staged = Path(handle.name)
            handle.write(content)
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
    return path


def positive_contour_points(nodule, slices):
    points = []
    for roi in nodule.findall("roi"):
        edges = roi.findall("edgemap")
        if len(edges) < 3:
            continue  # Point marks cannot define a polygon.
        xy = np.array([(int(edge.findtext("xcoord")), int(edge.findtext("ycoord")))
                       for edge in edges])
        if np.unique(xy, axis=0).shape[0] < 3:
            continue
        inclusion = roi.findtext("inclusion", "").strip().upper()
        if inclusion not in {"TRUE", "FALSE"}:
            raise ValueError("Missing or invalid ROI inclusion flag")
        sop = roi.findtext("imagesop_uid", "").strip()
        if sop not in slices:
            raise ValueError(f"ROI references a missing SOPInstanceUID: {sop or '(empty)'}")
        image = slices[sop]
        x, y = xy.T
        if np.any((x < 0) | (x >= image.columns) | (y < 0) | (y >= image.rows)):
            raise ValueError(f"ROI point outside DICOM image: {sop}")
        if inclusion == "TRUE":
            # DICOM: x is the column index and y is the row index.
            points.append(
                image.origin
                + x[:, None] * image.spacing[1] * image.orientation[:3]
                + y[:, None] * image.spacing[0] * image.orientation[3:]
            )
    return np.concatenate(points) if points else None


def read_annotations(path, root, slices, issues):
    annotations = []
    sessions = root.findall("readingsession")
    if not sessions:
        issues.append(("unexpected_reader_count", str(path), "0 reading sessions"))
        return annotations
    for reader, session in enumerate(sessions, start=1):
        for xml_index, nodule in enumerate(session.findall("unblindedreadnodule"), start=1):
            nodule_id = nodule.findtext("noduleid", "").strip()
            reference = f"reader={reader}, nodule={xml_index}, XML id={nodule_id}"
            try:
                points = positive_contour_points(nodule, slices)
            except (TypeError, ValueError) as error:
                issues.append(("invalid_roi", str(path), f"{reference}: {error}"))
                continue
            if points is None:
                continue  # The XML also contains point-only marks for small nodules.
            score = nodule.findtext("characteristics/malignancy", "").strip()
            rating = int(score) if score in {"1", "2", "3", "4", "5"} else None
            if rating is None:
                issues.append(("missing_or_invalid_malignancy", str(path), f"{reference}: {score!r}"))
            annotations.append(ReaderAnnotation(reader, xml_index, nodule_id, rating, points))

    if len(sessions) > 4:
        # 额外会话可能只有点标注。按提供可用结节轮廓的会话数做质控，保留原 XML 序号。
        usable_readers = len({annotation.reader for annotation in annotations})
        detail = f"{len(sessions)} XML sessions; {usable_readers} with usable nodule contours"
        if usable_readers > 4:
            issues.append(("unexpected_reader_count", str(path), detail))
            return []
        issues.append(("extra_reader_sessions_without_usable_contours", str(path), detail))
    return annotations


def cluster_annotations(annotations, tolerance_mm):
    # As in pylidc's default approach, connect annotations with nearby contour
    # points and take connected components within a CT series.
    trees = [cKDTree(annotation.points_mm) for annotation in annotations]
    adjacent = np.eye(len(annotations), dtype=bool)
    for i, j in combinations(range(len(annotations)), 2):
        distances, _ = trees[i].query(annotations[j].points_mm)
        adjacent[i, j] = adjacent[j, i] = distances.min() <= tolerance_mm
    count, group_index = connected_components(adjacent, directed=False)
    for group in range(count):
        indices = np.flatnonzero(group_index == group)
        chained = not adjacent[np.ix_(indices, indices)].all()
        yield [annotations[i] for i in indices], bool(chained)


def nodule_rows(key, scan, xml_path, xml_source, root, issues):
    study, series = key
    annotations = read_annotations(xml_path, root, scan["slices"], issues)
    if not annotations:
        return
    # Start with the characteristic in-plane row spacing for this series.
    tolerance = float(statistics.median(s.spacing[0] for s in scan["slices"].values()))
    for group, chained in cluster_annotations(annotations, tolerance):
        readers = {annotation.reader for annotation in group}
        ratings = [annotation.rating for annotation in group if annotation.rating is not None]
        ambiguous = len(readers) != len(group)
        median = statistics.median(ratings) if ratings and not ambiguous else None
        references = [
            {"reader_session": a.reader, "xml_nodule_index": a.xml_index,
             "xml_nodule_id": a.xml_id, "malignancy": a.rating}
            for a in group
        ]
        reference_key = "-".join(f"{a.reader}:{a.xml_index}" for a in group)
        nodule_id = f"LIDC-{sha256(f'{series}|{reference_key}'.encode()).hexdigest()[:20]}"
        label = None
        if ambiguous:
            status = "ambiguous_cluster_duplicate_reader"
            issues.append((status, str(xml_path), nodule_id))
        elif len(ratings) < 2:
            status = "fewer_than_2_valid_ratings"
        elif median == 3:
            status = "median_3_indeterminate"
        else:
            label = int(median > 3)
            status = "h1_candidate" if len(ratings) >= 3 else "two_reader_sensitivity_only"

        yield {
            "patient_id": scan["patient"], "study_uid": study, "series_uid": series,
            "nodule_id": nodule_id, "xml_path": str(xml_path), "xml_source": xml_source,
            "n_readers": len(readers), "n_valid_scores": len(ratings),
            "ratings_json": json.dumps(ratings), "reader_annotations_json": json.dumps(references),
            "median_malignancy": median, "label": label,
            "label_name": "" if label is None else ("high_suspicion" if label else "low_suspicion"),
            "main_h1": int(status == "h1_candidate"), "sensitivity_ge2": int(label is not None),
            "boundary_half_score": int(median in (2.5, 3.5)),
            "cross_class_disagreement": int(any(r < 3 for r in ratings) and any(r > 3 for r in ratings)),
            "cluster_tolerance_mm": tolerance, "linked_via_other_annotations": int(chained),
            "status": status,
        }


def write_csv(name, fields, rows):
    with (OUTPUT_DIR / name).open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build_inventory(scans, xmls, archive, issues):
    for key in xmls.keys() - scans.keys():
        for source in xmls[key]:
            issues.append(("xml_without_matching_ct_series", source.description, key[1]))

    inventory, nodules = [], []
    for key, scan in track(sorted(scans.items()), "[4/5] 匹配 CT、归并结节并生成标签", "个 CT 序列"):
        versions = xmls.get(key, [])
        xml_source = " | ".join(source.description for source in versions)
        xml_path = ""
        if scan["conflict"]:
            status = "ct_header_conflict"
        elif not versions:
            status = "no_matching_xml"
        else:
            try:
                selection = select_xml(versions, scan["patient"], archive, issues)
            except XML_READ_ERRORS as error:
                status = "xml_read_error"
                issues.append((status, xml_source, str(error)))
            else:
                if selection is None:
                    status = "multiple_xml_versions"
                    issues.append((status, xml_source, key[1]))
                else:
                    source, content, root = selection
                    xml_path = str(save_selected_xml(source, content))
                    xml_source = source.description
                    rows = list(nodule_rows(key, scan, xml_path, xml_source, root, issues))
                    nodules.extend(rows)
                    status = "indexed" if rows else "no_usable_contour_annotations"
        slices = scan["slices"].values()
        inventory.append({
            "patient_id": scan["patient"], "study_uid": key[0], "series_uid": key[1],
            "slice_count": len(slices), "dicom_dirs_json": json.dumps(sorted({str(s.path.parent) for s in slices})),
            "slice_thickness_mm": scan["thickness"],
            "pixel_spacing_mm_json": json.dumps(next(iter(slices)).spacing.tolist()),
            "manufacturer": scan["manufacturer"], "scanner_model": scan["scanner"],
            "reconstruction_kernel": scan["kernel"], "xml_path": xml_path,
            "xml_source": xml_source, "status": status,
        })
    return inventory, nodules


def main():
    started = monotonic()
    for root in (DATA_ROOT, XML_ROOT):
        if not root.is_dir():
            raise SystemExit(f"Input folder not found: {root}")
        if OUTPUT_DIR.resolve().is_relative_to(root.resolve()):
            raise SystemExit(f"Set OUTPUT_DIR outside the input folders: {OUTPUT_DIR}")

    issues = []
    dicom_paths, xml_paths = [], []
    ct_suffixes = {".dcm", ".dicom", ""}
    xml_in_data_root = XML_ROOT.resolve() == DATA_ROOT.resolve()
    scan_suffixes = ct_suffixes | {".xml"} if xml_in_data_root else ct_suffixes
    for path in files_below(DATA_ROOT, scan_suffixes, issues):
        if path.suffix.lower() == ".xml":
            xml_paths.append(path)
        else:
            dicom_paths.append(path)
    if not xml_in_data_root:
        xml_paths = list(files_below(XML_ROOT, {".xml"}, issues))
    print(f"[1/5] 找到 {len(dicom_paths):,} 个 DICOM 候选文件和 {len(xml_paths):,} 个独立 XML", flush=True)

    with ExitStack() as stack:
        archive = None
        if XML_ARCHIVE.is_file():
            try:
                archive = stack.enter_context(ZipFile(XML_ARCHIVE))
                print(f"[2/5] 读取 XML 压缩包 {XML_ARCHIVE}", flush=True)
            except (OSError, BadZipFile) as error:
                issues.append(("xml_archive_read_error", str(XML_ARCHIVE), str(error)))
                print(f"[2/5] 无法打开 {XML_ARCHIVE}：{error}", flush=True)
        xmls = xml_index(xml_paths, archive, issues)
        if not xmls:
            raise SystemExit(f"没有找到可用的 LIDC XML。请检查 XML_ROOT={XML_ROOT} 和 XML_ARCHIVE={XML_ARCHIVE}")
        print(f"[2/5] XML 中识别到 {len(xmls):,} 个序列，开始扫描影像文件头", flush=True)

        scans = index_ct(dicom_paths, issues)
        del dicom_paths
        inventory, nodules = build_inventory(scans, xmls, archive, issues)

    h1 = [row for row in nodules if row["main_h1"]]
    summary = {
        "data_root": str(DATA_ROOT), "xml_root": str(XML_ROOT),
        "xml_archive": str(XML_ARCHIVE) if archive is not None else None,
        "xml_series_indexed": len(xmls),
        "ct_series_with_xml_uid_match": len(scans.keys() & xmls.keys()),
        "label_rule": "at least 3 valid reader ratings with usable contours; median <3 -> 0; >3 -> 1; =3 excluded",
        "ct_patients_indexed": len({row["patient_id"] for row in inventory}),
        "ct_series_status": dict(Counter(row["status"] for row in inventory)),
        "nodule_status": dict(Counter(row["status"] for row in nodules)),
        "issues": dict(Counter(kind for kind, _, _ in issues)),
        "h1_patients": len({row["patient_id"] for row in h1}),
        "h1_nodules": len(h1),
        "h1_class_counts": {name: sum(row["label"] == label for row in h1)
                            for label, name in [(0, "low_suspicion"), (1, "high_suspicion")]},
        "h1_boundary_median_counts": {str(score): sum(row["median_malignancy"] == score for row in h1)
                                      for score in (2.5, 3.5)},
        "sensitivity_ge2_nodules": sum(row["sensitivity_ge2"] for row in nodules),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    issue_rows = (dict(issue=kind, path=path, detail=detail) for kind, path, detail in issues)
    tables = [
        ("series_inventory.csv", SERIES_FIELDS, inventory),
        ("nodules_all.csv", NODULE_FIELDS, nodules),
        ("nodules_h1.csv", NODULE_FIELDS, h1),
        ("issues.csv", ["issue", "path", "detail"], issue_rows),
    ]
    for name, fields, rows in track(tables, "[5/5] 写出 CSV 表格", "个文件"):
        write_csv(name, fields, rows)
        print(f"[5/5] 已保存 {name}", flush=True)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"全部完成，总用时 {format_duration(monotonic() - started)}。结果目录 {OUTPUT_DIR}", flush=True)
    if not h1:
        print("No H1 candidates. Check series_inventory.csv and issues.csv before proceeding.")


if __name__ == "__main__":
    main()
