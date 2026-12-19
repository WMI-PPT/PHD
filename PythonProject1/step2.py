"""Build nodule-centred HU volumes, consensus masks, and QC overlays for H1.

Python 3.10+ with pydicom 3, numpy, scipy, and Pillow. The input is step 1's
manifests. Arrays are indexed z, y, x and the geometry is recorded in DICOM LPS.
"""

import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import NamedTuple

import numpy as np
import pydicom
from PIL import Image, ImageDraw
from pydicom.errors import InvalidDicomError
from pydicom.pixels import apply_modality_lut
from scipy.ndimage import binary_erosion, map_coordinates


# 默认只跑 10 个结节。人工检查叠加图后，可改成 "main" 跑 H1 全队列。
RUN_MODE = "pilot"
PILOT_NODULES = 10
EXPERIMENT_ROOT = Path(r"H:\LIDC-IDRI-H1")
STEP1_DIR = EXPERIMENT_ROOT / "step1"

# 方案中的候选设置。裁剪尺寸是否足够由本轮试跑确认。
VOI_SIZE = 64
SPACING_MM = 1.0
CONSENSUS_FRACTION = 0.50
AIR_HU = -1024.0
PREVIEW_WINDOW_HU = (-1000.0, 400.0)  # 仅用于 PNG，NPZ 保存原 HU。
PROGRESS_INTERVAL_SECONDS = 5

HEADER_TAGS = [
    "Modality", "ImageType", "PatientID", "StudyInstanceUID", "SeriesInstanceUID",
    "SOPInstanceUID", "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing",
    "Rows", "Columns", "NumberOfFrames",
]
REPORT_FIELDS = [
    "patient_id", "study_uid", "series_uid", "nodule_id", "label", "median_malignancy",
    "n_valid_scores", "mask_readers", "consensus_votes_required", "slice_thickness_mm",
    "native_slice_spacing_median_mm", "native_max_gap_in_voi_mm", "native_mask_voxels",
    "resampled_mask_voxels", "native_mask_extent_xyz_mm", "padding_fraction",
    "status", "qc_flags", "detail", "volume_path", "qc_image_path",
]


class InputError(ValueError):
    pass


class Outline(NamedTuple):
    sop_uid: str
    xy: tuple
    inclusion: bool
    xml_z_mm: float


class Plane(NamedTuple):
    files: tuple
    origin_xyz: np.ndarray


@dataclass
class CtSeries:
    planes: list
    uid_to_plane: dict
    direction: np.ndarray
    spacing_yx: np.ndarray
    shape_yx: tuple
    z_positions: np.ndarray


@dataclass
class Consensus:
    planes: dict
    offset_xy: np.ndarray
    center_xyz: np.ndarray
    bounds_lo_xyz: np.ndarray
    bounds_hi_xyz: np.ndarray
    voxel_count: int
    votes_required: int
    touches_ct_edge: bool


def duration(seconds):
    minutes, seconds = divmod(round(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02}:{minutes:02}:{seconds:02}"


def track(items, title, unit, every_item=False):
    total = len(items)
    started = last_report = monotonic()
    print(f"{title} 开始，共 {total:,} {unit}", flush=True)
    for completed, item in enumerate(items, start=1):
        yield item
        now = monotonic()
        if completed == total:
            break
        if every_item or now - last_report >= PROGRESS_INTERVAL_SECONDS:
            elapsed = now - started
            remaining = elapsed * (total - completed) / completed
            print(f"{title} {completed:,}/{total:,}（{completed / total:.1%}），"
                  f"已用 {duration(elapsed)}，预计本阶段剩余 {duration(remaining)}", flush=True)
            last_report = now
    print(f"{title} 完成，用时 {duration(monotonic() - started)}", flush=True)


def read_csv(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def load_inputs():
    candidates = read_csv(STEP1_DIR / "nodules_h1.csv")
    rows = read_csv(STEP1_DIR / "series_inventory.csv")
    by_series = {(row["study_uid"], row["series_uid"]): row for row in rows}
    if not candidates or len(candidates) != len({row["nodule_id"] for row in candidates}):
        raise InputError("nodules_h1.csv is empty or contains duplicate nodule IDs")
    if len(by_series) != len(rows):
        raise InputError("series_inventory.csv contains duplicate CT series")
    for row in candidates:
        key = (row["study_uid"], row["series_uid"])
        series = by_series.get(key)
        nodule_id = row["nodule_id"]
        if not nodule_id or any(not (c.isascii() and (c.isalnum() or c in "-_")) for c in nodule_id):
            raise InputError(f"Invalid nodule ID: {nodule_id!r}")
        if not series or any(row[field] != series[field] for field in ("patient_id", "xml_path")):
            raise InputError(f"Series manifest and nodule manifest disagree for {nodule_id}")
        if row["main_h1"] != "1" or row["label"] not in {"0", "1"}:
            raise InputError(f"Invalid H1 eligibility or label for {nodule_id}")
    return candidates, by_series


def read_xml(path):
    root = ET.parse(path).getroot()
    for element in root.iter():
        element.tag = element.tag.rsplit("}", 1)[-1].lower()
    return root


def reader_outlines(nodule, root):
    sessions = root.findall("readingsession")
    by_reader = {}
    for ref in json.loads(nodule["reader_annotations_json"]):
        reader = int(ref["reader_session"])
        index = int(ref["xml_nodule_index"])
        if not 1 <= reader <= len(sessions) or reader in by_reader or index < 1:
            raise InputError("Reader reference or reading-session count is inconsistent")
        annotations = sessions[reader - 1].findall("unblindedreadnodule")
        if index > len(annotations):
            raise InputError("Nodule reference is missing in its reading session")
        annotation = annotations[index - 1]
        if annotation.findtext("noduleid", "").strip() != ref["xml_nodule_id"]:
            raise InputError("Nodule ID in the XML differs from the step 1 manifest")
        outlines = []
        for roi in annotation.findall("roi"):
            xy = tuple((int(edge.findtext("xcoord")), int(edge.findtext("ycoord")))
                       for edge in roi.findall("edgemap"))
            if len(set(xy)) < 3:
                continue
            inclusion = roi.findtext("inclusion", "").strip().upper()
            if inclusion not in {"TRUE", "FALSE"}:
                raise InputError("Invalid inclusion flag in a referenced contour")
            outlines.append(Outline(roi.findtext("imagesop_uid", "").strip(), xy,
                                    inclusion == "TRUE", float(roi.findtext("imagezposition"))))
        if not any(outline.inclusion for outline in outlines):
            raise InputError("A referenced reader has no positive contour")
        by_reader[reader] = outlines
    if len(by_reader) < 3 or len(by_reader) != int(nodule["n_readers"]):
        raise InputError("Usable reader count differs from the H1 manifest")
    return by_reader.values()


def select_pilot(candidates, by_series):
    by_xml = defaultdict(list)
    for row in candidates:
        by_xml[row["xml_path"]].append(row)
    ranked = []
    for path, group in track(sorted(by_xml.items()), "[1/3] 评估试跑候选的轮廓大小", "份 XML"):
        xml = read_xml(path)
        for row in group:
            series = by_series[row["study_uid"], row["series_uid"]]
            dy, dx = json.loads(series["pixel_spacing_mm_json"])
            included = [roi for reader in reader_outlines(row, xml) for roi in reader if roi.inclusion]
            xy = np.concatenate([np.asarray(roi.xy) for roi in included], axis=0)
            span_xy = np.ptp(xy, axis=0) * (dx, dy)
            span_z = np.ptp([roi.xml_z_mm for roi in included])
            raw_thickness = series["slice_thickness_mm"]
            thickness = float(raw_thickness) if raw_thickness else np.nan
            ranked.append((float(max(span_z, *span_xy)), row["nodule_id"], thickness, row))
    ranked.sort(key=lambda item: (item[0], item[1]))
    reverse = ranked[::-1]

    selected, patients = [], set()

    def pick(pool):
        for _, _, _, row in pool:
            if row["patient_id"] not in patients:
                selected.append(row)
                patients.add(row["patient_id"])
                return

    for label in ("0", "1"):
        for thick in (False, True):
            for pool in (ranked, reverse):
                if len(selected) < PILOT_NODULES:
                    pick(item for item in pool if item[3]["label"] == label
                         and np.isfinite(item[2]) and (item[2] > 2.5) == thick)
    for score in (2.5, 3.5):
        if len(selected) < PILOT_NODULES:
            pick(item for item in ranked if float(item[3]["median_malignancy"]) == score)
    while len(selected) < min(PILOT_NODULES, len(ranked)):
        previous_count = len(selected)
        pick(ranked)
        if len(selected) == previous_count:
            break
    return selected


def dicom_direction(orientation):
    x, y = orientation.reshape(2, 3)
    axes = orientation.reshape(2, 3)
    if not np.allclose(axes @ axes.T, np.eye(2), atol=0.005):
        raise InputError("Invalid DICOM image orientation")
    x = x / np.linalg.norm(x)
    y = y - np.dot(y, x) * x
    y = y / np.linalg.norm(y)
    return np.column_stack((x, y, np.cross(x, y)))


def load_ct_series(row):
    sources = []
    for folder in json.loads(row["dicom_dirs_json"]):
        sources.extend(path for path in Path(folder).iterdir()
                       if path.is_file() and path.suffix.lower() in {".dcm", ".dicom", ""})
    slices = {}
    for path in sorted(sources):
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True, specific_tags=HEADER_TAGS)
        except InvalidDicomError:
            continue
        if (str(ds.get("Modality", "")), str(ds.get("StudyInstanceUID", "")), str(ds.get("SeriesInstanceUID", ""))) != (
            "CT", row["study_uid"], row["series_uid"]
        ):
            continue
        image_type = str(ds.get("ImageType", "")).upper()
        if "LOCALIZER" in image_type or "SCOUT" in image_type:
            continue
        if str(ds.PatientID).strip() != row["patient_id"] or int(ds.get("NumberOfFrames", 1)) != 1:
            raise InputError("Patient ID mismatch or unsupported multi-frame CT")
        uid = str(ds.SOPInstanceUID)
        origin = np.asarray(ds.ImagePositionPatient, dtype=float)
        orientation = np.asarray(ds.ImageOrientationPatient, dtype=float)
        spacing = np.asarray(ds.PixelSpacing, dtype=float)
        shape = (int(ds.Rows), int(ds.Columns))
        if (origin.shape, orientation.shape, spacing.shape) != ((3,), (6,), (2,)):
            raise InputError("Invalid CT geometry in a DICOM header")
        if not np.isfinite(np.r_[origin, orientation, spacing]).all() or min(spacing) <= 0 or min(shape) <= 0:
            raise InputError("Non-finite or non-positive DICOM geometry")
        if not slices:
            reference = orientation
            reference_shape = shape
            reference_spacing = spacing
            direction = dicom_direction(reference)
        if (shape != reference_shape or not np.allclose(spacing, reference_spacing, atol=1e-5, rtol=0)
                or not np.allclose(orientation, reference, atol=1e-4, rtol=0)):
            raise InputError("Mixed in-plane geometry within a CT series")
        physical_xyz = direction.T @ origin
        if uid in slices:
            if not np.allclose(slices[uid][1], physical_xyz, atol=1e-4, rtol=0):
                raise InputError("Duplicate DICOM slice UID with conflicting physical positions")
            continue
        slices[uid] = (path, physical_xyz)

    if len(slices) != int(row["slice_count"]) or len(slices) < 2:
        raise InputError(f"Expected {row['slice_count']} slices from step 1, found {len(slices)}")

    planes = []
    uid_to_plane = {}
    for uid, (path, origin) in sorted(slices.items(), key=lambda item: (item[1][1][2], item[0])):
        if planes and abs(planes[-1].origin_xyz[2] - origin[2]) < 1e-4:
            last = planes[-1]
            if not np.allclose(last.origin_xyz, origin, atol=1e-4, rtol=0):
                raise InputError("Duplicate slice plane with conflicting in-plane origins")
            planes[-1] = Plane(last.files + (path,), last.origin_xyz)
        else:
            planes.append(Plane((path,), origin))
        uid_to_plane[uid] = len(planes) - 1
    if len(planes) < 2:
        raise InputError("Fewer than two distinct physical slice positions")
    positions = np.array([plane.origin_xyz[2] for plane in planes])
    return CtSeries(planes, uid_to_plane, direction, reference_spacing, reference_shape, positions)


@lru_cache(maxsize=24)
def read_hu_plane(files):
    result = None
    for path in files:
        ds = pydicom.dcmread(path)
        if "ModalityLUTSequence" not in ds and not ("RescaleSlope" in ds and "RescaleIntercept" in ds):
            raise InputError(f"CT slice lacks a stored-value to HU transform: {path.name}")
        if str(ds.get("RescaleType", "HU")).strip().upper() not in {"", "HU"}:
            raise InputError(f"Unexpected CT intensity units in {path.name}")
        stored = ds.pixel_array
        image_hu = apply_modality_lut(stored, ds).astype(np.float32)
        if image_hu.ndim != 2 or not np.isfinite(image_hu).all():
            raise InputError(f"Invalid CT pixel array in {path.name}")
        if "PixelPaddingValue" in ds:
            value = int(ds.PixelPaddingValue)
            lower, upper = sorted((value, int(ds.get("PixelPaddingRangeLimit", value))))
            image_hu[(stored >= lower) & (stored <= upper)] = AIR_HU
        if result is not None and not np.array_equal(image_hu, result):
            raise InputError("Duplicate CT images at the same physical slice position contain different pixels")
        result = image_hu
    return result


def build_consensus(ct, readers):
    included = [np.asarray(roi.xy) for reader in readers for roi in reader if roi.inclusion]
    points = np.concatenate(included, axis=0)
    offset = points.min(axis=0)
    width, height = points.max(axis=0) - offset + 1
    rows, columns = ct.shape_yx
    shape = (int(height), int(width))
    votes = {}
    for reader in readers:
        outlines_by_plane = defaultdict(list)
        for roi in reader:
            if roi.sop_uid not in ct.uid_to_plane:
                raise InputError("A saved ROI references a missing CT slice UID")
            if any(not (0 <= x < columns and 0 <= y < rows) for x, y in roi.xy):
                raise InputError("A saved contour extends outside the input image")
            outlines_by_plane[ct.uid_to_plane[roi.sop_uid]].append(roi)

        for plane, outlines in outlines_by_plane.items():
            image = Image.new("L", (shape[1], shape[0]))
            draw = ImageDraw.Draw(image)
            # First fill the inclusion polygons, then remove any enclosed holes.
            for roi in sorted(outlines, key=lambda mark: not mark.inclusion):
                local = [(int(x - offset[0]), int(y - offset[1])) for x, y in roi.xy]
                draw.polygon(local, fill=int(roi.inclusion))
            if plane not in votes:
                votes[plane] = np.zeros(shape, dtype=np.uint8)
            votes[plane] += np.asarray(image)

    needed = int(np.ceil(len(readers) * CONSENSUS_FRACTION))
    z = ct.z_positions
    z_edges = np.r_[z[0] - (z[1] - z[0]) / 2, (z[:-1] + z[1:]) / 2,
                    z[-1] + (z[-1] - z[-2]) / 2]
    spacing_xy = ct.spacing_yx[::-1]
    mask_planes = {}
    weighted_center = np.zeros(3)
    total_weight = 0.0
    voxel_count = 0
    bounds_lo = np.full(3, np.inf)
    bounds_hi = np.full(3, -np.inf)
    touches_ct_edge = False
    for plane, vote in votes.items():
        mask = vote >= needed
        yy, xx = np.nonzero(mask)
        if not len(xx):
            continue
        mask_planes[plane] = mask.astype(np.uint8)
        origin = ct.planes[plane].origin_xyz
        coordinates = np.column_stack((xx, yy)) + offset
        xy = origin[:2] + coordinates * spacing_xy
        weight = len(xx) * (z_edges[plane + 1] - z_edges[plane])
        weighted_center += np.r_[xy.mean(axis=0), origin[2]] * weight
        total_weight += weight
        voxel_count += len(xx)
        bounds_lo = np.minimum(bounds_lo, np.r_[xy.min(axis=0) - spacing_xy / 2, z_edges[plane]])
        bounds_hi = np.maximum(bounds_hi, np.r_[xy.max(axis=0) + spacing_xy / 2, z_edges[plane + 1]])
        touches_ct_edge |= (
            plane in (0, len(z) - 1) or coordinates[:, 0].min() == 0
            or coordinates[:, 0].max() == columns - 1 or coordinates[:, 1].min() == 0
            or coordinates[:, 1].max() == rows - 1
        )
    if not mask_planes:
        raise InputError(f"Consensus mask is empty at {needed}/{len(readers)} votes")
    return Consensus(mask_planes, offset, weighted_center / total_weight, bounds_lo, bounds_hi,
                     voxel_count, needed, bool(touches_ct_edge))


def sample_ct_plane(ct, index, grid_x, grid_y):
    plane = ct.planes[index]
    row_coord = (grid_y - plane.origin_xyz[1]) / ct.spacing_yx[0]
    col_coord = (grid_x - plane.origin_xyz[0]) / ct.spacing_yx[1]
    height, width = ct.shape_yx
    valid = (row_coord >= 0) & (row_coord <= height - 1) & (col_coord >= 0) & (col_coord <= width - 1)
    image = map_coordinates(read_hu_plane(plane.files), [row_coord, col_coord],
                            order=1, mode="constant", cval=AIR_HU, prefilter=False)
    return image, valid, row_coord, col_coord


def crop_voi(ct, consensus):
    offsets = (np.arange(VOI_SIZE) - (VOI_SIZE - 1) / 2) * SPACING_MM
    grid_x, grid_y = np.meshgrid(consensus.center_xyz[0] + offsets, consensus.center_xyz[1] + offsets)
    out_z = consensus.center_xyz[2] + offsets
    shape = (VOI_SIZE, VOI_SIZE, VOI_SIZE)
    image = np.full(shape, AIR_HU, dtype=np.float32)
    mask = np.zeros(shape, dtype=np.uint8)
    z = ct.z_positions
    valid_count = 0
    for plane, position in enumerate(out_z):
        if position < z[0] - 1e-6 or position > z[-1] + 1e-6:
            continue
        position = float(np.clip(position, z[0], z[-1]))
        high = int(np.searchsorted(z, position, side="left"))
        low = high if abs(z[high] - position) < 1e-6 else high - 1
        high_image, valid_high, high_y, high_x = sample_ct_plane(ct, high, grid_x, grid_y)
        if low == high:
            image[plane] = high_image
            valid_count += int(valid_high.sum())
            nearest, native_y, native_x = high, high_y, high_x
        else:
            low_image, valid_low, low_y, low_x = sample_ct_plane(ct, low, grid_x, grid_y)
            fraction = (position - z[low]) / (z[high] - z[low])
            valid_both = valid_low & valid_high
            blended = low_image + fraction * (high_image - low_image)
            image[plane] = np.where(valid_both, blended, AIR_HU)
            valid_count += int(valid_both.sum())
            nearest, native_y, native_x = (low, low_y, low_x) if fraction < 0.5 else (high, high_y, high_x)

        if nearest in consensus.planes:
            mask[plane] = map_coordinates(
                consensus.planes[nearest], [native_y - consensus.offset_xy[1], native_x - consensus.offset_xy[0]],
                order=0, mode="grid-constant", cval=0, prefilter=False,
            )

    origin_lps = ct.direction @ (consensus.center_xyz + offsets[0])
    patch_min = consensus.center_xyz - VOI_SIZE * SPACING_MM / 2
    patch_max = consensus.center_xyz + VOI_SIZE * SPACING_MM / 2
    flags = []
    if np.any(consensus.bounds_lo_xyz < patch_min - 1e-6) or np.any(consensus.bounds_hi_xyz > patch_max + 1e-6):
        flags.append("native_mask_extends_beyond_voi")
    if not mask.any():
        flags.append("empty_resampled_mask")
    if any(edge.any() for axis in (0, 1, 2) for edge in (mask.take(0, axis), mask.take(-1, axis))):
        flags.append("mask_touches_voi_boundary")
    if consensus.touches_ct_edge:
        flags.append("native_mask_touches_ct_boundary")
    if valid_count < image.size:
        flags.append("ct_padding_in_voi")
    intervals = np.diff(z)
    typical = float(np.median(intervals))
    within_voi = (z[:-1] < patch_max[2]) & (z[1:] > patch_min[2])
    max_gap = float(intervals[within_voi].max()) if within_voi.any() else 0.0
    if max_gap > 1.5 * typical + 0.1:
        flags.append("irregular_slice_gap_in_voi")
    return image, mask, origin_lps, flags, 1 - valid_count / image.size, typical, max_gap


@contextmanager
def atomic_file(path, **options):
    staged = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False, **options) as handle:
            staged = Path(handle.name)
            yield handle
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def save_overlay(path, image_hu, mask, row, flags):
    tile = 256
    canvas = Image.new("RGB", (3 * tile, tile + 78), color=(18, 19, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 7), f"{row['patient_id']} | {row['nodule_id']} | label {row['label']}", fill="white")
    draw.text((10, 25), f"{VOI_SIZE} x {VOI_SIZE} x {VOI_SIZE} | {SPACING_MM:g} mm iso | displayed at largest mask cross-section",
              fill=(204, 213, 221))
    text = "Mask outline: yellow | " + (", ".join(flags) if flags else "visual review pending")
    draw.text((10, tile + 60), text[:124], fill=(253, 207, 101))
    low, high = PREVIEW_WINDOW_HU
    for axis, title in enumerate(("Axial", "Coronal", "Sagittal")):
        areas = mask.sum(axis=tuple(dim for dim in (0, 1, 2) if dim != axis))
        index = int(areas.argmax()) if areas.any() else VOI_SIZE // 2
        hu_slice = image_hu.take(index, axis=axis)
        region = mask.take(index, axis=axis).astype(bool)
        gray = (255 * np.clip((hu_slice - low) / (high - low), 0, 1)).astype(np.uint8)
        color = np.repeat(gray[..., None], 3, axis=-1)
        outline = region & ~binary_erosion(region)
        color[outline] = (255, 215, 50)
        panel = Image.fromarray(color).resize((tile, tile), Image.Resampling.NEAREST)
        canvas.paste(panel, (axis * tile, 51))
        draw.text((axis * tile + 10, 39), f"{title} | index {index}", fill="white")
    with atomic_file(path) as file:
        canvas.save(file, format="PNG")


def extract_nodule(row, series, ct, xml, volume_dir, qc_dir):
    readers = list(reader_outlines(row, xml))
    consensus = build_consensus(ct, readers)
    image, mask, origin_lps, flags, padding, native_spacing, max_gap = crop_voi(ct, consensus)
    volume = volume_dir / f"{row['nodule_id']}.npz"
    qc_image = qc_dir / f"{row['nodule_id']}.png"
    with atomic_file(volume) as file:
        np.savez_compressed(file, image_hu=image, mask=mask, array_order="zyx",
                            spacing_xyz_mm=np.full(3, SPACING_MM), origin_lps_mm=origin_lps,
                            direction_lps=ct.direction, center_lps_mm=ct.direction @ consensus.center_xyz,
                            nodule_id=row["nodule_id"], patient_id=row["patient_id"],
                            series_uid=row["series_uid"], label=np.uint8(int(row["label"])))
    save_overlay(qc_image, image, mask, row, flags)
    return {
        "mask_readers": len(readers), "consensus_votes_required": consensus.votes_required,
        "slice_thickness_mm": series["slice_thickness_mm"],
        "native_slice_spacing_median_mm": round(native_spacing, 4),
        "native_max_gap_in_voi_mm": round(max_gap, 4),
        "native_mask_voxels": consensus.voxel_count, "resampled_mask_voxels": int(mask.sum()),
        "native_mask_extent_xyz_mm": json.dumps(np.round(consensus.bounds_hi_xyz - consensus.bounds_lo_xyz, 3).tolist()),
        "padding_fraction": round(padding, 6), "status": "flagged_for_review" if flags else "awaiting_visual_review",
        "qc_flags": " | ".join(flags), "volume_path": str(volume), "qc_image_path": str(qc_image),
    }


def run_extraction(selected, by_series, volume_dir, qc_dir):
    selected = sorted(selected, key=lambda row: (row["study_uid"], row["series_uid"], row["nodule_id"]))
    reports = []
    cached_key = None
    case_error = None
    recoverable = (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ET.ParseError)
    for row in track(selected, "[2/3] 生成 3D VOI、掩膜和叠加图", "个结节", every_item=RUN_MODE == "pilot"):
        key = (row["study_uid"], row["series_uid"])
        series = by_series[key]
        report = {name: row[name] for name in (
            "patient_id", "study_uid", "series_uid", "nodule_id", "label", "median_malignancy", "n_valid_scores"
        )}
        if RUN_MODE == "pilot":
            print(f"[2/3] 正在处理 {row['patient_id']} {row['nodule_id']}", flush=True)
        if cached_key != key:
            cached_key = key
            case_error = None
            try:
                ct = load_ct_series(series)
                xml = read_xml(series["xml_path"])
            except recoverable as error:
                case_error = f"{type(error).__name__}: {error}"
        try:
            if case_error is not None:
                raise InputError(case_error)
            report.update(extract_nodule(row, series, ct, xml, volume_dir, qc_dir))
        except recoverable as error:
            report.update(status="failed", detail=f"{type(error).__name__}: {error}")
        reports.append(report)
        if RUN_MODE == "pilot" or report["status"] == "failed":
            detail = report.get("detail") or report.get("qc_flags") or "叠加图待查看"
            print(f"[2/3] {row['patient_id']} {row['nodule_id']} | {report['status']} | {detail}", flush=True)
    return reports


def main():
    started = monotonic()
    if RUN_MODE not in ("pilot", "main") or PILOT_NODULES < 1:
        raise SystemExit('RUN_MODE must be "pilot" or "main" and PILOT_NODULES must be positive')
    if VOI_SIZE < 2 or SPACING_MM <= 0 or not 0 < CONSENSUS_FRACTION <= 1:
        raise SystemExit("Invalid VOI grid or consensus setting")
    candidates, by_series = load_inputs()
    output = EXPERIMENT_ROOT / "step2" / RUN_MODE
    volume_dir = output / "volumes"
    qc_dir = output / "qc"
    if RUN_MODE == "pilot":
        selected = select_pilot(candidates, by_series)
    else:
        print(f"[1/3] 从 H1 清单载入 {len(candidates):,} 个候选结节", flush=True)
        selected = candidates

    volume_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)
    print(f"[2/3] 模式 {RUN_MODE}，候选尺寸 {VOI_SIZE}³，体素间距 {SPACING_MM:g} mm", flush=True)
    reports = run_extraction(selected, by_series, volume_dir, qc_dir)

    print("[3/3] 写出清单和汇总", flush=True)
    with atomic_file(output / "voi_inventory.csv", mode="w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(reports)
    summary = {
        "mode": RUN_MODE, "input_manifest": str(STEP1_DIR / "nodules_h1.csv"),
        "sampled_nodules": len(reports), "sampled_patients": len({row["patient_id"] for row in reports}),
        "label_counts": dict(Counter(row["label"] for row in reports)),
        "status_counts": dict(Counter(row["status"] for row in reports)),
        "qc_flag_counts": dict(Counter(flag for row in reports for flag in row.get("qc_flags", "").split(" | ") if flag)),
        "shape_zyx": [VOI_SIZE] * 3, "spacing_xyz_mm": [SPACING_MM] * 3,
        "consensus_fraction": CONSENSUS_FRACTION, "elapsed_seconds": round(monotonic() - started, 2),
    }
    with atomic_file(output / "summary.json", mode="w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")
    print(json.dumps(summary, indent=2), flush=True)
    print(f"处理完成，总用时 {duration(monotonic() - started)}。结果目录 {output}", flush=True)
    if all(report["status"] == "failed" for report in reports):
        raise SystemExit("No VOIs were generated. Check the detail column in voi_inventory.csv.")


if __name__ == "__main__":
    main()
