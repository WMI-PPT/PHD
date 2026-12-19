"""Build nodule-centred HU volumes, consensus masks, and QC overlays for H1.

Python 3.10+ with pydicom 3, numpy, scipy, and Pillow. The input is step 1's
manifests. Arrays are indexed z, y, x and the geometry is recorded in DICOM LPS.
"""

import csv
import json
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, replace
from functools import lru_cache
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import monotonic
from typing import NamedTuple
from zipfile import BadZipFile

import numpy as np
import pydicom
from PIL import Image, ImageDraw
from pydicom.errors import InvalidDicomError
from pydicom.pixels import apply_modality_lut
from scipy.ndimage import binary_erosion, map_coordinates


# 全量模式读取 nodules_h1.csv 的全部候选结节。改为 "pilot" 可再次试跑。
RUN_MODE = "main"
# 本次重新提取全部候选结节。需要仅补跑失败例时才设置为 True。
RETRY_FAILED_ONLY = False
PILOT_NODULES = 10
EXPERIMENT_ROOT = Path(r"H:\LIDC-IDRI-H1")
STEP1_DIR = EXPERIMENT_ROOT / "step1"

# 固定 64 mm 立方体，以共识掩膜的三维包围盒中心为裁剪中心。
VOI_SIZE = 64
SPACING_MM = 1.0
VOI_CENTER_METHOD = "consensus_bbox_midpoint"
CONSENSUS_FRACTION = 0.50
AIR_HU = -1024.0
PREVIEW_WINDOW_HU = (-1000.0, 400.0)  # 仅用于 PNG，NPZ 保存原 HU。
QC_TILE = 256
QC_PANEL_TOP = 51
PROGRESS_INTERVAL_SECONDS = 5

HEADER_TAGS = [
    "Modality", "ImageType", "PatientID", "StudyInstanceUID", "SeriesInstanceUID",
    "SOPInstanceUID", "ImagePositionPatient", "ImageOrientationPatient", "PixelSpacing",
    "Rows", "Columns", "NumberOfFrames", "AcquisitionNumber", "InstanceNumber",
]
REPORT_FIELDS = [
    "patient_id", "study_uid", "series_uid", "nodule_id", "label", "median_malignancy",
    "n_valid_scores", "mask_readers", "consensus_votes_required", "slice_thickness_mm",
    "native_slice_spacing_median_mm", "native_max_gap_in_voi_mm", "native_mask_voxels",
    "resampled_mask_voxels", "native_mask_extent_xyz_mm", "padding_fraction",
    "status", "qc_flags", "detail", "volume_path", "qc_image_path",
    "duplicate_ct_plane_choices_json",
    "image_sha256", "mask_sha256", "output_audit", "audit_detail", "pilot_comparison",
]


class InputError(ValueError):
    pass


class Outline(NamedTuple):
    sop_uid: str
    xy: tuple
    inclusion: bool
    xml_z_mm: float


class CtSlice(NamedTuple):
    path: Path
    sop_uid: str
    acquisition_number: str
    instance_number: str


class Plane(NamedTuple):
    sources: tuple
    origin_xyz: np.ndarray

    @property
    def files(self):
        return tuple(source.path for source in self.sources)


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
    bounds_lo_xyz: np.ndarray
    bounds_hi_xyz: np.ndarray
    voxel_count: int
    votes_required: int
    touches_ct_edge: bool

    @property
    def center_xyz(self):
        return (self.bounds_lo_xyz + self.bounds_hi_xyz) / 2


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
    for path, group in track(sorted(by_xml.items()), "[1/4] 评估试跑候选的轮廓大小", "份 XML"):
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
        acquisition = ds.get("AcquisitionNumber")
        instance = ds.get("InstanceNumber")
        source = CtSlice(path, uid, "" if acquisition is None else str(acquisition).strip(),
                         "" if instance is None else str(instance).strip())
        slices[uid] = (source, physical_xyz)

    if len(slices) != int(row["slice_count"]) or len(slices) < 2:
        raise InputError(f"Expected {row['slice_count']} slices from step 1, found {len(slices)}")

    planes = []
    uid_to_plane = {}
    for uid, (source, origin) in sorted(slices.items(), key=lambda item: (item[1][1][2], item[0])):
        if planes and abs(planes[-1].origin_xyz[2] - origin[2]) < 1e-4:
            last = planes[-1]
            if not np.allclose(last.origin_xyz, origin, atol=1e-4, rtol=0):
                raise InputError("Duplicate slice plane with conflicting in-plane origins")
            planes[-1] = Plane(last.sources + (source,), last.origin_xyz)
        else:
            planes.append(Plane((source,), origin))
        uid_to_plane[uid] = len(planes) - 1
    if len(planes) < 2:
        raise InputError("Fewer than two distinct physical slice positions")
    positions = np.array([plane.origin_xyz[2] for plane in planes])
    return CtSeries(planes, uid_to_plane, direction, reference_spacing, reference_shape, positions)


def resolve_duplicate_planes(ct, readers):
    duplicates = [index for index, plane in enumerate(ct.planes) if len(plane.sources) > 1]
    if not duplicates:
        return ct, []

    roi_uids = {outline.sop_uid for reader in readers for outline in reader}
    referenced_planes = {ct.uid_to_plane[uid] for uid in roi_uids if uid in ct.uid_to_plane}
    acquisitions = {source.acquisition_number for index in referenced_planes
                    for source in ct.planes[index].sources if source.sop_uid in roi_uids}
    planes = list(ct.planes)
    choices = []
    for index in duplicates:
        plane = planes[index]
        candidates = [source for source in plane.sources if source.sop_uid in roi_uids]
        reason = "referenced_by_xml"
        if not candidates and len(acquisitions) == 1 and "" not in acquisitions:
            candidates = [source for source in plane.sources if source.acquisition_number in acquisitions]
            reason = "matches_xml_referenced_acquisition"
        if len(candidates) != 1:
            # The decoder can still accept identical pixels and reports genuinely unresolved conflicts.
            continue
        chosen = candidates[0]
        planes[index] = Plane((chosen,), plane.origin_xyz)
        choices.append({
            "slice_position_mm": round(float(plane.origin_xyz[2]), 6),
            "selected_sop_uid": chosen.sop_uid,
            "selected_acquisition_number": chosen.acquisition_number,
            "selected_instance_number": chosen.instance_number,
            "other_sop_uids": [source.sop_uid for source in plane.sources if source != chosen],
            "reason": reason,
        })
    return replace(ct, planes=planes), choices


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
    return Consensus(mask_planes, offset, bounds_lo, bounds_hi, voxel_count, needed,
                     bool(touches_ct_edge))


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
    center = consensus.center_xyz
    offsets = (np.arange(VOI_SIZE) - (VOI_SIZE - 1) / 2) * SPACING_MM
    grid_x, grid_y = np.meshgrid(center[0] + offsets, center[1] + offsets)
    out_z = center[2] + offsets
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

    origin_lps = ct.direction @ (center + offsets[0])
    patch_min = center - VOI_SIZE * SPACING_MM / 2
    patch_max = center + VOI_SIZE * SPACING_MM / 2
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


def overlay_panel(image_hu, mask, axis):
    areas = mask.sum(axis=tuple(dim for dim in (0, 1, 2) if dim != axis))
    index = int(areas.argmax()) if areas.any() else VOI_SIZE // 2
    hu_slice = image_hu.take(index, axis=axis)
    region = mask.take(index, axis=axis).astype(bool)
    low, high = PREVIEW_WINDOW_HU
    gray = (255 * np.clip((hu_slice - low) / (high - low), 0, 1)).astype(np.uint8)
    color = np.repeat(gray[..., None], 3, axis=-1)
    outline = region & ~binary_erosion(region)
    color[outline] = (255, 215, 50)
    panel = Image.fromarray(color).resize((QC_TILE, QC_TILE), Image.Resampling.NEAREST)
    return panel, index


def save_overlay(path, image_hu, mask, row, flags):
    tile = QC_TILE
    canvas = Image.new("RGB", (3 * tile, tile + 78), color=(18, 19, 22))
    draw = ImageDraw.Draw(canvas)
    draw.text((10, 7), f"{row['patient_id']} | {row['nodule_id']} | label {row['label']}", fill="white")
    draw.text((10, 25), f"{VOI_SIZE} x {VOI_SIZE} x {VOI_SIZE} | {SPACING_MM:g} mm iso | displayed at largest mask cross-section",
              fill=(204, 213, 221))
    text = "Mask outline: yellow | " + (", ".join(flags) if flags else "visual review pending")
    draw.text((10, tile + 60), text[:124], fill=(253, 207, 101))
    for axis, title in enumerate(("Axial", "Coronal", "Sagittal")):
        panel, index = overlay_panel(image_hu, mask, axis)
        canvas.paste(panel, (axis * tile, QC_PANEL_TOP))
        draw.text((axis * tile + 10, 39), f"{title} | index {index}", fill="white")
    with atomic_file(path) as file:
        canvas.save(file, format="PNG")


def array_sha256(array):
    return sha256(np.ascontiguousarray(array)).hexdigest()


def extract_nodule(row, series, ct, xml, volume_dir, qc_dir):
    readers = list(reader_outlines(row, xml))
    ct, duplicate_choices = resolve_duplicate_planes(ct, readers)
    consensus = build_consensus(ct, readers)
    image, mask, origin_lps, flags, padding, native_spacing, max_gap = crop_voi(ct, consensus)
    volume = volume_dir / f"{row['nodule_id']}.npz"
    qc_image = qc_dir / f"{row['nodule_id']}.png"
    with atomic_file(volume) as file:
        np.savez_compressed(file, image_hu=image, mask=mask, array_order="zyx",
                            spacing_xyz_mm=np.full(3, SPACING_MM), origin_lps_mm=origin_lps,
                            direction_lps=ct.direction, center_lps_mm=ct.direction @ consensus.center_xyz,
                            native_bbox_ct_xyz_mm=np.stack((consensus.bounds_lo_xyz, consensus.bounds_hi_xyz)),
                            crop_center_method=VOI_CENTER_METHOD,
                            nodule_id=row["nodule_id"], patient_id=row["patient_id"],
                            series_uid=row["series_uid"], study_uid=row["study_uid"],
                            label=np.uint8(int(row["label"])))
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
        "duplicate_ct_plane_choices_json": json.dumps(duplicate_choices),
        "image_sha256": array_sha256(image), "mask_sha256": array_sha256(mask),
    }


def run_extraction(selected, by_series, volume_dir, qc_dir):
    selected = sorted(selected, key=lambda row: (row["study_uid"], row["series_uid"], row["nodule_id"]))
    reports = []
    cached_key = None
    case_error = None
    recoverable = (OSError, EOFError, ValueError, TypeError, KeyError, AttributeError, RuntimeError, ET.ParseError)
    for row in track(selected, "[2/4] 生成 3D VOI、掩膜和叠加图", "个结节", every_item=RUN_MODE == "pilot"):
        key = (row["study_uid"], row["series_uid"])
        series = by_series[key]
        report = {name: row[name] for name in (
            "patient_id", "study_uid", "series_uid", "nodule_id", "label", "median_malignancy", "n_valid_scores"
        )}
        if RUN_MODE == "pilot":
            print(f"[2/4] 正在处理 {row['patient_id']} {row['nodule_id']}", flush=True)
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
            print(f"[2/4] {row['patient_id']} {row['nodule_id']} | {report['status']} | {detail}", flush=True)
    return reports


def get_pilot_references():
    if RUN_MODE != "main":
        return {}, "pilot_mode"
    pilot = EXPERIMENT_ROOT / "step2" / "pilot"
    if not (pilot / "summary.json").is_file() or not (pilot / "voi_inventory.csv").is_file():
        return {}, "pilot_files_not_found"
    try:
        settings = json.loads((pilot / "summary.json").read_text(encoding="utf-8-sig"))
        expected = {
            "shape_zyx": [VOI_SIZE] * 3, "spacing_xyz_mm": [SPACING_MM] * 3,
            "crop_center_method": VOI_CENTER_METHOD, "consensus_fraction": CONSENSUS_FRACTION,
        }
        if any(settings.get(key) != value for key, value in expected.items()):
            return {}, "pilot_settings_differ"
        references = {}
        for row in read_csv(pilot / "voi_inventory.csv"):
            if row["status"] == "awaiting_visual_review" and row.get("output_audit", "passed") == "passed":
                path = Path(row["volume_path"])
                if path.parent == pilot / "volumes" and path.is_file():
                    references[row["nodule_id"]] = path
        return references, "available" if references else "no_matching_pilot_volumes"
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        print(f"[3/4] 试跑对照清单无法读取：{error}", flush=True)
        return {}, "pilot_reference_unreadable"


def check_saved_geometry(data, report, flags):
    spacing = data["spacing_xyz_mm"]
    direction = data["direction_lps"]
    origin = data["origin_lps_mm"]
    center = data["center_lps_mm"]
    bounds = data["native_bbox_ct_xyz_mm"]  # XYZ along the original CT's axes, in mm.
    if (spacing.shape, direction.shape, origin.shape, center.shape, bounds.shape) != ((3,), (3, 3), (3,), (3,), (2, 3)):
        raise InputError("Invalid spatial metadata dimensions")
    if not np.isfinite(np.r_[spacing, direction.ravel(), origin, center, bounds.ravel()]).all():
        raise InputError("Non-finite spatial metadata")
    if not np.allclose(spacing, SPACING_MM, atol=1e-6, rtol=0):
        raise InputError("Output voxel spacing is incorrect")
    if not (np.allclose(direction.T @ direction, np.eye(3), atol=1e-6, rtol=0)
            and abs(np.linalg.det(direction) - 1) <= 1e-6):
        raise InputError("Invalid DICOM LPS direction matrix")
    center_from_grid = origin + direction @ (spacing * (VOI_SIZE - 1) / 2)
    center_from_bbox = direction @ bounds.mean(axis=0)
    if not (np.allclose(center, center_from_grid, atol=1e-5, rtol=0)
            and np.allclose(center, center_from_bbox, atol=1e-5, rtol=0)):
        raise InputError("VOI grid is not aligned with the consensus bounding-box center")
    extent = bounds[1] - bounds[0]
    if np.any(extent <= 0) or not np.allclose(
        extent, json.loads(report["native_mask_extent_xyz_mm"]), atol=0.00051, rtol=0
    ):
        raise InputError("Native mask bounds differ from the inventory")
    extends_beyond = np.any(extent / 2 > VOI_SIZE * spacing / 2 + 1e-6)
    if bool(extends_beyond) != ("native_mask_extends_beyond_voi" in flags):
        raise InputError("Native mask clipping flag is inconsistent with the saved bounds")


def audit_saved_case(report, candidate, volume_dir, qc_dir, pilot_path):
    keys = ("nodule_id", "patient_id", "study_uid", "series_uid", "label", "median_malignancy", "n_valid_scores")
    if any(report[key] != candidate[key] for key in keys):
        raise InputError("Labels or identifiers differ from the step 1 manifest")
    stem = candidate["nodule_id"]
    volume_path = volume_dir / f"{stem}.npz"
    overlay_path = qc_dir / f"{stem}.png"
    if Path(report["volume_path"]) != volume_path or Path(report["qc_image_path"]) != overlay_path:
        raise InputError("Output paths do not correspond to this nodule ID")
    flags = set(report["qc_flags"].split(" | ")) if report["qc_flags"] else set()
    if bool(flags) != (report["status"] == "flagged_for_review"):
        raise InputError("QC flags and extraction status disagree")
    with np.load(volume_path, allow_pickle=False) as data:
        for key in ("nodule_id", "patient_id", "study_uid", "series_uid", "label"):
            if str(data[key].item()) != candidate[key]:
                raise InputError(f"NPZ {key} differs from the step 1 manifest")
        if data["array_order"].item() != "zyx" or data["crop_center_method"].item() != VOI_CENTER_METHOD:
            raise InputError("Unexpected NPZ axis order or crop-centering method")
        image, mask = data["image_hu"], data["mask"]
        if image.shape != (VOI_SIZE,) * 3 or mask.shape != image.shape:
            raise InputError("Invalid HU or mask array shape")
        if image.dtype != np.float32 or not np.isfinite(image).all() or image.min() == image.max():
            raise InputError("Invalid HU array dtype, range, or finite values")
        if mask.dtype != np.uint8 or np.any(mask > 1):
            raise InputError("Mask is not binary uint8")
        if array_sha256(image) != report["image_sha256"] or array_sha256(mask) != report["mask_sha256"]:
            raise InputError("HU or mask values differ from the arrays produced during extraction")
        n_mask = int(mask.sum())
        if n_mask != int(report["resampled_mask_voxels"]) or (n_mask == 0) != ("empty_resampled_mask" in flags):
            raise InputError("Mask voxel count or empty-mask flag is inconsistent")
        touches_voi = any(mask.take(index, axis=axis).any() for axis in (0, 1, 2) for index in (0, -1))
        if touches_voi != ("mask_touches_voi_boundary" in flags):
            raise InputError("Mask boundary flag is inconsistent with the saved mask")
        check_saved_geometry(data, report, flags)

        with Image.open(overlay_path) as preview:
            if preview.format != "PNG" or preview.size != (QC_TILE * 3, QC_TILE + 78):
                raise InputError("Invalid QC PNG format or dimensions")
            canvas = preview.convert("RGB")
            for axis in range(3):
                left = axis * QC_TILE
                actual = canvas.crop((left, QC_PANEL_TOP, left + QC_TILE, QC_PANEL_TOP + QC_TILE))
                expected, _ = overlay_panel(image, mask, axis)
                if actual.tobytes() != expected.tobytes():
                    raise InputError("QC overlay pixels do not match the saved CT and mask")

        if pilot_path is not None:
            with np.load(pilot_path, allow_pickle=False) as pilot:
                exact = (np.array_equal(image, pilot["image_hu"]) and np.array_equal(mask, pilot["mask"])
                         and all(np.array_equal(data[key], pilot[key]) for key in (
                             "nodule_id", "label", "origin_lps_mm", "direction_lps", "spacing_xyz_mm"
                         )))
            if not exact:
                report["pilot_comparison"] = "mismatch"
                raise InputError("Output differs from the same nodule in the matching pilot run")
            report["pilot_comparison"] = "identical"


def audit_outputs(reports, selected, volume_dir, qc_dir):
    expected = {row["nodule_id"]: row for row in selected}
    if Counter(row["nodule_id"] for row in reports) != Counter(list(expected)):
        raise InputError("Output inventory does not account for each selected nodule exactly once")
    pilot, pilot_status = get_pilot_references()
    recoverable = (OSError, EOFError, ValueError, TypeError, KeyError, BadZipFile)
    if pilot:
        print(f"[3/4] 找到 {len(pilot)} 个同配置的试跑体积可供对照", flush=True)
    for row in track(reports, "[3/4] 回读并核对 VOI、掩膜和叠加图", "个结节"):
        row["pilot_comparison"] = "not_available"
        row["audit_detail"] = ""
        if row["status"] == "failed":
            row["output_audit"] = "not_generated"
            continue
        pilot_path = pilot.get(row["nodule_id"])
        if pilot_path is not None:
            row["pilot_comparison"] = "not_verified"
        try:
            audit_saved_case(row, expected[row["nodule_id"]], volume_dir, qc_dir, pilot_path)
            row["output_audit"] = "passed"
        except recoverable as error:
            row["output_audit"] = "failed"
            row["audit_detail"] = f"{type(error).__name__}: {error}"
            print(f"[3/4] 核对异常 {row['patient_id']} {row['nodule_id']} | {row['audit_detail']}", flush=True)
    return pilot_status


def write_summary(path, summary):
    with atomic_file(path, mode="w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
        handle.write("\n")


def load_retry_plan(output, selected, input_manifest, manifest_digest):
    if RUN_MODE != "main" or not RETRY_FAILED_ONLY:
        return selected, []
    summary_path = output / "summary.json"
    inventory_path = output / "voi_inventory.csv"
    if not summary_path.exists() and not inventory_path.exists():
        return selected, []
    if not summary_path.is_file() or not inventory_path.is_file():
        raise InputError("Previous results are incomplete. Set RETRY_FAILED_ONLY = False for a full extraction.")
    previous = json.loads(summary_path.read_text(encoding="utf-8-sig"))
    settings = {
        "mode": RUN_MODE, "input_manifest": input_manifest, "planned_nodules": len(selected),
        "shape_zyx": [VOI_SIZE] * 3, "spacing_xyz_mm": [SPACING_MM] * 3,
        "crop_center_method": VOI_CENTER_METHOD, "consensus_fraction": CONSENSUS_FRACTION,
    }
    if (previous.get("run_state") not in {"finished", "finished_with_errors"}
            or any(previous.get(key) != value for key, value in settings.items())
            or previous.get("input_manifest_sha256", manifest_digest) != manifest_digest):
        raise InputError("Previous results use a different input or configuration. Set RETRY_FAILED_ONLY = False for a full extraction.")

    existing = read_csv(inventory_path)
    expected = {row["nodule_id"]: row for row in selected}
    if Counter(row["nodule_id"] for row in existing) != Counter(list(expected)):
        raise InputError("Previous inventory differs from the H1 cohort. Set RETRY_FAILED_ONLY = False for a full extraction.")
    todo_ids = set()
    retained = []
    for row in existing:
        candidate = expected[row["nodule_id"]]
        if any(row[key] != candidate[key] for key in (
            "patient_id", "study_uid", "series_uid", "label", "median_malignancy", "n_valid_scores"
        )):
            raise InputError("Previous labels or identifiers differ. Set RETRY_FAILED_ONLY = False for a full extraction.")
        if row["status"] == "failed" or row["output_audit"] != "passed":
            todo_ids.add(row["nodule_id"])
        else:
            retained.append(row)
    todo = [row for row in selected if row["nodule_id"] in todo_ids]
    print(f"[1/4] 重新提取 {len(todo):,} 个结节，复用 {len(retained):,} 个已有结果，随后核对全量文件", flush=True)
    return todo, retained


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
        print(f"[1/4] 从 H1 清单载入 {len(candidates):,} 个候选结节", flush=True)
        selected = candidates

    manifest_path = STEP1_DIR / "nodules_h1.csv"
    input_manifest = str(manifest_path)
    manifest_digest = sha256(manifest_path.read_bytes()).hexdigest()
    todo, retained = load_retry_plan(output, selected, input_manifest, manifest_digest)
    if RUN_MODE == "main" and not RETRY_FAILED_ONLY:
        print(f"[1/4] 全量重提取 {len(todo):,} 个结节，随后逐例核对输出文件", flush=True)
    volume_dir.mkdir(parents=True, exist_ok=True)
    qc_dir.mkdir(parents=True, exist_ok=True)
    summary_path = output / "summary.json"
    write_summary(summary_path, {"run_state": "in_progress", "mode": RUN_MODE,
                                 "input_manifest": input_manifest, "planned_nodules": len(selected)})
    print(f"[2/4] 模式 {RUN_MODE}，裁剪尺寸 {VOI_SIZE}³，体素间距 {SPACING_MM:g} mm，包围盒居中", flush=True)
    reports = retained + run_extraction(todo, by_series, volume_dir, qc_dir)
    reports.sort(key=lambda row: (row["study_uid"], row["series_uid"], row["nodule_id"]))
    pilot_status = audit_outputs(reports, selected, volume_dir, qc_dir)

    print("[4/4] 写出清单和核对汇总", flush=True)
    with atomic_file(output / "voi_inventory.csv", mode="w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=REPORT_FIELDS)
        writer.writeheader()
        writer.writerows(reports)
    output_audit_counts = Counter(row["output_audit"] for row in reports)
    volumes = {Path(row["volume_path"]) for row in reports if row.get("volume_path")}
    overlays = {Path(row["qc_image_path"]) for row in reports if row.get("qc_image_path")}
    audit_failed = output_audit_counts["failed"]
    extraction_failed = output_audit_counts["not_generated"]
    summary = {
        "run_state": "finished_with_errors" if audit_failed or extraction_failed else "finished",
        "mode": RUN_MODE, "input_manifest": input_manifest, "planned_nodules": len(selected),
        "input_manifest_sha256": manifest_digest,
        "extraction_attempted_this_run": len(todo), "reused_extraction_rows": len(retained),
        "sampled_nodules": len(reports), "sampled_patients": len({row["patient_id"] for row in reports}),
        "extracted_nodules": len(volumes),
        "label_counts": dict(Counter(row["label"] for row in reports)),
        "status_counts": dict(Counter(row["status"] for row in reports)),
        "output_audit_counts": {status: output_audit_counts[status]
                                for status in ("passed", "failed", "not_generated")},
        "audited_without_geometry_flags": sum(row["output_audit"] == "passed" and row["status"] == "awaiting_visual_review"
                                               for row in reports),
        "pilot_reference_status": pilot_status,
        "pilot_comparison_counts": dict(Counter(row["pilot_comparison"] for row in reports)),
        "qc_flag_counts": dict(Counter(flag for row in reports for flag in row.get("qc_flags", "").split(" | ") if flag)),
        "nodules_with_duplicate_ct_plane_selection": sum(
            bool(json.loads(row.get("duplicate_ct_plane_choices_json") or "[]")) for row in reports
        ),
        "unreferenced_volume_files": len(set(volume_dir.glob("*.npz")) - volumes),
        "unreferenced_overlay_files": len(set(qc_dir.glob("*.png")) - overlays),
        "shape_zyx": [VOI_SIZE] * 3, "spacing_xyz_mm": [SPACING_MM] * 3,
        "crop_center_method": VOI_CENTER_METHOD,
        "consensus_fraction": CONSENSUS_FRACTION, "elapsed_seconds": round(monotonic() - started, 2),
    }
    write_summary(summary_path, summary)
    print(json.dumps(summary, indent=2), flush=True)
    print(f"文件核对通过 {output_audit_counts['passed']}/{len(selected)} 例，"
          f"几何标记待复核 {summary['status_counts'].get('flagged_for_review', 0)} 例，"
          f"提取失败 {extraction_failed} 例。", flush=True)
    print(f"总用时 {duration(monotonic() - started)}。结果目录 {output}", flush=True)
    if audit_failed or extraction_failed:
        raise SystemExit("处理完成并写出审计记录。请在 voi_inventory.csv 查看 detail 和 audit_detail。")


if __name__ == "__main__":
    main()
