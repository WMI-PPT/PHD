"""Step15-15  多阅片者真实轮廓下的纹理检索稳定性。
在 PyCharm 选用 Step4 的 PyRadiomics 解释器，直接运行本文件。自动调用 Step2 的 Python 读取 DICOM。
仅训练集 5 折历史预测。读者编号只在单次扫描内有效。无模型训练，不访问验证或测试影像。
"""
import sys
import subprocess
from itertools import combinations
from pathlib import Path

GEOMETRY = len(sys.argv) > 1 and sys.argv[1] == "--geometry"


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


if GEOMETRY:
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
    from scipy.ndimage import map_coordinates
    import pydicom
    from PIL import Image, ImageDraw
    from pydicom.errors import InvalidDicomError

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
        return by_reader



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



    def crop_voi(ct, consensus, center):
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
            nearest = high
            if low != high and (position-z[low])/(z[high]-z[low]) < .5:
                nearest = low
            if nearest in consensus.planes:
                origin = ct.planes[nearest].origin_xyz
                row = (grid_y-origin[1])/ct.spacing_yx[0]
                col = (grid_x-origin[0])/ct.spacing_yx[1]
                mask[plane] = map_coordinates(
                    consensus.planes[nearest],
                    [row-consensus.offset_xy[1], col-consensus.offset_xy[0]],
                    order=0, mode="grid-constant", cval=0, prefilter=False)
        return mask


    def export_masks(dest):
        jobs = json.loads((dest/"jobs.json").read_text(encoding="utf-8"))
        cache = dest/"reader_masks"
        cache.mkdir(exist_ok=True)
        start = monotonic()
        memo = {}
        last = None
        for k, item in enumerate(jobs, 1):
            info, series, train = item
            nid = info["nodule_id"]
            target = cache/(nid+".npz")
            if last != series["series_uid"]:
                ct = load_ct_series(series)
                last = series["series_uid"]
            xml = Path(info["xml_path"])
            if xml not in memo:
                memo[xml] = (read_xml(xml), sha256(xml.read_bytes()).hexdigest())
            root, digest = memo[xml]
            by_session = reader_outlines(info, root)
            refs = json.loads(info["reader_annotations_json"])
            sessions = root.findall("readingsession")
            check(len(by_session) == len(refs), nid+" 轮廓数量异常")
            consensus = build_consensus(ct, list(by_session.values()))
            center = consensus.center_xyz
            with np.load(train["volume_path"], allow_pickle=False) as data:
                check(np.allclose(ct.direction, data["direction_lps"].reshape(3, 3), atol=1e-6, rtol=0)
                      and np.allclose(ct.direction @ (center-31.5), data["origin_lps_mm"], atol=1e-5, rtol=0),
                      nid+" 固定坐标系异常")
                original = data["mask"]
            check(np.array_equal(crop_voi(ct, consensus, center), original), nid+" 原始掩膜重建失败")
            masks, scores, readers, edges = [], [], [], []
            for ref in refs:
                sid = int(ref["reader_session"])
                ann = sessions[sid-1].findall("unblindedreadnodule")[int(ref["xml_nodule_index"])-1]
                raw = ann.findtext("characteristics/malignancy", "").strip()
                rating = int(raw) if raw in ("1", "2", "3", "4", "5") else 0
                saved = ref.get("malignancy")
                check(rating == (int(saved) if saved in (1,2,3,4,5,"1","2","3","4","5") else 0),
                      nid+" XML 评分与 Step1 不符")
                single = build_consensus(ct, [by_session[sid]])
                cropped = crop_voi(ct, single, center)
                outside = (np.any(single.bounds_lo_xyz < center-32-1e-6)
                           or np.any(single.bounds_hi_xyz > center+32+1e-6)
                           or any(np.take(cropped, [0, -1], axis=ax).any() for ax in range(3)))
                masks.append(cropped)
                scores.append(rating)
                readers.append(sid)
                edges.append(bool(outside))
            valid = [s for s in scores if s]
            check(len(valid) >= 3 and np.median(valid) == float(info["median_malignancy"])
                  and np.median(valid) != 3 and int(np.median(valid) > 3) == int(train["label"]),
                  nid+" 评分中位数异常")
            np.savez_compressed(target, masks=np.stack(masks), scores=scores, sessions=readers,
                                edge=edges, original=original, xml_sha=digest, nodule_id=nid)
            if k == 1 or k % 10 == 0 or k == len(jobs):
                elapsed = monotonic()-start
                print(f"[2/5] XML 与 CT 几何 {k}/{len(jobs)}，已用 {elapsed:.0f} 秒，"
                      f"预计本阶段剩余 {elapsed*(len(jobs)-k)/k:.0f} 秒", flush=True)


    if __name__ == "__main__" and GEOMETRY:
        export_masks(Path(sys.argv[2]))
        sys.exit(0)

import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS"):
    os.environ[key] = "1"

import hashlib
import json
import logging
import time
import traceback
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import freeze_support
from pathlib import Path

import numpy as np
import pandas as pd
import SimpleITK as sitk
import radiomics
from radiomics import featureextractor

ROOT = Path(r"H:\LIDC-IDRI-H1")
OUTPUT = ROOT / "step15" / "15_reader_robustness"
RUN13 = None  # 多个审核通过的版本时，填入指定 Step15-13 时间戳目录的完整路径
WORKERS = 3  # 内存有限时可改成 1
BOOT = 2000
SEED = 42
FOLDS = range(1, 6)
RULE = "nearest_volume"


def sha(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def read(path):
    return pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False)


def progress(title, n, total, start):
    elapsed = time.monotonic() - start
    print(f"{title} {n}/{total} ({100*n/total:.1f}%)，已用 {elapsed:.1f} 秒，"
          f"预计本阶段剩余 {elapsed*(total-n)/n:.1f} 秒", flush=True)


def inputs(meta):
    choices = []
    for path in (ROOT / "step15" / "13_double_size_control").glob("*/audit.json"):
        a = load(path)
        if a.get("status") == "passed" and a.get("experiment") == "Step15-13":
            choices.append(path.parent)
    if RUN13:
        choices = [p for p in choices if p.resolve() == Path(RUN13).resolve()]
    check(len(choices) == 1, f"需唯一通过审核的 Step15-13，请指定 RUN13。候选 {choices}")
    src = choices[0]
    meta["source"] = str(src)
    versions = meta["input_sha256"]

    def track(path, expected=None):
        value = sha(path)
        check(expected is None or value == expected, f"历史文件版本不一致 {path}")
        versions[str(path)] = value
        return path

    a = load(track(src / "audit.json"))
    check(a["scope"] == "train_oof" and a["rule"] == RULE and a["k"] == 5
          and a["main_limit"] == 1.25 and a["seed"] == SEED and a["bootstrap"] == BOOT,
          "Step15-13 方案不同")
    prev = Path(a["source"])
    hist = {Path(k): v for k, v in a["input_sha256"].items()}
    b = load(track(prev / "audit.json", hist[prev / "audit.json"]))
    check(b["status"] == "passed", "Step15-12 未通过")
    train = ROOT / "step3_random" / "train.csv"
    feat = ROOT / "step4_radiomics" / "full" / "train_features.csv"
    check(b["input_sha256"].get(str(feat)) == sha(feat),
          "与 Step15-12 的训练纹理文件不一致")
    tr = read(track(train, hist[train])).set_index("nodule_id")
    ft = read(track(feat, b["input_sha256"][str(feat)])).set_index("nodule_id")
    cfg = load(track(feat.parent / "radiomics_config.json"))
    cols = cfg["feature_columns"]
    check(cfg["input_csv_sha256"]["train.csv"] == sha(train) and cfg["mode"] == "full"
          and cfg["image_types"] == ["Original"] and not cfg["settings"]["force2D"]
          and cols == [c for c in ft if c.startswith("original_")] and len(cols) == 56,
          "Step4 训练配置异常")
    d = read(track(src / "query_coverage.csv")).set_index("nodule_id").sort_index()
    check(len(d) == 589 and d.index.is_unique and d.patient_id.nunique() == 370
          and d.groupby("patient_id").heldout_fold.nunique().eq(1).all()
          and set(d.heldout_fold) == set(FOLDS) and set(d.label) == {0, 1}
          and d.label.sum() == 285 and d.eligible.sum() == 583, "患者、标签或分折异常")
    for t in (tr, ft):
        check(t.index.is_unique and set(t.index) == set(d.index) and t.split.eq("train").all()
              and t.loc[d.index].patient_id.eq(d.patient_id).all()
              and t.loc[d.index].label.eq(d.label).all(), "训练清单或特征身份不符")
    tr = tr.loc[d.index]
    check(tr.output_audit.eq("passed").all() and tr.resampled_mask_voxels.eq(d.volume_mm3).all(),
          "原始 VOI 审核或体积异常")
    x = ft.loc[d.index, cols].to_numpy(float)
    check(np.isfinite(x).all(), "历史纹理异常")
    bankfile = prev / "candidate_bank_125.csv"
    bank = read(track(bankfile, hist[bankfile]))
    bank = bank[bank.rule == RULE].copy()
    linksfile = prev / "neighbors.csv"
    links = read(track(linksfile, hist[linksfile]))
    links = links[(links.rule == RULE) & (links.ratio_limit == 1.25) & (links.method == "texture")]
    ids = d.index[d.eligible == 1]
    check(set(bank.query_nodule_id) == set(ids) == set(links.query_nodule_id)
          and len(links) == 5*len(ids), "参考库或近邻清单不完整")
    old = links.pivot(index="query_nodule_id", columns="rank", values="neighbor_nodule_id")
    check(list(old.columns) == list(range(1, 6)), "近邻名次异常")
    main = read(track(src / "main_predictions.csv")).set_index("nodule_id")
    check(main.index.is_unique and set(main.index) == set(ids)
          and main.loc[ids].heldout_fold.eq(d.loc[ids].heldout_fold).all(), "历史预测异常")
    pairs = read(track(src / "pair_detail.csv"))
    hi, lo = (d.index.get_indexer(pairs[c]) for c in ("M_id", "B_id"))
    check(len(pairs) == 750 and min(hi.min(), lo.min()) >= 0, "结节对清单不符")
    f = d.heldout_fold.to_numpy()
    y = d.label.to_numpy()
    pt = d.patient_id.to_numpy()
    v = d.volume_mm3.to_numpy()
    ok = d.eligible.to_numpy() == 1
    i, j = np.where((y[:, None] == 1) & (y[None, :] == 0) & ok[:, None] & ok[None, :]
                    & (f[:, None] == f[None, :]) & (pt[:, None] != pt[None, :])
                    & (100*np.maximum.outer(v, v) <= 125*np.minimum.outer(v, v)))
    check(set(zip(i, j)) == set(zip(hi, lo)) and len(i) == len(hi)
          and np.array_equal(f[hi], pairs.heldout_fold)
          and np.array_equal(np.sign(v[hi]-v[lo]), pairs.direction), "评价对与原折不一致")
    primary = read(track(src / "primary.csv"))
    return d, tr, cfg, x, bank, old, main, pairs, hi, lo, primary


def initialize(cfg):
    global extractor, columns
    sitk.ProcessObject.SetGlobalDefaultNumberOfThreads(1)
    radiomics.setVerbosity(logging.ERROR)
    columns = cfg["feature_columns"]
    groups = {}
    for c in columns:
        typ, family, name = c.split("_", 2)
        check(typ == "original", "不支持滤波特征")
        groups.setdefault(family, []).append(name)
    extractor = featureextractor.RadiomicsFeatureExtractor(**cfg["settings"])
    extractor.disableAllImageTypes()
    extractor.enableImageTypeByName("Original")
    extractor.disableAllFeatures()
    extractor.enableFeaturesByName(**groups)



GEOMETRY_PYTHON = Path(r"D:\conda-envs\torch\python.exe")


def geometry(d, tr, out, meta):
    p1 = ROOT/"step1"
    files = [p1/"nodules_h1.csv", p1/"series_inventory.csv"]
    for path in files:
        meta["input_sha256"][str(path)] = sha(path)
    ns = read(files[0]).set_index("nodule_id")
    ss = read(files[1]).set_index(["study_uid", "series_uid"])
    check(ns.index.is_unique and ss.index.is_unique and d.index.isin(ns.index).all(), "Step1 身份异常")
    jobs = []
    for nid, t in tr.iterrows():
        info = ns.loc[nid].to_dict()
        info["nodule_id"] = nid
        key = (t.study_uid, t.series_uid)
        series = ss.loc[key].to_dict()
        series.update(study_uid=t.study_uid, series_uid=t.series_uid)
        check(info["patient_id"] == t.patient_id == series["patient_id"]
              and (info["study_uid"], info["series_uid"]) == key and info["label"] == t.label
              and Path(info["xml_path"]).is_file(), nid+" Step1/3 未对齐")
        jobs.append((info, series, dict(volume_path=t.volume_path, label=int(t.label))))
    jobs.sort(key=lambda job: job[0]["series_uid"])
    (out/"jobs.json").write_text(json.dumps(jobs, ensure_ascii=False, default=str), encoding="utf-8")
    check(GEOMETRY_PYTHON.is_file(), f"请将 GEOMETRY_PYTHON 指向 Step2 解释器 {GEOMETRY_PYTHON}")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUNBUFFERED="1")
    log = out/"geometry.log"
    with log.open("w", encoding="utf-8") as stream:
        with subprocess.Popen([str(GEOMETRY_PYTHON), str(Path(__file__).resolve()), "--geometry", str(out)],
                              env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              encoding="utf-8", errors="replace") as proc:
            for line in proc.stdout:
                print(line, end="", flush=True)
                stream.write(line)
                stream.flush()
            check(proc.wait() == 0, f"轮廓复原失败，查看 {log}")
    (out/"jobs.json").unlink()


def extract_one(row):
    nid = row["nodule_id"]
    with np.load(row["volume_path"], allow_pickle=False) as data:
        for name in ("patient_id", "nodule_id", "study_uid", "series_uid", "label"):
            check(str(data[name].item()) == str(row[name]), f"{nid} 身份异常 {name}")
        image, mask = data["image_hu"], data["mask"]
        check(image.shape == mask.shape == (64, 64, 64) and image.dtype == np.float32
              and np.isfinite(image).all() and mask.dtype == np.uint8 and mask.max() == 1
              and mask.sum() == row["resampled_mask_voxels"]
              and str(data["array_order"].item()).lower() == "zyx", f"{nid} VOI 异常")
        for arr, field in [(image, "image_sha256"), (mask, "mask_sha256")]:
            check(hashlib.sha256(np.ascontiguousarray(arr)).hexdigest() == row[field],
                  f"{nid} 数据哈希异常 {field}")
        ct = sitk.GetImageFromArray(image)
        spacing = data["spacing_xyz_mm"].astype(float).ravel()
        check(np.allclose(spacing, [1, 1, 1]), "间距不符")
        ct.SetSpacing(spacing.tolist())
        ct.SetOrigin(data["origin_lps_mm"].astype(float).ravel().tolist())
        ct.SetDirection(data["direction_lps"].astype(float).ravel().tolist())
    with np.load(row["archive"], allow_pickle=False) as archive:
        check(archive["nodule_id"].item() == nid and np.array_equal(mask, archive["original"]),
              nid+" 共识轮廓复核失败")
        masks = archive["masks"]
        edges = archive["edge"]
    result = {}
    for idx, roi in enumerate([mask, *masks]):
        name = "original" if not idx else f"r{idx}"
        reason = "boundary" if idx and edges[idx-1] else ""
        count = int(roi.sum())
        if not count:
            reason = "empty"
        elif any(np.count_nonzero(roi.any(axis=ax)) < 2 for ax in ((0, 1), (0, 2), (1, 2))):
            reason = "not_3d"
        values = np.full(len(columns), np.nan)
        if not reason:
            m = sitk.GetImageFromArray(roi.astype(np.uint8))
            m.CopyInformation(ct)
            try:
                features = extractor.execute(ct, m, voxelBased=False)
            except ValueError as exc:
                if name == "original":
                    raise
                result[name] = (count, "extraction_error: "+str(exc), values)
                continue
            values = np.array([float(features[c]) for c in columns])
            if not np.isfinite(values).all():
                reason = "nonfinite"
                values[:] = np.nan
        result[name] = (count, reason, values)
    return result


def extract_all(d, tr, cfg, x, out, meta):
    arrays = {}
    rows = []
    start = time.monotonic()
    jobs = tr.reset_index().to_dict("records")
    for row in jobs:
        row["archive"] = str(out/"reader_masks"/(row["nodule_id"]+".npz"))
    with ProcessPoolExecutor(max_workers=WORKERS, initializer=initialize, initargs=(cfg,)) as pool:
        for q, result in enumerate(pool.map(extract_one, jobs)):
            nid = d.index[q]
            check(np.allclose(result["original"][2], x[q], atol=1e-7, rtol=1e-6),
                  nid+" 共识纹理无法复现")
            with np.load(jobs[q]["archive"], allow_pickle=False) as data:
                sessions, scores = data["sessions"], data["scores"]
                meta["xml_sha256"][nid] = str(data["xml_sha"].item())
                check(len(sessions) == len(set(sessions)) == len(result)-1, nid+" 阅读会话重复")
                for k, sid in enumerate(sessions, 1):
                    name = f"r{k}"
                    count, reason, vec = result[name]
                    if name not in arrays:
                        arrays[name] = np.full_like(x, np.nan)
                    arrays[name][q] = vec
                    remaining = np.delete(scores, k-1)
                    remaining = remaining[remaining > 0]
                    med = float(np.median(remaining)) if len(remaining) >= 2 else np.nan
                    target = int(med > 3) if np.isfinite(med) and med != 3 else -1
                    rows.append(dict(nodule_id=nid, patient_id=d.patient_id.iloc[q], slot=name,
                                     session=int(sid), score=int(scores[k-1]), original_label=int(d.label.iloc[q]),
                                     other_scores=json.dumps(remaining.tolist()), n_other=len(remaining),
                                     other_median=med, other_label=target, voxels=count,
                                     valid=int(not reason), reason=reason, eligible=int(d.eligible.iloc[q]),
                                     qc_flags=jobs[q]["qc_flags"]))
            if q == 0 or (q+1) % 10 == 0 or q+1 == len(d):
                progress("[3/5] 复算共识与单人 3D 纹理", q+1, len(d), start)
    check(set(arrays) <= {"r1", "r2", "r3", "r4"}, "超出 4 个阅读会话")
    np.savez_compressed(out/"reader_features.npz", ids=d.index.to_numpy(str),
                        columns=np.asarray(cfg["feature_columns"]), **arrays)
    return arrays, pd.DataFrame(rows)


def patient_draws(d):
    rng=np.random.default_rng(SEED)
    patients,idx=np.unique(d.patient_id.to_numpy(),return_inverse=True)
    fold=d.groupby("patient_id").heldout_fold.first().reindex(patients).to_numpy()
    counts=np.zeros((BOOT,len(patients)),np.int32)
    for f in FOLDS:
        mask=fold==f
        n=int(mask.sum())
        counts[:,mask]=rng.multinomial(n,np.full(n,1/n),size=BOOT)
    check((counts.sum(axis=1)==len(patients)).all(),"患者重采样异常")
    return counts[:,idx]


def interval(a):
    keep=np.asarray(a)[np.isfinite(a)]
    if len(keep)<.95*BOOT:
        return np.nan,np.nan
    return tuple(np.percentile(keep,[2.5,97.5]))


def normalize(x):
    z = x.astype(np.float32)
    return z/np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-12)


def retrieve(d, x, bank, old, main, arrays):
    folds = d.heldout_fold.to_numpy()
    patients = d.patient_id.to_numpy()
    labels = d.label.to_numpy()
    size = d.volume_mm3.to_numpy()
    ids = d.index.to_numpy()
    pools = {}
    for qid, block in bank.groupby("query_nodule_id", sort=False):
        q = d.index.get_loc(qid)
        ref = d.index.get_indexer(block.candidate_nodule_id)
        check((ref >= 0).all() and len(ref) >= 5 and (folds[ref] != folds[q]).all()
              and (patients[ref] != patients[q]).all() and len(set(patients[ref])) == len(ref)
              and (np.maximum(size[ref], size[q])*100 <= 125*np.minimum(size[ref], size[q])).all()
              and np.array_equal(patients[ref], block.candidate_patient_id)
              and len(ref) == main.loc[qid, "pool_nodules"], f"{qid} 候选患者异常")
        pools[q] = ref, block.texture_cosine.to_numpy()
    records = []
    predictions = {}
    for fold in FOLDS:
        fit = x[folds != fold]
        keep = np.var(fit, axis=0) > 0
        mu, sd = fit[:, keep].mean(axis=0), fit[:, keep].std(axis=0)
        check((sd > 0).all(), "训练折标准化异常")

        def transform(raw):
            return normalize((raw[:, keep]-mu)/sd)

        base = transform(x)
        held = np.flatnonzero(folds == fold)
        sim = np.clip(base[held] @ base.T, -1, 1)
        for mask in ("original", *arrays):
            z = base if mask == "original" else transform(arrays[mask])
            valid = np.isfinite(z).all(axis=1)
            for scope in (["baseline"] if mask == "original" else ["query"]):
                key = scope + "_" + mask
                scores = predictions.setdefault(key, np.full(len(d), np.nan))
                matrix = sim if mask == "original" else np.clip(z[held] @ (z if scope == "both" else base).T, -1, 1)
                for pos, q in enumerate(held):
                    if q not in pools:
                        continue
                    ref, cosine = pools[q]
                    nid = ids[q]
                    baseline_ids = old.loc[nid].to_numpy()
                    if mask == "original":
                        check(np.allclose(sim[pos, ref], cosine, atol=4e-6, rtol=0),
                              f"{nid} 原始余弦无法复现")
                    reason = ""
                    if not valid[q]:
                        reason = "invalid_query"
                    elif scope == "both" and not valid[ref].all():
                        reason = "incomplete_bank"
                    row = dict(scope=scope, mask=mask, nodule_id=nid, heldout_fold=fold,
                               patient_id=patients[q], pool=len(ref), reason=reason,
                               original=main.at[nid, "texture"], volume=main.at[nid, "volume"])
                    if not reason:
                        similarity = matrix[pos, ref]
                        # 极接近的相似度会受 BLAS 舍入影响。原始组先核查复算排名，再沿用历史名次。
                        chosen = ref[np.argsort(-similarity, kind="stable")[:5]]
                        if mask == "original":
                            historical = d.index.get_indexer(baseline_ids)
                            check(set(historical).issubset(set(ref))
                                  and np.allclose(matrix[pos, historical], matrix[pos, chosen], atol=4e-6, rtol=0),
                                  f"{nid} 原始 Top5 无法复现")
                            row["rank_roundoff"] = int(not np.array_equal(chosen, historical))
                            chosen = historical
                        votes = labels[chosen].sum()/5.
                        scores[q] = votes
                        overlap = len(set(ids[chosen]) & set(baseline_ids))/5
                        row.update(probability=votes, overlap_at_5=overlap,
                                   changed=int(votes != row["original"]),
                                   flip=int((votes >= .5) != (row["original"] >= .5)),
                                   **{f"neighbor_{k}": val for k, val in enumerate(ids[chosen], 1)})
                    records.append(row)
        if arrays:
            print(f"[4/5] 第 {fold}/5 折检索完成", flush=True)
    check(np.allclose(predictions["baseline_original"], main.texture.reindex(d.index), equal_nan=True),
          "原始纹理投票分数与历史不符")
    return predictions, pd.DataFrame(records)



def stability(d, reader, predictions, out):
    queries = predictions[predictions.scope == "query"].copy()
    queries["slot"] = queries["mask"]
    valid = reader[(reader.eligible == 1) & (reader.valid == 1)].copy()
    data = valid.merge(queries, on=["nodule_id", "patient_id", "slot"], validate="one_to_one")
    check(len(data) == len(valid) and data.probability.notna().all(), "有效阅读记录与检索结果不一致")
    compare = []
    cols = [f"neighbor_{k}" for k in range(1, 6)]
    for nid, group in data.groupby("nodule_id"):
        with np.load(out/"reader_masks"/(nid+".npz"), allow_pickle=False) as archive:
            masks = archive["masks"]
        for a, b in combinations(group.to_dict("records"), 2):
            u, v = [masks[int(t["slot"][1:])-1] for t in (a, b)]
            s, t = ([row[c] for c in cols] for row in (a, b))
            check(len(set(s)) == len(set(t)) == 5, "近邻重复")
            p, q = a["probability"], b["probability"]
            common = len(set(s) & set(t))
            compare.append(dict(nodule_id=nid, patient_id=a["patient_id"], heldout_fold=a["heldout_fold"],
                                session_a=a["session"], session_b=b["session"],
                                dice=2*int((u & v).sum())/(int(u.sum())+int(v.sum())),
                                overlap_at_5=common/5, jaccard=common/(10-common),
                                top1_agree=int(s[0] == t[0]), no_shared=int(common == 0),
                                flip_rate=int((p >= .5) != (q >= .5)), abs_vote_gap=abs(p-q),

                                stable_vote_low_overlap=int((p >= .5) == (q >= .5) and common <= 2)))
    comparisons = pd.DataFrame(compare)
    size = data.groupby("nodule_id").size()
    check(len(comparisons) == (size*(size-1)//2).sum() > 0, "医生两两配对数量不符")
    metrics = ["dice", "overlap_at_5", "jaccard", "top1_agree", "no_shared", "flip_rate",
               "abs_vote_gap", "stable_vote_low_overlap"]
    avg = comparisons.groupby("nodule_id")[metrics].mean().reindex(d.index)
    avg["valid_readers"] = size.reindex(d.index, fill_value=0)
    avg["original_overlap"] = data.groupby("nodule_id").overlap_at_5.mean()
    avg["original_flip"] = data.groupby("nodule_id").flip.mean()
    avg["fold"] = d.heldout_fold
    avg["patient_id"] = d.patient_id
    avg["volume_mm3"] = d.volume_mm3
    return data, comparisons, avg


def bounds(samples):
    low, high = interval(samples)
    return dict(ci_low=low, ci_high=high, valid_draws=int(np.isfinite(samples).sum()))


def weighted(y, w):
    den = w.sum(axis=1)
    return np.divide(w @ y, den, out=np.full(len(w), np.nan), where=den > 0)


def summarize(d, avg, draws):
    rows = []
    for group, select in (("primary", avg.valid_readers >= 2),
                          ("all_readers_valid", (avg.valid_readers == avg.n_readers) & (avg.valid_readers >= 2)),
                          ("three_or_more", avg.valid_readers >= 3)):
        for metric in ("overlap_at_5", "flip_rate", "top1_agree", "dice", "jaccard", "no_shared",
                       "abs_vote_gap", "stable_vote_low_overlap", "original_overlap", "original_flip"):
            ok = (select & avg[metric].notna()).to_numpy()
            y = avg.loc[ok, metric].to_numpy(float)
            rows.append(dict(group=group, metric=metric, nodules=len(y),
                             patients=d.patient_id[ok].nunique(), estimate=y.mean() if len(y) else np.nan,
                             **bounds(weighted(y, draws[:, ok]))))
    return pd.DataFrame(rows)


def ranking(d, data, pairs, i, j, main, draws):
    # 主终点（两位医生的近邻重合度）不使用查询标签。
    # 以下敏感性分析仅保留其他医生评分方向仍与原标签一致的轮廓。
    # 分折和原评价对由历史全体医生评分确定，不能视为完全独立的新队列。
    baseline = main.texture.reindex(d.index).to_numpy()
    volume = main.volume.reindex(d.index).to_numpy()

    def credit(a, b):
        return (a > b)*1.0 + .5*(a == b)

    ref = credit(baseline[i], baseline[j])
    size = credit(volume[i], volume[j])
    check(np.array_equal(ref, pairs.texture) and np.array_equal(size, pairs.volume), "原始排序分数未复现")
    detail = pairs[["heldout_fold", "M_id", "B_id"]].copy()
    detail["consensus"] = ref
    detail["volume"] = size
    report, folds = [], []
    for mode, valid in (("all", np.ones(len(data), bool)),
                        ("other_ge2", (data.n_other >= 2) & (data.other_label == data.original_label)),
                        ("other_ge3", (data.n_other >= 3) & (data.other_label == data.original_label))):
        usable = data[valid].groupby("nodule_id").probability.apply(list).to_dict()
        values = np.full(len(i), np.nan)
        for k, (a, b) in enumerate(zip(d.index[i], d.index[j])):
            if a in usable and b in usable:
                # 不同患者的同号 session 未必是同一位医生，遍历两侧全部有效组合。
                values[k] = credit(np.asarray(usable[a])[:, None], np.asarray(usable[b])[None, :]).mean()
        detail[mode] = values
        good = np.isfinite(values)
        members = np.unique(np.r_[i[good], j[good]])
        check(mode != "all" or good.any(), "无有效结节对")
        for fold in FOLDS:
            sel = good & (pairs.heldout_fold.to_numpy() == fold)
            folds.append(dict(mode=mode, fold=fold, pairs=int(sel.sum()),
                              delta_volume=(values[sel]-size[sel]).mean() if sel.any() else np.nan,
                              delta_consensus=(values[sel]-ref[sel]).mean() if sel.any() else np.nan))
        weights = draws[:, i[good]]*draws[:, j[good]]
        for name, vec in (("reader", values), ("consensus", ref), ("volume", size),
                          ("delta_volume", values-size), ("delta_consensus", values-ref)):
            y = vec[good]
            report.append(dict(mode=mode, metric=name, pairs=len(y), coverage=len(y)/len(i),
                               nodules=len(members), patients=d.iloc[members].patient_id.nunique(),
                               estimate=y.mean() if len(y) else np.nan, **bounds(weighted(y, weights))))
    return pd.DataFrame(report), detail, pd.DataFrame(folds)


def main():
    start = time.monotonic()
    out = OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print(f"Step15-15 输出目录 {out}。粗估 5～40 分钟，取决于 DICOM 读取速度。", flush=True)
    meta = dict(status="running", experiment="Step15-15", scope="train_oof", input_sha256={},
                xml_sha256={}, seed=SEED, bootstrap=BOOT, script_sha256=sha(Path(__file__)),
                primary="Equal nodule mean of within-nodule reader-pair Top5 overlap and majority flip.",
                pairing="Fixed VOI, consensus size, candidate bank, labels, scaler and folds. Only query mask varies.",
                sensitivity="Remaining readers exclude current contour provider, median 3 or insufficient excluded. "
                            "Preserve original pair orientation only on concordant subset. Original selection and crop use consensus.",
                uncertainty="2.5/97.5 percentiles from paired patient draws within folds. Frozen banks. Exploratory.",
                limitations="Sessions local to scan. No reader identities across scans. Targets are suspicion ratings. "
                            "No direct evaluation of the attention model. Missing masks excluded and counted.",
                software=dict(python=sys.version, numpy=np.__version__, pandas=pd.__version__,
                              sitk=sitk.Version_VersionString(), radiomics=radiomics.__version__))

    def audit():
        meta["elapsed_seconds"] = round(time.monotonic()-start, 2)
        tmp = out/"audit.tmp"
        tmp.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(out/"audit.json")

    audit()
    try:
        print("[1/5] 核对 Step13、训练折、候选库和原始 Top5", flush=True)
        d, tr, cfg, x, bank, old, main_scores, pairs, i, j, primary = inputs(meta)
        retrieve(d, x, bank, old, main_scores, {})
        meta.update(nodules=len(d), patients=d.patient_id.nunique(), patient_overlap=0,
                    original_pairs=len(pairs), eligible=int(d.eligible.sum()))
        audit()
        geometry(d, tr, out, meta)
        arrays, qc = extract_all(d, tr, cfg, x, out, meta)
        check(set(qc.nodule_id) == set(d.index) and not qc.duplicated(["nodule_id","session"]).any(),
              "阅读会话缺失或重复")
        check(qc.valid.mean() >= .5, "有效轮廓少于一半，请核查环境和提取错误")
        audit()
        pred, cases = retrieve(d, x, bank, old, main_scores, arrays)
        data, comparisons, avg = stability(d, qc, cases, out)
        avg["n_readers"] = qc.groupby("nodule_id").size()
        check(len(data) == int((qc.valid * qc.eligible).sum()), "有效检索数量不符")
        print("[5/5] 按患者配对重采样 2000 次、输出表格并回读审核", flush=True)
        draws = patient_draws(d)
        summary = summarize(d, avg, draws)
        scores, detail, folds = ranking(d, data, pairs, i, j, main_scores, draws)
        exclusions = qc.loc[qc.valid == 0].copy()
        counts = qc.groupby(["eligible","valid","reason","n_other","other_label"]).size().reset_index(name="rows")
        tables = dict(summary=summary, ranking=scores, fold_scores=folds, pair_scores=detail,
                      reader_qc=qc, excluded_masks=exclusions, coverage=counts, predictions=data,
                      reader_pairs=comparisons, per_nodule=avg.reset_index())
        check(len(detail) == 750 and len(summary) == 30 and len(scores) == 15 and len(folds) == 15,
              "汇总记录数异常")
        for name, frame in tables.items():
            path = out/(name+".csv")
            frame.to_csv(path, encoding="utf-8-sig", index=False)
            back = pd.read_csv(path, encoding="utf-8-sig", keep_default_na=False, na_values=[""])
            pd.testing.assert_frame_equal(frame.reset_index(drop=True).replace("", np.nan), back,
                                          check_dtype=False, atol=1e-10, rtol=1e-10)
        with np.load(out/"reader_features.npz", allow_pickle=False) as archive:
            check(np.array_equal(archive["ids"], d.index.to_numpy(str)), "特征顺序错误")
            for name in arrays:
                check(np.array_equal(archive[name], arrays[name], equal_nan=True), "纹理回读不符")
        for path, digest in meta["input_sha256"].items():
            check(sha(path) == digest, "运行中历史版本变化 "+path)
        meta.update(status="passed", rows={k:len(v) for k,v in tables.items()},
                    readers=len(qc), invalid_masks=len(exclusions),
                    effective_queries=int((avg.valid_readers >= 2).sum()),
                    output_sha256={p.name:sha(p) for p in out.iterdir() if p.suffix in (".csv",".npz")})
        audit()
        print(summary[summary.group == "primary"].to_string(index=False))
        print(scores.to_string(index=False))
        print(f"审核通过。无效轮廓 {len(exclusions)}/{len(qc)}，耗时 {time.monotonic()-start:.1f} 秒。结果 {out}")
    except BaseException:
        meta.update(status="failed", error=traceback.format_exc())
        audit()
        print(f"审核失败，查看 {out/'audit.json'}")
        raise


if __name__ == "__main__":
    freeze_support()
    main()
