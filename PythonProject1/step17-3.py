"""Step17-3 | NLST501 全量提取。用 17-2 的环境直接运行，无需导入旧项目文件。
输入 F:/NLST501 和 H:/NLST501_audit。首次建立独立目录，中断后运行同一脚本自动复查并续跑。
先验证历史名单，再逐患者重建轮廓。仅提取主分析候选，严格分析复用同一结节的结果。
通过文件审核仍须检查叠加图。本步不训练、不推理、不提取纹理、不自动删除分离区域。
"""
from scipy.ndimage import label as components
import os
from types import SimpleNamespace
import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from scipy.ndimage import map_coordinates
try:
    from pydicom.pixels import apply_modality_lut
except ImportError:
    from pydicom.pixel_data_handlers.util import apply_modality_lut
import sys
import re
import time
import json
import hashlib
import traceback
from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
from itertools import combinations

try:
    import numpy as np
    import pandas as pd
    import pydicom
    from scipy.spatial import cKDTree
except ImportError as exc:
    raise SystemExit("请使用 Step15-24 的 torch 环境，需要 numpy pandas scipy pydicom。"+str(exc))

ROOT = Path(r"F:\NLST501")
OUTPUT = Path(r"H:\NLST501_audit") / "step17_1"
SIDE = 64
MIN_READERS = 3
START = time.perf_counter()
TOL_MM = 0.25
EXPECTED_PATIENTS = 501


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def log(msg):
    print(f"{msg} | 已用 {time.perf_counter()-START:.1f} 秒", flush=True)


def progress(i, total, start):
    seconds = time.perf_counter()-start
    log(f"[2/4] {i}/{total} ({i/total:.1%})，本阶段预计剩余 {seconds*(total-i)/i/60:.1f} 分钟")


def dump(file, obj):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(file)


def save(out, name, data):
    path = out/(name+".csv")
    data.to_csv(path, encoding="utf-8-sig", index=False, float_format="%.12g")
    return path


def read_tables(meta):
    def read(name):
        paths = list(ROOT.glob("*"+name+".csv"))
        require(len(paths)==1, "无法唯一确定表格 "+str(paths))
        meta["input_sha256"][str(paths[0])] = sha(paths[0])
        return pd.read_csv(paths[0], encoding="utf-8-sig", dtype=str, keep_default_na=False)

    s, c, a, people, r = [read(k) for k in ("series","correction","annotations","patients","readers")]
    # 固定发布版本。用列名识别原始字段，禁止从文件路径推测结节身份。
    uid = s.columns[0]
    person = s.columns[1]
    doctor = r.columns[0]
    rating = [col for col in a if "malign" in col.lower()]
    require(len(rating)==1 and len(c.columns)==7, "评分表版本或修正表结构不符")
    a = a.rename(columns={uid:"uid", person:"patient", doctor:"reader", rating[0]:"rating",
                          "finding_id":"finding", "mask_id":"mask", "finding_type":"kind"})
    s = s.rename(columns={uid:"uid", person:"patient"})
    require(len(s)==EXPECTED_PATIENTS and s.patient.is_unique and s.uid.is_unique
            and set(s.patient)==set(people[person])==set(a.patient)
            and set(a[doctor if doctor in a else "reader"]) <= set(r[doctor]), "患者或医生清单不一致")
    mapping = dict(zip(s.patient, s.uid))
    require(a.patient.map(mapping).eq(a.uid).all() and len(c)==24
            and c.iloc[:,2].map(mapping).eq(c.iloc[:,1]).all()
            and c.iloc[:,1].is_unique, "标注或修正版序列对应错误")
    require(a.groupby("patient").reader.nunique().eq(4).all(), "每例必须有4次阅片")
    s["expected"] = s.numberimages.astype(int)
    s["original_uid"] = s.uid.map(dict(zip(c.iloc[:,1], c.iloc[:,0]))).fillna("")
    corrected_n = dict(zip(c.iloc[:,1], c.iloc[:,5].astype(int)))
    require(all(int(n)==corrected_n[key] for key,n in zip(s.uid,s.expected) if key in corrected_n),
            "修正表与序列表层数不符")
    a["csv_record"] = np.arange(len(a))+1
    a["score"] = pd.to_numeric(a.rating, errors="coerce")
    a["valid"] = a.score.isin(range(1,11))
    a["has_mask"] = a["mask"].ne("")
    a["target"] = a.kind.eq("TL")
    a["include"] = a.valid & a.has_mask & a.target
    require(not a[a.has_mask].duplicated(["patient","reader","finding"]).any(),
            "同一位医生的结节标识重复")
    meta.update(annotation_records=len(a), target_records=int(a.target.sum()),
                scored_without_mask=int((a.valid & ~a.has_mask).sum()),
                target_with_score_mask=int(a.include.sum()), rating_field=rating[0],
                mask_records=int(a.has_mask.sum()))
    return s.sort_values("patient"), a


def header(path):
    return pydicom.dcmread(path, stop_before_pixels=True, specific_tags=[
        "Modality","PatientID","SeriesInstanceUID","SOPInstanceUID","StudyInstanceUID",
        "FrameOfReferenceUID","ImagePositionPatient","ImageOrientationPatient","PixelSpacing",
        "InstanceNumber","Rows","Columns"])


def close(x, y, tol, why):
    require(np.allclose(x,y,rtol=0,atol=tol), why)


def read_ct(row):
    # 官方数据按患者、检查、序列存放。读取真实 UID 选择修正版。
    home = ROOT/"nlst"/row.patient
    require(home.is_dir(), "找不到患者目录 "+str(home))
    folders = defaultdict(list)
    for f in home.rglob("*.dcm"):
        folders[f.parent].append(f)
    files, segmentations = [], []
    for dr, paths in sorted(folders.items()):
        h = header(paths[0])
        if h.Modality=="SEG":
            segmentations.extend(paths)
        elif h.Modality=="CT" and str(h.SeriesInstanceUID)==row.uid:
            files.extend(paths)
    require(len(segmentations)==4 and len(files)>=2, "分割或所选 CT 数量异常")
    headers = [header(f) for f in sorted(files)]
    first = headers[0]
    orient = np.asarray(first.ImageOrientationPatient, float)
    basis = np.vstack([orient[:3], orient[3:], np.cross(orient[:3],orient[3:])])
    close(basis@basis.T, np.eye(3), 1e-4, "方向向量非正交")
    spacing = np.asarray(first.PixelSpacing, float)[::-1]
    require(np.isfinite(spacing).all() and min(spacing)>0, "像素间距错误")
    plane = []
    for h in headers:
        require(h.Modality=="CT" and str(h.PatientID)==row.patient and str(h.SeriesInstanceUID)==row.uid
                and str(h.FrameOfReferenceUID)==str(first.FrameOfReferenceUID)
                and h.Rows==first.Rows and h.Columns==first.Columns, "CT 身份或矩阵不一致")
        close(h.ImageOrientationPatient, orient, 1e-4, "CT 层方向变化")
        close(h.PixelSpacing, spacing[::-1], 1e-4, "CT 像素间距变化")
        pos = basis @ np.asarray(h.ImagePositionPatient, float)
        plane.append((pos[2],pos[:2],str(h.SOPInstanceUID),int(h.InstanceNumber)))
    plane.sort(key=lambda t:t[0])
    z = np.array([v[0] for v in plane])
    xy = np.array([v[1] for v in plane])
    close(xy, xy[0], TOL_MM, "CT 平面原点偏移过大")
    diff = np.diff(z)
    step = float(np.median(diff))
    require(np.isfinite(z).all() and min(diff)>0 and step>0, "重复或无效层位")
    lookup = {v[2]:i for i,v in enumerate(plane)}
    require(len(lookup)==len(plane), "重复 SOP UID")
    gaps = []
    for i, size in enumerate(diff):
        n = round(size/step)
        require(n>=1 and abs(size-n*step)<=max(.05,.025*step), "不规则间距需复核")
        if n>1:
            for j in range(1,n):
                gaps.append(float(z[i]+j*size/n))
    require(len(gaps)+len(z)==row.expected and len(gaps)<=1,
            f"层数或缺层异常：实有{len(z)},应有{row.expected},内缺{len(gaps)}")
    if gaps:
        require(row.original_uid!="", "非修正版发现缺层")
    # 此处用虚拟位置索引缺层，仅用于定位；不生成任何 CT 像素。
    grid = np.sort(np.r_[z, gaps])
    idx = np.searchsorted(grid,z)
    origins = np.column_stack([np.interp(grid,z,xy[:,k]) for k in range(2)])
    ct = dict(uid=row.uid, patient=row.patient, basis=basis, orient=orient, spacing=spacing,
              rows=int(first.Rows), cols=int(first.Columns), frame=str(first.FrameOfReferenceUID),
              z=grid, origins=origins, step=step, gaps=gaps,
              sop={uid:int(idx[i]) for uid,i in lookup.items()}, missing_refs=set(),
              dirs=sorted(set(str(f.parent) for f in files)), received=len(z),
              missing_instance=sorted(set(range(1,row.expected+1))-{v[3] for v in plane}) if gaps else [])
    ct["paths"] = {str(h.SOPInstanceUID):f for f,h in zip(sorted(files),headers)}
    ct["study"] = str(first.StudyInstanceUID)
    return ct, sorted(segmentations)


def coord(ct, indices):
    z,y,x = np.asarray(indices).T
    xy = ct["origins"][z]+np.column_stack([x,y])*ct["spacing"]
    return np.column_stack([xy,ct["z"][z]])


def seg_masks(path, ct, annotated):
    d = pydicom.dcmread(path)
    ref = d.ReferencedSeriesSequence
    require(d.Modality=="SEG" and str(d.PatientID)==ct["patient"] and len(ref)==1
            and str(ref[0].SeriesInstanceUID)==ct["uid"]
            and str(d.FrameOfReferenceUID)==ct["frame"] and d.BitsAllocated==1
            and (d.Rows,d.Columns)==(ct["rows"],ct["cols"]), "SEG 身份、尺寸或编码异常")
    reader = str(d.ContentCreatorName).strip()
    require(reader in set(annotated.reader), "医生 ID 未匹配 "+reader)
    ann = annotated[(annotated.reader==reader)&annotated.has_mask].set_index("finding")
    groups = d.SharedFunctionalGroupsSequence[0]
    close(groups.PlaneOrientationSequence[0].ImageOrientationPatient,ct["orient"],1e-4,"SEG 方向不符")
    close(groups.PixelMeasuresSequence[0].PixelSpacing,ct["spacing"][::-1],.001,"SEG 间距不符")
    numbers = {}
    for item in d.SegmentSequence:
        label = str(item.SegmentLabel).strip()
        if label.lower()=="lung":
            continue
        match = re.fullmatch(r"finding[_ ]?id[ :_]*(\d+)",label,re.I)
        require(match is not None, "未知分割名 "+label)
        fid = match[1]
        require(fid in ann.index and fid not in numbers.values(), "分割与标注对应异常 "+fid)
        numbers[int(item.SegmentNumber)] = fid
    require(set(numbers.values())==set(ann.index), "医生轮廓数量与标注表不符")
    refs = {str(x.ReferencedSOPInstanceUID) for x in ref[0].ReferencedInstanceSequence}
    ct["missing_refs"].update(refs-set(ct["sop"]))
    nf = int(d.NumberOfFrames)
    require(len(d.PerFrameFunctionalGroupsSequence)==nf, "SEG 帧数不符")
    # 仅解包结节帧；整肺掩膜不参与结节匹配。
    if d.file_meta.TransferSyntaxUID.is_compressed:
        decoded = d.pixel_array.reshape(nf,d.Rows,d.Columns)
        packed = None
    else:
        size = nf*d.Rows*d.Columns//8
        require(d.Rows*d.Columns%8==0 and len(d.PixelData) in (size,size+1), "SEG 字节数错误")
        packed = np.frombuffer(d.PixelData,dtype=np.uint8,count=size).reshape(nf,-1)
    parts = defaultdict(list)
    for j, fr in enumerate(d.PerFrameFunctionalGroupsSequence):
        num = int(fr.SegmentIdentificationSequence[0].ReferencedSegmentNumber)
        if num not in numbers:
            continue
        if packed is None:
            mask = decoded[j]
        else:
            mask = np.unpackbits(packed[j],bitorder="little").reshape(d.Rows,d.Columns)
        yy,xx = np.nonzero(mask)
        if not len(xx):
            continue
        pos = ct["basis"]@np.asarray(fr.PlanePositionSequence[0].ImagePositionPatient,float)
        i = int(np.argmin(abs(ct["z"]-pos[2])))
        close(pos,np.r_[ct["origins"][i],ct["z"][i]],TOL_MM,"SEG 与 CT 物理位置不一致")
        for item in getattr(fr,"DerivationImageSequence",[]):
            for src in getattr(item,"SourceImageSequence",[]):
                uid = str(src.ReferencedSOPInstanceUID)
                if uid in ct["sop"]:
                    require(ct["sop"][uid]==i, "帧引用与物理位置不一致")
                else:
                    ct["missing_refs"].add(uid)
                    require(any(abs(z-pos[2])<TOL_MM for z in ct["gaps"]), "SEG 引用未找到 CT")
        parts[num].append(np.column_stack([np.full(len(xx),i),yy,xx]))
    records = []
    for num,fid in numbers.items():
        require(len(parts[num])>0, "空结节掩膜")
        row = ann.loc[fid]
        vox = np.unique(np.concatenate(parts[num]),axis=0)
        record = dict(patient_id=ct["patient"],series_uid=ct["uid"],reader_id=reader,
                      finding_id=fid,segment_number=num,mask_code=row["mask"],
                      finding_type=row.kind,annotation_record=int(row.csv_record),
                      score=int(row.score) if row.valid else "",seg_path=str(path),voxels=len(vox),
                      used_for_matching=int(row.include),seg_sop_uid=str(d.SOPInstanceUID))
        records.append((record,vox))
    return reader,records

def labels(med):
    return (0 if med<=3 else 1 if med>=4 else "",
            0 if med<=3 else 1 if med>=6 else "")


def candidate(ct, group, chained):
    rec = [g[0] for g in group]
    values = [g["score"] for g in rec]
    users = [g["reader_id"] for g in rec]
    unique = len(set(users))
    sig = ct["uid"]+"|"+"|".join(sorted(g["reader_id"]+":"+g["finding_id"] for g in rec))
    nid = "NLST-"+hashlib.sha256(sig.encode()).hexdigest()[:20]
    for g in rec:
        g["nodule_id"] = nid
    med = float(np.median(values)) if unique==len(users) else None
    normal, strict = labels(med) if med is not None else ("","")
    item = dict(patient_id=ct["patient"],series_uid=ct["uid"],nodule_id=nid,
                readers="|".join(users),scores="|".join(map(str,values)),n_readers=unique,
                n_masks=len(group),median_score=med,primary_label=normal,strict_label=strict,
                is_chain=int(chained),threshold_mm=float(ct["spacing"][1]),
                votes_required=(len(users)+1)//2,consensus_voxels=0,
                gap_in_voi="",gap_in_reader_mask="",gap_in_consensus_bbox="",
                gap_interpolation_risk="",gap_z_mm=json.dumps(ct["gaps"]),
                corrected_series_missing_slices=len(ct["gaps"]),ct_dirs=json.dumps(ct["dirs"]),
                eligible=0,strict_eligible=0,geometry_flags="",review_reason="")
    if unique!=len(users):
        item.update(status="duplicate_reader",review_reason="duplicate_reader")
        return item
    # 使用稀疏体素，避免为每位医生构造整肺三维数组。
    shape = (len(ct["z"]),ct["rows"],ct["cols"])
    merged = np.concatenate([g[1] for g in group])
    idx, counts = np.unique(np.ravel_multi_index(merged.T,shape), return_counts=True)
    mask = np.column_stack(np.unravel_index(idx[counts>=item["votes_required"]],shape))
    item["consensus_voxels"] = len(mask)
    if not len(mask):
        item.update(status="empty_consensus",review_reason="empty_consensus")
        return item
    grid = ct["z"]
    edges = np.r_[grid[0]-(grid[1]-grid[0])/2, (grid[1:]+grid[:-1])/2,
                  grid[-1]+(grid[-1]-grid[-2])/2]
    xyz = coord(ct,mask)
    lo = np.r_[xyz[:,:2].min(axis=0)-ct["spacing"]/2,edges[mask[:,0].min()]]
    hi = np.r_[xyz[:,:2].max(axis=0)+ct["spacing"]/2,edges[mask[:,0].max()+1]]
    center = (lo+hi)/2
    for axis, name in enumerate("xyz"):
        item["center_"+name+"_mm"] = float(center[axis])
        item["bbox_min_"+name+"_mm"] = float(lo[axis])
        item["bbox_max_"+name+"_mm"] = float(hi[axis])
        item["center_lps_"+name+"_mm"] = float((ct["basis"].T@center)[axis])
    gap_inside = any(abs(z-center[2])<=SIDE/2+1e-6 for z in ct["gaps"])
    # 检查 64 个采样平面在真实插值时是否跨过缺层，即使缺层中心略在边界外。
    samples = center[2]+np.arange(SIDE)-(SIDE-1)/2
    risk = any(np.any((samples>z-ct["step"]+1e-5)&(samples<z+ct["step"]-1e-5))
               for z in ct["gaps"])
    hit = any(np.any(abs(grid[merged[:,0]]-z)<1e-4) for z in ct["gaps"])
    through = any(lo[2]<=z<=hi[2] for z in ct["gaps"])
    item.update(gap_in_voi=int(gap_inside),gap_in_reader_mask=int(hit),
                gap_in_consensus_bbox=int(through),gap_interpolation_risk=int(risk))
    flags = []
    if hit:
        flags.append("missing_reader_mask_slice")
    if through:
        flags.append("gap_inside_consensus_extent")
    if gap_inside or risk:
        flags.append("gap_affects_crop")
    if np.any(hi-lo>SIDE+1e-6):
        flags.append("mask_larger_than_voi")
    if np.any(mask.min(axis=0)==0) or np.any(mask.max(axis=0)==np.array(shape)-1):
        flags.append("mask_touches_scan_edge")
    lower = np.r_[ct["origins"].max(axis=0),grid[0]]
    upper = np.r_[ct["origins"].min(axis=0)+(np.array([ct["cols"],ct["rows"]])-1)*ct["spacing"],grid[-1]]
    if np.any(center-31.5 < lower) or np.any(center+31.5 > upper):
        flags.append("ct_padding_review")
    item["geometry_flags"] = "|".join(flags)
    reason = (["chain_match"] if chained else []) + flags
    item["review_reason"] = "|".join(reason)
    if unique<MIN_READERS:
        status = "fewer_than_3_readers"
    elif normal=="":
        status = "median_3_5"
    elif reason:
        status = "review"
    else:
        status = "candidate"
        item.update(eligible=1,strict_eligible=int(strict!=""))
    item["status"] = status
    return item



SOURCE = OUTPUT
RUN17_1 = None  # 如果有多个通过的版本，可填完整的时间戳目录
PILOTS = OUTPUT.parent/"step17_2"/"pilot"
RUN17_2 = None
OUTPUT = OUTPUT.parent/"step17_3"/"full"
SMALL_VOXELS = 30  # 仅提示人工复核，不作为排除规则
LOW_HU = -1100
HIGH_HU = 3000
SCAN_CACHE = {}
VOI_SIZE = 64
SPACING_MM = 1.0
AIR_HU = -1024.
InputError = ValueError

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

def sample_ct_plane(ct, index, grid_x, grid_y):
    plane = ct.planes[index]
    require(plane.files, "裁剪或插值需要缺失层，停止该例")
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



def inputs(meta):
    choices = [Path(RUN17_1)/"audit.json"] if RUN17_1 else sorted(SOURCE.glob("*/audit.json"))
    good = [f for f in choices if json.loads(f.read_text(encoding="utf-8-sig")).get("status")=="passed"]
    require(len(good)==1, "请将 RUN17_1 填为唯一通过的时间戳目录："+str(good))
    src = good[0].parent
    audit = json.loads(good[0].read_text(encoding="utf-8-sig"))
    meta["source17_1"] = str(src)
    meta["audit17_1_sha256"] = sha(good[0])
    series, ann = read_tables(meta)
    require(audit["input_sha256"]==meta["input_sha256"],"第17-1步源表指纹变化")
    for name in ("primary_candidates.csv","primary_members.csv","patient_audit.csv"):
        f = src/name
        require(sha(f)==audit["output_sha256"][name], "历史清单变化："+name)
        meta["input_sha256"][str(f)] = sha(f)
    meta["input_sha256"][str(good[0])] = sha(good[0])
    def read(name):
        return pd.read_csv(src/(name+".csv"),dtype=str,keep_default_na=False,encoding="utf-8-sig")
    pool = read("primary_candidates")
    members = read("primary_members")
    patients = read("patient_audit")
    require(len(pool)==audit["primary"]["nodules"] and pool.nodule_id.is_unique
            and pool.patient_id.nunique()==audit["primary"]["patients"]
            and pool.eligible.eq("1").all() and pool.review_reason.eq("").all()
            and set(pool.nodule_id)==set(members.nodule_id)
            and len(patients)==501 and patients.patient_id.is_unique, "候选清单异常")
    pool["size"] = pool.consensus_voxels.astype(int)
    pool["corrected"] = pool.patient_id.map(patients.set_index("patient_id").corrected).astype(int)
    return series,ann,pool,members


def geometry(row, ann, record, expected):
    # 同一患者有多个结节时只读一次 CT 头和四份轮廓。内存中仅保留当前患者。
    if row.uid not in SCAN_CACHE:
        SCAN_CACHE.clear()
        SCAN_CACHE[row.uid] = load_patient(row,ann)
    ct,members = SCAN_CACHE[row.uid]
    return rebuild(ct,members,record,expected)


def load_patient(row,ann):
    ct,paths = read_ct(row)
    members = []
    readers = set()
    for path in paths:
        doc, group = seg_masks(path,ct,ann)
        require(doc not in readers, "同一医生多份分割")
        readers.add(doc)
        for rec,vox in group:
            if rec["used_for_matching"]:
                members.append((rec,vox))
    require(len(readers)==4 and len(ct["missing_refs"])<=len(ct["gaps"]), "SEG 引用缺失")
    return ct,members


def rebuild(ct,members,record,expected):
    selected = [(r,v) for r,v in members if str(r["annotation_record"]) in set(expected.annotation_record)]
    selected.sort(key=lambda t:(t[0]["reader_id"],int(t[0]["finding_id"])))
    require(len(selected)==len(expected)==int(record.n_readers)>=3, "轮廓计数不同")
    for member,v in selected:
        saved = expected[expected.annotation_record==str(member["annotation_record"])].iloc[0]
        for col in ("patient_id","series_uid","reader_id","finding_id","segment_number","seg_sop_uid",
                    "score","voxels","mask_code"):
            require(str(member[col])==str(saved[col]),"历史成员变化 "+col)
    again = candidate(ct,selected,False)
    for col in ("nodule_id","series_uid","patient_id","primary_label","strict_label","consensus_voxels",
                "votes_required","corrected_series_missing_slices","eligible"):
        require(str(again[col])==str(getattr(record,col)),"结节复算失败 "+col)
    for col in ("median_score","center_x_mm","center_y_mm","center_z_mm"):
        close(again[col],float(getattr(record,col)),1e-5,"评分或中心变化 "+col)
    shape = (len(ct["z"]),ct["rows"],ct["cols"])
    merged = np.concatenate([v for _,v in selected])
    ids, counts = np.unique(np.ravel_multi_index(merged.T,shape),return_counts=True)
    mask = np.column_stack(np.unravel_index(ids[counts>=int(record.votes_required)],shape))
    require(len(mask)==int(record.consensus_voxels), "共识体素数不一致")
    planes = {}
    for z in np.unique(mask[:,0]):
        ij = mask[mask[:,0]==z]
        planes[z] = np.zeros(shape[1:],dtype=np.uint8)
        planes[z][ij[:,1],ij[:,2]] = 1
    def vec(prefix):
        return np.array([float(getattr(record,prefix+k+"_mm")) for k in "xyz"])
    center = vec("center_")
    low,high = vec("bbox_min_"),vec("bbox_max_")
    close(center,(low+high)*.5,1e-6,"裁剪中心错误")
    require(not any(abs(z-center[2])<=32 for z in ct["gaps"]), "缺层位于 VOI 内")
    require(not any(np.any(np.isclose(ct["z"][mask[:,0]],z,atol=.001)) for z in ct["gaps"]),
            "缺层穿过共识")
    direction = ct["basis"].T
    close(direction@center,vec("center_lps_"),1e-4,"LPS 中心不匹配")
    src = [None]*len(ct["z"])
    for uid,i in ct["sop"].items():
        src[i] = ct["paths"][uid]
    native = SimpleNamespace(z_positions=ct["z"],spacing_yx=ct["spacing"][::-1],direction=direction,
                             shape_yx=shape[1:],planes=[
        SimpleNamespace(origin_xyz=np.r_[ct["origins"][i],z],files=[src[i]] if src[i] else [])
        for i,z in enumerate(ct["z"])])
    consensus = SimpleNamespace(center_xyz=center,planes=planes,offset_xy=(0,0),
                     bounds_lo_xyz=low,bounds_hi_xyz=high,touches_ct_edge=False)
    return ct,native,consensus


def plot_case(file, nid, image, mask, flags, gap):
    # 显示各自最大面积层的原始图和轮廓图，不显示评分、类别。
    fig,axes = plt.subplots(2,3,figsize=(10,7),facecolor="#101519")
    try:
        for axid,desc in enumerate(("Axial","Coronal","Sagittal")):
            area = mask.sum(axis=tuple(k for k in range(3) if k!=axid))
            level = int(np.argmax(area))
            piece = np.take(image,level,axis=axid)
            roi = np.take(mask,level,axis=axid)
            for i in range(2):
                axis = axes[i,axid]
                axis.imshow(piece,cmap="gray",vmin=-1000,vmax=400,interpolation="nearest",
                            origin="upper" if axid==0 else "lower")
                if i==1 and roi.any() and not roi.all():
                    axis.contour(roi,levels=[.5],colors=["#00ff9a"],linewidths=1.1)
                axis.set_axis_off()
                if i==0:
                    axis.set_title(f"{desc}  {level+1}/64",color="white",fontsize=10)
        fig.suptitle(nid+(" | gap outside crop" if gap else ""),color="white",fontsize=12)
        fig.text(.5,.015," / ".join(flags) if flags else "Visual review pending",color="white",
                 ha="center",fontsize=9)
        fig.subplots_adjust(left=.01,right=.99,top=.9,bottom=.05,wspace=.02,hspace=.04)
        fig.savefig(file,dpi=140,facecolor=fig.get_facecolor())
    finally:
        plt.close(fig)


def array_sha(x):
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def extract(row, ann, rec, expected, out):
    ct,native,mask0 = geometry(row,ann,rec,expected)
    image,mask,origin,flags,padding,step,max_gap = crop_voi(native,mask0)
    require(mask.any() and np.isfinite(image).all() and mask.shape==image.shape==(64,64,64),
            "图像或共识掩膜异常")
    require(np.isin(mask,[0,1]).all() and image.dtype==np.float32 and mask.dtype==np.uint8,
            "数组类型或掩膜值错误")
    require(max_gap<=1.5*step+.1 and padding==0, "插值涉及非正常间距或发生补边")
    metrics, alerts = mask_qc(image,mask)
    flags.extend(alerts)
    if ct["gaps"]:
        flags.append("gap_scan_outside_crop")
    center = native.direction@mask0.center_xyz
    close(origin+native.direction@np.full(3,31.5),center,1e-5,"原点回算中心错误")
    volume = out/"volumes"/(rec.nodule_id+".npz")
    png = out/"overlays"/(rec.nodule_id+".png")
    np.savez_compressed(volume,image_hu=image,mask=mask,array_order="zyx",
         spacing_xyz_mm=np.ones(3),origin_lps_mm=origin,direction_lps=native.direction,
         center_lps_mm=center,native_bbox_ct_xyz_mm=np.stack([mask0.bounds_lo_xyz,mask0.bounds_hi_xyz]),
         crop_center_method="consensus_bbox_midpoint",patient_id=rec.patient_id,
         series_uid=ct["uid"],study_uid=ct["study"],nodule_id=rec.nodule_id,
         label=np.uint8(int(rec.primary_label)),strict_label=np.int8(int(rec.strict_label or -1)))
    plot_case(png,rec.nodule_id,image,mask,flags,len(ct["gaps"]))
    return dict(**metrics,status="flagged_for_review" if flags else "awaiting_visual_review",
                volume_path=str(volume),qc_image_path=str(png),image_sha256=array_sha(image),
                mask_sha256=array_sha(mask),resampled_mask_voxels=int(mask.sum()),padding_fraction=padding,
                qc_flags="|".join(flags),min_hu=float(image.min()),max_hu=float(image.max()),
                native_step_mm=float(step),max_gap_in_crop_mm=float(max_gap),
                missing_referenced_slices=len(ct["missing_refs"]),detail="")

def validate(out, plan, meta):
    data = pd.read_csv(out/"full_inventory.csv",dtype=str,keep_default_na=False,encoding="utf-8-sig")
    require(len(data)==len(plan) and data.nodule_id.is_unique and list(data.nodule_id)==list(plan.nodule_id),
            "回读样本不符")
    require(set(f.stem for f in (out/"volumes").glob("*.npz"))==set(data.nodule_id)
            ==set(f.stem for f in (out/"overlays").glob("*.png")), "有文件缺失或多余")
    tick = time.perf_counter()
    for seq,row in enumerate(data.itertuples(index=False),1):
        if seq%50==0 or seq==len(data):
            print(f"[4/4] {seq}/{len(data)} 回读审核，预计剩余 {(time.perf_counter()-tick)*(len(data)-seq)/seq:.0f} 秒",flush=True)
        with np.load(row.volume_path,allow_pickle=False) as pack:
            x,y = pack["image_hu"],pack["mask"]
            require(x.shape==y.shape==(64,64,64) and array_sha(x)==row.image_sha256
                    and array_sha(y)==row.mask_sha256 and int(y.sum())==int(row.resampled_mask_voxels)
                    and str(pack["nodule_id"].item())==row.nodule_id
                    and str(pack["patient_id"].item())==row.patient_id
                    and str(pack["series_uid"].item())==row.series_uid
                    and int(pack["label"])==int(row.primary_label)
                    and int(pack["strict_label"])==int(row.strict_label or -1), "输出回读不符")
            require(np.array_equal(pack["spacing_xyz_mm"],np.ones(3)), "输出间距变化")
            center = pack["origin_lps_mm"]+pack["direction_lps"]@np.full(3,31.5)
            close(center,pack["center_lps_mm"],1e-5,"物理中心回读异常")
            close(center,[float(getattr(row,"center_lps_"+k+"_mm")) for k in "xyz"],1e-4,"源中心变化")
        require(plt.imread(row.qc_image_path).size>0,"叠加图回读失败")
    for file,h in meta["input_sha256"].items():
        require(sha(Path(file))==h,"输入文件运行中变化 "+file)



def mask_qc(image, mask):
    region = mask.astype(bool)
    # 26 邻域；保持共识原样。分离区即便只有一个体素也记录。
    lab, n = components(region,structure=np.ones((3,3,3),dtype=np.uint8))
    sizes = sorted(np.bincount(lab.ravel())[1:].tolist(),reverse=True)
    require(n>0,"共识为空")
    dims = np.ptp(np.argwhere(region),axis=0)+1
    low = image<LOW_HU
    high = image>HIGH_HU
    flags = []
    if int(mask.sum())<SMALL_VOXELS:
        flags.append("small_mask")
    if min(dims)<3:
        flags.append("short_axis_under_3_voxels")
    if n>1:
        flags.append("separate_components")
    for kind,idx in [("low",low),("high",high)]:
        if idx.any():
            flags.append(kind+"_hu_in_voi")
        if (idx & region).any():
            flags.append(kind+"_hu_in_mask")
    details = dict(component_count=int(n),component_sizes=json.dumps(sizes),
                   isolated_voxels=int(sum(sizes[1:])),largest_component=int(sizes[0]),
                   mask_extent_zyx=json.dumps(dims.tolist()),low_hu_in_voi=int(low.sum()),
                   low_hu_in_mask=int((low & region).sum()),high_hu_in_voi=int(high.sum()),
                   high_hu_in_mask=int((high & region).sum()),mean_mask_hu=float(image[region].mean()))
    return details,flags


def history(meta, pool):
    paths = [Path(RUN17_2)/"audit.json"] if RUN17_2 else sorted(PILOTS.glob("*/audit.json"))
    matches = []
    for path in paths:
        audit = json.loads(path.read_text(encoding="utf-8-sig"))
        if audit.get("status")=="passed" and Path(audit["source17_1"])==Path(meta["source17_1"]):
            matches.append(path)
    require(len(matches)==1, "请将 RUN17_2 填为唯一通过的试跑时间戳目录 "+str(matches))
    path = matches[0]
    audit = json.loads(path.read_text(encoding="utf-8-sig"))
    inv = path.parent/"pilot_inventory.csv"
    require(sha(inv)==audit["output_sha256"][inv.name] and audit["files_checked"]==20,
            "17-2 试提取清单不一致")
    meta["source17_2"] = str(path.parent)
    for f in (path,inv):
        meta["input_sha256"][str(f)] = sha(f)
    pilot = pd.read_csv(inv,dtype=str,keep_default_na=False,encoding="utf-8-sig")
    require(len(pilot)==20 and pilot.nodule_id.is_unique and set(pilot.nodule_id)<=set(pool.nodule_id),
            "试跑编号不在主候选表")
    check = pool.set_index("nodule_id").loc[pilot.nodule_id]
    for key in ["patient_id","series_uid","primary_label","strict_label","consensus_voxels"]:
        require(np.array_equal(check[key],pilot[key]),"试跑病例不一致 "+key)
    require(set(pool[pool.corrected_series_missing_slices.astype(int)>0].nodule_id)
            <=set(pilot.nodule_id),"缺层病例清单有变化")
    require(len(pool)==765 and pool.patient_id.nunique()==382 and pool.primary_label.eq("1").sum()==294
            and pool.strict_eligible.eq("1").sum()==571, "外部队列与已核对的 17-1 数量不符")
    return pilot.set_index("nodule_id").to_dict("index")


def cached(out, rec):
    file = out/"records"/(rec.nodule_id+".json")
    if not file.exists():
        return None
    try:
        prior = json.loads(file.read_text(encoding="utf-8-sig"))
        for k in ("patient_id","series_uid","nodule_id","primary_label","strict_label"):
            require(prior[k]==getattr(rec,k),"续跑病例不同")
        for path, digest in [("volume_path","npz_sha256"),("qc_image_path","png_sha256")]:
            require(sha(Path(prior[path]))==prior[digest],"续跑文件变化")
        return prior
    except (OSError,ValueError,KeyError):
        return None


def one(out,rec,row,ann,members,pilot):
    result = extract(row,ann,rec,members,out)
    result["npz_sha256"] = sha(Path(result["volume_path"]))
    result["png_sha256"] = sha(Path(result["qc_image_path"]))
    result["pilot_check"] = "not_in_pilot"
    if rec.nodule_id in pilot:
        prev = pilot[rec.nodule_id]
        require(result["image_sha256"]==prev["image_sha256"] and result["mask_sha256"]==prev["mask_sha256"],
                "17-2 影像或掩膜逐体素对照失败")
        result["pilot_check"] = "identical"
    entry = dict(rec._asdict(),**result)
    dump(out/"records"/(rec.nodule_id+".json"),entry)
    return entry


def export(out, data, meta):
    df = pd.DataFrame(data)
    save(out,"full_inventory",df)
    fail = df.status.eq("failed")
    save(out,"failed_cases",df[fail])
    save(out,"gap_cases",df[df.corrected_series_missing_slices.astype(int)>0])
    meta.update(total=len(df),extracted=int((~fail).sum()),failed=int(fail.sum()))
    if fail.all():
        return
    ok = df[~fail].copy()
    save(out,"strict_inventory",ok[ok.strict_eligible=="1"])
    save(out,"flagged_cases",ok[ok.qc_flags!=""])
    save(out,"small_masks",ok[ok.resampled_mask_voxels<SMALL_VOXELS])
    save(out,"disconnected_masks",ok[ok.component_count>1])
    save(out,"hu_review",ok[(ok.low_hu_in_voi>0)|(ok.high_hu_in_voi>0)])
    flags = Counter(t for group in ok.qc_flags for t in group.split("|") if t)
    summary = pd.DataFrame([dict(flag=flag,nodules=n) for flag,n in flags.most_common()],
                           columns=["flag","nodules"])
    save(out,"qc_summary",summary)
    review = ok[["nodule_id","patient_id","qc_image_path","qc_flags"]].copy()
    for col in ["alignment_ok","whole_nodule_visible","decision","notes"]:
        review[col] = ""
    if not (out/"visual_review.csv").exists():
        save(out,"visual_review",review)
    else:
        save(out,"visual_review_new_template",review)
    meta.update(flag_counts=dict(flags),flagged=int(ok.qc_flags.ne("").sum()),
                pilot_identical=int(ok.pilot_check.eq("identical").sum()),
                primary_low=int(ok.primary_label.eq("0").sum()),primary_high=int(ok.primary_label.eq("1").sum()),
                strict_nodules=int(ok.strict_eligible.eq("1").sum()),
                gap_nodules=int(ok.corrected_series_missing_slices.astype(int).gt(0).sum()),
                mask_voxels_min=int(ok.resampled_mask_voxels.min()),
                mask_voxels_max=int(ok.resampled_mask_voxels.max()))


def run():
    OUTPUT.mkdir(parents=True,exist_ok=True)
    print("Step17-3 全量提取，预计 15～65 分钟，机械硬盘可能更久。输出根目录",OUTPUT,flush=True)
    meta=dict(experiment="Step17-3",status="running",input_sha256={},script_sha256=sha(Path(__file__)),
              manual_review="pending",spacing_xyz_mm=[1.0]*3,shape_zyx=[64]*3,
              crop="consensus bbox midpoint",ct="HU linear",mask="nearest 50% consensus",
              pydicom=pydicom.__version__,numpy=np.__version__,small_voxel_alert=SMALL_VOXELS,
              low_hu_alert=LOW_HU,high_hu_alert=HIGH_HU)
    log("[1/4] 核对 17-1 全部主分析候选和 17-2 试提取记录")
    series,ann,plan,members = inputs(meta)
    pilot = history(meta,plan)
    plan = plan.sort_values(["patient_id","nodule_id"]).reset_index(drop=True)
    key = hashlib.sha256(json.dumps([meta["input_sha256"],meta["script_sha256"]],
                                    sort_keys=True).encode()).hexdigest()
    out = OUTPUT/key[:16]
    out.mkdir(exist_ok=True)
    report = out/"audit.json"
    if report.exists():
        old = json.loads(report.read_text(encoding="utf-8-sig"))
        require(old["run_key"]==key,"已有目录版本不一致")
    meta.update(run_key=key,planned=len(plan),patients=int(plan.patient_id.nunique()))
    print("本次输出",out,flush=True)
    import shutil
    require(shutil.disk_usage(out).free>2*1024**3,"H盘可用空间不足2GB")
    for folder in ("volumes","overlays","records"):
        (out/folder).mkdir(exist_ok=True)
    dump(report,meta)
    try:
        save(out,"selection",plan)
        mapping = {row.patient:row for row in series.itertuples(index=False)}
        groups = {k:g for k,g in members.groupby("nodule_id")}
        patients = {k:g for k,g in ann.groupby("patient")}
        data = []
        reused = 0
        errors = 0
        tic = time.perf_counter()
        next_tick = tic
        for i,rec in enumerate(plan.itertuples(index=False),1):
            entry = cached(out,rec)
            if entry is not None:
                reused += 1
            else:
                try:
                    entry = one(out,rec,mapping[rec.patient_id],patients[rec.patient_id],
                                groups[rec.nodule_id],pilot)
                except Exception as exc:
                    errors += 1
                    entry = dict(rec._asdict(),status="failed",detail=str(exc))
                    with (out/"errors.txt").open("a",encoding="utf-8") as file:
                        file.write(datetime.now().isoformat()+" "+rec.nodule_id+"\n"+traceback.format_exc()+"\n")
                    log(f"{rec.nodule_id} 未通过：{exc}")
            data.append(entry)
            now = time.perf_counter()
            if now>=next_tick or i%50==0 or i==len(plan):
                eta = (now-tic)*(len(plan)-i)/max(1,i-reused)/60
                log(f"[2/4] {i}/{len(plan)} ({i/len(plan):.1%}) | 复用 {reused} | 失败 {errors} | "
                    + (f"本阶段预计剩余 {eta:.1f} 分钟" if i>reused else "核对续跑记录中"))
                next_tick = now+10
            if errors==10 and i<=10:
                break
        meta["reused"]=reused
        log("[3/4] 汇总主分析和严格分析清单，生成复核名单")
        export(out,data,meta)
        require(not errors and len(data)==len(plan),"部分病例失败，详见 failed_cases.csv 和 errors.txt。修复后直接重跑。")
        require(meta["pilot_identical"]==len(pilot) and meta["strict_nodules"]==571 and
                meta["primary_low"]==471 and meta["primary_high"]==294,"试跑复现或标签数量异常")
        log("[4/4] 回读压缩包、图片和清单，检查全部输出")
        validate(out,plan,meta)
        require(sha(Path(__file__))==meta["script_sha256"],"运行中脚本发生变化")
        meta.update(status="passed",files_checked=len(data),elapsed_seconds=time.perf_counter()-START,
                    output_sha256={f.name:sha(f) for f in out.glob("*.csv") if not f.name.startswith("visual_review")})
        dump(report,meta)
        print(json.dumps({k:meta[k] for k in ("status","patients","total","extracted","failed","files_checked",
               "pilot_identical","primary_low","primary_high","strict_nodules","gap_nodules","flagged",
               "flag_counts","reused")},ensure_ascii=False,indent=2))
        log("文件审核完成，叠加图待查看。结果目录 "+str(out))
    except BaseException as exc:
        meta.update(status="failed",error=str(exc),traceback=traceback.format_exc(),
                    elapsed_seconds=time.perf_counter()-START)
        dump(report,meta)
        print("审核未通过或已中断，详见",report,flush=True)
        raise


def main():
    # 退出后系统自动释放互斥锁；即使突然关机，旧锁文件也不阻碍续跑。
    OUTPUT.mkdir(parents=True,exist_ok=True)
    with (OUTPUT/"extract.lock").open("a+b") as lock:
        if lock.tell()==0:
            lock.write(b"0")
            lock.flush()
        lock.seek(0)
        try:
            if os.name=="nt":
                import msvcrt
                msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
            else:
                import fcntl
                fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except OSError as exc:
            raise SystemExit("目录锁定失败，请检查是否已经运行 Step17-3。"+str(exc))
        run()


if __name__=="__main__":
    main()
