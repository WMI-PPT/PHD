"""Step17-1 | NLST501 外部队列筛查。只读 F 盘，所有结果写到 H 盘的新目录。
直接使用 Step15-24 的解释器，依赖 numpy、pandas、pydicom、scipy。
不运行模型，不提取 VOI，不重新下载。耗时主要取决于 8 万多张 CT 的读盘速度。
规则固定在模型评估之前：仅 TL、同一医生有评分且有匹配轮廓才计票。
匹配沿用 LIDC 的近邻轮廓距离连通分组；重复医生、链式合并进入人工复核。
主分析中位数 <=3 或 >=4，严格分析 <=3 或 >=6；中间值排除；均要求至少3人。
50% 共识 (3人2票、4人2票)，1mm x 64^3，包围盒边界中点。这里只计划裁剪。
缺层处按真实物理位置核对分割；不插补，不用原版覆盖修正版。
输出的 eligible 是下一步候选，仍须做 CT-SEG 叠加检查和提取质量审核。
"""
import os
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

def group_contours(ct, masks):
    # 3D 体素中心的最小欧氏距离 <= 一行像素间距；与原 H1 匹配容差保持一致。
    tol = float(ct["spacing"][1])
    points = [coord(ct,v) for _,v in masks]
    edges = np.eye(len(masks),dtype=bool)
    boxes = [(pts.min(axis=0),pts.max(axis=0)) for pts in points]
    trees = {}
    for i,j in combinations(range(len(masks)),2):
        l,h = boxes[i]
        a,b = boxes[j]
        if np.linalg.norm(np.maximum(0,np.maximum(l-b,a-h))) > tol+1e-6:
            continue
        if i not in trees:
            trees[i] = cKDTree(points[i])
        if trees[i].query(points[j], distance_upper_bound=tol+1e-6)[0].min() <= tol+1e-6:
            edges[i,j] = edges[j,i] = True
    left = set(range(len(masks)))
    while left:
        group = {min(left)}
        while True:
            new = set(np.flatnonzero(edges[sorted(group)].any(axis=0)))
            if new==group:
                break
            group = new
        left -= group
        order = sorted(group)
        chained = not edges[np.ix_(order,order)].all()
        yield [masks[i] for i in order], bool(chained)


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


def screen(row, ann):
    ct, paths = read_ct(row)
    doctors = set()
    members = []
    for path in paths:
        doc, partial = seg_masks(path, ct, ann)
        require(doc not in doctors, "同医生重复 SEG 文件")
        doctors.add(doc)
        members.extend(partial)
    require(doctors==set(ann.reader) and len(members)==int(ann.has_mask.sum()),
            "SEG 与医生或标注不一致")
    require(len(ct["missing_refs"])<=len(ct["gaps"]), "存在无法解释的切片引用缺失")
    selected = [(r,v) for r,v in members if r["used_for_matching"]]
    selected.sort(key=lambda t:(t[0]["reader_id"],int(t[0]["finding_id"])))
    groups = [candidate(ct,g,chain) for g,chain in group_contours(ct, selected)]
    info = dict(patient_id=row.patient,series_uid=row.uid,original_uid=row.original_uid,
                corrected=int(bool(row.original_uid)),expected=row.expected,actual=ct["received"],
                step_mm=ct["step"],gap_count=len(ct["gaps"]),gap_z_mm=json.dumps(ct["gaps"]),
                missing_instance=json.dumps(ct["missing_instance"]),
                missing_referenced_slices=len(ct["missing_refs"]),readers=len(doctors),
                masks=len(members),usable_tl=len(selected),clusters=len(groups),
                eligible=sum(g["eligible"] for g in groups),ct_dirs=json.dumps(ct["dirs"]),
                status="checked",detail="")
    return info,[rec for rec,_ in members],groups


def summarize(frame, field):
    return dict(patients=int(frame.patient_id.nunique()),nodules=len(frame),
                low=int(frame[field].eq(0).sum()),high=int(frame[field].eq(1).sum()))


def finish(out, meta, a, cases, records, nodules):
    pat = pd.DataFrame(cases)
    all_m = pd.DataFrame(records)
    d = pd.DataFrame(nodules)
    save(out,"patient_audit",pat)
    save(out,"failed_patients",pat[pat.status=="error"])
    if len(all_m):
        save(out,"reader_masks",all_m)
    if not len(d):
        raise ValueError("没有生成结节，请先查看 failed_patients.csv 中的 detail")
    save(out,"nodules_all",d)
    main = d[d.eligible==1].copy()
    strict = d[d.strict_eligible==1].copy()
    save(out,"primary_candidates",main)
    save(out,"strict_candidates",strict)
    save(out,"manual_review",d[d.review_reason!=""])
    save(out,"gap_patients",pat[pat.gap_count.fillna(0)>0])
    save(out,"gap_nodules",d[d.corrected_series_missing_slices>0])
    save(out,"annotations_without_masks",a[a.valid & ~a.has_mask][
        ["patient","uid","reader","finding","kind","rating","csv_record"]])
    save(out,"primary_members",all_m[all_m.nodule_id.isin(main.nodule_id)])
    meta.update(primary=summarize(main,"primary_label"),strict=summarize(strict,"strict_label"),
        matched_groups=len(d),patients_checked=int(pat.status.eq("checked").sum()),
        failed_patients=int(pat.status.eq("error").sum()),mask_segments=len(all_m),
        group_status={k:int(v) for k,v in d.status.value_counts().items()},
        gaps=int(pat.gap_count.fillna(0).sum()),gapped_patients=int((pat.gap_count.fillna(0)>0).sum()),
        candidate_from_gap_scans=int(main.corrected_series_missing_slices.gt(0).sum()),
        gap_voi=int(d.gap_in_voi.eq(1).sum()),gap_reader_mask=int(d.gap_in_reader_mask.eq(1).sum()),
        gap_interpolation=int(d.gap_interpolation_risk.eq(1).sum()),
        primary_without_gap_patients=summarize(main[main.corrected_series_missing_slices.eq(0)],"primary_label"))
    print(json.dumps({k:v for k,v in meta.items() if k not in ["input_sha256","script_sha256"]},
                     ensure_ascii=False,indent=2),flush=True)
    require(len(pat)==501 and pat.patient_id.is_unique and meta["failed_patients"]==0,
            "部分患者未核对通过。请查看 failed_patients.csv，当前计数仅供排查。")
    require(len(all_m)==meta["mask_records"] and set(all_m.annotation_record)==set(a[a.has_mask].csv_record)
            and all_m.annotation_record.is_unique and d.nodule_id.is_unique, "掩膜、标注或结节数审核失败")
    require(all_m.used_for_matching.sum()==meta["target_with_score_mask"]==d.n_masks.sum(),
            "有轮廓记录遗漏或重复")
    require(len(main)>0, "主分析未找到可用候选")
    log("[4/4] 回读各表、复算评分、逐例核对身份和缺层标记")
    def reload(name):
        return pd.read_csv(out/(name+".csv"),encoding="utf-8-sig",dtype=str,keep_default_na=False)

    check_m = reload("reader_masks")
    check_n = reload("nodules_all")
    require(len(check_n)==len(d) and check_n.nodule_id.is_unique and len(check_m)==len(all_m),
            "回读记录数不符")
    gg = {key:g for key,g in check_m[check_m.used_for_matching=="1"].groupby("nodule_id")}
    require(set(gg)==set(check_n.nodule_id), "匹配成员缺失")
    for x in check_n.itertuples(index=False):
        g = gg[x.nodule_id]
        require(set(g.patient_id)=={x.patient_id} and set(g.series_uid)=={x.series_uid}
                and len(g)==int(x.n_masks) and g.reader_id.nunique()==int(x.n_readers)
                and g.finding_type.eq("TL").all(), "结节成员串联错误")
        if x.status=="duplicate_reader":
            require(x.eligible=="0" and g.reader_id.nunique()<len(g), "重复医生未隔离")
            continue
        v = float(np.median(g.score.astype(int)))
        b,h = labels(v)
        require(float(x.median_score)==v and str(b)==x.primary_label and str(h)==x.strict_label,
                "分组复算不一致")
        if x.eligible=="1":
            require(len(g)>=MIN_READERS and len(g)==g.reader_id.nunique() and x.review_reason==""
                    and x.primary_label in ("0","1") and x.status=="candidate"
                    and int(x.consensus_voxels)>0 and x.gap_in_voi=="0" and x.gap_in_reader_mask=="0"
                    and x.gap_interpolation_risk=="0" and x.is_chain=="0", "候选质量违规")
    for name,flag in [("primary_candidates","eligible"),("strict_candidates","strict_eligible")]:
        table = reload(name)
        require(table.nodule_id.is_unique and set(table.nodule_id)==set(check_n[check_n[flag]=="1"].nodule_id),
                "候选表成员变化")
    require(set(reload("primary_members").annotation_record)==set(check_m[
        check_m.nodule_id.isin(main.nodule_id)].annotation_record), "候选医生名单不符")
    for src,hexval in meta["input_sha256"].items():
        require(sha(Path(src))==hexval,"源表运行中变化")
    require(sha(Path(__file__))==meta["script_sha256"],"运行中脚本发生变化")


def main():
    out = OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    print("Step17-1 | 预计 5～35 分钟，机械硬盘或首次读取可能更长。请保持 F、H 盘连接。",flush=True)
    print("输出目录",out,flush=True)
    meta = dict(status="running",experiment="Step17-1",source=str(ROOT),input_sha256={},
                script_sha256=sha(Path(__file__)),python=sys.version,pydicom=pydicom.__version__,
                numpy=np.__version__,pandas=pd.__version__,primary_rule="TL; >=3 scored readers with masks; median <=3 vs >=4",
                strict_rule="median <=3 vs >=6",mask_fraction=.5,voi_shape=[64]*3,spacing_mm=1,
                matching="minimum foreground distance <= in-plane row spacing, connected components",
                scope="screening only, no VOI extraction, imaging alignment review pending")
    report = out/"audit.json"
    dump(report,meta)
    try:
        log("[1/4] 核对 CT 序列表、修正表和医生评分表")
        series, ann = read_tables(meta)
        cases, records, nodules = [],[],[]
        begin = time.perf_counter()
        by_patient = {k:v for k,v in ann.groupby("patient")}
        for i,row in enumerate(series.itertuples(index=False),1):
            try:
                info, members, groups = screen(row,by_patient[row.patient])
                cases.append(info)
                records.extend(members)
                nodules.extend(groups)
                if info["gap_count"]:
                    log(f"缺层复核 {row.patient} | 结节组 {len(groups)} | 候选 {info['eligible']}")
            except Exception as exc:
                cases.append(dict(patient_id=row.patient,series_uid=row.uid,status="error",
                                  detail=type(exc).__name__+": "+str(exc),gap_count=0))
                with (out/"errors.txt").open("a",encoding="utf-8") as file:
                    file.write(row.patient+"\n"+traceback.format_exc()+"\n")
                if i<=5 or len([e for e in cases if e["status"]=="error"])<=5:
                    log(f"患者 {row.patient} 核对异常：{exc}")
            if i==1 or i%10==0 or i==len(series):
                progress(i,len(series),begin)
            if i==10 and all(k["status"]=="error" for k in cases):
                save(out,"failed_patients",pd.DataFrame(cases))
                raise ValueError("前10位均未通过，已提前停止，请核对 errors.txt")
        log("[3/4] 保存清单和缺层报告")
        finish(out,meta,ann,cases,records,nodules)
        meta.update(status="passed",elapsed_seconds=time.perf_counter()-START,
                    output_sha256={k.name:sha(k) for k in out.glob("*.csv")})
        dump(report,meta)
        log("清单审核通过，结果目录 "+str(out))
    except Exception as exc:
        meta.update(status="failed",error=str(exc),traceback=traceback.format_exc(),
                    elapsed_seconds=time.perf_counter()-START)
        dump(report,meta)
        print("审核未通过，详见",report,flush=True)
        raise


if __name__=="__main__":
    main()
