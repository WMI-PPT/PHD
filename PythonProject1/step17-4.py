"""Step17-4 | NLST501 外部验证原始三维纹理，单文件直接运行。
使用与第4步一致的 pyrad39 环境。只读历史文件；仅输出 H 盘新的 Step17-4 目录。
主表 765 个结节，严格表从主表按 ID 取子集。保留共识掩膜和所有异常标记。
每个结节从原 NPZ 重算，再改写掩膜外背景进行第三次核对。审核不替代人工复核。
不拟合、标准化、挑选特征或运行模型。不得向原训练近邻库写入外部病例。
"""
from datetime import datetime
import traceback
import os
import sys
import io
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


EXPERIMENT_ROOT = Path(r"H:\LIDC-IDRI-H1")
DATA = Path(r"H:\NLST501_audit")
FULL_ROOT = DATA / "step17_3" / "full"
OUT_ROOT = DATA / "step17_4" / "full"
REFERENCE = EXPERIMENT_ROOT / "step4_radiomics" / "full"
FREEZE_ROOT = EXPERIMENT_ROOT / "step15" / "21_prepare_inference"
RUN17_3 = None  # 如果有多个通过版本，只在这里填入选定的完整目录
RUN21 = None    # 若有多个训练推理包，填入第23步选用的完整目录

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
IDENTITY = ("patient_id","nodule_id","series_uid","label")
META = ("split","patient_id","nodule_id","study_uid","series_uid","label","qc_flags","volume_path")
QC = ("patient_id","nodule_id","series_uid","qc_flags","status","mask_voxels",
      "mask_extent_zyx","bins_25hu","min_mask_hu","max_mask_hu","component_count",
      "valid_features","detail")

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
    raw = Path(row["volume_path"]).read_bytes()
    require(hashlib.sha256(raw).hexdigest()==row["npz_sha256"],"NPZ 文件内容改变")
    with np.load(io.BytesIO(raw), allow_pickle=False) as archive:
        uid = str(archive["study_uid"].item())
        require(uid and uid not in ("None","nan") and (row["study_uid"] in ("",uid)) and
                int(archive["strict_label"].item())==int(row["strict_label"] or "-1"),"检查或严格分组不符")
        row["study_uid"] = uid
        origin0 = archive["origin_lps_mm"]
        center = origin0+archive["direction_lps"]@np.full(3,31.5)
        require(np.allclose(center,[float(row["center_lps_"+k+"_mm"]) for k in "xyz"],rtol=0,atol=1e-4),
                "物理中心变化")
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
        raise ValueError("CT 或掩膜哈希与第 17-3 步审核记录不符")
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



def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def source(root, selected):
    paths = [Path(selected)/"audit.json"] if selected else sorted(root.glob("*/audit.json"))
    good = [f for f in paths if read_json(f).get("status")=="passed"]
    require(len(good)==1, "无法唯一确定通过的历史版本，请指定 RUN17_3 或 RUN21："+str(good))
    return good[0].parent


def inputs(audit, columns):
    src = source(FULL_ROOT,RUN17_3)
    bundle = source(FREEZE_ROOT,RUN21)
    previous = read_json(src/"audit.json")
    frozen = read_json(bundle/"audit.json")
    audit.update(source17_3=str(src),source21=str(bundle))
    def lock(path, expected=None):
        h = file_hash(path)
        require(expected is None or expected==h, "文件指纹不一致 "+str(path))
        audit["input_sha256"][str(path)] = h
        return path
    lock(src/"audit.json")
    lock(bundle/"audit.json")
    require(previous["experiment"]=="Step17-3" and previous["failed"]==0 and
            previous["files_checked"]==previous["extracted"]==765 and previous["pilot_identical"]==20,
            "17-3 的数量或试提取对照不符")
    for filename,digest in previous["input_sha256"].items():
        lock(Path(filename),digest)
    def table(name):
        return read_csv(lock(src/name,previous["output_sha256"][name]))[1]
    pool = table("full_inventory.csv")
    strict = table("strict_inventory.csv")
    require(len(table("failed_cases.csv"))==0,"17-3 失败表非空")
    ref = read_json(lock(REFERENCE/"radiomics_config.json"))
    check = read_json(lock(REFERENCE/"radiomics_audit.json"))
    actual = dict(PyRadiomics=radiomics.__version__,SimpleITK=sitk.Version_VersionString(),
                  numpy=np.__version__,python=platform.python_version())
    audit["software"] = actual
    for package in ("PyRadiomics","SimpleITK","numpy"):
        require(actual[package]==ref["software"][package],package+" 版本不同，需要 "+
                ref["software"][package]+"，请使用第4步 pyrad39 环境")
    require(ref["settings"]==SETTINGS and ref["feature_counts"]==FEATURE_COUNTS and
            tuple(ref["feature_columns"])==columns and check["status"]=="passed" and
            check["mode"]=="full" and check["failed_nodules"]==0, "LIDC 第4步设置或顺序变化")
    order = lock(bundle/"feature_order.csv",frozen["output_sha256"]["feature_order.csv"])
    sequence = read_csv(order)[1]
    require(tuple(k["column"] for k in sequence)==columns
            and [int(k["position"]) for k in sequence]==list(range(1,57)),"推理包 56 项顺序不符")
    trpath = REFERENCE/"train_features.csv"
    training = lock(trpath,frozen["input_sha256"][str(trpath)])
    with training.open(encoding="utf-8-sig",newline="") as stream:
        require(tuple(next(csv.reader(stream)))==META+columns, "训练表元数据或特征顺序错误")
    require(len(pool)==765 and len({r["patient_id"] for r in pool})==382 and len(strict)==571,
            "队列规模变化")
    for field in ("nodule_id","volume_path","npz_sha256","image_sha256"):
        require(len({r[field] for r in pool})==len(pool), "发现重复 "+field)
    require([r for r in pool if r["strict_eligible"]=="1"]==strict, "严格清单与主表子集不一致")
    require(Counter(r["primary_label"] for r in pool)=={"0":471,"1":294} and
            Counter(r["strict_label"] for r in strict)=={"0":471,"1":100},"标签计数错误")
    for r in pool:
        require(r["eligible"]=="1" and r["status"] in ("awaiting_visual_review","flagged_for_review")
                and float(r["padding_fraction"])==0 and r["gap_interpolation_risk"]=="0"
                and r["gap_in_voi"]=="0" and r["gap_in_reader_mask"]=="0","候选几何异常")
        require(Path(r["volume_path"]).resolve()==(src/"volumes"/(r["nodule_id"]+".npz")).resolve(),
                "VOI 路径不属于本次 17-3")
        med = float(r["median_score"])
        require((med<=3 or med>=4) and r["primary_label"]==str(int(med>=4))
                and r["strict_label"]==("0" if med<=3 else "1" if med>=6 else "")
                and r["strict_eligible"]==str(int(med<=3 or med>=6)), "评分标签复核错误")
        r.update(split="external",label=r["primary_label"],study_uid="")
    audit.update(nodules=len(pool),patients=len({r["patient_id"] for r in pool}),
                 strict_nodules=len(strict),strict_patients=len({r["patient_id"] for r in strict}),
                 flagged=sum(bool(r["qc_flags"]) for r in pool),
                 step17_3_manual_review=previous.get("manual_review","pending"))
    return pool


def one(row, extractor, columns):
    image,mask,n,shape = load_voi(row)
    # 直接使用 load_voi 中已核对的数组计算分箱，按第4步不截断、不去除小岛。
    vals = sitk.GetArrayViewFromImage(image)[sitk.GetArrayViewFromImage(mask)>0]
    bins = len(np.unique(np.floor(vals/SETTINGS["binWidth"])))
    require(bins>=2, "掩膜内不足两个灰度箱，请复核")
    require(int((vals<-1100).sum())==int(row["low_hu_in_mask"]) and
            int((vals>3000).sum())==int(row["high_hu_in_mask"]), "掩膜内 HU 记录不符")
    row["mask_metrics"] = dict(mask_voxels=n,mask_extent_zyx=json.dumps(shape),bins_25hu=bins,
                             min_mask_hu=float(vals.min()),max_mask_hu=float(vals.max()),
                             component_count=int(row["component_count"]))
    return image,mask


def metadata(row):
    return {f:row[f] for f in META}


def write_features(out, cases, extractor, cols):
    ready, quality, failed = [],[],[]
    for row in progress(cases, "[2/4] 逐例核对 NPZ 并提取 56 项纹理"):
        try:
            image,mask = one(row,extractor,cols)
            features = calculate(extractor,cols,image,mask)
            ready.append({**metadata(row),**features})
            quality.append(dict(**{k:row[k] for k in QC[:4]},**row["mask_metrics"],
                                status="passed",valid_features=len(features),detail=""))
        except Exception as exc:
            detail = f"{type(exc).__name__}: {exc}"
            bad = dict(**{k:row[k] for k in QC[:4]},**row.get("mask_metrics",{}),
                       status="failed",valid_features=0,detail=detail)
            quality.append(bad)
            failed.append(bad)
            print("提取失败",row["nodule_id"],detail,flush=True)
            with (out/"errors.txt").open("a",encoding="utf-8") as file:
                file.write(row["nodule_id"]+"\n"+traceback.format_exc()+"\n")
    write_csv(out/"radiomics_qc.csv",QC,quality)
    write_csv(out/"failed_cases.csv",QC,failed)
    write_csv(out/"flagged_qc.csv",QC,[r for r in quality if r["qc_flags"]])
    if failed:
        write_csv(out/"partial_only.csv",META+cols,ready)
        raise ValueError(f"{len(failed)} 个结节未通过，请查看 failed_cases.csv。部分表不能用于正式评估。")
    return ready,quality


def verify_features(path, cases, cols):
    names, rows = read_csv(path)
    require(names==META+cols and len(rows)==len(cases),"输出数量、列名或特征顺序不符")
    for orig,saved in zip(cases,rows):
        require(metadata(orig)=={k:saved[k] for k in META},"回读身份或标签错误："+orig["nodule_id"])
    matrix = np.array([[float(r[key]) for key in cols] for r in rows],dtype=float)
    require(matrix.shape==(len(cases),56) and np.isfinite(matrix).all(),"特征维度或有限值检查未通过")
    return {r["nodule_id"]:r for r in rows},matrix


def verify_repeat(cases, written, cols, out):
    extractor, repeat_cols = make_extractor()
    require(repeat_cols==cols,"复算器列顺序变化")
    comparisons = []
    for row in progress(cases,"[4/4] 全量复算和掩膜外背景测试"):
        nid = row["nodule_id"]
        img,seg = one(row,extractor,cols)
        values = calculate(extractor,cols,img,seg)
        altered = sitk.GetArrayFromImage(img)
        altered[sitk.GetArrayViewFromImage(seg)==0] = 750.
        changed = sitk.GetImageFromArray(altered)
        changed.CopyInformation(img)
        check = calculate(extractor,cols,changed,seg)
        delta,delta_bg = 0.,0.
        for feature in cols:
            target = float(written[nid][feature])
            delta = max(delta,abs(values[feature]-target))
            delta_bg = max(delta_bg,abs(check[feature]-target))
            require(math.isclose(values[feature],target,abs_tol=1e-10,rel_tol=1e-10)
                    and math.isclose(check[feature],target,abs_tol=1e-10,rel_tol=1e-10),
                    "复算或掩膜外背景改变了特征 "+nid+" "+feature)
        comparisons.append(dict(nodule_id=nid,max_abs_error=delta,max_background_error=delta_bg))
    write_csv(out/"recheck.csv",tuple(comparisons[0]),comparisons)
    return comparisons

def run(out, audit):
    report = out/"audit.json"
    print("[1/4] 核对队列、LIDC 第4步设置、冻结推理顺序及跨切片纹理自检",flush=True)
    extractor,cols = make_extractor()
    cases = inputs(audit,cols)
    audit["synthetic_reference_values"] = verify_known_texture(extractor,cols)
    audit["feature_counts"] = FEATURE_COUNTS
    audit["expected_features_per_nodule"] = len(cols)
    audit["expected_nodules"] = len(cases)
    audit["feature_columns"] = list(cols)
    write_json(report,audit)
    cfg = dict(settings=SETTINGS,feature_columns=list(cols),feature_counts=FEATURE_COUNTS,
               software=audit["software"],image_types=["Original"],mode="external",
               intensity_input="Step17-3 raw HU without clipping, scaling or normalization",
               label_semantics="physician suspicion; primary <=3 vs >=4, strict <=3 vs >=6",
               input_sha256=audit["input_sha256"],script_sha256=audit["script_sha256"])
    write_json(out/"radiomics_config.json",cfg)
    write_csv(out/"feature_order.csv",("position","column"),
              [dict(position=i,column=c) for i,c in enumerate(cols,1)])
    print(f"主分析 {len(cases)} 个，严格子集 {audit['strict_nodules']} 个，"
          f"其中 {audit['flagged']} 个有质控标记（包含在主分析中）。",flush=True)
    ready,qc = write_features(out,cases,extractor,cols)
    print("[3/4] 写出主分析表、严格分析表及来源清单，逐列回读",flush=True)
    strict_cases = [r for r in cases if r["strict_eligible"]=="1"]
    strict_rows = [entry for entry,r in zip(ready,cases) if r["strict_eligible"]=="1"]
    main = out/"external_features.csv"
    strict = out/"strict_features.csv"
    write_csv(main,META+cols,ready)
    write_csv(strict,META+cols,strict_rows)
    manifest_fields = ("patient_id","nodule_id","series_uid","study_uid","primary_label","strict_label",
                       "strict_eligible","qc_flags","volume_path","npz_sha256","image_sha256","mask_sha256")
    write_csv(out/"external_manifest.csv",manifest_fields,
              [{key:r[key] for key in manifest_fields} for r in cases])
    written,mat = verify_features(main,cases,cols)
    subset,_ = verify_features(strict,strict_cases,cols)
    require(all(written[n]==r for n,r in subset.items()),"严格分析和主分析的共享记录不同")
    verify_qc = read_csv(out/"radiomics_qc.csv")[1]
    require(len(verify_qc)==len(cases) and all(r["status"]=="passed" and
            r["valid_features"]=="56" and r["nodule_id"]==v["nodule_id"] and
            r["qc_flags"]==v["qc_flags"] for r,v in zip(verify_qc,cases)),"逐例审核表错误")
    require(len(read_csv(out/"flagged_qc.csv")[1])==audit["flagged"] and
            not read_csv(out/"failed_cases.csv")[1], "质控数量异常")
    stats = []
    for j,key in enumerate(cols):
        v = mat[:,j]
        stats.append(dict(feature=key,minimum=float(v.min()),maximum=float(v.max()),
                       distinct=int(len(np.unique(v))),constant=int(v.min()==v.max()),
                       finite=int(np.isfinite(v).sum())))
    write_csv(out/"feature_qc.csv",tuple(stats[0]),stats)
    audit.update(extracted_nodules=len(ready),failed_nodules=0,strict_rows_verified=len(subset),
            finite_values=int(np.isfinite(mat).sum()),constant_features=[k["feature"] for k in stats if k["constant"]],
            main_label_counts=dict(Counter(r["label"] for r in ready)),
            strict_label_counts=dict(Counter(r["label"] for r in strict_rows)),
            roi_bins_min=min(q["bins_25hu"] for q in qc),roi_bins_max=max(q["bins_25hu"] for q in qc))
    write_json(report,audit)
    checks = verify_repeat(cases,written,cols,out)
    require(len(checks)==len(cases)==len(read_csv(out/"recheck.csv")[1]),"复算数量不符")
    for name,val in audit["input_sha256"].items():
        require(file_hash(Path(name))==val,"运行期间输入变化 "+name)
    require(file_hash(Path(__file__))==audit["script_sha256"],"运行期间本脚本有变更")
    require(len(read_csv(out/"external_manifest.csv")[1])==len(cases) and
            read_json(out/"radiomics_config.json")==cfg,"回读配置异常")
    audit.update(status="passed",csv_nodules_verified=len(written),
            reextraction_checked_nodules=len(checks),background_perturbation_checked_nodules=len(checks),
            reextraction_max_absolute_difference=max(v["max_abs_error"] for v in checks),
            background_max_absolute_difference=max(v["max_background_error"] for v in checks),
            elapsed_seconds=monotonic()-BEGIN,output_sha256={f.name:file_hash(f) for f in out.iterdir()
            if f.is_file() and f!=report})
    write_json(report,audit)
    require(read_json(report)==audit, "回读审核记录不符")
    print(json.dumps({key:audit[key] for key in ("status","patients","extracted_nodules","failed_nodules",
        "expected_features_per_nodule","finite_values","main_label_counts","strict_nodules","strict_label_counts",
        "flagged","constant_features","reextraction_checked_nodules","reextraction_max_absolute_difference",
        "background_max_absolute_difference")},ensure_ascii=False,indent=2))
    print("特征表通过数值审核，累计耗时",duration(monotonic()-BEGIN),"输出目录",out,flush=True)


def main():
    out = OUT_ROOT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True,exist_ok=False)
    print("Step17-4 | 预计 2～12 分钟（含全量复算），具体依磁盘、CPU 而定。")
    print("输出目录",out,"解释器",sys.executable,flush=True)
    report = out/"audit.json"
    audit = dict(status="running",experiment="Step17-4",mode="external_full",input_sha256={},
                 script_sha256=file_hash(Path(__file__)),clinical_review="separate",
                 fitted_on_external=False,reader_scores_used_as_features=False)
    write_json(report,audit)
    try:
        run(out,audit)
    except BaseException as exc:
        audit.update(status="failed",error=str(exc),traceback=traceback.format_exc(),elapsed_seconds=monotonic()-BEGIN)
        if (out/"failed_cases.csv").exists():
            audit["failed_nodules"]=len(read_csv(out/"failed_cases.csv")[1])
        write_json(report,audit)
        print("本次未通过审核。详见",report,flush=True)
        raise


if __name__=="__main__":
    BEGIN = monotonic()
    main()
