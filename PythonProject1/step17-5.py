"""Step17-5 | NLST501 预测前质控、人工复核、外部验证名单锁定。Python 3.9+
直接在 Step17-3 的 torch 环境运行。需要 numpy 和 tkinter (Windows 标准库)。
仅 H 盘写入。输入是 Step17-4 通过的全量表及其上游审核文件，第21步包和参考库。
第一次运行生成盲法阅片窗口。逐例保存。可退出后续跑。所有标记都要有明确决定。
仅在复核人点击“确认并锁定”后生成正式分析清单。锁定后同版本只读复验。
不训练，不写检索库，不输出概率，不根据外部表现调策略。人工审核独立于程序文件审核。
"""
import os
import sys
import csv
import time
import json
import hashlib
import traceback
import io
import re
import platform
from pathlib import Path
from collections import Counter
from datetime import datetime
import numpy as np

ROOT = Path(r"H:\NLST501_audit")
SOURCE = ROOT/"step17_4"/"full"
RUN17_4 = None   # 如果多个通过的版本并存，填入完整时间戳目录
OUTPUT = ROOT/"step17_5"
START = time.monotonic()
ARMS = ["ct_only","two_uniform","two_attention","gate_attention"]
COMPARE = dict(primary="two_uniform",candidate="gate_attention",primary_metric="Brier",
               sign="Brier(two_uniform) minus Brier(gate_attention), positive favors candidate",
               secondary="paired AUC, accuracy, macro-F1, corrected, harmed, net vs ct_only",
               group="conflict if at least 3 of 5 folds disagree between fold CT and top-5 majority",
               rule="flip thresholded ensemble CT decision iff conflict, otherwise keep CT",
               rule_type="binary diagnostic control only; no fabricated AUC/Brier for flipped decisions",
               probability_threshold=0.5,positive_if=">=0.5",top_k=5,
               ensemble="fuse within fold then arithmetic mean across folds",
               retrieval="Step21 training-only banks, one neighbor per patient, fair stable tie order",
               uncertainty="2000 paired patient cluster bootstrap replicates, seed 42, nodule-weighted",
               primary_label="median <=3 versus >=4",strict_label="median <=3 versus >=6",
               marker="Reader suspicion; no pathology assumption",model_arms=ARMS,
               qc="Require a decision on every flagged case. Exclude only documented technical problems.")
PREFIX = ["split","patient_id","nodule_id","study_uid","series_uid","label","qc_flags","volume_path"]
KEYS = ["patient_id","nodule_id","study_uid","series_uid","volume_path"]
DETAIL = ["patient_id","nodule_id","qc_flags","review_required","decision","reason","notes","updated_at"]
REASONS = {"alignment":"轮廓明显错位","cropped":"目标被裁断","wrong_target":"标注与对象不符",
           "artifact":"影像伪影遮挡目标","other":"其他明确技术问题"}


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def show(msg):
    print(msg,flush=True)


def now():
    return datetime.now().isoformat(timespec="seconds")


def digest(buf):
    return hashlib.sha256(buf).hexdigest()


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda:stream.read(2**20),b""):
            h.update(chunk)
    return h.hexdigest()


def fingerprint(obj):
    return digest(json.dumps(obj,sort_keys=True,ensure_ascii=False,allow_nan=False).encode("utf-8"))


def obj(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def put(path, data):
    tmp = path.with_suffix(".writing")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def read(path):
    with Path(path).open("r",encoding="utf-8-sig",newline="") as stream:
        r = csv.DictReader(stream)
        cols = r.fieldnames
        data = list(r)
    require(cols and len(cols)==len(set(cols)) and all(None not in row and None not in row.values()
            for row in data), "CSV 格式错误 "+str(path))
    return cols,data


def save(path, data, cols=None):
    if cols is None:
        cols = list(data[0])
    tmp = path.with_suffix(".writing")
    with tmp.open("w",encoding="utf-8-sig",newline="") as stream:
        w = csv.DictWriter(stream,fieldnames=cols)
        w.writeheader()
        w.writerows({k:r[k] for k in cols} for r in data)
    tmp.replace(path)
    require(read(path)[1]==[{k:str(r[k]) for k in cols} for r in data],"CSV 回读不一致 "+path.name)


def checked(path, expected=None):
    path = Path(path)
    require(path.is_file(),"文件缺失 "+str(path))
    h = sha(path)
    require(expected is None or h==expected, "历史指纹不一致 "+str(path))
    return h


def select_run():
    paths = [Path(RUN17_4)/"audit.json"] if RUN17_4 else sorted(SOURCE.glob("*/audit.json"))
    good = [f.parent for f in paths if obj(f).get("status")=="passed"]
    require(len(good)==1, "请将 RUN17_4 设为唯一审核通过的时间戳目录："+str(good))
    return good[0].resolve()


def verify_files(root, report):
    for name,value in report["output_sha256"].items():
        file = (root/name).resolve()
        require(file.is_relative_to(root.resolve()), "输出路径越界")
        checked(file,value)


def identity(r):
    return tuple(r[k] for k in KEYS)


def profile(rows):
    counts = Counter(r["label"] for r in rows)
    return dict(patients=len({r["patient_id"] for r in rows}),nodules=len(rows),
                low=counts["0"],high=counts["1"])


def inputs(src):
    audit = obj(src/"audit.json")
    require(audit["status"]=="passed" and audit["experiment"]=="Step17-4" and
            audit["failed_nodules"]==0 and audit["reextraction_checked_nodules"]==765
            and audit["background_perturbation_checked_nodules"]==765
            and audit["fitted_on_external"] is False and audit["reader_scores_used_as_features"] is False,
            "17-4 未完成或曾在外部病例拟合")
    prev, frozen = Path(audit["source17_3"]),Path(audit["source21"])
    verify_files(src,audit)
    for name,expected in audit["input_sha256"].items():
        checked(name,expected)
    step3 = obj(prev/"audit.json")
    require(step3["status"]=="passed" and step3["files_checked"]==765 and step3["pilot_identical"]==20,
            "17-3 记录不匹配")
    verify_files(prev,step3)
    manifest = obj(frozen/"manifest.json")
    columns = manifest["texture_columns"]
    cfg = obj(src/"radiomics_config.json")
    require(len(columns)==len(set(columns))==56 and columns==audit["feature_columns"]==cfg["feature_columns"]
            ==[k["column"] for k in read(frozen/"feature_order.csv")[1]], "纹理列顺序不符")
    head,main = read(src/"external_features.csv")
    sh,strict = read(src/"strict_features.csv")
    require(head==sh==PREFIX+columns, "特征表结构变化")
    full = read(prev/"full_inventory.csv")[1]
    require(profile(main)==dict(patients=382,nodules=765,low=471,high=294)
            and profile(strict)==dict(patients=322,nodules=571,low=471,high=100), "外部队列不一致")
    require(len(full)==len(main)==len({r["nodule_id"] for r in main}) and
            len({r["npz_sha256"] for r in full})==len(full),"候选缺失或重复")
    require([r for r,g in zip(main,full) if g["strict_eligible"]=="1"]==strict,
            "严格表与主表子集不一致")
    manifest_rows = read(src/"external_manifest.csv")[1]
    require(len(manifest_rows)==len(full),"来源清单数错误")
    for row,g,n in zip(main,full,manifest_rows):
        require(row["split"]=="external" and all(row[k]==n[k] for k in KEYS) and
                all(value==g[k] for k,value in n.items() if k!="study_uid") and
                row["label"]==g["primary_label"] and row["qc_flags"]==g["qc_flags"],"标签或身份错位")
        require(g["eligible"]=="1" and g["review_reason"]=="" and g["gap_interpolation_risk"]=="0"
                and g["gap_in_voi"]=="0" and float(g["padding_fraction"])==0,"影像几何审核不符")
    require(sum(bool(r["qc_flags"]) for r in full)==audit["flagged"]==107, "质控记录有变化")
    matrix = np.array([[float(r[k]) for k in columns] for r in main],float)
    require(matrix.shape==(765,56) and np.isfinite(matrix).all(), "纹理异常")
    return prev,frozen,full,main,strict,columns,matrix


def finite(arr, size, name):
    v=np.asarray(arr,dtype=float)
    require(v.shape==(size,) and np.isfinite(v).all(), "参数异常 "+name)
    return v


def frozen_checks(root, cols, records, images, x):
    hist = obj(root/"audit.json")
    require(hist["status"]=="passed" and hist["experiment"]=="Step15-21" and
            hist["ready_for_new_patients"] and hist["scope"]=="train_only_preparation" and
            hist["patient_overlap"]==hist["classification_mismatches"]==0 and
            hist["replayed_models"]==20 and hist["calibration_nodules"]==589,"训练推理包不符")
    verify_files(root,hist)
    mf = obj(root/"manifest.json")
    require(sha(root/"manifest.json")==hist["manifest_sha256"] and mf["threshold"]==.5
            and mf["top_k"]==5 and mf["proposed_outputs"]==ARMS and mf["shape_zyx"]==[64]*3
            and mf["texture_columns"]==cols and len(mf["folds"])==5 and
            [e["fold"] for e in mf["folds"]]==list(range(1,6)), "推理设置异常")
    script = [k for k in hist["output_sha256"] if k.endswith(".py") and
              hist["output_sha256"][k]==hist["script_sha256"]]
    require(len(script)==1 and mf["script_sha256"]==hist["script_sha256"],"冻结引擎错误")
    _,roster = read(root/"training_roster.csv")
    train = [Path(k) for k in hist["input_sha256"] if Path(k).name=="train.csv"]
    require(len(train)==1,"找不到历史训练清单")
    checked(train[0],hist["input_sha256"][str(train[0])])
    training = read(train[0])[1]
    known = {g["nodule_id"]:g for g in training}
    require(len(known)==len(training)==len(roster)==589 and set(known)=={r["nodule_id"] for r in roster}
            and len({r["patient_id"] for r in roster})==370,"训练库人数或结节数有误")
    assignment={}
    for r in roster:
        t=known[r["nodule_id"]]
        fold=int(r["heldout_fold"])
        require(t["split"]=="train" and fold in range(1,6) and
                assignment.setdefault(r["patient_id"],fold)==fold and
                all(t[k]==r[k] for k in ("patient_id","study_uid","series_uid","image_sha256")),
                "训练库存在身份冲突")
    # 跨机构 ID 不能证明患者绝对独立。这里能核查的是可见编号、UID 和数组摘要。
    for k in ("patient_id","study_uid","series_uid","nodule_id","image_sha256"):
        block = {r[k].strip().upper() for r in training}
        external = {r[k].strip().upper() for r in (images if k=="image_sha256" else records)}
        require("" not in external and not external.intersection(block),"训练与外部存在共享键 "+k)
    assets = {}
    reports = []
    for item in mf["folds"]:
        fold = item["fold"]
        def resource(key):
            f=(root/item[key]).resolve()
            require(f.is_relative_to(root.resolve()),"包内资源越界")
            checked(f,item[key+"_sha256"])
            return obj(f)
        data = resource("resources")
        gate = resource("fusion")
        keep = [r for r in roster if int(r["heldout_fold"])!=fold]
        prep=data["preprocessing"]
        require(data["fold"]==gate["fold"]==fold and prep["input_feature_columns"]==cols
                and len(keep)==data["bank_n"]==prep["fit_nodules"]
                and set(data["models"])==set(mf["modes"]) and len(data["models"])==4
                and gate["features"]==mf["feature_columns"] and set(gate["branches"])==set(mf["branches"]),
                "单折资源错误")
        ix=np.asarray(prep["kept_indices"])
        require(ix.ndim==1 and ix.dtype.kind in "iu" and len(set(ix))==len(ix)>0 and
                ix.min()>=0 and ix.max()<56,"特征选择索引异常")
        mean=finite(prep["mean"],len(ix),"mean")
        scale=finite(prep["scale"],len(ix),"scale")
        require((scale>0).all(),"标准化除数异常")
        normalized=((x[:,ix]-mean)/scale).astype(np.float32)
        require(np.isfinite(normalized).all() and (np.linalg.norm(normalized,axis=1)>0).all(),
                "外部纹理无法使用既有变换")
        finite(gate["mean"],4,"gate mean")
        require((finite(gate["sd"],4,"gate sd")>0).all(),"门控参数错误")
        for br in gate["branches"].values():
            finite(br["gate_coef"],5,"gate coefficients")
            require(all(0<=br["two"][key]<=1 for key in ("agree","conflict")),"融合权重越界")
        for spec in (data["bank"],*data["models"].values()):
            path=(root/spec["file"]).resolve()
            require(str(path) not in assets,"模型或参考库重复")
            assets[str(path)]=checked(path,spec["sha256"])
        with np.load(root/data["bank"]["file"],allow_pickle=False) as b:
            ids=b["nodule_id"].astype(str).tolist()
            people=b["patient_id"].astype(str).tolist()
            require(ids==[r["nodule_id"] for r in keep] and people==[r["patient_id"] for r in keep]
                    and len(set(people))==data["bank_patients"]>=5
                    and np.array_equal(b["label"],[int(known[n]["label"]) for n in ids]),
                    "近邻库成员或标签错误")
            for key,dim in [("ct_embedding",512),("retrieval_key",len(ix))]:
                require(b[key].shape==(len(keep),dim) and np.isfinite(b[key]).all(),"参考库异常 "+key)
        reports.append(dict(fold=fold,bank_nodules=len(keep),bank_patients=len(set(people)),
                    checkpoints=len(data["models"]),features=len(ix),status="passed"))
        show(f"  第 {fold}/5 折：参考库、权重和标准化参数核对通过。")
    require(len(assets)==25,"需20个模型和5个库")
    return dict(assets_sha256=assets,folds=reports,manifest_sha256=hist["manifest_sha256"],
                engine=str(root/script[0]),threshold=.5,top_k=5,arms=ARMS,
                training_csv=str(train[0]),training_sha256=hist["input_sha256"][str(train[0])],
                hu_window=mf["hu_window"],ct_normalization=mf["ct_normalization"])

def validate_voi(row, case):
    path = Path(case["volume_path"])
    raw = path.read_bytes()
    require(digest(raw)==case["npz_sha256"],"NPZ 哈希异常 "+case["nodule_id"])
    with np.load(io.BytesIO(raw),allow_pickle=False) as b:
        x,y=b["image_hu"],b["mask"]
        for k in ("patient_id","nodule_id","series_uid","study_uid"):
            require(str(b[k].item())==row[k],"NPZ 身份异常 "+k)
        require(int(b["label"].item())==int(row["label"]) and
                int(b["strict_label"].item())==int(case["strict_label"] or "-1"),"NPZ 标签不符")
        require(x.shape==y.shape==(64,64,64) and x.dtype==np.float32 and y.dtype==np.uint8
                and np.isfinite(x).all() and set(np.unique(y))=={0,1},"图像或掩膜异常")
        require(digest(x.tobytes())==case["image_sha256"] and digest(y.tobytes())==case["mask_sha256"]
                and int(y.sum())==int(case["resampled_mask_voxels"]), "体素哈希或体积异常")
        require(str(b["array_order"].item())=="zyx" and np.array_equal(b["spacing_xyz_mm"],np.ones(3))
                and np.allclose(b["direction_lps"].T@b["direction_lps"],np.eye(3),atol=.0002),
                "体素顺序、方向或间距错误")
        center=b["origin_lps_mm"]+b["direction_lps"]@np.full(3,31.5)
        require(np.allclose(center,[float(case["center_lps_"+k+"_mm"]) for k in "xyz"],rtol=0,atol=.0001),
                "裁剪中心变化")
        z,y1,x1=np.nonzero(y)
        require(all(v.min()>0 and v.max()<63 for v in (z,y1,x1)),"掩膜触边")
    return x,y


def preflight(src):
    start=time.monotonic()
    show("[1/3] 复查 Step17-3 和 17-4 的队列、身份、纹理及文件摘要")
    prev, frozen,full,main,strict,cols,x=inputs(src)
    show("[2/3] 复查冻结包的五折资源和患者隔离，不加载模型进行预测")
    packet=frozen_checks(frozen,cols,main,full,x)
    show("[3/3] 回读 765 份 NPZ，复查影像、共识掩膜和中心")
    tic=time.monotonic()
    for i,(r,g) in enumerate(zip(main,full),1):
        validate_voi(r,g)
        if i%100==0 or i==len(full) or i==1:
            el=time.monotonic()-tic
            show(f"  {i}/{len(full)} ({i/len(full):.1%})，本阶段约剩 {el*(len(full)-i)/i:.1f} 秒")
    stamp=dict(step17_4=str(src),step17_3=str(prev),step21=str(frozen),
        audit_digests={str(dr/"audit.json"):sha(dr/"audit.json") for dr in [prev,src,frozen]},
        feature_columns=cols,model_bundle=packet,protocol=COMPARE,
        script_sha256=sha(Path(__file__)),all_input_cases=len(main),
        qc_required=sum(bool(r["qc_flags"]) for r in full),
        verification="fixed transformations checked; checkpoint files hashed; no predictions or refitting")
    show(f"自动检查通过，耗时 {time.monotonic()-start:.1f} 秒。应人工复核 {stamp['qc_required']} 个。")
    return stamp,full,main,strict


def check_decision(record):
    require(set(record)=={"decision","reason","notes","updated_at"},"复核记录字段不完整")
    require(all(isinstance(x,str) for x in record.values()) and record["updated_at"],"复核字段错误")
    dec = record["decision"]
    require(dec in ("keep","exclude","hold"),"未知决定")
    require((dec=="exclude" and record["reason"] in REASONS and record["notes"].strip())
            or (dec!="exclude" and not record["reason"]),"排除需明确技术原因和说明")
    require(len(record["notes"])<=500 and "\0" not in record["notes"],"备注最多500字")


def decisions(work,key,full):
    path=work/"progress.json"
    if not path.exists():
        return {}
    prior=obj(path)
    require(prior["version"]==key,"复核进度来源变更")
    lookup={g["nodule_id"] for g in full}
    for nid,record in prior["records"].items():
        require(nid in lookup,"进度中存在未知结节")
        check_decision(record)
    return prior["records"]


def pending(full,review):
    return [g["nodule_id"] for g in full
            if (g["qc_flags"] and g["nodule_id"] not in review) or
            review.get(g["nodule_id"],{}).get("decision")=="hold"]


def review_rows(full,review):
    table=[]
    for g in full:
        rec=review.get(g["nodule_id"],{})
        table.append(dict(patient_id=g["patient_id"],nodule_id=g["nodule_id"],qc_flags=g["qc_flags"],
             review_required=str(int(bool(g["qc_flags"]))),
             decision=rec.get("decision","pending" if g["qc_flags"] else "auto_keep"),
             reason=rec.get("reason",""), notes=rec.get("notes",""),updated_at=rec.get("updated_at","")))
    return table


def show_review(work,key,full,main):
    import tkinter as tk
    from tkinter import ttk,messagebox
    review=decisions(work,key,full)
    require(len(review)<=len(full),"人工进度异常")
    images={g["nodule_id"]:g for g in full}
    queries={g["nodule_id"]:g for g in main}
    # 排序只按质控和ID，不看评分/类别/预测。
    def priority(g):
        f=g["qc_flags"]
        for i,k in enumerate(("hu_in_mask","separate_components","small_mask","gap_","short_axis","high_hu","low_hu")):
            if k in f:
                return i
        return 7 if f else 8
    ordered=[g["nodule_id"] for g in sorted(full,key=lambda g:(priority(g),g["nodule_id"]))]
    mandatory=[nid for nid in ordered if images[nid]["qc_flags"]]
    state=dict(index=0,active=mandatory,confirmed=False,case=None,idx=[32]*3,mask=True,zoom=1)
    root=tk.Tk()
    root.title("Step17-5  |  影像复核（评分和预测隐藏）")
    root.geometry(f"{min(1200,root.winfo_screenwidth()-40)}x{min(820,root.winfo_screenheight()-90)}")
    root.minsize(760,560)
    top=ttk.Frame(root,padding=6)
    top.pack(fill="x")
    title=tk.StringVar()
    detail=tk.StringVar()
    note=tk.StringVar()
    reason=tk.StringVar()
    choice=tk.StringVar()
    current=tk.StringVar()
    all_cases=tk.BooleanVar(value=False)
    window=tk.StringVar(value="肺窗")
    pos=tk.StringVar()
    ttk.Label(top,textvariable=title,font=("Microsoft YaHei",12,"bold")).pack(anchor="w")
    ttk.Label(top,textvariable=detail,wraplength=950).pack(anchor="w")
    footer=ttk.Frame(root,padding=6)
    footer.pack(side="bottom",fill="x")
    toolbar=ttk.Frame(root,padding=3)
    toolbar.pack(fill="x")
    canvas=tk.Canvas(root,bg="#10171b",highlightthickness=0)
    canvas.pack(fill="both",expand=True)
    windows={"肺窗":(-1000,400),"纵隔窗":(-160,240),"宽窗":(-1300,1800)}

    def present():
        return state["active"][state["index"]]

    def render(*args):
        if state["case"] is None:
            return
        x,y=state["case"]
        w,h=canvas.winfo_width(),canvas.winfo_height()
        if w<100 or h<100:
            return
        canvas.delete("all")
        state["photos"]=[]
        lo,hi=windows[window.get()]
        size=max(1,min(w//3-6,h-40)//64)
        for ax,view in enumerate(("Axial","Coronal","Sagittal")):
            i=state["idx"][ax]
            ct=np.take(x,i,axis=ax)
            roi=np.take(y,i,axis=ax).astype(bool)
            if ax:
                ct=ct[::-1]
                roi=roi[::-1]
            gray=np.clip((ct-lo)*(255./(hi-lo)),0,255).astype(np.uint8)
            rgb=np.repeat(gray[:,:,None],3,axis=2)
            if state["mask"]:
                interior=roi.copy()
                for axis in (0,1):
                    for step in (1,-1):
                        interior &= np.roll(roi,step,axis=axis)
                rgb[roi & ~interior]=[0,255,140]
            if state["zoom"]==2:
                rgb=rgb[16:48,16:48]
            rgb=rgb.repeat(size*state["zoom"],axis=0).repeat(size*state["zoom"],axis=1)
            raw=("P6\n%d %d\n255\n"%rgb.shape[:2]).encode("ascii")+rgb.tobytes()
            im=tk.PhotoImage(master=root,data=raw,format="PPM")
            state["photos"].append(im)
            mid=(ax+.5)*w/3
            canvas.create_image(mid,h/2+12,image=im)
            canvas.create_text(mid,16,text=f"{view}  {i+1}/64   ROI: {roi.sum()} px",fill="#e1fff3")
        current.set("   ".join(f"{name}={idx+1}" for name,idx in zip("ZYX",state["idx"]))+
                    ("   轮廓开" if state["mask"] else "   轮廓关")+
                    ("   中心放大 ×2" if state["zoom"]==2 else "   完整视野"))

    def peak():
        if state["case"] is None:
            return
        mask=state["case"][1]
        state["idx"]=[int(mask.sum(axis=tuple(j for j in range(3) if j!=i)).argmax()) for i in range(3)]
        render()

    def move(event):
        axis=min(2,max(0,int(event.x*3/max(1,canvas.winfo_width()))))
        state["idx"][axis]=max(0,min(63,state["idx"][axis]+(1 if event.delta>0 else -1)))
        render()

    def toggle(k):
        state[k]=not state[k] if k=="mask" else 3-state[k]
        render()

    def open_case(index):
        state["index"]=max(0,min(len(state["active"])-1,index))
        nid=present()
        rec=review.get(nid,{})
        g=images[nid]
        state["case"]=validate_voi(queries[nid],g)
        state.update(mask=True,zoom=1)
        window.set("肺窗")
        note.set(rec.get("notes",""))
        choice.set(rec.get("decision",""))
        reason.set(rec.get("reason",""))
        left=len(pending(full,review))
        title.set(f"当前 {state['index']+1}/{len(state['active'])}    必查与暂缓合计剩余 {left}    "
                  +("已保存 "+rec["decision"] if rec else "尚未人工决定"))
        detail.set(f"{nid}    {g['qc_flags'] or '无自动标记'}    掩膜 {g['resampled_mask_voxels']} 体素"
                   f"    分离体素 {g['isolated_voxels']}    掩膜内低/高 HU "
                   f"{g['low_hu_in_mask']}/{g['high_hu_in_mask']}    "
                   f"中心范围外缺层数 {g['corrected_series_missing_slices']}")
        pos.set(str(state["index"]+1))
        peak()

    def unresolved():
        missing=set(pending(full,review))
        for i,nid in enumerate(state["active"]):
            if nid in missing:
                open_case(i)
                return
        messagebox.showinfo("进度","当前列表已复核完。可切换全部队列，或点击确认并锁定。")

    def commit():
        dec=choice.get()
        code=reason.get() if dec=="exclude" else ""
        if dec not in ("keep","exclude","hold"):
            messagebox.showwarning("未选决定","请先选择保留、排除或暂缓。")
            return False
        if dec=="exclude" and (code not in REASONS or not note.get().strip()):
            messagebox.showwarning("排除原因","请选择技术原因，并填写具体说明。")
            return False
        record=dict(decision=dec,reason=code,notes=note.get().strip(),updated_at=now())
        check_decision(record)
        new=dict(review)
        new[present()]=record
        put(work/"progress.json",dict(version=key,records=new))
        review.update(new)
        return True

    def advance():
        if commit():
            if state["index"]+1<len(state["active"]):
                open_case(state["index"]+1)
            else:
                open_case(state["index"])
                unresolved()

    def switch():
        state["active"]=ordered if all_cases.get() else mandatory
        open_case(0)

    def finish():
        if pending(full,review):
            messagebox.showwarning("仍待复核","仍有未完成或暂缓的结节，请先保存本例再点“下个待复核”。")
            return
        num=sum(x["decision"]=="exclude" for x in review.values())
        if messagebox.askyesno("锁定验证队列",f"按已保存记录锁定。共复核 {len(review)} 例，排除 {num} 例。"
                "\n确认已检查轮廓和裁剪，且未按评分或预测挑选病例？\n锁定后同版脚本只做完整性复验。"):
            state["confirmed"]=True
            root.destroy()

    def fail_gui(kind,exc,tb):
        traceback.print_exception(kind,exc,tb)
        messagebox.showerror("操作错误",str(exc))

    root.report_callback_exception=fail_gui
    ttk.Checkbutton(toolbar,text="查看全部 765 例",variable=all_cases,command=switch).pack(side="left")
    ttk.Button(toolbar,text="显示/隐藏轮廓",command=lambda:toggle("mask")).pack(side="left")
    ttk.Button(toolbar,text="中心放大/还原",command=lambda:toggle("zoom")).pack(side="left")
    ttk.Button(toolbar,text="回到最大截面",command=peak).pack(side="left")
    picker=ttk.Combobox(toolbar,textvariable=window,values=list(windows),width=8,state="readonly")
    picker.pack(side="left")
    picker.bind("<<ComboboxSelected>>",render)
    ttk.Label(toolbar,textvariable=current).pack(side="left",padx=5)
    canvas.bind("<Configure>",render)
    canvas.bind("<MouseWheel>",move)
    ttk.Label(footer,text="鼠标放在任一视图上滚轮逐层查看。先核对完整视野，再看绿色轮廓。仅保存按钮写入当前选择。").pack(anchor="w")
    ttk.Label(footer,text="小掩膜、分离区域或极端 HU 单独出现时可以保留。排除须有具体影像或分割问题，难判断可暂缓。").pack(anchor="w")
    bar=ttk.Frame(footer)
    bar.pack(fill="x",pady=4)
    for k,name in [("keep","保留（对齐且完整）"),("exclude","排除"),("hold","暂缓")]:
        ttk.Radiobutton(bar,text=name,value=k,variable=choice).pack(side="left",padx=4)
    ttk.Label(bar,text="排除理由").pack(side="left")
    why=ttk.Combobox(bar,state="readonly",values=[k+" "+v for k,v in REASONS.items()],width=28)
    why.pack(side="left")
    why.bind("<<ComboboxSelected>>",lambda e:reason.set(why.get().split()[0]))
    reason.trace_add("write",lambda *args:why.set(reason.get()+" "+REASONS[reason.get()] if reason.get() in REASONS else ""))
    ttk.Label(bar,text="备注").pack(side="left")
    ttk.Entry(bar,textvariable=note).pack(side="left",fill="x",expand=True)
    nav=ttk.Frame(footer)
    nav.pack(fill="x")
    ttk.Entry(nav,textvariable=pos,width=5).pack(side="left")
    for title0,cmd in [("跳转",lambda:open_case(int(pos.get())-1)),("上一例",lambda:open_case(state["index"]-1)),
                       ("下一例",lambda:open_case(state["index"]+1)),("保存并下一例",advance),
                       ("下个待复核",unresolved),("确认并锁定",finish),("退出",root.destroy)]:
        ttk.Button(nav,text=title0,command=cmd).pack(side="left",padx=2)
    root.update_idletasks()
    left=pending(full,review)
    if any(n not in mandatory for n in left):
        all_cases.set(True)
        state["active"]=ordered
    remaining=set(left)
    open_case(next((i for i,nid in enumerate(state["active"]) if nid in remaining),0))
    root.mainloop()
    return state["confirmed"]

def lock_cohort(work,stamp,full,main,strict,key,review,temporary):
    require(not pending(full,review),"有未复核或暂缓的病例")
    for record in review.values():
        check_decision(record)
    table=review_rows(full,review)
    decisions_by_id={d["nodule_id"]:d["decision"] for d in table}
    omitted={n for n,decision in decisions_by_id.items() if decision=="exclude"}
    require(all(v in ("keep","auto_keep","exclude") for v in decisions_by_id.values()),"仍有未决病例")
    primary=[r for r in main if r["nodule_id"] not in omitted]
    sensitivity=[r for r in strict if r["nodule_id"] not in omitted]
    require(len(primary)+len(omitted)==len(main) and all(set(r["label"] for r in arm)=={"0","1"}
            for arm in [primary,sensitivity]), "正式队列为空或类别缺失，停止并记录该情况")
    final=work/"locked"
    require(not final.exists(),"已有锁定名单")
    temporary.mkdir(exist_ok=False)
    save(temporary/"decisions.csv",table,DETAIL)
    save(temporary/"excluded.csv",[item for item in table if item["decision"]=="exclude"],DETAIL)
    keepers={r["nodule_id"] for r in primary}
    require({item["nodule_id"] for item in table if item["decision"]!="exclude"}==keepers,
            "复核与纳入名单不一致")
    # 统计真实标签与无标签的影像、纹理分开。原 NPZ 文件包含旧标签，推理时只允许读影像与几何字段。
    query_cols = ["patient_id","nodule_id","study_uid","series_uid","volume_path",
                  "npz_sha256","image_sha256","mask_sha256","volume_mm3","qc_flags"]
    feature_cols = ["nodule_id"]+stamp["feature_columns"]
    saved_queries=[]
    for row,g in zip(main,full):
        if row["nodule_id"] in keepers:
            info={k:g[k] if k in g else row[k] for k in query_cols if k!="volume_mm3"}
            # Step21门控使用重采样后1 mm³共识掩膜的体素数。
            info["volume_mm3"]=str(int(g["resampled_mask_voxels"]))
            require(int(info["volume_mm3"])>0,"重采样体积异常")
            saved_queries.append(info)
    save(temporary/"queries.csv",saved_queries,query_cols)
    save(temporary/"texture_56.csv",primary,feature_cols)
    for name,data in [("primary",primary),("strict",sensitivity)]:
        save(temporary/(name+"_labels.csv"),data,["patient_id","nodule_id","label"])
        save(temporary/(name+"_features.csv"),data)
    a=read(temporary/"primary_features.csv")[1]
    b=read(temporary/"strict_features.csv")[1]
    require(a==primary and b==sensitivity and set(r["nodule_id"] for r in b)<=keepers,
            "正式主表和严格表不符")
    require([r["nodule_id"] for r in read(temporary/"queries.csv")[1]]==
            [r["nodule_id"] for r in read(temporary/"texture_56.csv")[1]]==
            [r["nodule_id"] for r in primary],"查询顺序异常")
    counts=dict(original_primary=profile(main),original_strict=profile(strict),
            primary=profile(primary),strict=profile(sensitivity),required=stamp["qc_required"],
            reviewed=len(review),excluded=len(omitted),kept_auto=sum(v=="auto_keep" for v in decisions_by_id.values()),
            excluded_by_reason=dict(Counter(rec["reason"] for rec in review.values() if rec["decision"]=="exclude")),
            excluded_patients_entirely=len({r["patient_id"] for r in main}-{r["patient_id"] for r in primary}))
    put(temporary/"protocol.json",COMPARE)
    put(temporary/"summary.json",counts)
    put(temporary/"preflight.json",stamp)
    report = dict(experiment="Step17-5",status="passed",locked_at=now(),source_digest=key,
                  stage="locked_before_predictions",source17_4=stamp["step17_4"],source21=stamp["step21"],
                  decisions_sha256=sha(work/"progress.json"),
                  output_sha256={f.name:sha(f) for f in temporary.iterdir() if f.is_file()},
                  primary=counts["primary"],strict=counts["strict"],excluded=counts["excluded"],
                  required=counts["required"],reviewed=counts["reviewed"],pending=0,
                  manual_review="human_confirmed_flagged_cases",ordinary_review="optional",
                  fitted_on_external=False,external_inference_performed=False)
    put(temporary/"audit.json",report)
    verify_files(temporary,report)
    temporary.rename(final)
    show(json.dumps(counts,ensure_ascii=False,indent=2))
    show("确认完成，Step17-6 读取 "+str(final/"audit.json"))


def execute(src,work):
    stamp,full,main,strict=preflight(src)
    key=fingerprint(stamp)
    guard=work/"preflight.json"
    if guard.exists():
        require(obj(guard)==stamp,"输入、脚本或模型版本已改变，请使用原版本或另设独立 OUTPUT。")
    else:
        require(not (work/"progress.json").exists() and not (work/"locked").exists(),"旧目录缺失审核依据")
        put(guard,stamp)
    final=work/"locked"
    if final.exists():
        report=obj(final/"audit.json")
        require(report["status"]=="passed" and report["source_digest"]==key
                and sha(work/"progress.json")==report["decisions_sha256"],"锁定信息或复核记录变动")
        verify_files(final,report)
        show("当前名单已锁定，回读复核通过。"+str(final))
        show(json.dumps(obj(final/"summary.json"),ensure_ascii=False,indent=2))
        return
    review=decisions(work,key,full)
    blind=[dict(nodule_id=g["nodule_id"],qc_flags=g["qc_flags"],volume_path=g["volume_path"],
             qc_image_path=g["qc_image_path"]) for g in full if g["qc_flags"]]
    if not (work/"review_queue.csv").exists():
        save(work/"review_queue.csv",blind)
    show("复核记录自动保存到 "+str(work/"progress.json"))
    show("已记录 "+str(len(review))+" 个，待完成 "+str(len(pending(full,review)))+" 个。")
    if not show_review(work,key,full,main):
        show("已退出，已保存进度可继续。没有生成正式名单。")
        return
    show("锁定前重新验证输入和冻结资源，请稍等。")
    fresh,full,main,strict=preflight(src)
    require(fingerprint(fresh)==key and obj(guard)==fresh, "人工复核期间数据有变化")
    review=decisions(work,key,full)
    temporary=work/("staging_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    lock_cohort(work,fresh,full,main,strict,key,review,temporary)


def main():
    src=select_run()
    work=OUTPUT/src.name
    work.mkdir(parents=True,exist_ok=True)
    show("Step17-5 | 自动检查预计 10 秒～3 分钟，人工复核时间另计。")
    show("输入："+str(src)+"\n输出："+str(work))
    with (work/"session.lock").open("a+b") as lock:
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
            raise SystemExit("目录锁定失败，请检查是否已经运行 Step17-5："+str(exc))
        try:
            execute(src,work)
        except Exception as exc:
            file=work/("error_"+datetime.now().strftime("%Y%m%d_%H%M%S_%f")+".json")
            put(file,dict(status="failed",message=str(exc),traceback=traceback.format_exc(),time=now()))
            show("审核未通过。详情 "+str(file))
            raise


if __name__=="__main__":
    main()
