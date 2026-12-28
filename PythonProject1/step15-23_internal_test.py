"""Step15-23 | 固定方案的内部测试集评估。此前测试集已用于旧模型比较，按开发过程中已查看过的内部测试报告。
PyCharm 用 Step15-21/22 的同一个 torch 环境，直接运行这一个文件。
只在 test 查询集上推理。只读取 train 和 val 的身份清单与历史协议用于核验，不将它们作为查询。
推理调用第21步已审核、版本锁定的脚本和权重。禁止调参、重新拟合、调整阈值、挑选最佳折或替换模型。
阈值0.5，单折先融合，再平均五折概率。标签仅用于清单QC与最终评估，表示医生可疑度。
主比较 = Brier(two_uniform) - Brier(gate_attention)。正值有利于完整门控。
固定 2,000 次按患者聚类的配对重抽样。查询结果先锁定，随后关联标签评分。
"""

import os
for var in ("OMP_NUM_THREADS","MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(var,"1")

import sys
import csv
import json
import hashlib
import platform
import importlib.util
import traceback
import time
from pathlib import Path
from datetime import datetime
from itertools import combinations
from time import monotonic
try:
    import numpy as np
    import pandas as pd
    import sklearn
    import torch
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix, average_precision_score
except ImportError as exc:
    raise SystemExit("请使用 Step15-21 的 torch 解释器。缺失依赖："+str(exc)) from exc

ROOT = Path(r"H:\LIDC-IDRI-H1")

SOURCE = ROOT/"step15"/"21_prepare_inference"
SOURCE22=ROOT/"step15"/"22_validation"
RUN22=None  # 多个审核通过的版本时，只在此处填写 Step15-22 选定时间戳目录的完整路径
OUTPUT=ROOT/"step15"/"23_internal_test"
EXPECTED_N=134
EXPECTED_PATIENTS=79
EXPECTED_LOW=71
EXPECTED_HIGH=63
SPLIT_DIR = ROOT/"step3_random"
TEXTURE_DIR = ROOT/"step4_radiomics"/"full"
THRESHOLD = .5
DRAWS = 2000
SEED = 42
ARMS = ("ct_only","two_uniform","two_attention","gate_attention")
PAIRS = [
    ("gate_attention","two_uniform","primary"),
    ("gate_attention","two_attention","adaptive_weight"),
    ("two_attention","two_uniform","attention_at_two_levels"),
    ("two_uniform","ct_only","simple_vs_ct"),
    ("two_attention","ct_only","attention_vs_ct"),
    ("gate_attention","ct_only","full_vs_ct")]
FOLDS = (1,2,3,4,5)
START = 0


def check(ok,msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open("rb") as f:
        for buf in iter(lambda:f.read(1024*1024),b""):
            digest.update(buf)
    return digest.hexdigest()


def obj(p):
    return json.loads(Path(p).read_text(encoding="utf-8-sig"))


def dump(path,data):
    tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    tmp.replace(path)


def track(meta,path,digest=None):
    p=Path(path).resolve()
    check(p.is_file(),"文件缺失 "+str(p))
    h=sha(p)
    check(digest is None or h==digest,"文件历史哈希不符 "+str(p))
    check(meta["input_sha256"].setdefault(str(p),h)==h,"运行中输入变化 "+str(p))
    return p


def strings(p):
    with p.open(encoding="utf-8-sig",newline="") as file:
        reader=csv.reader(file)
        fields=next(reader)
    check(len(fields)==len(set(fields)) and all(fields), "CSV 列名重复/为空 "+str(p))
    df=pd.read_csv(p,dtype=str,keep_default_na=False,encoding="utf-8-sig")
    check(list(df)==fields and len(df)>0, "CSV 结构异常 "+str(p))
    return df


def save(out,name,rows):
    df=pd.DataFrame(rows).reset_index(drop=True)
    file=out/(name+".csv")
    check(len(df)>0 and df.columns.is_unique,"空表或重复列 "+name)
    df.to_csv(file,index=False,encoding="utf-8-sig",float_format="%.17g")
    other=pd.read_csv(
        file,encoding="utf-8-sig",dtype={c:str for c in df if not pd.api.types.is_numeric_dtype(df[c])})
    check(other.shape==df.shape and list(other)==list(df),"输出字段回读异常 "+name)
    for k in df:
        if pd.api.types.is_numeric_dtype(df[k]):
            check(np.allclose(df[k].to_numpy(float),other[k].to_numpy(float),atol=1e-10,rtol=1e-10,equal_nan=True),
                  f"数值回读不符 {name} {k}")
        else:
            check(df[k].fillna("").astype(str).tolist()==other[k].fillna("").astype(str).tolist(),
                  f"文字回读不符 {name} {k}")
    return other


def tick(title,num,total,start):
    elapsed=monotonic()-start
    print(f"{title} {num}/{total} ({100*num/total:.1f}%)，总已用 {monotonic()-START:.1f} 秒，"
          f"预计本阶段剩余 {elapsed*(total-num)/num:.1f} 秒",flush=True)


def verify_protocol22(meta):
    paths = [Path(RUN22)/"audit.json"] if RUN22 else sorted(SOURCE22.glob("*/audit.json"))
    good = []
    for path in paths:
        audit = obj(path)
        if audit.get("status") == "passed" and audit.get("experiment") == "Step15-22":
            good.append(path)
    check(len(good) == 1, "请将 RUN22 指向唯一审核通过的第22步时间戳目录 "+str(good))
    history = good[0]
    record = obj(track(meta, history))
    check(record["scope"] == "internal_validation_previously_inspected"
          and record["validation_only"] is True and record["test_case_files_read"] == 0
          and record["nodules"] == 141 and record["patients"] == 79,
          "第22步验证范围有误")
    protocol_path = track(meta, history.parent/"protocol.json", record["protocol_sha256"])
    protocol = obj(protocol_path)
    check(protocol["methods"] == list(ARMS)
          and protocol["ordered_contrasts"] == [list(pair) for pair in PAIRS]
          and protocol["main"] == record["primary"] == meta["primary"]
          and protocol["threshold"] == record["threshold"] == THRESHOLD
          and protocol["classification"] == "mean probability >=0.5"
          and protocol["seed"] == SEED and protocol["draws"] == DRAWS,
          "测试方案与第22步冻结协议不一致")
    package = Path(record["source21"]).resolve()
    check(package == Path(protocol["source"]).resolve() and package.parent == SOURCE.resolve()
          and record["source21_manifest_sha256"] == protocol["source_sha256"],
          "第22步推理包路径或摘要不一致")
    track(meta, package/"manifest.json", protocol["source_sha256"])
    meta.update(source22=str(history.parent), selected21=str(package),
                protocol22_sha256=record["protocol_sha256"],
                validation_cases_sha256=protocol["cases_sha256"])


def get_package(meta):
    verify_protocol22(meta)
    paths=[Path(meta["selected21"])/"audit.json"]
    good=[]
    for p in paths:
        audit=obj(p)
        if audit.get("status")=="passed" and audit.get("experiment")=="Step15-21" and audit.get("ready_for_new_patients") is True:
            good.append((p,audit))
    check(len(good)==1, "第22步指定的推理包未通过审核 "+str([str(k[0].parent) for k in good]))
    history,hist=good[0]
    root=history.parent
    check(hist["scope"]=="train_only_preparation" and hist["patient_overlap"]==0 and hist["replayed_models"]==20
          and hist["classification_mismatches"]==0 and hist["oof_predictions_checked"]==2356
          and hist["fold_branch_coefficients"]==15 and hist["calibration_nodules"]==589,"训练准备数据异常")
    track(meta,history)
    for item,h in hist["output_sha256"].items():
        file=(root/item).resolve()
        check(file.is_relative_to(root.resolve()),"包内输出路径未锁定")
        track(meta,file,h)
    manifest=obj(root/"manifest.json")
    check(sha(root/"manifest.json")==hist["manifest_sha256"] and manifest["script_sha256"]==hist["script_sha256"]
          and manifest["threshold"]==THRESHOLD and manifest["top_k"]==5
          and manifest["proposed_outputs"]==list(ARMS) and [rec["fold"] for rec in manifest["folds"]]==list(FOLDS),
          "第21步的输出、阈值或五折协议不符")
    scripts=[root/k for k,h in hist["output_sha256"].items() if k.endswith(".py") and h==manifest["script_sha256"]]
    check(len(scripts)==1,"推理包中的脚本副本缺失或不唯一")
    file=scripts[0]
    check(sha(file)==hist["script_sha256"],"推理引擎改变")
    # 只从已审核目录加载已核验的那一版本，不依赖 PyCharm 工程的同名脚本。
    name="frozen_inference_"+hist["script_sha256"][:12]
    spec=importlib.util.spec_from_file_location(name,file)
    module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module
    spec.loader.exec_module(module)
    check(module.ROOT.resolve()==ROOT.resolve() and module.SPLIT_DIR==SPLIT_DIR and module.TEXTURE_DIR==TEXTURE_DIR
          and module.TOP_K==5 and module.THRESHOLD==THRESHOLD and list(module.BASE)==manifest["feature_columns"]
          and list(module.SHAPE_ZYX)==manifest["shape_zyx"] and list(module.HU_WINDOW)==manifest["hu_window"]
          and list(module.MODES)==manifest["modes"] and list(module.BRANCHES)==manifest["branches"],
          "历史影像配置或模型版本异常")
    meta.update(source21=str(root),source21_manifest_sha256=sha(root/"manifest.json"),
                engine_sha256=hist["script_sha256"],locked_features=manifest["feature_columns"])
    return module,root,hist,manifest


def test_inputs(m,root,hist,manifest,meta):
    # 只有测试结节进入模型。验证清单只用于身份核验，不加载验证影像或纹理。
    prior={Path(k):v for k,v in hist["input_sha256"].items()}
    trp=SPLIT_DIR/"train.csv"
    vp=SPLIT_DIR/"test.csv"
    fp=TEXTURE_DIR/"test_features.csv"
    roster=strings(track(meta,root/"training_roster.csv"))
    tr=strings(track(meta,trp,prior[trp]))
    val=strings(track(meta,vp))
    ft=strings(track(meta,fp))
    split=obj(track(meta,SPLIT_DIR/"split_summary.json"))
    leakage=obj(track(meta,SPLIT_DIR/"leakage_audit.json"))
    lookup=strings(track(meta,SPLIT_DIR/"patient_split.csv"))
    expected=split["splits"]["test"]
    check(split["status"]=="passed" and split["split_method"]=="simple_random_patient_shuffle" and split["seed"]==42
          and leakage["status"]=="passed" and all(leakage["cross_split_counts"][k]==0 for k in
          ("patient_id","nodule_id","study_uid","series_uid","volume_path","image_sha256")),"Step3 隔离审核失败")
    check(len(val)==expected["nodules"]==EXPECTED_N and val.patient_id.nunique()==expected["patients"]==EXPECTED_PATIENTS
          and len(tr)==589 and tr.patient_id.nunique()==370 and tr.split.eq("train").all()
          and val.split.eq("test").all() and val.output_audit.eq("passed").all(),"训练/测试清单异常")
    check(lookup.patient_id.str.strip().str.upper().is_unique,"患者划分表重复")
    dev = strings(track(meta, SPLIT_DIR/"val.csv", meta["validation_cases_sha256"]))
    check(len(dev) == 141 and dev.patient_id.nunique() == 79 and dev.split.eq("val").all()
          and dev.nodule_id.is_unique and len(lookup) == 528, "验证清单或患者总表异常")
    for group,frame in (("train",tr),("val",dev),("test",val)):
        check(set(lookup[lookup.split==group].patient_id)==set(frame.patient_id),group+" 患者归属不同")
    check(tr.nodule_id.is_unique and val.nodule_id.is_unique and roster.nodule_id.is_unique
          and set(tr.nodule_id)==set(roster.nodule_id),"历史训练成员清单不一致")
    ordered=tr.set_index("nodule_id").loc[roster.nodule_id].reset_index()
    overlap={}
    meta["validation_vs_test"] = {}
    meta["validation_vs_train"] = {}
    for col in ("patient_id","study_uid","series_uid","nodule_id","image_sha256","volume_path"):
        a=tr[col].str.strip().str.upper()
        b=val[col].str.strip().str.upper()
        check(a.ne("").all() and b.ne("").all(),"身份信息缺失 "+col)
        c = dev[col].str.strip().str.upper()
        meta["validation_vs_test"][col] = len(set(c) & set(b))
        meta["validation_vs_train"][col] = len(set(c) & set(a))
        check(c.ne("").all() and not set(c).intersection(set(a) | set(b)), "验证集交叉或身份缺失 "+col)
        overlap[col]=len(set(a)&set(b))
        check(overlap[col]==0 and ordered[col].equals(roster[col]),"训练、测试交叉或历史顺序不同 "+col)
    check(val.image_sha256.is_unique and val.volume_path.is_unique,"测试影像重复")
    check(roster.groupby("patient_id").heldout_fold.nunique().eq(1).all(),"训练患者跨折")
    audit4=obj(track(meta,TEXTURE_DIR/"radiomics_audit.json"))
    config_file=TEXTURE_DIR/"radiomics_config.json"
    qc_files=[file for file in prior if file.name=="reader_qc.csv"]
    check(len(qc_files)==1,"第 21 步记录缺少轮廓版本信息")
    step15_meta=track(meta,qc_files[0].parent/"audit.json")
    step15_record=obj(step15_meta)
    check(step15_record.get("status")=="passed" and step15_record["output_sha256"]["reader_qc.csv"]==prior[qc_files[0]],
          "第15-15步审核记录不匹配")
    hashes15={Path(name):h for name,h in step15_record["input_sha256"].items()}
    cfg=obj(track(meta,config_file,hashes15[config_file]))
    check(audit4["status"]=="passed" and audit4["mode"]=="full" and audit4["failed_nodules"]==0
          and audit4["split_counts"]["test"]==EXPECTED_N and fp.name in audit4["csv_files_verified"]
          and cfg["input_csv_sha256"]["test.csv"]==sha(vp) and cfg["input_csv_sha256"]["train.csv"]==sha(trp),
          "Step4 CSV 输入或审核版本不一致")
    cols=manifest["texture_columns"]
    check(len(cols)==len(set(cols))==56 and cfg["feature_columns"]==cols
          and [k for k in ft if k.startswith("original_")]==cols and list(strings(root/"feature_order.csv").column)==cols,
          "纹理列顺序或内容不一致")
    check(ft.nodule_id.is_unique and set(ft.nodule_id)==set(val.nodule_id),"测试纹理行重复或遗漏")
    ft=ft.set_index("nodule_id").loc[val.nodule_id].reset_index()
    for col in ("split","patient_id","study_uid","series_uid","nodule_id","volume_path","label","qc_flags"):
        check(val[col].equals(ft[col]),"Step3 与 Step4 不一致 "+col)
    x=ft[cols].astype(np.float64)
    check(np.isfinite(x.to_numpy()).all(),"测试纹理出现非有限值")
    meta.update(nodules=len(val),patients=val.patient_id.nunique(),overlap=overlap,
                patient_overlap=0,texture_columns=len(cols),geometry_flagged=int(val.qc_flags.ne("").sum()),
                test_features_version="Current test_features hashed before and after run. Step4 audit and source CSV "
                                     "verified. Step21 did not freeze test features.")
    return val,x,ordered,roster



def training_assets(m,root,manifest,roster,train,meta):
    check(set(roster.heldout_fold.astype(int))==set(FOLDS) and len(roster)==589,"训练库组数异常")
    unique_assets=set()
    bank_maps={}
    begin=monotonic()
    for item in manifest["folds"]:
        fold=int(item["fold"])
        entry=obj(track(meta,root/item["resources"],item["resources_sha256"]))
        pack=obj(track(meta,root/item["fusion"],item["fusion_sha256"]))
        keep=roster.heldout_fold.astype(int)!=fold
        check(entry["fold"]==pack["fold"]==fold and list(entry["preprocessing"]["input_feature_columns"])==manifest["texture_columns"]
              and set(entry["models"])==set(m.MODES) and pack["features"]==m.BASE
              and entry["bank_n"]==int(keep.sum()) and np.isclose(pack["regularization"],m.GATE_L2)
              and set(pack["branches"])==set(m.BRANCHES),"折内资源配置错误")
        for spec in (entry["bank"],*entry["models"].values()):
            path=m.resolve_asset(root,spec).resolve()
            check(path not in unique_assets,"不同折重复引用权重或参考库")
            unique_assets.add(path)
            meta["input_sha256"][str(path)]=spec["sha256"]
        ids,persons,bank_labels,emb,keys=m.read_reference(root,entry)
        check(np.array_equal(ids,roster.nodule_id[keep]) and np.array_equal(persons,roster.patient_id[keep])
              and np.array_equal(bank_labels,train.label[keep].to_numpy(int))
              and set(persons).isdisjoint(set(roster.patient_id[~keep])),"冻结参考库患者、标签或顺序不一致")
        bank_maps[fold]={nid:(pid,int(lbl)) for nid,pid,lbl in zip(ids,persons,bank_labels)}
        tick("[2/6] 核对单折参考病例、检查点与门控资源",fold,5,begin)
    check(len(unique_assets)==25,"需要20个模型和5个库")
    meta.update(assets_verified=len(unique_assets),training_bank_membership="passed")
    return bank_maps


def read_voi(m,val,meta):
    start=monotonic()
    hu=np.empty((len(val),*m.SHAPE_ZYX),np.float32)
    volume=np.empty(len(val),np.float64)
    labels=[]
    cases=[]
    for i,row in enumerate(val.to_dict("records")):
        path=track(meta,row["volume_path"])
        nid=row["nodule_id"]
        with np.load(path,allow_pickle=False) as archive:
            for field in ("patient_id","nodule_id","study_uid","series_uid","label"):
                check(str(archive[field].item())==row[field],nid+" 与清单身份不一致 "+field)
            ct=archive[m.CT_KEY]
            mask=archive["mask"]
            check(ct.shape==mask.shape==m.SHAPE_ZYX and ct.dtype==np.float32 and np.isfinite(ct).all()
                  and str(archive["array_order"].item()).lower()=="zyx" and mask.dtype==np.uint8
                  and np.isin(mask,(0,1)).all() and np.allclose(archive["spacing_xyz_mm"],(1.,1.,1.),rtol=0,atol=1e-6),
                  nid+" 影像或掩膜几何错误")
            check(hashlib.sha256(np.ascontiguousarray(ct)).hexdigest()==row["image_sha256"]
                  and hashlib.sha256(np.ascontiguousarray(mask)).hexdigest()==row["mask_sha256"],
                  nid+" CT 或掩膜指纹错误")
            check(int(mask.sum())==int(row[m.CT_VOLUME_COLUMN])>0,nid+" 掩膜体积不符")
            volume[i]=int(mask.sum())
            hu[i]=ct
        value=float(row["median_malignancy"])
        y=int(row["label"])
        check(np.isfinite(value) and 1<=value<=5 and value!=3 and y==int(value>3)
              and int(row["n_valid_scores"])>=3,nid+" 历史可疑度定义不符")
        labels.append(y)
        cases.append(dict(patient_id=row["patient_id"],nodule_id=nid,volume_mm3=volume[i],
                          qc_flags=row["qc_flags"],image_sha256=row["image_sha256"],mask_sha256=row["mask_sha256"]))
        if i==0 or (i+1)%15==0 or i+1==len(val):
            tick("[2/6] 检查测试 CT、掩膜和纹理对应关系",i+1,len(val),start)
    check(sum(labels)==EXPECTED_HIGH and len(labels)-sum(labels)==EXPECTED_LOW,"高/低可疑度计数与既往划分不同")
    meta.update(positive=sum(labels),negative=len(labels)-sum(labels),volume_voi_verified=len(val))
    return hu,volume,np.array(labels,int),pd.DataFrame(cases)


def predict(m,root,manifest,hu,features,volume,patient_ids,device):
    # 只有查询影像、纹理、体积及患者ID进入冻结引擎。推理不读诊断标签。
    begin=monotonic()
    call=m.query_one_fold
    completed=[]
    def traced(*args,**kwargs):
        result=call(*args,**kwargs)
        completed.append(1)
        tick("[3/6] 每折独立检索和四个基础分支推理",len(completed),5,begin)
        return result
    m.query_one_fold=traced
    try:
        with torch.inference_mode():
            result=m.use_locked_bundle(root,hu,features,volume,patient_ids,device)
    finally:
        m.query_one_fold=call
    check(len(completed)==5,"折数不足")
    return result


def recheck_inference(root,manifest,result,cas,banks,meta,out):
    frame=cas.copy()
    p=result["probabilities"]
    linked,per_fold,query_rows=[],[],[]
    n=len(frame)
    check(set(ARMS)<=set(p),"缺少指定输出")
    fold_numbers=[]
    errors=[]
    query_ids=set(frame.nodule_id)
    for k,item in enumerate(manifest["folds"]):
        fold=int(item["fold"])
        pkg=obj(root/item["fusion"])
        ids=np.asarray(result["per_fold_neighbors"][k])
        raw=result["per_fold_raw"][k]
        post=result["per_fold_fused"][k]
        vote=np.asarray(result["per_fold_unweighted_votes"][k])
        check(ids.shape==(n,5) and len(raw)==4 and set(raw)==set(manifest["modes"]) and vote.shape==(n,),
              "留出病例数/模型数不同")
        check(not set(ids.ravel())&query_ids,"测试病例出现在近邻库")
        branch_a=np.asarray(raw["attention"],float)
        branch_u=np.asarray(raw["uniform"],float)
        ct=np.asarray(raw["ct_only"],float)
        for scores in [*raw.values(),*post.values()]:
            check(scores.shape==(n,) and np.isfinite(scores).all() and ((scores>=0)&(scores<=1)).all(),
                  "某一折预测越界或缺失")
        truth_by_bank=banks[fold]
        for i,rec in enumerate(cas.itertuples()):
            refs=[truth_by_bank[k1] for k1 in ids[i]]
            pids=[p0 for p0,_ in refs]
            check(len(set(pids))==5 and len(set(ids[i]))==5 and rec.patient_id not in pids and
                  abs(sum(lab for _,lab in refs)/5.-vote[i])<1e-9, "重复患者或五票回算不符")
            for rank,(nid,(person,lab)) in enumerate(zip(ids[i],refs),1):
                linked.append(dict(fold=fold,query_nodule_id=rec.nodule_id,query_patient_id=rec.patient_id,
                             rank=rank,neighbor_nodule_id=nid,neighbor_patient_id=person,neighbor_label=lab))
        # 独立于 Step21 的向量实现回算 4 组，不带查询标签。
        mismatch=((ct>=.5)!=(vote>=.5)).astype(int)
        fold_numbers.append(mismatch)
        x=np.column_stack([abs(ct-.5),abs(vote-.5),mismatch,np.log(cas.volume_mm3.to_numpy())])
        z=(x-np.asarray(pkg["mean"]))/np.asarray(pkg["sd"])
        weights={}
        for br in ("uniform","attention"):
            levels=pkg["branches"][br]["two"]
            weights["two_"+br]=np.where(mismatch==1,levels["conflict"],levels["agree"])
        beta=np.asarray(pkg["branches"]["attention"]["gate_coef"])
        weights["gate_attention"]=np.clip(.5+beta[0]+(z*beta[1:]).sum(axis=1),0.,1.)
        check(np.isfinite(z).all() and np.all(np.isfinite(beta)),"输入或门控系数无效")
        for arm in ARMS:
            if arm=="ct_only":
                expected=ct
            else:
                retrieval=branch_u if arm=="two_uniform" else branch_a
                r=weights[arm]
                check(((0<=r)&(r<=1)).all(),"权重非法")
                expected=(1-r)*ct+r*retrieval
            err=float(np.max(abs(expected-post[arm])))
            check(err<1e-9,"回算单折融合概率失败 "+arm)
            errors.append(err)
        per_fold.append(pd.DataFrame(dict(patient_id=cas.patient_id,nodule_id=cas.nodule_id,fold=fold,
                 vote=vote,conflict=mismatch,**{"base_"+key:v for key,v in raw.items()},
                 **{"weight_"+key:v for key,v in weights.items()},**{"p_"+key:post[key] for key in ARMS})))
    details=save(out,"fold_predictions",pd.concat(per_fold,ignore_index=True))
    other=save(out,"retrieval_neighbors",linked)
    check(len(details)==5*n and not details.duplicated(["nodule_id","fold"]).any()
          and details.groupby("nodule_id").fold.nunique().eq(5).all(),"留出折预测覆盖异常")
    check(len(other)==5*5*n and not other.duplicated(["fold","query_nodule_id","rank"]).any()
          and other.groupby(["fold","query_nodule_id"]).neighbor_patient_id.nunique().eq(5).all()
          and not other.query_patient_id.eq(other.neighbor_patient_id).any(), "近邻回读错误")
    frame["conflict_folds"]=np.sum(fold_numbers,axis=0)
    frame["conflict_group"]=np.where(frame.conflict_folds>=3,"conflict","agree")
    for arm in ARMS:
        stack=np.stack([g["p_"+arm].to_numpy() for g in per_fold])
        back=details.groupby("nodule_id")["p_"+arm].mean().reindex(frame.nodule_id)
        err=float(np.max(np.abs(back.to_numpy()-p[arm])))
        check(err<1e-10 and np.allclose(stack.mean(0),p[arm],rtol=0,atol=1e-10),"模型概率平均方式不符 "+arm)
        errors.append(err)
        frame["p_"+arm]=np.asarray(p[arm],float)
        frame["pred_"+arm]=(frame["p_"+arm]>=THRESHOLD).astype(int)
        frame["sd_"+arm]=np.std(stack,axis=0,ddof=1)
    result0=save(out,"locked_scores",frame)
    meta.update(checked_neighbors=len(other),unique_reference_patients=other.neighbor_patient_id.nunique(),
                max_fusion_error=max(errors),score_sha256=sha(out/"locked_scores.csv"),fold_predictions=len(details),
                conflict_nodules=int(frame.conflict_group.eq("conflict").sum()))
    return result0


def draws(cases):
    persons,inverse=np.unique(cases.patient_id,return_inverse=True)
    check(len(persons)==EXPECTED_PATIENTS and cases.nodule_id.is_unique, "患者数或结节数错误")
    n=len(persons)
    sampler=np.random.default_rng(SEED)
    patients=np.vstack((np.ones(n,np.int32),sampler.multinomial(n,np.full(n,1./n),size=DRAWS))).astype(np.int32)
    check((patients.sum(axis=1)==n).all(),"患者重抽样异常")
    return patients[:,inverse]


def div(a,b):
    return np.divide(a,b,out=np.full_like(a,np.nan,dtype=float),where=b>0)


def ci(arr):
    keep = arr[1:][np.isfinite(arr[1:])]
    lo,hi = np.percentile(keep,[2.5,97.5]) if len(keep)>=.95*DRAWS else (np.nan,np.nan)
    return dict(estimate=arr[0],ci_low=lo,ci_high=hi,valid_boot=len(keep))


def metrics(y,p,w):
    # 对分数平局给半分。首行权重全部为 1，回查 sklearn 点估计。
    order = np.argsort(-p,kind="stable")
    starts = np.flatnonzero(np.r_[True,np.diff(p[order])!=0])
    pred = (p>=THRESHOLD).astype(int)
    n = w.sum(1)
    tp,tn = w@(pred*y),w@((1-pred)*(1-y))
    fp,fn = w@(pred*(1-y)),w@((1-pred)*y)
    auc,ap = [],[]
    for b in range(0,len(w),80):
        a = w[b:b+80,order].astype(float)
        pos = np.add.reduceat(a*y[order],starts,axis=1)
        neg = np.add.reduceat(a*(1-y[order]),starts,axis=1)
        t,u = np.cumsum(pos,axis=1),np.cumsum(neg,axis=1)
        auc.append(div((neg*(t-.5*pos)).sum(1),pos.sum(1)*neg.sum(1)))
        ap.append(div((pos*div(t,np.maximum(t+u,1))).sum(1),pos.sum(1)))
    auc,ap = np.concatenate(auc),np.concatenate(ap)
    f1_m = div(2*tp,2*tp+fp+fn)
    f1_b = div(2*tn,2*tn+fp+fn)
    result = dict(auc=auc,average_precision=ap,brier=div(w@((y-p)**2),n),accuracy=div(tp+tn,n),
                  precision_B=div(tn,tn+fn),precision_M=div(tp,tp+fp),recall_B=div(tn,tn+fp),
                  recall_M=div(tp,tp+fn),f1_B=f1_b,f1_M=f1_m,f1_macro=(f1_m+f1_b)*.5)
    check(abs(auc[0]-roc_auc_score(y,p))<1e-10 and abs(ap[0]-average_precision_score(y,p))<1e-10
          and abs(result["brier"][0]-np.mean((p-y)**2))<1e-10, "指标独立复算失败")
    return result






# 仅两个主对比，同时报告名义95%和两项Bonferroni 97.5%区间。
# 若差值为正，表示行中的候选组更好。其他差值为辅助/探索性。


def gain(metric,candidate,reference):
    sign=-1. if metric in ("brier","log_loss") else 1.
    return sign*(candidate-reference)


def row_ci(row,name,z):
    result=ci(z)
    row[name]=result["estimate"]
    row[name+"_low"]=result["ci_low"]
    row[name+"_high"]=result["ci_high"]
    row[name+"_draws"]=int(np.isfinite(z[1:]).sum())


def summarize(scores,y,w,out):
    predictions=scores.copy()
    predictions["label"]=y
    estimates,table,matrices=[],[],[]
    details={}
    fig,ax=plt.subplots(1,2,figsize=(12,5.3),layout="constrained")
    fig2,panels=plt.subplots(2,2,figsize=(9,8),layout="constrained")
    begin=monotonic()
    for pos,(name,cm_ax) in enumerate(zip(ARMS,panels.flat),1):
        p=scores["p_"+name].to_numpy(float)
        pred=(p>=THRESHOLD).astype(int)
        score=metrics(y,p,w)
        details[name]=score
        total=w.sum(1)
        z=np.clip(p,1e-12,1-1e-12)
        score["log_loss"]=div(w@(-y*np.log(z)-(1-y)*np.log1p(-z)),total)
        score["balanced_accuracy"]=.5*(score["recall_B"]+score["recall_M"])
        predictions["brier_"+name]=(y-p)**2
        predictions["correct_"+name]=(pred==y).astype(int)
        for key,z in score.items():
            estimates.append(dict(method=name,metric=key,**ci(z)))
        tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
        check(tn+fp==EXPECTED_LOW and tp+fn==EXPECTED_HIGH and abs((tn+tp)/len(y)-score["accuracy"][0])<1e-12,
              "混淆矩阵与准确率不同")
        matrices.append(dict(method=name,TN=tn,FP=fp,FN=fn,TP=tp))
        rates=dict(method=name,nodules=len(y),patients=scores.patient_id.nunique(),**{k:v[0] for k,v in score.items()},
                   TN=tn,FP=fp,FN=fn,TP=tp)
        table.append(rates)
        cm=np.array([[tn,fp],[fn,tp]])
        cm_ax.imshow(cm,cmap="Blues",vmin=0,vmax=EXPECTED_LOW)
        cm_ax.set(title=name,xticks=[0,1],yticks=[0,1],xlabel="Predicted suspicion",ylabel="Reader suspicion",
                  xticklabels=["Low","High"],yticklabels=["Low","High"])
        for (i,j),v in np.ndenumerate(cm):
            cm_ax.text(j,i,str(v),ha="center",va="center",fontsize=15,color="white" if v>40 else "black")
        fpr,tpr,_=roc_curve(y,p)
        bound=ci(score["auc"])
        ax[0].plot(fpr,tpr,label=f"{name} {bound['estimate']:.3f} [{bound['ci_low']:.3f}, {bound['ci_high']:.3f}]")
        tick("[5/6] 核算四组性能及配对患者区间",pos,len(ARMS),begin)
    fig2.savefig(out/"confusion_matrices.png",dpi=210)
    plt.close(fig2)
    save(out,"confusion_matrices",matrices)
    save(out,"metrics",estimates)
    summary=save(out,"test_summary",table)
    all_scores=save(out,"test_predictions",predictions)
    ax[0].plot([0,1],[0,1],"--",color="#888888")
    ax[0].set(xlabel="False positive rate",ylabel="True positive rate",title="Internal test ROC | AUC [95% CI]")
    ax[0].legend(loc="lower right",fontsize=8)
    paired,boot=[],{}
    for a,b,tag in PAIRS:
        for metric in ("brier","auc","accuracy","f1_macro","recall_M","average_precision","log_loss"):
            val=gain(metric,details[a][metric],details[b][metric])
            boot[f"{a}_vs_{b}_{metric}"]=val[1:]
            paired.append(dict(candidate=a,reference=b,metric=metric,
                         role="primary" if metric=="brier" and tag=="primary" else "supporting",comparison=tag,
                         direction="positive_favors_candidate",
                         formula="ref-candidate" if metric in ("brier","log_loss") else "candidate-ref",**ci(val)))
    diffs=save(out,"paired_differences",paired)
    primary=save(out,"primary_comparison",diffs[diffs.role.eq("primary")])
    np.savez_compressed(out/"paired_draws.npz",**boot)
    with np.load(out/"paired_draws.npz",allow_pickle=False) as history:
        check(set(history.files)==set(boot) and
              all(np.array_equal(history[k],v,equal_nan=True) for k,v in boot.items()),"患者配对差值回读不符")
    contrasts=diffs[diffs.metric=="brier"].iloc[::-1]
    for i,line in enumerate(contrasts.itertuples()):
        ax[1].plot([line.ci_low,line.ci_high],[i,i],color="#146980",lw=2)
        ax[1].scatter(line.estimate,i,color="#db5d32" if line.role=="primary" else "#146980",s=40)
    ax[1].set_yticks(range(len(contrasts)),[f"{a} vs {b}" for a,b in zip(contrasts.candidate,contrasts.reference)],fontsize=8)
    ax[1].axvline(0,color="gray",ls="--")
    ax[1].set(xlabel="Reference Brier minus candidate Brier",title="Patient-paired 95% intervals")
    fig.savefig(out/"roc_and_brier.png",dpi=220)
    plt.close(fig)
    return primary,summary,all_scores,diffs


def transitions(back,w,out):
    line_items=[]
    subgroup=[]
    changes=[]
    effects=[]
    ct_ok=back.pred_ct_only.to_numpy()==back.label.to_numpy()
    count=back.conflict_folds.to_numpy(int)
    # 单折规则仍按各自是否冲突执行。五折多数冲突只在折后用于描述，绝不反向调权。
    for grp,use in (("all",np.ones(len(back),bool)),("agree",count<=2),("conflict",count>=3)):
        block=back.loc[use]
        z=w[:,use].astype(float)
        total=z.sum(1)
        good=z@ct_ok[use].astype(int)
        bad=total-good
        cache={}
        for name in ARMS:
            right=block["pred_"+name].to_numpy()==block.label.to_numpy()
            corrected=(~ct_ok[use])&right
            harmed=ct_ok[use]&(~right)
            row=dict(group=grp,method=name,nodules=len(block),patients=block.patient_id.nunique(),
                     ct_right=int(good[0]),ct_wrong=int(bad[0]),corrected=int(corrected.sum()),
                     harmed=int(harmed.sum()),net=int(corrected.sum()-harmed.sum()))
            loss=block["brier_"+name].to_numpy(float)
            for k,vals in (("harm_rate",div(z@harmed.astype(int),good)),
                           ("correction_rate",div(z@corrected.astype(int),bad)),
                           ("accuracy",div(z@right.astype(int),total)),("brier",div(z@loss,total))):
                row_ci(row,k,vals)
            subgroup.append(row)
            cache[name]=(right,loss)
            if grp=="all":
                for i,item in enumerate(block.itertuples()):
                    line_items.append(dict(patient_id=item.patient_id,nodule_id=item.nodule_id,method=name,
                         label=item.label,conflict_folds=item.conflict_folds,
                         ct_probability=item.p_ct_only,model_probability=getattr(item,"p_"+name),
                         state="corrected" if corrected[i] else "harmed" if harmed[i] else
                               "both_correct" if right[i] else "both_wrong"))
        for a,b,role in PAIRS:
            fix=cache[a][0]&~cache[b][0]
            spoil=~cache[a][0]&cache[b][0]
            row=dict(group=grp,candidate=a,reference=b,nodules=len(block),patients=block.patient_id.nunique(),
                     changed_to_right=int(fix.sum()),changed_to_wrong=int(spoil.sum()),net=int(fix.sum()-spoil.sum()),
                     both_right=int((cache[a][0]&cache[b][0]).sum()),both_wrong=int((~cache[a][0]&~cache[b][0]).sum()))
            row_ci(row,"brier_gain",div(z@(cache[b][1]-cache[a][1]),total))
            row_ci(row,"accuracy_gain",div(z@(fix.astype(int)-spoil.astype(int)),total))
            changes.append(row)
    for a,b,role in PAIRS:
        delta=(back["brier_"+b]-back["brier_"+a]).to_numpy()
        from_patient=pd.Series(delta).groupby(back.patient_id).mean()
        pt,inv=np.unique(back.patient_id,return_inverse=True)
        _,starts=np.unique(inv,return_index=True)
        wc=w[:,starts].astype(float)
        vals=div(wc@from_patient.loc[pt].to_numpy(),wc.sum(1))
        effects.append(dict(candidate=a,reference=b,unit="patient_equal_brier_gain",**ci(vals)))
    save(out,"patient_equal_sensitivity",effects)
    save(out,"direct_transitions",changes)
    save(out,"case_transitions",line_items)
    return save(out,"corrections",subgroup)


def verify(out,results,summary,differences,subgroups,meta):
    check(len(results)==EXPECTED_N and results.patient_id.nunique()==EXPECTED_PATIENTS and results.nodule_id.is_unique
          and len(summary)==4 and len(differences)==len(PAIRS)*7,"病例覆盖或统计记录遗漏")
    labels=results.label.to_numpy(int)
    for arm in ARMS:
        p=results["p_"+arm].to_numpy()
        pred=(p>=THRESHOLD).astype(int)
        row=summary[summary.method==arm].iloc[0]
        check(np.array_equal(pred,results["pred_"+arm])
              and abs(row.brier-np.mean((labels-p)**2))<1e-10
              and abs(row.auc-roc_auc_score(labels,p))<1e-10
              and abs(row.accuracy-np.mean(labels==pred))<1e-10,"最终复算分数异常 "+arm)
        check(np.array_equal(confusion_matrix(labels,pred,labels=[0,1]).ravel(),
                            row[["TN","FP","FN","TP"]].to_numpy(int)),"混淆矩阵复算不符")
    for item in subgroups.itertuples():
        g=results if item.group=="all" else results[results.conflict_group==item.group]
        right=g["pred_"+item.method]==g.label
        ct_right=g.pred_ct_only==g.label
        check(item.nodules==len(g) and item.corrected==int((right&~ct_right).sum())
              and item.harmed==int((~right&ct_right).sum()) and item.net==int(right.sum()-ct_right.sum()),
              "纠错汇总复核不符")
    for row in differences[differences.metric=="brier"].itertuples():
        vals=(results["brier_"+row.reference]-results["brier_"+row.candidate]).to_numpy()
        check(abs(vals.mean()-row.estimate)<1e-10 and row.valid_boot==DRAWS,"配对差值复算不符")
    check(sha(out/"locked_scores.csv")==meta["score_sha256"],"评分前锁定的概率文件被改变")
    for p,h in meta["input_sha256"].items():
        check(sha(p)==h,"运行时历史资产变化 "+p)
    images=list(out.glob("*.png"))
    check(len(images)==2 and all(pic.read_bytes()[:8]==b"\x89PNG\r\n\x1a\n" for pic in images),"图像审核失败")


def main():
    global START
    START=monotonic()
    out=OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(exist_ok=False,parents=True)
    meta=dict(experiment="Step15-23",scope="internal_test_previously_inspected",status="running",
              input_sha256={},test_only=True,validation_images_read=0,validation_features_read=0,
              prior_test_inspection=True,patient_draws=DRAWS,seed=SEED,
              threshold=THRESHOLD,arms=list(ARMS),run_script_sha256=sha(__file__),
              primary="Brier(two_uniform) - Brier(gate_attention). Positive favors gate_attention. "
                      "Patient paired percentile 95% interval with fixed predictions; same draws across all arms.",
              rules="CT only. Two-level CT + uniform. Two-level CT + attention. Four-feature CT + attention. "
                    "Each original fold produces one fused probability, then arithmetic mean across folds. "
                    "Conflict = >=3 folds disagree between CT at 0.5 and 5-neighbor majority. Descriptive only.",
              limitations="Previously inspected internal test set; no model, threshold, voting or calibration updates. "
                          "Outcomes are low or high physician suspicion, not histology. Nodule-weighted outcomes. "
                          "Patient-cluster bootstrap includes every nodule for each sampled patient. Intervals exclude "
                          "model refitting, split uncertainty, model selection and correction for secondary comparisons.",
              metric_notes="Low/B=0, high/M=1. Precision/recall/F1 by class. AUC=ROC AUC. "
                           "Positive deltas favor the candidate, Brier and log loss are smaller-is-better. "
                           "log loss clips probabilities at 1e-12. Rate or interval undefined when denominator is zero "
                           "or fewer than 95% valid bootstrap samples. No training OOF pooled with the test split.",
              python=sys.version,torch=str(torch.__version__),sklearn=sklearn.__version__,
              numpy=np.__version__,pandas=pd.__version__,platform=platform.platform())
    def audit():
        meta["elapsed_seconds"]=round(monotonic()-START,3)
        dump(out/"audit.json",meta)
    audit()
    print(f"Step15-23 测试集专用；新目录 {out}。预计 GPU 约 1～6 分钟，CPU 可能更久。",flush=True)
    try:
        print("[1/6] 核对第21步冻结包和训练/测试身份，固定特征、比较和分类阈值",flush=True)
        m,root,hist,manifest=get_package(meta)
        val,x,train,roster=test_inputs(m,root,hist,manifest,meta)
        print(f"测试清单通过：{val.patient_id.nunique()} 人、{len(val)} 个结节、{x.shape[1]} 项纹理。",flush=True)
        dump(out/"protocol.json",dict(source22=meta["source22"],prior_protocol_sha256=meta["protocol22_sha256"],
             source=str(root),source_sha256=sha(root/"manifest.json"),
             methods=list(ARMS),ordered_contrasts=PAIRS,threshold=THRESHOLD,main=meta["primary"],
             seed=SEED,draws=DRAWS,classification="mean probability >=0.5",
             cases_sha256=sha(SPLIT_DIR/"test.csv"),features_file_sha256=sha(TEXTURE_DIR/"test_features.csv")))
        meta["protocol_sha256"]=sha(out/"protocol.json")
        audit()
        banks=training_assets(m,root,manifest,roster,train,meta)
        hu,volume,y,cases=read_voi(m,val,meta)
        audit()
        device=m.configure_device()
        meta.update(device=str(device),gpu=torch.cuda.get_device_name(device) if device.type=="cuda" else "cpu")
        print(f"[3/6] {meta['gpu']} | 五折20个模型，预计 GPU 约 15～180 秒，CPU 可能更久",flush=True)
        raw=predict(m,root,manifest,hu,x,volume,cases.patient_id.to_numpy(),device)
        print("[4/6] 核对 3350 条训练近邻，独立复算融合与五折均值，锁定无标签分数",flush=True)
        scores0=recheck_inference(root,manifest,raw,cases,banks,meta,out)
        audit()
        check(np.array_equal(scores0.nodule_id,val.nodule_id) and np.array_equal(scores0.patient_id,val.patient_id)
              and meta["checked_neighbors"]==3350 and meta["fold_predictions"]==670, "评分前病例身份变化")
        print("[5/6] 锁定预测后加入测试标签，按 79 位患者配对抽样，统计约 1～30 秒",flush=True)
        scores0["label"]=y
        w=draws(scores0)
        first,overview,details,contrasts=summarize(scores0,y,w,out)
        strata=transitions(details,w,out)
        print("[6/6] 回读各表、核对概率与输入哈希，预计 3～40 秒",flush=True)
        verify(out,details,overview,contrasts,strata,meta)
        check(len(first)==1 and first.iloc[0].valid_boot==DRAWS and meta["protocol_sha256"]==sha(out/"protocol.json"),
              "主比较审核异常")
        meta.update(status="passed",primary_result=first.to_dict("records"),output_sha256={
            f.name:sha(f) for f in out.iterdir() if f.is_file() and f.name!="audit.json"})
        audit()
        check(obj(out/"audit.json")["status"]=="passed","最终审计未回读")
        print("\n测试集整体指标（低/高影像可疑度）")
        print(overview[["method","brier","auc","accuracy","f1_macro","recall_M","TN","FP","FN","TP"]].round(5).to_string(index=False))
        print("\n主比较 Brier 差，正值有利于完整注意力门控")
        print(first.round(6).to_string(index=False))
        print("\n各组相对 CT 的纠错与改错")
        print(strata[strata.group=="all"][["method","corrected","harmed","net"]].to_string(index=False))
        print(f"审核通过。总用时 {monotonic()-START:.1f} 秒。结果目录 {out}",flush=True)
    except BaseException:
        meta.update(status="failed",error=traceback.format_exc())
        audit()
        print(f"审核失败。完整原因保存在 {out/'audit.json'}。",flush=True)
        raise


if __name__=="__main__":
    main()
