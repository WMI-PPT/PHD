# -*- coding: utf-8 -*-
"""论文第三节：生成 Table 1、Table 2 和 Figure 2。
在 PyCharm 直接运行。依赖 numpy、pandas、matplotlib。预计 4–30 秒。
仅使用已有的冻结预测、审核记录和结果表。无需 GPU 或重新训练。
每次在 H 盘新建时间戳目录，通过审核后才发布整套图表。
"""
from datetime import datetime
import hashlib
import json
from pathlib import Path
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


LIDC = Path(r"H:\LIDC-IDRI-H1")
NLST = Path(r"H:\NLST501_audit")
VAL = LIDC / "step15" / "22_validation" / "20261228_201052_521722"
TEST = LIDC / "step15" / "23_internal_test" / "20261228_214707_490894"
EXTERNAL = NLST / "step17_6" / "20261229_202639_178048"
STEP19 = NLST / "step19" / "directional_errors" / "20261230_101557_452019"
OUTPUT = LIDC / "paper" / "experiments_v1"
SOURCES = {
    "validation": (VAL, "validation_predictions.csv"),
    "internal": (TEST, "test_predictions.csv"),
    "primary": (EXTERNAL / "primary", "predictions.csv"),
    "strict": (EXTERNAL / "strict", "predictions.csv"),
}
COHORT = {
    "validation": "LIDC validation", "internal": "LIDC test",
    "primary": "NLST primary", "strict": "NLST strict",
}
CT, UNIFORM, ATTENTION, GATE = "ct_only", "two_uniform", "two_attention", "gate_attention"
REVERSAL = "conflict_flip"
NAMES = {CT: "CT only", UNIFORM: "U-TF", ATTENTION: "A-TF", GATE: "A-AG"}
CONTRASTS = [(GATE, UNIFORM), (ATTENTION, UNIFORM), (GATE, ATTENTION)]
N_BOOT, SEED = 2000, 42
BEGIN = time.perf_counter()


def progress(stage, message):
    elapsed = time.perf_counter() - BEGIN
    print(f"[{stage}/7] {message}  |  已用 {elapsed:.1f} 秒", flush=True)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def verify_numbers(actual, expected, message):
    if not np.allclose(actual, expected, rtol=0, atol=1e-8, equal_nan=False):
        raise ValueError(f"{message}：复算 {actual}，记录 {expected}")


def read_csv(path):
    return pd.read_csv(path, encoding="utf-8-sig", dtype={"patient_id": str, "nodule_id": str})


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_files(root, files):
    audit = read_json(root / "audit.json")
    check(audit["status"] == "passed", f"审核未通过：{root}")
    hashes = {k.replace("\\", "/"): v for k, v in audit["output_sha256"].items()}
    for path in files:
        key = path.relative_to(root).as_posix()
        check(sha(path) == hashes[key], f"审核后文件改变：{path}")
    return audit


def load_data():
    cases = {}
    for cohort, (folder, filename) in SOURCES.items():
        root = EXTERNAL if cohort in ("primary", "strict") else folder
        files = [folder / x for x in (filename, "metrics.csv", "paired_differences.csv",
                                       "primary_comparison.csv")]
        if root == EXTERNAL:
            files.extend([folder / "patient_draws.npz", root / "prediction_lock.json",
                          root / "frozen_predictions.csv"])
        verify_files(root, files)
        data = read_csv(folder / filename).set_index("nodule_id")
        check(data.index.is_unique and not data.index.hasnans and data.patient_id.notna().all(),
              f"{cohort} 结节或患者标识异常")
        check(set(data.label) == {0, 1}, f"{cohort} 标签异常")
        check(data.conflict_folds.isin(range(6)).all(), "分歧折数超出范围")
        for model in NAMES:
            scores = data["p_" + model]
            check(scores.between(0, 1).all(), "概率超出范围")
            check(scores.ge(.5).eq(data["pred_" + model]).all(), "分类阈值不符")
        cases[cohort] = data
    check(set(cases["validation"].patient_id).isdisjoint(cases["internal"].patient_id),
          "验证与内部测试患者重叠")
    strict = cases["strict"]
    primary = cases["primary"]
    frozen = read_csv(EXTERNAL / "frozen_predictions.csv").set_index("nodule_id")
    check(set(frozen.index) == set(primary.index) and frozen.index.is_unique, "冻结清单不一致")
    for subset, base in [(primary, frozen), (strict, primary)]:
        other = base.loc[subset.index]
        check(other.patient_id.equals(subset.patient_id), "外部患者对应关系改变")
        cols = ["p_" + k for k in NAMES] + ["conflict_folds"]
        verify_numbers(subset[cols], other[cols], "冻结预测核对")
    verify_numbers(strict.label, primary.loc[strict.index, "label"], "严格子集标签")
    check(read_json(EXTERNAL / "prediction_lock.json")["predictions"]["frozen_predictions.csv"]
          == sha(EXTERNAL / "frozen_predictions.csv"), "外部冻结文件与锁不符")
    audit = verify_files(STEP19, [STEP19 / "all_comparisons.csv"])
    check(audit["input_sha256"][str(TEST / "audit.json")] == sha(TEST / "audit.json") and
          audit["input_sha256"][str(EXTERNAL / "audit.json")] == sha(EXTERNAL / "audit.json"),
          "Step19 并非基于这两次运行")
    return cases


def weights(cohort, data):
    # 第 0 行代表原始样本，其余各行按患者配对重抽，在病例层面保留重复次数。
    people, ix = np.unique(data.patient_id.to_numpy(dtype=str), return_inverse=True)
    n = len(people)
    if cohort in ("primary", "strict"):
        with np.load(SOURCES[cohort][0] / "patient_draws.npz", allow_pickle=False) as pack:
            saved = pd.Index(pack["patients"].astype(str))
            check(len(saved) == n and set(saved) == set(people), "外部重抽样患者不一致")
            draws = pack["counts"][:, saved.get_indexer(people)]
    else:
        draws = np.random.default_rng(SEED).multinomial(n, np.full(n, 1/n), size=N_BOOT)
    check(draws.shape == (N_BOOT, n) and (draws.sum(axis=1) == n).all(), "重抽样维度异常")
    return np.vstack([np.ones(n), draws])[:, ix]


def ci(samples):
    valid = samples[1:][np.isfinite(samples[1:])]
    check(len(valid) >= 0.95 * N_BOOT, "有效 Bootstrap 样本不足")
    return np.array([samples[0], *np.percentile(valid, [2.5, 97.5])])


def weighted_auc(y, scores, w):
    # 加权秩统计。相同分值的正负样本对计半分。
    order = np.argsort(scores, kind="stable")
    starts = np.r_[0, np.flatnonzero(np.diff(scores[order])) + 1]
    result = []
    for offset in range(0, len(w), 100):
        weight = w[offset:offset+100, order]
        pos = np.add.reduceat(weight * y[order], starts, axis=1)
        neg = np.add.reduceat(weight * (1-y[order]), starts, axis=1)
        wins = (pos * (neg.cumsum(axis=1) - 0.5 * neg)).sum(axis=1)
        pairs = pos.sum(axis=1) * neg.sum(axis=1)
        result.append(np.divide(wins, pairs, out=np.full_like(wins, np.nan), where=pairs > 0))
    return np.concatenate(result)


def evaluate(cohort, data, w):
    folder = SOURCES[cohort][0]
    saved = read_csv(folder / "metrics.csv").set_index(["method", "metric"])
    pairs = read_csv(folder / "paired_differences.csv").set_index(["candidate", "reference", "metric"])
    original = read_csv(folder / "primary_comparison.csv").iloc[0]
    check((original.candidate, original.reference, original.metric) == (GATE, UNIFORM, "brier"),
          "指定的主比较发生变化")
    y = data.label.to_numpy(dtype=int)
    distributions = {}
    performance, estimates = [], []
    fields = ["estimate", "ci_low", "ci_high"]
    for model, short in NAMES.items():
        score = data["p_" + model].to_numpy(dtype=float)
        cls = score >= .5
        tp = w @ (cls * y)
        tn = w @ (~cls * (1-y))
        total = w.sum(axis=1)
        error = total - tp - tn
        stats = {"auc": weighted_auc(y, score, w),
                 "brier": (w @ ((score-y)**2)) / total,
                 "accuracy": (tp+tn) / total,
                 "f1_macro": tp/(2*tp+error) + tn/(2*tn+error),
                 "recall_low": tn / (w @ (1-y)), "recall_high": tp / (w @ y)}
        distributions[model] = stats
        record = dict(cohort=cohort, method=short, patients=data.patient_id.nunique(), nodules=len(data))
        for metric, samples in stats.items():
            key = metric
            if cohort in ("validation", "internal"):
                key = {"recall_low": "recall_B", "recall_high": "recall_M"}.get(metric, metric)
            triplet = ci(samples)
            verify_numbers(triplet, saved.loc[(model, key), fields].to_numpy(float),
                           f"{cohort} {model} {metric}")
            record[metric], record[metric+"_lo"], record[metric+"_hi"] = triplet
        performance.append(record)

    for candidate, reference in CONTRASTS + [(m, CT) for m in (UNIFORM, ATTENTION, GATE)]:
        for metric in ("brier", "auc"):
            delta = distributions[candidate][metric] - distributions[reference][metric]
            if metric == "brier":
                delta = -delta   # Brier 降低为正，AUC 提高为正。
            triplet = ci(delta)
            ref = pairs.loc[(candidate, reference, metric), fields]
            verify_numbers(triplet, ref.to_numpy(float), f"{cohort} {candidate}/{reference} {metric}")
            if (candidate, reference, metric) == (GATE, UNIFORM, "brier"):
                verify_numbers(triplet, original[fields].to_numpy(float), "主比较")
                print(f"  {cohort}: ΔBS = {triplet[0]:+.5f} [{triplet[1]:+.5f}, {triplet[2]:+.5f}]")
            estimates.append(dict(cohort=cohort, candidate=NAMES[candidate], reference=NAMES[reference],
                                  metric=metric, gain=triplet[0], lo=triplet[1], hi=triplet[2]))
    return performance, estimates


def verify_transitions(cohort, data, w, historical):
    # 从冻结概率重新判定四种转移。先抽患者，再取子组。
    flag = data.conflict_folds.ge(3).to_numpy()
    y = data.label.to_numpy(dtype=int)
    decisions = {m: data["p_"+m].ge(.5).to_numpy() for m in NAMES}
    decisions[REVERSAL] = np.logical_xor(decisions[CT], flag)
    if "pred_conflict_flip" in data:
        check(np.array_equal(decisions[REVERSAL], data.pred_conflict_flip), "反转规则不一致")
    groups = {"all": np.ones(len(y), bool), "conflict": flag, "agree": ~flag}
    records = historical.loc[historical.cohort == cohort].copy()
    check(len(records) == 21 and not records.duplicated(["group","candidate","reference"]).any(),
          f"{cohort} 缺少逐例对照或有重复")
    for row in records.itertuples():
        mask = groups[row.group]
        old = decisions[row.reference]
        new = decisions[row.candidate]
        fixed = (old != y) & (new == y)
        harmed = (old == y) & (new != y)
        net = fixed.astype(int) - harmed.astype(int)
        counts = dict(nodules=mask.sum(), patients=data.loc[mask, "patient_id"].nunique(),
                      corrected=(fixed & mask).sum(), harmed=(harmed & mask).sum(),
                      FN_to_TP=(fixed & mask & (y == 1)).sum(),
                      TP_to_FN=(harmed & mask & (y == 1)).sum(),
                      FP_to_TN=(fixed & mask & (y == 0)).sum(),
                      TN_to_FP=(harmed & mask & (y == 0)).sum(),
                      high_net=net[mask & (y == 1)].sum(), low_net=net[mask & (y == 0)].sum(),
                      high=(mask & (y == 1)).sum(), low=(mask & (y == 0)).sum(), net=net[mask].sum())
        for field, value in counts.items():
            check(value == getattr(row, field), f"{cohort} {row.candidate} {row.group} {field} 不符")
        for field, subset in [("accuracy_gain", mask), ("high_recall_gain", mask & (y == 1)),
                              ("low_recall_gain", mask & (y == 0))]:
            den = w @ subset
            dist = np.divide(w @ (net*subset), den, out=np.full_like(den, np.nan), where=den>0)
            saved = [getattr(row, field + suffix) for suffix in ("", "_low", "_high")]
            verify_numbers(ci(dist), saved, f"{cohort} 配对区间 {field}")
    return records


def write_table1(folder, performance):
    lines = [r"\begin{table}[t]", r"\centering",
             r"\caption{Performance on the two test cohorts. Parentheses give patient-level 95\% confidence intervals for AUC. $R_L$ and $R_H$ denote recall for low and high suspicion.}",
             r"\label{tab:performance}", r"\small\setlength{\tabcolsep}{3pt}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lcrrrrr@{}}",
             r"\hline",r"Method & AUC (95\% CI) & Brier & Acc. & Macro-F1 & $R_L$ & $R_H$ \\",
             r"\hline"]
    for cohort, title in [("internal","LIDC-IDRI internal test"),("primary","NLST501 primary")]:
        group = performance[performance.cohort == cohort]
        first = group.iloc[0]
        lines.append(r"\multicolumn{7}{@{}l}{\textit{" + title +
                     f" ({first.nodules} nodules, {first.patients} patients)" + r"}} \\")
        for r in group.itertuples():
            lines.append(f"{r.method} & {r.auc:.3f} ({r.auc_lo:.3f}--{r.auc_hi:.3f}) & "
                         f"{r.brier:.4f} & {r.accuracy:.3f} & {r.f1_macro:.3f} & "
                         f"{r.recall_low:.3f} & {r.recall_high:.3f} " + r"\\")
        lines.append(r"\hline")
    lines += [r"\end{tabular*}", r"\end{table}"]
    (folder/"Table1.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


def write_table2(folder, contrasts):
    # 列标题顺序是候选方法 vs 参照方法，正号表示候选模型 Brier 更低。
    lines = [r"\begin{table}[t]",r"\centering",
             r"\caption{Paired Brier score reductions (reference minus candidate). Positive values favor the first method named in each column. Brackets give 95\% patient-level bootstrap intervals.}",
             r"\label{tab:brier}",r"\small\setlength{\tabcolsep}{2pt}",
             r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lccc@{}}",
             r"\hline",r"Cohort & A-AG vs.\ U-TF & A-TF vs.\ U-TF & A-AG vs.\ A-TF \\",
             r"\hline"]
    values = contrasts[contrasts.metric == "brier"].set_index(["cohort", "candidate", "reference"])
    for key, title in COHORT.items():
        rows = [values.loc[(key,NAMES[m],NAMES[r])] for m,r in CONTRASTS]
        lines.append(title + " & " + " & ".join("$" + f"{r.gain:+.4f}" + "$" for r in rows) + r" \\")
        intervals = [r"{\scriptsize $" + f"[{r.lo:.4f},{r.hi:.4f}]" + "$}" for r in rows]
        lines.append(" & " + " & ".join(intervals) + r" \\[1.5pt]")
    lines += [r"\hline",r"\end{tabular*}",r"\end{table}"]
    (folder/"Table2.tex").write_text("\n".join(lines)+"\n", encoding="utf-8")


def figure2(folder, transitions):
    subset = transitions.query("cohort=='primary' and group=='conflict' and reference=='ct_only'")
    df = subset.set_index("candidate").loc[[UNIFORM, ATTENTION, GATE, REVERSAL]]
    check((df.low_net + df.high_net == df.net).all() and (df.low_net >= 0).all() and
          (df.high_net >= 0).all(), "净增量分解不符合这张图的适用范围")
    df.reset_index().to_csv(folder/"Figure2.csv", index=False, encoding="utf-8-sig")
    ink, gray = "#142F48", "#425D73"
    teal, orange, light, blue = "#00766F", "#B24B1D", "#B9D8F0", "#1A507C"
    plt.rcParams.update({"font.family":"DejaVu Sans", "pdf.fonttype":42, "ps.fonttype":42,
                         "font.size":7.1, "text.usetex":False, "text.color":ink})
    fig = plt.figure(figsize=(122 / 25.4, 1.86), facecolor="white")
    ax = fig.add_axes([.158, .068, .375, .633])
    bx = fig.add_axes([.597, .068, .397, .633])
    fig.text(.01,.90, "(a) Changes vs. CT", size=8.2, weight="bold")
    fig.text(.575,.90, "(b) Net gain by class", size=8.2, weight="bold")
    fig.text(.108,.769, "New errors", ha="left", color=orange, weight="bold")
    fig.text(.329,.769, "Corrected", ha="left", color=teal, weight="bold")
    for x, name, color in [(.586,"Low",light),(.735,"High",blue)]:
        fig.add_artist(plt.Rectangle((x,.764),.020,.046,transform=fig.transFigure,
                                     facecolor=color,edgecolor="none"))
        fig.text(x+.029,.767,name,color=gray)
    fig.text(.994,.767,"Total",ha="right",color=gray,weight="bold")
    for axis in (ax,bx):
        axis.set_ylim(3.55,-.55)
        axis.set_axis_off()
        axis.axhline(2.5,color="#9CAEBF",ls="--",lw=.55)
    ax.set_xlim(-1.48*df.harmed.max(),1.18*df.corrected.max())
    bx.set_xlim(0,1.21*df.net.max())
    ax.axvline(0,color=ink,lw=.6)
    for i, (method,r) in enumerate(df.iterrows()):
        ax.text(-.04,i,NAMES.get(method,"Reversal"),transform=ax.get_yaxis_transform(),
                va="center",ha="right",fontsize=7.1,weight="bold")
        ax.barh(i,-r.harmed,height=.56,color=orange)
        ax.barh(i,r.corrected,height=.56,color=teal)
        ax.text(-r.harmed-3,i,str(int(r.harmed)),color=orange,ha="right",va="center")
        ax.text(r.corrected+3,i,str(int(r.corrected)),color=teal,va="center")
        bx.barh(i,r.low_net,height=.56,color=light)
        bx.barh(i,r.high_net,height=.56,left=r.low_net,color=blue)
        for center, value, color in [(r.low_net/2,r.low_net,ink),
                                     (r.low_net+r.high_net/2,r.high_net,"white")]:
            bx.text(center,i,str(int(value)),ha="center",va="center",color=color,fontsize=6.9)
        bx.text(.996,i,f"+{int(r.net)}",ha="right",va="center",weight="bold",
                transform=bx.get_yaxis_transform())
    try:
        for ext in ["pdf","png"]:
            fig.savefig(folder/("Figure2."+ext), dpi=600, facecolor="white")
    finally:
        plt.close(fig)
    check((folder/"Figure2.pdf").read_bytes().startswith(b"%PDF-"), "图 2 的 PDF 文件异常")
    check(plt.imread(folder/"Figure2.png").shape[1] > 2800, "图 2 的 PNG 尺寸异常")


def main():
    print("预计 4–30 秒，具体取决于磁盘和 CPU。输出到", OUTPUT, flush=True)
    progress(1,"核对各次运行的摘要哈希、预测和严格子集")
    cases = load_data()
    history = read_csv(STEP19 / "all_comparisons.csv")
    performance, estimates, transitions = [], [], []
    for i, (key, df) in enumerate(cases.items(), 2):
        progress(i, f"{COHORT[key]}：{len(df)} 个结节，复算指标及 2,000 次患者配对区间")
        w = weights(key, df)
        perf, effects = evaluate(key, df, w)
        performance.extend(perf)
        estimates.extend(effects)
        if key != "validation":
            transitions.append(verify_transitions(key,df,w,history))
    performance = pd.DataFrame(performance)
    estimates = pd.DataFrame(estimates)
    changes = pd.concat(transitions, ignore_index=True)
    progress(6,"导出两张论文表格和图 2，回读并核对 CSV")
    OUTPUT.mkdir(parents=True,exist_ok=True)
    out = OUTPUT / datetime.now().strftime("results_%Y%m%d_%H%M%S_%f")
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        folder = Path(tmp)/"checked"
        folder.mkdir()
        write_table1(folder, performance)
        write_table2(folder, estimates)
        figure2(folder, changes)
        for name, table in [("Table1.csv",performance), ("Table2.csv",estimates),
                            ("paired_changes.csv",changes)]:
            file = folder/name
            table.to_csv(file, index=False, encoding="utf-8-sig")
            pd.testing.assert_frame_equal(table.reset_index(drop=True),read_csv(file),
                                          check_dtype=False, check_exact=False, atol=1e-10, rtol=1e-10)
        report = {"status":"passed","cohorts":{k:str(x[0]) for k,x in SOURCES.items()},
                  "step19":str(STEP19),"patient_bootstrap":N_BOOT,"seed":SEED,
                  "checks":{"metrics_rows":len(performance),"contrasts":len(estimates),
                            "paired_transitions":len(changes)},
                  "sha256":{f.name:sha(f) for f in folder.iterdir()}}
        (folder/"audit.json").write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding="utf-8")
        folder.rename(out)
    progress(7,"全部通过，已生成新目录")
    print(out)


if __name__ == "__main__":
    main()
