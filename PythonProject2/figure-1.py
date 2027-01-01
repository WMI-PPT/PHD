# -*- coding: utf-8 -*-
"""Figure 1 — LIDC-IDRI 真实单折示例、三种融合策略与五折评估。
直接运行。依赖 numpy、matplotlib。只读取已保存的结果，不调用训练或推理。
默认在 H 盘输出 PDF 和 600 dpi PNG。改路径时修改下方配置区。
"""
from pathlib import Path
import csv
import hashlib
import json
import math
import os
import tempfile
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Polygon, Rectangle
import numpy as np


ROOT = Path(r"H:\LIDC-IDRI-H1")
RUN = ROOT / "step15" / "23_internal_test" / "20261228_214707_490894"
SPLIT = ROOT / "step3_random"
OUTPUT = ROOT / "paper" / "figure1"
EXAMPLE_FOLD = 1
# 留空时自动挑选合适的示例。需要固定其他测试结节时可填写 nodule_id。
QUERY_ID = ""
DPI = 600
WIDTH_MM = 122.0
METHODS = (
    ("U-TF", "two_uniform", "base_uniform"),
    ("A-TF", "two_attention", "base_attention"),
    ("A-AG", "gate_attention", "base_attention"),
)
STARTED = time.perf_counter()


def progress(stage, message):
    elapsed = time.perf_counter() - STARTED
    print(f"[{stage}/5] {message}  |  已用 {elapsed:.1f} 秒", flush=True)


def check(condition, message):
    if not condition:
        raise ValueError(message)


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def probability(row, key):
    value = float(row[key])
    check(0.0 <= value <= 1.0, f"{key} 概率或权重越界")
    return value


def choose_example(predictions, folds):
    if QUERY_ID:
        check(QUERY_ID in predictions, "指定结节不在内部测试集中")
        return QUERY_ID
    # 选用非全票分歧病例。仅按分歧、质控和体积选图，不读取结局或纠错方向。
    candidates = []
    for row in folds:
        if int(row["fold"]) != EXAMPLE_FOLD:
            continue
        key = row["nodule_id"]
        case = predictions[key]
        if case["qc_flags"].strip() or int(case["conflict_folds"]) < 3:
            continue
        if int(row["conflict"]) != 1:
            continue
        vote = probability(row, "vote")
        # 优先 4/5 高可疑的示例，其次选择其他分歧票型。
        priority = (vote != 0.8, vote in (0.0, 1.0))
        candidates.append((priority, -float(case["volume_mm3"]), key))
    check(candidates, "该折没有满足条件的示例，请检查数据或设置 QUERY_ID")
    return min(candidates)[2]


def verify_case():
    audit = json.loads((RUN / "audit.json").read_text(encoding="utf-8-sig"))
    check(audit["status"] == "passed", "Step15-23 审核未通过")
    for filename in ("test_predictions.csv", "fold_predictions.csv", "retrieval_neighbors.csv"):
        digest = hashlib.sha256((RUN / filename).read_bytes()).hexdigest()
        check(digest == audit["output_sha256"][filename], f"审核后的文件发生变化：{filename}")

    predictions = {r["nodule_id"]: r for r in csv_rows(RUN / "test_predictions.csv")}
    folds = csv_rows(RUN / "fold_predictions.csv")
    key = choose_example(predictions, folds)
    case = predictions[key]
    train = {r["nodule_id"]: r for r in csv_rows(SPLIT / "train.csv")}
    test = {r["nodule_id"]: r for r in csv_rows(SPLIT / "test.csv")}
    check(set(test) == set(predictions), "测试集与预测表不对应")
    check(test[key]["patient_id"] == case["patient_id"], "查询患者不一致")
    check(test[key]["image_sha256"] == case["image_sha256"] and
          test[key]["mask_sha256"] == case["mask_sha256"], "查询 VOI 与预测记录不符")
    rows = sorted((r for r in folds if r["nodule_id"] == key), key=lambda r: int(r["fold"]))
    check([int(r["fold"]) for r in rows] == [1, 2, 3, 4, 5], "示例必须有且仅有五折预测")
    links = [r for r in csv_rows(RUN / "retrieval_neighbors.csv") if r["query_nodule_id"] == key]
    check(len(links) == 25, "五折检索行数应为 25")
    flags = []
    for row in rows:
        number = int(row["fold"])
        neighbors = sorted((r for r in links if int(r["fold"]) == number), key=lambda r: int(r["rank"]))
        check([int(r["rank"]) for r in neighbors] == list(range(1, 6)), "近邻排名错误")
        patients = {r["neighbor_patient_id"] for r in neighbors}
        check(len(patients) == 5 and case["patient_id"] not in patients, "检索患者重复")
        items = []
        for link in neighbors:
            item = train[link["neighbor_nodule_id"]]
            check(item["patient_id"] == link["neighbor_patient_id"] and
                  item["label"] == link["neighbor_label"] and
                  link["query_patient_id"] == case["patient_id"] == row["patient_id"],
                  "近邻标签或患者与清单不一致")
            items.append(item)
        high = sum(int(item["label"]) for item in items)
        ct = probability(row, "p_ct_only")
        flag = int((ct >= 0.5) != (high >= 3))
        flags.append(flag)
        check(abs(high / 5 - probability(row, "vote")) < 1e-8 and
              flag == int(row["conflict"]), "逐折多数票或分歧状态不符")
        for _, name, branch in METHODS:
            weight = probability(row, "weight_" + name)
            fused = ct + weight * (probability(row, branch) - ct)
            check(abs(fused - probability(row, "p_" + name)) < 1e-7, f"{name} 融合公式不符")
        if number == EXAMPLE_FOLD:
            example = row
            references = items
    check(sum(flags) == int(case["conflict_folds"]), "五折分歧数与结果表不符")
    for name in ["ct_only"] + [m[1] for m in METHODS]:
        mean = np.mean([probability(row, "p_" + name) for row in rows])
        check(abs(mean - probability(case, "p_" + name)) < 1e-7, "集成概率不一致")
    return test[key], references, example, flags


def read_slice(record):
    with np.load(Path(record["volume_path"]), allow_pickle=False) as data:
        hu = data["image_hu"]
        mask = data["mask"]
        check(hu.shape == mask.shape == (64, 64, 64) and
              np.allclose(data["spacing_xyz_mm"], 1.0), "VOI 形状或间距错误")
        for field in ("patient_id", "nodule_id", "label"):
            check(str(data[field].item()) == record[field], f"VOI 的 {field} 不符")
        for array, key in [(hu, "image_sha256"), (mask, "mask_sha256")]:
            check(hashlib.sha256(array.tobytes()).hexdigest() == record[key],
                  f"VOI 的 {key} 校验失败")
        check(np.isfinite(hu).all() and np.isin(mask, [0, 1]).all() and mask.any(),
              "图像或掩膜异常")
        # 仅用最大掩膜面积的轴位切片展示。模型输入仍为完整 3D VOI。
        z = int(mask.sum(axis=(1, 2)).argmax())
        return hu[z].copy(), mask[z].copy()


# 坐标原点为左上角。版心宽度按 122 mm 设置，字体嵌入 PDF。
W, H = 1200, 896
PT = WIDTH_MM * 72 / 25.4 / W
INK = "#162E46"
NAVY = "#174E79"
TEAL = "#006D68"
RUST = "#994014"
GREY = "#445D70"
RULE = "#C4D3DC"
BLUE_BG = "#EAF3FA"
TEAL_BG = "#E3F4F1"
AMBER_BG = "#FDF0E4"
PALE = "#F2F6F8"
WHITE = "#FFFFFF"


def text(ax, x, y, label, size=24, color=INK, bold=False, align="center", **kw):
    return ax.text(x, y, label, fontsize=size * PT, va="center", ha=align,
                   color=color, fontweight="bold" if bold else "normal",
                   linespacing=1.16, zorder=6, **kw)


def box(ax, x, y, width, height, face, edge="none", radius=9):
    patch = FancyBboxPatch((x, y), width, height,
                           boxstyle=f"round,pad=0,rounding_size={radius}",
                           facecolor=face, edgecolor=edge, linewidth=1.6*PT, zorder=1)
    ax.add_patch(patch)


def line(ax, points, color=RULE, width=2):
    xs, ys = zip(*points)
    ax.plot(xs, ys, color=color, linewidth=width*PT, solid_capstyle="round",
            solid_joinstyle="round", zorder=3)


def arrow(ax, points, color=GREY):
    # 终段向右，独立绘制实心箭头以保持 PDF 线宽一致。
    x, y = points[-1]
    line(ax, points[:-1] + [(x-9, y)], color, 2.6)
    ax.add_patch(Polygon([(x, y), (x-11, y-6), (x-11, y+6)],
                         closed=True, facecolor=color, edgecolor="none", zorder=4))


def heading(ax, y, letter, title):
    text(ax, 8, y, f"({letter})", 29, NAVY, True, "left")
    text(ax, 64, y, title, 28, INK, True, "left")


def show_ct(ax, data, x, y, side):
    hu, mask = data
    ax.imshow(hu, cmap="gray", vmin=-1000, vmax=400, interpolation="bilinear",
              origin="upper", extent=[x, x+side, y+side, y], zorder=2)
    mid = (np.arange(64) + 0.5) * side/64
    ax.contour(x+mid, y+mid, mask, levels=[0.5], colors=["#FFCF49"],
               linewidths=PT*(2.5 if side > 100 else 1.55), zorder=4)


def draw_retrieval(ax, query, images, labels, fold):
    heading(ax, 27, "a", "CT prediction and texture retrieval")
    text(ax, 1190, 27, f"LIDC-IDRI example  /  Fold {EXAMPLE_FOLD}", 23, GREY, False, "right")
    show_ct(ax, query, 10, 64, 174)
    text(ax, 97, 261, r"$64^3$ VOI, 1 mm", 22, INK)
    line(ax, [(185, 150), (207, 150)], GREY, 2.6)
    arrow(ax, [(207, 150), (207, 103), (232, 103)])
    arrow(ax, [(207, 150), (207, 209), (232, 209)])

    box(ax, 236, 62, 216, 82, BLUE_BG)
    text(ax, 344, 87, "3D ResNet-18", 25, NAVY, True)
    text(ax, 344, 119, "CT only", 22, GREY)
    box(ax, 236, 161, 216, 100, TEAL_BG)
    text(ax, 344, 188, "3D texture", 24, TEAL, True)
    text(ax, 344, 218, "56 features", 22, GREY)
    text(ax, 344, 245, "Cosine top 5", 22, GREY)
    arrow(ax, [(452, 103), (490, 103)], NAVY)
    arrow(ax, [(452, 209), (490, 209)], TEAL)

    ct = probability(fold, "p_ct_only")
    box(ax, 495, 62, 420, 82, BLUE_BG)
    text(ax, 607, 103, rf"$p_{{\rm CT}}={ct:.3f}$", 27, NAVY)
    line(ax, [(709, 78), (709, 128)], "#BDD4E4", 2)
    text(ax, 811, 103, "High suspicion" if ct >= .5 else "Low suspicion", 22.5, NAVY, True)
    for k, (slice_data, label) in enumerate(zip(images, labels)):
        xpos = 495 + k*85
        show_ct(ax, slice_data, xpos, 157, 80)
        text(ax, xpos+40, 257, "High" if label else "Low", 22, TEAL, True)

    arrow(ax, [(915, 103), (955, 103)], NAVY)
    arrow(ax, [(915, 209), (955, 209)], TEAL)
    disagree = int(fold["conflict"])
    box(ax, 959, 62, 231, 207, AMBER_BG if disagree else TEAL_BG)
    text(ax, 1074, 90, "CT vs. vote", 24, INK, True)
    text(ax, 1074, 128, f"CT   {'High' if ct >= 0.5 else 'Low'}", 23.5, NAVY)
    text(ax, 1074, 166, rf"Vote   $v={sum(labels)}/5$", 23.5, TEAL)
    line(ax, [(977, 190), (1172, 190)], "#D3BEA9" if disagree else RULE, 1.6)
    accent = RUST if disagree else TEAL
    text(ax, 1074, 215, "Disagreement" if disagree else "Agreement", 24, accent, True)
    text(ax, 1074, 246, rf"$D={disagree}$", 23.5, accent)


def draw_fusion(ax, fold):
    line(ax, [(10, 290), (1190, 290)])
    heading(ax, 324, "b", f"Within-fold fusion  ·  Fold {EXAMPLE_FOLD}")
    text(ax, 1187, 324, r"$p_{\rm F}=(1-w)\,p_{\rm CT}+w\,p_{\rm R}$", 28, NAVY, False, "right")
    for x, label in [(123, "Retrieval inputs"), (425, r"Retrieval branch  $p_{\rm R}$"),
                     (742, r"Fusion weight  $w$"), (1059, r"Strategy  /  $p_{\rm F}$")]:
        text(ax, x, 377, label, 23, GREY, True)

    box(ax, 10, 403, 226, 188, PALE)
    text(ax, 123, 435, "Query CT", 24, INK, True)
    text(ax, 123, 466, "+", 25, GREY)
    text(ax, 123, 496, "5 frozen CT", 23)
    text(ax, 123, 525, "embeddings", 23)
    text(ax, 123, 554, "and labels", 23)
    line(ax, [(236, 497), (257, 497)], GREY, 2.6)
    line(ax, [(257, 431), (257, 563)], GREY, 2.6)

    # 前两列为并列信息：聚合方式给出 p_R，分组规则或门控给出 w。
    # A-TF 与 A-AG 使用同一个注意力分支的 p_R。
    for k, (short, name, branch) in enumerate(METHODS):
        y = 431 + k*66
        arrow(ax, [(257, y), (274, y)])
        box(ax, 278, y-28, 297, 56, TEAL_BG)
        aggregation = "Uniform" if k == 0 else "Attention"
        text(ax, 294, y, aggregation, 23, TEAL, True, "left")
        score = probability(fold, branch)
        score_text = f"{score:.3f}"
        if 0.9995 <= score < 1:
            score_text = ">0.999"
        elif 0 < score < 0.0005:
            score_text = "<0.001"
        text(ax, 559, y, score_text, 23.5, INK, False, "right")
        box(ax, 587, y-28, 297, 56, BLUE_BG)
        rule = "Two-group" if k < 2 else "Ridge gate"
        text(ax, 604, y, rule, 23, NAVY, True, "left")
        text(ax, 866, y, f"{float(fold['weight_'+name]):.3f}", 24, INK, False, "right")
        arrow(ax, [(884, y), (931, y)], NAVY)
        box(ax, 935, y-28, 255, 56, INK)
        text(ax, 955, y, short, 24.5, WHITE, True, "left")
        text(ax, 1170, y, f"{float(fold['p_'+name]):.3f}", 25, WHITE, False, "right")
    text(ax, 14, 622, "Gate inputs", 22, NAVY, True, "left")
    text(ax, 181, 622,
         r"CT margin $|p_{\rm CT}-0.5|$,  vote margin $|v-0.5|$,  disagreement $D$,  log volume $\ln V$",
         22.5, INK, False, "left")


def draw_evaluation(ax, flags):
    line(ax, [(10, 650), (1190, 650)])
    heading(ax, 685, "c", "Ensemble prediction and paired error analysis")
    text(ax, 12, 731, "Five-fold mean probability", 23.5, NAVY, True, "left")
    text(ax, 12, 768, r"High suspicion if mean $\geq 0.5$", 23.5, INK, False, "left")
    text(ax, 12, 812, "Disagreement in ≥3 folds", 23.5, RUST, True, "left")
    for k, flag in enumerate(flags):
        x = 12+k*47
        box(ax, x, 835, 39, 38, AMBER_BG if flag else PALE, radius=5)
        text(ax, x+19.5, 854, str(flag), 23, RUST if flag else GREY, True)
    text(ax, 256, 854, rf"$\Rightarrow D^*={int(sum(flags)>=3)}$", 25, INK, False, "left")

    x0 = 474
    col_widths = [183, 270, 263]
    headings = ["CT only", "Fusion correct", "Fusion incorrect"]
    cells = [("Correct", "Still correct", "New error"),
             ("Incorrect", "Corrected", "Still incorrect")]
    backgrounds = [(BLUE_BG, PALE, AMBER_BG), (BLUE_BG, TEAL_BG, PALE)]
    colors = [(NAVY, GREY, RUST), (NAVY, TEAL, GREY)]
    x = x0
    for j, width in enumerate(col_widths):
        text(ax, x+width/2, 731, headings[j], 22, INK, True)
        for k in range(2):
            y = 749 + 49*k
            ax.add_patch(Rectangle((x+1, y+1), width-2, 47, color=backgrounds[k][j], lw=0))
            text(ax, x+width/2, y+24, cells[k][j], 22.5, colors[k][j],
                 j == 0 or (j == 2-k))
        x += width
    text(ax, 832, 871, "Stratify by disagreement and reference class", 22.5, GREY)


def render(query, images, labels, fold, flags):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42, "ps.fonttype": 42, "text.usetex": False,
        "figure.facecolor": WHITE, "savefig.facecolor": WHITE,
    })
    width = WIDTH_MM/25.4
    fig = plt.figure(figsize=(width, width*H/W), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    ax.set_axis_off()
    draw_retrieval(ax, query, images, labels, fold)
    draw_fusion(ax, fold)
    draw_evaluation(ax, flags)
    ax.set_xlim(0, W)
    ax.set_ylim(H, 0)
    return fig


def export(fig):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    names = ("Figure1.pdf", "Figure1.png")
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        folder = Path(tmp)
        for name in names:
            fig.savefig(folder/name, dpi=DPI, metadata={"Creator": "Matplotlib"})
        check((folder/names[0]).read_bytes().startswith(b"%PDF-"), "PDF 导出失败")
        pixels = plt.imread(folder/names[1])
        check(abs(pixels.shape[1] - DPI * WIDTH_MM / 25.4) <= 2 and pixels.min() < 0.4, "PNG 输出尺寸或内容异常")
        for name in names:
            os.replace(folder/name, OUTPUT/name)
            print(f"  {OUTPUT/name}")


def main():
    print("Figure 1  |  预计 3–15 秒，首次构建字体缓存可能更久。")
    check(1 <= EXAMPLE_FOLD <= 5, "示例折号必须在 1 至 5 之间")
    progress(1, "读取已冻结结果，复核五折投票、近邻患者和三种融合公式")
    query, neighbors, fold, flags = verify_case()
    print(f"  示例 {query['nodule_id']}  |  折 {EXAMPLE_FOLD}  |  五折分歧标记 {flags}")
    progress(2, "核对 VOI、掩膜和 5 个近邻，定位最大截面积轴位切片")
    query_slice = read_slice(query)
    references = [read_slice(n) for n in neighbors]
    labels = [int(n["label"]) for n in neighbors]
    progress(3, "绘制检索、融合与纠错分析")
    fig = render(query_slice, references, labels, fold, flags)
    try:
        progress(4, "导出并核对 PDF 和 600 dpi PNG")
        export(fig)
    finally:
        plt.close(fig)
    progress(5, "完成")


if __name__ == "__main__":
    main()
