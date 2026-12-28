"""Step16 | 有限恶性评分下，如何优先扩充纹理检索库？独立运行。
请用 Step15-24 的 torch 环境。只用 step3_random/train.csv 里的 370 人 589 结节。
适用前提: 所有结节已定位并提供掩膜，二分类适格队列已知，只模拟隐藏恶性评分标签。
本实验预算按结节计，一个标签代表已有的多医生评分汇总，不等同于单次医生阅片。
5 折患者隔离；每个种子共享 5% 随机起点，每轮最多增加 5%；预算按各折池大小上取整。
CT = 固定 HU 多尺度块均值及直方图 + 每轮重拟合的正则逻辑回归。
检索 = 56 项纹理，池内无监督标准化 + 余弦相似度，不同患者前五票。
融合概率 = (CT概率 + 五票均值)/2。只在各折候选池内计算选样价值。
目标：可靠地检验固定预算下的样本选择，不能与此前全监督深度网络直接对比。
内部探索：先锁定所有评估预测再读取评估标签计分；置信区间不含完整重训不确定性。
"""
import os
for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[variable] = "1"

import time
import json
import hashlib
import traceback
import sys
import warnings
from datetime import datetime
from pathlib import Path

try:
    import numpy as np
    import pandas as pd
    import sklearn
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
    from sklearn.exceptions import ConvergenceWarning
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError as exc:
    raise SystemExit("请使用 Step15-24 环境，需安装 numpy pandas matplotlib scikit-learn") from exc

ROOT = Path(r"H:\LIDC-IDRI-H1")
PREP = ROOT / "step15" / "21_prepare_inference"
RUN21 = None   # 多个审核通过的推理包时填写 Step21 时间戳目录的完整路径
OUTPUT = ROOT / "step16" / "limited_ratings"
SEEDS = (42, 137, 256, 713, 1024)
BUDGETS = (10, 20, 40, 60)
ARMS = ("random", "uncertainty", "diversity", "utility")
K = 5
NBOOT = 2000
START = time.perf_counter()
warnings.simplefilter("error", ConvergenceWarning)


def check(test, why):
    if not test:
        raise ValueError(why)


def log(msg):
    print(f"{msg} | 已用 {time.perf_counter()-START:.1f} 秒", flush=True)


def progress(title, i, total, start):
    elapsed = time.perf_counter()-start
    print(f"{title} {i}/{total} ({i/total:.1%}) | 已用 {time.perf_counter()-START:.1f} 秒"
          f" | 预计本阶段剩余 {elapsed*(total-i)/i:.1f} 秒", flush=True)


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def dump(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(out, name, frame):
    path = out/(name+".csv")
    frame.to_csv(path, encoding="utf-8-sig", index=False, float_format="%.17g")
    return path


def lock(meta, path, digest=None):
    val = sha(path)
    check(digest is None or val == digest, "文件与历史哈希不符 "+str(path))
    meta["input_sha256"][str(path)] = val
    return path


def load_manifest(meta):
    choices = [Path(RUN21)/"audit.json"] if RUN21 else sorted(PREP.glob("*/audit.json"))
    good = [f for f in choices if read(f).get("status") == "passed"]
    check(len(good) == 1, "请将 RUN21 指向已通过的第21步时间戳目录 "+str(good))
    a = read(lock(meta, good[0]))
    check(a.get("experiment") == "Step15-21" and a["patient_overlap"] == 0,
          "第21步训练身份记录异常")
    hashes = {Path(p): h for p, h in a["input_sha256"].items()}
    tr = ROOT/"step3_random"/"train.csv"
    tex = ROOT/"step4_radiomics"/"full"/"train_features.csv"
    roster = good[0].parent/"training_roster.csv"
    config = read(lock(meta, tex.parent/"radiomics_config.json"))
    prior = read(lock(meta, tex.parent/"radiomics_audit.json"))
    check(prior["status"] == "passed" and prior["mode"] == "full"
          and prior["failed_nodules"] == 0 and prior["split_counts"]["train"] == 589
          and config["input_csv_sha256"]["train.csv"] == hashes[tr], "第4步审核或指纹不符")
    cols = list(config["feature_columns"])
    check(len(set(cols)) == len(cols) == 56 and all(s.startswith(
          ("original_glcm_", "original_glrlm_", "original_glszm_")) for s in cols),
          "纹理列不符")
    keys = ["patient_id", "nodule_id", "study_uid", "series_uid", "volume_path"]
    d = pd.read_csv(lock(meta, tr, hashes[tr]), encoding="utf-8-sig", keep_default_na=False,
                    usecols=keys+["image_sha256", "split", "output_audit"])
    d = d.sort_values("nodule_id").reset_index(drop=True)
    check(len(d) == d.nodule_id.nunique() == d.image_sha256.nunique() == 589
          and d.patient_id.nunique() == 370 and d.split.eq("train").all()
          and d.output_audit.eq("passed").all() and not d.eq("").any().any(), "训练清单异常")
    for path, digest, fields in [(roster, a["output_sha256"][roster.name], keys+["image_sha256"]),
                                 (tex, hashes[tex], keys+["split"]+cols)]:
        other = pd.read_csv(lock(meta, path, digest), usecols=fields, encoding="utf-8-sig")
        check(other.nodule_id.is_unique and set(other.nodule_id) == set(d.nodule_id), "结节清单不一致")
        other = other.set_index("nodule_id").loc[d.nodule_id].reset_index()
        for key in fields:
            if key not in cols:
                check(np.array_equal(d[key], other[key]), "身份不一致 "+key)
    features = other[cols].to_numpy(dtype=float)
    check(np.isfinite(features).all(), "纹理非有限")
    # 重新按患者打乱，与标签和已查看的评估结果无关。
    patients = np.random.default_rng(42).permutation(sorted(d.patient_id.unique()))
    mapping = {pid: j for j, part in enumerate(np.array_split(patients, 5), 1) for pid in part}
    d["fold"] = d.patient_id.map(mapping)
    for k in ["patient_id", "study_uid", "series_uid", "image_sha256", "volume_path"]:
        check(d.groupby(k).fold.nunique().eq(1).all(), "跨折重叠 "+k)
    meta.update(source21=str(good[0].parent), patients=len(patients), nodules=len(d),
                texture_columns=cols, train_file=str(tr), patient_overlap=0)
    return d, features


def ct_features(d):
    # 仅用原始 HU，固定操作无拟合。未读取 NPZ 内标签、评分、掩膜。
    tic = time.perf_counter()
    result = []
    for i, row in enumerate(d.itertuples(index=False), 1):
        with np.load(row.volume_path, allow_pickle=False) as data:
            for field in ("patient_id", "nodule_id", "study_uid", "series_uid"):
                check(str(data[field].item()) == getattr(row, field), "CT身份不符 "+row.nodule_id)
            im = data["image_hu"]
            check(im.shape == (64, 64, 64) and im.dtype == np.float32
                  and np.isfinite(im).all() and str(data["array_order"].item()) == "zyx"
                  and np.allclose(data["spacing_xyz_mm"], 1., atol=1e-6, rtol=0)
                  and hashlib.sha256(np.ascontiguousarray(im)).hexdigest() == row.image_sha256,
                  "CT数据或指纹错误 "+row.nodule_id)
        hu = np.clip(im, -1000, 400)
        parts = []
        for side in (16, 32, 64):
            start = 32-side//2
            box = hu[start:start+side, start:start+side, start:start+side]
            b = side//4
            grid = box.reshape(4, b, 4, b, 4, b)
            parts.extend([grid.mean(axis=(1,3,5)).ravel(), grid.std(axis=(1,3,5)).ravel(),
                          np.histogram(box, bins=14, range=(-1000, 400))[0]/box.size])
        result.append(np.concatenate(parts))
        if i == 1 or i % 100 == 0 or i == len(d):
            progress("[2/6] 提取固定 CT 描述", i, len(d), tic)
    x = np.asarray(result, dtype=float)
    check(np.isfinite(x).all() and x.shape == (589, 426), "CT描述异常")
    return x


def oracle(d, file):
    # 只有评分查询器和封存后的计分器持有参考标签。
    ref = pd.read_csv(file, usecols=["nodule_id", "label"], encoding="utf-8-sig")
    y = ref.set_index("nodule_id").loc[d.nodule_id, "label"].to_numpy()
    check(set(y) == {0, 1} and y.sum() == 285, "训练标签异常")
    return y


def texture_keys(x, pool):
    u = StandardScaler().fit(x[pool]).transform(x)
    norms = np.linalg.norm(u, axis=1)
    check(np.isfinite(u).all() and np.min(norms) > 1e-12, "纹理向量异常")
    return u/norms[:, None]


def fit_ct(ct, bank, labels):
    # 所有分支只用当前已获得评分。随机起点可能只有一类，禁止利用隐藏标签重抽。
    if np.unique(labels).size == 1:
        return np.full(len(ct), (labels.sum()+1.)/(len(labels)+2))
    scaler = StandardScaler().fit(ct[bank])
    x = np.clip(scaler.transform(ct), -5., 5.)
    model = LogisticRegression(C=.01, solver="liblinear", max_iter=500, random_state=42)
    model.fit(x[bank], labels)
    return model.predict_proba(x)[:, 1]


def neighbors(sim, pid, bank):
    # 每行先排除同一患者，再保留每位参考患者最相似的一个结节。
    order = bank[np.argsort(-sim[:, bank], axis=1, kind="stable")]
    result = np.empty((len(pid), K), int)
    for i, choices in enumerate(order):
        used = {pid[i]}
        n = 0
        for c in choices:
            if pid[c] not in used:
                used.add(pid[c])
                result[i, n] = c
                n += 1
                if n == K:
                    break
        check(n == K, "不同患者的近邻不足五位")
    check(np.isin(result, bank).all() and (pid[result] != pid[:, None]).all()
          and (np.diff(np.sort(pid[result], axis=1), axis=1) > 0).all(), "近邻患者或身份违规")
    return result


def influence(sim, pid, unlabeled, nb, known, p, votes):
    """行是未标注目标 i，列是可被选中的病例 j。完全不读未标注病例标签。
    先判断 j 能否进入 i 的前五，若已有同患者参考，只有更近才替换它。
    估算两种可能标签对每个目标的概率纠错与误改，使用非负的预计 Brier 收益排序。
    条件风险是选样启发式代理，并非已知真值；每个目标患者合计等权。
    """
    u = unlabeled
    near = nb[u]
    s = sim[np.ix_(u, u)]
    existing = sim[u[:, None], near]
    worst = np.broadcast_to(near[:, -1, None], s.shape).copy()
    for rank in range(K):
        same = pid[near[:, rank], None] == pid[u][None, :]
        worst[same] = np.broadcast_to(near[:, rank, None], s.shape)[same]
    old = sim[u[:, None], worst]
    hit = (s > old) & (pid[u, None] != pid[u][None, :])
    conflict = (p[u] >= .5) != (votes[u] >= .5)
    before = ((p[u]+votes[u])*.5)[:, None]
    # 假设条件概率随候选标签相对其先验的出乎意料程度改变。
    # 相似度越高，候选标签与目标的关联假设越强。这里只对局部近邻变化估值。
    prior = before.T
    weights = np.clip(s, 0., 1.) / 2.
    benefit = np.zeros_like(s)
    corrected = np.zeros_like(s)
    harmed = np.zeros_like(s)
    for value, chance in [(0., 1.-prior), (1., prior)]:
        delta = (value-known[worst])/(2*K)
        after = before+delta
        q = np.clip(before+weights*(value-prior), 0., 1.)
        benefit += chance*(2.*delta*(q-before)-delta**2)
        change = (after >= .5) != (before >= .5)
        right = np.where(after >= .5, q, 1.-q)
        corrected += chance*change*right
        harmed += chance*change*(1.-right)
    count = np.bincount(pid[u])[pid[u]]
    weight = hit*conflict[:, None]/count[:, None]
    gain = (weight*benefit).sum(axis=0)
    fix = (weight*corrected).sum(axis=0)
    harm = (weight*harmed).sum(axis=0)
    # 以患者为单位，避免同一批次过度覆盖同一个目标患者。
    cover = np.zeros((pid.max()+1, len(u)))
    np.add.at(cover, pid[u], weight)
    check(not (cover > 1.00001).any() and not hit[pid[u, None] == pid[u][None, :]].any(),
          "反事实近邻未排除同患者")
    return gain, fix, harm, cover, int(conflict.sum())


def choose(arm, sim, pid, bank, u, nb, known, p, vote, k, rng):
    tie = rng.random(len(u))
    records = []
    if arm == "utility":
        gain, fix, harm, cover, n_conflict = influence(sim, pid, u, nb, known, p, vote)
        check(np.isfinite(gain).all(), "选样分数含非法值")
        # 若所有冲突病例均无正预期增益，回退到远点采样。
        uncovered = np.ones(cover.shape[0])
    dist = 1.-sim[np.ix_(u, bank)].max(axis=1)
    allowed = np.ones(len(u), bool)
    for _ in range(k):
        if not allowed.any():
            allowed[:] = True
            for row in records:
                allowed[row["pos"]] = False
        if arm == "random":
            score = tie
        elif arm == "uncertainty":
            score = .5-abs(p[u]-.5)
        elif arm == "diversity":
            score = dist
        else:
            factor = (uncovered @ cover)/np.maximum(cover.sum(axis=0), 1e-12)
            score = gain*factor
        fallback = arm == "utility" and score[allowed].max() <= 0
        if fallback:
            score = dist
        pick = int(np.lexsort((tie, -np.where(allowed, score, -np.inf)))[0])
        idx = u[pick]
        rec = dict(pos=pick, local=int(idx), priority=float(score[pick]), fallback=int(fallback))
        if arm == "utility":
            rec.update(proxy_brier_gain=float(gain[pick]), expected_fixes=float(fix[pick]),
                       expected_harms=float(harm[pick]), conflict_pool=n_conflict,
                       affected_weight=float(cover[:, pick].sum()))
            uncovered[cover[:, pick] > 0] = 0.
        records.append(rec)
        allowed[pid[u] == pid[idx]] = False
        dist = np.minimum(dist, 1.-sim[u, idx])
    return records

def amount(n, percent):
    return (n*percent+99)//100


class RatingDesk:
    """每条策略轨迹独立记账；评估集编号没有查询权限。"""
    def __init__(self, source, pool):
        self._source = source
        self.allowed = set(pool)
        self.seen = set()

    def request(self, indices):
        ids = list(indices)
        check(len(ids) == len(set(ids)) and set(ids) <= self.allowed
              and not self.seen.intersection(ids), "越权请求或重复请求评分")
        self.seen.update(ids)
        return self._source[ids].copy()


def experiment(d, x, tex, source, out):
    notes, events, predictions = [], [], []
    tic = time.perf_counter()
    total = 5*(len(SEEDS)*len(ARMS)+1)
    done = 0
    for fold in range(1, 6):
        pool = np.flatnonzero(d.fold.to_numpy() != fold)
        held = np.flatnonzero(d.fold.to_numpy() == fold)
        check(set(d.patient_id.iloc[pool]).isdisjoint(d.patient_id.iloc[held]), "患者重叠")
        # 只把池内的两张矩阵传给选择器。评估特征不进入标准化、近邻覆盖和名额计算。
        pid = pd.factorize(d.patient_id.iloc[pool], sort=True)[0]
        ukeys = texture_keys(tex, pool)
        sim = np.clip(ukeys[pool] @ ukeys[pool].T, -1., 1.)
        n = len(pool)
        base_ids = np.arange(n)
        local_ct = x[pool]
        # 策略的每一轮只记录选择；把患者评估推迟到整条轨迹完成之后。
        def evaluate(seed, arm, snapshots):
            global_idx = np.r_[pool, held]
            pids = pd.factorize(d.patient_id.iloc[global_idx], sort=True)[0]
            query = np.arange(n, len(global_idx))
            allkeys = ukeys[global_idx]
            similarities = np.clip(allkeys @ allkeys[:n].T, -1., 1.)
            for budget, bank, labels in snapshots:
                ct = fit_ct(x[global_idx], bank, labels)[query]
                ref = neighbors(similarities, pids, bank)[query]
                lab = np.full(n, np.nan)
                lab[bank] = labels
                vote = lab[ref].mean(axis=1)
                check(np.isfinite(vote).all() and (pool[ref] != held[:, None]).all(),
                      "评估参考库未完全标注")
                result = pd.DataFrame(dict(row=held, seed=seed, fold=fold, method=arm,
                         budget=budget, pool_n=n, annotated=len(bank), p_ct=ct, p_vote=vote,
                         p_fused=(ct+vote)*.5))
                for j in range(K):
                    result["ref"+str(j+1)] = pool[ref[:, j]]
                predictions.append(result)

        for seed in SEEDS:
            init = np.random.default_rng([seed, fold]).permutation(n)[:amount(n, 5)]
            for arm in ARMS:
                rng = np.random.default_rng([seed, fold, ARMS.index(arm), 1624])
                desk = RatingDesk(source, pool)
                known = np.full(n, np.nan)
                known[init] = desk.request(pool[init])
                bank = init.copy()
                for rank, ii in enumerate(init, 1):
                    events.append(dict(fold=fold, seed=seed, method=arm, step=0, rank=rank,
                                       row=int(pool[ii]), from_n=0, to_n=len(init), reason="initial"))
                snapshots = []
                step = 0
                for budget in BUDGETS:
                    while len(bank) < amount(n, budget):
                        step += 1
                        before = len(bank)
                        k = min(amount(n, 5), amount(n, budget)-before)
                        candidates = base_ids[np.isnan(known)]
                        check(set(pool[bank]) == desk.seen and len(bank) == len(desk.seen)
                              and np.isfinite(known[bank]).all(), "标签访问记录异常")
                        p = fit_ct(local_ct, bank, known[bank])
                        nb = neighbors(sim, pid, bank)
                        vote = known[nb].mean(axis=1)
                        selected = choose(arm, sim, pid, bank, candidates, nb, known, p, vote, k, rng)
                        chosen = np.asarray([a["local"] for a in selected])
                        check(len(np.unique(chosen)) == k and np.isin(chosen, candidates).all(),
                              "选样重复或不在未评分池")
                        for rank, (ii, record) in enumerate(zip(chosen, selected), 1):
                            flags = {key: val for key, val in record.items() if key not in ("pos", "local")}
                            events.append(dict(fold=fold, seed=seed, method=arm, step=step, rank=rank,
                                               row=int(pool[ii]), from_n=before, to_n=before+k,
                                               reason="diversity_fallback" if record["fallback"] else arm,
                                               ct_before=p[ii], vote_before=vote[ii], **flags))
                        # 整批确定后才揭示标签。
                        known[chosen] = desk.request(pool[chosen])
                        bank = np.r_[bank, chosen]
                    check(len(bank) == len(desk.seen) == amount(n, budget), "超支或少选")
                    snapshots.append((budget, bank.copy(), known[bank].copy()))
                    notes.append(dict(fold=fold, seed=seed, method=arm, budget=budget, pool_n=n,
                                      annotated=len(bank), annotated_patients=len(set(pid[bank])),
                                      eval_n=len(held), eval_patients=d.patient_id.iloc[held].nunique(),
                                      single_class=int(np.unique(known[bank]).size == 1),
                                      cross_patient_overlap=0))
                evaluate(seed, arm, snapshots)
                done += 1
                progress(f"[3/6] 第{fold}折 seed={seed} {arm}", done, total, tic)
        # 所有有限预算策略完成后，另做本折100%评分参考，绝不回传给前面的策略。
        full = RatingDesk(source, pool)
        evaluate(-1, "full", [(100, base_ids, full.request(pool))])
        done += 1
        progress(f"[3/6] 第{fold}折全标注参考", done, total, tic)
    pred = pd.concat(predictions, ignore_index=True)
    audit = pd.DataFrame(notes)
    events = pd.DataFrame(events)
    for frame in [pred, events]:
        for col in ["patient_id", "nodule_id"]:
            frame[col] = d[col].to_numpy()[frame.row]
    locked = save(out, "locked_predictions", pred)
    selections = save(out, "selection_history", events)
    save(out, "round_audit", audit)
    return {f.name: sha(f) for f in (locked, selections, out/"round_audit.csv")}


def reread(d, out, hashes):
    for name, digest in hashes.items():
        check(sha(out/name) == digest, "封存文件变化 "+name)
    pred, history, rounds = [pd.read_csv(out/name, encoding="utf-8-sig", float_precision="round_trip")
                             for name in ("locked_predictions.csv", "selection_history.csv", "round_audit.csv")]
    check(len(pred) == 589*(len(ARMS)*len(SEEDS)*len(BUDGETS)+1)
          and len(rounds) == 5*len(SEEDS)*len(ARMS)*len(BUDGETS)
          and not pred.duplicated(["seed","method","budget","row"]).any()
          and not history.duplicated(["fold","seed","method","row"]).any()
          and not rounds.duplicated(["fold","seed","method","budget"]).any(), "回读重复或缺行")
    for frame in [history, pred]:
        check(frame.row.between(0, len(d)-1).all(), "回读索引越界")
        for col in ["nodule_id", "patient_id"]:
            check(np.array_equal(frame[col], d[col].to_numpy()[frame.row]), "身份错误 "+col)
    check(np.array_equal(pred.fold, d.fold.to_numpy()[pred.row])
          and (history.fold.to_numpy() != d.fold.to_numpy()[history.row]).all()
          and pred[["p_ct", "p_vote", "p_fused"]].ge(0).all().all()
          and pred[["p_ct", "p_vote", "p_fused"]].le(1).all().all()
          and np.allclose(pred.p_fused, (pred.p_ct+pred.p_vote)*.5, atol=1e-12, rtol=0),
          "评估身份、概率或融合错误")
    pids = pd.factorize(d.patient_id)[0]
    groups = {key: g for key, g in history.groupby(["fold","seed","method"])}
    check(len(groups) == 5*len(SEEDS)*len(ARMS), "选样历史不全")
    for fold in range(1, 6):
        n = int((d.fold != fold).sum())
        for seed in SEEDS:
            sets = []
            for arm in ARMS:
                g = groups[fold, seed, arm]
                sets.append(tuple(g.loc[g.step == 0, "row"]))
                check(len(g) == amount(n, max(BUDGETS)) and len(sets[-1]) == amount(n, 5)
                      and g.to_n.is_monotonic_increasing, "增量预算异常")
            check(len(set(sets)) == 1, "四组起点不同")
    for (fold, seed, arm, b), g in pred.groupby(["fold", "seed", "method", "budget"]):
        pool = np.flatnonzero(d.fold.to_numpy() != fold)
        check(set(g.row) == set(np.flatnonzero(d.fold.to_numpy() == fold)), "折内评估不完整")
        if arm == "full":
            check(seed == -1 and b == 100, "全标注参考键异常")
            bank = pool
        else:
            check(b in BUDGETS and arm in ARMS and seed in SEEDS, "未登记策略")
            h = groups[fold, seed, arm]
            bank = h.loc[h.to_n <= amount(len(pool), b), "row"].to_numpy()
        check(len(bank) == amount(len(pool), b) and g.annotated.eq(len(bank)).all()
              and set(pids[bank]).isdisjoint(pids[g.row]), "预算或患者隔离回读错误")
        ref = g[["ref"+str(j) for j in range(1,K+1)]].to_numpy(dtype=int)
        check(np.isin(ref, bank).all() and (pids[ref] != pids[g.row, None]).all()
              and (np.diff(np.sort(pids[ref], axis=1), axis=1) > 0).all(),
              "评估近邻含未标注病例或患者重复")
    return pred, history, rounds


def score_predictions(pred, y):
    ref = pred[["ref"+str(j) for j in range(1,K+1)]].to_numpy(int)
    check(np.allclose(y[ref].mean(axis=1), pred.p_vote, rtol=0, atol=1e-12), "近邻投票复算异常")
    pred["label"] = y[pred.row.to_numpy()]
    rows = []
    for (seed, arm, b), g in pred.groupby(["seed", "method", "budget"]):
        check(len(g) == 589 and g.patient_id.nunique() == 370, "折外覆盖不完整")
        gt = g.label.to_numpy()
        ct = (g.p_ct.to_numpy() >= .5) == gt
        for model in ("ct", "vote", "fused"):
            p = g["p_"+model].to_numpy()
            ok = (p >= .5) == gt
            rows.append(dict(seed=seed, method=arm, budget=b, model=model, n=len(g),
                   patients=g.patient_id.nunique(), auc=roc_auc_score(gt, p),
                   average_precision=average_precision_score(gt, p), brier=np.mean((p-gt)**2),
                   accuracy=ok.mean(), f1_macro=f1_score(gt, p >= .5, average="macro"),
                   corrected=int((ok & ~ct).sum()), harmed=int((~ok & ct).sum()),
                   net=int(ok.sum()-ct.sum())))
    raw = pd.DataFrame(rows)
    summary = raw.groupby(["model", "budget", "method"])[
        ["auc","brier","accuracy","f1_macro","average_precision","corrected","harmed","net"]
    ].agg(["mean","std"])
    summary.columns = ["_".join(c) for c in summary.columns]
    return raw, summary.reset_index()


def learning_curves(raw):
    results = []
    for (model, arm, seed), g in raw[raw.method != "full"].groupby(["model","method","seed"]):
        g = g.sort_values("budget")
        check(tuple(g.budget) == BUDGETS, "预算点丢失")
        dx = np.diff(g.budget.to_numpy())
        def area(col):
            vals = g[col].to_numpy()
            return np.average((vals[1:]+vals[:-1])/2, weights=dx)
        results.append(dict(model=model, method=arm, seed=seed, aulc_auc=area("auc"),
                            aulc_brier=area("brier"), aulc_acc=area("accuracy")))
    return pd.DataFrame(results)

def paired(pred, curves):
    # 同一患者所有结节始终一起重采样；先对同一个结节跨种子平均损失。
    rng = np.random.default_rng(1624)
    unique, pos = np.unique(pred.patient_id.to_numpy(), return_inverse=True)
    by_row = np.zeros(589, dtype=int)
    by_row[pred.row.to_numpy()] = pos
    count = np.bincount(by_row)
    draws = rng.multinomial(len(unique), np.ones(len(unique))/len(unique), size=NBOOT)
    denom = draws @ count
    s = pred[pred.method != "full"].copy()
    s["loss"] = (s.p_fused-s.label)**2
    s["right"] = ((s.p_fused >= .5) == s.label).astype(int)
    records = []
    for ref in ARMS[:-1]:
        for metric in ("loss", "right"):
            def mat(arm):
                return s[s.method == arm].groupby(["row","budget"])[metric].mean().unstack().loc[
                    np.arange(589), list(BUDGETS)].to_numpy()
            gains = mat("utility")-mat(ref)
            if metric == "loss":
                gains = -gains
            avg = np.average((gains[:, 1:]+gains[:, :-1])*.5, axis=1, weights=np.diff(BUDGETS))
            for name, effect in [(str(b), gains[:, i]) for i, b in enumerate(BUDGETS)]+[("AULC", avg)]:
                patient_sum = np.bincount(by_row, weights=effect)
                low, high = np.quantile((draws @ patient_sum)/denom, [.025,.975])
                is_main = name == "AULC" and metric == "loss" and ref == "uncertainty"
                records.append(dict(budget=name, candidate="utility", reference=ref,
                    metric="brier_gain" if metric == "loss" else "accuracy_gain",
                    role="primary" if is_main else "exploratory", estimate=effect.mean(),
                    ci_low=low, ci_high=high, patients=len(unique), draws=NBOOT))
                if metric == "loss" and name == "AULC":
                    comp = curves[curves.model == "fused"].pivot(index="seed", columns="method",
                                                                 values="aulc_brier")
                    delta = comp[ref]-comp.utility
                    check(np.isclose(delta.mean(), effect.mean(), rtol=0, atol=1e-12), "曲线面积不符")
                    records[-1].update(seed_wins=int((delta > 0).sum()), seeds=len(SEEDS))
    return pd.DataFrame(records)


def draw(out, summary):
    fig, axes = plt.subplots(1, 2, constrained_layout=True, figsize=(11, 4.7))
    data = summary[summary.model == "fused"]
    for ax, metric in zip(axes, ["auc", "brier"]):
        for arm, color in zip(ARMS, ["#68747b", "#dd892d", "#5176bd", "#00836f"]):
            line = data[data.method == arm].sort_values("budget")
            ax.errorbar(line.budget, line[metric+"_mean"], yerr=line[metric+"_std"],
                        marker="o", color=color, label=arm, capsize=3)
        ax.axhline(data.loc[data.method=="full", metric+"_mean"].item(), ls="--",
                   color="black", label="100% reference")
        ax.set_xticks(BUDGETS)
        ax.set_xlabel("Rated nodules in training pool (%)")
        ax.set_ylabel("ROC AUC (higher is better)" if metric=="auc" else "Brier (lower is better)")
        ax.grid(alpha=.2)
    axes[0].legend(fontsize=8)
    fig.suptitle("Patient-held-out CT + texture retrieval | mean and SD across starting seeds")
    fig.savefig(out/"learning_curves.png", dpi=180)
    plt.close(fig)


def independent_check(out, source, meta, frozen):
    for name, val in frozen.items():
        check(sha(out/name) == val, "封存文件变化 "+name)
    p = pd.read_csv(out/"oof_predictions.csv", float_precision="round_trip")
    check(np.array_equal(source[p.row], p.label), "回读标签不同")
    tab = pd.read_csv(out/"metrics_by_seed.csv", float_precision="round_trip").set_index(
        ["seed","method","budget","model"])
    check(tab.index.is_unique and len(tab) == 3*(len(SEEDS)*len(ARMS)*len(BUDGETS)+1),
          "指标表行数异常")
    for key, g in p.groupby(["seed","method","budget"]):
        y = g.label.to_numpy()
        for branch in ("ct", "vote", "fused"):
            h = g["p_"+branch].to_numpy()
            row = tab.loc[key+(branch,)]
            # 用秩和重新算 ROC AUC，含相同分值的平均秩。
            n1 = int(y.sum())
            auc = (pd.Series(h).rank()[y == 1].sum()-n1*(n1+1)/2)/(n1*(len(y)-n1))
            check(abs(auc-row.auc) < 1e-10 and abs(((h-y)**2).mean()-row.brier) < 1e-10
                  and abs(((h >= .5)==y).mean()-row.accuracy) < 1e-10, "AUC/Brier/准确率复算失败")
    primary = pd.read_csv(out/"primary_comparison.csv")
    check(len(primary) == 1 and primary.iloc[0].role == "primary"
          and primary.iloc[0].ci_low <= primary.iloc[0].ci_high, "主比较异常")
    scores = pd.read_csv(out/"summary.csv")
    check(len(scores) == 3*(len(ARMS)*len(BUDGETS)+1), "汇总行数异常")
    def area(arm):
        t = scores[(scores.model=="fused") & (scores.method==arm)].sort_values("budget")
        vals = t.brier_mean.to_numpy()
        return np.average((vals[:-1]+vals[1:])*.5, weights=np.diff(t.budget.to_numpy()))
    check(abs(area("uncertainty")-area("utility")-primary.iloc[0].estimate) < 1e-10,
          "主比较与曲线不符")
    check(plt.imread(out/"learning_curves.png").size > 0, "无法回读曲线")
    for src, value in meta["input_sha256"].items():
        check(sha(Path(src)) == value, "输入变化 "+src)
    return primary.iloc[0], scores


def main():
    out = OUTPUT/datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    out.mkdir(parents=True, exist_ok=False)
    print("Step16 有限评分模拟，预计 1～6 分钟，取决于磁盘和 CPU。结果目录", out, flush=True)
    meta = dict(status="running", experiment="Step16", script_sha256=sha(Path(__file__)),
                input_sha256={}, validation_used=False, test_used=False,
                pretrained_ct_used=False, python=sys.version, numpy=np.__version__,
                pandas=pd.__version__, sklearn=sklearn.__version__,
                scope="Exploratory training split only; known localization, masks and binary cohort eligibility",
                limitation="Patient bootstrap conditional on predictions, not on model refitting or policy search")
    report = out/"audit.json"
    dump(report, meta)
    try:
        log("[1/6] 核对训练集成员和纹理指纹，锁定选样方案")
        d, features = load_manifest(meta)
        plan = dict(seeds=SEEDS, folds=5, split_seed=42, budgets=BUDGETS, initial_pct=5,
            unit="one consensus rating per nodule; imaging and masks available before querying",
            selection=ARMS, maximum_batch_pct=5, main="normalized Brier AULC(uncertainty) minus AULC(utility)",
            range_pct=[10, 60], model="fixed raw HU descriptors + logistic regression C=.01",
            fusion="0.5 CT + 0.5 texture vote; 5 distinct patients, same patient excluded",
            utility="conflict-targeted counterfactual local Brier proxy, weights=positive cosine/2",
            fallback="texture farthest first if no uncovered positive utility",
            uncertainty="paired patient percentile interval on seed-averaged losses; fixed trajectories",
            script_sha256=meta["script_sha256"])
        dump(out/"protocol.json", plan)
        save(out, "patient_folds", d[["patient_id", "fold"]].drop_duplicates())
        save(out, "train_membership", d[["patient_id","nodule_id","fold"]].assign(row=d.index))
        fixed = {name:sha(out/name) for name in ("protocol.json","patient_folds.csv","train_membership.csv")}
        x = ct_features(d)
        source = oracle(d, Path(meta["train_file"]))
        log("[3/6] 开始模拟四种策略；仅查询池内选中病例的评分")
        fixed.update(experiment(d, x, features, source, out))
        dump(out/"prediction_lock.json", fixed)
        log("[4/6] 回读已封存轨迹，核对每轮预算、初始集和五位参考患者")
        pred, history, rounds = reread(d, out, fixed)
        log("[5/6] 独立计分、学习曲线、患者配对抽样，预计 2～15 秒")
        raw, summary = score_predictions(pred, source)
        curves = learning_curves(raw)
        contrasts = paired(pred, curves)
        fallback = history[(history.method=="utility") & (history.step>0)].groupby(
            ["fold","seed"]).agg(selections=("row","size"), fallback_rate=("fallback","mean"),
                                 mean_conflicts=("conflict_pool","mean"),
                                 mean_proxy_gain=("proxy_brier_gain","mean")).reset_index()
        for name, frame in dict(oof_predictions=pred, metrics_by_seed=raw, summary=summary,
                learning_area_by_seed=curves, paired_comparisons=contrasts,
                primary_comparison=contrasts[contrasts.role=="primary"],
                utility_diagnostics=fallback).items():
            save(out, name, frame)
        draw(out, summary)
        log("[6/6] 回读概率、复算 AUC、Brier、预算与主比较")
        r, table = independent_check(out, source, meta, fixed)
        check(sha(Path(__file__)) == meta["script_sha256"], "脚本运行期间发生更改")
        meta.update(status="passed", trajectories=5*len(ARMS)*len(SEEDS), total_predictions=len(pred),
                    matched_start=True, same_budget=True, neighbor_patient_overlap=0,
                    single_class_snapshots=int(rounds.single_class.sum()),
                    fallback_rate=float(fallback.fallback_rate.mean()),
                    elapsed_seconds=time.perf_counter()-START,
                    output_sha256={f.name: sha(f) for f in out.iterdir() if f.is_file() and f != report})
        dump(report, meta)
        print("\n融合模型，5 个种子均值；full 仅作全标注参考")
        print(table.loc[table.model=="fused", ["budget","method","auc_mean","brier_mean",
              "accuracy_mean","net_mean"]].round(5).to_string(index=False))
        print("\n主比较：不确定性组减预计收益组，归一化 Brier 曲线面积，正值支持预计收益组")
        print(f"{r.estimate:+.6f}  患者配对 95% CI [{r.ci_low:+.6f}, {r.ci_high:+.6f}]"
              f"  方向有利种子 {int(r.seed_wins)}/{len(SEEDS)}")
        print(f"预计收益组回退多样性采样比例 {meta['fallback_rate']:.1%}")
        log("审核通过，结果目录 "+str(out))
    except Exception as exc:
        meta.update(status="failed", error=str(exc), traceback=traceback.format_exc(),
                    elapsed_seconds=time.perf_counter()-START)
        dump(report, meta)
        print("审核失败，详见", report, flush=True)
        raise


if __name__ == "__main__":
    main()
