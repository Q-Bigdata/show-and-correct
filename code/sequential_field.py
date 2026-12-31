"""Field test on a sequential platform: the online experiment of Simoiu, Sumanth, Mysore and Goel (2019).

Participants answered open-ended estimation questions one at a time.  Each participant was
randomized to a control condition (no social information) or to one of three display conditions:
"Consensus" (the median of all earlier answers to the question in the same condition),
"Most recent" (the three most recent answers) or "Most confident" (the three earlier answers with the
highest self-reported confidence).  The first three answers in a display condition saw no display.
The displayed values are recorded for every answer (field `cues`).  This is a post-fed,
show-then-elicit platform with an exposure log and a randomized hidden arm.

Data: https://github.com/stanford-policylab/wisdom-of-crowds (data/original/*.csv.zip),
commit 7493738b56016d302d332efa672c6f5a0ccd0cef (MIT licence).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ARMS = ["Consensus", "Most recent", "Most confident"]
TAGS = {"Consensus": "cons", "Most recent": "rec", "Most confident": "conf"}
BINS = [(3, 5), (6, 10), (11, 20), (21, 40), (41, 80), (81, 10 ** 6)]
ESTS = ["HIDE", "SHOW", "SCR", "SCC", "SCI", "SCK", "SCB"]


def _put(NUM, k, v, nd=4):
    # Store floating estimates to 12 decimal places before display formatting.
    if isinstance(v, (float, np.floating)):
        v = round(float(v), 12)
    elif isinstance(v, (np.integer,)):
        v = int(v)
    NUM[k] = v


# ----------------------------------------------------------------------------- data
def parse_list(c):
    if not isinstance(c, str) or "enough" in c.lower():
        return None
    try:
        v = [float(x) for x in json.loads(c)]
    except (ValueError, TypeError, json.JSONDecodeError):
        return None
    v = [x for x in v if x > 0]
    return v or None


def parse_cue(c, arm, how="geo"):
    """Scalar summary of what an arrival saw: the displayed median (Consensus) or the geometric
    mean / median of the three listed answers (other arms).  NaN when nothing was displayed."""
    if not isinstance(c, str):
        return np.nan
    c = c.strip()
    if "enough" in c.lower() or c in ("NA", ""):
        return np.nan
    if arm == "Consensus":
        try:
            return float(c.strip('"'))
        except ValueError:
            return np.nan
    v = parse_list(c)
    if v is None:
        return np.nan
    return float(np.exp(np.mean(np.log(v)))) if how == "geo" else float(np.median(v))


def load(folder):
    a = pd.read_csv(Path(folder) / "answers" / "answers.csv", low_memory=False)
    t = pd.read_csv(Path(folder) / "tasks" / "tasks.csv")
    u = pd.read_csv(Path(folder) / "users" / "users.csv")
    dm = pd.read_csv(Path(folder) / "domains" / "domains.csv")
    a = (a.merge(u[["user_id", "experimental_condition"]], on="user_id")
         .merge(t[["task_id", "domain_id", "correct_answer"]], on="task_id")
         .merge(dm[["domain_id", "answer_type", "domain_name"]], on="domain_id"))
    oe = a[a.answer_type == "open-ended"].copy()
    oe["ans"] = pd.to_numeric(oe.answer, errors="coerce")
    oe["truth"] = pd.to_numeric(oe.correct_answer, errors="coerce")
    oe["et"] = pd.to_datetime(oe.end_time)
    return oe


def check_display(oe, NUM):
    """Share of Consensus displays equal to the median of the earlier answers in the same condition
    (ordered by submission time): the display rule is reconstructible from the ordered posts."""
    c = oe[oe.experimental_condition == "Consensus"].sort_values(["task_id", "et"])
    hit = tot = 0
    for _, g in c.groupby("task_id"):
        prev = []
        for a, cue in zip(g.ans.values, g.cues.values):
            cv = parse_cue(cue, "Consensus")
            if not np.isnan(cv) and len(prev) >= 3:
                tot += 1
                hit += bool(np.isclose(np.median(prev), cv))
            if not np.isnan(a):
                prev.append(a)
    _put(NUM, "woc_display_rule_n", tot); _put(NUM, "woc_display_rule_match", hit / tot)


def prepare(oe, NUM):
    _put(NUM, "woc_rows_openended", len(oe)); _put(NUM, "woc_tasks_openended", oe.task_id.nunique())
    _put(NUM, "woc_domains_openended", oe.domain_id.nunique())
    _put(NUM, "woc_users", oe.user_id.nunique())
    # arrival order within question and condition, counted over all earlier non-missing answers
    oe = oe.sort_values(["task_id", "experimental_condition", "et"]).copy()
    nn = oe.ans.notna().astype(int)
    oe["k"] = nn.groupby([oe.task_id, oe.experimental_condition]).cumsum() - nn
    oe = oe[oe.truth > 0].copy()
    _put(NUM, "woc_tasks_truthpos", oe.task_id.nunique())
    ok = oe.ans.notna() & (oe.ans > 0)
    med = oe[ok].groupby("task_id").ans.median()
    oe["med"] = oe.task_id.map(med)
    ok &= (oe.ans <= 10 * oe.med) & (oe.ans >= oe.med / 10)
    _put(NUM, "woc_rows_kept_share", ok[oe.ans.notna()].mean())
    oe = oe[ok].copy()
    oe["ly"] = np.log(oe.ans)
    for how, col in (("geo", "cue"), ("med", "cue_med")):
        v = np.full(len(oe), np.nan)
        for arm in ARMS:
            m = (oe.experimental_condition == arm).values
            v[m] = [parse_cue(c, arm, how) for c in oe.cues.values[m]]
        oe[col] = v
    oe["exposed"] = oe.cue.notna() & (oe.cue > 0)
    oe["ld"] = np.where(oe.exposed, np.log(oe.cue.where(oe.cue > 0)), oe.ly)
    oe["ld_med"] = np.where(oe.exposed & (oe.cue_med > 0), np.log(oe.cue_med.where(oe.cue_med > 0)), oe.ly)
    oe["copied"] = oe.exposed & np.isclose(oe.ans, oe.cue)
    oe["bin"] = -1
    for j, (lo, hi) in enumerate(BINS):
        oe.loc[oe.exposed & (oe.k >= lo) & (oe.k <= hi), "bin"] = j
    return oe


# ----------------------------------------------------------------------------- task statistics
def task_stats(oe, arm, dcol="ld", min_n=20):
    """Per-question sufficient statistics for every estimator and for the bootstrap."""
    ctl = oe[oe.experimental_condition == "Control"].groupby("task_id").agg(
        nH=("ly", "size"), msH=("ly", "mean"), sdH=("ly", "std"),
        lth=("truth", lambda v: np.log(v.iloc[0])), domain=("domain_id", "first"), dname=("domain_name", "first"))
    g = oe[oe.experimental_condition == arm].join(ctl[["msH", "sdH"]], on="task_id", how="inner")
    g = g.assign(zy=(g.ly - g.msH) / g.sdH, zd=(g[dcol] - g.msH) / g.sdH, gap=g.ly - g[dcol])
    sh = g.groupby("task_id").agg(nC=("ly", "size"), my=("ly", "mean"), md=(dcol, "mean"),
                                  exp_share=("exposed", "mean"), copy_share=("copied", "mean"),
                                  sum_unexp=("ly", lambda v: 0.0))
    sh["sum_unexp"] = g[~g.exposed].groupby("task_id").ly.sum()
    sh["sum_unexp"] = sh.sum_unexp.fillna(0.0)
    T = ctl.join(sh, how="inner")
    keep = (T.nH >= min_n) & (T.nC >= min_n) & (T.sdH > 0)
    T = T[keep].copy()
    gx = g[g.exposed & g.task_id.isin(T.index)]
    nb = len(BINS)
    for j in range(-1, nb):
        sel = gx if j == -1 else gx[gx.bin == j]
        suf = "all" if j == -1 else str(j)
        agg = sel.groupby("task_id").agg(n=("ly", "size"), sld=(dcol, "sum"), sgap=("gap", "sum"))
        agg["xy"] = (sel.zy * sel.zd).groupby(sel.task_id).sum()
        agg["xx"] = (sel.zd ** 2).groupby(sel.task_id).sum()
        for c in ["n", "sld", "sgap", "xy", "xx"]:
            T[f"{c}_{suf}"] = agg[c].reindex(T.index).fillna(0.0)
    T["D"] = (T.my - T.md) / T.sdH
    T["Dl"] = (T.msH - T.md) / T.sdH
    return T.reset_index()


def fit_params(T, w=None):
    """Calibrate on the questions in T (weights w for bootstrap draws)."""
    w = np.ones(len(T)) if w is None else w
    aC = (w * T.D * T.Dl).sum() / (w * T.Dl ** 2).sum()
    uR = max(1.0, (w * T.D * T.Dl).sum() / (w * T.D ** 2).sum())
    aI = 1 - (w * T.xy_all).sum() / (w * T.xx_all).sum()
    aK = []
    for j in range(len(BINS)):
        xx = (w * T[f"xx_{j}"]).sum()
        aK.append(1 - (w * T[f"xy_{j}"]).sum() / xx if xx > 0 else aI)
    return dict(aC=aC, uR=uR, aI=aI, aK=np.array(aK))


def predict(T, p, alpha_transport):
    out = {"HIDE": T.msH.values, "SHOW": T.my.values}
    out["SCR"] = (T.md + p["uR"] * (T.my - T.md)).values
    out["SCC"] = (T.md + (T.my - T.md) / p["aC"]).values
    out["SCB"] = (T.md + (T.my - T.md) / alpha_transport).values
    out["SCI"] = ((T.sum_unexp + T.sld_all + T.sgap_all / p["aI"]) / T.nC).values
    tot = T.sum_unexp.values.copy()
    for j in range(len(BINS)):
        tot = tot + T[f"sld_{j}"].values + T[f"sgap_{j}"].values / p["aK"][j]
    out["SCK"] = tot / T.nC.values
    return out


def score(T, pred, w=None):
    w = np.ones(len(T)) if w is None else w
    r = {}
    for e, v in pred.items():
        rec = (v - T.msH.values) / T.sdH.values
        z = (v - T.lth.values) / T.sdH.values
        r[e] = (np.sqrt(np.average(rec ** 2, weights=w)), np.average(z ** 2, weights=w), np.average(rec ** 2, weights=w))
    floor = np.average(1 / T.nC.values + 1 / T.nH.values, weights=w)
    return r, floor


def crossfit(T, alpha_transport, domains=None, w_dom=None):
    """Leave-one-domain-out predictions.  With w_dom (bootstrap multiplicities by domain) the training
    sets are weighted by those multiplicities and each held-out domain's questions get its weight."""
    doms = sorted(T.domain.unique()) if domains is None else domains
    preds = {e: np.full(len(T), np.nan) for e in ESTS}
    params = []
    for d in doms:
        te = (T.domain == d).values
        if w_dom is not None and w_dom.get(d, 0) == 0:
            continue
        wtr = None if w_dom is None else T.domain.map(lambda x: w_dom.get(x, 0) if x != d else 0).values.astype(float)
        tr = ~te if w_dom is None else wtr > 0
        p = fit_params(T[tr], None if w_dom is None else wtr[tr])
        params.append(p)
        pr = predict(T[te], p, alpha_transport)
        for e in ESTS:
            preds[e][te] = pr[e]
    return preds, params


def evaluate(oe, NUM, alpha_transport, B=2000, seed=20261226):
    rng = np.random.default_rng(seed)
    rows, curves, alpha_rows = [], [], []
    for arm in ARMS:
        tag = TAGS[arm]
        for dcol in (["ld"] if arm == "Consensus" else ["ld", "ld_med"]):
            sfx = "" if dcol == "ld" else "_med"
            T = task_stats(oe, arm, dcol)
            g = oe[(oe.experimental_condition == arm) & oe.task_id.isin(T.task_id)]
            pre = f"woc_{tag}{sfx}"
            _put(NUM, f"{pre}_tasks", len(T)); _put(NUM, f"{pre}_domains", T.domain.nunique())
            _put(NUM, f"{pre}_rows", len(g)); _put(NUM, f"{pre}_ctl_rows", int(T.nH.sum()))
            _put(NUM, f"{pre}_nC_mean", T.nC.mean()); _put(NUM, f"{pre}_nH_mean", T.nH.mean())
            _put(NUM, f"{pre}_exp_share", g.exposed.mean())
            _put(NUM, f"{pre}_copy_share", g[g.exposed].copied.mean())
            _put(NUM, f"{pre}_Delta_rms", np.sqrt((T.Dl ** 2).mean()))
            _put(NUM, f"{pre}_D_rms", np.sqrt((T.D ** 2).mean()))
            _put(NUM, f"{pre}_floor", np.sqrt((1 / T.nC + 1 / T.nH).mean()))
            pall = fit_params(T)
            for k, v in pall.items():
                if k != "aK":
                    _put(NUM, f"{pre}_{k}_all", v)
            for j, (lo, hi) in enumerate(BINS):
                gb = g[g.bin == j]
                _put(NUM, f"{pre}_aK{j}_all", pall["aK"][j])
                _put(NUM, f"{pre}_copy_k{j}", gb.copied.mean()); _put(NUM, f"{pre}_n_k{j}", len(gb))
                alpha_rows.append(dict(arm=arm, display=dcol, bin=j, k_lo=lo, k_hi=hi, n=len(gb),
                                       alpha=pall["aK"][j], copy=gb.copied.mean()))
            # domain-level cross-fitting
            preds, params = crossfit(T, alpha_transport)
            for k in ["aC", "uR", "aI"]:
                vals = [p[k] for p in params]
                _put(NUM, f"{pre}_{k}_cf_min", min(vals)); _put(NUM, f"{pre}_{k}_cf_max", max(vals))
            sc, floor = score(T, preds)
            _put(NUM, f"{pre}_floor2", floor)
            for e in ESTS:
                rec, mse, rec2 = sc[e]
                _put(NUM, f"{pre}_{e}_rec", rec); _put(NUM, f"{pre}_{e}_mse", mse)
                _put(NUM, f"{pre}_{e}_excess", rec2 - floor)
                rows.append(dict(arm=arm, display=dcol, est=e, rec_rms=rec, excess=rec2 - floor if e != "HIDE" else np.nan,
                                 mse=mse, tasks=len(T)))
            if arm == "Consensus":
                for kap in np.round(np.arange(-0.5, 4.51, 0.05), 2):
                    v = T.my + kap * (T.my - T.md)
                    curves.append(dict(kappa=kap, rec=np.sqrt((((v - T.msH) / T.sdH) ** 2).mean()),
                                       mse=(((v - T.lth) / T.sdH) ** 2).mean()))
            # domain-cluster bootstrap with refit of every calibrated estimator
            if B > 0:
                doms = sorted(T.domain.unique())
                draws = {e: [] for e in ESTS}
                pdraws = []
                for _ in range(B):
                    dr = rng.choice(doms, len(doms))
                    u, cnt = np.unique(dr, return_counts=True)
                    w_dom = dict(zip(u, cnt))
                    if len(u) < 2:
                        continue
                    pb, _ = crossfit(T, alpha_transport, domains=list(u), w_dom=w_dom)
                    wq = T.domain.map(lambda x: w_dom.get(x, 0)).values.astype(float)
                    pf = fit_params(T[wq > 0], wq[wq > 0])
                    pdraws.append([pf["aC"], pf["uR"], pf["aI"]] + list(pf["aK"]))
                    m = wq > 0
                    sb, fb = score(T[m], {e: pb[e][m] for e in ESTS}, wq[m])
                    for e in ESTS:
                        draws[e].append((sb[e][0], sb[e][1], sb[e][2] - fb))
                A = {e: np.array(draws[e]) for e in ESTS}
                PB = np.array(pdraws)
                for i, nm in enumerate(["aC", "uR", "aI"] + [f"aK{j}" for j in range(len(BINS))]):
                    _put(NUM, f"{pre}_{nm}_lo", np.percentile(PB[:, i], 2.5))
                    _put(NUM, f"{pre}_{nm}_hi", np.percentile(PB[:, i], 97.5))
                for e in ESTS:
                    for i, nm in enumerate(["rec", "mse", "excess"]):
                        if e == "HIDE" and nm != "mse":
                            continue
                        _put(NUM, f"{pre}_{e}_{nm}_lo", np.percentile(A[e][:, i], 2.5))
                        _put(NUM, f"{pre}_{e}_{nm}_hi", np.percentile(A[e][:, i], 97.5))
                    for base in ["SHOW", "HIDE"]:
                        if e == base:
                            continue
                        for i, nm in enumerate(["rec", "mse", "excess"]):
                            if base == "HIDE" and nm != "mse":
                                continue
                            dd = A[e][:, i] - A[base][:, i]
                            _put(NUM, f"{pre}_d_{e}_{base}_{nm}", NUM[f"{pre}_{e}_{nm}"] - NUM[f"{pre}_{base}_{nm}"])
                            _put(NUM, f"{pre}_d_{e}_{base}_{nm}_lo", np.percentile(dd, 2.5))
                            _put(NUM, f"{pre}_d_{e}_{base}_{nm}_hi", np.percentile(dd, 97.5))
                    if e not in ("HIDE", "SHOW"):
                        rem = 1 - A[e][:, 2] / A["SHOW"][:, 2]
                        _put(NUM, f"{pre}_{e}_removed", 1 - NUM[f"{pre}_{e}_excess"] / NUM[f"{pre}_SHOW_excess"])
                        _put(NUM, f"{pre}_{e}_removed_lo", np.percentile(rem, 2.5))
                        _put(NUM, f"{pre}_{e}_removed_hi", np.percentile(rem, 97.5))
    return pd.DataFrame(rows), pd.DataFrame(curves), pd.DataFrame(alpha_rows)


def write_table(R, NUM, path):
    """LaTeX table of the field test (Consensus arm in the main text; other arms in the EC)."""
    lab = {"SHOW": "Show (mean of posts)", "SCR": "SC-R (reconstruction dial)", "SCC": "SC-C (crowd slope)",
           "SCI": "SC-I (individual slope, one weight)", "SCK": "SC-K (individual slope by display size)",
           "SCB": "SC-B (weight transported from Becker et al.)", "HIDE": "Hide (control arm)"}
    f = lambda v, nd=3: "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"  # noqa: E731
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         r" & Reconstruction & Excess over & Removed share & Truth \\",
         r"Estimator & RMS error & sampling floor & of Show's excess & MSE \\", r"\midrule"]
    pre = "woc_cons"
    for e in ["HIDE", "SHOW", "SCR", "SCK", "SCI", "SCB", "SCC"]:
        rec = "0 (benchmark)" if e == "HIDE" else f(NUM[f"{pre}_{e}_rec"])
        exc = "--" if e == "HIDE" else f(NUM[f"{pre}_{e}_excess"])
        rem = "--" if e in ("HIDE", "SHOW") else (f(NUM[f"{pre}_{e}_removed"], 2) + " [" + f(NUM.get(f"{pre}_{e}_removed_lo"), 2)
                                                  + ", " + f(NUM.get(f"{pre}_{e}_removed_hi"), 2) + "]")
        mse = f(NUM[f"{pre}_{e}_mse"])
        L.append(f"{lab[e]} & {rec} & {exc} & {rem} & {mse} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")


def placebo_floor(oe, NUM, splits=200, seed=20261226):
    """Split the control arm's participants at random into two halves and measure the excess of one
    half's question means over the other's beyond the sampling floor 1/nA + 1/nB (control-SD units).
    Under no influence and correct floor this is zero; it checks the floor used for the display arms."""
    rng = np.random.default_rng(seed)
    c = oe[oe.experimental_condition == "Control"]
    users = c.user_id.unique()
    sd = c.groupby("task_id").ly.std()
    out = []
    for _ in range(splits):
        half = set(rng.choice(users, len(users) // 2, replace=False))
        a = c.user_id.isin(half)
        g = c.assign(h=a.values).groupby(["task_id", "h"]).ly.agg(["mean", "size"]).unstack()
        g = g.dropna()
        g = g[(g[("size", True)] >= 20) & (g[("size", False)] >= 20)]
        z = (g[("mean", True)] - g[("mean", False)]) / sd.reindex(g.index)
        out.append((z ** 2).mean() - (1 / g[("size", True)] + 1 / g[("size", False)]).mean())
    out = np.array(out)
    _put(NUM, "woc_placebo_excess_mean", out.mean()); _put(NUM, "woc_placebo_excess_lo", np.percentile(out, 2.5))
    _put(NUM, "woc_placebo_excess_hi", np.percentile(out, 97.5))
    return out


def run(folder, out_dir, NUM, alpha_transport, B=2000):
    import os
    os.makedirs(out_dir + "/tables_tex", exist_ok=True)
    raw = load(folder)
    check_display(raw, NUM)
    oe = prepare(raw, NUM)
    placebo_floor(oe, NUM)
    R, C, A = evaluate(oe, NUM, alpha_transport, B=B)
    R.to_csv(out_dir + "/field_results.csv", index=False)
    C.to_csv(out_dir + "/field_dial_curve.csv", index=False)
    A.to_csv(out_dir + "/field_alpha_by_size.csv", index=False)
    write_table(R, NUM, out_dir + "/tables_tex/tab5_field.tex")
    write_table_ec(R, NUM, out_dir + "/tables_tex/tabEC_field_arms.tex")
    return R, C, A


def write_table_ec(R, NUM, path):
    f = lambda v, nd=3: "--" if v is None or (isinstance(v, float) and (np.isnan(v) or abs(v) > 99)) else f"{v:.{nd}f}"  # noqa: E731
    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r"Arm & Display summary & Show & SC-R & SC-C & SC-I & SC-K & SC-B \\", r"\midrule"]
    for arm in ARMS:
        for dcol, nm in (("ld", "geometric mean"), ("ld_med", "median")):
            if arm == "Consensus" and dcol == "ld_med":
                continue
            nm = "displayed median" if arm == "Consensus" else nm
            g = R[(R.arm == arm) & (R.display == dcol)].set_index("est")
            vals = " & ".join(f(g.loc[e, "excess"]) for e in ["SHOW", "SCR", "SCC", "SCI", "SCK", "SCB"])
            L.append(f"{arm} & {nm} & {vals} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(path, "w").write("\n".join(L) + "\n")
