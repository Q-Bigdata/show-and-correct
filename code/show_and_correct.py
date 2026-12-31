#!/usr/bin/env python3
"""Network and laboratory analyses, theoretical checks and replay functions.

Run python code/run_all.py --data data --out output from the repository root.
See README.md for the harmonized inputs, original studies and file checks.
"""
import argparse
import json
import os
import time
import zlib

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import spearmanr, trim_mean
from sklearn.isotonic import IsotonicRegression

SEED = 20261226
NUM = {}

ARMS = ["Centralized", "Decentralized"]
TAG = {"Centralized": "cen", "Decentralized": "dec"}


# =============================================================================
# 0. Utilities
# =============================================================================
def put(key, val, nd=4):
    """Store floating estimates to 12 decimal places. The nd argument indicates the intended display precision."""
    if isinstance(val, (np.floating, float)):
        val = float(round(float(val), 12))
    elif isinstance(val, (np.integer,)):
        val = int(val)
    NUM[key] = val
    return val


def screen(df, cols, key, ref=None, f=10.0):
    """Keep rows whose value in each col is positive and within a factor f of
    the crowd median of `ref` (default: the column itself)."""
    ok = pd.Series(True, index=df.index)
    for c in cols:
        r = c if ref is None else ref
        med = df.groupby(key)[r].transform("median")
        ok &= df[c].notna() & (df[c] > 0) & (df[c] <= f * med) & (df[c] >= med / f)
    return ok


def wins(v, w=0.01):
    lo, hi = np.quantile(v, [w, 1 - w])
    return np.clip(v, lo, hi)


def pct(a, q):
    return float(np.percentile(a, q))


# =============================================================================
# 1. Data
# =============================================================================
def load_becker(path):
    b = pd.read_csv(path)
    b = b.rename(columns={"mean.neighbor.time1": "d1", "mean.neighbor.time2": "d2",
                          "response_1": "s", "response_2": "y2", "response_3": "y3"})
    b["G"] = b.network + "_" + b.group_number.astype(str)
    b["GT"] = b.G + "|" + b.task
    b["central"] = b.is_central.astype(str) == "True"
    return b


def add_vars(df):
    df = df.copy()
    df["x"] = (df.s - df.d1) / df.sd_pool
    df["r"] = (df.y2 - df.d1) / df.sd_pool
    with np.errstate(divide="ignore", invalid="ignore"):
        df["lx"] = np.log(df.s / df.d1)
        df["lr"] = np.log(df.y2 / df.d1)
        df["rat"] = np.where(df.x.abs() > 0.05, df.r / df.x, np.nan)
    return df


def prepare_becker(b):
    raw = b[b.network != "Solo"]
    cc = raw.dropna(subset=["s", "y2", "d1"]).copy()
    for arm in ARMS:
        t = TAG[arm]
        put(f"flow_{t}_rows_raw", int((raw.network == arm).sum()))
        put(f"flow_{t}_rows_cc", int((cc.network == arm).sum()))
        put(f"flow_{t}_crowds_raw", raw[raw.network == arm].GT.nunique())
        put(f"flow_{t}_crowds_cc", cc[cc.network == arm].GT.nunique())
        put(f"flow_{t}_groups", raw[raw.network == arm].G.nunique())
    put("flow_rows_raw", len(raw)); put("flow_rows_cc", len(cc))
    # which centralized crowd has no complete case at all
    lost = sorted(set(raw[raw.network == "Centralized"].GT) - set(cc[cc.network == "Centralized"].GT))
    put("flow_cen_crowds_lost_cc", len(lost))
    if lost:
        g = raw[raw.GT == lost[0]]
        put("flow_cen_lost_crowd_rows", len(g))
        put("flow_cen_lost_crowd_d1_missing", int(g.d1.isna().sum()))
        put("flow_cen_lost_crowd_y2_missing", int(g.y2.isna().sum()))
    # baseline screen (uses private answers: evaluation sample)
    okA = screen(cc, ["s", "y2"], "GT") & screen(cc, ["d1"], "GT", ref="y2")
    net = add_vars(cc[okA])
    for arm in ARMS:
        t = TAG[arm]
        put(f"flow_{t}_rows_excl", int(((~okA) & (cc.network == arm)).sum()))
        put(f"flow_{t}_rows", int((net.network == arm).sum()))
        put(f"flow_{t}_crowds", net[net.network == arm].GT.nunique())
        put(f"flow_{t}_subjects", net[net.network == arm].subject_id.nunique())
    put("becker_rows_excluded", int((~okA).sum()))
    put("becker_share_excluded", float((~okA).mean()))
    put("becker_rows", len(net)); put("becker_crowds", net.GT.nunique())
    put("becker_groups", net.G.nunique()); put("becker_tasks", net.task.nunique())
    put("becker_mean_crowd_size", net.groupby("GT").size().mean(), 2)
    put("becker_subjects", net.subject_id.nunique())
    # observable-only screen (posts and displays only)
    okO = screen(cc, ["y2"], "GT") & screen(cc, ["d1"], "GT", ref="y2")
    netO = add_vars(cc[okO])
    put("becker_rows_obs_screen", len(netO))
    # no screen at all (complete cases)
    netN = add_vars(cc)
    # control arm
    solo_cc = b[b.network == "Solo"].dropna(subset=["s", "y2"]).copy()
    solo = solo_cc[screen(solo_cc, ["s", "y2"], "GT")].copy()
    put("solo_rows", len(solo)); put("solo_crowds", solo.GT.nunique()); put("solo_groups", solo.G.nunique())
    # Logged star displays
    cen = b[(b.network == "Centralized")].dropna(subset=["d1"])
    same, eq_hub, hub_dev, n_hub = 0, 0, [], 0
    for gt, g in cen.groupby("GT"):
        per, hub = g[~g.central], g[g.central]
        same += int(per.d1.round(6).nunique() == 1)
        if len(hub) == 1 and pd.notna(hub.s.iloc[0]):
            n_hub += 1
            eq_hub += int(np.allclose(per.d1, hub.s.iloc[0]))
            hub_dev.append(abs(hub.d1.iloc[0] - g[~g.central].s.dropna().mean()))
    put("star_crowds_checked", cen.GT.nunique()); put("star_periphery_same_display", same)
    put("star_crowds_with_hub_answer", n_hub); put("star_periphery_sees_hub", eq_hub)
    put("star_hub_display_max_abs_dev", float(np.max(hub_dev)), 8)
    return net, netO, netN, solo


def crowd_table(df):
    """One row per crowd (group x question), in units of the question SD."""
    rows = []
    for gt, g in df.groupby("GT", sort=True):
        n = len(g); sd = g.sd_pool.iloc[0]
        ms, my, md = g.s.mean(), g.y2.mean(), g.d1.mean()
        arm = g.network.iloc[0]
        disp = md
        if arm == "Centralized":
            hub = g[g.central]
            per = g[~g.central]
            if len(hub) == 1 and len(per) > 0:
                h = float(np.median(per.d1)); t = float(hub.d1.iloc[0])
                disp = (h + (n - 1) * t) / n
            else:
                disp = np.nan
        rows.append(dict(GT=gt, G=g.G.iloc[0], network=arm, task=g.task.iloc[0], n=n, sd=sd,
                         truth=g.truth.iloc[0], ms=ms, my=my, md=md, D=(my - md) / sd, Dl=(ms - md) / sd,
                         vs=float(np.var(g.s / sd, ddof=1)), DISP=disp,
                         H=((n - 2) ** 2 / (n * (n - 1))) if arm == "Centralized" else 0.0))
    return pd.DataFrame(rows)


# =============================================================================
# 2. Response function and individual learning
# =============================================================================
def response_function(net, solo):
    rows = []
    put("alpha_ind_all", float((wins(net.x.values) * wins(net.r.values)).sum() / (wins(net.x.values) ** 2).sum()), 3)
    for nm, g in [("Pooled", net), ("Centralized", net[net.network == "Centralized"]),
                  ("Decentralized", net[net.network == "Decentralized"])]:
        m = sm.OLS(g.y2 / g.sd_pool, sm.add_constant(pd.DataFrame({"s": g.s / g.sd_pool, "d": g.d1 / g.sd_pool}))
                   ).fit(cov_type="cluster", cov_kwds={"groups": g.G})
        mr = sm.OLS((g.y2 - g.s) / g.sd_pool, sm.add_constant(pd.DataFrame({"g": (g.d1 - g.s) / g.sd_pool}))
                    ).fit(cov_type="cluster", cov_kwds={"groups": g.G})
        xw, rw = wins(g.x.values), wins(g.r.values)
        a = float((xw * rw).sum() / (xw * xw).sum())
        res = rw - a * xw
        tie = np.isclose(g.s, g.d1)
        rows.append(dict(sample=nm, n=len(g), crowds=g.GT.nunique(), groups=g.G.nunique(), alpha_ind=a,
                         b_s=m.params["s"], se_s=m.bse["s"], b_d=m.params["d"], se_d=m.bse["d"],
                         const=m.params["const"], se_const=m.bse["const"], r2=m.rsquared,
                         rev_b=mr.params["g"], rev_se=mr.bse["g"], rev_r2=mr.rsquared,
                         median_ratio=float(np.nanmedian(g.rat)),
                         share_stay=float(((g.y2 == g.s) & ~tie).mean()),
                         share_adopt=float((np.isclose(g.y2, g.d1) & ~tie).mean()),
                         share_tie=float(tie.mean()),
                         resid_sd=float(res.std()),
                         resid_sd_robust=float(np.subtract(*np.quantile(res, [.75, .25])) / 1.349)))
    T1 = pd.DataFrame(rows)
    for _, r in T1.iterrows():
        k = r["sample"].lower()
        for c in T1.columns:
            if c != "sample":
                put(f"rf_{k}_{c}", r[c], 3)
    put("rf_pooled_sum", T1.loc[0, "b_s"] + T1.loc[0, "b_d"], 4)
    put("subjects_never_revise", int((net.groupby("subject_id").apply(lambda g: (g.y2 == g.s).all())).sum()))
    # Distance dependence (EC table): exclude |log(s/d)| <= 0.003 (ties and near-ties)
    dd = net[net.lx.abs() > 0.003].copy()
    put("dist_excluded", len(net) - len(dd))
    dd["bin"] = pd.qcut(dd.lx.abs(), 6)
    dist = dd.groupby("bin", observed=True).apply(
        lambda g: pd.Series({"n": len(g), "alpha_ind": float((g.x * g.r).sum() / (g.x ** 2).sum()),
                             "median_ratio": float(np.median(g.r / g.x)),
                             "share_stay": float((g.y2 == g.s).mean())})).reset_index()
    dist["bin"] = dist["bin"].astype(str)
    # ---- Individual accuracy: networks vs randomized no-information control ----
    def ind(g):
        e1 = (g.s - g.truth).abs() / g.truth
        e2 = (g.y2 - g.truth).abs() / g.truth
        return e1, e2
    put("solo_rev_sd", float(((solo.y2 - solo.s) / solo.sd_pool).std()), 3)
    put("solo_rev_var", float(((solo.y2 - solo.s) / solo.sd_pool).var()), 3)
    put("solo_share_unchanged", float((solo.y2 == solo.s).mean()), 3)
    e1, e2 = ind(net)
    put("ind_relerr_private", e1.mean(), 3); put("ind_relerr_posted", e2.mean(), 3)
    put("ind_share_improved", (e2 < e1).mean(), 3); put("ind_share_worse", (e2 > e1).mean(), 3)
    L = []
    for nm, g in [("Centralized", net[net.network == "Centralized"]),
                  ("Decentralized", net[net.network == "Decentralized"]), ("Solo", solo)]:
        e1, e2 = ind(g)
        L.append(pd.DataFrame(dict(arm=nm, G=g.G.values, task=g.task.values, ch=(e2 - e1).values,
                                   imp=(e2 < e1).values, wor=(e2 > e1).values)))
    L = pd.concat(L, ignore_index=True)
    rng = np.random.default_rng(SEED + 11)
    garms = {a: L[L.arm == a].G.unique() for a in ["Centralized", "Decentralized", "Solo"]}
    gidx = {a: {g: np.where((L.arm == a) & (L.G == g))[0] for g in garms[a]} for a in garms}

    def arm_means(idx_by_arm):
        out = {}
        for a, idx in idx_by_arm.items():
            sub = L.iloc[idx]
            out[a] = (sub.ch.mean(), sub.groupby("task").ch.mean().mean())
        return out
    base = arm_means({a: np.concatenate(list(gidx[a].values())) for a in garms})
    for a in garms:
        t = {"Centralized": "cen", "Decentralized": "dec", "Solo": "solo"}[a]
        sub = L[L.arm == a]
        put(f"learn_{t}_change", base[a][0], 4); put(f"learn_{t}_change_tw", base[a][1], 4)
        put(f"learn_{t}_improved", sub.imp.mean(), 3); put(f"learn_{t}_worse", sub.wor.mean(), 3)
        put(f"learn_{t}_n", len(sub)); put(f"learn_{t}_groups", len(garms[a]))
    B = 5000
    bd = {k: [] for k in ["cen", "dec", "net"]}
    for _ in range(B):
        idx = {a: np.concatenate([gidx[a][g] for g in rng.choice(garms[a], len(garms[a]))]) for a in garms}
        m = arm_means(idx)
        bd["cen"].append(m["Centralized"][0] - m["Solo"][0])
        bd["dec"].append(m["Decentralized"][0] - m["Solo"][0])
        nn = np.concatenate([idx["Centralized"], idx["Decentralized"]])
        bd["net"].append(L.iloc[nn].ch.mean() - m["Solo"][0])
    net_ch = L[L.arm != "Solo"].ch.mean()
    for k, est in [("cen", base["Centralized"][0] - base["Solo"][0]),
                   ("dec", base["Decentralized"][0] - base["Solo"][0]), ("net", net_ch - base["Solo"][0])]:
        put(f"learn_did_{k}", est, 4); put(f"learn_did_{k}_lo", pct(bd[k], 2.5), 4)
        put(f"learn_did_{k}_hi", pct(bd[k], 97.5), 4)
    put("learn_net_change", net_ch, 4)
    # crowd level: Show - Hide MSE in control crowds (second answer without display)
    cs = solo.groupby("GT").apply(lambda g: pd.Series({
        "d": (((g.y2.mean() - g.truth.iloc[0]) / g.sd_pool.iloc[0]) ** 2 - ((g.s.mean() - g.truth.iloc[0]) / g.sd_pool.iloc[0]) ** 2),
        "rec": (g.y2.mean() - g.s.mean()) / g.sd_pool.iloc[0], "G": g.G.iloc[0]}))
    put("solo_crowd_dmse", cs.d.mean(), 4); put("solo_crowd_rec_rms", float(np.sqrt((cs.rec ** 2).mean())), 4)
    gg = cs.G.unique(); bs = []
    for _ in range(B):
        sel = np.concatenate([np.where(cs.G.values == g)[0] for g in rng.choice(gg, len(gg))])
        bs.append(cs.d.values[sel].mean())
    put("solo_crowd_dmse_lo", pct(bs, 2.5), 4); put("solo_crowd_dmse_hi", pct(bs, 97.5), 4)
    return T1, dist


# =============================================================================
# 3. Crowd-level evaluation on Becker et al.
# =============================================================================
EST_B = ["HIDE", "SHOW", "DISP", "SCI", "SCM", "SCC", "SCR", "PI", "PC"]


class Becker:
    """Holds per-group arrays so that calibrations can be refit fast."""

    def __init__(self, net, cf):
        self.net, self.cf = net.reset_index(drop=True), cf.reset_index(drop=True)
        self.groups = sorted(self.net.G.unique())
        self.arm_of = {g: self.net[self.net.G == g].network.iloc[0] for g in self.groups}
        self.rows_of = {g: np.where(self.net.G.values == g)[0] for g in self.groups}
        self.crowds_of = {g: np.where(self.cf.G.values == g)[0] for g in self.groups}
        self.X, self.R = self.net.x.values, self.net.r.values
        self.RAT = self.net.rat.values
        self.Dc, self.Lc, self.VS = self.cf.D.values, self.cf.Dl.values, self.cf.vs.values

    def fit(self, ri, ci, sige_mode="resid"):
        x, r = self.X[ri], self.R[ri]
        xw, rw = wins(x), wins(r)
        aI = float((xw * rw).sum() / (xw * xw).sum())
        lam = float((xw * rw).sum() / (rw * rw).sum())
        rat = self.RAT[ri]; aM = float(np.nanmedian(rat))
        D, L = self.Dc[ci], self.Lc[ci]
        aC = float((D * L).sum() / (L * L).sum())
        uR = max(1.0, float((D * L).sum() / (D * D).sum()))
        sig2 = float(self.VS[ci].mean())
        res = rw - aC * xw
        sige2 = {"resid": float(res.var()),
                 "robust": float((np.subtract(*np.quantile(res, [.75, .25])) / 1.349) ** 2)}
        crowd_res = float(((D - aC * L) ** 2).mean())
        return dict(aI=aI, aM=aM, aC=aC, uR=uR, lam=lam, sig2=sig2, sige2=sige2, crowd_res=crowd_res)

    @staticmethod
    def u_pi(f, H, n, sige2):
        a, s2 = f["aC"], f["sig2"]
        u0 = a * s2 * H / (a * a * s2 * H + sige2 / n)
        return np.maximum(1.0, u0)

    def predict(self, f, ci, sige2=None):
        c = self.cf.iloc[ci]
        md, my = c.md.values, c.my.values
        sige2 = f["sige2"]["resid"] if sige2 is None else sige2
        u = {"SCI": 1 / f["aI"], "SCM": 1 / f["aM"], "SCC": 1 / f["aC"], "SCR": f["uR"],
             "LPC": f["lam"], "PI": self.u_pi(f, c.H.values, c.n.values, sige2)}
        return {k: md + v * (my - md) for k, v in u.items()}


def logo(B, extra_exclude=None, sige_variants=False, task_out=False):
    """Leave-one-group-out cross-fitting; returns crowd-level predictions."""
    out = {k: np.full(len(B.cf), np.nan) for k in ["SCI", "SCM", "SCC", "SCR", "LPC", "PI", "PC"]}
    if sige_variants:
        for k in ["PI_robust", "PI_solo", "PI_crowd"]:
            out[k] = np.full(len(B.cf), np.nan)
    fits = {}
    net, cf = B.net, B.cf
    for g in B.groups:
        if extra_exclude is not None and g == extra_exclude:
            continue
        keepG = [h for h in B.groups if h != g and h != extra_exclude]
        ri = np.concatenate([B.rows_of[h] for h in keepG]); ci = np.concatenate([B.crowds_of[h] for h in keepG])
        tgt_c = B.crowds_of[g]
        if task_out:
            for c in tgt_c:
                tk = cf.task.iloc[c]
                ri2 = ri[net.task.values[ri] != tk]; ci2 = ci[cf.task.values[ci] != tk]
                f = B.fit(ri2, ci2)
                p = B.predict(f, np.array([c]))
                for k in p:
                    out[k][c] = p[k][0]
            continue
        f = B.fit(ri, ci); fits[g] = f
        p = B.predict(f, tgt_c)
        for k in p:
            out[k][tgt_c] = p[k]
        if sige_variants:
            out["PI_robust"][tgt_c] = B.predict(f, tgt_c, f["sige2"]["robust"])["PI"]
            out["PI_solo"][tgt_c] = B.predict(f, tgt_c, NUM["solo_rev_var"])["PI"]
            out["PI_crowd"][tgt_c] = B.predict(f, tgt_c, f["crowd_res"] * NUM["becker_mean_crowd_size"])["PI"]
        # predictive correction: isotonic log-ratio predictor (fixed)
        tr = net.iloc[ri]; tr = tr[(tr.s > 0) & np.isfinite(tr.lx) & np.isfinite(tr.lr)]
        iso = IsotonicRegression(out_of_bounds="clip").fit(tr.lr.values, tr.lx.values)
        for c in tgt_c:
            gt = cf.GT.iloc[c]
            rows = net[net.GT == gt]
            out["PC"][c] = float(np.mean(rows.d1.values * np.exp(iso.predict(rows.lr.values))))
    return out, fits


def metrics(cf, pred):
    P = cf.copy()
    P["HIDE"], P["SHOW"] = P.ms, P.my
    for k, v in pred.items():
        P[k] = v
    return P


def arm_stats(P, ests, w=None):
    """RMS distance to hidden mean, MSE vs truth, and paired differences, by arm."""
    out = {}
    for arm in ARMS:
        m = (P.network == arm).values
        ww = np.ones(m.sum()) if w is None else w[m]
        g = P[m]
        st = {}
        for e in ests:
            rec = ((g[e] - g.ms) / g.sd).values ** 2
            mse = ((g[e] - g.truth) / g.sd).values ** 2
            st[e] = (np.sqrt(np.average(rec, weights=ww)), np.average(mse, weights=ww))
        out[arm] = st
    return out


def evaluate_becker(net, cf, solo):
    B = Becker(net, cf)
    pred, fits = logo(B, sige_variants=True)
    P = metrics(cf, pred)
    put("alpha_crowd_all", float((cf.D * cf.Dl).sum() / (cf.Dl ** 2).sum()), 3)
    for k in ["aI", "aM", "aC", "uR", "lam", "sig2"]:
        v = np.array([f[k] for f in fits.values()])
        put(f"logo_{k}_mean", v.mean(), 3); put(f"logo_{k}_min", v.min(), 3); put(f"logo_{k}_max", v.max(), 3)
    v = np.array([f["sige2"]["resid"] for f in fits.values()]); put("logo_sige2_mean", v.mean(), 3)
    v = np.array([f["sige2"]["robust"] for f in fits.values()]); put("logo_sige2_robust_mean", v.mean(), 3)
    v = np.array([f["crowd_res"] for f in fits.values()]); put("logo_crowd_res_mean", v.mean(), 4)
    # full-sample calibration quantities (descriptive)
    f_all = B.fit(np.arange(len(net)), np.arange(len(cf)))
    for k in ["aI", "aM", "aC", "uR", "lam", "sig2"]:
        put(f"full_{k}", f_all[k], 3)
    put("full_sige2", f_all["sige2"]["resid"], 3)
    # display-only coverage
    cen = P[P.network == "Centralized"]
    put("disp_cen_defined", int(cen.DISP.notna().sum()))
    put("disp_cen_exact", int((((cen.DISP - cen.ms) / cen.sd).abs() < 1e-8).sum()))
    P["DISP"] = P.DISP.fillna(P.md)
    for e in ["SCI", "SCC", "SCR", "PI", "LPC"]:
        put(f"nonpos_{e}", 0)
    # ---- point estimates ----
    for arm in ARMS:
        t = TAG[arm]; g = P[P.network == arm]
        put(f"{t}_n_crowds", len(g)); put(f"{t}_n_groups", g.G.nunique()); put(f"{t}_n_tasks", g.task.nunique())
        put(f"{t}_Delta_rms", float(np.sqrt((g.Dl ** 2).mean())), 4)
        put(f"{t}_Delta_meanabs", float(g.Dl.abs().mean()), 4); put(f"{t}_Delta_mean", float(g.Dl.mean()), 4)
        put(f"{t}_Delta_maxabs", float(g.Dl.abs().max()), 4)
        put(f"{t}_PI_corrected_share", float((P.loc[g.index, "PI"] != g.my).mean()), 3)
        for e in EST_B + ["LPC", "PI_robust", "PI_solo", "PI_crowd"]:
            rec = (g[e] - g.ms) / g.sd; z = (g[e] - g.truth) / g.sd; rel = (g[e] - g.truth).abs() / g.truth
            put(f"{t}_{e}_rec", float(np.sqrt((rec ** 2).mean())), 4)
            put(f"{t}_{e}_mse", float((z ** 2).mean()), 4)
            put(f"{t}_{e}_relmean", float(rel.mean()), 4); put(f"{t}_{e}_relmed", float(rel.median()), 4)
            if e not in ("HIDE", "SHOW"):
                put(f"{t}_{e}_recwin", float((rec.abs() < ((g.SHOW - g.ms) / g.sd).abs()).mean()), 3)
                put(f"{t}_{e}_msewin", float((z.abs() < ((g.SHOW - g.truth) / g.sd).abs()).mean()), 3)
                put(f"{t}_{e}_recshare", 1 - NUM[f"{t}_{e}_rec"] / NUM[f"{t}_SHOW_rec"], 3)
    # in-sample continuous optima of the dial (descriptive)
    for arm in ARMS:
        t = TAG[arm]; g = P[P.network == arm]
        D, L = g.D.values, g.Dl.values
        thm = ((g.truth - g.md) / g.sd).values
        put(f"{t}_kappa_rec_opt", float((D * L).sum() / (D * D).sum()) - 1, 3)
        put(f"{t}_kappa_truth_opt", float((D * thm).sum() / (D * D).sum()) - 1, 3)
        put(f"{t}_slope_crowd", float((D * L).sum() / (L * L).sum()), 3)
    return B, P, fits


def refit_bootstrap(B, P, Bdraws=2000):
    """Group bootstrap that refits every calibration in each draw (stratified by arm)."""
    rng = np.random.default_rng(SEED + 21)
    armG = {a: [g for g in B.groups if B.arm_of[g] == a] for a in ARMS}
    ests = ["HIDE", "SHOW", "DISP", "SCI", "SCM", "SCC", "SCR", "PI", "PC"]
    stats = {a: {e: [] for e in ests} for a in ARMS}
    cf = B.cf
    PCfix, DISPfix = P.PC.values, P.DISP.values
    for _ in range(Bdraws):
        drawn = np.concatenate([rng.choice(armG[a], len(armG[a])) for a in ARMS])
        uniq, cnt = np.unique(drawn, return_counts=True)
        count = dict(zip(uniq, cnt))
        rows_all = {g: B.rows_of[g] for g in uniq}
        crow_all = {g: B.crowds_of[g] for g in uniq}
        pred_idx, preds, wts = [], {k: [] for k in ["SCI", "SCM", "SCC", "SCR", "PI"]}, []
        for g in uniq:
            others = [h for h in uniq if h != g]
            ri = np.concatenate([np.tile(rows_all[h], count[h]) for h in others])
            ci = np.concatenate([np.tile(crow_all[h], count[h]) for h in others])
            f = B.fit(ri, ci)
            c = crow_all[g]
            p = B.predict(f, c)
            pred_idx.append(c); wts.append(np.full(len(c), count[g]))
            for k in preds:
                preds[k].append(p[k])
        idx = np.concatenate(pred_idx); w = np.concatenate(wts)
        sub = cf.iloc[idx]
        vals = {"HIDE": sub.ms.values, "SHOW": sub.my.values, "DISP": DISPfix[idx], "PC": PCfix[idx]}
        for k in preds:
            vals[k] = np.concatenate(preds[k])
        for a in ARMS:
            m = (sub.network == a).values
            for e in ests:
                rec = ((vals[e][m] - sub.ms.values[m]) / sub.sd.values[m]) ** 2
                mse = ((vals[e][m] - sub.truth.values[m]) / sub.sd.values[m]) ** 2
                stats[a][e].append((np.sqrt(np.average(rec, weights=w[m])), np.average(mse, weights=w[m])))
    out = {}
    for a in ARMS:
        t = TAG[a]
        arr = {e: np.array(stats[a][e]) for e in ests}
        for e in ests:
            put(f"{t}_{e}_rec_lo", pct(arr[e][:, 0], 2.5), 4); put(f"{t}_{e}_rec_hi", pct(arr[e][:, 0], 97.5), 4)
            put(f"{t}_{e}_mse_lo", pct(arr[e][:, 1], 2.5), 4); put(f"{t}_{e}_mse_hi", pct(arr[e][:, 1], 97.5), 4)
            for base in ["SHOW", "HIDE", "SCC"]:
                if e == base:
                    continue
                dr = arr[e][:, 0] - arr[base][:, 0]; dm = arr[e][:, 1] - arr[base][:, 1]
                put(f"{t}_d_{e}_{base}_rec", NUM[f"{t}_{e}_rec"] - NUM[f"{t}_{base}_rec"], 4)
                put(f"{t}_d_{e}_{base}_rec_lo", pct(dr, 2.5), 4); put(f"{t}_d_{e}_{base}_rec_hi", pct(dr, 97.5), 4)
                put(f"{t}_d_{e}_{base}_mse", NUM[f"{t}_{e}_mse"] - NUM[f"{t}_{base}_mse"], 4)
                put(f"{t}_d_{e}_{base}_mse_lo", pct(dm, 2.5), 4); put(f"{t}_d_{e}_{base}_mse_hi", pct(dm, 97.5), 4)
        out[a] = arr
    # between-arm difference in the reconstruction gain of SC-C over Show
    g_c = out["Centralized"]["SCC"][:, 0] - out["Centralized"]["SHOW"][:, 0]
    g_d = out["Decentralized"]["SCC"][:, 0] - out["Decentralized"]["SHOW"][:, 0]
    est = (NUM["cen_SCC_rec"] - NUM["cen_SHOW_rec"]) - (NUM["dec_SCC_rec"] - NUM["dec_SHOW_rec"])
    put("arm_diff_scc_rec_gain", est, 4); put("arm_diff_scc_rec_gain_lo", pct(g_c - g_d, 2.5), 4)
    put("arm_diff_scc_rec_gain_hi", pct(g_c - g_d, 97.5), 4)
    return out


def fixed_bootstraps(P, Bdraws=2000):
    """Bootstraps on fixed held-out predictions: groups, tasks, and both (pigeonhole)."""
    rng = np.random.default_rng(SEED + 31)
    res = {}
    for arm in ARMS:
        t = TAG[arm]
        g = P[P.network == arm].reset_index(drop=True)
        G, T = g.G.values, g.task.values
        uG, uT = np.unique(G), np.unique(T)
        z = lambda e: ((g[e] - g.truth) / g.sd).values  # noqa: E731
        rc = lambda e: ((g[e] - g.ms) / g.sd).values  # noqa: E731
        zs, zh = z("SHOW"), z("HIDE")
        out = {"task": [], "two": []}
        pairs = [("SCC", "SHOW"), ("SCR", "SHOW"), ("PI", "SHOW"), ("SCC", "HIDE")]
        for _ in range(Bdraws):
            wt = pd.Series(rng.multinomial(len(uT), np.ones(len(uT)) / len(uT)), index=uT)[T].values
            wg = pd.Series(rng.multinomial(len(uG), np.ones(len(uG)) / len(uG)), index=uG)[G].values
            for kind, w in [("task", wt), ("two", wt * wg)]:
                if w.sum() == 0:
                    continue
                row = []
                for e, base in pairs:
                    row.append(np.sqrt(np.average(rc(e) ** 2, weights=w)) - np.sqrt(np.average(rc(base) ** 2, weights=w)))
                    row.append(np.average(z(e) ** 2 - z(base) ** 2, weights=w))
                out[kind].append(row)
        for kind in out:
            A = np.array(out[kind])
            for j, (e, base) in enumerate(pairs):
                put(f"{t}_{kind}boot_{e}_{base}_rec_lo", pct(A[:, 2 * j], 2.5), 4)
                put(f"{t}_{kind}boot_{e}_{base}_rec_hi", pct(A[:, 2 * j], 97.5), 4)
                put(f"{t}_{kind}boot_{e}_{base}_mse_lo", pct(A[:, 2 * j + 1], 2.5), 4)
                put(f"{t}_{kind}boot_{e}_{base}_mse_hi", pct(A[:, 2 * j + 1], 97.5), 4)
        # cross-moment decomposition: excess MSE over hiding = E[r^2] + 2E[r (m_s - theta)]
        for e in ["SHOW", "SCC", "SCR", "PI"]:
            r = rc(e)
            put(f"{t}_xm_{e}_r2", float((r ** 2).mean()), 4)
            put(f"{t}_xm_{e}_cross", float(2 * (r * zh).mean()), 4)
            bs = []
            for _ in range(Bdraws):
                sel = np.concatenate([np.where(G == q)[0] for q in rng.choice(uG, len(uG))])
                bs.append(2 * (r[sel] * zh[sel]).mean())
            put(f"{t}_xm_{e}_cross_lo", pct(bs, 2.5), 4); put(f"{t}_xm_{e}_cross_hi", pct(bs, 97.5), 4)
        # tail analysis of SC-C versus Show (squared error vs relative error)
        dz = z("SCC") ** 2 - zs ** 2
        order = np.argsort(-np.abs(rc("SHOW")))
        put(f"{t}_tail5_share_gain", float(dz[order[:5]].sum() / dz.sum()), 3)
        put(f"{t}_dz_median", float(np.median(dz)), 4)
        rel = lambda e: ((g[e] - g.truth).abs() / g.truth).values  # noqa: E731
        put(f"{t}_drel_median_SCC_SHOW", float(np.median(rel("SCC") - rel("SHOW"))), 4)
        res[arm] = out
    return res


def jackknife(B, P):
    """Delete-one-group sensitivity (refit) of the headline contrasts."""
    vals = {"cen_rec": [], "dec_mse": [], "cen_mse": []}
    for k in B.groups:
        pred, _ = logo(B, extra_exclude=k)
        Q = metrics(B.cf, pred)
        Q = Q[Q.G != k]
        s = arm_stats(Q, ["SHOW", "SCC"])
        vals["cen_rec"].append(1 - s["Centralized"]["SCC"][0] / s["Centralized"]["SHOW"][0])
        vals["dec_mse"].append(s["Decentralized"]["SCC"][1] - s["Decentralized"]["SHOW"][1])
        vals["cen_mse"].append(s["Centralized"]["SCC"][1] - s["Centralized"]["SHOW"][1])
    for k, v in vals.items():
        put(f"jack_{k}_min", min(v), 4); put(f"jack_{k}_max", max(v), 4)


def kappa_curves(P):
    kgrid = np.round(np.arange(-0.5, 2.51, 0.05), 2)
    rng = np.random.default_rng(SEED + 41)
    curves = []
    for arm in ARMS:
        g = P[P.network == arm].reset_index(drop=True)
        uG = g.G.unique()
        draws = [np.concatenate([np.where(g.G.values == q)[0] for q in rng.choice(uG, len(uG))]) for _ in range(1000)]
        for k in kgrid:
            est = g.my + k * (g.my - g.md)
            e2 = (((est - g.truth) / g.sd) ** 2).values
            r2 = (((est - g.ms) / g.sd) ** 2).values
            bm = np.array([e2[d].mean() for d in draws]); br = np.array([np.sqrt(r2[d].mean()) for d in draws])
            curves.append(dict(network=arm, kappa=k, mse=e2.mean(), mse_lo=pct(bm, 2.5), mse_hi=pct(bm, 97.5),
                               rec=np.sqrt(r2.mean()), rec_lo=pct(br, 2.5), rec_hi=pct(br, 97.5)))
    K = pd.DataFrame(curves)
    for arm in ARMS:
        t = TAG[arm]; g = K[K.network == arm]
        put(f"{t}_kappa_best_grid", g.loc[g.mse.idxmin(), "kappa"], 2)
        put(f"{t}_kappa_bestrec_grid", g.loc[g.rec.idxmin(), "kappa"], 2)
    return K


def learning_curve(B, Kvals=(1, 2, 3, 4, 6, 8, 12), draws=200):
    """Calibration sample size: train on K star and K regular groups, test on held-out star groups."""
    rng = np.random.default_rng(SEED + 51)
    starG = [g for g in B.groups if B.arm_of[g] == "Centralized"]
    regG = [g for g in B.groups if B.arm_of[g] == "Decentralized"]
    cf = B.cf
    rows = []
    for K in Kvals:
        for _ in range(draws):
            ests = {k: [] for k in ["SHOW", "SCI", "SCM", "SCC", "SCR", "PI"]}
            idx_all, ncal, aCs = [], [], []
            for g in starG:
                tr = list(rng.choice([h for h in starG if h != g], min(K, 12), replace=False)) + \
                    list(rng.choice(regG, min(K, 13), replace=False))
                ri = np.concatenate([B.rows_of[h] for h in tr]); ci = np.concatenate([B.crowds_of[h] for h in tr])
                f = B.fit(ri, ci); c = B.crowds_of[g]
                p = B.predict(f, c)
                for k in ests:
                    ests[k].append(cf.my.values[c] if k == "SHOW" else p[k])
                idx_all.append(c); ncal.append(len(ci)); aCs.append(f["aC"])
            idx = np.concatenate(idx_all); sub = cf.iloc[idx]
            row = dict(K=K, ncal=np.mean(ncal), aC_sd=np.std(aCs))
            for k in ests:
                v = np.concatenate(ests[k])
                row[k + "_rec"] = np.sqrt((((v - sub.ms.values) / sub.sd.values) ** 2).mean())
                row[k + "_mse"] = (((v - sub.truth.values) / sub.sd.values) ** 2).mean()
            rows.append(row)
    LC = pd.DataFrame(rows)
    S = LC.groupby("K").agg(["mean", lambda v: v.quantile(.1), lambda v: v.quantile(.9)])
    for K in Kvals:
        put(f"lc_K{K}_ncal", LC[LC.K == K].ncal.mean(), 1)
        for k in ["SCC", "SCR", "SCM", "SCI", "PI"]:
            put(f"lc_K{K}_{k}_rec", LC[LC.K == K][k + "_rec"].mean(), 4)
            put(f"lc_K{K}_{k}_rec_p90", LC[LC.K == K][k + "_rec"].quantile(.9), 4)
            put(f"lc_K{K}_{k}_mse", LC[LC.K == K][k + "_mse"].mean(), 4)
    return LC


def individual_recon(B, P, fits):
    """Individual reconstructions in held-out groups, by arm (EC table)."""
    net = B.net
    rows = []
    for g, f in fits.items():
        sub = net[net.G == g].copy()
        sub["SCC"] = (sub.y2 - (1 - f["aC"]) * sub.d1) / f["aC"]
        sub["SCI"] = (sub.y2 - (1 - f["aI"]) * sub.d1) / f["aI"]
        sub["LPC"] = sub.d1 + f["lam"] * (sub.y2 - sub.d1)
        keep = [h for h in B.groups if h != g]
        tr = net[net.G.isin(keep)]; tr = tr[(tr.s > 0) & np.isfinite(tr.lx) & np.isfinite(tr.lr)]
        iso = IsotonicRegression(out_of_bounds="clip").fit(tr.lr.values, tr.lx.values)
        sub["PC"] = sub.d1 * np.exp(iso.predict(sub.lr.values))
        rows.append(sub)
    I = pd.concat(rows)
    out = []
    for arm in ARMS:
        t = TAG[arm]; g = I[I.network == arm]
        common = (g.SCC > 0) & (g.SCI > 0) & (g.LPC > 0)
        for e in ["y2", "PC", "LPC", "SCC", "SCI"]:
            pos = g[e] > 0
            put(f"{t}_ind_nonpos_{e}", int((~pos).sum())); put(f"{t}_ind_nonpos_share_{e}", float((~pos).mean()), 4)
            put(f"{t}_ind_medlog_{e}", float(np.log(g[e][pos] / g.s[pos]).abs().median()), 3)
            put(f"{t}_ind_spear_{e}", float(g.groupby("GT").apply(lambda x: spearmanr(x[e], x.s)[0]).mean()), 3)
            sdl = g[common].groupby("GT").apply(lambda x: np.log(x[e]).std()).mean()
            put(f"{t}_ind_logsd_{e}", float(sdl), 3)
            out.append(dict(arm=arm, est=e, nonpos=int((~pos).sum()), medlog=NUM[f"{t}_ind_medlog_{e}"],
                            spear=NUM[f"{t}_ind_spear_{e}"], logsd=NUM[f"{t}_ind_logsd_{e}"]))
        put(f"{t}_ind_logsd_s", float(g[common].groupby("GT").apply(lambda x: np.log(x.s).std()).mean()), 3)
        put(f"{t}_ind_common_rows", int(common.sum()))
        put(f"{t}_ind_spear_s", 1.0, 3)
    return pd.DataFrame(out)


def robustness_becker(net, netO, netN, cf):
    """EC table: alternative estimators, samples, aggregators, and cross-fitting rules."""
    specs = []

    def run(df, est, label, agg="mean", task_out=False, arm_specific=False, space="lin"):
        cfx = crowd_table(df)
        res = []
        arms = ARMS if arm_specific else [None]
        for arm_fit in arms:
            dfa = df if arm_fit is None else df[df.network == arm_fit]
            cfa = cfx if arm_fit is None else cfx[cfx.network == arm_fit]
            Bx = Becker(dfa, cfa)
            for g in Bx.groups:
                keep = [h for h in Bx.groups if h != g]
                ri = np.concatenate([Bx.rows_of[h] for h in keep]); ci = np.concatenate([Bx.crowds_of[h] for h in keep])
                for c in Bx.crowds_of[g]:
                    ri2, ci2 = ri, ci
                    if task_out:
                        tk = Bx.cf.task.iloc[c]
                        ri2 = ri[Bx.net.task.values[ri] != tk]; ci2 = ci[Bx.cf.task.values[ci] != tk]
                    f = Bx.fit(ri2, ci2)
                    rows = Bx.net[Bx.net.GT == Bx.cf.GT.iloc[c]]
                    if space == "log":
                        tr = Bx.net.iloc[ri2]; tr = tr[np.isfinite(tr.lx) & np.isfinite(tr.lr)]
                        a = float((tr.lx * tr.lr).sum() / (tr.lx ** 2).sum())
                        sh = rows.d1 * np.exp(rows.lr / a)
                    else:
                        a = {"SCC": f["aC"], "SCI": f["aI"], "SCM": f["aM"], "SCR": 1 / f["uR"], "LPC": 1 / f["lam"]}[est]
                        sh = (rows.y2 - (1 - a) * rows.d1) / a
                    if agg == "mean":
                        A = np.mean
                    elif agg == "trim":
                        A = lambda v: trim_mean(v, 0.1)  # noqa: E731
                    elif agg == "median":
                        A = np.median
                    elif agg == "geo":
                        A = lambda v: float(np.exp(np.mean(np.log(v))))  # noqa: E731
                    res.append(dict(network=rows.network.iloc[0], truth=rows.truth.iloc[0], sd=rows.sd_pool.iloc[0],
                                    HIDE=A(rows.s), SHOW=A(rows.y2), SC=A(sh), a=a))
        o = pd.DataFrame(res)
        for nm, g in o.groupby("network"):
            specs.append(dict(spec=label, network=nm, alpha=g.a.mean(), crowds=len(g),
                              rec_SHOW=np.sqrt((((g.SHOW - g.HIDE) / g.sd) ** 2).mean()),
                              rec_SC=np.sqrt((((g.SC - g.HIDE) / g.sd) ** 2).mean()),
                              mse_HIDE=(((g.HIDE - g.truth) / g.sd) ** 2).mean(),
                              mse_SHOW=(((g.SHOW - g.truth) / g.sd) ** 2).mean(),
                              mse_SC=(((g.SC - g.truth) / g.sd) ** 2).mean()))
    run(net, "SCC", "SC-C, baseline")
    run(net, "SCR", "SC-R, baseline")
    run(net, "SCM", "SC-M (median ratio)")
    run(net, "SCI", "SC-I (OLS)")
    run(net, "LPC", "Linear predictive (Prop. 6)")
    run(net, "SCC", "SC-C, leave question out", task_out=True)
    run(net, "SCI", "SC-I, arm-specific", arm_specific=True)
    run(net, "SCR", "SC-R, arm-specific", arm_specific=True)
    run(netO, "SCC", "SC-C, screen on posts and displays only")
    run(netN, "SCC", "SC-C, no screen")
    run(net, "SCC", "SC-C, 10% trimmed means", agg="trim")
    run(net, "SCC", "SC-C, medians", agg="median")
    pos = net[(net.s > 0) & (net.y2 > 0) & (net.d1 > 0)]
    run(pos, "SCC", "Log-linear response, arithmetic means", space="log")
    run(pos, "SCC", "Log-linear response, geometric means", space="log", agg="geo")
    R = pd.DataFrame(specs)
    for _, r in R.iterrows():
        k = r.spec.split(",")[0].replace(" ", "")[:12]
    return R


def round3_check(net):
    r3 = net.dropna(subset=["y3", "d2"]).copy()
    r3 = r3[(r3.y3 > 0) & (r3.d2 > 0)]
    put("r3_rows", len(r3))
    z = lambda v: v / r3.sd_pool  # noqa: E731
    fits = {}
    for nm, cols in [("degroot", ["y2", "d2"]), ("fj", ["s", "d2"]), ("both", ["y2", "s", "d2"])]:
        X = sm.add_constant(pd.DataFrame({c: z(r3[c]) for c in cols}))
        fits[nm] = sm.OLS(z(r3.y3), X).fit()
        put(f"r3_{nm}_r2", fits[nm].rsquared, 3)
    for c in ["y2", "s", "d2"]:
        put(f"r3_both_b_{c}", fits["both"].params[c], 3)
    x3 = ((r3.y2 - r3.d2) / r3.sd_pool).values; r3r = ((r3.y3 - r3.d2) / r3.sd_pool).values
    put("alpha_ind_round3", float((wins(x3) * wins(r3r)).sum() / (wins(x3) ** 2).sum()), 3)
    ok = (r3.x.abs() > 0.1).values & (np.abs(x3) > 0.1)
    a2 = (r3.r / r3.x).values[ok].clip(-0.5, 1.5); a3 = (r3r / x3)[ok].clip(-0.5, 1.5)
    put("alpha_stability_spearman", spearmanr(a2, a3)[0], 3); put("alpha_stability_n", int(ok.sum()))
    c2 = crowd_table(net)
    c3 = r3.groupby("GT").agg(G=("G", "first"), network=("network", "first"), mx=("y2", "mean"), my=("y3", "mean"),
                              md=("d2", "mean"), sd=("sd_pool", "first")).reset_index()
    c3["D"] = (c3.my - c3.md) / c3.sd; c3["Dl"] = (c3.mx - c3.md) / c3.sd
    put("alpha_crowd_round3", float((c3.D * c3.Dl).sum() / (c3.Dl ** 2).sum()), 3)
    out = []
    for G in sorted(c3.G.unique()):
        tr3, tr2 = c3[c3.G != G], c2[c2.G != G]
        a_match = float((tr3.D * tr3.Dl).sum() / (tr3.Dl ** 2).sum())
        a_mis = float((tr2.D * tr2.Dl).sum() / (tr2.Dl ** 2).sum())
        tg = c3[c3.G == G]
        for _, r in tg.iterrows():
            out.append(dict(network=r.network, naive=(r.my - r.mx) / r.sd,
                            match=(r.my + (1 - a_match) / a_match * (r.my - r.md) - r.mx) / r.sd,
                            mis=(r.my + (1 - a_mis) / a_mis * (r.my - r.md) - r.mx) / r.sd,
                            gap=(r.mx - r.md) / r.sd))
    O = pd.DataFrame(out)
    for arm in ARMS:
        t = TAG[arm]; g = O[O.network == arm]
        for k in ["naive", "match", "mis", "gap"]:
            put(f"r3_{t}_{k}", float(np.sqrt((g[k] ** 2).mean())), 3)


# =============================================================================
# 4. Lorenz et al. (2011)
# =============================================================================
def load_lorenz(path):
    lz = pd.read_csv(path, encoding="latin-1")
    lz.columns = [c.replace("\ufeff", "").replace("ï»¿", "") for c in lz.columns]
    lz["net"] = lz.network.str.replace("Decentralized_ ", "", regex=False)
    lz["GT"] = lz.session.astype(str) + "|" + lz.net + "|" + lz.task.astype(str)
    lz["G"] = lz.session.astype(str)
    lz = lz.rename(columns={"response_1": "s", "response_2": "y2"})
    # Displays computed BEFORE screening from all 12 round-1 answers of the group:
    g = lz.groupby("GT").s
    lz["d_mean12"] = g.transform("mean")                    # protocol: arithmetic mean of all 12
    lz["d_loo"] = (g.transform("sum") - lz.s) / (g.transform("count") - 1)
    lz["d_median12"] = g.transform("median")
    lz["d_geo12"] = lz.groupby("GT").s.transform(lambda v: float(np.exp(np.log(v[v > 0]).mean())))
    put("lz_nonmissing_round1_min", int(g.count().min()))
    ok = screen(lz, ["s", "y2"], "GT", f=100.0)
    put("lorenz_rows_raw", len(lz)); put("lorenz_rows_excluded", int((~ok).sum()))
    for c in ["aggregated", "full_info", "Solo"]:
        put(f"lorenz_{c}_rows_raw", int((lz.net == c).sum()))
        put(f"lorenz_{c}_rows_excl", int(((~ok) & (lz.net == c)).sum()))
    put("lorenz_sessions", lz.session.nunique()); put("lorenz_tasks", lz.task.nunique())
    return lz[ok].copy()


def evaluate_lorenz(lz, Bdraws=2000):
    rng = np.random.default_rng(SEED + 61)
    out, RLs = [], {}
    for cond, dcols in [("aggregated", ["d_mean12", "d_loo"]),
                        ("full_info", ["d_mean12", "d_median12", "d_geo12", "d_loo"])]:
        g0 = lz[lz.net == cond].copy()
        for dcol in dcols:
            g = g0.copy()
            g["d1"] = g[dcol]
            g["lx"] = np.log(g.s / g.d1); g["lr"] = np.log(g.y2 / g.d1)
            tag = f"lz_{cond}" + ("" if dcol == "d_mean12" else f"_{dcol}")
            if dcol == "d_mean12":
                m = sm.OLS(np.log(g.y2), sm.add_constant(pd.DataFrame({"ls": np.log(g.s), "ld": np.log(g.d1)}))
                           ).fit(cov_type="cluster", cov_kwds={"groups": g.G})
                mr = sm.OLS(np.log(g.y2 / g.s), sm.add_constant(pd.DataFrame({"g": np.log(g.d1 / g.s)}))
                            ).fit(cov_type="cluster", cov_kwds={"groups": g.G})
                put(f"{tag}_b_s", m.params["ls"], 3); put(f"{tag}_b_d", m.params["ld"], 3)
                put(f"{tag}_se_s", m.bse["ls"], 3); put(f"{tag}_se_d", m.bse["ld"], 3); put(f"{tag}_r2", m.rsquared, 3)
                put(f"{tag}_rev_b", mr.params["g"], 3); put(f"{tag}_rev_r2", mr.rsquared, 3)
                put(f"{tag}_n", len(g)); put(f"{tag}_crowds", g.GT.nunique()); put(f"{tag}_sessions", g.G.nunique())
                put(f"{tag}_stay", (g.y2 == g.s).mean(), 3)
            cfx = g.groupby("GT").agg(G=("G", "first"), task=("task", "first"), truth=("truth", "first"),
                                      ms=("s", lambda v: np.log(v).mean()), my=("y2", lambda v: np.log(v).mean()),
                                      md=("d1", lambda v: np.log(v).mean())).reset_index()
            cfx["D"] = cfx.my - cfx.md; cfx["Dl"] = cfx.ms - cfx.md
            sessions = sorted(cfx.G.unique())

            def fit(trS):
                tr = g[g.G.isin(trS)]; tc = cfx[cfx.G.isin(trS)]
                aI = float((tr.lx * tr.lr).sum() / (tr.lx ** 2).sum())
                aC = float((tc.D * tc.Dl).sum() / (tc.Dl ** 2).sum())
                uR = max(1.0, float((tc.D * tc.Dl).sum() / (tc.D ** 2).sum()))
                return aI, aC, uR
            rows = []
            for S in sessions:
                trS = [h for h in sessions if h != S]
                aI, aC, uR = fit(trS)
                tr = g[g.G.isin(trS)]
                iso = IsotonicRegression(out_of_bounds="clip").fit(tr.lr.values, tr.lx.values)
                for _, c in cfx[cfx.G == S].iterrows():
                    t = g[g.GT == c.GT]
                    rows.append(dict(G=S, GT=c.GT, truth=c.truth, ms=c.ms, my=c.my, md=c.md, aI=aI, aC=aC, uR=uR,
                                     SCI=c.md + c.D / aI, SCC=c.md + c.D / aC, SCR=c.md + uR * c.D,
                                     PC=float((np.log(t.d1) + iso.predict(t.lr.values)).mean())))
            RL = pd.DataFrame(rows); RL["HIDE"], RL["SHOW"] = RL.ms, RL.my
            RLs[tag] = RL
            put(f"{tag}_gap", float((RL.md - RL.ms).mean()), 3)
            put(f"{tag}_gap_sd", float((RL.md - RL.ms).std()), 3)
            put(f"{tag}_aI", float(RL.aI.mean()), 3); put(f"{tag}_aC", float(RL.aC.mean()), 3)
            put(f"{tag}_uR", float(RL.uR.mean()), 3)
            put(f"{tag}_gap_corr_bias", float(np.corrcoef(RL.md - RL.ms, RL.ms - np.log(RL.truth))[0, 1]), 3)
            lt = np.log(RL.truth.values)
            ests = ["HIDE", "SHOW", "SCI", "SCC", "SCR", "PC"]
            # session bootstrap with refit (PC fixed), via per-session sufficient statistics
            ss = {S: dict(xr=float((g.lx * g.lr)[g.G == S].sum()), xx=float((g.lx ** 2)[g.G == S].sum()),
                          DL=float((cfx.D * cfx.Dl)[cfx.G == S].sum()), LL=float((cfx.Dl ** 2)[cfx.G == S].sum()),
                          DD=float((cfx.D ** 2)[cfx.G == S].sum())) for S in sessions}
            sub_of = {S: RL[RL.G == S] for S in sessions}
            bt = {e: [] for e in ests}
            for _ in range(Bdraws if dcol == "d_mean12" else 300):
                drawn = rng.choice(sessions, len(sessions))
                uq, ct = np.unique(drawn, return_counts=True); cnt = dict(zip(uq, ct))
                tot = {k: sum(cnt[h] * ss[h][k] for h in uq) for k in ["xr", "xx", "DL", "LL", "DD"]}
                acc = {e: [] for e in ests}; wts = []
                for S in uq:
                    tr = {k: tot[k] - cnt[S] * ss[S][k] for k in tot}
                    aI = tr["xr"] / tr["xx"]; aC = tr["DL"] / tr["LL"]; uR = max(1.0, tr["DL"] / tr["DD"])
                    sub = sub_of[S]
                    D = sub.my.values - sub.md.values
                    vals = {"HIDE": sub.ms.values, "SHOW": sub.my.values, "SCI": sub.md.values + D / aI,
                            "SCC": sub.md.values + D / aC, "SCR": sub.md.values + uR * D, "PC": sub.PC.values}
                    for e in ests:
                        acc[e].append(np.column_stack([vals[e] - sub.ms.values, vals[e] - np.log(sub.truth.values)]))
                    wts.append(np.full(len(sub), cnt[S]))
                w = np.concatenate(wts)
                for e in ests:
                    A = np.vstack(acc[e])
                    bt[e].append((np.sqrt(np.average(A[:, 0] ** 2, weights=w)), np.average(A[:, 1] ** 2, weights=w),
                                  np.average(A[:, 1], weights=w)))
            for e in ests:
                le = RL[e].values - lt; rec = RL[e].values - RL.ms.values
                row = dict(condition=cond, display=dcol, estimator=e, bias=le.mean(), logMSE=(le ** 2).mean(),
                           rec_rms=np.sqrt((rec ** 2).mean()))
                A = np.array(bt[e])
                row.update(rec_lo=pct(A[:, 0], 2.5), rec_hi=pct(A[:, 0], 97.5), mse_lo=pct(A[:, 1], 2.5),
                           mse_hi=pct(A[:, 1], 97.5), bias_lo=pct(A[:, 2], 2.5), bias_hi=pct(A[:, 2], 97.5))
                out.append(row)
                for k in ["bias", "logMSE", "rec_rms", "rec_lo", "rec_hi", "mse_lo", "mse_hi", "bias_lo", "bias_hi"]:
                    put(f"{tag}_{e}_{k}", row[k], 3)
                if e not in ("SHOW", "HIDE"):
                    Ab = np.array(bt["SHOW"])
                    put(f"{tag}_d_{e}_SHOW_mse", row["logMSE"] - NUM[f"{tag}_SHOW_logMSE"], 3)
                    put(f"{tag}_d_{e}_SHOW_mse_lo", pct(A[:, 1] - Ab[:, 1], 2.5), 3)
                    put(f"{tag}_d_{e}_SHOW_mse_hi", pct(A[:, 1] - Ab[:, 1], 97.5), 3)
                    put(f"{tag}_d_{e}_SHOW_rec", row["rec_rms"] - NUM[f"{tag}_SHOW_rec_rms"], 3)
                    put(f"{tag}_d_{e}_SHOW_rec_lo", pct(A[:, 0] - Ab[:, 0], 2.5), 3)
                    put(f"{tag}_d_{e}_SHOW_rec_hi", pct(A[:, 0] - Ab[:, 0], 97.5), 3)
    return pd.DataFrame(out), RLs


# =============================================================================
# 5. Theory: linear maps, exact MSE, Monte Carlo, endogeneity, H scaling
# =============================================================================
def display_matrix(design, n, rng=None):
    L = np.zeros((n, n))
    if design == "regular":
        for i in range(n):
            for k in (-2, -1, 1, 2):
                L[i, (i + k) % n] = 0.25
        return L, "network"
    if design == "star":
        L[0, 1:] = 1.0 / (n - 1)
        L[1:, 0] = 1.0
        return L, "network"
    for t in range(1, n):
        if design == "runmean":
            L[t, :t] = 1.0 / t
        elif design.startswith("first"):
            k = int(design[5:]); m = min(k, t); L[t, :m] = 1.0 / m
        elif design.startswith("last"):
            k = int(design[4:]); lo = max(0, t - k); L[t, lo:t] = 1.0 / (t - lo)
        elif design.startswith("rand"):
            k = min(int(design[4:]), t)
            idx = rng.choice(t, k, replace=False); L[t, idx] = 1.0 / k
    return L, "sequential"


def linear_maps(design, n, alpha, rng=None):
    """Return (omega, beta, q, omega_y, beta_y): loadings of m_d and m_y on signals and noise.
    First arrival on a sequential platform posts her private estimate without revision noise."""
    L, kind = display_matrix(design, n, rng)
    one = np.ones(n) / n
    if kind == "network":
        omega = L.T @ np.ones(n) / n
        return omega, np.zeros(n), one.copy(), alpha * one + (1 - alpha) * omega, one.copy()
    A = np.diag([1.0] + [alpha] * (n - 1)); E = np.diag([0.0] + [1.0] * (n - 1))
    M = np.linalg.inv(np.eye(n) - (np.eye(n) - A) @ L)
    Lt = L.copy(); Lt[0, 0] = 1.0
    omega = A @ M.T @ Lt.T @ one; beta = E @ M.T @ Lt.T @ one
    omega_y = A @ M.T @ one; beta_y = E @ M.T @ one
    q = E @ one
    return omega, beta, q, omega_y, beta_y


def design_moments(design, n, alpha, R=1):
    """E[H], E[q'beta], E[|beta|^2], |q|^2 (averaged over random displays if any)."""
    rng = np.random.default_rng(SEED + 71)
    Hs, qb, bb = [], [], []
    for _ in range(R if design.startswith("rand") else 1):
        om, be, q, _, _ = linear_maps(design, n, alpha, rng)
        Hs.append(float(((om - 1 / n) ** 2).sum())); qb.append(float(q @ be)); bb.append(float(be @ be))
    return dict(H=np.mean(Hs), qb=np.mean(qb), bb=np.mean(bb), qq=float(q @ q))


def mse_formula(mom, u, n, alpha, sig2=1.0, sige2=0.47 ** 2):
    v = 1 - u * alpha
    return sig2 * (1 / n + v * v * mom["H"]) + sige2 * (u * u * mom["qq"] + 2 * u * v * mom["qb"] + v * v * mom["bb"])


def u0_formula(mom, alpha, sig2, sige2):
    num = alpha * sig2 * mom["H"] - sige2 * (mom["qb"] - alpha * mom["bb"])
    den = alpha ** 2 * sig2 * mom["H"] + sige2 * (mom["qq"] - 2 * alpha * mom["qb"] + alpha ** 2 * mom["bb"])
    return num / den


def exact_mse_matrix(design, u, n=37, alpha=0.55, sig=1.0, sige=0.47):
    om, be, q, omy, bey = linear_maps(design, n, alpha)
    gs = om + u * (omy - om); ge = be + u * (bey - be)
    return sig ** 2 * gs @ gs + sige ** 2 * ge @ ge


def mc_mse(design, u, n=37, alpha=0.55, sig=1.0, sige=0.47, R=20000, seed=0):
    rng = np.random.default_rng(seed)
    L, kind = display_matrix(design, n)
    S = rng.normal(0, sig, (R, n)); E = rng.normal(0, sige, (R, n))
    if kind == "network":
        D = S @ L.T
        Y = alpha * S + (1 - alpha) * D + E
    else:
        Y = np.zeros((R, n)); D = np.zeros((R, n))
        Y[:, 0] = S[:, 0]; D[:, 0] = Y[:, 0]
        for t in range(1, n):
            D[:, t] = Y @ L[t]
            Y[:, t] = alpha * S[:, t] + (1 - alpha) * D[:, t] + E[:, t]
    m = D.mean(1) + u * (Y.mean(1) - D.mean(1))
    return float((m ** 2).mean()), float((m ** 2).std() / np.sqrt(R)), Y, D, S


def theory_check():
    designs = ["regular", "runmean", "first3", "star"]
    ugrid = np.round(np.linspace(0.0, 2.6, 53), 3)
    rows = []
    for d in designs:
        mom = design_moments(d, 37, 0.55)
        for u in ugrid:
            ex = exact_mse_matrix(d, u)
            fo = mse_formula(mom, u, 37, 0.55)
            assert abs(ex - fo) < 1e-12, (d, u, ex, fo)
            rows.append(dict(design=d, u=u, exact=ex))
    T = pd.DataFrame(rows)
    mc = []
    for d in designs:
        for u in [0.5, 1.0, 1 / 0.55, 2.4]:
            m, se, *_ = mc_mse(d, u, seed=int(100 * u) + len(d))
            mc.append(dict(design=d, u=u, mc=m, se=se, exact=exact_mse_matrix(d, u)))
    MC = pd.DataFrame(mc)
    put("theory_max_abs_dev", float((MC.mc - MC.exact).abs().max()), 5)
    put("theory_max_z", float(((MC.mc - MC.exact).abs() / MC.se).max()), 2)
    for d in designs:
        mom = design_moments(d, 37, 0.55)
        u0 = u0_formula(mom, 0.55, 1.0, 0.47 ** 2)
        put(f"theory_{d}_u0", u0, 3); put(f"theory_{d}_uplus", max(1.0, u0), 3)
        put(f"theory_{d}_H", mom["H"], 4)
        put(f"theory_{d}_mse_show", exact_mse_matrix(d, 1.0), 5)
        put(f"theory_{d}_mse_sc", exact_mse_matrix(d, 1 / 0.55), 5)
        put(f"theory_{d}_mse_opt", exact_mse_matrix(d, max(1.0, u0)), 5)
    put("theory_mse_hide", 1 / 37, 5)
    n = 37
    put("theory_star_H_formula", (n - 2) ** 2 / (n * (n - 1)), 4)
    # sequential designs: H, noise moments, u0, threshold, endogeneity of the crowd slope
    rows = []
    for d in ["last1", "last3", "runmean", "rand3", "first5", "first3", "first1"]:
        mom = design_moments(d, 37, 0.55, R=2000)
        s2, e2, a = 1.0, 0.47 ** 2, 0.55
        u0 = u0_formula(mom, a, s2, e2)
        lhs = a * (1 - a) * (s2 * mom["H"] + e2 * mom["bb"])
        rhs = e2 * (mom["qq"] + (1 - 2 * a) * mom["qb"])
        ac = a - e2 * mom["qb"] / (s2 * mom["H"] + e2 * mom["bb"])
        rows.append(dict(design=d, H=mom["H"], qb=mom["qb"], bb=mom["bb"], u0=u0, lhs=lhs, rhs=rhs, a_c=ac))
        for k, v in rows[-1].items():
            if k != "design":
                put(f"seqth_{d}_{k}", v, 5)
    SEQTH = pd.DataFrame(rows)
    # Monte Carlo check of the crowd-slope endogeneity on post-fed calibration crowds
    for d in ["last1", "runmean", "first3"]:
        _, _, Y, Dm, S = mc_mse(d, 1.0, R=20000, seed=7)
        Dd = Y.mean(1) - Dm.mean(1); Dl = S.mean(1) - Dm.mean(1)
        put(f"seqth_{d}_a_c_mc", float((Dd * Dl).sum() / (Dl ** 2).sum()), 4)
        x = (S - Dm)[:, 1:].ravel(); r = (Y - Dm)[:, 1:].ravel()
        put(f"seqth_{d}_a_ind_mc", float((x * r).sum() / (x * x).sum()), 4)
    # H scaling with crowd size for the running mean
    hs = []
    for a in [0.4, 0.5, 0.55, 0.7]:
        for nn in [10, 37, 100, 300, 1000]:
            mom = design_moments("runmean", nn, a)
            hs.append(dict(alpha=a, n=nn, H=mom["H"], nH=nn * mom["H"]))
            put(f"hscale_a{a}_n{nn}_nH", nn * mom["H"], 4)
    HS = pd.DataFrame(hs)
    for nn in [10, 37, 100, 1000]:
        put(f"hscale_first1_n{nn}_H", design_moments("first1", nn, 0.55)["H"], 4)
        put(f"hscale_last1_n{nn}_nH", nn * design_moments("last1", nn, 0.55)["H"], 4)
    return T, MC, SEQTH, HS


# =============================================================================
# 6. Semi-synthetic sequential platform
# =============================================================================
DESIGNS = ["last1", "last3", "runmean", "rand3", "first5", "first3", "first1"]
KNN = 25


def seq_display(Y, t, design, rngl):
    if design == "runmean":
        return Y[:, :t].mean(1), np.full(Y.shape[0], t)
    if design.startswith("first"):
        k = min(int(design[5:]), t); return Y[:, :k].mean(1), np.full(Y.shape[0], k)
    if design.startswith("last"):
        k = int(design[4:]); lo = max(0, t - k); return Y[:, lo:t].mean(1), np.full(Y.shape[0], t - lo)
    if design.startswith("rand"):
        k = min(int(design[4:]), t)
        idx = np.argsort(rngl.random((Y.shape[0], t)), axis=1)[:, :k]
        return np.take_along_axis(Y[:, :t], idx, 1).mean(1), np.full(Y.shape[0], k)
    raise ValueError(design)


def accuracy_percentile(errors):
    """One-based within-crowd mean rank divided by the sample size, including ties."""
    return pd.Series(np.asarray(errors)).rank(method="average", pct=True).to_numpy()


class Donor:
    """Exact K-nearest-neighbour resampling of response behaviour."""

    def __init__(self, key, val, K=KNN):
        # Preserve the canonical record order within every equal key.
        o = np.argsort(key, kind="stable")
        self.k, self.v, self.K = key[o], val[o], K
        self.mid = (self.k[:-K] + self.k[K:]) / 2
        self.lo_k, self.hi_k = self.k[0], self.k[-1]

    def draw(self, x, u):
        lo = np.clip(np.searchsorted(self.mid, x, side="left"), 0, len(self.k) - self.K)
        return self.v[lo + np.minimum((u * self.K).astype(int), self.K - 1)]


def make_donors(dn, a_b):
    # The four fields uniquely identify an observation in the harmonized data.
    # Exact midpoint ties use the leftmost ordered 25-neighbour window.
    record = ["network", "group_number", "task", "subject_id"]
    if dn[record].isna().any().any() or dn.duplicated(record).any():
        raise ValueError("Donors require a complete and unique group-task-subject key")
    dn = dn.sort_values(record)
    d = dn[dn.lx.abs() > 0.01]
    rho = ((d.y2 - d.d1) / (d.s - d.d1)).values
    lo, hi = np.percentile(rho, [1, 99]); rho = np.clip(rho, lo, hi)
    out = {"ratio": Donor(d.lx.values, rho)}
    resid = (dn.r - a_b * dn.x).values
    out["additive"] = Donor(dn.x.values, resid)
    # accuracy terciles (within-crowd rank of |s - truth|)
    err_rank = (d.s - d.truth).abs().groupby(d.GT).transform(accuracy_percentile).to_numpy()
    out["acc"] = [Donor(d.lx.values[(err_rank > lo_) & (err_rank <= hi_)], rho[(err_rank > lo_) & (err_rank <= hi_)])
                  for lo_, hi_ in [(-1, 1 / 3), (1 / 3, 2 / 3), (2 / 3, 2)]]
    for arm in ARMS:
        m = (d.network == arm).values
        out["ratio_" + TAG[arm]] = Donor(d.lx.values[m], rho[m])
    out["support"] = (d.lx.min(), d.lx.max())
    return out


def simulate(s, theta, sd, design, R, orders, U, donors, dgp="ratio", a_b=0.55, extra=None, hidden_fed=False):
    """Simulate one crowd under a display design; returns arrays of crowd means and diagnostics."""
    n = len(s)
    S = s[orders]
    Y = np.zeros_like(S); Dm = np.zeros_like(S)
    Y[:, 0] = S[:, 0]; Dm[:, 0] = Y[:, 0]
    rngl = np.random.default_rng(extra["disp_seed"])
    floor_binds, outside = 0, 0
    if dgp == "acc":
        # Each order permutes the same private estimates, so rank once per crowd.
        rk = accuracy_percentile(np.abs(s - theta))[orders]
    for t in range(1, n):
        src = S if hidden_fed else Y
        d, k = seq_display(src, t, design, rngl)
        st = S[:, t]
        x = np.log(st / d)
        outside += int(((x < donors["support"][0]) | (x > donors["support"][1])).sum())
        if dgp == "additive":
            e = donors["additive"].draw((st - d) / sd, U[:, t])
            y = d + a_b * (st - d) + sd * e
        else:
            if dgp == "acc":
                rho = np.empty(len(x))
                for j, D_ in enumerate(donors["acc"]):
                    m = (rk[:, t] > [-1, 1 / 3, 2 / 3][j]) & (rk[:, t] <= [1 / 3, 2 / 3, 2][j])
                    rho[m] = D_.draw(x[m], U[m, t])
            elif dgp in ("ratio_cen", "ratio_dec"):
                rho = donors[dgp].draw(x, U[:, t])
            else:
                rho = donors["ratio"].draw(x, U[:, t])
            if dgp == "shift_down":
                rho = rho - 0.10
            elif dgp == "shift_up":
                rho = np.minimum(rho + 0.10, 1.0)
            elif dgp == "size":
                rho = 1 - (1 - rho) * (1 + 0.15 * np.log(k))
            elif dgp == "copy":
                rho = np.where(extra["V"][:, t] < 0.2 * t / (n - 1), 0.0, rho)
            elif dgp == "shock":
                rho = rho + extra["shock"][:, 0]
            y = d + rho * (st - d)
        fl = np.minimum(st, d) / 10
        floor_binds += int((y < fl).sum())
        y = np.maximum(y, fl)
        Y[:, t] = y; Dm[:, t] = d
    return dict(S=S, Y=Y, D=Dm, floor=floor_binds, outside=outside, steps=(n - 1) * S.shape[0])


def make_folds(groups_by_type, seed):
    rs = np.random.default_rng(seed)
    folds = [set(), set(), set()]
    for typ, gs in groups_by_type.items():
        gs = list(rs.permutation(gs))
        for i, g in enumerate(gs):
            folds[i % 3].add(g)
    return folds


def calib_from(net_cal, cf_cal):
    Bc = Becker(net_cal, cf_cal)
    f = Bc.fit(np.arange(len(net_cal)), np.arange(len(cf_cal)))
    tr = net_cal[(net_cal.s > 0) & np.isfinite(net_cal.lx) & np.isfinite(net_cal.lr)]
    f["iso"] = IsotonicRegression(out_of_bounds="clip").fit(tr.lr.values, tr.lx.values)
    return f


def sequential_study(net, b, partition_seed=0, designs=DESIGNS, dgps=("ratio",), R=100, R_cal=20,
                     native=True, validation=False):
    """Replay with a three-way split: donor groups, calibration groups and target groups are disjoint."""
    base = b.dropna(subset=["s"]).copy()
    base = base[screen(base, ["s"], "GT")]
    tasks = {gt: (g.s.values.astype(float), g.truth.iloc[0], g.sd_pool.iloc[0], g.G.iloc[0], g.network.iloc[0])
             for gt, g in base.groupby("GT")}
    if partition_seed == 0:
        put("seq_tasks", len(tasks)); put("seq_mean_n", float(np.mean([len(t[0]) for t in tasks.values()])), 1)
        put("seq_R", R)
    gtype = {}
    for gt, (_, _, _, G, nw) in tasks.items():
        gtype[G] = nw
    by_type = {t: sorted([g for g, v in gtype.items() if v == t]) for t in ["Centralized", "Decentralized", "Solo"]}
    folds = make_folds(by_type, SEED + 100 + partition_seed)
    cf_net = crowd_table(net)
    # common random numbers per crowd
    crn = {}
    for i, (gt, (s, th, sd, G, nw)) in enumerate(sorted(tasks.items())):
        r_ = np.random.default_rng(SEED + 1000 + i)
        crn[gt] = dict(orders=np.stack([r_.permutation(len(s)) for _ in range(R)]), U=r_.random((R, len(s))),
                       V=r_.random((R, len(s))), shock=r_.normal(0, 0.10, (R, 1)), disp_seed=SEED + 5000 + i)
    results, diag = [], []
    for fi in range(3):
        tgt = folds[fi]
        others = [j for j in range(3) if j != fi]
        for rot, (di, ci) in enumerate([(others[0], others[1]), (others[1], others[0])]):
            donG, calG = folds[di], folds[ci]
            dn = net[net.G.isin(donG)]
            xw, rw = wins(dn.x.values), wins(dn.r.values)
            a_b = float((xw * rw).sum() / (xw * xw).sum())
            donors = make_donors(dn, a_b)
            ncal = net[net.G.isin(calG)]; ccal = cf_net[cf_net.G.isin(calG)]
            f = calib_from(ncal, ccal)
            mom_cache = {}
            for design in designs:
                # design-matched calibration crowds (elicit-then-show on the deployed design)
                nat = {}
                if native:
                    calT = [gt for gt, v in tasks.items() if v[3] in calG]
                    acc = {"post": [], "hid": []}
                    for gt in calT:
                        s, th, sd, G, nw = tasks[gt]
                        c = crn[gt]
                        for hf, key in [(False, "post"), (True, "hid")]:
                            sim = simulate(s, th, sd, design, R_cal, c["orders"][:R_cal], c["U"][:R_cal], donors,
                                           "ratio", a_b, {k: (v[:R_cal] if hasattr(v, "shape") else v) for k, v in c.items()},
                                           hidden_fed=hf)
                            Dd = (sim["Y"].mean(1) - sim["D"].mean(1)) / sd; Dl = (sim["S"].mean(1) - sim["D"].mean(1)) / sd
                            acc[key].append(np.column_stack([Dd, Dl]))
                    A = np.vstack(acc["post"]); Ah = np.vstack(acc["hid"])
                    nat["a_post"] = float((A[:, 0] * A[:, 1]).sum() / (A[:, 1] ** 2).sum())
                    nat["u_rec"] = max(1.0, float((A[:, 0] * A[:, 1]).sum() / (A[:, 0] ** 2).sum()))
                    nat["a_hid"] = float((Ah[:, 0] * Ah[:, 1]).sum() / (Ah[:, 1] ** 2).sum())
                    diag.append(dict(part=partition_seed, fold=fi, rot=rot, design=design, a_b=a_b, aI=f["aI"],
                                     aC=f["aC"], aM=f["aM"], **nat))
                for gt in [g for g, v in tasks.items() if v[3] in tgt]:
                    s, th, sd, G, nw = tasks[gt]
                    n = len(s); c = crn[gt]
                    key = (design, n)
                    if key not in mom_cache:
                        mom_cache[key] = design_moments(design, n, f["aC"], R=500)
                    u_pi = max(1.0, u0_formula(mom_cache[key], f["aC"], f["sig2"], f["sige2"]["resid"]))
                    for dgp in dgps:
                        orders = c["orders"]
                        if dgp == "experts_first":
                            orders = np.tile(np.argsort(np.abs(s - th) + 1e-9 * np.arange(n)), (R, 1))
                        elif dgp == "novices_first":
                            orders = np.tile(np.argsort(-np.abs(s - th) + 1e-9 * np.arange(n)), (R, 1))
                        dg = "ratio" if dgp in ("experts_first", "novices_first") else dgp
                        sim = simulate(s, th, sd, design, R, orders, c["U"], donors, dg, a_b, c)
                        S, Y, Dm = sim["S"], sim["Y"], sim["D"]
                        mS, mY, mD = S.mean(1), Y.mean(1), Dm.mean(1)
                        pc = Dm * np.exp(f["iso"].predict(np.log(Y / Dm).ravel()).reshape(Y.shape))
                        pc[:, 0] = Y[:, 0]
                        est = {"HIDE": mS, "SHOW": mY, "SCI": mD + (mY - mD) / f["aI"], "SCM": mD + (mY - mD) / f["aM"],
                               "SCC": mD + (mY - mD) / f["aC"], "PI": mD + u_pi * (mY - mD), "PC": pc.mean(1)}
                        if native:
                            est["SCCn"] = mD + (mY - mD) / nat["a_post"]
                            est["SCCh"] = mD + (mY - mD) / nat["a_hid"]
                            est["SCRn"] = mD + nat["u_rec"] * (mY - mD)
                        out = dict(part=partition_seed, fold=fi, rot=rot, design=design, dgp=dgp, GT=gt, G=G, type=nw,
                                   n=n, u_pi=u_pi, floor=sim["floor"] / sim["steps"], outside=sim["outside"] / sim["steps"])
                        for e, M in est.items():
                            out["mse_" + e] = float(np.mean(((M - th) / sd) ** 2))
                            out["ms_rec_" + e] = float(np.mean(((M - mS) / sd) ** 2))
                        out["cross_SHOW"] = float(np.mean(2 * (mY - mS) / sd * (mS - th) / sd))
                        out["ind_s"] = float(np.mean(np.abs(S - th) / th))
                        out["ind_y"] = float(np.mean(np.abs(Y - th) / th))
                        results.append(out)
    return pd.DataFrame(results), pd.DataFrame(diag)


def summarize_sequential(D, tag="seq", Bdraws=2000, ests=("SHOW", "SCI", "SCM", "SCC", "SCCn", "SCCh", "SCRn", "PI", "PC")):
    """Average over the two role assignments per target crowd, then group bootstrap over target groups."""
    ests = [e for e in ests if "mse_" + e in D.columns]
    agg = D.groupby(["design", "GT", "G", "type"]).mean(numeric_only=True).reset_index()
    rng = np.random.default_rng(SEED + 81)
    rows = []
    for design, g in agg.groupby("design"):
        g = g.reset_index(drop=True)
        row = dict(design=design)
        for e in ["HIDE"] + list(ests):
            row["mse_" + e] = g["mse_" + e].mean()
            row["rec_" + e] = np.sqrt(g["ms_rec_" + e].mean())
            if e != "HIDE":
                row["excess_" + e] = (g["mse_" + e] - g.mse_HIDE).mean()
        row["ind_s"], row["ind_y"] = g.ind_s.mean(), g.ind_y.mean()
        row["floor"], row["outside"] = g.floor.mean(), g.outside.mean()
        row["cross_SHOW"] = g.cross_SHOW.mean()
        types = {t: g[g.type == t].G.unique() for t in g.type.unique()}
        gi = {G: np.where(g.G.values == G)[0] for G in g.G.unique()}
        bs = {e: [] for e in ests}; br = []
        for _ in range(Bdraws):
            sel = np.concatenate([gi[G] for t, gs in types.items() for G in rng.choice(gs, len(gs))])
            ex = {e: (g["mse_" + e].values[sel] - g.mse_HIDE.values[sel]).mean() for e in ests}
            for e in ests:
                bs[e].append(ex[e])
            br.append(1 - ex["SCC"] / ex["SHOW"] if ex["SHOW"] > 0 else np.nan)
        for e in ests:
            row["excess_lo_" + e], row["excess_hi_" + e] = pct(bs[e], 2.5), pct(bs[e], 97.5)
            if e != "SHOW":
                d = np.array(bs[e]) - np.array(bs["SHOW"])
                row["d_lo_" + e], row["d_hi_" + e] = pct(d, 2.5), pct(d, 97.5)
        row["removed_SCC"] = 1 - row["excess_SCC"] / row["excess_SHOW"]
        br = np.array(br)
        row["removed_SCC_lo"], row["removed_SCC_hi"] = np.nanpercentile(br, 2.5), np.nanpercentile(br, 97.5)
        for e in ests:
            if e != "SHOW":
                row["removed_" + e] = 1 - row["excess_" + e] / row["excess_SHOW"]
        rows.append(row)
    T = pd.DataFrame(rows)
    T["order"] = T.design.map({d: i for i, d in enumerate(DESIGNS)})
    T = T.sort_values("order").drop(columns="order").reset_index(drop=True)
    for _, r in T.iterrows():
        for c in T.columns:
            if c != "design":
                put(f"{tag}_{r.design}_{c}", r[c], 4)
    return T


def replay_validation(net, partition_seed=0, R=100):
    """Simulate round-2 posts for held-out network groups at their actual logged displays and compare
    simulated with observed behaviour."""
    cf = crowd_table(net)
    groups_by_type = {a: sorted(net[net.network == a].G.unique()) for a in ARMS}
    folds = make_folds(groups_by_type, SEED + 200 + partition_seed)
    rows = []
    for fi in range(3):
        tgt = folds[fi]
        donG = set().union(*[folds[j] for j in range(3) if j != fi])
        dn = net[net.G.isin(donG)]
        xw, rw = wins(dn.x.values), wins(dn.r.values)
        a_b = float((xw * rw).sum() / (xw * xw).sum())
        donors = make_donors(dn, a_b)
        for gt, g in net[net.G.isin(tgt)].groupby("GT"):
            r_ = np.random.default_rng(zlib.crc32(gt.encode()))
            s, d, th, sd = g.s.values, g.d1.values, g.truth.iloc[0], g.sd_pool.iloc[0]
            obs = dict(stay=float((g.y2 == g.s).mean()), adopt=float((np.isclose(g.y2, g.d1) & ~np.isclose(g.s, g.d1)).mean()),
                       disp=float((g.y2.mean() - g.s.mean()) / sd),
                       cross=float(2 * (g.y2.mean() - g.s.mean()) / sd * (g.s.mean() - th) / sd),
                       dmse=float(((g.y2.mean() - th) / sd) ** 2 - ((g.s.mean() - th) / sd) ** 2),
                       dind=float(((g.y2 - th).abs() / th - (g.s - th).abs() / th).mean()))
            rows.append(dict(GT=gt, network=g.network.iloc[0], dgp="observed", **obs))
            U = r_.random((R, len(s)))
            err_rank = accuracy_percentile((g.s - th).abs())
            for dgp in ["ratio", "additive", "acc"]:
                x = np.log(s / d)
                if dgp == "ratio":
                    rho = np.stack([donors["ratio"].draw(x, U[i]) for i in range(R)])
                    Y = d + rho * (s - d)
                elif dgp == "acc":
                    rho = np.empty((R, len(s)))
                    for j, D_ in enumerate(donors["acc"]):
                        m = (err_rank > [-1, 1 / 3, 2 / 3][j]) & (err_rank <= [1 / 3, 2 / 3, 2][j])
                        if m.any():
                            rho[:, m] = np.stack([D_.draw(x[m], U[i, m]) for i in range(R)])
                    Y = d + rho * (s - d)
                else:
                    e = np.stack([donors["additive"].draw((s - d) / sd, U[i]) for i in range(R)])
                    Y = d + a_b * (s - d) + sd * e
                Y = np.maximum(Y, np.minimum(s, d) / 10)
                mY = Y.mean(1)
                rows.append(dict(GT=gt, network=g.network.iloc[0], dgp=dgp,
                                 stay=float(np.mean(np.isclose(Y, s))),
                                 adopt=float(np.mean(np.isclose(Y, d) & ~np.isclose(s, d))),
                                 disp=float(np.sqrt(np.mean(((mY - s.mean()) / sd) ** 2))),
                                 cross=float(np.mean(2 * (mY - s.mean()) / sd * (s.mean() - th) / sd)),
                                 dmse=float(np.mean(((mY - th) / sd) ** 2) - ((s.mean() - th) / sd) ** 2),
                                 dind=float(np.mean(np.abs(Y - th) / th - np.abs(s - th) / th))))
    V = pd.DataFrame(rows)
    out = []
    for (arm, dgp), g in V.groupby(["network", "dgp"]):
        row = dict(network=arm, dgp=dgp, stay=g.stay.mean(), adopt=g.adopt.mean(),
                   disp_rms=np.sqrt((g.disp ** 2).mean()) if dgp == "observed" else np.sqrt((g.disp ** 2).mean()),
                   cross=g.cross.mean(), dmse=g.dmse.mean(), dind=g.dind.mean())
        out.append(row)
        for k, v in row.items():
            if k not in ("network", "dgp"):
                put(f"val_{TAG[arm]}_{dgp}_{k}", v, 4)
    return pd.DataFrame(out)


# =============================================================================
# 7. Tables (LaTeX)
# =============================================================================
def f3(v, nd=3):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{nd}f}"


def ci(lo, hi, nd=3):
    return f"[{lo:.{nd}f}, {hi:.{nd}f}]"


LABB = {"HIDE": "Hide (target)", "SHOW": "Show", "DISP": "Display only", "SCI": "SC-I", "SCM": "SC-M",
        "SCC": "SC-C", "SCR": "SC-R", "PI": "Plug-in", "PC": "PC", "LPC": "Linear PC"}


def write_tables(out):
    T = os.path.join(out, "tables_tex"); os.makedirs(T, exist_ok=True)
    N = NUM
    # Table 1: response function
    lines = [r"\begin{tabular}{lccc}", r"\toprule", r" & Pooled & Star & Regular \\", r"\midrule",
             r"\multicolumn{4}{l}{\textit{A. Regression of the post on the private estimate and the display}}\\"]
    def row(lbl, k, se=None, nd=3):
        vals = []
        for s in ["pooled", "centralized", "decentralized"]:
            v = f3(N[f"rf_{s}_{k}"], nd)
            if se:
                v += f" ({N[f'rf_{s}_{se}']:.{nd}f})"
            vals.append(v)
        return f"{lbl} & " + " & ".join(vals) + r" \\"
    lines += [row("Private estimate", "b_s", "se_s"), row("Display", "b_d", "se_d"), row("Constant", "const", "se_const"),
              row("$R^2$ (levels)", "r2"), row("$R^2$ (revision: $y_i-s_i$ on $d_i-s_i$)", "rev_r2"),
              r"\multicolumn{4}{l}{\textit{B. Self-weight and individual behavior}}\\",
              row("Self-weight $\\hat\\alpha$ (through origin)", "alpha_ind"), row("Median response ratio", "median_ratio"),
              row("Share unchanged ($y_i=s_i\\neq d_i$)", "share_stay"), row("Share adopting the display", "share_adopt"),
              row("Share with $s_i=d_i$", "share_tie"),
              row("Residual SD", "resid_sd"), row("Residual SD (robust)", "resid_sd_robust"),
              r"Person-tasks & " + " & ".join(f"{int(N[f'rf_{s}_n']):,}" for s in ["pooled", "centralized", "decentralized"]) + r" \\",
              r"Crowds / groups & " + " & ".join(f"{int(N[f'rf_{s}_crowds'])} / {int(N[f'rf_{s}_groups'])}" for s in ["pooled", "centralized", "decentralized"]) + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tab1_response.tex"), "w").write("\n".join(lines) + "\n")
    # Table 2: Becker crowd results
    ests = ["SHOW", "DISP", "SCI", "SCM", "SCC", "SCR", "PI", "PC"]
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & Distance to & Change vs.\ Show & MSE vs. & Change vs.\ Show & Abs.\ rel.\ error \\",
             r"Estimator & hidden mean (SD) & [95\% CI] & truth (SD$^2$) & [95\% CI] & mean / median \\", r"\midrule"]
    for arm, nm in [("cen", "A. Star networks (58 crowds, 13 groups)"), ("dec", "B. Regular networks (59 crowds, 13 groups)")]:
        lines.append(r"\multicolumn{6}{l}{\textit{" + nm + r"}}\\")
        lines.append(f"Hide (target) & 0 & & {f3(N[f'{arm}_HIDE_mse'])} & & {f3(N[f'{arm}_HIDE_relmean'])} / {f3(N[f'{arm}_HIDE_relmed'])}" + r" \\")
        for e in ests:
            if e == "SHOW":
                c1 = c2 = ""
            else:
                c1 = f"{N[f'{arm}_d_{e}_SHOW_rec']:+.3f} " + ci(N[f'{arm}_d_{e}_SHOW_rec_lo'], N[f'{arm}_d_{e}_SHOW_rec_hi'])
                c2 = f"{N[f'{arm}_d_{e}_SHOW_mse']:+.3f} " + ci(N[f'{arm}_d_{e}_SHOW_mse_lo'], N[f'{arm}_d_{e}_SHOW_mse_hi'])
            lines.append(f"{LABB[e]} & {f3(N[f'{arm}_{e}_rec'])} & {c1} & {f3(N[f'{arm}_{e}_mse'])} & {c2} & "
                         f"{f3(N[f'{arm}_{e}_relmean'])} / {f3(N[f'{arm}_{e}_relmed'])}" + r" \\")
        if arm == "cen":
            lines.append(r"\addlinespace")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tab2_becker.tex"), "w").write("\n".join(lines) + "\n")
    return T


def write_tables_lorenz(T5, T):
    N = NUM
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{Aggregated display (mean of all 12)} & \multicolumn{3}{c}{Full information (proxy: mean of all 12)}\\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
             r"Estimator & Bias & Log-MSE & Distance to hidden & Bias & Log-MSE & Distance to hidden \\", r"\midrule"]
    for e in ["HIDE", "SHOW", "SCI", "SCC", "SCR", "PC"]:
        cells = []
        for cond in ["aggregated", "full_info"]:
            tag = f"lz_{cond}"
            rec = "0" if e == "HIDE" else f"{N[f'{tag}_{e}_rec_rms']:.3f} {ci(N[f'{tag}_{e}_rec_lo'], N[f'{tag}_{e}_rec_hi'])}"
            cells += [f3(N[f"{tag}_{e}_bias"]), f3(N[f"{tag}_{e}_logMSE"]), rec]
        lines.append(f"{LABB[e]} & " + " & ".join(cells) + r" \\")
    lines += [r"\midrule",
              f"Self-weight $\\hat\\alpha$ (SC-I) / crowd slope $\\hat a_c$ & \\multicolumn{{3}}{{c}}{{{N['lz_aggregated_aI']:.3f} / {N['lz_aggregated_aC']:.3f}}} & \\multicolumn{{3}}{{c}}{{{N['lz_full_info_aI']:.3f} / {N['lz_full_info_aC']:.3f}}}" + r" \\",
              f"Person-tasks / crowds / sessions & \\multicolumn{{3}}{{c}}{{{int(N['lz_aggregated_n'])} / {int(N['lz_aggregated_crowds'])} / {int(N['lz_aggregated_sessions'])}}} & \\multicolumn{{3}}{{c}}{{{int(N['lz_full_info_n'])} / {int(N['lz_full_info_crowds'])} / {int(N['lz_full_info_sessions'])}}}" + r" \\",
              r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tab3_lorenz.tex"), "w").write("\n".join(lines) + "\n")


DLAB = {"last1": "Last post", "last3": "Mean of last 3 posts", "runmean": "Running mean of all posts",
        "rand3": "Mean of 3 random earlier posts", "first5": "Mean of first 5 posts", "first3": "Mean of first 3 posts",
        "first1": "First post"}


def write_table_seq(T4, T4acc, T):
    lines = [r"\begin{tabular}{lccccccccc}", r"\toprule",
             r" & & \multicolumn{4}{c}{Distance-matched responses} & \multicolumn{3}{c}{Accuracy-matched responses} & Indiv.\ \\",
             r"\cmidrule(lr){3-6}\cmidrule(lr){7-9}",
             r"Display design & $H$ & Show & SC-C & Plug-in & SC-C removes & Show & SC-C & Plug-in & error \\", r"\midrule"]
    for (_, r), (_, q) in zip(T4.iterrows(), T4acc.iterrows()):
        Hd = NUM[f"seqth_{r.design}_H"]
        rem = ("n.m." if r.excess_SHOW < 0.02 else
               f"{100 * r.removed_SCC:.0f}\\% [{100 * r.removed_SCC_lo:.0f}, {100 * r.removed_SCC_hi:.0f}]")
        cells = [f"{Hd:.3f}", f"{r.excess_SHOW:.3f}", f"{r.excess_SCC:.3f}", f"{r.excess_PI:.3f}", rem,
                 f"{q.excess_SHOW:.3f}", f"{q.excess_SCC:.3f}", f"{q.excess_PI:.3f}", f"{r.ind_y:.3f}"]
        lines.append(f"{DLAB[r.design]} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tab4_sequential.tex"), "w").write("\n".join(lines) + "\n")


# =============================================================================
# main
# =============================================================================
def main(data, out, quick=False):
    os.makedirs(out, exist_ok=True)
    t0 = time.time()
    b = load_becker(os.path.join(data, "becker2017.csv"))
    net, netO, netN, solo = prepare_becker(b)
    cf = crowd_table(net)
    T1, dist = response_function(net, solo)
    B, P, fits = evaluate_becker(net, cf, solo)
    BOOT = refit_bootstrap(B, P, Bdraws=200 if quick else 2000)
    fixed_bootstraps(P, Bdraws=200 if quick else 2000)
    jackknife(B, P)
    K = kappa_curves(P)
    LC = learning_curve(B, draws=20 if quick else 200)
    IND = individual_recon(B, P, fits)
    ROB = robustness_becker(net, netO, netN, cf)
    round3_check(net)
    lz = load_lorenz(os.path.join(data, "lorenz2011.csv"))
    T5, RL = evaluate_lorenz(lz, Bdraws=200 if quick else 2000)
    TT, MC, SEQTH, HS = theory_check()
    R = dict(T1=T1, dist=dist, P=P, K=K, LC=LC, IND=IND, ROB=ROB, T5=T5, TT=TT, MC=MC, SEQTH=SEQTH, HS=HS, net=net, cf=cf)
    put("runtime_seconds_part1", time.time() - t0, 1)
    return R
