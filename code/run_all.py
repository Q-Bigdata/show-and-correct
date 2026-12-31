#!/usr/bin/env python3
"""Generate numerical results, tables, TeX macros and seven plots.

Run python code/run_all.py --data data --out output from the repository root.
The schematic in Figure 1 uses the separate TikZ source in diagram/.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import show_and_correct as sc  # noqa: E402
import sequential_field as sf  # noqa: E402
import figures as fg  # noqa: E402

SCENARIOS = ["ratio", "additive", "acc", "ratio_cen", "ratio_dec", "shift_down", "shift_up", "size", "copy",
             "shock", "experts_first", "novices_first"]
SC_DESIGNS = ["last3", "runmean", "first3", "first1"]


def run_sequential(net, b, quick=False):
    D, DIAG = sc.sequential_study(net, b, partition_seed=0, designs=sc.DESIGNS, dgps=("ratio", "acc"),
                                  R=30 if quick else 100, R_cal=10 if quick else 20, native=True)
    T4 = sc.summarize_sequential(D[D.dgp == "ratio"], tag="seq", Bdraws=200 if quick else 2000)
    T4acc = sc.summarize_sequential(D[D.dgp == "acc"], tag="seqacc", Bdraws=200 if quick else 2000)
    for d, g in D[D.dgp == "ratio"].groupby("design"):
        sc.put(f"seq_{d}_u_pi_mean", g.u_pi.mean(), 3)
    for d, g in DIAG.groupby("design"):
        for k in ["a_post", "a_hid", "u_rec", "aC", "aI", "aM", "a_b"]:
            sc.put(f"seqcal_{d}_{k}", g[k].mean(), 4)
    for k in ["aC", "aI", "aM", "a_b"]:
        sc.put(f"seqcal_{k}_min", DIAG[k].min(), 3); sc.put(f"seqcal_{k}_max", DIAG[k].max(), 3)
    # partition sensitivity
    parts = []
    for p in range(1, 2 if quick else 5):
        Dp, _ = sc.sequential_study(net, b, partition_seed=p, designs=SC_DESIGNS, dgps=("ratio",),
                                    R=30 if quick else 100, R_cal=10, native=False)
        Tp = sc.summarize_sequential(Dp, tag=f"part{p}", Bdraws=50,
                                     ests=("SHOW", "SCI", "SCM", "SCC", "PI", "PC"))
        Tp["part"] = p
        parts.append(Tp)
    PARTS = pd.concat(parts)
    for d in SC_DESIGNS:
        v = PARTS[PARTS.design == d].removed_SCC.values.tolist() + [sc.NUM[f"seq_{d}_removed_SCC"]]
        sc.put(f"part_{d}_removed_SCC_min", min(v), 3); sc.put(f"part_{d}_removed_SCC_max", max(v), 3)
        v = PARTS[PARTS.design == d].excess_SHOW.values.tolist() + [sc.NUM[f"seq_{d}_excess_SHOW"]]
        sc.put(f"part_{d}_excess_SHOW_min", min(v), 4); sc.put(f"part_{d}_excess_SHOW_max", max(v), 4)
    # behavioural scenarios
    S, _ = sc.sequential_study(net, b, partition_seed=0, designs=SC_DESIGNS,
                               dgps=tuple(x for x in SCENARIOS if x not in ("ratio", "acc")),
                               R=30 if quick else 100, native=False)
    S = pd.concat([S, D[D.design.isin(SC_DESIGNS)]], ignore_index=True)
    scen = []
    for dgp, g in S.groupby("dgp"):
        T = sc.summarize_sequential(g, tag=f"sc_{dgp}", Bdraws=100 if quick else 500,
                                    ests=("SHOW", "SCI", "SCM", "SCC", "PI", "PC"))
        T["dgp"] = dgp
        scen.append(T)
    SCEN = pd.concat(scen)
    VAL = sc.replay_validation(net, R=30 if quick else 100)
    return dict(D=D, DIAG=DIAG, T4=T4, T4acc=T4acc, PARTS=PARTS, SCEN=SCEN, VAL=VAL)


# ----------------------------------------------------------------------------- tables
def f3(v, nd=3):
    if v is None or (isinstance(v, float) and (np.isnan(v) or np.isinf(v))):
        return "--"
    return f"{v:.{nd}f}"


def tables(R, S, out):
    T = sc.write_tables(out)
    sc.write_tables_lorenz(R["T5"], T)
    sc.write_table_seq(S["T4"], S["T4acc"], T)
    N = sc.NUM
    # EC: Monte Carlo check
    MC = R["MC"]
    names = {"regular": "Regular ring", "runmean": "Sequential, running mean", "first3": "Sequential, first 3 posts",
             "star": "Star"}
    L = [r"\begin{tabular}{lcccc}", r"\toprule", r"Design & $u$ & Exact MSE & Monte Carlo MSE (SE) & Difference / SE \\",
         r"\midrule"]
    for _, r in MC.iterrows():
        L.append(f"{names[r.design]} & {r.u:.3f} & {r.exact:.4f} & {r.mc:.4f} ({r.se:.4f}) & {(r.mc - r.exact) / r.se:+.2f}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tabEC_montecarlo.tex"), "w").write("\n".join(L) + "\n")
    # EC: post-fed designs, moments, optimal dial and endogeneity of the crowd slope
    L = [r"\begin{tabular}{lccccccc}", r"\toprule",
         r"Design & $H$ & $q^\top\beta$ & $\|\beta\|^2$ & $u_0$ & Threshold (LHS / RHS) & $a_c$ (exact) & $a_c$ (MC) \\",
         r"\midrule"]
    for _, r in R["SEQTH"].iterrows():
        mc = N.get(f"seqth_{r.design}_a_c_mc")
        L.append(f"{sc.DLAB[r.design]} & {r.H:.3f} & {r.qb:.3f} & {r.bb:.3f} & {r.u0:.3f} & {r.lhs:.4f} / {r.rhs:.4f} & "
                 f"{r.a_c:.3f} & {f3(mc)}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tabEC_postfed.tex"), "w").write("\n".join(L) + "\n")
    # EC: H scaling
    HS = R["HS"]
    L = [r"\begin{tabular}{lccccc}", r"\toprule", r"Self-weight $\alpha$ & $n=10$ & $n=37$ & $n=100$ & $n=300$ & $n=1{,}000$ \\",
         r"\midrule"]
    for a, g in HS.groupby("alpha"):
        L.append(f"{a:.2f} & " + " & ".join(f"{v:.2f}" for v in g.sort_values("n").nH) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tabEC_hscale.tex"), "w").write("\n".join(L) + "\n")
    # EC: robustness
    ROB = R["ROB"]
    L = [r"\begin{tabular}{lcccccccc}", r"\toprule",
         r" & \multicolumn{4}{c}{Star networks} & \multicolumn{4}{c}{Regular networks} \\",
         r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
         r"Specification & Distance: Show & Distance: corr. & MSE: Show & MSE: corr. & Distance: Show & Distance: corr. & MSE: Show & MSE: corr. \\",
         r"\midrule"]
    for spec, g in ROB.groupby("spec", sort=False):
        c = g[g.network == "Centralized"].iloc[0]; d = g[g.network == "Decentralized"].iloc[0]
        L.append(f"{spec.replace('%', chr(92) + '%')} & {c.rec_SHOW:.3f} & {c.rec_SC:.3f} & {c.mse_SHOW:.3f} & {c.mse_SC:.3f} & "
                 f"{d.rec_SHOW:.3f} & {d.rec_SC:.3f} & {d.mse_SHOW:.3f} & {d.mse_SC:.3f}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tabEC_robustness.tex"), "w").write("\n".join(L) + "\n")
    # EC: distance dependence
    dist = R["dist"]
    L = [r"\begin{tabular}{lcccc}", r"\toprule", r"Sextile of $|\log(s_i/d_i)|$ & Person-tasks & OLS self-weight & Median ratio & Share unchanged \\",
         r"\midrule"]
    def _bin(b):
        try:  # interval stored as "(a, b]"; the sample excludes |log(s/d)| <= 0.003
            a, c = (float(x) for x in str(b).strip("([])").split(","))
            return f"({max(a, 0.003):.3f}, {c:.3f}]"
        except ValueError:
            return str(b)
    for _, r in dist.iterrows():
        L.append(f"{_bin(r['bin'])} & {int(r.n):,} & {r.alpha_ind:.3f} & {r.median_ratio:.3f} & {r.share_stay:.3f}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tabEC_distance.tex"), "w").write("\n".join(L) + "\n")
    # EC: individual reconstructions (star networks)
    IND = R["IND"]
    lab = {"y2": "Post (no correction)", "PC": "PC (isotonic log-ratio)", "LPC": "Linear predictive (Prop. 6)",
           "SCC": "SC-C (structural)", "SCI": "SC-I (structural)"}
    L = [r"\begin{tabular}{lcccc}", r"\toprule",
         r"Reconstruction & Non-positive & Median $|\log(\hat s_i/s_i)|$ & Rank corr.\ with $s_i$ & Within-crowd SD of logs \\",
         r"\midrule"]
    for _, r in IND[IND.arm == "Centralized"].iterrows():
        L.append(f"{lab[r.est]} & {int(r.nonpos)} & {r.medlog:.3f} & {r.spear:.3f} & {r.logsd:.3f}" + r" \\")
    L.append(f"Private estimates (target) & 0 & 0 & 1 & {N['cen_ind_logsd_s']:.3f}" + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tabEC_individual.tex"), "w").write("\n".join(L) + "\n")
    # EC: Lorenz display proxies
    T5 = R["T5"]
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Condition & Display used for correction & Show & SC-I & SC-C & SC-R \\", r"\midrule"]
    dl = {"d_mean12": "Mean of all 12 (protocol)", "d_loo": "Mean of the other 11", "d_median12": "Median of all 12",
          "d_geo12": "Geometric mean of all 12"}
    for (cond, disp), g in T5.groupby(["condition", "display"], sort=False):
        v = {e: g[g.estimator == e].rec_rms.iloc[0] for e in ["SHOW", "SCI", "SCC", "SCR"]}
        if disp == "d_geo12":
            v["SCC"] = np.nan
        L.append(f"{'Aggregated' if cond == 'aggregated' else 'Full information'} & {dl[disp]} & " +
                 " & ".join(f3(v[e]) for e in ["SHOW", "SCI", "SCC", "SCR"]) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tabEC_lorenz_proxies.tex"), "w").write("\n".join(L) + "\n")
    # EC: sequential scenarios
    SCEN = S["SCEN"]
    slab = {"ratio": "Baseline (ratio resampling)", "additive": "Additive residuals", "acc": "Accuracy-matched donors",
            "ratio_cen": "Star-network donors only", "ratio_dec": "Regular-network donors only",
            "shift_down": "More deference ($\\rho-0.10$)", "shift_up": "Less deference ($\\rho+0.10$)",
            "size": "Deference grows with posts shown", "copy": "Copying rises with arrival",
            "shock": "Shared crowd-level shock", "experts_first": "Most accurate arrive first",
            "novices_first": "Least accurate arrive first"}
    L = [r"\begin{tabular}{lcccccccc}", r"\toprule",
         r" & \multicolumn{2}{c}{Running mean} & \multicolumn{2}{c}{Mean of first 3} & \multicolumn{2}{c}{First post} & \multicolumn{2}{c}{Mean of last 3} \\",
         r"\cmidrule(lr){2-3}\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
         r"Response scenario & Show & SC-C & Show & SC-C & Show & SC-C & Show & SC-C \\", r"\midrule"]
    for dgp in SCENARIOS:
        g = SCEN[SCEN.dgp == dgp]
        cells = []
        for d in ["runmean", "first3", "first1", "last3"]:
            r = g[g.design == d].iloc[0]
            cells += [f"{r.excess_SHOW:.3f}", f"{r.excess_SCC:.3f}"]
        L.append(f"{slab[dgp]} & " + " & ".join(cells) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tabEC_scenarios.tex"), "w").write("\n".join(L) + "\n")
    # EC: replay validation
    VAL = S["VAL"]
    vl = {"observed": "Observed", "ratio": "Simulated: ratio resampling", "additive": "Simulated: additive residuals",
          "acc": "Simulated: accuracy-matched donors"}
    L = [r"\begin{tabular}{llcccccc}", r"\toprule",
         r"Arm & Data & Unchanged & Adopt display & RMS $(m_y-m_s)$ & $2\,\mathrm{E}[(m_y-m_s)(m_s-\theta)]$ & Show $-$ Hide MSE & Change in indiv.\ error \\",
         r"\midrule"]
    for arm in ["Centralized", "Decentralized"]:
        for dgp in ["observed", "ratio", "additive", "acc"]:
            r = VAL[(VAL.network == arm) & (VAL.dgp == dgp)].iloc[0]
            L.append(f"{'Star' if arm == 'Centralized' else 'Regular'} & {vl[dgp]} & {r.stay:.3f} & {r.adopt:.3f} & "
                     f"{r.disp_rms:.3f} & {r.cross:+.3f} & {r.dmse:+.3f} & {r.dind:+.3f}" + r" \\")
        if arm == "Centralized":
            L.append(r"\addlinespace")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tabEC_validation.tex"), "w").write("\n".join(L) + "\n")
    # EC: full sequential estimator comparison (both response generators)
    E9 = ["SHOW", "SCI", "SCM", "SCC", "SCCn", "SCCh", "SCRn", "PI", "PC"]
    L = [r"\begin{tabular}{lccccccccc}", r"\toprule",
         r"Display design & Show & SC-I & SC-M & SC-C & SC-C$^{\rm post}$ & SC-C$^{\rm hid}$ & SC-R$^{\rm d}$ & Plug-in & PC \\",
         r"\midrule"]
    for key, title in [("T4", "A. Excess MSE over hiding, distance-matched responses"),
                       ("T4acc", "B. Excess MSE over hiding, accuracy-matched responses")]:
        L.append(r"\multicolumn{10}{l}{\textit{" + title + r"}}\\")
        for _, r in S[key].iterrows():
            L.append(f"{sc.DLAB[r.design]} & " + " & ".join(f3(r['excess_' + e]) for e in E9) + r" \\")
        L.append(r"\addlinespace")
    L.append(r"\multicolumn{10}{l}{\textit{C. Distance of the crowd mean to the hidden mean (SD), distance-matched responses}}\\")
    for _, r in S["T4"].iterrows():
        L.append(f"{sc.DLAB[r.design]} & " + " & ".join(f3(r['rec_' + e]) for e in E9) + r" \\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(T, "tabEC_sequential_full.tex"), "w").write("\n".join(L) + "\n")


def figures(R, S, out, helpers=None):
    helpers = helpers or {}
    F = os.path.join(out, "figures"); os.makedirs(F, exist_ok=True)
    fg.style(helpers.get("apply_figure_style"))
    lt = helpers.get("panel_letter"); chk = helpers.get("check_figure")
    N = sc.NUM
    specs = [("fig2_theory_mse.png", lambda p: fg.fig_theory(R["TT"], R["MC"], N, p)),
             ("fig3_response_function.png", lambda p: fg.fig_response(R["net"], N, p, lt)),
             ("fig4_becker_recovery.png", lambda p: fg.fig_becker(R["P"], R["K"], N, p, lt)),
             ("fig5_lorenz_bias.png", lambda p: fg.fig_lorenz(R["T5"], p)),
             ("fig6_sequential_designs.png", lambda p: fg.fig_sequential(S["T4"], N, p, lt)),
             ("fig7_field_test.png", lambda p: fg.fig_field(R["FIELD"][1], N, p, lt)),
             ("figEC1_learning_curve.png", lambda p: fg.fig_learning(R["LC"], N, p, lt))]
    import matplotlib.pyplot as plt
    for name, fn in specs:
        path = os.path.join(F, name)
        f = fn(path)
        if chk is not None:
            chk(f, path, final_width_in=6.5, min_pt=7)
        plt.close(f)


def derived_numbers(N, out):
    """Quantities quoted in the paper that are simple functions of the stored results."""
    D = {}
    D["neg_learn_net_change"] = -N["learn_net_change"]
    D["neg_learn_solo_change"] = -N["learn_solo_change"]
    D["rem_cen_SCC"] = 1 - N["cen_SCC_rec"] / N["cen_SHOW_rec"]
    D["kappaC_full"] = 1 / N["full_aC"] - 1
    D["kappaR_full"] = N["full_uR"] - 1
    D["kappaI_full"] = 1 / N["full_aI"] - 1
    n = N["becker_mean_crowd_size"]
    H = (n - 2) ** 2 / (n * (n - 1))
    a, s2, se2 = N["full_aC"], N["full_sig2"], N["full_sige2"]
    D["kappaPI_full"] = a * s2 * H / (a ** 2 * s2 * H + se2 / n) - 1
    D["ratio_star_show_hide"] = N["theory_star_mse_show"] / N["theory_mse_hide"]
    D["ratio_star_opt_hide"] = N["theory_star_mse_opt"] / N["theory_mse_hide"]
    dist = pd.read_csv(os.path.join(out, "dist.csv"))
    D["dist_s1_alpha"] = float(dist.alpha_ind.iloc[0]); D["dist_s6_alpha"] = float(dist.alpha_ind.iloc[-1])
    D["lz_gap_factor"] = float(np.exp(N["lz_aggregated_gap"]))
    D["woc_inv_aI"] = 1 / N["woc_cons_aI_all"]
    D["woc_cons_corr_DDelta"] = N["woc_cons_uR_all"] * N["woc_cons_D_rms"] / N["woc_cons_Delta_rms"]
    if "runtime_seconds" in N:
        D["runtime_minutes"] = N["runtime_seconds"] / 60
    return D


def write_numbers_tex(N, out):
    """Write value and percentage macros for finite stored and derived estimates."""
    allnum = dict(N)
    allnum.update(derived_numbers(N, out))
    L = []
    for k in sorted(allnum):
        v = allnum[k]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or v != v or abs(v) == float("inf"):
            continue
        L.append("\\defnum{%s}{%.10g}" % (k, v))
        L.append("\\defnum{pct@%s}{%.10g}" % (k, 100 * v))
    open(os.path.join(out, "tables_tex", "numbers.tex"), "w").write("\n".join(L) + "\n")
    with open(os.path.join(out, "numbers_derived.json"), "w") as fh:
        json.dump(derived_numbers(N, out), fh, indent=1, sort_keys=True)


def write_inference_table(N, out):
    rows = [("Star", "SC-C $-$ Show", "rec", "cen", "SCC_SHOW"), ("Star", "SC-R $-$ Show", "rec", "cen", "SCR_SHOW"),
            ("Star", "Plug-in $-$ Show", "rec", "cen", "PI_SHOW"), ("Star", "SC-C $-$ Show", "mse", "cen", "SCC_SHOW"),
            ("Star", "SC-R $-$ Show", "mse", "cen", "SCR_SHOW"), ("Star", "Plug-in $-$ Show", "mse", "cen", "PI_SHOW"),
            ("Star", "SC-C $-$ Hide", "mse", "cen", "SCC_HIDE"),
            ("Regular", "SC-C $-$ Show", "rec", "dec", "SCC_SHOW"), ("Regular", "SC-C $-$ Show", "mse", "dec", "SCC_SHOW"),
            ("Regular", "SC-C $-$ Hide", "mse", "dec", "SCC_HIDE")]
    f = lambda v: "--" if v is None else f"{v:+.3f}"  # noqa: E731
    L = [r"\begin{tabular}{llcccc}", r"\toprule",
         r"Arm & Contrast & Estimate & Groups (refit) & Questions & Groups $\times$ questions \\", r"\midrule"]
    for arm, lab, m, a, c in rows:
        unit = "distance" if m == "rec" else "MSE"
        g = (N.get(f"{a}_d_{c}_{m}_lo"), N.get(f"{a}_d_{c}_{m}_hi"))
        t = (N.get(f"{a}_taskboot_{c}_{m}_lo"), N.get(f"{a}_taskboot_{c}_{m}_hi"))
        w = (N.get(f"{a}_twoboot_{c}_{m}_lo"), N.get(f"{a}_twoboot_{c}_{m}_hi"))
        cell = lambda x: "--" if x[0] is None else f"[{x[0]:+.3f}, {x[1]:+.3f}]"  # noqa: E731
        L.append(f"{arm} & {lab} ({unit}) & {f(N.get(f'{a}_d_{c}_{m}'))} & {cell(g)} & {cell(t)} & {cell(w)} \\\\")
    L += [r"\bottomrule", r"\end{tabular}"]
    open(os.path.join(out, "tables_tex", "tabEC_inference.tex"), "w").write("\n".join(L) + "\n")


def save(R, S, out):
    for k in ["T1", "dist", "P", "K", "LC", "IND", "ROB", "T5", "TT", "MC", "SEQTH", "HS"]:
        R[k].to_csv(os.path.join(out, f"{k}.csv"), index=False)
    for k in ["T4", "T4acc", "PARTS", "SCEN", "VAL", "DIAG"]:
        S[k].to_csv(os.path.join(out, f"seq_{k}.csv"), index=False)
    S["D"].to_csv(os.path.join(out, "seq_crowd_level.csv.gz"), index=False)
    with open(os.path.join(out, "numbers.json"), "w") as fh:
        # Missing resampling intervals are null in strict JSON.
        clean = {k: None if isinstance(v, (float, np.floating)) and not np.isfinite(v) else v
                 for k, v in sc.NUM.items()}
        json.dump(clean, fh, indent=1, sort_keys=True, allow_nan=False)


def main(data, out, quick=False, helpers=None, draw=True, woc=None):
    """data: folder with becker2017.csv and lorenz2011.csv; woc: folder with the unzipped
    Simoiu et al. (2019) files (answers/, tasks/, users/, domains/), default data/simoiu2019."""
    t0 = time.time()
    R = sc.main(data, out, quick=quick)
    b = sc.load_becker(os.path.join(data, "becker2017.csv"))
    S = run_sequential(R["net"], b, quick=quick)
    woc = woc or os.path.join(data, "simoiu2019")
    R["FIELD"] = sf.run(woc, out, sc.NUM, alpha_transport=sc.NUM["alpha_crowd_all"], B=200 if quick else 2000)
    tables(R, S, out)
    sc.put("runtime_seconds", time.time() - t0, 1)
    save(R, S, out)
    write_numbers_tex(sc.NUM, out)
    write_inference_table(sc.NUM, out)
    if draw:
        figures(R, S, out, helpers)
    return R, S


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--data", default=os.path.join(here, "..", "data"))
    ap.add_argument("--out", default=os.path.join(here, "..", "output"))
    ap.add_argument("--woc", default=None, help="folder with the unzipped Simoiu et al. (2019) files")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    main(a.data, a.out, quick=a.quick, woc=a.woc)
