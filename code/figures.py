"""Figures for the revised manuscript.  Called from run_all.py with the results of
show_and_correct.py.  Every figure is drawn at its printed width (6.5 in)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FixedLocator, FixedFormatter, NullLocator  # noqa: E402

GREY = "#8C8C8C"
COL = {"SHOW": "#8C8C8C", "HIDE": "#000000", "SCI": "#6A9FCF", "SCC": "#C0392B", "PC": "#2E7D32",
       "SCR": "#7B4F9E", "PI": "#D68910", "SCM": "#1F618D", "DISP": "#555555"}
MK = {"SHOW": "s", "HIDE": "o", "SCI": "^", "SCC": "D", "PC": "v", "SCR": "P", "PI": "X", "SCM": "<"}
LAB = {"SHOW": "Show (posted mean)", "HIDE": "Hide (pre-exposure mean)", "SCI": "SC-I", "SCC": "SC-C",
       "PC": "PC (isotonic log-ratio)", "SCR": "SC-R", "PI": "Plug-in", "SCM": "SC-M"}


def style(apply=None):
    if apply is not None:
        apply(sizes=(9, 8, 7))
    else:
        plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
                             "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                             "axes.spines.right": False, "legend.frameon": False, "savefig.dpi": 400,
                             "savefig.bbox": "tight", "pdf.fonttype": 42})


def letter(ax, l, helper=None, dx=None):
    if helper is not None:
        if dx is None:
            helper(ax, l)
        else:
            helper(ax, l, dx=dx)
    else:
        ax.text(-0.16, 1.03, l, transform=ax.transAxes, fontweight="bold", fontsize=10, va="bottom")


def fig_theory(TT, MC, N, path):
    fig, ax = plt.subplots(1, 1, figsize=(6.38, 2.9), layout="constrained")
    names = {"regular": "Regular network", "runmean": "Sequential, running mean",
             "first3": "Sequential, mean of first 3 posts", "star": "Star (hub) network"}
    ls = {"regular": ":", "runmean": "--", "first3": "-.", "star": "-"}
    ax.axvspan(0, 1.0, color="#EDEDED", lw=0, zorder=0)
    for d in ["regular", "runmean", "first3", "star"]:
        g = TT[TT.design == d]
        ax.plot(g.u, g.exact * 37, ls[d], color="#333333", lw=1.4, label=names[d])
        m = MC[MC.design == d]
        ax.errorbar(m.u, m.mc * 37, yerr=1.96 * m.se * 37, fmt="o", ms=3.5, color="#C0392B", mfc="white", mew=1, lw=0.8)
        up = N[f"theory_{d}_uplus"]
        ax.plot([up], [N[f"theory_{d}_mse_opt"] * 37], "k*", ms=6)
    ax.axvline(1.0, color=GREY, lw=0.8); ax.axvline(1 / 0.55, color=GREY, lw=0.8)
    ax.text(1.0, 0.97, " show", transform=ax.get_xaxis_transform(), fontsize=7, va="top", color="#6B6B6B")
    ax.text(1 / 0.55, 0.97, " structural\n correction", transform=ax.get_xaxis_transform(), fontsize=7, va="top", color="#6B6B6B")
    ax.set_xlabel(r"Correction strength $u=1+\kappa$ ($u=1$: no correction; $u=1/\alpha$: structural)")
    ax.set_ylabel(r"$n\times$MSE of crowd mean ($\sigma=1$)")
    ax.set_yscale("log")
    ax.yaxis.set_major_locator(FixedLocator([0.5, 1, 2, 5, 10, 20, 40]))
    ax.yaxis.set_major_formatter(FixedFormatter(["0.5", "1", "2", "5", "10", "20", "40"]))
    ax.yaxis.set_minor_locator(NullLocator())
    ax.plot([], [], "o", ms=3.5, color="#C0392B", mfc="white", label="Monte Carlo (95% CI)")
    ax.plot([], [], "k*", ms=6, label=r"Optimum within $u\geq1$")
    fig.legend(loc="outside right upper")
    ax.set_xlim(0, 2.6)
    fig.savefig(path)
    return fig


def fig_response(net, N, path, helper=None):
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.7), gridspec_kw={"width_ratios": [1.15, 1]})
    ax = axs[0]
    g = net.copy()
    g["bin"] = pd.qcut(g.x, 30, duplicates="drop")
    bm = g.groupby("bin", observed=True).agg(x=("x", "mean"), r=("r", "mean"), lo=("r", lambda v: v.quantile(.25)),
                                            hi=("r", lambda v: v.quantile(.75))).reset_index()
    ax.vlines(bm.x, bm.lo, bm.hi, color="#B0B0B0", lw=1.0)
    ax.plot(bm.x, bm.r, "o", ms=3.2, color="#333333", label="Binned mean (bars: IQR)")
    a = N["alpha_ind_all"]
    xx = np.linspace(bm.x.min(), bm.x.max(), 10)
    ax.plot(xx, a * xx, "-", color="#C0392B", lw=1.4, label=rf"$\hat\alpha={a:.2f}$ (self-weight)")
    ax.plot(xx, xx, ":", color=GREY, lw=1.0, label="No revision (slope 1)")
    ax.axhline(0, color=GREY, lw=0.6, ls="--")
    ax.set_xlabel(r"Private estimate minus display, $(s_i-d_i)/\mathrm{SD}$")
    ax.set_ylabel(r"Post minus display, $(y_i-d_i)/\mathrm{SD}$")
    ax.legend(loc="upper left", fontsize=7)
    ax.margins(0.04)
    letter(ax, "a", helper)
    ax = axs[1]
    rr = net.rat.dropna().clip(-0.5, 1.5)
    ax.hist(rr, bins=np.linspace(-0.5, 1.5, 41), color="#9E9E9E", edgecolor="white", lw=0.4)
    ax.axvline(a, color="#C0392B", lw=1.2)
    ax.set_xlabel(r"Individual response ratio $(y_i-d_i)/(s_i-d_i)$")
    ax.set_ylabel("Person-tasks")
    top = ax.get_ylim()[1]
    ax.annotate("unchanged\n(ratio = 1)", xy=(1.03, top * 0.80), xytext=(1.32, top * 0.80), ha="center", va="center",
                fontsize=7, color="#333333", arrowprops=dict(arrowstyle="-", color="#6B6B6B", lw=0.6))
    ax.annotate("adopt display\n(ratio = 0)", xy=(0.0, top * 0.20), xytext=(-0.22, top * 0.62), ha="center", va="center",
                fontsize=7, color="#333333", arrowprops=dict(arrowstyle="-", color="#6B6B6B", lw=0.6))
    ax.margins(x=0.02)
    letter(ax, "b", helper)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def fig_becker(P, K, N, path, helper=None):
    fig, axs = plt.subplots(1, 3, figsize=(6.5, 2.75))
    ax = axs[0]
    for nm, mk, c in [("Centralized", "o", "#C0392B"), ("Decentralized", "s", "#6A9FCF")]:
        g = P[P.network == nm]
        ax.plot(((g.SHOW - g.ms) / g.sd).abs(), ((g.SCC - g.ms) / g.sd).abs(), mk, ms=3.2, color=c,
                mfc="none" if nm == "Decentralized" else c, alpha=0.85,
                label=f"{'Star' if nm == 'Centralized' else 'Regular'} ({len(g)} crowds)")
    lim = 0.95
    ax.plot([0, lim], [0, lim], ":", color=GREY, lw=1, label="Equal distance")
    ax.set_xlim(-0.02, lim); ax.set_ylim(-0.02, lim)
    ax.set_xlabel("|Show $-$ hidden| (SD)")
    ax.set_ylabel("|SC-C $-$ hidden| (SD)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=7, ncols=1)
    letter(ax, "a", helper)
    kc = N["logo_aC_mean"]; kC = (1 - kc) / kc
    kR = N["logo_uR_mean"] - 1
    for j, (col, lo, hi, ylabel) in enumerate([("rec", "rec_lo", "rec_hi", "Distance to hidden mean (SD)"),
                                               ("mse", "mse_lo", "mse_hi", "MSE vs truth (SD$^2$)")]):
        ax = axs[j + 1]
        ax.axvspan(-0.5, 0, color="#EDEDED", lw=0, zorder=0)
        for nm, ls_, c in [("Centralized", "-", "#C0392B"), ("Decentralized", "--", "#6A9FCF")]:
            g = K[K.network == nm]
            ax.fill_between(g.kappa, g[lo], g[hi], color=c, alpha=0.12, lw=0)
            ax.plot(g.kappa, g[col], ls_, color=c, lw=1.4, label=f"{'Star' if nm == 'Centralized' else 'Regular'}")
            if col == "mse":
                h = (((P[P.network == nm].ms - P[P.network == nm].truth) / P[P.network == nm].sd) ** 2).mean()
                ax.plot([-0.5, 2.5], [h, h], ls_, color=c, lw=0.7, alpha=0.6)
        for xv, lab in [(0, "show"), (kR, r"$\hat\kappa_{\rm R}$"), (kC, r"$\hat\kappa_{\rm C}$")]:
            ax.axvline(xv, color=GREY, lw=0.7)
        ax.text(0.02, 0.97, "show", transform=ax.transAxes, fontsize=7, color="#6B6B6B", va="top")
        ax.text(kR - 0.03, 0.97, r"$\hat\kappa_{\rm R}$", transform=ax.get_xaxis_transform(), fontsize=7,
                color="#6B6B6B", va="top", ha="right")
        ax.text(kC + 0.03, 0.97, r"$\hat\kappa_{\rm C}$", transform=ax.get_xaxis_transform(), fontsize=7,
                color="#6B6B6B", va="top", ha="left")
        ax.set_xlabel(r"$\kappa$ in $m_y+\kappa(m_y-m_d)$")
        ax.set_ylabel(ylabel)
        ax.set_xlim(-0.5, 2.5)
        if j == 0:
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=7, ncols=2)
        else:
            ax.plot([], [], "-", color="#6B6B6B", lw=0.7, label="Hide (thin)")
            ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.3), fontsize=7, ncols=2)
        letter(ax, "bc"[j], helper)
    fig.tight_layout(w_pad=1.0)
    fig.savefig(path)
    return fig


def fig_lorenz(T5, path):
    fig, ax = plt.subplots(1, 1, figsize=(6.38, 2.5), layout="constrained")
    conds = ["aggregated", "full_info"]
    ests = ["HIDE", "SHOW", "SCI", "SCC", "PC"]
    w = 0.15
    hatch = {"HIDE": None, "SHOW": None, "SCI": "//", "SCC": "\\\\\\\\", "PC": ".."}
    edge = {"HIDE": "white", "SHOW": "white", "SCI": "#2B5D8A", "SCC": "#6E1F17", "PC": "#173F19"}
    T = T5[T5.display == "d_mean12"]
    for j, e in enumerate(ests):
        sub = [T[(T.condition == c) & (T.estimator == e)].iloc[0] for c in conds]
        vals = [r.bias for r in sub]
        err = np.array([[r.bias - r.bias_lo for r in sub], [r.bias_hi - r.bias for r in sub]])
        ax.bar(np.arange(2) + (j - 2) * w, vals, w * 0.92, color=COL[e], label=LAB[e],
               hatch=hatch[e], edgecolor=edge[e], lw=0.5, yerr=err, error_kw=dict(lw=0.7, capsize=1.5, ecolor="#333333"))
    ax.axhline(0, color="#333333", lw=0.8)
    ax.set_xticks(np.arange(2))
    ax.set_xticklabels(["Aggregated display (mean of all 12)", "Full information (proxy: mean of all 12)"])
    ax.set_ylabel("Mean log error of crowd\ngeometric mean (bias)")
    fig.legend(loc="outside right upper", fontsize=7)
    fig.savefig(path)
    return fig


def fig_sequential(T4, N, path, helper=None):
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 3.2), gridspec_kw={"width_ratios": [1.3, 1]})
    ax = axs[0]
    H = np.array([N[f"seqth_{d}_H"] for d in T4.design])
    for e, dx in [("SHOW", -0.006), ("SCC", 0.0), ("PI", 0.006), ("PC", 0.012)]:
        y = T4["excess_" + e].values
        err = np.vstack([y - T4["excess_lo_" + e].values, T4["excess_hi_" + e].values - y])
        ax.errorbar(H + dx, y, yerr=err, fmt=MK[e] + "-", color=COL[e], ms=4, lw=1.1, label=LAB[e],
                    mfc="white" if e in ("PI", "PC") else COL[e], capsize=0)
    ax.axhline(0, color=GREY, lw=0.8, ls="--")
    ax.set_xlabel("Exposure concentration $H$ of the display design")
    ax.set_ylabel("Excess MSE over hide (SD$^2$)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=7, ncols=2)
    ax.margins(x=0.05)
    letter(ax, "a", helper)
    ax = axs[1]
    short = {"last1": "last 1", "last3": "last 3", "runmean": "run. mean", "rand3": "rand. 3",
             "first5": "first 5", "first3": "first 3", "first1": "first 1"}
    for _, r in T4.iterrows():
        ax.plot([r.ind_y, r.ind_y], [r.excess_SHOW, r.excess_SCC], "-", color="#BDBDBD", lw=0.8, zorder=1)
    ax.plot(T4.ind_y, T4.excess_SHOW, "s", ms=4.5, color=COL["SHOW"], mfc="white", label="Show", zorder=2)
    ax.plot(T4.ind_y, T4.excess_SCC, "D", ms=4, color=COL["SCC"], label="SC-C", zorder=3)
    pos = {"last1": (0.3885, 0.040), "last3": (0.3745, -0.006), "runmean": (0.3606, 0.047), "rand3": (0.3625, 0.0335),
           "first5": None, "first3": None, "first1": None}
    for _, r in T4.iterrows():
        if pos[r.design] is None:
            off = {"first5": (-5, 0), "first3": (5, 0), "first1": (-5, 0)}[r.design]
            ax.annotate(short[r.design], (r.ind_y, r.excess_SHOW), textcoords="offset points", xytext=off,
                        ha="left" if off[0] > 0 else "right", va="center", fontsize=7, color="#555555")
        else:
            ax.annotate(short[r.design], (r.ind_y, r.excess_SHOW), xytext=pos[r.design], textcoords="data",
                        ha="left", va="center", fontsize=7, color="#555555",
                        arrowprops=dict(arrowstyle="-", color="#9E9E9E", lw=0.6, shrinkA=1, shrinkB=3))
    ax.set_xlabel("Mean absolute relative error of posts")
    ax.set_ylabel("Excess MSE of crowd mean (SD$^2$)")
    ax.legend(loc="upper left", fontsize=7)
    ax.set_xlim(0.357, 0.401); ax.set_ylim(-0.014, 0.172)
    letter(ax, "b", helper)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path)
    return fig


def fig_learning(LC, N, path, helper=None):
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.6))
    S = LC.groupby("K")
    nc = S.ncal.mean().values
    for j, (suf, yl) in enumerate([("rec", "Distance to hidden mean (SD)"), ("mse", "MSE vs truth (SD$^2$)")]):
        ax = axs[j]
        for e in ["SHOW", "SCI", "SCM", "SCC", "SCR", "PI"]:
            m = S[e + "_" + suf].mean().values
            if e in ("SCC", "SCR"):
                lo = S[e + "_" + suf].quantile(0.1).values; hi = S[e + "_" + suf].quantile(0.9).values
                ax.fill_between(nc, lo, hi, color=COL[e], alpha=0.12, lw=0)
            ax.plot(nc, m, MK[e] + "-", ms=3.5, color=COL[e], lw=1.1, label=LAB[e] if e != "SHOW" else "Show",
                    mfc="white" if e in ("SCI", "PI") else COL[e])
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([5, 10, 20, 50, 100]))
        ax.xaxis.set_major_formatter(FixedFormatter(["5", "10", "20", "50", "100"]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.set_xlabel("Calibration crowds (star + regular)")
        ax.set_ylabel(yl)
        letter(ax, "ab"[j], helper)
    axs[0].legend(loc="upper center", bbox_to_anchor=(1.12, -0.25), ncols=3, fontsize=7)
    fig.tight_layout()
    fig.savefig(path)
    return fig


def fig_field(C, N, path, helper=None):
    """Field test on the sequential platform of Simoiu et al. (2019), Consensus arm.
    (a) self-weight by number of earlier answers behind the displayed median, with the share of
    posts matching the display within numerical tolerance; (b) reconstruction error of m_y + kappa (m_y - m_d) against the
    control-arm mean, with the calibrated dials marked."""
    fig, axs = plt.subplots(1, 2, figsize=(6.5, 2.9), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axs[0]
    labs = ["3-5", "6-10", "11-20", "21-40", "41-80", ">80"]
    x = np.arange(len(labs))
    a = np.array([N[f"woc_cons_aK{j}_all"] for j in range(6)])
    lo = np.array([N[f"woc_cons_aK{j}_lo"] for j in range(6)])
    hi = np.array([N[f"woc_cons_aK{j}_hi"] for j in range(6)])
    cp = np.array([N[f"woc_cons_copy_k{j}"] for j in range(6)])
    ax.axhspan(N["woc_cons_aI_lo"], N["woc_cons_aI_hi"], color="#6A9FCF", alpha=0.15, lw=0)
    ax.axhline(N["woc_cons_aI_all"], color="#6A9FCF", lw=1.0)
    ax.axhline(N["woc_cons_aC_all"], color="#C0392B", lw=1.0, ls="--")
    ax.errorbar(x, a, yerr=np.vstack([a - lo, hi - a]), fmt="o", color="#1F4E79", ms=4, lw=1.0, capsize=2,
                label=r"Self-weight $\hat\alpha$ (95% CI)")
    ax.plot(x, cp, "s", color="#555555", mfc="white", ms=4, label="Share matching the display")
    from matplotlib.patches import Patch
    from matplotlib.lines import Line2D
    ax.set_xticks(x); ax.set_xticklabels(labs)
    ax.set_xlabel("Earlier answers behind the displayed median")
    ax.set_ylabel("Weight on own estimate / share")
    ax.set_ylim(0, 1.0)
    h, l = ax.get_legend_handles_labels()
    h += [(Patch(color="#6A9FCF", alpha=0.15, lw=0), Line2D([], [], color="#6A9FCF", lw=1.0)),
          Line2D([], [], color="#C0392B", lw=1.0, ls="--")]
    l += ["Pooled self-weight (95% CI)", "Forward crowd slope"]
    ax.legend(h, l, loc="upper right", fontsize=7)
    letter(ax, "a", helper)
    ax = axs[1]
    ax.plot(C.kappa, C.rec, "-", color="#333333", lw=1.4)
    fl = N["woc_cons_floor"]
    ax.axhline(fl, color=GREY, lw=0.8, ls=":")
    ax.text(4.45, fl + 0.01, "sampling floor", ha="right", va="bottom", fontsize=7, color="#6B6B6B")
    marks = [("Show", 0.0, "s", COL["SHOW"]), ("SC-R", N["woc_cons_uR_all"] - 1, "P", COL["SCR"]),
             ("SC-I", 1 / N["woc_cons_aI_all"] - 1, "^", COL["SCI"]), ("SC-C", 1 / N["woc_cons_aC_all"] - 1, "D", COL["SCC"])]
    for nm, k, mk, c in marks:
        yv = float(np.interp(k, C.kappa, C.rec))
        ax.plot([k], [yv], mk, color=c, ms=5.5, zorder=3, mfc=c if nm != "Show" else "white")
        off = (-9, 3) if nm == "SC-C" else (0, 7)
        ax.annotate(nm, (k, yv), textcoords="offset points", xytext=off, ha="right" if nm == "SC-C" else "center",
                    fontsize=7, color="#333333")
    ax.axvspan(-0.5, 0, color="#EDEDED", lw=0, zorder=0)
    ax.set_xlim(-0.5, 4.5)
    ax.set_xlabel(r"$\kappa$ in $m_y+\kappa(m_y-m_d)$")
    ax.set_ylabel("RMS distance to control mean (SD)")
    ax.margins(y=0.08)
    letter(ax, "b", helper, dx=-0.24)
    fig.tight_layout(w_pad=2.5)
    fig.savefig(path)
    return fig
