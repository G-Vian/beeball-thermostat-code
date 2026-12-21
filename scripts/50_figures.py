import sys
import glob as _glob
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beeball.params import BallParams, PHYSIOLOGY
from beeball import sphere, data, lumped

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.linewidth": 0.6,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": False, "legend.frameon": False,
    "figure.dpi": 200, "axes.titleweight": "normal", "axes.titlelocation": "left",
    "lines.linewidth": 1.5, "patch.linewidth": 0.6, "pdf.fonttype": 42, "ps.fonttype": 42,
})


def panel_letter(ax, s):
    ax.text(-0.18, 1.02, s.lower(), transform=ax.transAxes, fontweight="bold",
            fontsize=plt.rcParams["font.size"] + 1, va="bottom", ha="left")


def _pagella_from_tex():
    import shutil
    import subprocess
    if not shutil.which("kpsewhich"):
        return []
    try:
        hit = subprocess.run(["kpsewhich", "texgyrepagella-regular.otf"], capture_output=True, text=True,
                             timeout=30).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return []
    return _glob.glob(str(Path(hit).parent / "texgyrepagella-*.otf")) if hit else []


for f in dict.fromkeys([*_glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf"),
                        *_glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf"),
                        *_glob.glob("/usr/local/texlive/*/texmf-dist/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf"),
                        *_pagella_from_tex()]):
    fm.fontManager.addfont(f)
plt.rcParams.update({"font.family": "serif", "font.serif": ["TeX Gyre Pagella", "DejaVu Serif"],
                     "mathtext.fontset": "custom", "mathtext.rm": "TeX Gyre Pagella",
                     "mathtext.it": "TeX Gyre Pagella:italic", "mathtext.bf": "TeX Gyre Pagella:bold",
                     "figure.facecolor": "white", "axes.facecolor": "white", "savefig.dpi": 400,
                     "savefig.bbox": "tight"})

INK, AMBER, TEAL, TERRA, PLUM, OLIVE, SAND, GREY = "#2B2A28", "#C8862A", "#2F7F7A", "#B5523B", "#6E4A7E", "#7A8B3A", "#D9C7A3", "#8A857C"
FIG = ROOT / "figures"
RES = ROOT / "results"
FIG.mkdir(exist_ok=True)
P = BallParams()
W2, W1 = 7.0, 3.4


def letter(ax, s):
    try:
        panel_letter(ax, s)
    except Exception:
        ax.text(-0.16, 1.03, s, transform=ax.transAxes, fontweight="bold", va="bottom")


def save(fig, name):
    path = FIG / name
    fig.savefig(path)
    print("wrote", path.relative_to(ROOT))
    plt.close(fig)


def data_pts(ax, d, color=GREY, label=None, every=1, ms=2.2):
    ax.plot(d.t_min.values[::every], d.T_C.values[::every], "o", ms=ms, mfc="none", mec=color, mew=0.6,
            label=label, zorder=2)


PALE = "#CFCBC4"


def fig1():
    fits = pd.read_csv(RES / "ball_fits.csv")
    curves = pd.read_csv(RES / "ball_fit_curves.csv")
    import json
    num = json.loads((RES / "thermostat_numbers.json").read_text())
    fs = 8
    fig = plt.figure(figsize=(6.3, 5.9))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.05], hspace=0.78, wspace=0.30)
    axs = [fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1]), fig.add_subplot(gs[1, :])]
    sets = [("Hosono2017_2A", data.hosono("A", "ball"), data.hosono("A", "air").T_C.mean(),
             r"$A.\ mellifera$ $\times$ $V.\ simillima$"),
            ("Ono1987", data.ono("ball"), data.ono("air").T_C.mean(), r"$A.\ cerana$ $\times$ $V.\ simillima$")]
    models = [("M1_saturated", GREY, (0, (1, 1.2)), 1.1, 3, "thermostat, fixed set point"),
              ("M2_saturated_drift", TEAL, "-", 1.4, 3, "thermostat, drifting set point"),
              ("M3_linear_drift_closed_form", PLUM, (0, (3, 2)), 0.7, 4, "linear thermostat (closed form)")]
    for ax, (ds, d, air, title), L in zip(axs[:2], sets, "ab"):
        c = curves[curves.dataset == ds]
        tend = fits[fits.dataset == ds].t_end_min.iloc[0]
        fitted, after = d[d.t_min <= tend], d[d.t_min > tend]
        rec = [r for r in num["counterfactual"] if r["dataset"] == ds][0]
        kap = BallParams(b=rec["b_m"]).kappa
        t0 = fits[(fits.dataset == ds) & (fits.model == "M2_saturated_drift")].x_t0.iloc[0]
        tt = np.linspace(t0, 60 * 14, 200)
        Tu = lumped.fixed_power(tt, t0=t0, a=rec["a_min_K_per_s"], kappa=kap, T_inf=air, T_init=air)
        for target, inset in ((ax, False), (ax.inset_axes([0.15, 0.06, 0.37, 0.40]), True)):
            data_pts(target, fitted, label="record", ms=2.0 if inset else 2.2)
            target.plot(after.t_min, after.T_C, "o", ms=2.0 if inset else 2.2, mfc="none", mec=PALE, mew=0.6,
                        label="record after the fitting window", zorder=2)
            for m, col, ls, lw, z, lab in models:
                cc = c[(c.model == m) & (c.t_s <= tend * 60)]
                target.plot(cc.t_s / 60, cc.T_C, color=col, lw=lw, ls=ls, label=lab, zorder=z)
            target.plot(tt / 60, Tu, color=TERRA, lw=1.1, label="initial heating rate kept constant", zorder=3)
            target.axvline(tend, color=SAND, lw=0.9, zorder=0)
            if inset:
                target.set_xlim(3, 34)
                target.set_ylim(38, 48)
                target.set_xticks([10, 20, 30])
                target.set_yticks([40, 44, 48])
                target.tick_params(labelsize=fs, length=2, pad=1.5)
                for sp in ("top", "right"):
                    target.spines[sp].set_visible(True)
                    target.spines[sp].set_linewidth(0.6)
                target.set_facecolor("white")
                target.set_zorder(5)
        zoom = ax.indicate_inset_zoom(ax.child_axes[0], edgecolor=GREY, alpha=0.8, lw=0.5)
        for line in getattr(zoom, "connectors", None) or zoom[1]:
            line.set_visible(False)
        ax.annotate(f"would settle\n{rec['unregulated_excess_lumped_K']:.0f} K above the air", xy=(4.0, 52.0),
                    xytext=(6.5, 52.8), color=TERRA, fontsize=fs, va="top", linespacing=1.05,
                    arrowprops=dict(arrowstyle="-", color=TERRA, lw=0.6))
        ax.text(tend + 0.8, 19.5, "end of fit", rotation=90, fontsize=fs, color=GREY, va="bottom", ha="left")
        ax.set_ylim(18, 54)
        ax.set_xlim(0, 60)
        ax.set_xticks([0, 15, 30, 45, 60])
        ax.tick_params(labelsize=fs)
        ax.set_xlabel("time (min)", fontsize=fs + 1)
        ax.set_ylabel(r"ball temperature ($^\circ$C)", fontsize=fs + 1)
        ax.set_title(title, fontsize=fs + 1)
        letter(ax, L)
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.5, 0.515), ncol=3, fontsize=fs, frameon=False,
               columnspacing=1.2, handlelength=2.2)
    ax = axs[2]
    for ds, col, lab in [("Hosono2017_2A", INK, r"$A.\ mellifera$ (Hosono)"), ("Ono1987", AMBER, r"$A.\ cerana$ (Ono)")]:
        r = fits[(fits.dataset == ds) & (fits.model == "M2_saturated_drift")].iloc[0]
        cc = curves[(curves.dataset == ds) & (curves.model == "M2_saturated_drift")]
        t = cc.t_s.values
        T = cc.T_C.values
        g = lumped.heating_rate(T, t, t0=r.x_t0, a=r.x_a, mu=r.x_mu, Tref0=r.x_Tref0, delta=r.x_delta)
        g = np.where(t >= r.x_t0, g, 0.0)
        mask = t <= r.t_end_min * 60
        ax.plot(t[mask] / 60, 1e3 * P.power_per_bee(g[mask]), color=col, lw=1.2, label=lab)
    refs = [("Esch 1960, pre-flight warm-up (0.5 cal/min)", "warm-up", 1.2),
            ("Esch 1960, heat in flight (0.69 cal/min)", "flight", -4.6),
            ("Stabentheiner et al. 2012, forager (~150 uL O2/min)", "forager", 1.2)]
    for (k, lab, dy), ls in zip(refs, [(0, (1, 1.5)), (0, (3, 1.5)), (0, (6, 2))]):
        v = 1e3 * PHYSIOLOGY[k]
        ax.axhline(v, xmin=0.12, color=GREY, lw=0.7, ls=ls)
        ax.text(31.7, v + dy, lab, fontsize=fs, color=GREY, ha="right")
    ax.set_xlim(0, 32)
    ax.set_ylim(0, 75)
    ax.tick_params(labelsize=fs)
    ax.set_xlabel("time (min)", fontsize=fs + 1)
    ax.set_ylabel("heat production\nper bee (mW)", fontsize=fs + 1)
    ax.legend(loc="center right", fontsize=fs, frameon=False, bbox_to_anchor=(1.0, 0.30))
    ax.text(-0.085, 1.02, "c", transform=ax.transAxes, fontweight="bold", fontsize=plt.rcParams["font.size"] + 1,
            va="bottom", ha="left")
    save(fig, "fig1_ball_thermostat.pdf")


def fig2():
    PL = data.plateaus()
    ab = pd.read_csv(RES / "abrol_test.csv")
    su = pd.read_csv(RES / "sugahara_test.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.6), gridspec_kw=dict(width_ratios=[2.2, 0.75, 0.75], wspace=0.55))
    ax = axs[0]
    PL = PL.copy()
    PL["grp"] = np.where(PL.bee.str.contains("cerana"), 0, 1)
    PL["lab"] = PL.study.str.replace(" et al.", "", regex=False) + "\n" + PL.hornet.str.replace("Vespa ", "V. ", regex=False).str.replace(" xanthoptera", "", regex=False)
    PL.loc[PL.condition.str.contains("force"), "lab"] = "Hosono 2017\n(forced break-up)"
    PL = PL.sort_values(["grp", "T_max_mean"], ascending=[True, False]).reset_index(drop=True)
    x = np.arange(len(PL)) + PL.grp.values * 0.8
    cols = np.where(PL.grp == 0, AMBER, TEAL)
    for xi, (_, r), c in zip(x, PL.iterrows(), cols):
        if np.isfinite(r.T_max_sd):
            ax.errorbar(xi, r.T_max_mean, yerr=r.T_max_sd, fmt="o", ms=3.5, color=c, mfc="white", mew=1.0, elinewidth=0.8, capsize=0)
        else:
            ax.plot(xi, r.T_max_mean, "o", ms=3.5, color=c, mfc="white", mew=1.0)
    for g, c, name in [(0, AMBER, r"$A.\ cerana$"), (1, TEAL, r"$A.\ mellifera$")]:
        sel = PL.grp == g
        m = PL[sel].T_max_mean.mean()
        ax.hlines(m, x[sel.values].min() - 0.3, x[sel.values].max() + 0.3, color=c, lw=0.8, ls=(0, (3, 2)))
        ax.text(x[sel.values].mean(), 47.6, name, color=c, ha="center", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(PL.lab, rotation=90, fontsize=6.3)
    ax.set_ylabel(r"maximum ball temperature ($^\circ$C)")
    ax.set_ylim(41.5, 48.2)
    letter(ax, "a")
    ax = axs[1]
    ax.vlines(1, ab.sd_pred_lumped_K.min(), ab.sd_pred_sphere_K.max(), color=TERRA, lw=6, alpha=0.55)
    ax.plot(0, 0.51, "o", color=INK, ms=4.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["observed", "fixed\npower"], fontsize=7)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 2.2)
    ax.set_ylabel("s.d. across 22 balls (K)")
    ax.set_title("Abrol 2006", fontsize=8)
    letter(ax, "b")
    ax = axs[2]
    ax.vlines(1, su.T_pred_mandarinia_lumped.min(), su.T_pred_mandarinia_sphere.max(), color=TERRA, lw=6, alpha=0.55)
    ax.errorbar(0, 45.9, yerr=0.9, fmt="o", color=INK, ms=4.5, elinewidth=0.9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["observed", "fixed\npower"], fontsize=7)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(43, 61)
    ax.set_ylabel(r"max. in the 6 cm ball ($^\circ$C)")
    ax.set_title("Sugahara 2012", fontsize=8)
    letter(ax, "c")
    save(fig, "fig2_regulation_tests.png")


def fig3():
    H = pd.read_csv(RES / "hornet_fits.csv")
    Hc = pd.read_csv(RES / "hornet_curves.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.4), gridspec_kw=dict(wspace=0.34))
    titles = {"A": "bee ball", "B": "ball broken at the peak", "C": "alone in a hot bottle"}
    for ax, p, L in zip(axs, "ABC", "abc"):
        env = data.hosono(p, "ball")
        tho = data.hosono(p, "thorax")
        if p == "C":
            env, tho = env[env.t_min <= 9.9], tho[tho.t_min <= 9.4]
        ax.plot(env.t_min, env.T_C, color=AMBER, lw=1.0, label="surroundings (sensor)")
        data_pts(ax, tho, color=INK, label="thorax", every=2 if p == "A" else 1, ms=2.0)
        Te = np.interp(tho.t_s, env.t_s, env.T_C)
        runmax = np.maximum.accumulate(np.r_[tho.T_C.iloc[0], Te])[1:]
        ax.fill_between(tho.t_min, runmax, tho.T_C, where=tho.T_C.values > runmax + 0.3, color=TERRA, alpha=0.25, lw=0)
        pm = "passive"
        bm = "burst_tau_from_early" if p == "C" else "burst"
        for m, col, ls, lab in [(pm, GREY, (0, (2, 1.5)), "passive hornet"), (bm, TERRA, "-", "hornet with own heat")]:
            cc = Hc[(Hc.panel == p) & (Hc.model == m)]
            ax.plot(cc.t_s / 60, cc.T_C, color=col, lw=1.1, ls=ls, label=lab)
        ax.set_title(titles[p], fontsize=8)
        ax.set_xlabel("time (min)")
        if p == "A":
            ax.set_ylabel(r"temperature ($^\circ$C)")
            ax.set_xlim(0, 20)
        ax.set_ylim(18, 52)
        letter(ax, L)
    axs[0].legend(loc="lower right", fontsize=6.3, frameon=False)
    save(fig, "fig3_hornet.png")


def fig4():
    fits = pd.read_csv(RES / "ball_fits.csv")
    r = fits[(fits.dataset == "Hosono2017_2A") & (fits.model == "S2_sphere_linear_drift_series")].iloc[0]
    b = 0.03
    rr = np.linspace(0, b, 400)
    th_ref = r.x_Tref0 - r.T_inf
    reg = sphere.theta_steady_linear_thermostat(rr, b=b, k=P.k, h=P.h, mu=r.x_mu, alpha=P.alpha, theta_ref=th_ref)
    uni = sphere.theta_steady_uniform(rr, b=b, k=P.k, h=P.h, g=1.0)
    uni = uni * reg[0] / uni[0]
    ell = np.sqrt(P.alpha / r.x_mu)
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.82, 2.4), gridspec_kw=dict(wspace=0.4))
    ax = axs[0]
    ax.plot(1e3 * rr, r.T_inf + reg, color=TEAL, lw=1.3, label="local thermostat")
    ax.plot(1e3 * rr, r.T_inf + uni, color=TERRA, lw=1.1, ls=(0, (4, 2)), label="fixed uniform source")
    ax.axvspan(1e3 * (b - ell), 1e3 * b, color=SAND, alpha=0.45, lw=0)
    ax.text(1e3 * (b - ell / 2), 46.2, r"$\ell$", ha="center", fontsize=8)
    ax.set_xlabel("radius (mm)")
    ax.set_ylabel(r"steady temperature ($^\circ$C)")
    ax.set_xlim(0, 30)
    ax.set_ylim(30, 47.5)
    ax.legend(loc="lower left", fontsize=6.5, frameon=False)
    letter(ax, "a")
    ax = axs[1]
    Th = np.logspace(-1, 3, 200)
    ratio = []
    for T_ in Th:
        mu = T_ * P.alpha / b ** 2
        pr = sphere.theta_steady_linear_thermostat([0.0, b], b=b, k=P.k, h=P.h, mu=mu, alpha=P.alpha, theta_ref=1.0)
        ratio.append(pr[1] / pr[0])
    ax.semilogx(Th, ratio, color=TEAL, lw=1.2)
    ax.axhline(1 / (1 + P.Bi / 2), color=TERRA, lw=0.8, ls=(0, (4, 2)))
    ax.text(0.12, 1 / (1 + P.Bi / 2) - 0.045, "fixed source", color=TERRA, fontsize=6.5)
    bl = pd.read_csv(RES / "boundary_layer.csv")
    for _, q in bl[bl.model == "S2_sphere_linear_drift_series"].iterrows():
        bq = 0.03 if q.dataset.startswith("Hosono") else fits[fits.dataset == q.dataset].b.iloc[0]
        Tq = q.mu * bq ** 2 / P.alpha
        pr = sphere.theta_steady_linear_thermostat([0.0, b], b=b, k=P.k, h=P.h, mu=Tq * P.alpha / b ** 2, alpha=P.alpha, theta_ref=1.0)
        ax.plot(Tq, pr[1] / pr[0], "o", color=TEAL if q.dataset.startswith("Hosono") else AMBER, ms=4)
        ax.annotate("Hosono" if q.dataset.startswith("Hosono") else "Ono", (Tq, pr[1] / pr[0]),
                    xytext=(-24 if q.dataset.startswith("Ono") else 4, 4 if q.dataset.startswith("Ono") else -10),
                    textcoords="offset points", fontsize=6.5)
    ax.set_xlabel(r"$\Theta = \mu b^2/\alpha$")
    ax.set_ylabel(r"surface / centre excess")
    ax.set_ylim(0.4, 1.02)
    letter(ax, "b")
    save(fig, "fig4_boundary_layer.png")


def figS1():
    C = pd.read_csv(RES / "series_convergence.csv")
    fig, ax = plt.subplots(figsize=(W1, 2.4))
    ax.loglog(C.N, C.theta_form_err, "o-", color=TEAL, ms=3, lw=1, label=r"$\theta$ formulation")
    ax.loglog(C.N, C.T_form_err, "s-", color=TERRA, ms=3, lw=1, label=r"$T$ formulation (absolute temperature)")
    N = np.array([5, 2000.0])
    ax.loglog(N, 150 / N, color=GREY, lw=0.6, ls=(0, (2, 2)))
    ax.text(300, 0.75, r"$\propto M^{-1}$", color=GREY, fontsize=7)
    ax.loglog(N, 30 / N ** 3, color=GREY, lw=0.6, ls=(0, (2, 2)))
    ax.text(14, 2e-5, r"$\propto M^{-3}$", color=GREY, fontsize=7)
    ax.set_xlabel("number of modes $M$")
    ax.set_ylabel("error at the centre (K)")
    ax.legend(fontsize=6.5, frameon=False, loc="lower left")
    save(fig, "figS1_series_convergence.png")


def figS2():
    fig, axs = plt.subplots(1, 2, figsize=(W2 * 0.8, 2.3), gridspec_kw=dict(wspace=0.35))
    man = {"ball": pd.read_csv(ROOT / "data/manual/hosono2017_fig2A_ball_manual.csv"),
           "thorax": pd.read_csv(ROOT / "data/manual/hosono2017_fig2A_thorax_manual.csv")}
    for s, col in [("ball", AMBER), ("thorax", INK)]:
        a = data.hosono("A", s)
        axs[0].plot(a.t_min, a.T_C, color=col, lw=0.9, label=f"{s}, automatic")
        axs[0].plot(man[s].t_min, man[s].T_C, "o", ms=2, mfc="none", mec=col, mew=0.6, label=f"{s}, manual")
        d = man[s].T_C.values - np.interp(man[s].t_min, a.t_min, a.T_C)
        axs[1].plot(man[s].t_min, d, "o", ms=2, color=col, label=s)
    axs[0].set_xlabel("time (min)"); axs[0].set_ylabel(r"temperature ($^\circ$C)")
    axs[0].legend(fontsize=6, frameon=False, loc="lower center")
    axs[1].axhline(0, color=GREY, lw=0.6)
    axs[1].set_xlabel("time (min)"); axs[1].set_ylabel("manual $-$ automatic (K)")
    axs[1].legend(fontsize=6.5, frameon=False)
    letter(axs[0], "a"); letter(axs[1], "b")
    save(fig, "figS2_digitisation_check.png")


def figS3():
    J = pd.read_csv(RES / "joint_curves.csv")
    fig, ax = plt.subplots(figsize=(W1 * 1.25, 2.5))
    data_pts(ax, data.hosono("A", "ball"), color=AMBER, label="ball sensor", every=2)
    data_pts(ax, data.hosono("A", "thorax"), color=INK, label="thorax", every=2)
    for m, ls in [("free_burst", "-"), ("calibrated_burst", (0, (4, 2)))]:
        c = J[J.model == m]
        ax.plot(c.t_s / 60, c.T_ball, color=AMBER, lw=1, ls=ls)
        ax.plot(c.t_s / 60, c.T_thorax, color=INK, lw=1, ls=ls, label=m.replace("_", " "))
    ax.set_xlim(0, 34); ax.set_ylim(18, 50)
    ax.set_xlabel("time (min)"); ax.set_ylabel(r"temperature ($^\circ$C)")
    ax.legend(fontsize=6.3, frameon=False, loc="lower right")
    save(fig, "figS3_joint_fit.png")


SCHEMES = [("local", "local", TEAL, "-"), ("central", "follows the centre", AMBER, (0, (4, 2))),
           ("twozone", "two zones", PLUM, (0, (1, 1.2))), ("core", "core only", TERRA, "-")]


def figS4():
    Cc = pd.read_csv(RES / "regulation_schemes_curves.csv")
    Pr = pd.read_csv(RES / "regulation_schemes_profiles.csv")
    ds = "Hosono2017_2A"
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.4), gridspec_kw=dict(wspace=0.42))
    data_pts(axs[0], data.hosono("A", "ball"), color=GREY, label="record", every=2)
    for sc, lab, col, ls in SCHEMES:
        c = Cc[(Cc.dataset == ds) & (Cc.scheme == sc)]
        axs[0].plot(c.t_s / 60, c.T_centre_C, color=col, lw=1, ls=ls, label=lab)
        q = Pr[(Pr.dataset == ds) & (Pr.scheme == sc)]
        axs[1].plot(q.r_mm, q.T_C, color=col, lw=1.1, ls=ls)
        axs[2].plot(q.r_mm, q.P_bee_mW, color=col, lw=1.1, ls=ls)
    axs[0].set_xlim(0, 33); axs[0].set_ylim(18, 48)
    axs[0].set_xlabel("time (min)"); axs[0].set_ylabel(r"centre temperature ($^\circ$C)")
    for ax in axs[1:]:
        ax.axvline(15, color=GREY, lw=0.6, ls=(0, (1, 2)))
        ax.set_xlabel("distance from the centre (mm)"); ax.set_xlim(0, 30)
    axs[1].set_ylabel(r"temperature at 15 min ($^\circ$C)")
    axs[2].set_ylabel("heat per bee at 15 min (mW)")
    axs[0].legend(fontsize=6.5, frameon=False, loc="lower right", markerscale=1.6, handlelength=2.0,
                  borderaxespad=0.2)
    for ax, l in zip(axs, "abc"):
        letter(ax, l)
    save(fig, "figS4_regulation_schemes.png")


def figS5():
    Hc = pd.read_csv(RES / "holdout_curves.csv")
    H = pd.read_csv(RES / "holdout_prediction.csv")
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.4), gridspec_kw=dict(wspace=0.42))
    recs = [("Hosono2017_2A", data.hosono("A", "ball"), "M2_saturated_drift", r"$\it{A.\ mellifera}$ (Hosono)"),
            ("Ono1987", data.ono("ball"), "M3_linear_drift_closed_form", r"$\it{A.\ cerana}$ (Ono)")]
    for ax, (ds, d, drift, title) in zip(axs[:2], recs):
        c0 = Hc[(Hc.dataset == ds)]
        tmax = c0.t_s.max() / 60
        ax.axvspan(20, tmax, color=SAND, alpha=0.35, lw=0)
        ax.axvline(20, color=GREY, lw=0.6)
        dd = d[d.t_min <= tmax + 1e-9]
        data_pts(ax, dd, color=GREY, label="record", every=1 if ds == "Ono1987" else 2)
        for mdl, lab, col, ls in [("M0_fixed_power_kappa_free", r"fixed output, $\kappa$ free", TERRA, (0, (1, 1.2))),
                                  ("M1_saturated", "fixed set point", AMBER, (0, (4, 2))),
                                  (drift, "drifting set point", TEAL, "-")]:
            c = Hc[(Hc.dataset == ds) & (Hc.model == mdl)]
            ax.plot(c.t_s / 60, c.T_C, color=col, ls=ls, lw=1.1, label=lab)
        ax.set_xlim(0, tmax + 0.5); ax.set_ylim(18, 52)
        ax.set_xlabel("time (min)"); ax.set_ylabel(r"temperature ($^\circ$C)")
        ax.set_title(title, fontsize=8)
        ax.text(20.4, 50.5, "predicted", fontsize=6.5, color=INK, va="top")
        ax.text(19.6, 50.5, "fitted", fontsize=6.5, color=INK, va="top", ha="right")
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.36, -0.02), ncol=4, fontsize=6.5, frameon=False,
               markerscale=1.5)
    ax = axs[2]
    for ds, mk, lab in [("Hosono2017_2A", "o", "Hosono"), ("Ono1987", "s", "Ono")]:
        g = H[H.dataset == ds]
        dr = g[g.model.isin(["M2_saturated_drift", "M3_linear_drift_closed_form"])].groupby("cut_min").rmse_test.min()
        nd = g[g.model == "M1_saturated"].set_index("cut_min").rmse_test
        ax.plot(dr.index, dr.values, marker=mk, color=TEAL, lw=1, ms=3.5, label=f"{lab}, drifting")
        ax.plot(nd.index, nd.values, marker=mk, color=AMBER, lw=1, ls=(0, (4, 2)), ms=3.5, mfc="none", label=f"{lab}, fixed")
    ax.set_xlabel("cut (min)"); ax.set_ylabel("prediction error, RMSE (K)")
    ax.set_xticks([15, 20, 25]); ax.set_ylim(0, 6.0); ax.set_yticks([0, 1, 2, 3, 4])
    ax.legend(fontsize=5.5, frameon=False, loc="upper left", ncol=2, columnspacing=0.8, handlelength=1.8)
    for a, l in zip(axs, "abc"):
        letter(a, l)
    save(fig, "figS5_holdout_prediction.png")


def figS6():
    F = pd.read_csv(RES / "two_mode_fits.csv")
    C = pd.read_csv(RES / "two_mode_curves.csv")
    I = pd.read_csv(RES / "two_mode_inside.csv")
    PR = pd.read_csv(RES / "two_mode_profiles.csv")
    BC = pd.read_csv(RES / "ball_fit_curves.csv")
    fig, axs = plt.subplots(2, 2, figsize=(W2, 4.6), gridspec_kw=dict(wspace=0.32, hspace=0.55))
    recs = [("Hosono2017_2A", data.hosono("A", "ball"), "M2_saturated_drift", r"$\it{A.\ mellifera}$ (Hosono)", "o"),
            ("Ono1987", data.ono("ball"), "M3_linear_drift_closed_form", r"$\it{A.\ cerana}$ (Ono)", "s")]
    for ax, (ds, d, drift, title, _) in zip(axs[0], recs):
        cw = C[(C.dataset == ds) & (C.version == "W")]
        tmax = cw.t_s.max() / 60
        dd = d[d.t_min <= tmax + 1e-9]
        data_pts(ax, dd, color=GREY, label="record", every=1 if ds == "Ono1987" else 2)
        b = BC[(BC.dataset == ds) & (BC.model == drift) & (BC.t_s <= cw.t_s.max())]
        ax.plot(b.t_s / 60, b.T_C, color=TEAL, lw=1.1, label="drifting thermostat")
        for v, col, ls, lab in [("W", TERRA, (0, (4, 2)), "two modes, well mixed"), ("L", PLUM, (0, (1, 1.2)), "two modes, local")]:
            c = C[(C.dataset == ds) & (C.version == v)]
            ax.plot(c.t_s / 60, c.T_C, color=col, ls=ls, lw=1.2, label=lab)
        ax.set_xlim(0, tmax + 0.5)
        ax.set_xlabel("time (min)"); ax.set_ylabel(r"temperature ($^\circ$C)")
        ax.set_title(title, fontsize=8)
    axs[0, 0].legend(fontsize=6, loc="lower right")
    ax = axs[1, 0]
    for ds, d, drift, title, mk in recs:
        g = I[I.dataset == ds]
        ax.plot(g.t_s / 60, 100 * g.frac_high, color=PLUM, lw=1.2, ls="-" if ds.startswith("Hosono") else (0, (4, 2)),
                label=title)
    ax.set_ylim(0, 105); ax.set_xlabel("time (min)"); ax.set_ylabel("bees in the high mode (%)")
    ax.legend(fontsize=6, loc="upper right")
    ax.set_title("local version", fontsize=8)
    ax = axs[1, 1]
    for ds, d, drift, title, mk in recs:
        pr = PR[(PR.dataset == ds) & (PR.t_min == 30)]
        bmm = F[(F.dataset == ds) & (F.version == "W")].r_front_end_mm.iloc[0]
        depth = bmm - pr.r_mm
        ls = "-" if ds.startswith("Hosono") else (0, (4, 2))
        Ts = F[(F.dataset == ds) & (F.version == "L")].x_Ts.iloc[0]
        ax.plot(depth, pr.T_C, color=INK, lw=1.0, ls=ls, label=title)
        hi = pr[pr["mode"] == "high"]
        ax.plot(bmm - hi.r_mm, hi.T_C, color=PLUM, lw=4, alpha=0.45, solid_capstyle="butt")
        ax.axhline(Ts, color=GREY, lw=0.6, ls=(0, (2, 2)))
    ax.set_xlim(4, 0)
    ax.set_xlabel("depth below the surface (mm)"); ax.set_ylabel(r"temperature ($^\circ$C)")
    ax.set_title("local version, 30 min (thick: high mode)", fontsize=8)
    ax.legend(fontsize=6, loc="lower left")
    for a, l in zip(axs.flat, "abcd"):
        letter(a, l)
    save(fig, "figS6_two_mode.png")


if __name__ == "__main__":
    which = sys.argv[1:] or ["fig1", "fig2", "fig3", "fig4", "figS1", "figS2", "figS3", "figS4", "figS5", "figS6"]
    for w in which:
        globals()[w]()
