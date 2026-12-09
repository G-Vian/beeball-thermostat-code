"""All figures of the base text and the manuscript (PNG, 400 dpi, widths for a two-column journal).

Reads the CSV files written by scripts 10-40 and writes figures/*.png.
"""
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

# ---- figure style: open frame, outward ticks, size ladder 9/8/7 pt, frameless legends, 400 dpi -------------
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
    """Bold panel letter outside the top-left corner of the axes, one point above the base size."""
    ax.text(-0.18, 1.02, s.lower(), transform=ax.transAxes, fontweight="bold",
            fontsize=plt.rcParams["font.size"] + 1, va="bottom", ha="left")


for f in [*_glob.glob("/usr/share/texmf/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf"),
          *_glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf"),
          *_glob.glob("/usr/local/texlive/*/texmf-dist/fonts/opentype/public/tex-gyre/texgyrepagella-*.otf")]:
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


# =========================================================================================
# Methods: fig1_ball_thermostat.png
# 1. Ball temperatures are the automatic digitisations of Hosono et al. 2017 Fig. 2A (sensor on the
#    side of the hornet thorax, A. mellifera) and Ono et al. 1987 Fig. 2 (thermistor inside the ball, A. cerana).
# 2. Lines are least-squares fits of the well-mixed ball, dT/dt = g/(rho c) - kappa (T - T_inf), with kappa fixed
#    at 3h/(b rho c) (h = 11 W m^-2 K^-1, rho c = 1.20e6 J m^-3 K^-1; b = 3.0 cm for Hosono, 2.55 cm for Ono).
# 3. Fits use the record up to the first fall below 40 degC after the maximum (vertical tick).
# 4. 'Fixed power' keeps the model-free lower bound of the initial heating rate for ever (no regulation).
# 5. Panel c converts the fitted g/(rho c) to power per bee, P = c m g/(rho c), with c = 3340 J kg^-1 K^-1, m = 0.1 g;
#    horizontal marks are physiological references (Esch 1960; Stabentheiner et al. 2012).
def fig1():
    fits = pd.read_csv(RES / "ball_fits.csv")
    curves = pd.read_csv(RES / "ball_fit_curves.csv")
    cf = pd.read_csv(RES / "unregulated_counterfactual.csv")
    import json
    num = json.loads((RES / "thermostat_numbers.json").read_text())
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.45), gridspec_kw=dict(width_ratios=[1.15, 1.15, 1.0], wspace=0.42))
    sets = [("Hosono2017_2A", data.hosono("A", "ball"), data.hosono("A", "air").T_C.mean(), 0.03,
             r"$A.\ mellifera$ $\times$ $V.\ simillima$"),
            ("Ono1987", data.ono("ball"), data.ono("air").T_C.mean(), None, r"$A.\ cerana$ $\times$ $V.\ simillima$")]
    for ax, (ds, d, air, b, title), L in zip(axs[:2], sets, "ab"):
        data_pts(ax, d, label="data")
        c = curves[curves.dataset == ds]
        tend = fits[fits.dataset == ds].t_end_min.iloc[0]
        for m, col, ls, lab in [("M1_saturated", GREY, (0, (1, 1.2)), "thermostat, fixed set point"),
                                ("M2_saturated_drift", TEAL, "-", "thermostat, drifting set point"),
                                ("M3_linear_drift_closed_form", PLUM, (0, (4, 2)), "linear thermostat (closed form)")]:
            cc = c[(c.model == m) & (c.t_s <= tend * 60)]
            ax.plot(cc.t_s / 60, cc.T_C, color=col, lw=1.1, ls=ls, label=lab, zorder=3)
        # unregulated counterfactual from the model-free initial rate
        rec = [r for r in num["counterfactual"] if r["dataset"] == ds][0]
        bb = rec["b_m"]
        kap = BallParams(b=bb).kappa
        t0 = fits[(fits.dataset == ds) & (fits.model == "M2_saturated_drift")].x_t0.iloc[0]
        tt = np.linspace(t0, 60 * 14, 200)
        Tu = lumped.fixed_power(tt, t0=t0, a=rec["a_min_K_per_s"], kappa=kap, T_inf=air, T_init=air)
        ax.plot(tt / 60, Tu, color=TERRA, lw=1.1, label="fixed power (no regulation)", zorder=3)
        ax.annotate(f"steady state +{rec['unregulated_excess_lumped_K']:.0f} K", xy=(4.6, 52.5), xytext=(9.0, 51.0),
                    color=TERRA, fontsize=7, arrowprops=dict(arrowstyle="-", color=TERRA, lw=0.6))
        ax.axvline(tend, color=SAND, lw=0.8, zorder=0)
        ax.set_ylim(18, 54)
        ax.set_xlim(-1, d.t_min.max() + 1)
        ax.set_xlabel("time (min)")
        ax.set_ylabel(r"ball temperature ($^\circ$C)")
        ax.set_title(title, fontsize=8)
        letter(ax, L)
    h_, l_ = axs[0].get_legend_handles_labels()
    fig.legend(h_, l_, loc="upper center", bbox_to_anchor=(0.36, -0.02), ncol=3, fontsize=7, frameon=False)
    # (c) per-bee power
    ax = axs[2]
    for ds, col, lab in [("Hosono2017_2A", TEAL, r"$A.\ mellifera$ (Hosono)"), ("Ono1987", AMBER, r"$A.\ cerana$ (Ono)")]:
        r = fits[(fits.dataset == ds) & (fits.model == "M2_saturated_drift")].iloc[0]
        cc = curves[(curves.dataset == ds) & (curves.model == "M2_saturated_drift")]
        t = cc.t_s.values
        T = cc.T_C.values
        g = lumped.heating_rate(T, t, t0=r.x_t0, a=r.x_a, mu=r.x_mu, Tref0=r.x_Tref0, delta=r.x_delta)
        g = np.where(t >= r.x_t0, g, 0.0)
        mask = t <= r.t_end_min * 60
        ax.plot(t[mask] / 60, 1e3 * P.power_per_bee(g[mask]), color=col, lw=1.1, label=lab)
    refs = [("Esch 1960, pre-flight warm-up (0.5 cal/min)", "warm-up", 1.2),
            ("Esch 1960, heat in flight (0.69 cal/min)", "flight", -4.6),
            ("Stabentheiner et al. 2012, forager (~150 uL O2/min)", "forager", 1.2)]
    for (k, lab, dy), ls in zip(refs, [(0, (1, 1.5)), (0, (3, 1.5)), (0, (6, 2))]):
        v = 1e3 * PHYSIOLOGY[k]
        ax.axhline(v, xmin=0.3, color=GREY, lw=0.7, ls=ls)
        ax.text(31.5, v + dy, lab, fontsize=6.5, color=GREY, ha="right")
    ax.set_xlim(0, 32)
    ax.set_ylim(0, 75)
    ax.set_xlabel("time (min)")
    ax.set_ylabel("heat production per bee (mW)")
    ax.legend(loc="lower right", fontsize=6.5, frameon=False, bbox_to_anchor=(1.0, 0.16))
    letter(ax, "c")
    save(fig, "fig1_ball_thermostat.png")


# =========================================================================================
# Methods: fig2_regulation_tests.png
# 1. Panel a: maximum ball temperatures reported in five field studies (mean, with s.d. where given), grouped by bee species.
# 2. Panel b: what a fixed power per bee predicts for two published contrasts. Abrol 2006: s.d. of the ball temperature
#    across 22 balls of 86-240 bees, if only the number of bees varied (excess temperature 15-20 K, lumped and conducting
#    sphere); Sugahara et al. 2012: maximum for the 6 cm V. mandarinia ball given 45.9 degC in the 4.5 cm V. simillima
#    ball (ambient 20-28 degC). Bars span those ranges; points are the observed values.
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
    # (b) Abrol 2006: s.d. of ball temperature across 22 balls of 86-240 bees
    ax = axs[1]
    ax.vlines(1, ab.sd_pred_lumped_K.min(), ab.sd_pred_sphere_K.max(), color=TERRA, lw=6, alpha=0.55)
    ax.plot(0, 0.51, "o", color=INK, ms=4.5)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["observed", "fixed\npower"], fontsize=7)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 2.2)
    ax.set_ylabel("s.d. across 22 balls (K)")
    ax.set_title("Abrol 2006", fontsize=8)
    letter(ax, "b")
    # (c) Sugahara 2012: maximum in the 6 cm V. mandarinia ball, given 45.9 degC in the 4.5 cm V. simillima ball
    ax = axs[2]
    ax.vlines(1, su.T_pred_mandarinia_lumped.min(), su.T_pred_mandarinia_sphere.max(), color=TERRA, lw=6, alpha=0.55)
    ax.errorbar(0, 45.9, yerr=0.9, fmt="o", color=INK, ms=4.5, elinewidth=0.9)
    ax.set_xticks([0, 1]); ax.set_xticklabels(["observed", "fixed\npower"], fontsize=7)
    ax.set_xlim(-0.6, 1.6); ax.set_ylim(43, 61)
    ax.set_ylabel(r"max. in the 6 cm ball ($^\circ$C)")
    ax.set_title("Sugahara 2012", fontsize=8)
    letter(ax, "c")
    save(fig, "fig2_regulation_tests.png")


# =========================================================================================
# Methods: fig3_hornet.png
# 1. Thorax (inside) and side-of-thorax sensor temperatures digitised from Hosono et al. 2017 Fig. 2A-C.
# 2. Lines: lumped hornet driven by the measured sensor temperature, dT/dt = (T_env - T)/tau + s(t), fitted by least squares,
#    passive (s = 0) or with a Gaussian burst of own heat s(t). Panel c uses the record before the bottle is opened (9.4 min)
#    and tau from the first 6.5 min.
# 3. Shading marks where the thorax exceeds the running maximum of its surroundings, which a passive body cannot do.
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


# =========================================================================================
# Methods: fig4_boundary_layer.png
# 1. Steady radial profiles of the conducting sphere (k = 0.20 W m^-1 K^-1, h = 11 W m^-2 K^-1, b = 3 cm) from the closed forms:
#    local linear thermostat with the gain fitted to Hosono 2A (S2 model) and, for comparison, a uniform fixed source scaled to
#    give the same centre temperature.
# 2. Panel b: surface-to-centre excess ratio of the thermostat as a function of Theta = mu b^2 / alpha (closed form), with the
#    values fitted to the two data sets; the dashed level is the unregulated ratio 1/(1 + Bi/2).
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


# =========================================================================================
# Methods: figS1_series_convergence.png
# 1. Centre excess temperature at t = 600 s for a uniform source of 1.5e5 W m^-3 (b = 3 cm, k = 0.20, h = 11), truncated
#    after N modes, in the theta formulation and in the original absolute-temperature (T) formulation.
# 2. Error is measured against the theta series with N = 4000; the T form is compared after subtracting T_inf = 295 K.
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


# =========================================================================================
# Methods: figS2_digitisation_check.png
# 1. Hosono et al. 2017 Fig. 2A digitised twice: automatically (colour segmentation, this work) and by hand (WebPlotDigitizer,
#    the authors' original data files).
# 2. Panel b: difference manual minus automatic, interpolated at the manual time points.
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


# =========================================================================================
# Methods: figS3_joint_fit.png
# 1. Hosono et al. 2017 Fig. 2A, both sensors, fitted at once: ball thermostat with drifting set point feeding a lumped hornet
#    with its own heat burst; burst free or with amplitude and width fixed from panels B and C.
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


# =========================================================================================
# Methods: figS4_regulation_schemes.png
# 1. Four regulation schemes of the conducting ball (finite volumes, 40 shells) fitted to the centre temperature of
#    Hosono et al. 2017 Fig. 2A (scripts/25_regulation_schemes.py): every bee a local thermostat; every bee following the
#    centre; two zones (outer bees aim lower); only the core (r < b/2) heats.
# 2. Panel a: record and fitted centre temperature. Panels b, c: temperature and heat per bee against radius, 15 min
#    after the start of the record. Dotted line in b, c: the edge of the core, b/2.
SCHEMES = [("local", "every bee a local thermostat", TEAL, "-"), ("central", "every bee follows the centre", AMBER, (0, (4, 2))),
           ("twozone", "two zones, outer bees aim lower", PLUM, (0, (1, 1.2))), ("core", "only the core heats", TERRA, "-")]


def figS4():
    Cc = pd.read_csv(RES / "regulation_schemes_curves.csv")
    Pr = pd.read_csv(RES / "regulation_schemes_profiles.csv")
    ds = "Hosono2017_2A"
    fig, axs = plt.subplots(1, 3, figsize=(W2, 2.4), gridspec_kw=dict(wspace=0.42))
    data_pts(axs[0], data.hosono("A", "ball"), color=GREY, label="record (centre)", every=2)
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
    axs[0].legend(fontsize=5.8, frameon=False, loc="lower right")
    for ax, l in zip(axs, "abc"):
        letter(ax, l)
    save(fig, "figS4_regulation_schemes.png")


# Methods: figS5_holdout_prediction.png
# 1. Each well-mixed model (scripts/22_model_checks.py) is fitted only to the record before the cut (20 min, grey line)
#    and then predicts the rest of the fitting window, which it has not seen (shaded).
# 2. Panels a, b: records (circles) and predictions: fixed output with kappa free, thermostat with a fixed set point,
#    and the drifting thermostat (saturated for Hosono, linear for Ono; for Ono the two coincide).
# 3. Panel c: root-mean-square error on the held-out points against the cut time, for the drifting thermostat
#    (best of saturated and linear) and for the thermostat with a fixed set point.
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
    axs[0].legend(fontsize=5.8, frameon=False, loc="lower right")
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


# 1. Two-mode heating rule (paper appendix 'A two-mode heating rule'; scripts/26_two_mode.py): every bee heats at a_H
#    until the temperature where it sits reaches T_th, then switches for good to a_M.
# 2. Panels a, b: records (circles), drifting thermostat of the main text, and the two versions of the rule
#    (well mixed: the whole ball switches at once; local: each shell of the conducting sphere switches on its own).
# 3. Panel c: local version, fraction of the bees (by volume) still in the high mode.
# 4. Panel d: local version, temperature in the outer 4 mm at the end of each record (30 min), with the shells
#    still in the high mode drawn thick; dashed lines mark T_s.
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
        bmm = F[(F.dataset == ds) & (F.version == "W")].r_front_end_mm.iloc[0]   # = ball radius b in mm (W rows)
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
