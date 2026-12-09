"""Write complete LaTeX tables of every result file into tex/tables/ (used by the base text's appendix).

No dependency beyond pandas: a minimal booktabs formatter.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "tex" / "tables"
OUT.mkdir(parents=True, exist_ok=True)


def esc(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&").replace("#", r"\#")


def fmt(v, nd=3):
    if isinstance(v, (float, np.floating)):
        if not np.isfinite(v):
            return "--"
        if v != 0 and (abs(v) < 1e-3 or abs(v) >= 1e5):
            m, e = f"{v:.2e}".split("e")
            return f"${m}\\times10^{{{int(e)}}}$"
        return f"{v:.{nd}g}" if abs(v) < 1 else f"{v:.{max(nd - len(str(int(abs(v)))), 0) + 1}f}".rstrip("0").rstrip(".")
    return esc(v)


def table(df, name, caption, cols=None, nd=4):
    cols = cols or list(df.columns)
    d = df[cols]
    lines = [r"\begin{table}[h]\centering\scriptsize", rf"\caption{{{caption}}}\label{{tab:full:{name}}}",
             r"\resizebox{\ifdim\width>\textwidth\textwidth\else\width\fi}{!}{%", r"\begin{tabular}{@{}" + "l" * len(cols) + r"@{}}\toprule",
             " & ".join(esc(c) for c in cols) + r"\\\midrule"]
    for _, r in d.iterrows():
        lines.append(" & ".join(fmt(r[c], nd) for c in cols) + r"\\")
    lines += [r"\bottomrule\end{tabular}}", r"\end{table}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


F = pd.read_csv(RES / "ball_fits.csv")
base = ["dataset", "model", "n", "p", "rmse", "aic", "bic"]
pcols = [c for c in F.columns if c.startswith("x_") or c.startswith("se_")]
table(F, "ball_fits_stats", "Ball fits: goodness of fit (results/ball\\_fits.csv).", base + ["t_end_min", "T_inf", "b", "kappa", "n_bees"])
table(F, "ball_fits_params", "Ball fits: parameters and standard errors (s, K\\,s$^{-1}$, s$^{-1}$, $^\\circ$C, K\\,s$^{-1}$).",
      ["dataset", "model"] + pcols)
der = [c for c in ["P_max_mW", "P_hold_mW", "P_initial_mW", "T_star", "mu_over_kappa", "h_implied", "kappa_over_physical"] if c in F]
table(F, "ball_fits_derived", "Ball fits: derived quantities (powers per bee in mW).", ["dataset", "model"] + der)
table(pd.read_csv(RES / "unregulated_counterfactual.csv"), "counterfactual",
      "Unregulated counterfactual from the fitted ceiling of the saturated model (K, min).")
table(pd.read_csv(RES / "breakup_fits.csv"), "breakup", "Exponential cooling after the heat-retaining phase (s).")
H = pd.read_csv(RES / "hornet_fits.csv")
table(H, "hornet_stats", "Hornet fits: goodness of fit.", ["panel", "model", "n", "p", "rmse", "aic", "bic", "tau1_used", "at_bound"])
hp = [c for c in H.columns if c.startswith("x_") or c.startswith("se_")]
table(H, "hornet_params", "Hornet fits: parameters (s, K\\,s$^{-1}$) and standard errors.", ["panel", "model"] + hp)
hd = [c for c in ["burst_energy_K", "peak_specific_power_W_per_kg", "tp_min", "sig_min", "tau1_se_early"] if c in H]
table(H, "hornet_derived", "Hornet fits: burst energy (K of hornet heat capacity) and peak power (W\\,kg$^{-1}$).", ["panel", "model"] + hd)
table(pd.read_csv(RES / "hornet_maxprinciple.csv"), "maxprinciple", "Maximum-principle test: largest excess of the thorax over the running maximum of its surroundings.")
J = pd.read_csv(RES / "joint_fit.csv")
table(J, "joint_stats", "Joint fit of ball and hornet (Hosono Fig.~2A).", ["model", "n", "p", "rmse", "aic", "rmse_ball", "rmse_thorax", "A", "sig", "burst_energy_K", "P_max_mW"])
table(J, "joint_params", "Joint fit: parameters and standard errors.", ["model"] + [c for c in J.columns if c.startswith("x_") or c.startswith("se_")])
table(pd.read_csv(RES / "h_estimate.csv"), "h_estimate", "External heat-transfer coefficient: Churchill correlation plus radiation (W\\,m$^{-2}$\\,K$^{-1}$).")
table(pd.read_csv(RES / "hold_power_vs_radius.csv"), "hold_power", "Hold power per bee as a function of the ball radius (Hosono plateau).")
table(pd.read_csv(RES / "abrol_test.csv"), "abrol", "Fixed-output prediction for the balls of Abrol (2006).")
table(pd.read_csv(RES / "sugahara_test.csv"), "sugahara", "Fixed-output prediction for the 6-cm balls of Sugahara et al. (2012).")
table(pd.read_csv(RES / "boundary_layer.csv"), "boundary_layer", "Boundary layer of the local thermostat.")
table(pd.read_csv(RES / "verification.csv"), "verification", "Verification of the analytic solutions.")
table(pd.read_csv(RES / "series_convergence.csv"), "convergence", "Truncation error of the centre series ($t=600$~s).")
table(pd.read_csv(RES / "digitisation_check.csv"), "digitisation", "Automatic versus manual digitisation (Hosono Fig.~2A).")
num = json.loads((RES / "thermostat_numbers.json").read_text())
table(pd.DataFrame(num["counterfactual"]), "modelfree", "Model-free heating rates, powers and hold powers.")

# --- formatted tables for the electronic supplementary material (scripts/22_model_checks.py)
NAMES = {"M0_fixed_power_kappa_free": r"Fixed output, $\kappa$ free", "M1_saturated": "Thermostat, fixed set point",
         "M2_saturated_drift": "Saturated thermostat, drifting set point",
         "M3_linear_drift_closed_form": "Linear thermostat, drifting set point",
         "S2_sphere_linear_drift_series": "Local thermostat in the conducting sphere"}
DSN = {"Hosono2017_2A": r"\emph{A.~mellifera} (Hosono \emph{et al.}, Fig.~2A)", "Ono1987": r"\emph{A.~cerana} (Ono \emph{et al.}, Fig.~2)"}
AC = pd.read_csv(RES / "aic_autocorrelation.csv")
L = [r"\begin{tabular}{@{}lrrrrr@{}}\toprule",
     r"Model & RMSE (K) & lag-1 autocorrelation & AIC ($n$ points) & AIC ($n_{\text{eff}}$ points) & $n$ / $n_{\text{eff}}$\\\midrule"]
for ds, g in AC.groupby("dataset", sort=False):
    L.append(rf"\multicolumn{{6}}{{@{{}}l}}{{{DSN[ds]}}}\\")
    for _, r in g.iterrows():
        L.append(f"{NAMES[r.model]} & {r.rmse:.2f} & {r.rho1:.2f} & ${r.aic:.1f}$ & ${r.aic_eff:.1f}$ & {int(r.n)} / {r.n_eff:.0f}\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "esm_autocorrelation.tex").write_text("\n".join(L) + "\n")
CMP = pd.read_csv(RES / "aic_comparisons.csv")
LAB = {"drift": "Drifting vs fixed set point", "ceiling": "Ceiling vs no ceiling", "fixed_power": "Thermostat vs fixed output",
       "scheme_core_vs_local": "Core heats vs local thermostat", "scheme_twozone_vs_local": "Two zones vs local thermostat",
       "scheme_central_vs_local": "Centre-following vs local thermostat"}
L = [r"\begin{tabular}{@{}llrr@{}}\toprule", r"Comparison & Record & $\Delta$AIC ($n$) & $\Delta$AIC ($n_{\text{eff}}$)\\\midrule"]
for _, r in CMP.iterrows():
    rec = "Hosono" if r.dataset.startswith("Hosono") else "Ono"
    L.append(f"{LAB[r.comparison]} & {rec} & ${r.dAIC:.1f}$ & ${r.dAIC_eff:.1f}$\\\\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "esm_aic_comparisons.tex").write_text("\n".join(L) + "\n")
HO = pd.read_csv(RES / "holdout_prediction.csv")
mods = ["M0_fixed_power_kappa_free", "M1_saturated", "M2_saturated_drift", "M3_linear_drift_closed_form"]
SHORT = {"M0_fixed_power_kappa_free": r"\shortstack{fixed output\\($\kappa$ free)}", "M1_saturated": r"\shortstack{fixed\\set point}",
         "M2_saturated_drift": r"\shortstack{saturated,\\drifting}", "M3_linear_drift_closed_form": r"\shortstack{linear,\\drifting}"}
L = [r"\begin{tabular}{@{}lrr" + "r" * len(mods) + r"@{}}\toprule",
     r"Record & cut (min) & held-out points & " + " & ".join(SHORT[x] for x in mods) + r"\\\midrule"]
for ds, g in HO.groupby("dataset", sort=False):
    rec = "Hosono" if ds.startswith("Hosono") else "Ono"
    for cut, h in g.groupby("cut_min"):
        cells = []
        for x in mods:
            r = h[h.model == x].iloc[0]
            cells.append(f"{r.rmse_test:.2f} (${r.bias_test:+.2f}$)")
        L.append(f"{rec} & {cut:.0f} & {int(h.n_test.iloc[0])} & " + " & ".join(cells) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
(OUT / "esm_holdout.tex").write_text("\n".join(L) + "\n")
print(sorted(p.name for p in OUT.glob("*.tex")))
