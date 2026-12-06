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
print(sorted(p.name for p in OUT.glob("*.tex")))
