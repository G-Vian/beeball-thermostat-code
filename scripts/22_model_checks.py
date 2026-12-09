"""Model checks that do not rely on independent errors.

1. Residual autocorrelation and AIC with an effective number of points.
   The AIC of scripts/20 assumes independent Gaussian errors. The residuals of a smooth, densely digitised
   record are autocorrelated, and the number of points depends on how finely the figure was digitised.
   Here the lag-1 autocorrelation rho of the residuals of each fit is computed, an effective number of
   independent points is taken from the best-fitting model of each record, n_eff = n (1 - rho) / (1 + rho)
   (AR(1) approximation), and every AIC is recomputed as n_eff ln(RSS/n) + 2p. The same n_eff is applied to
   the regulation schemes of scripts/25.

2. Hold-out prediction.
   Each well-mixed model (M0-M3 of scripts/20) is fitted only to the part of the record before a cut time
   (15, 20 or 25 min) and then used to predict the rest of the fitting window, which it has not seen.
   Prediction error (RMSE and mean error) is computed on the held-out points only.

Writes results/aic_autocorrelation.csv, results/aic_comparisons.csv, results/holdout_prediction.csv,
results/holdout_curves.csv.
"""
import sys
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beeball.fitting import fit_multistart

spec = importlib.util.spec_from_file_location("fit_ball", ROOT / "scripts" / "20_fit_ball.py")
fb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fb)

OUT = ROOT / "results"
CUTS_MIN = [15.0, 20.0, 25.0]
MODELS = ["M0_fixed_power_kappa_free", "M1_saturated", "M2_saturated_drift", "M3_linear_drift_closed_form"]


def lag1(r):
    r = np.asarray(r) - np.mean(r)
    return float(np.sum(r[:-1] * r[1:]) / np.sum(r * r))


def autocorrelation_and_aic():
    fits = pd.read_csv(OUT / "ball_fits.csv")
    rows = []
    for ds, D in fb.datasets().items():
        d, _ = fb.window(D["d"])
        t, y = d.t_s.values, d.T_C.values
        for _, f in fits[fits.dataset == ds].iterrows():
            names = fb.SPECS[f.model][0]
            x = {k: f[f"x_{k}"] for k in names}
            r = fb.model_curve(f.model, x, t, D["T_inf"], D["T_init"], D["P"]) - y
            rows.append(dict(dataset=ds, model=f.model, n=len(r), p=int(f.p), rss=float(np.sum(r ** 2)),
                             rmse=float(np.sqrt(np.mean(r ** 2))), aic=float(f.aic), rho1=lag1(r)))
    A = pd.DataFrame(rows)
    # common effective n per record, from the residuals of its best-fitting model
    out = []
    for ds, g in A.groupby("dataset", sort=False):
        best = g.loc[g.rmse.idxmin()]
        n = int(best.n)
        neff = n * (1 - best.rho1) / (1 + best.rho1)
        g = g.copy()
        g["rho_best"] = best.rho1
        g["n_eff"] = neff
        g["aic_eff"] = neff * np.log(g.rss / g.n) + 2 * g.p
        out.append(g)
    A = pd.concat(out)
    A.to_csv(OUT / "aic_autocorrelation.csv", index=False)

    # comparisons used in the paper
    def pick(ds, m, col):
        return float(A[(A.dataset == ds) & (A.model == m)][col].iloc[0])
    comps = [("drift", "Hosono2017_2A", "M1_saturated", "M2_saturated_drift"),
             ("drift", "Ono1987", "M1_saturated", "M2_saturated_drift"),
             ("ceiling", "Hosono2017_2A", "M3_linear_drift_closed_form", "M2_saturated_drift"),
             ("fixed_power", "Hosono2017_2A", "M0_fixed_power_kappa_free", "M2_saturated_drift"),
             ("fixed_power", "Ono1987", "M0_fixed_power_kappa_free", "M3_linear_drift_closed_form")]
    C = [dict(comparison=c, dataset=ds, worse=w, better=b,
              dAIC=pick(ds, w, "aic") - pick(ds, b, "aic"),
              dAIC_eff=pick(ds, w, "aic_eff") - pick(ds, b, "aic_eff")) for c, ds, w, b in comps]
    # regulation schemes (scripts/25): same effective n per record, scaled to the schemes' n
    S = pd.read_csv(OUT / "regulation_schemes.csv")
    for ds in ["Hosono2017_2A", "Ono1987"]:
        g = S[S.dataset == ds].set_index("scheme")
        rho = float(A[A.dataset == ds].rho_best.iloc[0])
        n = int(g.n.iloc[0])
        neff = n * (1 - rho) / (1 + rho)
        aic_eff = neff * np.log(g.rmse ** 2) + 2 * g.p
        for s in g.index:
            if s == "local":
                continue
            C.append(dict(comparison=f"scheme_{s}_vs_local", dataset=ds, worse="local", better=s,
                          dAIC=float(g.loc["local", "aic"] - g.loc[s, "aic"]),
                          dAIC_eff=float(aic_eff["local"] - aic_eff[s])))
    C = pd.DataFrame(C)
    C.to_csv(OUT / "aic_comparisons.csv", index=False)
    print(A.round(3).to_string())
    print(C.round(2).to_string())


def holdout():
    rows, curves = [], []
    for ds, D in fb.datasets().items():
        d, t_end = fb.window(D["d"])
        P, T_inf, T_init = D["P"], D["T_inf"], D["T_init"]
        tgrid = np.linspace(0, t_end, 400)
        for cut in CUTS_MIN:
            train = d[d.t_s <= cut * 60]
            test = d[d.t_s > cut * 60]
            for name in MODELS:
                names, lo, hi = fb.SPECS[name]

                def res(xv, t=train.t_s.values, y=train.T_C.values):
                    return fb.model_curve(name, dict(zip(names, xv)), t, T_inf, T_init, P) - y
                fr = fit_multistart(res, names, lo, hi, n_random=16, seed=3)
                x = fr["x"]
                pred = fb.model_curve(name, x, test.t_s.values, T_inf, T_init, P)
                e = pred - test.T_C.values
                rows.append(dict(dataset=ds, cut_min=cut, model=name, n_train=len(train), n_test=len(test),
                                 rmse_train=fr["rmse"], rmse_test=float(np.sqrt(np.mean(e ** 2))),
                                 bias_test=float(np.mean(e)), err_end=float(e[-1]),
                                 **{f"x_{k}": v for k, v in x.items()}))
                if cut == 20.0:
                    curves.append(pd.DataFrame(dict(dataset=ds, cut_min=cut, model=name, t_s=tgrid,
                                                    T_C=fb.model_curve(name, x, tgrid, T_inf, T_init, P))))
                print(f"{ds:15s} cut={cut:4.1f} {name:30s} train={fr['rmse']:.3f} test={rows[-1]['rmse_test']:.3f} "
                      f"bias={rows[-1]['bias_test']:+.3f}", flush=True)
    H = pd.DataFrame(rows)
    H.to_csv(OUT / "holdout_prediction.csv", index=False)
    pd.concat(curves).to_csv(OUT / "holdout_curves.csv", index=False)


if __name__ == "__main__":
    autocorrelation_and_aic()
    holdout()
