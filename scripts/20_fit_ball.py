"""Fit heat-production laws of the ball to the ball-temperature records.

Data sets
  Hosono et al. 2017 Fig. 2A, sensor on the side of the hornet thorax (A. mellifera x V. simillima)
  Ono et al. 1987 Fig. 2, thermistor inside the ball (A. cerana japonica x V. simillima)

Fitting window: from the start of the record to the first time the ball falls below
40 degC after its maximum (end of the heat-retaining phase in Hosono's definition).

Writes results/ball_fits.csv, results/ball_fit_curves.csv, results/breakup_fits.csv.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beeball.params import BallParams
from beeball import lumped, sphere, data
from beeball.fitting import fit_multistart

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)


def window(d):
    i_max = int(d.T_C.idxmax())
    after = d.loc[i_max:]
    below = after[after.T_C < 40.0]
    t_end = float(below.t_s.iloc[0]) if len(below) else float(d.t_s.max())
    return d[d.t_s < t_end].reset_index(drop=True), t_end


def datasets():
    P_h = BallParams(b=0.03)                       # radius not reported by Hosono; 3 cm baseline
    hA = data.hosono("A", "ball")
    airA = data.hosono("A", "air").T_C.mean()
    P_o = BallParams(b=(250 / BallParams().n_bees_per_m3 * 3 / (4 * np.pi)) ** (1 / 3))  # ~250 bees (Ono 1987)
    on = data.ono("ball")
    airO = data.ono("air").T_C.mean()
    return {
        "Hosono2017_2A": dict(d=hA, T_inf=airA, P=P_h, T_init=float(hA[hA.t_min < 1.5].T_C.median())),
        "Ono1987": dict(d=on, T_inf=airO, P=P_o, T_init=airO),
    }


def model_curve(name, x, t, T_inf, T_init, P):
    if name == "M0_fixed_power_kappa_free":
        return lumped.fixed_power(t, t0=x["t0"], a=x["a"], kappa=x["kappa"], T_inf=T_inf, T_init=T_init)
    if name == "M1_saturated":
        return lumped.thermostat(t, t0=x["t0"], a=x["a"], mu=x["mu"], Tref0=x["Tref0"], delta=0.0,
                                 kappa=P.kappa, T_inf=T_inf, T_init=T_init)
    if name == "M2_saturated_drift":
        return lumped.thermostat(t, t0=x["t0"], a=x["a"], mu=x["mu"], Tref0=x["Tref0"], delta=x["delta"],
                                 kappa=P.kappa, T_inf=T_inf, T_init=T_init)
    if name == "M3_linear_drift_closed_form":
        return lumped.proportional_closed_form(t, t0=x["t0"], mu=x["mu"], Tref0=x["Tref0"], delta=x["delta"],
                                               kappa=P.kappa, T_inf=T_inf, T_init=T_init)
    if name == "S2_sphere_linear_drift_series":
        th = sphere.theta_linear_thermostat([0.0], t, b=P.b, k=P.k, h=P.h, rhoc=P.rhoc, mu=x["mu"],
                                            theta_ref0=x["Tref0"] - T_inf, delta=x["delta"], N=120, t0=x["t0"])[0]
        return T_inf + th + (T_init - T_inf) * (t < x["t0"])
    raise ValueError(name)


SPECS = {
    # name: (param names, lower, upper)
    "M0_fixed_power_kappa_free": (["t0", "a", "kappa"], [0, 1e-3, 1e-5], [600, 1.0, 0.2]),
    "M1_saturated": (["t0", "a", "mu", "Tref0"], [0, 1e-3, 1e-3, 35], [600, 1.0, 0.5, 55]),
    "M2_saturated_drift": (["t0", "a", "mu", "Tref0", "delta"], [0, 1e-3, 1e-3, 35, 0.0], [600, 1.0, 0.5, 55, 0.02]),
    "M3_linear_drift_closed_form": (["t0", "mu", "Tref0", "delta"], [0, 1e-4, 35, 0.0], [600, 0.5, 70, 0.02]),
    "S2_sphere_linear_drift_series": (["t0", "mu", "Tref0", "delta"], [0, 1e-4, 35, 0.0], [600, 0.5, 70, 0.02]),
}


def run():
    rows, curves, best = [], [], {}
    for ds, D in datasets().items():
        d, t_end = window(D["d"])
        t, y = d.t_s.values, d.T_C.values
        P, T_inf, T_init = D["P"], D["T_inf"], D["T_init"]
        tgrid = np.linspace(0, D["d"].t_s.max(), 600)
        for name, (names, lo, hi) in SPECS.items():
            def res(xv):
                x = dict(zip(names, xv))
                return model_curve(name, x, t, T_inf, T_init, P) - y
            fr = fit_multistart(res, names, lo, hi, n_random=10 if name.startswith("S2") else 16, seed=3)
            x = fr["x"]
            # derived quantities
            der = {}
            if "a" in x:
                der["P_max_mW"] = 1e3 * P.power_per_bee(x["a"])
            if name == "M0_fixed_power_kappa_free":
                der["h_implied"] = x["kappa"] * P.b * P.rhoc / 3.0
                der["kappa_over_physical"] = x["kappa"] / P.kappa
            if name != "M0_fixed_power_kappa_free":
                der["mu_over_kappa"] = x["mu"] / P.kappa
                # held temperature and hold power at the plateau (no drift): T* = (mu Tref + kappa Tinf)/(mu+kappa)
                Tstar = (x["mu"] * x["Tref0"] + P.kappa * T_inf) / (x["mu"] + P.kappa)
                der["T_star"] = Tstar
                der["P_hold_mW"] = 1e3 * P.power_per_bee(P.kappa * (Tstar - T_inf))
            if name.startswith("M3") or name.startswith("S2"):
                der["P_initial_mW"] = 1e3 * P.power_per_bee(x["mu"] * (x["Tref0"] - T_init))
            rows.append(dict(dataset=ds, model=name, n=fr["n"], p=fr["p"], rmse=fr["rmse"], aic=fr["aic"], bic=fr["bic"],
                             t_end_min=t_end / 60, T_inf=T_inf, b=P.b, kappa=P.kappa, n_bees=P.n_bees(),
                             at_bound=";".join(fr["at_bound"]),
                             **{f"x_{k}": v for k, v in x.items()}, **{f"se_{k}": v for k, v in fr["se"].items()}, **der))
            yg = model_curve(name, x, tgrid, T_inf, T_init, P)
            curves.append(pd.DataFrame(dict(dataset=ds, model=name, t_s=tgrid, T_C=yg)))
            best[(ds, name)] = x
            print(f"{ds:15s} {name:32s} rmse={fr['rmse']:.3f} aic={fr['aic']:.1f} x={ {k: round(v, 5) for k, v in x.items()} } {der}", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(OUT / "ball_fits.csv", index=False)
    pd.concat(curves).to_csv(OUT / "ball_fit_curves.csv", index=False)
    # unregulated counterfactual: keep the initial power of M2 forever, physical kappa
    cf = []
    for ds, D in datasets().items():
        x = best[(ds, "M2_saturated_drift")]
        P = D["P"]
        cf.append(dict(dataset=ds, a=x["a"], steady_excess_lumped=x["a"] / P.kappa,
                       steady_excess_sphere_centre=float(sphere.theta_steady_uniform(0.0, b=P.b, k=P.k, h=P.h, g=x["a"] * P.rhoc)),
                       T_inf=D["T_inf"], time_to_reach_50C_min=(-np.log(1 - (50 - D["T_inf"]) * P.kappa / x["a"]) / P.kappa) / 60))
    pd.DataFrame(cf).to_csv(OUT / "unregulated_counterfactual.csv", index=False)
    print(pd.DataFrame(cf).round(2).to_string())
    return R


def breakup():
    """Exponential cooling after the last maximum following the heat-retaining phase."""
    rows = []
    for panel, series in [("A", "ball"), ("A", "thorax")]:
        d = data.hosono(panel, series)
        T_inf = data.hosono("A", "air").T_C.mean()
        late = d[d.t_min > 34]
        i0 = int(late.T_C.idxmax())
        seg = d.loc[i0:]
        t0 = seg.t_s.iloc[0]
        from scipy.optimize import curve_fit
        f = lambda t, T0, tau: T_inf + (T0 - T_inf) * np.exp(-(t - t0) / tau)
        p, cov = curve_fit(f, seg.t_s.values, seg.T_C.values, p0=[seg.T_C.iloc[0], 300])
        rows.append(dict(dataset=f"Hosono2017_2{panel}", series=series, t_start_min=t0 / 60, T0=p[0], tau_s=p[1],
                         tau_se=np.sqrt(cov[1, 1]), tau_intact_lumped_s=1 / BallParams().kappa))
    for series in ["ball"]:
        d = data.ono(series)
        T_inf = data.ono("air").T_C.mean()
        late = d[(d.t_min > 30) & (d.t_min < 45)]
        seg = late[late.t_min > 33.5]
        t0 = seg.t_s.iloc[0]
        from scipy.optimize import curve_fit
        f = lambda t, T0, tau: T_inf + (T0 - T_inf) * np.exp(-(t - t0) / tau)
        p, cov = curve_fit(f, seg.t_s.values, seg.T_C.values, p0=[seg.T_C.iloc[0], 300])
        rows.append(dict(dataset="Ono1987", series=series, t_start_min=t0 / 60, T0=p[0], tau_s=p[1],
                         tau_se=np.sqrt(cov[1, 1]), tau_intact_lumped_s=np.nan))
    B = pd.DataFrame(rows)
    B.to_csv(OUT / "breakup_fits.csv", index=False)
    print(B.round(3).to_string())


if __name__ == "__main__":
    run()
    breakup()
