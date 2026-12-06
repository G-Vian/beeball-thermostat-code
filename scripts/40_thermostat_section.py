"""Numbers for the thermostat section: model-free heating rates, unregulated counterfactual,
hold power, the N^(1/3) test (Abrol 2006), the ball-size test (Sugahara 2012), species
pattern of plateaus, and the thermal boundary layer created by a local thermostat.

Writes results/thermostat_numbers.json, results/abrol_test.csv, results/sugahara_test.csv,
results/species_plateaus.csv, results/power_per_bee.csv.
"""
import sys, json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beeball.params import BallParams, PHYSIOLOGY
from beeball import sphere, data

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
P = BallParams()
num = {}


def max_slope(d, t_end_s, step=10.0, win=60.0):
    tt = np.arange(d.t_s.min(), t_end_s, step)
    TT = np.interp(tt, d.t_s, d.T_C)
    w = int(win / step)
    Ts = pd.Series(TT).rolling(w, center=True, min_periods=1).mean().values
    dT = np.gradient(Ts, tt)
    i = int(np.argmax(dT))
    return float(dT[i]), float(Ts[i]), float(tt[i])


# 1) model-free initial heating rates and the unregulated counterfactual
rows = []
for name, d, air, b in [("Hosono2017_2A", data.hosono("A", "ball"), data.hosono("A", "air").T_C.mean(), 0.03),
                        ("Ono1987", data.ono("ball"), data.ono("air").T_C.mean(),
                         (250 / P.n_bees_per_m3 * 3 / (4 * np.pi)) ** (1 / 3))]:
    Pb = BallParams(b=b)
    s, Ts, ts = max_slope(d, d.t_s[d.T_C.idxmax()])
    a_min = s + Pb.kappa * (Ts - air)                     # lower bound of g/(rho c) at that instant
    plateau = d[(d.t_min > 10) & (d.t_min < 25)].T_C.median()
    rows.append(dict(dataset=name, b_m=b, kappa=Pb.kappa, max_slope_K_per_min=60 * s, T_at_max_slope=Ts,
                     t_at_max_slope_min=ts / 60, a_min_K_per_s=a_min,
                     P_bee_min_mW=1e3 * Pb.power_per_bee(a_min),
                     unregulated_excess_lumped_K=a_min / Pb.kappa,
                     unregulated_excess_sphere_centre_K=float(sphere.theta_steady_uniform(0.0, b=b, k=P.k, h=P.h, g=a_min * P.rhoc)),
                     time_to_50C_min=float(-np.log(1 - (50 - air) * Pb.kappa / a_min) / Pb.kappa / 60),
                     T_plateau_median_10_25min=plateau, T_inf=air,
                     P_hold_mW=1e3 * Pb.power_per_bee(Pb.kappa * (plateau - air))))
R1 = pd.DataFrame(rows)
# hold power sensitivity to radius (Hosono): b from 2.0 to 3.4 cm
plat = R1.loc[0, "T_plateau_median_10_25min"]; air = R1.loc[0, "T_inf"]
sens = [dict(b_cm=bc, n_bees=BallParams(b=bc / 100).n_bees(),
             P_hold_mW=1e3 * BallParams(b=bc / 100).power_per_bee(BallParams(b=bc / 100).kappa * (plat - air)))
        for bc in [2.0, 2.25, 2.5, 3.0, 3.4]]
pd.DataFrame(sens).to_csv(OUT / "hold_power_vs_radius.csv", index=False)
num["counterfactual"] = R1.to_dict(orient="records")
num["hold_power_vs_radius"] = sens

# 2) per-bee power table
fits = pd.read_csv(OUT / "ball_fits.csv")
pw = []
for _, r in fits.iterrows():
    pw.append(dict(dataset=r.dataset, model=r.model, P_max_mW=r.get("P_max_mW"), P_initial_mW=r.get("P_initial_mW"),
                   P_hold_mW=r.get("P_hold_mW")))
for k, v in PHYSIOLOGY.items():
    pw.append(dict(dataset="physiology", model=k, P_max_mW=1e3 * v))
pd.DataFrame(pw).to_csv(OUT / "power_per_bee.csv", index=False)

# 3) Abrol (2006): spread of T expected under fixed per-bee power when only N varies
rng = np.random.default_rng(0)
N = rng.normal(175.67, 37.35, 200000)
N = N[(N >= 86) & (N <= 240)]
x = (N / N.mean()) ** (1 / 3)                              # b / b_mean
ab = []
for dT in [15.0, 17.5, 20.0]:
    # lumped (Newton) excess ~ b ; conduction-dominated centre excess ~ b^2 ; mixed with Bi = 1.65 at b_mean
    lumped_T = dT * x
    w_c = 0.5 * P.Bi / (1 + 0.5 * P.Bi)                     # share of the conduction term at b_mean (uniform g)
    sphere_T = dT * ((1 - w_c) * x + w_c * x ** 2)
    ab.append(dict(mean_excess_K=dT, sd_pred_lumped_K=lumped_T.std(), sd_pred_sphere_K=sphere_T.std(),
                   range_pred_lumped_K=float(dT * ((240 / N.mean()) ** (1 / 3) - (86 / N.mean()) ** (1 / 3))),
                   sd_observed_K=0.51, r_observed=0.22, n_observed=22))
pd.DataFrame(ab).to_csv(OUT / "abrol_test.csv", index=False)
num["abrol"] = ab

# 4) Sugahara (2012): ball diameter 6 cm (V. mandarinia) vs 4.5 cm (V. simillima), both max 45.9 degC
su = []
for Tinf in [20.0, 25.0, 28.0]:
    dT_sim = 45.9 - Tinf
    ratio_l = 6.0 / 4.5
    w_c = 0.5 * P.Bi / (1 + 0.5 * P.Bi)
    ratio_s = (1 - w_c) * ratio_l + w_c * ratio_l ** 2
    su.append(dict(T_inf=Tinf, T_pred_mandarinia_lumped=Tinf + dT_sim * ratio_l,
                   T_pred_mandarinia_sphere=Tinf + dT_sim * ratio_s, T_obs_mandarinia=45.9, T_obs_sd=0.9))
pd.DataFrame(su).to_csv(OUT / "sugahara_test.csv", index=False)
num["sugahara"] = su

# 5) species pattern of plateaus
PL = data.plateaus()
PL["species_group"] = np.where(PL.bee.str.contains("cerana"), "A. cerana", "A. mellifera")
sp = PL.groupby("species_group").T_max_mean.agg(["count", "mean", "min", "max"]).reset_index()
sp.to_csv(OUT / "species_plateaus.csv", index=False)
num["species"] = sp.to_dict(orient="records")

# 6) thermal boundary layer of the local linear thermostat
bl = []
for _, r in fits[fits.model.isin(["S2_sphere_linear_drift_series", "M3_linear_drift_closed_form"])].iterrows():
    mu = r.x_mu
    ell = np.sqrt(P.alpha / mu)
    th_ref = r.x_Tref0 - r.T_inf
    prof = sphere.theta_steady_linear_thermostat([0.0, r.b - ell, r.b], b=r.b, k=P.k, h=P.h, mu=mu, alpha=P.alpha, theta_ref=th_ref)
    unif = sphere.theta_steady_uniform([0.0, r.b], b=r.b, k=P.k, h=P.h, g=1.0)
    bl.append(dict(dataset=r.dataset, model=r.model, mu=mu, ell_mm=1e3 * ell, Theta=(r.b / ell) ** 2,
                   centre_excess=prof[0], surface_excess=prof[2], surface_over_centre=prof[2] / prof[0],
                   surface_over_centre_unregulated=unif[1] / unif[0]))
pd.DataFrame(bl).to_csv(OUT / "boundary_layer.csv", index=False)
num["boundary_layer"] = bl

(OUT / "thermostat_numbers.json").write_text(json.dumps(num, indent=2, default=float))
if __name__ == "__main__":
    pd.set_option("display.width", 200)
    print(R1.round(3).T.to_string())
    print(pd.DataFrame(sens).round(2).to_string())
    print(pd.DataFrame(ab).round(3).to_string())
    print(pd.DataFrame(su).round(2).to_string())
    print(sp.round(2).to_string())
    print(pd.DataFrame(bl).round(4).to_string())
