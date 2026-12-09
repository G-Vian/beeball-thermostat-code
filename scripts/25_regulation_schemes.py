"""Compare where in the ball the bees produce heat: four regulation schemes fitted to the centre records.

Every record used here comes from one probe at the centre of the ball, so the radial distribution of heat
production is an assumption of the model. This script fits four schemes of the conducting ball to the
centre temperature and reports what each implies for the rest of the ball. All schemes have a drifting set
point theta_ref(t) = Tref0 - Tinf - delta (t - t0)+ and an output between 0 and a ceiling a (K/s):

  local   : every bee is a local thermostat          g/rho c = clip(mu [theta_ref - theta(r)], 0, a)
  central : every bee follows the centre (uniform)   g/rho c = clip(mu [theta_ref - theta(0)], 0, a)
  twozone : core bees (r < b/2) as 'local'; outer bees aim Delta lower
  core    : only core bees (r < b/2) heat, as 'local'; outer bees are passive

Finite volumes (40 shells; checked against the series solution) with the same fitting window as 20_fit_ball.py.
Sensitivity: a core of 2b/3, and a sensor 5 mm from the centre.

Writes results/regulation_schemes.csv, regulation_schemes_curves.csv, regulation_schemes_profiles.csv,
regulation_schemes_sensitivity.csv, regulation_schemes_check.csv.
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beeball.params import BallParams
from beeball import data, sphere
from beeball.fitting import fit_multistart

OUT = ROOT / "results"
OUT.mkdir(exist_ok=True)
NSHELL = 40
T_PLATEAU = 15 * 60.0          # reference time on the plateau, s


def window(d):
    i_max = int(d.T_C.idxmax())
    after = d.loc[i_max:]
    below = after[after.T_C < 40.0]
    t_end = float(below.t_s.iloc[0]) if len(below) else float(d.t_s.max())
    return d[d.t_s < t_end].reset_index(drop=True), t_end


def datasets():
    P_h = BallParams(b=0.03)
    hA = data.hosono("A", "ball")
    P_o = BallParams(b=(250 / BallParams().n_bees_per_m3 * 3 / (4 * np.pi)) ** (1 / 3))
    on = data.ono("ball")
    return {"Hosono2017_2A": dict(d=hA, T_inf=data.hosono("A", "air").T_C.mean(), P=P_h),
            "Ono1987": dict(d=on, T_inf=data.ono("air").T_C.mean(), P=P_o)}


class Ball:
    """Conducting sphere in finite volumes with a regulated source."""

    def __init__(self, P, n=NSHELL):
        b, k, h = P.b, P.k, P.h
        self.P, self.n = P, n
        dr = b / n
        rf = np.linspace(0.0, b, n + 1)
        self.rc = 0.5 * (rf[:-1] + rf[1:])
        self.V = 4.0 / 3.0 * np.pi * (rf[1:] ** 3 - rf[:-1] ** 3)
        A = 4.0 * np.pi * rf ** 2
        self.Gin = k * A[1:-1] / dr
        self.Gout = 1.0 / (0.5 * dr / (k * A[-1]) + 1.0 / (h * A[-1]))
        self.C = P.rhoc * self.V

    def source(self, scheme, x, th, theta_ref, rc_frac, floor=0.0):
        """heating rate g/rho c of each shell, K/s"""
        mu, a = x["mu"], x["a"]
        core = self.rc < rc_frac * self.P.b
        if scheme == "local":
            return np.clip(mu * (theta_ref - th), floor, a)
        if scheme == "central":
            th0 = (9.0 * th[0] - th[1]) / 8.0
            return np.full_like(th, np.clip(mu * (theta_ref - th0), floor, a))
        if scheme == "twozone":
            return np.clip(mu * (np.where(core, theta_ref, theta_ref - x["Delta"]) - th), floor, a)
        if scheme == "core":
            return np.where(core, np.clip(mu * (theta_ref - th), floor, a), 0.0)
        raise ValueError(scheme)

    def run(self, scheme, x, t_eval, T_inf, rc_frac=0.5, floor=0.0):
        t0, Tref0, delta = x["t0"], x["Tref0"], x["delta"]

        def rhs(t, th):
            q = np.zeros_like(th)
            fl = self.Gin * (th[1:] - th[:-1])
            q[:-1] += fl
            q[1:] -= fl
            q[-1] -= self.Gout * th[-1]
            q /= self.C
            if t >= t0:
                q = q + self.source(scheme, x, th, Tref0 - T_inf - delta * (t - t0), rc_frac, floor)
            return q

        sol = solve_ivp(rhs, (0.0, float(np.max(t_eval))), np.zeros(self.n), t_eval=t_eval, method="LSODA",
                        rtol=1e-6, atol=1e-6, max_step=4.0)
        th = sol.y
        return (9.0 * th[0] - th[1]) / 8.0, th


SPECS = {
    "local":   (["t0", "a", "mu", "Tref0", "delta"],          [0, 1e-3, 1e-3, 35, 0.0],      [600, 1.0, 0.5, 70, 0.02]),
    "central": (["t0", "a", "mu", "Tref0", "delta"],          [0, 1e-3, 1e-3, 35, 0.0],      [600, 1.0, 0.5, 70, 0.02]),
    "twozone": (["t0", "a", "mu", "Tref0", "delta", "Delta"], [0, 1e-3, 1e-3, 35, 0.0, 0.0], [600, 1.0, 0.5, 70, 0.02, 25.0]),
    "core":    (["t0", "a", "mu", "Tref0", "delta"],          [0, 1e-3, 1e-3, 35, 0.0],      [600, 8.0, 2.0, 70, 0.02]),
}
X0 = {"Hosono2017_2A": dict(t0=73, a=0.19, mu=0.016, Tref0=47, delta=0.003, Delta=3.0),
      "Ono1987": dict(t0=65, a=0.3, mu=0.008, Tref0=50, delta=0.005, Delta=3.0)}


def start(ds, scheme, names):
    if scheme == "core":
        return [X0[ds]["t0"], 1.5, 0.1, X0[ds]["Tref0"], X0[ds]["delta"]]
    return [X0[ds][k] for k in names]


def fit(ds, D, scheme, rc_frac=0.5, r_sensor=0.0):
    d, t_end = window(D["d"])
    t, y = d.t_s.values, d.T_C.values
    ball = Ball(D["P"])
    names, lo, hi = SPECS[scheme]
    i_s = int(np.argmin(np.abs(ball.rc - r_sensor)))

    def res(xv):
        c, th = ball.run(scheme, dict(zip(names, xv)), t, D["T_inf"], rc_frac=rc_frac)
        return D["T_inf"] + (c if r_sensor == 0.0 else th[i_s]) - y

    fr = fit_multistart(res, names, lo, hi, x0_list=[start(ds, scheme, names)], n_random=4, seed=5, max_nfev=400)
    return fr, ball, t_end


def check_against_series():
    """Finite volumes vs the series of the linear local thermostat (output allowed to be negative)."""
    D = datasets()["Hosono2017_2A"]
    P = D["P"]
    t = np.linspace(0, 1900, 96)
    x = dict(t0=73.0, a=99.0, mu=0.0146, Tref0=45.7, delta=0.17 / 60)
    ser = sphere.theta_linear_thermostat([0.0], t, b=P.b, k=P.k, h=P.h, rhoc=P.rhoc, mu=x["mu"],
                                         theta_ref0=x["Tref0"] - D["T_inf"], delta=x["delta"], N=200, t0=x["t0"])[0]
    ball = Ball(P)
    fv_neg, _ = ball.run("local", x, t, D["T_inf"], floor=-99.0)
    fv_pos, _ = ball.run("local", x, t, D["T_inf"], floor=0.0)
    return pd.DataFrame([dict(max_abs_diff_K=float(np.max(np.abs(fv_neg - ser))),
                              diff_with_output_floor_at_zero_end_K=float(fv_pos[-1] - ser[-1]))])


def main():
    rows, curves, profiles, sens = [], [], [], []
    for ds, D in datasets().items():
        P, T_inf = D["P"], D["T_inf"]
        for scheme in SPECS:
            tic = time.time()
            fr, ball, t_end = fit(ds, D, scheme)
            x = fr["x"]
            tg = np.linspace(0, t_end, 400)
            cen, th = ball.run(scheme, x, tg, T_inf)
            thr = x["Tref0"] - T_inf - x["delta"] * np.clip(tg - x["t0"], 0, None)
            G = np.array([ball.source(scheme, x, th[:, i], thr[i], 0.5) if tt >= x["t0"] else np.zeros(ball.n)
                          for i, tt in enumerate(tg)]).T
            Pbee = 1e3 * G * P.c_tissue * P.m_bee                      # mW per bee, shell x time
            core = ball.rc < 0.5 * P.b
            ip = int(np.argmin(np.abs(tg - T_PLATEAU)))
            w = lambda mask: (Pbee[mask, ip] * ball.V[mask]).sum() / ball.V[mask].sum()
            Pmax = float(Pbee.max())
            Pcore = float(w(core))
            rows.append(dict(dataset=ds, scheme=scheme, n=fr["n"], p=fr["p"], rmse=fr["rmse"], aic=fr["aic"],
                             at_bound=";".join(fr["at_bound"]), **{f"x_{k}": v for k, v in x.items()},
                             delta_K_per_min=60 * x["delta"], P_onset_max_mW=Pmax,
                             P_plateau_mean_mW=float(w(np.ones_like(core))), P_plateau_core_mW=Pcore,
                             P_plateau_outer_mW=float(w(~core)),
                             cut_factor_core=Pmax / Pcore if Pcore > 0 else np.nan,
                             heat_share_core=float((G[core, ip] * ball.V[core]).sum() / max((G[:, ip] * ball.V).sum(), 1e-12)),
                             T_centre_plateau=float(T_inf + cen[ip]), T_surface_plateau=float(T_inf + th[-1, ip]),
                             dT_centre_surface=float(cen[ip] - th[-1, ip]), seconds=time.time() - tic))
            curves.append(pd.DataFrame(dict(dataset=ds, scheme=scheme, t_s=tg, T_centre_C=T_inf + cen)))
            profiles.append(pd.DataFrame(dict(dataset=ds, scheme=scheme, r_mm=1e3 * ball.rc, T_C=T_inf + th[:, ip],
                                              P_bee_mW=Pbee[:, ip])))
            print(f"{ds:15s} {scheme:8s} rmse={fr['rmse']:.3f} aic={fr['aic']:.1f} dT={rows[-1]['dT_centre_surface']:.1f} "
                  f"Pmax={Pmax:.0f} Pcore={Pcore:.1f} ({time.time() - tic:.0f} s)", flush=True)
        for scheme, rc_frac, r_s, label in [("core", 2 / 3, 0.0, "core radius 2b/3"),
                                            ("local", 0.5, 0.005, "sensor 5 mm from centre"),
                                            ("core", 0.5, 0.005, "sensor 5 mm from centre")]:
            fr, _, _ = fit(ds, D, scheme, rc_frac=rc_frac, r_sensor=r_s)
            sens.append(dict(dataset=ds, scheme=scheme, variant=label, rmse=fr["rmse"], aic=fr["aic"],
                             delta_K_per_min=60 * fr["x"]["delta"]))
            print(f"  sensitivity {ds} {scheme} {label}: rmse={fr['rmse']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "regulation_schemes.csv", index=False)
    pd.concat(curves).to_csv(OUT / "regulation_schemes_curves.csv", index=False)
    pd.concat(profiles).to_csv(OUT / "regulation_schemes_profiles.csv", index=False)
    pd.DataFrame(sens).to_csv(OUT / "regulation_schemes_sensitivity.csv", index=False)
    chk = check_against_series()
    chk.to_csv(OUT / "regulation_schemes_check.csv", index=False)
    print(chk.round(4).to_string())


if __name__ == "__main__":
    main()
