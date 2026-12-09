"""Two-mode heating model (paper appendix 'A two-mode heating rule'): bees with two modes of heat
production, 'high' and 'maintain'.

Every bee starts in the high mode, producing heat at the rate a_H (as heating rate of the ball, K/s), and switches
for good to the maintain mode, a_M, when the temperature where it sits first reaches T_s. Heat production does not
depend on time except through this switch.

Two versions are fitted to the two ball records of the paper (same windows and constants as scripts/20 and 25):
  W (well mixed): the ball has one temperature, so all bees switch together when the ball reaches T_s;
                  closed form (two exponential pieces with the physical loss rate kappa).
  L (local)     : conducting sphere in finite volumes (400 shells refined towards the surface, checked against a
                  uniform 40 and refined 100 and 800); each shell switches when its own temperature reaches T_s;
                  the record is compared with the centre temperature.
Each version is also fitted to the first 20 min only and asked to predict the rest (hold-out test). As a
sensitivity check, version W is also fitted with the loss rate kappa free.

Writes results/two_mode_fits.csv, two_mode_curves.csv, two_mode_inside.csv, two_mode_profiles.csv,
two_mode_holdout.csv, two_mode_kappa_free.csv and two_mode_check.csv.
"""
import sys
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from beeball.params import BallParams
from beeball import sphere
from beeball.fitting import fit_multistart

spec = importlib.util.spec_from_file_location("fit_ball", ROOT / "scripts" / "20_fit_ball.py")
fb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fb)

OUT = ROOT / "results"
OUT.mkdir(parents=True, exist_ok=True)
NSHELL = 400                 # shells, refined towards the surface (converged: 400 and 800 agree; 100-200 do not)
DT = 0.5                     # s, implicit Euler step
NAMES = ["t0", "aH", "aM", "Ts"]
LO = [0.0, 1e-3, 0.0, 35.0]
HI = [600.0, 2.0, 0.5, 55.0]


# ----------------------------------------------------------------------------------------------- well mixed
def well_mixed(t, x, T_inf, T_init, kappa):
    """Closed form: fixed output aH until T reaches Ts, then fixed output aM (no return)."""
    t0, aH, aM, Ts = x["t0"], x["aH"], x["aM"], x["Ts"]
    tp = np.clip(t - t0, 0.0, None)
    th0 = T_init - T_inf
    thH = th0 * np.exp(-kappa * tp) + aH / kappa * (1 - np.exp(-kappa * tp))
    ths = Ts - T_inf
    if aH / kappa > ths and th0 < ths:
        tsw = -np.log((aH / kappa - ths) / (aH / kappa - th0)) / kappa
    elif th0 >= ths:
        tsw = 0.0
    else:
        tsw = np.inf
    u = np.clip(tp - tsw, 0.0, None)
    thM = ths * np.exp(-kappa * u) + aM / kappa * (1 - np.exp(-kappa * u))
    th = np.where(tp < tsw, thH, thM)
    out = T_inf + th
    return np.where(t < t0, T_init, out), t0 + tsw


# ----------------------------------------------------------------------------------------------- local (sphere)
class Ball:
    """Conducting sphere in finite volumes. The grid is refined towards the surface, r = b [1 - (1 - xi)^2],
    because with a one-way local switch the bees in a thin outer layer never reach Ts, and that layer must be
    resolved (a uniform grid of 40 shells is far too coarse: see the grid check)."""

    def __init__(self, P, n=NSHELL, dt=DT, uniform=False):
        b, k, h = P.b, P.k, P.h
        self.P, self.n, self.dt = P, n, dt
        xi = np.linspace(0.0, 1.0, n + 1)
        rf = b * xi if uniform else b * (1.0 - (1.0 - xi) ** 2)
        self.rf = rf
        self.rc = 0.5 * (rf[:-1] + rf[1:])
        self.V = 4.0 / 3.0 * np.pi * (rf[1:] ** 3 - rf[:-1] ** 3)
        A = 4.0 * np.pi * rf ** 2
        Gin = k * A[1:-1] / (self.rc[1:] - self.rc[:-1])
        Gout = 1.0 / ((rf[-1] - self.rc[-1]) / (k * A[-1]) + 1.0 / (h * A[-1]))
        C = P.rhoc * self.V
        L = np.zeros((n, n))
        for i in range(n - 1):
            L[i, i] -= Gin[i]; L[i, i + 1] += Gin[i]
            L[i + 1, i + 1] -= Gin[i]; L[i + 1, i] += Gin[i]
        L[-1, -1] -= Gout
        self.L = L / C[:, None]
        self.Ainv = np.linalg.inv(np.eye(n) - dt * self.L)
        r1, r2 = self.rc[0], self.rc[1]           # centre value from theta = A0 + B0 r^2 through the first two cells
        self.w1, self.w2 = r2 ** 2 / (r2 ** 2 - r1 ** 2), -r1 ** 2 / (r2 ** 2 - r1 ** 2)

    def centre(self, th):
        return self.w1 * th[0] + self.w2 * th[1]

    def run(self, x, t_end, T_inf, keep_inside=False):
        """Implicit Euler; a shell switches in the step in which it crosses Ts, with the source of that step
        weighted by the fraction of the step spent before the crossing (keeps the fit smooth in Ts)."""
        t0, aH, aM, ths = x["t0"], x["aH"], x["aM"], x["Ts"] - T_inf
        n_steps = int(np.ceil(t_end / self.dt)) + 1
        th = np.zeros(self.n)
        sw = np.zeros(self.n, bool)
        tsw = np.full(self.n, np.nan)
        tt = np.arange(n_steps) * self.dt
        centre = np.zeros(n_steps)
        inside = [] if keep_inside else None
        for j in range(1, n_steps):
            t_new = tt[j]
            frac_on = np.clip((t_new - t0) / self.dt, 0.0, 1.0)   # source switched on at t0 (sub-step)
            q = np.where(sw, aM, aH) * frac_on
            new = self.Ainv @ (th + self.dt * q)
            if t_new > t0:
                cross = (~sw) & (new >= ths)
                if cross.any():
                    f = np.clip((ths - th[cross]) / np.maximum(new[cross] - th[cross], 1e-12), 0.0, 1.0)
                    q2 = q.copy()
                    q2[cross] = (f * aH + (1 - f) * aM) * frac_on
                    new = self.Ainv @ (th + self.dt * q2)
                    sw[cross] = True
                    tsw[cross] = tt[j - 1] + f * self.dt
            th = new
            centre[j] = self.centre(th)
            if keep_inside:
                inside.append((t_new, th.copy(), sw.copy()))
        return tt, T_inf + centre, tsw, inside


# ----------------------------------------------------------------------------------------------- fitting
X0 = {"Hosono2017_2A": [[73, 0.19, 0.0, 44.5], [73, 0.2, 0.005, 44.0], [80, 0.15, 0.01, 43.0]],
      "Ono1987": [[65, 0.25, 0.0, 46.0], [65, 0.3, 0.01, 45.0], [70, 0.2, 0.005, 46.5]]}


def fit_version(version, ds, D, t, y, n_random=6):
    P, T_inf, T_init = D["P"], D["T_inf"], D["T_init"]
    if version == "W":
        def res(xv):
            return well_mixed(t, dict(zip(NAMES, xv)), T_inf, T_init, P.kappa)[0] - y
        return fit_multistart(res, NAMES, LO, HI, x0_list=X0[ds], n_random=16, seed=3, diff_step=1e-3), None
    ball = Ball(P)
    t_end = float(t.max())

    def res(xv):
        tt, c, _, _ = ball.run(dict(zip(NAMES, xv)), t_end, T_inf)
        model = np.interp(t, tt, c)
        return np.where(t < xv[0], T_inf, model) - y
    return fit_multistart(res, NAMES, LO, HI, x0_list=X0[ds], n_random=n_random, seed=5, diff_step=2e-3,
                          max_nfev=600), ball


def main():
    P0 = BallParams()
    rows, curves, inside_rows, prof_rows, ho_rows = [], [], [], [], []
    for ds, D in fb.datasets().items():
        d, t_end = fb.window(D["d"])
        t, y = d.t_s.values, d.T_C.values
        P, T_inf, T_init = D["P"], D["T_inf"], D["T_init"]
        tgrid = np.linspace(0, t_end, 500)
        for version in ["W", "L"]:
            fr, ball = fit_version(version, ds, D, t, y)
            x = fr["x"]
            info = {}
            if version == "W":
                yg, tsw = well_mixed(tgrid, x, T_inf, T_init, P.kappa)
                info["t_switch_centre_min"] = tsw / 60
                info["frac_switched_end"] = 1.0
                info["r_front_end_mm"] = 1e3 * P.b
            else:
                tt, c, tsw, inside = ball.run(x, t_end, T_inf, keep_inside=True)
                yg = np.interp(tgrid, tt, np.where(tt < x["t0"], T_inf, c))
                Vtot = ball.V.sum()
                for (ti, th, sw) in inside[::10]:
                    q = np.where(sw, x["aM"], x["aH"]) * (ti >= x["t0"])
                    inside_rows.append(dict(dataset=ds, t_s=ti, T_centre=T_inf + ball.centre(th),
                                            T_surface=T_inf + th[-1], frac_high=float(ball.V[~sw].sum() / Vtot) if ti >= x["t0"] else np.nan,
                                            r_front_mm=1e3 * float(ball.rc[sw].max()) if sw.any() else 0.0,
                                            P_mean_mW=1e3 * P.power_per_bee(float((q * ball.V).sum() / Vtot))))
                for tmin in [5, 10, 15, 20, 25, 30]:
                    k = int(round(tmin * 60 / ball.dt)) - 1
                    if k < len(inside):
                        ti, th, sw = inside[k]
                        for i in range(ball.n):
                            prof_rows.append(dict(dataset=ds, t_min=tmin, r_mm=1e3 * ball.rc[i], T_C=T_inf + th[i],
                                                  mode="high" if not sw[i] else "maintain"))
                info["t_switch_centre_min"] = float(np.nanmin(tsw)) / 60 if np.isfinite(tsw).any() else np.nan
                ti, th, sw = inside[-1]
                info["frac_switched_end"] = float(ball.V[sw].sum() / ball.V.sum())
                info["r_front_end_mm"] = 1e3 * float(ball.rc[sw].max()) if sw.any() else 0.0
                info["T_surface_15min"] = T_inf + inside[int(15 * 60 / ball.dt) - 1][1][-1]
                for nn, dtt, uni in [(40, 1.0, True), (100, 0.5, False), (800, 0.5, False)]:
                    bb = Ball(P, n=nn, dt=dtt, uniform=uni)
                    tt2, c2, _, _ = bb.run(x, t_end, T_inf)
                    m2 = np.where(t < x["t0"], T_inf, np.interp(t, tt2, c2))
                    info[f"rmse_grid{nn}{'u' if uni else ''}"] = float(np.sqrt(np.mean((m2 - y) ** 2)))
            # mean power per bee on the plateau (10-25 min) in the well-mixed version = aM after the switch
            rows.append(dict(dataset=ds, version=version, n=fr["n"], p=fr["p"], rmse=fr["rmse"], aic=fr["aic"],
                             at_bound=";".join(fr["at_bound"]), **{f"x_{k}": v for k, v in x.items()},
                             **{f"se_{k}": v for k, v in fr["se"].items()},
                             P_high_mW=1e3 * P.power_per_bee(x["aH"]), P_maintain_mW=1e3 * P.power_per_bee(x["aM"]),
                             ratio_high_maintain=x["aH"] / x["aM"] if x["aM"] > 0 else np.inf,
                             hold_needed_mW=1e3 * P.power_per_bee(P.kappa * (x["Ts"] - T_inf)), **info))
            curves.append(pd.DataFrame(dict(dataset=ds, version=version, t_s=tgrid, T_C=yg)))
            print(f"{ds:14s} {version} rmse={fr['rmse']:.3f} aic={fr['aic']:.1f} "
                  f"x={ {k: round(v, 5) for k, v in x.items()} } at_bound={fr['at_bound']} {info}", flush=True)
            # hold-out: fit on t <= 20 min, predict the rest
            m = t <= 20 * 60
            fr2, ball2 = fit_version(version, ds, D, t[m], y[m], n_random=4)
            x2 = fr2["x"]
            if version == "W":
                pred = well_mixed(t[~m], x2, T_inf, T_init, P.kappa)[0]
            else:
                tt, c, _, _ = ball2.run(x2, float(t.max()), T_inf)
                pred = np.interp(t[~m], tt, c)
            e = pred - y[~m]
            ho_rows.append(dict(dataset=ds, version=version, cut_min=20, n_test=int((~m).sum()),
                                rmse_train=fr2["rmse"], rmse_test=float(np.sqrt(np.mean(e ** 2))), bias_test=float(np.mean(e)),
                                **{f"x_{k}": v for k, v in x2.items()}))
            print(f"   hold-out 20 min: test rmse={ho_rows[-1]['rmse_test']:.3f} bias={ho_rows[-1]['bias_test']:+.3f}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "two_mode_fits.csv", index=False)
    kappa_free()
    pd.concat(curves).to_csv(OUT / "two_mode_curves.csv", index=False)
    pd.DataFrame(inside_rows).to_csv(OUT / "two_mode_inside.csv", index=False)
    pd.DataFrame(prof_rows).to_csv(OUT / "two_mode_profiles.csv", index=False)
    pd.DataFrame(ho_rows).to_csv(OUT / "two_mode_holdout.csv", index=False)


def kappa_free():
    """Sensitivity: version W with the loss rate kappa free (h not fixed at its estimate)."""
    names = NAMES + ["kappa"]
    rows = []
    for ds, D in fb.datasets().items():
        d, t_end = fb.window(D["d"])
        t, y = d.t_s.values, d.T_C.values
        P, T_inf, T_init = D["P"], D["T_inf"], D["T_init"]

        def res(xv):
            x = dict(zip(names, xv))
            return well_mixed(t, x, T_inf, T_init, x["kappa"])[0] - y
        fr = fit_multistart(res, names, LO + [1e-4], HI + [1e-2], x0_list=[x0 + [P.kappa] for x0 in X0[ds]],
                            n_random=24, seed=3, diff_step=1e-3)
        x = fr["x"]
        rows.append(dict(dataset=ds, rmse=fr["rmse"], at_bound=";".join(fr["at_bound"]),
                         **{f"x_{k}": v for k, v in x.items()}, kappa_physical=P.kappa,
                         h_implied=x["kappa"] * P.rhoc * P.b / 3, h_assumed=P.h, tau_min=1 / x["kappa"] / 60,
                         P_maintain_mW=1e3 * P.power_per_bee(x["aM"])))
        print(f"{ds:14s} W, kappa free: rmse={fr['rmse']:.3f} x={ {k: round(v, 5) for k, v in x.items()} } "
              f"at_bound={fr['at_bound']}", flush=True)
    pd.DataFrame(rows).to_csv(OUT / "two_mode_kappa_free.csv", index=False)


def check():
    """Implicit-Euler finite volumes vs the series for a uniform fixed source (no switching)."""
    P = BallParams(b=0.03)
    ball = Ball(P)
    x = dict(t0=0.0, aH=0.1, aM=0.1, Ts=99.0)
    tt, c, _, _ = ball.run(x, 1800.0, 0.0)
    ts = np.array([60.0, 300.0, 600.0, 1200.0, 1800.0])
    ser = sphere.theta_uniform_generation([0.0], ts, b=P.b, k=P.k, h=P.h, rhoc=P.rhoc, g=0.1 * P.rhoc, N=400)[0]
    fv = np.interp(ts, tt, c)
    out = pd.DataFrame(dict(t_s=ts, series=ser, fv=fv, diff=fv - ser))
    out.to_csv(OUT / "two_mode_check.csv", index=False)
    print(out.round(4).to_string())


if __name__ == "__main__":
    check()
    if "--check" not in sys.argv:
        main()
