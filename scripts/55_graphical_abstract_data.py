"""Small data files for the temperature panel of the graphical abstract (tex/graphical_abstract/ga_*.csv).

ga_ball_data.csv    Hosono et al. 2017 Fig. 2A, ball sensor, first 36 min
ga_thermostat.csv   saturated thermostat with drifting set point (M2), fitted window only
ga_furnace.csv      the model-free initial heating rate kept constant (no regulation), up to 64 degC
"""
import json
import pathlib
import sys

import numpy as np
import pandas as pd

R = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from beeball import lumped  # noqa: E402
from beeball.params import BallParams  # noqa: E402

out = R / "tex" / "graphical_abstract"
out.mkdir(parents=True, exist_ok=True)
ds = "Hosono2017_2A"

obs = pd.read_csv(R / "data/digitized/hosono2017_fig2.csv")
ball = obs[(obs.source == "Hosono2017_Fig2A") & (obs.series == "ball")].sort_values("t_min")
air = obs[(obs.source == "Hosono2017_Fig2A") & (obs.series == "air")].T_C.mean()
fits = pd.read_csv(R / "results/ball_fits.csv")
tend = fits[fits.dataset == ds].t_end_min.iloc[0]
ball[ball.t_min <= 36][["t_min", "T_C"]].round(3).to_csv(out / "ga_ball_data.csv", index=False)

c = pd.read_csv(R / "results/ball_fit_curves.csv")
cc = c[(c.dataset == ds) & (c.model == "M2_saturated_drift") & (c.t_s <= tend * 60)].copy()
cc["t_min"] = cc.t_s / 60
cc[["t_min", "T_C"]].round(3).to_csv(out / "ga_thermostat.csv", index=False)

num = json.load(open(R / "results/thermostat_numbers.json"))
rec = [r for r in num["counterfactual"] if r["dataset"] == ds][0]
kap = BallParams(b=rec["b_m"]).kappa
t0 = fits[(fits.dataset == ds) & (fits.model == "M2_saturated_drift")].x_t0.iloc[0]
tt = np.linspace(t0, 60 * 14, 400)
Tu = lumped.fixed_power(tt, t0=t0, a=rec["a_min_K_per_s"], kappa=kap, T_inf=air, T_init=air)
fu = pd.DataFrame({"t_min": tt / 60, "T_C": Tu})
fu[fu.T_C <= 64].round(3).to_csv(out / "ga_furnace.csv", index=False)
print("graphical abstract data written to", out.relative_to(R))
