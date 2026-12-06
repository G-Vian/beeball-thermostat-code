"""External heat-transfer coefficient of the ball: natural convection (Churchill 1983) plus
linearised radiation. Writes results/h_estimate.csv.

Nu = 2 + 0.589 Ra^(1/4) / [1 + (0.469/Pr)^(9/16)]^(4/9),   Ra = g beta dT D^3 / (nu a)
h_r = 4 eps sigma T_m^3  (T_m = mean of surface and ambient, kelvin)
Air properties are evaluated at the film temperature by linear interpolation of standard tables
(1 atm): T [K], k [W/m/K], nu [m^2/s], Pr [-].
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
AIR = np.array([  # T, k, nu, Pr
    [300.0, 0.0263, 15.89e-6, 0.707],
    [350.0, 0.0300, 20.92e-6, 0.700],
])


def air(T):
    return [np.interp(T, AIR[:, 0], AIR[:, i]) for i in (1, 2, 3)]


def h_conv(D, Ts, Tinf):
    Tf = 0.5 * (Ts + Tinf) + 273.15
    k, nu, Pr = air(Tf)
    a = nu / Pr
    beta = 1.0 / Tf
    Ra = 9.81 * beta * (Ts - Tinf) * D ** 3 / (nu * a)
    Nu = 2.0 + 0.589 * Ra ** 0.25 / (1.0 + (0.469 / Pr) ** (9.0 / 16.0)) ** (4.0 / 9.0)
    return Nu * k / D, Ra, Nu


rows = []
for D in [0.045, 0.06]:
    for Ts in [32.0, 38.0, 44.0]:
        Tinf = 22.0
        hc, Ra, Nu = h_conv(D, Ts, Tinf)
        Tm = 0.5 * (Ts + Tinf) + 273.15
        hr = 4 * 0.95 * 5.670e-8 * Tm ** 3
        rows.append(dict(D_cm=D * 100, Ts=Ts, Tinf=Tinf, Ra=Ra, Nu=Nu, h_conv=hc, h_rad=hr, h_total=hc + hr))
H = pd.DataFrame(rows)
(ROOT / "results").mkdir(exist_ok=True)
H.to_csv(ROOT / "results" / "h_estimate.csv", index=False)
if __name__ == "__main__":
    print(H.round(2).to_string())
