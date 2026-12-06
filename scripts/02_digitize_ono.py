"""Automatic digitisation of Ono, Okada & Sasaki (1987) Fig. 2 (dotted curves).

Usage:  python scripts/02_digitize_ono.py path/to/ono1987.pdf
Needs poppler's `pdfimages`. The publisher's PDF is not distributed here.

Method: page 2 is a 300 dpi 1-bit scan. The plot area (crop x 260-1220, y 2000-2620 px) was
calibrated from its tick marks (T = 45, 40, 35, 30, 25 degC at rows 84, 187, 290, 392.5, 495;
t = 0, 15, 30, 45 min at columns 135, 341, 549, 756). Each dot is a connected component of
14-28 px; components inside the three text labels are removed. Dots are assigned to
'colony_centre' (34.0-35.3 degC row), 'air' (below 26 degC) and 'ball' (the rest); after
41.5 min, where ball and air run side by side near 25-26 degC, the upper dot of each
half-minute column is taken as ball and the lower as air.
"""
import sys, subprocess, tempfile
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]


def main(pdf):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-png", "-f", "2", "-l", "2", pdf, f"{tmp}/p"], check=True)
        page = max(Path(tmp).glob("p-*.png"), key=lambda f: Image.open(f).size[0] * Image.open(f).size[1])
        P = np.asarray(Image.open(page).convert("L"))
    crop = P[2000:2620, 260:1220] < 128
    yax = int(np.argmax(crop.sum(axis=0)))
    xrow = int(np.argmax(crop.sum(axis=1)))
    yfit = np.polyfit([84, 187, 290, 392.5, 495], [45, 40, 35, 30, 25], 1)
    xfit = np.polyfit([135, 341, 549, 756], [0, 15, 30, 45], 1)
    region = crop.copy()
    region[:, :yax + 4] = False
    region[xrow - 3:, :] = False
    lab, n = ndimage.label(region)
    dots = []
    for i, sl in enumerate(ndimage.find_objects(lab)):
        comp = lab[sl] == i + 1
        h, w, area = comp.shape[0], comp.shape[1], comp.sum()
        if 14 <= area <= 28 and 4 <= h <= 9 and 4 <= w <= 9:
            cy, cx = ndimage.center_of_mass(comp)
            dots.append((np.polyval(xfit, cx + sl[1].start), np.polyval(yfit, cy + sl[0].start)))
    D = pd.DataFrame(dots, columns=["t_min", "T_C"])
    for (t0, t1), (T0, T1) in [((7, 22), (41, 43.5)), ((7, 35), (31.5, 33.5)), ((7, 17), (22, 24))]:
        D = D[~((D.t_min > t0) & (D.t_min < t1) & (D.T_C > T0) & (D.T_C < T1))]
    D = D.sort_values("t_min").reset_index(drop=True)
    col = D[(D.T_C >= 34.0) & (D.T_C <= 35.3) & ~((D.t_min > 37.5) & (D.t_min < 39.5) & (D.T_C > 35.1))]
    amb = D[D.T_C < 26.0]
    ball = D[((D.T_C > 35.3) & (D.t_min < 40)) | ((D.T_C > 26.5) & (D.T_C < 34.0) & (D.t_min > 0) & (D.t_min < 42))]
    late = D[(D.t_min > 41.5) & (D.T_C < 27)]
    lb, la = [], []
    for _, g in late.groupby((late.t_min * 2).round() / 2):
        if len(g) >= 2:
            lb.append(g.loc[g.T_C.idxmax()]); la.append(g.loc[g.T_C.idxmin()])
    ball = pd.concat([ball[ball.t_min < 41.6], pd.DataFrame(lb)]).sort_values("t_min")
    amb = pd.concat([amb[amb.t_min < 41.5], pd.DataFrame(la)]).sort_values("t_min")
    O = pd.concat([ball.assign(series="ball"), amb.assign(series="air"), col.assign(series="colony_centre")])
    O = O.assign(source="Ono1987_Fig2", condition="bee_ball")[["source", "condition", "series", "t_min", "T_C"]].round(3)
    O.to_csv(ROOT / "data" / "digitized" / "ono1987_fig2.csv", index=False)
    print(O.groupby("series").size())


if __name__ == "__main__":
    main(sys.argv[1])
