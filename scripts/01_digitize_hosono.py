"""Automatic digitisation of Hosono et al. (2017) Fig. 2 (panels A, B, C).

Usage:  python scripts/01_digitize_hosono.py path/to/hosono2017.pdf
Needs poppler's `pdfimages` on the PATH. The publisher's PDF is not distributed here.

Method: the figure is embedded as a 570 x 223 px raster on page 3. Axis lines and tick
marks were located from dark pixels; the calibration used here (pixel -> data) is:
  panel A: t = 0 at x = 47 px, 45 min at x = 247.5 px;  T = 50 degC at y = 18, 15 degC at y = 187
  panel B: t = 0 at x = 329,   20 min at x = 412;        T = 50 at y = 22, 15 at y = 188
  panel C: t = 0 at x = 499,   15 min at x = 566;        T = 50 at y = 23, 15 at y = 187.5
Curves were separated by colour in HSV space (orange = sensor on the side of the hornet thorax,
blue = inside the thorax, grey = ambient) and each column reduced to the median row of its pixels.
The phase bar of panel A (red / yellow / blue) gives this trial's phases.

Check against an independent manual digitisation of panel A (WebPlotDigitizer):
median |difference| 0.31 degC (ball) and 0.47 degC (thorax); the manual thorax series is shifted
by +0.30 min relative to the automatic one (after removing the shift the RMS difference is 0.30 degC).
"""
import sys, subprocess, tempfile, colorsys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]

PANELS = {
    "A": dict(x0=47, px_per_min=(247.5 - 47) / 45, y50=18, y15=187, cols=(45, 262), rows=(10, 168)),
    "B": dict(x0=329, px_per_min=(412 - 329) / 20, y50=22, y15=188, cols=(327, 420), rows=(10, 186)),
    "C": dict(x0=499, px_per_min=(566 - 499) / 15, y50=23, y15=187.5, cols=(497, 569), rows=(10, 180)),
}
CONDITION = {"A": "bee_ball", "B": "bee_ball_forced_breakup", "C": "glass_bottle_no_bees"}
SERIES = {"orange": "ball", "blue": "thorax", "gray": "air"}


def masks(img):
    arr = np.asarray(img.convert("RGB")).astype(float) / 255.0
    mx, mn = arr.max(axis=2), arr.min(axis=2)
    v = mx
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-9), 0)
    hue = np.vectorize(lambda r, g, b: colorsys.rgb_to_hsv(r, g, b)[0])(arr[..., 0], arr[..., 1], arr[..., 2])
    return {
        "orange": (hue > 0.02) & (hue < 0.12) & (s > 0.45) & (v > 0.6),
        "blue": (hue > 0.55) & (hue < 0.70) & (s > 0.35) & (v > 0.45) & (v < 0.97),
        "gray": (s < 0.10) & (v > 0.45) & (v < 0.85),
    }


def extract(mask, p):
    out = []
    for x in range(*p["cols"]):
        ys = np.where(mask[p["rows"][0]:p["rows"][1], x])[0]
        if len(ys) == 0:
            continue
        y = p["rows"][0] + np.median(ys)
        out.append(((x - p["x0"]) / p["px_per_min"], 50 - (y - p["y50"]) * (35 / (p["y15"] - p["y50"]))))
    return pd.DataFrame(out, columns=["t_min", "T_C"])


def main(pdf):
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["pdfimages", "-png", "-f", "3", "-l", "3", pdf, f"{tmp}/img"], check=True)
        img = Image.open(sorted(Path(tmp).glob("img-*.png"))[0])
        M = masks(img)
    rows = []
    for k, p in PANELS.items():
        for c, mask in M.items():
            if c == "gray" and k == "C":
                continue
            d = extract(mask, p)
            if c == "gray":
                d = d[(d.T_C > 18) & (d.T_C < 27)]          # drop grey text and arrowheads
            for _, r in d.iterrows():
                rows.append(dict(source=f"Hosono2017_Fig2{k}", condition=CONDITION[k], series=SERIES[c],
                                 t_min=round(r.t_min, 3), T_C=round(r.T_C, 3)))
    out = pd.DataFrame(rows).sort_values(["source", "series", "t_min"])
    out.to_csv(ROOT / "data" / "digitized" / "hosono2017_fig2.csv", index=False)
    print(out.groupby(["source", "series"]).size())


if __name__ == "__main__":
    main(sys.argv[1])
