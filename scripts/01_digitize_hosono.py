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
                d = d[(d.T_C > 18) & (d.T_C < 27)]
            for _, r in d.iterrows():
                rows.append(dict(source=f"Hosono2017_Fig2{k}", condition=CONDITION[k], series=SERIES[c],
                                 t_min=round(r.t_min, 3), T_C=round(r.T_C, 3)))
    out = pd.DataFrame(rows).sort_values(["source", "series", "t_min"])
    out.to_csv(ROOT / "data" / "digitized" / "hosono2017_fig2.csv", index=False)
    print(out.groupby(["source", "series"]).size())


if __name__ == "__main__":
    main(sys.argv[1])
