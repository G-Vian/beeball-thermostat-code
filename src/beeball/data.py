"""Loaders for the digitised data sets (see data/README.md for provenance)."""
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def hosono(panel: str, series: str) -> pd.DataFrame:
    """Hosono et al. 2017, Fig. 2 panel 'A' (ball), 'B' (forced break-up) or 'C' (bottle).

    series: 'ball' (sensor on the side of the hornet thorax / bottle air in C),
            'thorax' (sensor inside the hornet thorax) or 'air' (ambient).
    Returns columns t_min, T_C, t_s sorted by time.
    """
    d = pd.read_csv(DATA / "digitized" / "hosono2017_fig2.csv")
    d = d[(d.source == f"Hosono2017_Fig2{panel}") & (d.series == series)][["t_min", "T_C"]]
    d = d.sort_values("t_min").reset_index(drop=True)
    d["t_s"] = d.t_min * 60.0
    return d


def ono(series: str = "ball") -> pd.DataFrame:
    """Ono et al. 1987, Fig. 2: 'ball', 'air' or 'colony_centre'."""
    d = pd.read_csv(DATA / "digitized" / "ono1987_fig2.csv")
    d = d[d.series == series][["t_min", "T_C"]].sort_values("t_min").reset_index(drop=True)
    d["t_s"] = d.t_min * 60.0
    return d


def plateaus() -> pd.DataFrame:
    return pd.read_csv(DATA / "literature" / "plateau_temperatures.csv")
