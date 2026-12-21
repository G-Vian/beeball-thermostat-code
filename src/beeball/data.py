from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"


def hosono(panel: str, series: str) -> pd.DataFrame:
    d = pd.read_csv(DATA / "digitized" / "hosono2017_fig2.csv")
    d = d[(d.source == f"Hosono2017_Fig2{panel}") & (d.series == series)][["t_min", "T_C"]]
    d = d.sort_values("t_min").reset_index(drop=True)
    d["t_s"] = d.t_min * 60.0
    return d


def ono(series: str = "ball") -> pd.DataFrame:
    d = pd.read_csv(DATA / "digitized" / "ono1987_fig2.csv")
    d = d[d.series == series][["t_min", "T_C"]].sort_values("t_min").reset_index(drop=True)
    d["t_s"] = d.t_min * 60.0
    return d


def plateaus() -> pd.DataFrame:
    return pd.read_csv(DATA / "literature" / "plateau_temperatures.csv")
