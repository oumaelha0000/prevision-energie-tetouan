"""Chargement : Tétouan 2017 (UCI 849, CC BY 4.0), 10 min -> horaire."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV = ROOT / "data" / "tetouan_2017_10min.csv"
METEO = ["temp", "hum", "vent"]


def load_hourly(path=CSV):
    raw = pd.read_csv(path)
    idx = pd.to_datetime(raw.iloc[:, 0], format="%m/%d/%Y %H:%M")
    zones = raw.iloc[:, 6:9].sum(axis=1)
    df = pd.DataFrame({
        "load": zones.values / 1000,  # unités du fichier / 1000 (MW si source en kW)
        "temp": raw["Temperature"].values,
        "hum": raw["Humidity"].values,
        "vent": raw["Wind Speed"].values,
    }, index=idx)
    df = df.resample("h").mean()
    assert df.isna().sum().sum() == 0 and len(df) % 24 == 0
    return df


# Fêtes nationales fixes + fêtes religieuses 2017 (dates annoncées, connues à l'avance à ~1 jour près).
FERIES = pd.to_datetime(["2017-01-01", "2017-01-11", "2017-05-01", "2017-07-30", "2017-08-14", "2017-08-20",
                         "2017-08-21", "2017-11-06", "2017-11-18", "2017-06-26", "2017-06-27", "2017-09-01",
                         "2017-09-02", "2017-09-22", "2017-12-01", "2017-12-02"])
RAMADAN = (pd.Timestamp("2017-05-27"), pd.Timestamp("2017-06-25 23:00"))
USE_FERIES = False  # False : modèles v1 ; True : v2


def holiday_features(index):
    day = index.normalize()
    return np.stack([day.isin(FERIES), (day - pd.Timedelta(days=1)).isin(FERIES),
                     (index >= RAMADAN[0]) & (index <= RAMADAN[1])], 1).astype("float32")


def calendar(index):
    """Variables calendaires, connues à l'avance pour tout horizon."""
    h, d = index.hour.values, index.dayofweek.values
    cols = [np.sin(2*np.pi*h/24), np.cos(2*np.pi*h/24),
            np.sin(4*np.pi*h/24), np.cos(4*np.pi*h/24),
            np.sin(2*np.pi*d/7), np.cos(2*np.pi*d/7),
            (d == 5).astype(float), (d == 6).astype(float)]
    base = np.stack(cols, 1).astype("float32")
    return np.concatenate([base, holiday_features(index)], 1) if USE_FERIES else base


def folds(df, months=(9, 10, 11, 12)):
    """Walk-forward : un pli par mois ; train = tout ce qui précède."""
    for m in months:
        test = df.index[df.index.month == m]
        start = df.index.get_loc(test[0])
        yield m, start, start + len(test)
