"""v3 : HistGB à variables relatives + ensemble. python run_v3.py (après run_v2.py).

Correction décidée APRÈS avoir vu l'échec de HistGB en juillet : aucune période n'est plus vierge.
"""
import json
import numpy as np
import pandas as pd
from src import data as D, models as M
from src.evaluate import metrics, diebold_mariano
from run_v2 import MONTHS, R, conformal


def main():
    D.USE_FERIES = True
    df = D.load_hourly(); z = np.load(R/"v2_previsions.npz"); P = {k: z[k] for k in z.files}; Y = P.pop("Y")
    fl = list(D.folds(df, MONTHS)); org = np.concatenate([np.arange(a, b, 24) for _, a, b in fl]); month = df.index[org].month.values
    P["HistGB v3"] = np.concatenate([M.hgb_forecast(df, a, np.arange(a, b, 24), tabular=M.tabular_rel) for _, a, b in fl])
    P["Ensemble v3"] = (P["HistGB v3"] + P["LSTM v2"] + P["GRU v2"]) / 3
    y = df["load"].values; scale = np.abs(y[24:fl[0][1]] - y[:fl[0][1]-24]).mean()
    hol = df.index[org].normalize().isin(D.FERIES); out = []
    for nm, m in (("juin-août", month <= 8), ("sept-déc", month >= 9), ("7 mois", month > 0), ("jours fériés", hol)):
        out.append(pd.DataFrame({k: metrics(Y[m], p[m], scale) for k, p in P.items()}).T.assign(periode=nm))
    tab = pd.concat(out).round(3); tab.to_csv(R/"v3_metriques.csv")
    per = pd.DataFrame({k: [np.abs(Y-p)[month == m].mean() for m in MONTHS] for k, p in P.items()}, index=MONTHS).round(2); per.to_csv(R/"v3_mae_par_mois.csv")
    dm = {f"{a} vs {b}": diebold_mariano(Y-P[a], Y-P[b]) for a, b in (("HistGB v3", "HistGB v1"), ("Ensemble v3", "Naïf J-1"), ("Ensemble v3", "LSTM v1"), ("Ensemble v3", "GRU v2"), ("Ensemble v3", "Ensemble v1"))}
    r = Y - P["Ensemble v3"]; h = conformal(r, 28); c = np.abs(r[28:]) <= h
    js = {"dm_7_mois": dm, "couverture_90": float(c.mean()), "largeur": float(2*h.mean()), "couverture_par_mois": {str(m): round(float(c[month[28:] == m].mean()), 3) for m in MONTHS[1:]}}
    json.dump(js, open(R/"v3_resume.json", "w"), indent=1, ensure_ascii=False)
    print(tab.to_string(), "\n", per.T.to_string(), "\n", js)


if __name__ == "__main__":
    main()
