"""v2 : jours fériés + Ramadan, ensemble, intervalles conformes.  python run_v2.py

Sept.-déc. a déjà servi à diagnostiquer les erreurs de v1 (donc optimiste pour v2).
Juin-août n'avait jamais été évalué avant ce script : c'est la période de confirmation.
"""
import json, os, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import torch
from src import data as D, models as M
from src.evaluate import metrics, diebold_mariano

R = D.ROOT / "results"
MONTHS = (6, 7, 8, 9, 10, 11, 12)
HID = {"LSTM": 64, "GRU": 32}  # valeurs retenues par run.py


def job(a):
    torch.set_num_threads(2)
    v2, name, s, seed, e = a
    D.USE_FERIES = v2
    df, org = D.load_hourly(), np.arange(s, e, 24)
    if name == "HistGB":
        return M.hgb_forecast(df, s, org, seed)
    return M.rnn_forecast(df, s, org, name, HID[name], seed)


def conformal(res, first, window=28, level=.9):
    """Demi-largeur du jour d : quantile (n+1 corrigé) des |résidus| des `window` jours précédents, par heure (+-1 h)."""
    out, a = [], np.abs(res)
    for d in range(first, len(a)):
        c = np.concatenate([np.roll(a[d-window:d], k, 1) for k in (-1, 0, 1)])
        out.append(np.quantile(c, min(1, level * (1 + 1/window)), axis=0))
    return np.array(out)


def main():
    t0 = time.time(); df = D.load_hourly(); y = df["load"].values
    fl = list(D.folds(df, MONTHS))
    keys = [(v2, n, m, sd) for v2 in (False, True) for m, _, _ in fl
            for n, sds in (("HistGB", (0,)), ("LSTM", (0, 1, 2)), ("GRU", (0, 1, 2))) for sd in sds]
    se = {m: (a, b) for m, a, b in fl}
    with ProcessPoolExecutor(6) as ex:
        res = dict(zip(keys, ex.map(job, [(v, n, se[m][0], sd, se[m][1]) for v, n, m, sd in keys])))
    org = np.concatenate([np.arange(a, b, 24) for _, a, b in fl])
    Y = np.stack([y[o:o+24] for o in org]); month = df.index[org].month.values
    P = {"Naïf J-1": M.naive(y, org, 24)}
    for v2 in (False, True):
        t = "v2" if v2 else "v1"
        for n in ("HistGB", "LSTM", "GRU"):
            P[f"{n} {t}"] = np.concatenate([np.mean([res[v2, n, m, s] for s in ((0,) if n == "HistGB" else (0, 1, 2))], 0) for m, _, _ in fl])
        P[f"Ensemble {t}"] = np.mean([P[f"{n} {t}"] for n in ("HistGB", "LSTM", "GRU")], 0)
    scale = np.abs(y[24:fl[0][1]] - y[:fl[0][1]-24]).mean()
    conf, dev = month <= 8, month >= 9
    hol = df.index[org].normalize().isin(D.FERIES)
    tabs, dms = [], {}
    for nm, m in (("confirmation_juin_aout", conf), ("sept_dec_deja_vu", dev), ("feries_seuls_7_mois", hol), ("hors_feries_7_mois", ~hol)):
        tabs.append(pd.DataFrame({k: metrics(Y[m], p[m], scale) for k, p in P.items()}).T.assign(periode=nm))
        if not nm.startswith(("feries", "hors")):
            for a, b in (("HistGB v2", "HistGB v1"), ("LSTM v2", "LSTM v1"), ("GRU v2", "GRU v1"), ("Ensemble v2", "Ensemble v1"), ("Ensemble v2", "Naïf J-1"), ("Ensemble v1", "LSTM v1")):
                dms[f"{nm}: {a} vs {b}"] = diebold_mariano(Y[m]-P[a][m], Y[m]-P[b][m])
    tab = pd.concat(tabs).round(3); tab.to_csv(R/"v2_metriques.csv")
    per = pd.DataFrame({k: [np.abs(Y-p)[month == m].mean() for m in MONTHS] for k, p in P.items()}, index=MONTHS).round(2); per.to_csv(R/"v2_mae_par_mois.csv")
    iv = {}
    for k in ("Naïf J-1", "Ensemble v1", "Ensemble v2"):
        r = Y - P[k]; h = conformal(r, 28); in_ = np.abs(r[28:]) <= h
        iv[k] = {"couverture_90": float(in_.mean()), "largeur_moyenne": float(2*h.mean()), **{f"couv_mois_{m}": round(float(in_[month[28:] == m].mean()), 3) for m in MONTHS[1:]}}
    np.savez_compressed(R/"v2_previsions.npz", Y=Y, **P)
    json.dump({"diebold_mariano": dms, "intervalles": iv, "n_feries": int(hol.sum()), "duree_s": round(time.time()-t0)}, open(R/"v2_resume.json", "w"), indent=1, ensure_ascii=False)
    print(tab.to_string(), "\n", per.to_string()); print(open(R/"v2_resume.json").read())


if __name__ == "__main__":
    main()
