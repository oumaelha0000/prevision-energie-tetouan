"""Pipeline complet : python run.py  (écrit results/ et figures/)"""
import json, os, time
os.environ.setdefault("OMP_NUM_THREADS", "2")
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from src import models as M, anomalies as A
from src.data import ROOT, load_hourly, folds
from src.evaluate import metrics, diebold_mariano

SEEDS = (0, 1, 2)
COL = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894", "ink": "#191919", "grey": "#9c9c9c"}
R, F = ROOT / "results", ROOT / "figures"


def job(args):
    torch.set_num_threads(2)
    kind, a, b, kw = args
    df = load_hourly()
    org = np.arange(a, b, 24)
    if kind == "val":
        return M.validate_rnn(df, a, *kw)[0]
    if kind == "sarima":
        return M.sarima_forecast(df, a, org, *kw)
    if kind == "hgb":
        return M.hgb_forecast(df, a, org)
    return M.rnn_forecast(df, a, org, kind, *kw)


def main():
    t0 = time.time()
    df = load_hourly()
    y = df.load.values
    fl = list(folds(df))
    first = fl[0][1]
    order, aics = M.select_order(df, first)
    print("ordre SARIMA", order, aics, flush=True)
    with ProcessPoolExecutor(6) as ex:
        grid = [(k, h) for k in ("LSTM", "GRU") for h in (32, 64)]
        val = list(ex.map(job, [("val", first, first, (k, h, 0)) for k, h in grid]))
        hid = {k: min((v, h) for (kk, h), v in zip(grid, val) if kk == k)[1] for k in ("LSTM", "GRU")}
        print("validation", dict(zip(map(str, grid), val)), hid, flush=True)
        tasks, keys = [], []
        for m, a, b in fl:
            tasks += [("sarima", a, b, (order, False)), ("sarima", a, b, (order, True)), ("hgb", a, b, ())]
            keys += [("SARIMA", m, 0), ("SARIMAX + T° future (oracle)", m, 0), ("HistGB", m, 0)]
            for k in ("LSTM", "GRU"):
                for s in SEEDS:
                    tasks.append((k, a, b, (hid[k], s))); keys.append((k, m, s))
        outs = dict(zip(keys, ex.map(job, tasks)))
    org = np.concatenate([np.arange(a, b, 24) for _, a, b in fl])
    Y = np.stack([y[o:o+24] for o in org])
    preds = {"Naïf J-1": M.naive(y, org, 24), "Naïf S-1": M.naive(y, org, 168)}
    for n in ("SARIMA", "SARIMAX + T° future (oracle)", "HistGB", "LSTM", "GRU"):
        ss = SEEDS if n in ("LSTM", "GRU") else (0,)
        preds[n] = np.concatenate([np.mean([outs[n, m, s] for s in ss], 0) for m, _, _ in fl])
    scale = np.abs(y[24:first] - y[:first-24]).mean()
    tab = pd.DataFrame({n: metrics(Y, p, scale) for n, p in preds.items()}).T
    seed = {n: [metrics(Y, np.concatenate([outs[n, m, s] for m, _, _ in fl]), scale)["MAE"] for s in SEEDS]
            for n in ("LSTM", "GRU")}
    month = np.concatenate([[m] * ((b-a)//24) for m, a, b in fl])
    per = pd.DataFrame({n: [np.abs(Y-p)[month == m].mean() for m, _, _ in fl] for n, p in preds.items()},
                       index=[m for m, _, _ in fl])
    real = ["SARIMA", "HistGB", "LSTM", "GRU"]
    dm = {f"{a} vs {b}": diebold_mariano(Y-preds[a], Y-preds[b])
          for a, b in [(n, "Naïf J-1") for n in real] + [("LSTM", "SARIMA"), ("GRU", "SARIMA"), ("GRU", "LSTM"),
                                                          ("HistGB", "SARIMA"), ("HistGB", "LSTM")]}
    # --- anomalies : modèle et seuil choisis sur septembre, évaluation oct.-déc.
    cal, ev = month == 9, month != 9
    det = min(real, key=lambda n: np.abs(Y-preds[n])[cal].mean())
    detectors = {"Charge brute (profil horaire)": np.zeros_like(Y), "Résidu naïf J-1": preds["Naïf J-1"],
                 f"Résidu {det}": preds[det]}
    rows = {}
    for n, p in detectors.items():
        rc = Y[cal] - p[cal]
        th = A.threshold(rc)
        reps = []
        for s in range(20):
            yi, lab = A.inject(Y[ev], np.random.default_rng(s))
            reps.append(A.detection_metrics(A.scores(yi - p[ev], rc) > th, lab))
        rows[n] = pd.DataFrame(reps).mean()
        reps, k = [], int(cal.sum())
        for s in range(20):
            yi, lab = A.inject(Y[ev], np.random.default_rng(s))
            full = np.concatenate([Y[cal], yi]) - p
            reps.append(A.detection_metrics(A.rolling_flags(full, Y - p, k)[0], lab))
        rows[n + " (calib. glissante 28 j)"] = pd.DataFrame(reps).mean()
    anom = pd.DataFrame(rows).T
    full = Y - preds[det]
    flag, sc = A.rolling_flags(full, full, int(cal.sum()))
    th = A.threshold(full[cal])
    stamps = np.concatenate([df.index[o:o+24] for o in org[ev]])
    alerts = pd.DataFrame({"heure": stamps, "reel": Y[ev].ravel(), "prevu": preds[det][ev].ravel(),
                           "score": sc.ravel()})
    alerts = alerts[flag.ravel()].sort_values("score", ascending=False)
    alerts.round(2).to_csv(R / "alertes_reelles.csv", index=False)
    days = alerts.groupby(pd.to_datetime(alerts.heure).dt.date).size().sort_values(ascending=False)
    tab.round(3).to_csv(R / "metriques.csv"); per.round(3).to_csv(R / "mae_par_mois.csv"); anom.round(3).to_csv(R / "anomalies.csv")
    np.savez_compressed(R / "previsions.npz", Y=Y, **{n: p for n, p in preds.items()})
    json.dump({"ordre_sarima": str(order), "aic": aics, "hidden": hid, "validation_mae": dict(zip(map(str, grid), val)),
               "mae_par_graine": seed, "diebold_mariano": dm, "detecteur": det, "seuil_fixe_septembre": th,
               "alertes_reelles": len(alerts), "jours_plus_alertes": {str(k): int(v) for k, v in days.head(8).items()},
               "duree_s": round(time.time()-t0)}, open(R / "resume.json", "w"), indent=1, ensure_ascii=False)
    print(tab.round(3).to_string(), "\n", per.round(2).to_string(), "\n", anom.round(3).to_string())
    print(open(R / "resume.json").read())
    figures(Y, preds, tab, det, alerts, stamps, ev)


def figures(Y, preds, tab, det, alerts, stamps, ev):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.grid": True, "grid.color": "#e6e6e6", "axes.axisbelow": True})
    t = tab.sort_values("MAE", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.barh(t.index, t.MAE, height=.55, color=COL["blue"]); ax.grid(axis="y", visible=False)
    for i, v in enumerate(t.MAE):
        ax.text(v, i, f" {v:.2f}", va="center")
    ax.set_title("MAE à 24 h, sept.–déc. 2017 (walk-forward mensuel)", loc="left")
    fig.tight_layout(); fig.savefig(F / "mae_modeles.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(9, 3.6))
    for n, c in (("SARIMA", COL["orange"]), (det if det != "SARIMA" else "GRU", COL["aqua"])):
        ax.plot(np.abs(Y-preds[n]).mean(0), lw=2, color=c, label=n)
    ax.plot(np.abs(Y-preds["Naïf J-1"]).mean(0), lw=2, color=COL["grey"], ls="--", label="Naïf J-1")
    ax.set_title("MAE selon l'heure prévue", loc="left"); ax.set_xlabel("heure"); ax.legend(frameon=False)
    ax.set_ylim(0); fig.tight_layout(); fig.savefig(F / "mae_par_heure.png", dpi=140); plt.close(fig)

    fig, ax = plt.subplots(figsize=(11, 3.8))
    s = pd.DatetimeIndex(stamps)
    ax.plot(s, Y[ev].ravel(), lw=.9, color=COL["blue"], label="Observé")
    ax.scatter(pd.to_datetime(alerts.heure), alerts.reel, s=22, color=COL["orange"], zorder=3, label="Alerte")
    ax.set_title(f"Alertes réelles (résidus {det}), oct.–déc.", loc="left"); ax.legend(frameon=False, ncol=2)
    fig.tight_layout(); fig.savefig(F / "alertes.png", dpi=140); plt.close(fig)


if __name__ == "__main__":
    main()
