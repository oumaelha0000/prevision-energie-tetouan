"""Détection par résidus, évaluée avec des anomalies SYNTHÉTIQUES (pas de labels réels)."""
import numpy as np


def robust_scale(res_cal):
    """Médiane et MAD par heure, sur la période de calibration (jours x 24)."""
    med = np.median(res_cal, 0)
    mad = 1.4826 * np.median(np.abs(res_cal - med), 0)
    return med, np.maximum(mad, 1e-6)


def scores(res, cal):
    med, mad = robust_scale(cal)
    return np.abs(res - med) / mad


def threshold(cal, far=0.005):
    """Seuil = quantile donnant `far` de fausses alertes sur la calibration."""
    return float(np.quantile(scores(cal, cal), 1 - far))


def inject(y, rng, n=40):
    """Pics / creux (10-25 %, 1-3 h) et capteur figé (6 h). Renvoie y modifié + labels d'événement."""
    f, lab = y.ravel().copy(), np.zeros(y.size, int)
    k = 0
    while k < n:
        typ = k % 3
        L = 6 if typ == 2 else rng.integers(1, 4)
        s = rng.integers(1, f.size - L)
        if lab[max(0, s-3):s+L+3].any():
            continue
        if typ == 2:
            f[s:s+L] = f[s-1]
        else:
            f[s:s+L] *= 1 + (1 if typ == 0 else -1) * rng.uniform(.10, .25)
        k += 1
        lab[s:s+L] = k
    return f.reshape(y.shape), lab.reshape(y.shape)


def detection_metrics(flag, lab):
    tp = (flag & (lab > 0)).sum()
    ev = [flag[lab == k].any() for k in range(1, lab.max() + 1)]
    typ = [np.mean(ev[t::3]) for t in range(3)]
    return {"precision_horaire": float(tp / max(flag.sum(), 1)), "rappel_evenement": float(np.mean(ev)),
            "rappel_pic": float(typ[0]), "rappel_creux": float(typ[1]), "rappel_fige": float(typ[2]),
            "fausses_alertes_par_jour": float((flag & (lab == 0)).sum() / len(flag))}


def rolling_flags(res, res_clean, first, window=28, far=0.005):
    """Calibration glissante : le jour d est jugé avec les `window` jours précédents seulement.

    `res` peut contenir des anomalies injectées ; l'historique de calibration `res_clean` est
    supposé nettoyé (hypothèse optimiste). Renvoie (alertes, scores) pour les jours >= first.
    """
    sc, th = [], []
    for d in range(first, len(res)):
        cal = res_clean[d - window:d]
        sc.append(scores(res[d], cal)); th.append(threshold(cal, far))
    sc = np.array(sc)
    return sc > np.array(th)[:, None], sc
