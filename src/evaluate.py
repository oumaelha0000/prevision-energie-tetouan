import numpy as np
from scipy import stats


def metrics(y, p, scale):
    e = y - p
    return {"MAE": float(np.abs(e).mean()), "RMSE": float(np.sqrt((e**2).mean())),
            "MAPE_%": float(100*np.abs(e/y).mean()), "MASE": float(np.abs(e).mean()/scale)}


def diebold_mariano(e1, e2, lag=7):
    """Test sur les MAE journalières ; variance HAC (Newey-West). stat<0 : modèle 1 meilleur."""
    d = np.abs(e1).mean(1) - np.abs(e2).mean(1)
    n, c = len(d), d - d.mean()
    v = c @ c / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k/(lag+1)) * (c[k:] @ c[:-k]) / n
    s = d.mean() / np.sqrt(v / n)
    return float(s), float(2 * stats.t.sf(abs(s), n - 1))
