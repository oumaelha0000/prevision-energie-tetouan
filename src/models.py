"""Toutes les fonctions prédisent 24 h à partir de minuit avec les données < minuit."""
import warnings
import numpy as np
import torch
from torch import nn
from sklearn.ensemble import HistGradientBoostingRegressor
from statsmodels.tsa.statespace.sarimax import SARIMAX
from . import data as D
from .data import METEO, calendar

H, W = 24, 168


# ---------- baselines ----------
def naive(y, origins, lag):
    """Persistance saisonnière ; lag >= 24 donc jamais de valeur future."""
    return np.stack([y[o - lag:o - lag + H] for o in origins])


# ---------- gradient boosting ----------
def tabular(df, origins):
    y = df.load.values
    cal = calendar(df.index)
    hol = D.holiday_features(df.index)[:, 0] if D.USE_FERIES else None
    rows = []
    for o in origins:
        for h in range(H):
            t = o + h
            rows.append([y[t-24], y[t-48], y[t-168], y[o-1], y[o-24:o].mean(),
                         y[o-168:o].mean(), df.temp.values[t-24],
                         df.temp.values[o-24:o].mean(), h, *cal[t],
                         *([hol[t-24], hol[t-168]] if hol is not None else [])])
    return np.array(rows)


def tabular_rel(df, origins):
    """v3 : niveaux exprimés en écart à J-1 ; un arbre n'extrapole pas à un niveau jamais vu."""
    X = tabular(df, origins).copy()
    X[:, 1:6] -= X[:, [0]]       # J-2, S-1, dernière heure, moyennes 24 h / 168 h
    X[:, 6] -= X[:, 7]           # température : écart à la moyenne des 24 h
    return np.delete(X, [0, 7], axis=1)


def hgb_forecast(df, start, origins, seed=0, tabular=tabular):
    y = df.load.values
    tr = np.arange(W, start - H + 1, 3)
    Xtr = tabular(df, tr)
    ytr = np.concatenate([y[o:o+H] - y[o-24:o-24+H] for o in tr])
    m = HistGradientBoostingRegressor(max_iter=250, learning_rate=0.05,
                                      min_samples_leaf=40, random_state=seed)
    m.fit(Xtr, ytr)
    return naive(y, origins, 24) + m.predict(tabular(df, origins)).reshape(-1, H)


# ---------- SARIMA ----------
ORDERS = [((1, 0, 1), (0, 1, 1, 24)), ((2, 0, 0), (0, 1, 1, 24)),
          ((2, 0, 1), (0, 1, 1, 24)), ((1, 0, 1), (1, 1, 1, 24))]
SARIMA_DAYS = 56


def _exog(df, a, b, temp):
    t = np.arange(a, b)
    cols = [f(2*np.pi*k*t/168) for k in (1, 2, 3) for f in (np.sin, np.cos)]
    if temp:
        cols.append(df.temp.values[a:b])
    return np.stack(cols, 1)


def _fit(df, start, order, temp):
    a = start - 24 * SARIMA_DAYS
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return SARIMAX(df.load.values[a:start], exog=_exog(df, a, start, temp),
                       order=order[0], seasonal_order=order[1]).fit(disp=False, maxiter=60)


def select_order(df, start):
    """AIC sur la seule fenêtre précédant le premier mois de test."""
    aics = {o: _fit(df, start, o, False).aic for o in ORDERS}
    return min(aics, key=aics.get), {str(k): float(v) for k, v in aics.items()}


def sarima_forecast(df, start, origins, order, temp=False):
    """temp=True utilise la température FUTURE observée : oracle, borne optimiste."""
    res = _fit(df, start, order, temp)
    out, y = [], df.load.values
    for o in origins:
        ex = _exog(df, o, o + H, temp)
        out.append(res.forecast(H, exog=ex))
        res = res.extend(y[o:o+H], exog=ex)  # met à jour l'état, pas les coefficients
    return np.stack(out)


# ---------- LSTM / GRU ----------
class RNN(nn.Module):
    """Encodeur récurrent + tête partagée par horizon ; prédit l'écart à J-1."""

    def __init__(self, kind, n_in, n_fut, hidden):
        super().__init__()
        self.enc = getattr(nn, kind)(n_in, hidden, batch_first=True)
        self.head = nn.Sequential(nn.Linear(hidden + n_fut, 64), nn.ReLU(), nn.Linear(64, 1))

    def forward(self, past, fut):
        out, _ = self.enc(past)
        h = out[:, -1:, :].expand(-1, fut.shape[1], -1)
        return self.head(torch.cat([h, fut], -1)).squeeze(-1)


class Windows:
    """Normalisation apprise uniquement sur les données < fit_end."""

    def __init__(self, df, fit_end):
        raw = np.ascontiguousarray(df[["load"] + METEO].values, dtype="float64")  # float64 : somme stable
        mu, sd = raw[:fit_end].mean(0), raw[:fit_end].std(0)
        self.sd = sd[0]
        z = ((raw - mu) / sd).astype("float32")
        self.cal = calendar(df.index)
        self.z, self.past = z, np.concatenate([z, self.cal], 1)

    def make(self, origins):
        z = self.z[:, 0]
        past = np.stack([self.past[o-W:o] for o in origins])
        hh = np.tile(np.arange(H, dtype="float32")[:, None] / H, (1, 1))
        fut = np.stack([np.concatenate([self.cal[o:o+H], z[o-24:o-24+H, None],
                        z[o-168:o-168+H, None], hh], 1) for o in origins])
        tgt = np.stack([z[o:o+H] - z[o-24:o-24+H] for o in origins])
        return [torch.from_numpy(a.astype("float32")) for a in (past, fut, tgt)]


def _train(kind, hidden, data, epochs, seed, val=None, patience=6):
    torch.manual_seed(seed)
    past, fut, tgt = data
    net = RNN(kind, past.shape[2], fut.shape[2], hidden)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    best, best_ep, curve = 1e9, 1, []
    for ep in range(1, epochs + 1):
        net.train()
        for b in torch.randperm(len(past)).split(64):
            opt.zero_grad()
            loss = (net(past[b], fut[b]) - tgt[b]).abs().mean()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
        if val is not None:
            net.eval()
            with torch.no_grad():
                v = (net(val[0], val[1]) - val[2]).abs().mean().item()
            curve.append(v)
            if v < best:
                best, best_ep = v, ep
            elif ep - best_ep >= patience:
                break
    return net, best, best_ep


def validate_rnn(df, start, kind, hidden, seed, val_days=21, max_epochs=40):
    """Early stopping sur les 21 derniers jours avant le test. Renvoie (MAE val, époque)."""
    vs = start - 24 * val_days
    w = Windows(df, vs)
    tr = w.make(np.arange(W, vs - H + 1, 3))
    va = w.make(np.arange(vs, start, 24))
    _, best, ep = _train(kind, hidden, tr, max_epochs, seed, va)
    return best * w.sd, ep


def rnn_forecast(df, start, origins, kind, hidden, seed):
    _, ep = validate_rnn(df, start, kind, hidden, seed)
    w = Windows(df, start)                       # réentraînement sur tout le passé
    net, _, _ = _train(kind, hidden, w.make(np.arange(W, start - H + 1, 3)), ep, seed)
    net.eval()
    past, fut, _ = w.make(origins)
    with torch.no_grad():
        delta = net(past, fut).numpy() * w.sd
    return naive(df.load.values, origins, 24) + delta
