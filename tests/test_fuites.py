"""Aucune prévision ne doit dépendre de données postérieures à son origine."""
import numpy as np
import pandas as pd
import torch
from src import models as M, anomalies as A
from src.data import load_hourly, folds
from src.evaluate import diebold_mariano

df = load_hourly()
O = 4000 - 4000 % 24


def corrupted():
    d = df.copy()
    d.iloc[O:] = 1e3
    d.index = df.index
    return d


def test_plis_ordonnes():
    f = list(folds(df))
    assert all(f[i][2] == f[i+1][1] for i in range(3)) and f[-1][2] == len(df)


def test_naif_sans_futur():
    assert np.allclose(M.naive(df.load.values, [O], 24), M.naive(corrupted().load.values, [O], 24))


def test_tabulaire_sans_futur():
    assert np.allclose(M.tabular(df, [O]), M.tabular(corrupted(), [O]))


def test_fenetres_rnn_sans_futur():
    a, b = M.Windows(df, O).make([O]), M.Windows(corrupted(), O).make([O])
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_hgb_sans_futur():
    assert np.allclose(M.hgb_forecast(df, O, [O]), M.hgb_forecast(corrupted(), O, [O]))


def test_sarima_sans_futur():
    o = M.ORDERS[0]
    assert np.allclose(M.sarima_forecast(df, O, [O], o), M.sarima_forecast(corrupted(), O, [O], o))


def test_rnn_sans_futur(monkeypatch):
    orig = M.validate_rnn
    monkeypatch.setattr(M, "validate_rnn", lambda *a, **k: orig(*a, max_epochs=1, **k))
    a, b = (M.rnn_forecast(d, O, [O], "GRU", 8, 0) for d in (df, corrupted()))
    assert np.allclose(a, b, atol=1e-3)


def test_detecteur_trouve_un_pic():
    rng = np.random.default_rng(0)
    cal, res = rng.normal(size=(60, 24)), rng.normal(size=(10, 24))
    res[3, 5] = 30
    assert (A.scores(res, cal) > A.threshold(cal))[3, 5]


def test_dm_signe():
    rng = np.random.default_rng(0)
    assert diebold_mariano(rng.normal(size=(60, 24)), 3*rng.normal(size=(60, 24)))[0] < 0


def test_calibration_glissante_causale():
    rng = np.random.default_rng(1)
    r = rng.normal(size=(60, 24)); r2 = r.copy(); r2[45:] += 50
    assert np.array_equal(A.rolling_flags(r, r, 30)[1][:15], A.rolling_flags(r2, r2, 30)[1][:15])


def test_v2_sans_futur(monkeypatch):
    from src import data as D
    monkeypatch.setattr(D, "USE_FERIES", True)
    assert np.allclose(M.hgb_forecast(df, O, [O]), M.hgb_forecast(corrupted(), O, [O]))
    a, b = M.Windows(df, O).make([O]), M.Windows(corrupted(), O).make([O])
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])


def test_intervalle_causal():
    from run_v2 import conformal
    rng = np.random.default_rng(0)
    r = rng.normal(size=(60, 24)); r2 = r.copy(); r2[45:] += 50
    assert np.allclose(conformal(r, 30)[:15], conformal(r2, 30)[:15])


def test_v3_sans_futur():
    f = lambda d: M.hgb_forecast(d, O, [O], tabular=M.tabular_rel)
    assert np.allclose(f(df), f(corrupted()))
