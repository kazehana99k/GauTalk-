"""OpenFace 2.x csv（FeatureExtraction 默认输出）的读法。

帧合格 = success == 1 且 confidence >= 0.8；不合格帧的值线性插值（合格帧少于 2 个时置 0）。
眉与眨眼库用 pandas 读（read_blink），AU04–07 与读数用 numpy.loadtxt 读（read_au / read_ok）；两种读法各自沿用，不统一。"""
import numpy as np
from . import OK_CONFIDENCE

_HDR = {}


def interp_nan(x):
    """非有限值按相邻有限值线性插值；有限值少于 2 个时全部置 0"""
    x = np.asarray(x, np.float64).copy(); g = np.isfinite(x)
    if (~g).any(): x[~g] = np.interp(np.flatnonzero(~g), np.flatnonzero(g), x[g]) if g.sum() >= 2 else 0.0
    return x


def blink_onsets_c(a45c):
    """AU45_c（缺值先插值）> 0.5 的上升沿帧号"""
    x = np.asarray(a45c, np.float64).copy(); t = np.arange(len(x)); g = np.isfinite(x)
    if g.sum() >= 2: x[~g] = np.interp(t[~g], t[g], x[g])
    else: x[:] = 0
    b = (x > 0.5).astype(int); return np.flatnonzero(np.diff(b) == 1) + 1


def runlen_c(a45c, o):
    """从帧 o 起 AU45_c（缺值先插值）> 0.5 连续的帧数，至少 1"""
    x = np.asarray(a45c, np.float64).copy(); g = np.isfinite(x); t = np.arange(len(x))
    if g.sum() >= 2: x[~g] = np.interp(t[~g], t[g], x[g])
    else: x[:] = 0
    L = 0
    while o + L < len(x) and x[o + L] > 0.5: L += 1
    return max(L, 1)


def read_blink(csv, a, n):
    """第 a..a+n 行：AU45_r（不合格帧插值）、AU45_c（不合格帧为 nan，不插值）、合格帧比例"""
    import pandas as pd
    d = pd.read_csv(csv, skipinitialspace=True); d.columns = [c.strip() for c in d.columns]; d = d.iloc[a:a + n]
    ok = (d['success'].values == 1) & (d['confidence'].values >= OK_CONFIDENCE)
    x = d['AU45_r'].values.astype(np.float64).copy(); x[~ok] = np.nan; a45r = interp_nan(x) if np.isfinite(x).any() else np.zeros(len(x))
    c45 = d['AU45_c'].values.astype(np.float64).copy(); c45[~ok] = np.nan
    return a45r, c45, float(ok.mean())


def _cols(csv, names, a, n):
    if csv not in _HDR: _HDR[csv] = [h.strip() for h in open(csv).readline().split(',')]
    h = _HDR[csv]; idx = [h.index(c) for c in names]
    x = np.loadtxt(csv, delimiter=',', skiprows=1 + int(a), max_rows=None if n is None else int(n), usecols=idx, ndmin=2)
    if n is not None: assert len(x) == int(n), (str(csv), a, n, len(x))
    return x


def read_au(csv, aus, a=0, n=None):
    """第 a..a+n 行（n = None 读到文件尾）的 <AU>_r 各列，不合格帧插值 -> [n, len(aus)]、合格帧比例"""
    x = _cols(str(csv), ['confidence', 'success'] + [c + '_r' for c in aus], a, n)
    ok = (x[:, 1] == 1) & (x[:, 0] >= OK_CONFIDENCE); X = x[:, 2:].copy(); X[~ok] = np.nan
    return np.stack([interp_nan(X[:, j]) for j in range(X.shape[1])], 1), float(ok.mean())


def read_ok(csv, a=0, n=None):
    """只读 success / confidence 两列：每帧是否合格"""
    x = _cols(str(csv), ['confidence', 'success'], a, n); return (x[:, 1] == 1) & (x[:, 0] >= OK_CONFIDENCE)
