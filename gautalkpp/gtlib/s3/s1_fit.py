#!/usr/bin/env python3
"""S1: shared slow state (reduced-rank ridge over lagged audio inputs) -> head baseline.

  python s1_fit.py select     grid on the reference-speaker units, train (idx%10<8) -> val (==8); writes csv/s1_grid.json, csv/s1_model.npz
  python s1_fit.py dev        frozen model on the reference-speaker units, dev (==9) + nulls; cross-person (macron / Cathy / Jeff)
Lags are on a 2-frame grid, so L_ahead 0.24 / 0.5 / 1.0 s become 6 / 12 / 24 frames.
"""
from gtlib import paths as _gtpaths
import sys, json, pickle, hashlib
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt

J = Path(_gtpaths.src('J')); FS = 25
INPUTS = ['vad', 'env', 'onset']; SETS = {'V': ['vad'], 'VE': ['vad', 'env'], 'VEO': ['vad', 'env', 'onset']}
AHEAD = {0: 0, 0.24: 6, 0.5: 12, 1.0: 24}; LAMS = [0.1, 1, 10, 100]; RANKS = [1, 2, 3, 4, 6]
LAGS = np.arange(-50, 25, 2)                       # u(t+k); k<0 past, k>0 lookahead (max grid)
DIMS = ['pitch', 'yaw', 'roll', 'tx', 'ty', 'tz']
SOS = butter(2, [0.05, 1.0], 'band', fs=FS, output='sos')
bp = lambda x: sosfiltfilt(SOS, x, axis=0)
idx = lambda u: int(u.split('_')[1])


def unit_scale(S):
    """per-video scale of env (z-score per video; bandpass removes the mean)"""
    sc = {}
    for u in {s['unit'] for s in S}:
        e = np.concatenate([s['env'] for s in S if s['unit'] == u]); sc[u] = e.std() + 1e-9
    return sc


def shift(x, k):
    y = np.zeros_like(x)
    if k >= 0: y[:len(x) - k] = x[k:]
    else: y[-k:] = x[:k]
    return y


def design(s, sc, inputs=INPUTS, aud=None):
    a = aud if aud is not None else s
    cols = []
    for nm in inputs:
        u = a[nm] / sc if nm == 'env' else a[nm]
        u = bp(u - u.mean())
        cols += [shift(u, int(k)) for k in LAGS]
    return np.stack(cols, 1)


def target(s):
    return bp(np.concatenate([s['rot'], s['tr']], 1).astype(float))


def colsel(inputs, ahead):
    m = LAGS <= ahead; return np.concatenate([m if nm in inputs else np.zeros_like(m) for nm in INPUTS])


def grams(S, sc):
    """per-unit Gram blocks over the full 3-input design"""
    G = {}
    for s in S:
        X = design(s, sc[s['unit']]); Y = target(s)
        g = G.setdefault(s['unit'], [0, 0, 0, 0])
        g[0] = g[0] + X.T @ X; g[1] = g[1] + X.T @ Y; g[2] = g[2] + (Y ** 2).sum(0); g[3] += len(Y)
    return G


def gsum(G, us):
    return [sum(G[u][i] for u in us) for i in range(4)]


def fit(XX, XY, lam, ysd, r, N):
    """ridge on standardized targets, then rank-r projection. returns B (in original target units), W_shared, C.
    Penalty lam * diag(X'X)/N per column == absolute lam on z-scored inputs (criterion §2)."""
    Bz = np.linalg.solve(XX + lam * np.diag(np.diag(XX) / N), XY / ysd)
    M = Bz.T @ XX @ Bz; ev, V = np.linalg.eigh(M); V = V[:, ::-1][:, :r]
    W = Bz @ V; C = V.T * ysd                       # B = W C  (p x r)(r x 6)
    return W @ C, W, C


def r2_gram(g, B):
    XX, XY, YY, _ = g
    sse = YY - 2 * np.einsum('pd,pd->d', B, XY) + np.einsum('pd,pq,qd->d', B, XX, B)
    return 1 - sse / YY, sse, YY


def select():
    S = pickle.load(open(J / 'work/s1_ob17.pkl', 'rb')); sc = unit_scale(S)
    G = grams(S, sc); us = sorted(G)
    tr = [u for u in us if idx(u) % 10 < 8]; va = [u for u in us if idx(u) % 10 == 8]
    gt, gv = gsum(G, tr), gsum(G, va); ysd = np.sqrt(gt[2] / gt[3])
    grid = []
    for sn, inp in SETS.items():
        for ah, k in AHEAD.items():
            m = colsel(inp, k); g_t = [gt[0][np.ix_(m, m)], gt[1][m]]; g_v = [gv[0][np.ix_(m, m)], gv[1][m], gv[2], gv[3]]
            for lam in LAMS:
                for r in RANKS:
                    B, _, _ = fit(g_t[0], g_t[1], lam, ysd, r, gt[3]); r2, _, _ = r2_gram(g_v, B)
                    grid.append(dict(inputs=sn, ahead=ah, lam=lam, r=r, val_r2=dict(zip(DIMS, np.round(r2, 4).tolist())),
                                     val_mean=float(r2.mean())))
    full = [g for g in grid if g['r'] == 6]; best = max(full, key=lambda g: g['val_r2']['pitch'])
    cand = [g for g in grid if (g['inputs'], g['ahead'], g['lam']) == (best['inputs'], best['ahead'], best['lam'])]
    top = max(g['val_mean'] for g in cand); rsel = min(g['r'] for g in cand if g['val_mean'] >= top - 0.005)
    sel = dict(inputs=best['inputs'], ahead=best['ahead'], lam=best['lam'], r=rsel)
    gall = gsum(G, tr + va); m = colsel(SETS[sel['inputs']], AHEAD[sel['ahead']]); ysd2 = np.sqrt(gall[2] / gall[3])
    B, W, C = fit(gall[0][np.ix_(m, m)], gall[1][m], sel['lam'], ysd2, sel['r'], gall[3])
    np.savez(J / 'csv/s1_model.npz', B=B, W=W, C=C, mask=m, ysd=ysd2, sel=json.dumps(sel),
             n_train_units=len(tr), n_val_units=len(va))
    json.dump(dict(selected=sel, n_units=dict(train=len(tr), val=len(va)),
                   frames=dict(train=int(gt[3]), val=int(gv[3])), grid=grid), open(J / 'csv/s1_grid.json', 'w'), indent=1)
    h = hashlib.md5(open(J / 'csv/s1_model.npz', 'rb').read()).hexdigest()
    print('selected', sel, 'model md5', h)
    for g in sorted(full, key=lambda g: -g['val_r2']['pitch'])[:8]: print(g['inputs'], g['ahead'], g['lam'], g['val_r2'])
    for g in cand: print('r', g['r'], 'mean %.4f' % g['val_mean'], g['val_r2'])


def load_model():
    z = np.load(J / 'csv/s1_model.npz'); sel = json.loads(str(z['sel']))
    return z['B'], z['W'], z['C'], z['mask'], sel


def evaluate(S, tag, rng_seed=0, boot=2000):
    """pooled R^2 per dim with by-video bootstrap; nulls Z1 (other video's audio) and Z2 (circular shift >= 10 s)."""
    B, W, C, m, sel = load_model(); sc = unit_scale(S); rng = np.random.default_rng(rng_seed)
    units = sorted({s['unit'] for s in S}); ui = {u: i for i, u in enumerate(units)}
    acc = {k: np.zeros((len(units), 2, 6)) for k in ['model', 'Z1', 'Z2']}; per_span = []
    for s in S:
        Y = target(s); X = design(s, sc[s['unit']])[:, m]; P = X @ B; i = ui[s['unit']]
        acc['model'][i, 0] += ((Y - P) ** 2).sum(0); acc['model'][i, 1] += (Y ** 2).sum(0)
        o = units[(i + 1) % len(units)]; so = [t for t in S if t['unit'] == o]; so = max(so, key=lambda t: len(t['env']))
        n = len(Y); rep = int(np.ceil(n / len(so['env'])))
        aud = {nm: np.tile(so[nm], rep)[:n] for nm in INPUTS}
        P1 = design(s, sc[o], aud=aud)[:, m] @ B
        acc['Z1'][i, 0] += ((Y - P1) ** 2).sum(0); acc['Z1'][i, 1] += (Y ** 2).sum(0)
        sh = int(rng.integers(250, max(251, n - 250)))
        P2 = design(s, sc[s['unit']], aud={nm: np.roll(s[nm], sh) for nm in INPUTS})[:, m] @ B
        acc['Z2'][i, 0] += ((Y - P2) ** 2).sum(0); acc['Z2'][i, 1] += (Y ** 2).sum(0)
        y0, p0 = Y[:, 0], P[:, 0]; g = (p0 @ y0) / (p0 @ p0 + 1e-12)
        per_span.append(dict(unit=s['unit'], n=n, r2_pitch=float(1 - ((y0 - p0) ** 2).sum() / (y0 ** 2).sum()),
                             r2_pitch_gain=float(1 - ((y0 - g * p0) ** 2).sum() / (y0 ** 2).sum()), gain=float(g)))
    out = dict(tag=tag, selected=sel, n_units=len(units), n_spans=len(S), frames=int(sum(len(s['env']) for s in S)))
    for k, A in acc.items():
        r2 = 1 - A[:, 0].sum(0) / A[:, 1].sum(0)
        bs = np.array([(lambda j: 1 - A[j, 0].sum(0) / A[j, 1].sum(0))(rng.integers(0, len(units), len(units))) for _ in range(boot)])
        out[k] = dict(r2=dict(zip(DIMS, np.round(r2, 4).tolist())),
                      ci95=dict(zip(DIMS, [[round(float(np.percentile(bs[:, d], 2.5)), 4), round(float(np.percentile(bs[:, d], 97.5)), 4)] for d in range(6)])))
    ps = np.array([p['r2_pitch'] for p in per_span]); pg = np.array([p['r2_pitch_gain'] for p in per_span]); gg = np.array([p['gain'] for p in per_span])
    out['per_span'] = dict(median_r2_pitch=float(np.median(ps)), median_r2_pitch_gain=float(np.median(pg)),
                           gain_median=float(np.median(gg)), gain_iqr=[float(np.percentile(gg, 25)), float(np.percentile(gg, 75))])
    return out


def cross_person(boot=2000):
    """W_shared frozen; per person refit C_p on the first half, test on the second (2 s margin); 20 s block bootstrap."""
    B, W, C, m, sel = load_model(); S = pickle.load(open(J / 'work/s1_tg.pkl', 'rb')); rng = np.random.default_rng(3); res = {}
    for s in S:
        sc = s['env'].std() + 1e-9; X = design(s, sc)[:, m]; Y = target(s); n = len(Y); h = n // 2; mg = 50
        x = X @ W
        out = {}
        for name, feats in [('shared_Cp', x), ('own_fir', X), ('ref_B', None)]:
            if feats is None:
                P = X @ B; g = np.einsum('td,td->d', P[:h - mg], Y[:h - mg]) / (P[:h - mg] ** 2).sum(0); Pt = P[h + mg:] * g
            else:
                F = feats[:h - mg]; FF = F.T @ F
                Cp = np.linalg.solve(FF + sel['lam'] * np.diag(np.diag(FF) / len(F)), F.T @ Y[:h - mg]); Pt = feats[h + mg:] @ Cp
            Yt = Y[h + mg:]; r2 = 1 - ((Yt - Pt) ** 2).sum(0) / (Yt ** 2).sum(0)
            nb = len(Yt) // 500; bs = []
            for _ in range(boot):
                j = rng.integers(0, nb, nb); sl = np.concatenate([np.arange(b * 500, (b + 1) * 500) for b in j])
                bs.append(1 - ((Yt[sl] - Pt[sl]) ** 2).sum(0) / (Yt[sl] ** 2).sum(0))
            bs = np.array(bs)
            out[name] = dict(r2=dict(zip(DIMS, np.round(r2, 4).tolist())),
                             ci95_pitch=[round(float(np.percentile(bs[:, 0], 2.5)), 4), round(float(np.percentile(bs[:, 0], 97.5)), 4)])
        res[s['unit']] = out; print(s['unit'], json.dumps(out), flush=True)
    return res


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'select': select()
    elif cmd == 'dev':
        S = pickle.load(open(J / 'work/s1_ob17.pkl', 'rb'))
        res = dict(val=evaluate([s for s in S if idx(s['unit']) % 10 == 8], 'val'),
                   dev=evaluate([s for s in S if idx(s['unit']) % 10 == 9], 'dev'), cross=cross_person())
        json.dump(res, open(J / 'csv/s1_dev.json', 'w'), indent=1)
        for k in ['val', 'dev']: print(k, {z: res[k][z]['r2']['pitch'] for z in ['model', 'Z1', 'Z2']}, res[k]['model']['ci95']['pitch'], res[k]['per_span'])

