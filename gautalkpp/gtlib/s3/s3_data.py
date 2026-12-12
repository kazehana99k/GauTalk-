#!/usr/bin/env python3
"""S3 data: one row per head segment (M13 velocity-peak tiling from takes_full.pkl, aligned to the S1 spans by (unit, off)).

Per segment k of a span (frames [s, e)):
  raw     : drot (3, deg, rot[e-1]-rot[s]), dtr (3, /interocular), dur, prof (8-point time profile of the projection of
            rot[s..e) on drot, normalised 0..1), blink (any blink onset inside), au_rise (AU01+AU02 slow rise > thr, unused yet)
  context : dev (6) = pose(s) - L1 prediction(s)  [pose canonical, L1 = frozen S1 model, both in the 0.05-1 Hz band added to
            the span mean... see note], x (3) = L1 latent at s, hub (5 x 128) = full-context HuBERT PCA-128 mean-pooled over 5 chunks
            of the window [s-13, s+37) (M13D lag-12 window), pros (12) = vad/env/onset at s-0.5 s, s, +0.5 s, +1 s
Note on dev: the L1 model predicts the band-passed pose; dev uses the band-passed pose too, so dev is the slow deviation from the
audio baseline (what a drift / restoring mechanism has to see).  Fast motion is in the segments themselves.
Output work/s3_ob17.pkl (+ hub PCA in csv/s3_hubpca.npz, fitted on train units only).
"""
from gtlib import paths as _gtpaths
import sys, pickle
from pathlib import Path
import numpy as np
J = Path(_gtpaths.src('J')); pass
from gtlib.s3 import s1_fit as F1                                                          # noqa: E402
W13 = Path(_gtpaths.src('HDD/.scratch_r91/m13'))


def hub_pca(units, n_per=400, k=128, seed=0):
    rng = np.random.default_rng(seed); X = []
    for u in units:
        h = np.load(W13 / 'hub_full' / f'{u}.npy', mmap_mode='r'); X.append(np.asarray(h[rng.integers(0, len(h), n_per)], np.float32))
    X = np.concatenate(X); mu = X.mean(0); sd = X.std(0) + 1e-6; Z = (X - mu) / sd
    _, _, Vt = np.linalg.svd(Z, full_matrices=False); return mu, sd, Vt[:k].T


def profile(rot, s, e, d):
    n = np.linalg.norm(d)
    if e - s < 2 or n < 1e-6: return np.linspace(0, 1, 8)
    p = (rot[s:e] - rot[s]) @ (d / n) / n
    return np.interp(np.linspace(0, e - s - 1, 8), np.arange(e - s), p)


def build(S1, S2, takes, pca, hubdir=W13 / 'hub_full'):
    B, W, C, m, sel = F1.load_model(); sc = F1.unit_scale(S1)
    T = {(t['unit'], t['off']): t for t in takes}; mu, sd, V = pca; rows = []; hub = None; hu = None
    for si, (s, f) in enumerate(zip(S1, S2)):
        t = T.get((s['unit'], s['a']))
        if t is None: continue
        u = s['unit']
        if hu != u: hub = np.load(Path(hubdir) / f'{u}.npy', mmap_mode='r'); hu = u
        X = F1.design(s, sc[u])[:, m]; L1 = X @ B; xl = X @ W; Yb = F1.target(s); dev = Yb - L1
        rot = s['rot'].astype(float); tr = s['tr'].astype(float); n = len(rot)
        vad, env, ons = s['vad'], (s['env'] - s['env'].mean()) / sc[u], s['onset']
        for k, (st, du) in enumerate(zip(t['start'], t['dur'])):
            st = int(st); en = min(st + int(du), n)
            if st >= n - 1: break
            d = rot[en - 1] - rot[st]; g = st + s['a']
            w = np.asarray(hub[np.clip(np.arange(g - 13, g + 37), 0, len(hub) - 1)], np.float32)
            hz = (((w - mu) / sd) @ V).reshape(5, 10, -1).mean(1).astype(np.float16)
            pr = [a[np.clip(st + o, 0, n - 1)] for o in (-12, 0, 12, 25) for a in (vad, env, ons)]
            rows.append(dict(span=si, unit=u, k=k, s=st, dur=en - st, drot=d.astype(np.float32), dtr=(tr[en - 1] - tr[st]).astype(np.float32),
                             prof=profile(rot, st, en, d).astype(np.float32),
                             blink=int(f['blink_on'][st:en].any()) if f is not None else -1,
                             dev=dev[st].astype(np.float32), x=xl[st].astype(np.float32), pose=np.r_[rot[st], tr[st]].astype(np.float32),
                             hub=hz, pros=np.array(pr, np.float32), code=int(t['code'][k]), bk=int(t['bk'][k])))
    return rows


if __name__ == '__main__':
    S1 = pickle.load(open(J / 'work/s1_ob17.pkl', 'rb')); S2 = pickle.load(open(J / 'work/s2_ob17.pkl', 'rb'))
    takes = pickle.load(open(W13 / 'takes_full.pkl', 'rb'))['takes']
    tr_units = sorted({s['unit'] for s in S1 if F1.idx(s['unit']) % 10 < 8})
    pca = hub_pca(tr_units); np.savez(J / 'csv/s3_hubpca.npz', mu=pca[0], sd=pca[1], V=pca[2])
    rows = build(S1, S2, takes, pca)
    pickle.dump(rows, open(J / 'work/s3_ob17.pkl', 'wb'))
    print('segments', len(rows), 'spans', len({r['span'] for r in rows}))
