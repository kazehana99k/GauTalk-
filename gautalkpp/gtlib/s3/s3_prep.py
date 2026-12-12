#!/usr/bin/env python3
"""S3 prep: frame-level inputs + segment tokens for every S1 span.

frames[span]: pose (n,6) canonical rot deg + tr, L1 (n,6) frozen S1 prediction, x (n,3) L1 latent, pa (n,3) vad/env_z/onset,
              hub (n,128) full-context HuBERT PCA (fp16), off (6) = mean(pose - L1) over the span (dev = pose - L1 - off)
segs[span]  : s, dur, dir (0 = small, 1..6 k-means), bk, blink, fine (9: drot3, dtr3, prof-PCA2, log dur), brel (blink onset / dur)
meta        : centroids, small threshold, prof PCA, fine mean/sd (train units only), units per split
"""
from gtlib import paths as _gtpaths
import sys, pickle
from pathlib import Path
import numpy as np
J = Path(_gtpaths.src('J')); pass
from gtlib.s3 import s1_fit as F1; from gtlib.s3 import s3_data as SD3                                           # noqa: E402
W13 = Path(_gtpaths.src('HDD/.scratch_r91/m13')); EDGES = np.array([13, 16, 20, 26]); NPATH, KPATH = 20, 16


def frames_for(S1, hubdir=W13 / 'hub_full', pca=None):
    B, W, C, m, sel = F1.load_model(); sc = F1.unit_scale(S1); mu, sd, V = pca; out = []; hu = None
    for s in S1:
        u = s['unit']
        if hu != u: hub = np.load(Path(hubdir) / f'{u}.npy', mmap_mode='r'); hu = u
        X = F1.design(s, sc[u])[:, m]; L1 = X @ B; x = X @ W
        pose = np.concatenate([s['rot'], s['tr']], 1).astype(float); n = len(pose)
        h = np.asarray(hub[np.clip(np.arange(s['a'], s['a'] + n), 0, len(hub) - 1)], np.float32)
        out.append(dict(unit=u, a=s['a'], pose=pose.astype(np.float32), L1=L1.astype(np.float32), x=x.astype(np.float32),
                        pa=np.stack([s['vad'], (s['env'] - s['env'].mean()) / sc[u], s['onset']], 1).astype(np.float32),
                        hub=(((h - mu) / sd) @ V).astype(np.float16), off=(pose - L1).mean(0).astype(np.float32)))
    return out


def segs_for(S1, S2, frames, takes):
    T = {(t['unit'], t['off']): t for t in takes}; out = []
    for s, f, fr in zip(S1, S2, frames):
        t = T.get((s['unit'], s['a'])); n = len(fr['pose'])
        if t is None: out.append(None); continue
        st = t['start'].astype(int); en = np.minimum(st + t['dur'].astype(int), n); ok = st < n - 1; st, en = st[ok], en[ok]
        P = fr['pose'].astype(float); ee = np.minimum(en, n - 1); d = P[ee] - P[st]          # ends at the NEXT segment's start: segments chain exactly
        tau = np.linspace(0, 1, NPATH)
        prof = np.stack([(np.stack([np.interp(np.linspace(0, b - a, NPATH), np.arange(b - a + 1), P[a:b + 1, j] - P[a, j]) for j in range(3)], 1)
                          - tau[:, None] * dd[None, :3]).ravel() for a, b, dd in zip(st, ee, d)])                     # 3-D path residual (NPATH x 3)
        bl = np.zeros(len(st), int); br = np.full(len(st), np.nan)
        if f is not None:
            for i, (a, b) in enumerate(zip(st, en)):
                w = np.flatnonzero(f['blink_on'][a:b])
                if len(w): bl[i] = 1; br[i] = w[0] / max(1, b - a)
        out.append(dict(s=st, dur=en - st, d=d.astype(np.float32), prof=prof.astype(np.float32), blink=bl, brel=br))
    return out


def main():
    S1 = pickle.load(open(J / 'work/s1_ob17.pkl', 'rb')); S2 = pickle.load(open(J / 'work/s2_ob17.pkl', 'rb'))
    takes = pickle.load(open(W13 / 'takes_full.pkl', 'rb'))['takes']
    z = np.load(J / 'csv/s3_hubpca.npz'); pca = (z['mu'], z['sd'], z['V'])
    fr = frames_for(S1, pca=pca); sg = segs_for(S1, S2, fr, takes)
    split = np.array([F1.idx(s['unit']) % 10 for s in S1]); tr = [i for i in range(len(S1)) if split[i] < 8 and sg[i] is not None]
    D = np.concatenate([sg[i]['d'][:, :3] for i in tr]); a = np.linalg.norm(D, axis=1); thr = float(np.percentile(a, 30))
    from scipy.cluster.vq import kmeans2
    big = a >= thr; cen, _ = kmeans2(D[big] / a[big, None], 6, seed=0, minit='++')
    Pf = np.concatenate([sg[i]['prof'] for i in tr]); pm = Pf.mean(0); _, _, Vt = np.linalg.svd(Pf - pm, full_matrices=False); pv = Vt[:KPATH]
    for g in sg:
        if g is None: continue
        dd = g['d'][:, :3]; aa = np.linalg.norm(dd, axis=1); u = dd / np.maximum(aa, 1e-9)[:, None]
        g['dir'] = np.where(aa < thr, 0, 1 + np.argmax(u @ cen.T, 1)); g['bk'] = np.searchsorted(EDGES, g['dur'], side='right')
        g['fine'] = np.concatenate([g['d'], (g['prof'] - pm) @ pv.T, np.log(g['dur'])[:, None]], 1).astype(np.float32)
    Fm = np.concatenate([sg[i]['fine'] for i in tr]); fmu, fsd = Fm.mean(0), Fm.std(0)
    BR = np.concatenate([sg[i]['brel'][sg[i]['blink'] == 1] for i in tr])
    meta = dict(cen=cen, thr=thr, pm=pm, pv=pv, npath=NPATH, fmu=fmu, fsd=fsd, brel=BR.astype(np.float32), edges=EDGES,
                split=split, units=[s['unit'] for s in S1])
    pickle.dump(dict(frames=fr, segs=sg, meta=meta), open(J / 'work/s3_prep.pkl', 'wb'), protocol=4)
    dirs = np.concatenate([sg[i]['dir'] for i in tr]); print('small thr %.2f deg' % thr, 'dir counts', np.bincount(dirs), 'cen', np.round(cen, 2).tolist())
    sv = np.linalg.svd(Pf - pm, compute_uv=False) ** 2; print('path PCA cum var (k=16)', np.round(sv[:KPATH].sum() / sv.sum(), 3), 'fine dims', Fm.shape[1])


if __name__ == '__main__':
    main()
