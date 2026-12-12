#!/usr/bin/env python3
"""S3 repair round R1: augment work/s3_prep.pkl -> work/s3r_prep.pkl
  frames: ev (n,6) speech-event features [to-next prom, since-last prom (s, clip 2), #prom [t,t+.5s), #prom [t+.5,t+1s), #f0peak [t,t+1s), #onset [t,t+1s)]
          L1 / off become 8-D: head 6 + brow 2 (S2 joint-model slow AU01/AU02 prediction; off = span mean of (value - L1))
          pose becomes 8-D: head 6 + raw OpenFace AU01_r, AU02_r
  segs:   fine 25-D = drot3, dtr3, path16, dAU01, dAU02, log dur  (log dur stays LAST)
"""
from gtlib import paths as _gtpaths
import sys, pickle
from pathlib import Path
import numpy as np
J = Path(_gtpaths.src('J')); pass
from gtlib.s3 import s1_fit as F1; from gtlib.s3 import s2_fit as F2                                                         # noqa: E402
FS = 25


def ev_feats(u, a, n, evdir=J / 'work/events_ob'):
    e = np.load(Path(evdir) / f'{u}.npz')
    fr = {k: np.sort(np.round(e[f'sp_{k}_t'][e[f'sp_{k}_g']] * FS).astype(int) - a) for k in ('prom@1', 'f0peak@2', 'onsetlib')}
    t = np.arange(n); p = fr['prom@1']; out = np.zeros((n, 6), np.float32)
    i = np.searchsorted(p, t, 'left'); nxt = np.where(i < len(p), p[np.minimum(i, len(p) - 1)] - t, 999)
    j = np.searchsorted(p, t, 'right') - 1; lst = np.where(j >= 0, t - p[np.maximum(j, 0)], 999)
    out[:, 0] = np.minimum(nxt / FS, 2); out[:, 1] = np.minimum(lst / FS, 2)
    cnt = lambda x, lo, hi: np.searchsorted(x, t + hi, 'left') - np.searchsorted(x, t + lo, 'left')
    out[:, 2] = cnt(p, 0, 12.5); out[:, 3] = cnt(p, 12.5, 25); out[:, 4] = cnt(fr['f0peak@2'], 0, 25); out[:, 5] = cnt(fr['onsetlib'], 0, 25)
    return out


def augment(fr, sg, S1, S2, evdir=J / 'work/events_ob'):
    B1, W1, C1, m, sel = F1.load_model(); Bj = np.load(J / 'csv/s2_joint_model.npz')['Bj']; sc = F1.unit_scale(S1)
    for i, (f, s, s2) in enumerate(zip(fr, S1, S2)):
        n = len(f['L1']); X = F1.design(s, sc[s['unit']])[:, m]; L1b = (X @ Bj)[:, 6:8]
        au = s2['au'][:, :2].astype(np.float32) if s2 is not None else np.zeros((n, 2), np.float32)
        f['ev'] = ev_feats(s['unit'], s['a'], n, evdir)
        f['L1'] = np.concatenate([f['L1'], L1b], 1).astype(np.float32); f['pose'] = np.concatenate([f['pose'], au], 1)
        f['off'] = np.concatenate([f['off'], (au - L1b).mean(0)]).astype(np.float32); f['has_au'] = s2 is not None
        g = sg[i]
        if g is None: continue
        ee = np.minimum(g['s'] + g['dur'], n - 1); dau = au[ee] - au[g['s']]
        g['fine'] = np.concatenate([g['fine'][:, :-1], dau, g['fine'][:, -1:]], 1).astype(np.float32)


def main():
    D = pickle.load(open(J / 'work/s3_prep.pkl', 'rb')); fr, sg, meta = D['frames'], D['segs'], D['meta']
    S1 = pickle.load(open(J / 'work/s1_ob17.pkl', 'rb')); S2 = pickle.load(open(J / 'work/s2_ob17.pkl', 'rb'))
    augment(fr, sg, S1, S2)
    tr = [i for i in range(len(fr)) if meta['split'][i] < 8 and sg[i] is not None]
    Fm = np.concatenate([sg[i]['fine'] for i in tr]); meta['fmu'], meta['fsd'] = Fm.mean(0), Fm.std(0) + 1e-6
    E = np.concatenate([fr[i]['ev'] for i in tr]); meta['ev_mu'], meta['ev_sd'] = E.mean(0), E.std(0) + 1e-6
    pickle.dump(dict(frames=fr, segs=sg, meta=meta), open(J / 'work/s3r_prep.pkl', 'wb'), protocol=4)
    print('fine dims', Fm.shape[1], 'ev mean', np.round(meta['ev_mu'], 2), 'dAU sd', np.round(Fm[:, 22:24].std(0), 3))


if __name__ == '__main__':
    main()
