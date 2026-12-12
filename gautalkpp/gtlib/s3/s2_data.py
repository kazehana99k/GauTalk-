#!/usr/bin/env python3
"""S2 data: per S1 span, OpenFace upper-face channels + EMICA pose-free brow height.

  brow_emica(exp)  FLAME 2020 expression blendshapes (EmoTaG/asset/flame/generic_model.pkl, shapedirs[..., 300:400]);
                   brow vertices = eye_region vertices in the top 25% of template height; value = mean vertical displacement (mm)
                   caused by expression only (pose never enters).  Eyelid is not subtracted (criterion §2 C1 variant, noted).
  build_ob17()     -> work/s2_ob17.pkl : list aligned with work/s1_ob17.pkl (None where OpenFace coverage fails)
"""
from gtlib import paths as _gtpaths
import sys, pickle
from pathlib import Path
import numpy as np, pandas as pd

J = Path(_gtpaths.src('J')); W13 = Path(_gtpaths.src('HDD/.scratch_r91/m13'))
FL = Path(_gtpaths.src('HDD/EmoTaG/asset/flame'))
AUS = ['AU01_r', 'AU02_r', 'AU04_r', 'AU05_r', 'AU07_r']; FS = 25


def _flame():
    class Dummy:
        def __init__(s, *a, **k): pass
        def __setstate__(s, st): s.__dict__.update(st if isinstance(st, dict) else {'st': st})
    class U(pickle.Unpickler):
        def find_class(s, mod, name):
            return Dummy if mod.startswith('chumpy') else super().find_class(mod, name)
    m = U(open(FL / 'generic_model.pkl', 'rb'), encoding='latin1').load()
    sd = m['shapedirs']; sd = np.asarray(sd.__dict__.get('x', sd)) if not isinstance(sd, np.ndarray) else sd
    mk = pickle.load(open(FL / 'FLAME_masks.pkl', 'rb'), encoding='latin1')
    er = np.asarray(mk['eye_region']); y = m['v_template'][er, 1]
    brow = er[y >= np.percentile(y, 75)]
    return np.asarray(sd)[brow, 1, 300:400].mean(0) * 1000.0                 # (100,) mm per unit exp


BROW = None


def brow_emica(exp):
    global BROW
    if BROW is None: BROW = _flame()
    return exp[:, :100] @ BROW


def read_of(u, n, ofdir=W13 / 'of'):
    d = pd.read_csv(Path(ofdir) / f'{u}.csv', skipinitialspace=True)
    fr = d['frame'].values.astype(int) - 1; ok = (d['success'].values == 1) & (d['confidence'].values >= 0.8)
    A = np.full((n, len(AUS) + 1), np.nan)
    keep = (fr >= 0) & (fr < n) & ok
    A[fr[keep], :len(AUS)] = d[AUS].values[keep]; A[fr[keep], -1] = d['AU45_c'].values[keep]
    return A


def interp(x):
    x = x.copy(); t = np.arange(len(x))
    for j in range(x.shape[1]):
        g = np.isfinite(x[:, j])
        if g.sum() >= 2: x[~g, j] = np.interp(t[~g], t[g], x[g, j])
    return x


def build_ob17():
    pass; from gtlib.metrics import m1_normalize as N
    S = pickle.load(open(J / 'work/s1_ob17.pkl', 'rb')); out = []; cache = {}
    for s in S:
        u = s['unit']
        if u not in cache:
            if not (W13 / 'of' / f'{u}.csv').exists(): cache[u] = None
            else:
                R, t, ex, ok, d = N.load_and_fill(W13 / 'npz' / f'{u}.npz')
                cache = {u: (read_of(u, len(ex)), brow_emica(ex))}
        if cache[u] is None: out.append(None); continue
        A, br = cache[u]; a, b = s['a'], s['b']; seg = A[a:b]
        fail = (~np.isfinite(seg[:, 0])).mean()
        if fail > 0.05: out.append(None); continue
        seg = interp(seg); bl = (seg[:, -1] > 0.5).astype(int); on = np.r_[0, (np.diff(bl) == 1).astype(int)]
        out.append(dict(unit=u, a=a, b=b, au=seg[:, :len(AUS)].astype(np.float32), blink_on=on.astype(np.int8),
                        brow=br[a:b].astype(np.float32), of_fail=float(fail)))
    pickle.dump(out, open(J / 'work/s2_ob17.pkl', 'wb'))
    print('spans', len(S), 'usable', sum(o is not None for o in out))


def face_for(S, npz_dir, ofdir):
    """generic: S1-style spans -> aligned face dicts (None where OpenFace coverage fails)"""
    pass; from gtlib.metrics import m1_normalize as N
    out, cache = [], {}
    for s in S:
        u = s['unit']
        if u not in cache:
            R, t, ex, ok, d = N.load_and_fill(Path(npz_dir) / f'{u}.npz')
            cache = {u: (read_of(u, len(ex), ofdir), brow_emica(ex))}
        A, br = cache[u]; a, b = s['a'], s['b']; seg = A[a:b]; fail = (~np.isfinite(seg[:, 0])).mean()
        if fail > 0.05: out.append(None); continue
        seg = interp(seg); bl = (seg[:, -1] > 0.5).astype(int); on = np.r_[0, (np.diff(bl) == 1).astype(int)]
        out.append(dict(unit=u, a=a, b=b, au=seg[:, :len(AUS)].astype(np.float32), blink_on=on.astype(np.int8),
                        brow=br[a:b].astype(np.float32), of_fail=float(fail)))
    return out


if __name__ == '__main__':
    {'ob17': build_ob17}[sys.argv[1]]()
