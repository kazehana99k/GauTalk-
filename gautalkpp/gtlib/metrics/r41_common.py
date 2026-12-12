#!/usr/bin/env python3
"""r41 shared layer: paths, persons, baseline arm loading with the per-piece canonicalisation of sec. 3
(m13_build.canon_span rotation part, imported unchanged: R -> R relative to its Karcher mean -> so3 log -> degrees).  project environment."""
from gtlib import paths as _gtpaths
import sys, json, hashlib, pickle
from pathlib import Path
import numpy as np
J = Path(_gtpaths.src('J')); C41 = J / 'r41_cmp'; DH = Path(_gtpaths.src('RT/r41_cmp'))
C40 = J / 'r40_multiid'; DH40 = Path(_gtpaths.src('RT/r40_multiid')); R30 = Path(_gtpaths.src('RT/r30_hdtf'))
PLAN_MD5 = 'e481bcf6a6b8e05649bb55b4cd36efeb'
BASES = ('audio2head', 'sadtalker', 'dpt', 'diffsheg', 'dawn', 'aniportrait', 'kdtalker', 'ditto', 'unils')        # PLAN sec. 1.3 order (year)
LABEL = dict(audio2head='Audio2Head', sadtalker='SadTalker', dpt='DiffPoseTalk', diffsheg='DiffSHEG', dawn='DAWN', aniportrait='AniPortrait', kdtalker='KDTalker',
             ditto='Ditto', unils='UniLS', FTSF='FTSF', PT='PT')
YEAR = dict(audio2head=2021, sadtalker=2023, dpt=2024, diffsheg=2024, dawn=2024, aniportrait=2024, kdtalker=2025, ditto=2025, unils=2026)
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()


def plan_ok():
    pass


def inv():
    return json.load(open(C41 / 'out/INV_R41.json'))


def persons():
    return sorted(json.load(open(_gtpaths.split_file()))['persons'])


def b4(p):
    d = pickle.load(open(DH40 / 'b4' / f'{p}.pkl', 'rb')); assert d['person'] == p
    tr = [s for s in d['spans'] if s['role'] == 'ft_tr' and int(s['nseg']) >= 17]; te = [s for s in d['spans'] if s['role'] == 'test' and int(s['nseg']) >= 17]
    return d, tr, te


_B = None


def _m13():
    global _B
    if _B is None:
        pass; from gtlib.metrics import m13_build as B; _B = B
    return _B


def canon_rotvec_deg(rot_deg):
    """one piece: rotation vectors (deg) -> matrices -> m13_build.canon_span rotation part -> degrees"""
    from scipy.spatial.transform import Rotation as Rot
    B = _m13(); Rm = Rot.from_rotvec(np.deg2rad(np.asarray(rot_deg, np.float64))).as_matrix(); T = len(Rm)
    rot, _ = B.canon_span(Rm, np.zeros((T, 3)), 1.0); return np.asarray(rot, np.float64)


def genfail():
    """{person: [methods]} whose generation failed (DH/base/<P>/<m>.fail.json); those arms have no stream and enter no readout"""
    out = {}
    for f in sorted((DH / 'base').glob('*/*.fail.json')): out.setdefault(f.parent.name, []).append(f.name.split('.')[0])
    return out


def bases_of(p):
    gf = genfail().get(p, []); return tuple(m for m in BASES if m not in gf)


def base_arm(p, m, canon=True):
    """-> (rot [S, sumT, 3] float64, seed [S], src).  canon=True: per-piece canonicalisation (cached under DH/canon)."""
    f = DH / 'base' / p / f'{m}.npz'; z = np.load(f); R = z['rot_raw'].astype(np.float64); pn = z['piece_n']; o = np.r_[0, np.cumsum(pn)]
    assert o[-1] == R.shape[1] and np.isfinite(R).all(), (p, m)
    if canon:
        cf = DH / 'canon' / p / f'{m}.npz'
        if cf.exists() and str(np.load(cf)['src_md5']) == fmd5(f): R = np.load(cf)['rot']
        else:
            out = np.zeros_like(R)
            for s in range(len(R)):
                for i in range(len(pn)): out[s, o[i]:o[i + 1]] = canon_rotvec_deg(R[s, o[i]:o[i + 1]])
            cf.parent.mkdir(parents=True, exist_ok=True); np.savez(cf, rot=out, src_md5=np.array(fmd5(f))); R = out
    return R, np.asarray(z['seeds'], int), str(f)


def gen_arm(p, nm):
    """r40 generated arm (== r40_pose.gen_arm)"""
    z = np.load(DH40 / 'gen' / p / f'{nm}.npz'); nd = int(z['nd']); rot = z['rot'].astype(np.float64)
    return rot, np.arange(len(rot)) // nd, str(DH40 / 'gen' / p / f'{nm}.npz')
