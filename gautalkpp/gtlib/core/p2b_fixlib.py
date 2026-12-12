#!/usr/bin/env python3
"""P2B-RUN decode-level fix library.
Pure functions:
  apply_fix(rot, starts, spec)   spec None -> unchanged; {'kind': 'E', 'c': c} -> per-stream rot' = mean + c (rot - mean) (R2 RF3(b) transform);
                                 {'kind': 'S', 'h': h} -> (2h+1)-point binomial smoothing of rot on [s-h, s+h] around every start s, 2 <= s <= n-3
  energy_c(...)                  closed-form E parameter: midpoint of the feasible c interval of the split-7 G2 constraints
  Realiser                       bit-exact re-realisation of a saved generation (the generation npz: tokens + per-w library index) with an optional fix,
                                 producing the same per-draw arrays as p2b_gen.gen_config (X64, mon, seams, apex, pk, Eax)"""
import json
import numpy as np
from math import comb
from gtlib.core import p2b_common as C
OC = C.OC


def apply_fix(rot, starts, spec):
    if spec is None or spec.get('kind') in (None, 'none'): return rot
    r = np.asarray(rot, np.float64)
    if spec['kind'] == 'E':
        m = r.mean(0); return m + float(spec['c']) * (r - m)
    if spec['kind'] == 'S':
        h = int(spec['h']); k = np.array([comb(2 * h, i) for i in range(2 * h + 1)], np.float64); k /= k.sum(); n = len(r)
        sm = np.stack([np.convolve(np.pad(r[:, j], h, mode='edge'), k, mode='valid') for j in range(3)], 1); out = r.copy()
        for s in np.asarray(starts, np.int64):
            if 2 <= s <= n - 3: out[max(s - h, 0):min(s + h, n - 1) + 1] = sm[max(s - h, 0):min(s + h, n - 1) + 1]
        return out
    raise ValueError(spec)


def energy_c(mon, real, dist_are, kin_ratio):
    """mon: arm monitors (rot_std_pitch/yaw/roll); real: real G2 refs; dist_are: {axis key: A-re |rot_std/real - 1|}; kin_ratio: kin_p90(arm)/real.
    constraints |c a - 1| <= max(0.05, dist_ARE) per axis and 0.95 <= c kin_ratio <= 1.05 -> [lo, hi]; returns (c or None, lo, hi, per-constraint intervals)"""
    iv = {}
    for ax in ('pitch', 'yaw', 'roll'):
        k = f'rot_std_{ax}'; a = mon[k] / real[k]; L = max(0.05, dist_are[k]); iv[k] = ((1 - L) / a, (1 + L) / a)
    iv['kin_p90'] = (0.95 / kin_ratio, 1.05 / kin_ratio)
    lo = max(v[0] for v in iv.values()); hi = min(v[1] for v in iv.values())
    return ((lo + hi) / 2 if lo <= hi else None), lo, hi, iv


class Realiser:
    """re-realise saved generations of one split (library = split 0-6, same LF as p2b_gen)"""
    def __init__(self, split):
        D = C.data(); self.meta = D.meta; self.h = np.load(C.H_REF); self.de = np.load(C.DUR_EDGES); self.split = split
        self.ids, self.T, self.vid = C.split_info(split); self.nsp = len(self.ids); self.ROWS = OC.rows_for(D, self.ids, self.de)
        lib_ids = [s['j'] for s in D.spans if s['split'] in C.LIB_SPLITS]
        self.LF = np.concatenate([D.segs(j, ('fine',))['fine'] for j in lib_ids])

    def draws(self, z, wi, spec, log=None):
        """per-draw analyse_draw results (list over draws k = seed_index * nd + d) for w index wi of saved npz z"""
        assert np.array_equal(z['ids'], self.ids)
        M_ = int(len(z['seeds']) * int(z['nd'])); kk = z['tok_k'].astype(np.int64); spn = z['tok_span'].astype(np.int64)
        key = kk * self.nsp + spn; order = np.argsort(key, kind='stable'); bounds = np.searchsorted(key[order], np.arange(M_ * self.nsp + 1))
        ix = z['ix'][wi]; res = []
        for k in range(M_):
            rots, st, dd = [], [], []
            for i in range(self.nsp):
                m = order[bounds[k * self.nsp + i]:bounds[k * self.nsp + i + 1]]
                t = z['tok_t'][m]; du = z['tok_dur'][m]; co = self.LF[ix[m], 6:22].astype(np.float32)
                r = OC.rot_from(t, du, z['tok_pose'][m], z['tok_fine'][m], co, self.meta, int(self.T[i]))
                rots.append(apply_fix(r, t, spec)); st.append(t.astype(np.int64)); dd.append(du.astype(np.int64))
            res.append(C.analyse_draw(rots, st, dd, self.ROWS, self.h))
            if log: log('draw', k, 'done')
        return res

    @staticmethod
    def pack(res, z, wi, spec, w):
        """npz arrays in p2b_gen format for ONE w (index wi of the source) with fix metadata"""
        arr = dict(X64=np.stack([a['X'] for a in res])[None].astype(np.float64), seams=np.concatenate([a['seams'] for a in res]),
                   seam_n=np.asarray([[len(a['seams']) for a in res]]), apex=np.concatenate([np.concatenate(a['apex']) for a in res]).astype(np.int64),
                   apex_n=np.asarray([[[len(x) for x in a['apex']] for a in res]], np.int64), pk=np.concatenate([a['pk'] for a in res]),
                   pk_n=np.asarray([[len(a['pk']) for a in res]]), Eax=np.asarray([[a['Eax'] for a in res]]), mon=json.dumps([[a['mon'] for a in res]]),
                   ws=np.asarray([w], np.float64), ix=z['ix'][wi:wi + 1])
        for k in ('ids', 'T', 'vid', 'seeds', 'nd'): arr[k] = z[k]
        for k in z.files:
            if k.startswith('tok_'): arr[k] = z[k]
        arr['fix_kind'] = np.asarray(spec['kind'] if spec else 'none'); arr['fix_c'] = np.float64(spec.get('c', np.nan) if spec else np.nan)
        arr['fix_h'] = np.int64(spec.get('h', 0) if spec else 0)
        return arr

    @staticmethod
    def compare(res, z, wi):
        """bit-exact comparison of re-realised draws (no fix) with the saved arrays of w index wi"""
        nw = len(z['ws']); sn = z['seam_n']; so = np.r_[0, np.cumsum(sn.reshape(nw, -1).sum(1))]
        an = z['apex_n']; ao = np.r_[0, np.cumsum(an.reshape(nw, -1).sum(1))]; pn = z['pk_n']; po = np.r_[0, np.cumsum(pn.reshape(nw, -1).sum(1))]
        X = np.stack([a['X'] for a in res]); mon = json.loads(str(z['mon']))[wi]
        out = dict(X64_equal=bool(np.array_equal(X, z['X64'][wi])), X64_maxabs=float(np.abs(X - z['X64'][wi]).max()),
                   mon_equal=[a['mon'] for a in res] == mon,
                   seams_equal=bool(np.array_equal(np.concatenate([a['seams'] for a in res]), z['seams'][so[wi]:so[wi + 1]])),
                   apex_equal=bool(np.array_equal(np.concatenate([np.concatenate(a['apex']) for a in res]), z['apex'][ao[wi]:ao[wi + 1]])),
                   apex_n_equal=bool(np.array_equal(np.asarray([[len(x) for x in a['apex']] for a in res]), an[wi])),
                   pk_equal=bool(np.array_equal(np.concatenate([a['pk'] for a in res]), z['pk'][po[wi]:po[wi + 1]])),
                   Eax_equal=bool(np.array_equal(np.asarray([a['Eax'] for a in res]), z['Eax'][wi])))
        out['PASS'] = bool(all(v for k, v in out.items() if k.endswith('_equal')))
        return out
