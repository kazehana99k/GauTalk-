#!/usr/bin/env python3
"""r66_cmp.py 总体语句的逐字副本。r66_cmp.py（md5 09b470397a6e975632ed3778c0e9f48b）import 时断言 torch 未载入，lab_run 的读数进程里已载入，
不能 import；由 s11/dev/make_r66cmp_copy.py 按 AST 逐字取出下列行段，正文一字不改（原行号与文本 md5 列在下面，可按 AST 与原文件逐字核对）。
逐字取出的行段（原行号、文本 md5、含哪些名字）：
  r66_cmp.py:52-52  文本 md5 40552cab05aa0d5d7416a9fcf97bbb77  MAIN6,KEYS,MAIN3,MAIN3_6
  r66_cmp.py:53-53  文本 md5 a8f8e932001b23b0130bc9c4e5dd8b5a  MODES,MAIN_MODE
  r66_cmp.py:56-56  文本 md5 04f3c613e8626765c6d267cd13fab078  BASES41
  r66_cmp.py:57-57  文本 md5 2f4c7198142f0994eab8b755aac5d498  FAMS,NBP,NB
  r66_cmp.py:58-58  文本 md5 d34fb393fcd8119caafe2716261cafc5  BOOTC2,C2R
  r66_cmp.py:60-60  文本 md5 b4ae737857cb2681424c0c75865ea325  ZH
  r66_cmp.py:61-61  文本 md5 adcce05aa941625446d9f83be3db218d  bonf
  r66_cmp.py:70-79  文本 md5 14d70613ffb2258fb509be9b9722b786  jz
  r66_cmp.py:96-100  文本 md5 a545d96c4dcc8305d30aaf54fa36efbf  verdict
  r66_cmp.py:103-107  文本 md5 5e62988ff6db8eae394aece9fb21e69f  pop2
  r66_cmp.py:110-120  文本 md5 bb6abe52864fb84153b1bf1e88c0453c  bca_ci
  r66_cmp.py:123-130  文本 md5 2e29c70f57e8be9b914ddb4e429cc1dd  Idx
  r66_cmp.py:133-144  文本 md5 09efee95262263eb1b25ba5265352dc0  fam_two
  r66_cmp.py:147-161  文本 md5 a444b7dc36803bc6cec008c3f046729b  fam_person
  r66_cmp.py:164-166  文本 md5 9154cb86dbe3958e7b87bac2057b0529  counts
  r66_cmp.py:169-196  文本 md5 eae22eb752074fcb25e62c53b92b0c4f  cell
  r66_cmp.py:213-217  文本 md5 e7b1e25fce385c365eb31dc1e523308d  c2_getters
  r66_cmp.py:221-223  文本 md5 ad90c06c581c09efd167d9b7ef0302a5  methods_of
本文件另加：import 与 J / RT（== r66_cmp.py:47 的 RC.J / RC.RT）。import 时不读盘。"""
import sys, os, json, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import norm
from gtlib.metrics import r66_common as RC                                                                    # noqa: E402  (pure python; == r66_cmp.py:34)
J, RT = RC.J, RC.RT




# ------------------------------------------------------------------ 以下逐字取自 r66_cmp.py（勿改；text_check 核文本）
MAIN6 = ('FD_kin', 'FGD', 'FGD_c', 'P_FID', 'W1_w', 'W1_a'); KEYS = MAIN6 + ('FD_kin6',); MAIN3 = ('FD_kin', 'FGD', 'FGD_c'); MAIN3_6 = ('FD_kin6', 'FGD', 'FGD_c')


MODES = dict(RAW_STORED=('raw', 'orig'), RAW_CANON=('raw', 'canon'), LP_STORED=('lp', 'orig'), LP_CANON=('lp', 'canon')); MAIN_MODE = 'LP_CANON'   # (r64 C2 filter, r64 C2 cell)


BASES41 = ('audio2head', 'sadtalker', 'dpt', 'diffsheg', 'dawn', 'aniportrait', 'kdtalker', 'ditto', 'unils')   # r41_common.BASES (checked against R64C2_RESULT methods)


FAMS = (('r41', 40019, 9), ('r42', 42019, 11)); NBP = 10000; NB = 2000


BOOTC2 = RT / 'r64_reinforce/C2_unify/pose/BOOT_R64C2_P_TEST.npz'; C2R = J / 'r64_reinforce/C2_unify/out/R64C2_RESULT.json'


ZH = dict(BETTER='更接近', WORSE='更远', NOT_DETECTED='未检出')


bonf = lambda m: (100 * 0.05 / m / 2, 100 - 100 * 0.05 / m / 2)                            # == r49_pose.bonf


def jz(o):
    if isinstance(o, dict): return {str(k): jz(v) for k, v in o.items()}
    if isinstance(o, (list, tuple, set)): return [jz(v) for v in o]
    if isinstance(o, np.ndarray): return jz(o.tolist())
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.integer): return int(o)
    if isinstance(o, np.floating): o = float(o)
    if isinstance(o, float) and not np.isfinite(o): return None
    if isinstance(o, os.PathLike): return str(o)
    return o


def verdict(cis):
    if any(c is None for c in cis): return 'NOT_DETECTED'
    if all(c[1] < 0 for c in cis): return 'BETTER'
    if all(c[0] > 0 for c in cis): return 'WORSE'
    return 'NOT_DETECTED'


def pop2(D, WW, lo, hi):
    """== r64c2_pose.pop2 mode 'r42': est = mean of the point estimates, interval from the finite replicate means, None if there is none.  D [persons, B + 1]"""
    v = np.einsum('bp,pb->b', WW, D[:, 1:]) / len(D); b = v[np.isfinite(v)]
    if not len(b): return None
    return dict(est=float(D[:, 0].mean()), ci=[float(np.percentile(b, lo)), float(np.percentile(b, hi))], ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))])


def bca_ci(D0, idx, lo, hi):
    """== r64c2_pose.bca_ci: percentile and BCa intervals of the person mean; D0 [n] point estimates, idx [Bp, n] resampled person indices"""
    D0 = np.asarray(D0, float); est = float(D0.mean()); bm = D0[idx].mean(1); bm = bm[np.isfinite(bm)]
    pct = [float(np.percentile(bm, lo)), float(np.percentile(bm, hi))]
    pz = (np.sum(bm < est) + 0.5 * np.sum(bm == est)) / len(bm); pz = min(max(pz, 1.0 / (len(bm) + 1)), 1 - 1.0 / (len(bm) + 1)); z0 = norm.ppf(pz)
    n = len(D0); th = np.array([(D0.sum() - D0[i]) / (n - 1) for i in range(n)]); m = th.mean(); num = ((m - th) ** 3).sum(); den = 6.0 * (((m - th) ** 2).sum()) ** 1.5
    a = float(num / den) if den > 0 else 0.0
    def adj(q):
        z = norm.ppf(q / 100.0); return float(100.0 * norm.cdf(z0 + (z0 + z) / (1 - a * (z0 + z))))
    bca = [float(np.percentile(bm, adj(lo))), float(np.percentile(bm, adj(hi)))]
    return dict(est=est, ci=pct, ci_bca=bca, z0=float(z0), a=a)


class Idx:
    """== r64c2_pose.Idx: person-level resampling indices, cached per person tuple in request order"""
    def __init__(self, seed_full, seed_sub, n_full): self.full = np.random.default_rng(seed_full).integers(0, n_full, size=(NBP, n_full)); self.g = np.random.default_rng(seed_sub); self.c = {}; self.n = n_full
    def of(self, PP, P):
        if len(PP) == self.n: return self.full
        k = tuple(PP)
        if k not in self.c: self.c[k] = self.g.integers(0, len(PP), size=(NBP, len(PP)))
        return self.c[k]


def fam_two(pairs, P, ours, methods, G, m_bonf, keyf, B_):
    """== r64c2_pose.fam_two (mode 'r42'), our two arm labels given"""
    n = len(P); lo, hi = bonf(m_bonf); W = G.multinomial(n, np.full(n, 1 / n), size=B_).astype(float); H = {}
    for a in ours:
        for m in methods:
            pair = f'{a}-{m}'; PP = [p for p in P if keyf(p, m, pair, 'FD_kin') in pairs]
            if not PP: H[pair] = dict(missing=True); continue
            WW = W if len(PP) == n else G.multinomial(len(PP), np.full(len(PP), 1 / len(PP)), size=B_).astype(float)
            r = {k: pop2(np.stack([pairs[keyf(p, m, pair, k)] for p in PP]), WW, lo, hi) for k in KEYS}
            r['verdict'] = verdict([None if r[k] is None else r[k]['ci'] for k in MAIN3]); r['verdict6'] = verdict([None if r[k] is None else r[k]['ci'] for k in MAIN3_6])
            r['PP'] = PP; H[pair] = r
    return H, W


def fam_person(pairs, P, ours, methods, m_bonf, keyf, IX):
    """== r64c2_pose.fam_person"""
    lo, hi = bonf(m_bonf); H = {}
    for a in ours:
        for m in methods:
            pair = f'{a}-{m}'; PP = [p for p in P if keyf(p, m, pair, 'FD_kin') in pairs]
            if not PP: H[pair] = dict(missing=True); continue
            idx = IX.of(PP, P); r = {}
            for k in KEYS:
                D0 = np.array([pairs[keyf(p, m, pair, k)][0] for p in PP], float)
                r[k] = bca_ci(D0, idx, lo, hi) if np.isfinite(D0).all() else None
            for nm, f in (('pct', 'ci'), ('bca', 'ci_bca')):
                r[f'verdict_{nm}'] = verdict([None if r[k] is None else r[k][f] for k in MAIN3]); r[f'verdict6_{nm}'] = verdict([None if r[k] is None else r[k][f] for k in MAIN3_6])
            r['n_persons'] = len(PP); H[pair] = r
    return H


def counts(H, a, ms, field):
    v = [H[f'{a}-{m}'].get(field) for m in ms if not H[f'{a}-{m}'].get('missing')]
    return dict(BETTER=v.count('BETTER'), NOT_DETECTED=v.count('NOT_DETECTED'), WORSE=v.count('WORSE'), n=len(v))


def cell(get_o, get_m, P, ours, MS):
    """one setting.  get_o(p, arm, k) / get_m(p, method, k) -> the person's replicate vector or None.  Statements of r64c2_pose.cmd_result (P tier): pair_arrays,
    the two families in order, Idx(64301, 64302), counts, ptt / ptt_person, means"""
    n = len(P); pairs = {}; keyf = lambda p, m, pair, k: f'{p}__{pair}__{k}'
    for p in P:
        for a in ours:
            for m in MS:
                for k in KEYS:
                    x = get_o(p, a, k); y = get_m(p, m, k)
                    if x is not None and y is not None: pairs[f'{p}__{a}-{m}__{k}'] = x - y
    M41 = MS[:9]; M42 = MS[9:]; Hs = {}; W0 = None
    for (nmf, seed, mb), ms in zip(FAMS, (M41, M42)):
        H, W = fam_two(pairs, P, ours, ms, np.random.default_rng(seed), mb, keyf, NB); Hs.update(H); W0 = W if W0 is None else W0
    IX = Idx(64301, 64302, n); Hp = {}
    for (nmf, seed, mb), ms in zip(FAMS, (M41, M42)): Hp.update(fam_person(pairs, P, ours, ms, mb, keyf, IX))
    c = dict(two=Hs, person=Hp, counts={})
    for lab, H_, fld in (('two', Hs, 'verdict'), ('two_FD6', Hs, 'verdict6'), ('person', Hp, 'verdict_pct'), ('person_FD6', Hp, 'verdict6_pct'), ('bca', Hp, 'verdict_bca'), ('bca_FD6', Hp, 'verdict6_bca')):
        c['counts'][lab] = {a: counts(H_, a, MS, fld) for a in ours}
    lo3, hi3 = bonf(3); t2 = {}; tp = {}; IX2 = Idx(64301, 64302, n)                        # ours[0] - ours[1]: r64c2_pose.ptt / ptt_person
    for k in KEYS:
        D = np.stack([get_o(p, ours[0], k) - get_o(p, ours[1], k) for p in P]); r = pop2(D, W0, 2.5, 97.5); r3 = pop2(D, W0, lo3, hi3); t2[k] = dict(r, ci_bonf3=r3['ci']) if r else None
        D0 = D[:, 0]; tp[k] = bca_ci(D0, IX2.of(P, P), 2.5, 97.5) if np.isfinite(D0).all() else None
    c['ours_diff'] = dict(pair=f'{ours[0]}-{ours[1]}', two=t2, person=tp)
    c['means'] = {}
    for nm, g in [(a, get_o) for a in ours] + [(m, get_m) for m in MS]:
        PP = [p for p in P if g(p, nm, 'FD_kin') is not None]
        if PP: c['means'][nm] = dict(n_persons=len(PP), **{k: float(np.nanmean([g(p, nm, k)[0] for p in PP])) for k in KEYS})
    return c


def c2_getters(zc, flt, sfx=''):
    files = set(zc.files)
    def g(p, nm, k):
        key = f'{flt}__{p}__{nm}__{k}'; return zc[key] if key in files else None
    return (lambda p, a, k: g(p, a + sfx, k)), g


def methods_of(cr):
    MS = list(cr['parts']['P_TEST']['methods']); assert tuple(MS[:9]) == BASES41 and len(MS) == 20 and len(set(MS)) == 20, MS
    return MS
