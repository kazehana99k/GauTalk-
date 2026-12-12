#!/usr/bin/env python3
"""r50 statistics.  CPU, python -I -B.
  read      the readout, once: refuses if out/RESULT.json exists.
            -> out/RESULT.json, out/SCORES_R50.npz (per-window scores of every classifier)
  selftest  the same code on pseudo data built ONLY from the registered ft_tr matrix (first half of each person's ft_tr windows = pseudo-train,
            second half = pseudo-TEST, pseudo arms = noisy / identity-shifted copies); prints PASS / FAIL and structural checks only, writes nothing.
Classifiers: one multinomial logistic regression per group (C and AMP log choice from TUNE_R50.json 'choice'), trained on every ft_tr window
(NaN -> pooled ft_tr mean, z with pooled ft_tr mean / SD).  Statistic of the main tests: per person the mean reciprocal rank (MRR) of the true speaker
over all windows of all streams; paired difference FTSF - PT averaged over the 22 persons; person bootstrap B = 10,000."""
from gtlib import paths as _gtpaths                                                        # 根目录来自命令行（--data_root 等）；收进 gtlib 时由 r50_style/scripts/r50_stats.py 改写
import os, sys
from gtlib.metrics import r50_lib as L                                                                       # noqa: E402
import json, time
import numpy as np
from scipy.stats import rankdata
from scipy.spatial.distance import cdist

B = 10000
NP = 22
CHANCE_TOP1 = 1.0 / NP
CHANCE_MRR = L.harmonic(NP) / NP
MAIN_G = ('AMP', 'NONAMP')
ALL_G = ('AMP', 'NONAMP', 'ALL', 'TOT', 'NONAMPX')
P13 = ('AmyKlobuchar', 'BenCardin', 'CarolynMaloney', 'ChrisMurphy', 'ChrisVanHollen', 'DebFischer', 'FrankPallone', 'JamesClyburn', 'JeanneShaheen',
       'JeffMerkley', 'RichardNeal', 'SheldonWhitehouse', 'SherrodBrown')                  # gate G-S1350
P9 = ('CathyMcMorrisRodgers', 'DebbieDingell', 'JackyRosen', 'JeffFlake', 'JohnLewis', 'KristiNoem', 'PatrickLeahy', 'RonWyden', 'TerriSewell')
FEAT4 = L.NAMES['AMP'] + L.NAMES['NONAMP'] + L.NAMES['EXT']
NEG_CTRL = ('N_pkpos', 'N_pkrat')                                                         # PLAN sec. 7: expected NOT tracked (segment-library shapes)


def p2(bs):
    """two-sided bootstrap p (== p3sem.p_two_sided)"""
    b = np.asarray(bs, float); b = b[np.isfinite(b)]
    if not len(b): return float('nan')
    return float(min(1.0, 2 * min((1 + (b <= 0).sum()) / (len(b) + 1), (1 + (b >= 0).sum()) / (len(b) + 1))))


def ci(bs, lo=2.5, hi=97.5):
    b = np.asarray(bs, float); b = b[np.isfinite(b)]
    return [float(np.percentile(b, lo)), float(np.percentile(b, hi))] if len(b) else [None, None]


def holm(ps, alpha=0.05):
    ks = list(ps); m = len(ks); order = sorted(ks, key=lambda k: (ps[k] if np.isfinite(ps[k]) else 2.0)); adj = {}; run = 0.0
    for r, k in enumerate(order):
        v = min(1.0, (m - r) * (ps[k] if np.isfinite(ps[k]) else 1.0)); run = max(run, v); adj[k] = run
    return {k: dict(p=ps[k], p_holm=adj[k], reject=bool(adj[k] < alpha)) for k in ks}


def pmeans(val, person, n=NP):
    s = np.bincount(person, weights=val, minlength=n); c = np.bincount(person, minlength=n)
    return np.where(c > 0, s / np.maximum(c, 1), np.nan), c


def boot_mean(d, idx):
    """d [n] per-person values (finite), idx [B, n] resampling -> [B] means"""
    return d[idx].mean(1)


def verdict_main(est, c975, premise):
    lab = '成立' if c975[0] > 0 else ('反向（逐人微调后更不像本人）' if c975[1] < 0 else '未检出差别')
    return lab if premise else f'只作描述（前提未成立；按判据的写法会是：{lab}）'


class Clf:
    def __init__(self, FEAT, tune):
        tr = FEAT['src'] == 0; self.F = FEAT['F']; self.y_tr = FEAT['person'][tr]; self.m = {}
        for g in ALL_G:
            ch = tune['choice'][g]; cols = [L.COLS[n] for n in L.GROUPS[g]]
            X = self.F[:, cols].copy()
            if not ch['amp_log']:
                ac = [i for i, n in enumerate(L.GROUPS[g]) if n.startswith('A_')]; X[:, ac] = np.exp(X[:, ac])
            Xtr = X[tr]; mu = np.nanmean(Xtr, 0); Xi = np.where(np.isfinite(X), X, mu); sd = Xi[tr].std(0); sd = np.where(sd > 1e-12, sd, 1.0)
            Z = (Xi - mu) / sd; clf = L.fit_lr(Z[tr], self.y_tr, float(ch['C']))
            self.m[g] = dict(Z=Z, P=clf.predict_proba(Z), C=float(ch['C']), amp_log=bool(ch['amp_log']), n_iter=int(np.max(clf.n_iter_)))


def window_scores(P, y):
    R = rankdata(-P, axis=1, method='max')                                                  # rank of every class (ties pessimistic)
    r = R[np.arange(len(y)), y]
    return dict(R=R, rr=1.0 / r, top=(r == 1).astype(float), rank=r.astype(float), lp=np.log(np.clip(P[np.arange(len(y)), y], 1e-300, 1.0)))


def step0(FEAT, CL, rng_boot, rng_perm, P):
    te = FEAT['src'] == 1; y = FEAT['person'][te]; out = {}
    idx = rng_boot.integers(0, NP, size=(B, NP)); perms = np.stack([rng_perm.permutation(NP) for _ in range(B)])
    i13 = [P.index(p) for p in P13]; i9 = [P.index(p) for p in P9]
    idx13 = np.random.default_rng(50003).integers(0, 13, size=(B, 13)); idx9 = np.random.default_rng(50004).integers(0, 9, size=(B, 9))
    for g in ALL_G:
        Pm = CL.m[g]['P'][te]; s = window_scores(Pm, y)
        top_i, n_i = pmeans(s['top'], y); mrr_i, _ = pmeans(s['rr'], y); rk_i, _ = pmeans(s['rank'], y); lp_i, _ = pmeans(s['lp'], y)
        A = np.zeros((NP, NP)); np.add.at(A, (y, Pm.argmax(1)), 1.0); A /= n_i[:, None]
        Mr = np.zeros((NP, NP)); np.add.at(Mr, y, 1.0 / s['R']); Mr /= n_i[:, None]
        obs_t, obs_m = float(np.mean(np.diag(A))), float(np.mean(np.diag(Mr)))
        nt = A[np.arange(NP)[None, :], perms].mean(1); nm = Mr[np.arange(NP)[None, :], perms].mean(1)
        p_t = float((1 + (nt >= obs_t).sum()) / (B + 1)); p_m = float((1 + (nm >= obs_m).sum()) / (B + 1))
        bt = boot_mean(top_i, idx); bm = boot_mean(mrr_i, idx); br = boot_mean(rk_i, idx)
        S = np.zeros((NP, NP)); np.add.at(S, y, np.log(np.clip(Pm, 1e-300, 1.0)))
        spk = (S.argmax(1) == np.arange(NP))
        rec = dict(n_windows=int(te.sum()), n_windows_person=n_i.astype(int).tolist(), top1=dict(est=obs_t, ci95=ci(bt), chance=CHANCE_TOP1, perm_p=p_t),
                   mrr=dict(est=obs_m, ci95=ci(bm), chance=CHANCE_MRR, perm_p=p_m), mean_rank=dict(est=float(np.mean(rk_i)), ci95=ci(br), chance=(NP + 1) / 2),
                   mean_logp_true=float(np.mean(lp_i)), speaker_level=dict(n_correct=int(spk.sum()), of=NP, persons_correct=[P[i] for i in np.flatnonzero(spk)]),
                   per_person=dict(top1=top_i.tolist(), mrr=mrr_i.tolist(), mean_rank=rk_i.tolist()),
                   subgroups={'S13': dict(n=13, top1=dict(est=float(top_i[i13].mean()), ci95=ci(top_i[i13][idx13].mean(1))),
                                          mrr=dict(est=float(mrr_i[i13].mean()), ci95=ci(mrr_i[i13][idx13].mean(1)))),
                              'S9': dict(n=9, top1=dict(est=float(top_i[i9].mean()), ci95=ci(top_i[i9][idx9].mean(1))),
                                         mrr=dict(est=float(mrr_i[i9].mean()), ci95=ci(mrr_i[i9][idx9].mean(1))))})
        if g in MAIN_G:
            rec['premise'] = dict(rule='perm p (top-1, speaker-level identity permutation, 10,000) < 0.01 and top-1 95% person-bootstrap lower bound > 1/22',
                                  PASS=bool(p_t < 0.01 and rec['top1']['ci95'][0] > CHANCE_TOP1))
        out[g] = rec
    return out


def dobs_ratio(Z, y):
    D = cdist(Z, Z); same = y[:, None] == y[None, :]; off = ~np.eye(len(y), dtype=bool)
    w = D[same & off]; b = D[~same]
    return dict(between=float(b.mean()), within=float(w.mean()), ratio=float(b.mean() / w.mean()), n=int(len(y)))


def gen_rows(FEAT, a):
    return (FEAT['src'] == 2) & (FEAT['arm'] == list(FEAT['arms']).index(a))


FACIAL = 'r42:facial'


def facial_in_family(faxis):
    """which FTSF - FACIAL comparisons enter the Holm family, from the G-FAXIS50 decision (training data only)"""
    if not faxis['correspondence']: return ()
    if 'unverified' in faxis['sign']: return ('AMP',)
    return ('AMP', 'NONAMP')


def step1(FEAT, CL, P, maxabs, faxis):
    arms = list(FEAT['arms']); out = dict(chance=dict(top1=CHANCE_TOP1, mrr=CHANCE_MRR), arms={}, main={}, secondary={}, descriptive={})
    S = {}                                                                                     # S[g][arm] -> dict of per-person arrays
    for g in ALL_G:
        S[g] = {}
        te = FEAT['src'] == 1; s = window_scores(CL.m[g]['P'][te], FEAT['person'][te])
        S[g]['REAL_TEST'] = {k: pmeans(s[k], FEAT['person'][te])[0] for k in ('rr', 'top', 'rank', 'lp')}
        for a in arms:
            r = gen_rows(FEAT, a); y = FEAT['person'][r]; s = window_scores(CL.m[g]['P'][r], y)
            S[g][a] = {k: pmeans(s[k], y)[0] for k in ('rr', 'top', 'rank', 'lp')}; S[g][a]['n'] = pmeans(s['rr'], y)[1]
            # speaker-level (sum of log P over every window of every stream)
            Sm = np.zeros((NP, NP)); np.add.at(Sm, y, np.log(np.clip(CL.m[g]['P'][r], 1e-300, 1.0)))
            have = S[g][a]['n'] > 0; S[g][a]['spk'] = int(((Sm.argmax(1) == np.arange(NP)) & have).sum()); S[g][a]['n_persons'] = int(have.sum())
    for g in ALL_G:
        out['arms'][g] = {a: dict(n_persons=int(np.isfinite(S[g][a]['rr']).sum()), mrr=float(np.nanmean(S[g][a]['rr'])), top1=float(np.nanmean(S[g][a]['top'])),
                                  mean_rank=float(np.nanmean(S[g][a]['rank'])), mean_logp_true=float(np.nanmean(S[g][a]['lp'])),
                                  speaker_level_correct=S[g][a].get('spk'), per_person_mrr=[None if not np.isfinite(v) else float(v) for v in S[g][a]['rr']])
                          for a in ['REAL_TEST'] + arms}
    # ---- main (co-primary): AMP and NONAMP, FTSF - PT, 22 persons, 97.5% (Bonferroni 2)
    idx1 = np.random.default_rng(50101).integers(0, NP, size=(B, NP))
    for g in MAIN_G:
        d = S[g]['FTSF']['rr'] - S[g]['PT']['rr']; bs = boot_mean(d, idx1)
        out['main'][g] = dict(stat='MRR(FTSF) - MRR(PT), mean over 22 persons', n_persons=NP, est=float(d.mean()), ci975=ci(bs, 1.25, 98.75), ci95=ci(bs),
                              p_boot=p2(bs), n_persons_gt0=int((d > 0).sum()), n_persons_lt0=int((d < 0).sum()),
                              mrr_FTSF=float(S[g]['FTSF']['rr'].mean()), mrr_PT=float(S[g]['PT']['rr'].mean()), per_person=d.tolist())
    # ---- secondary family (Holm over all 13, two-sided bootstrap p, alpha 0.05)
    gf = L.genfail40() if FEAT.get('_genfail') is None else FEAT['_genfail']
    P19 = [i for i, p in enumerate(P) if 'SC' not in gf.get(p, [])]
    idx22 = np.random.default_rng(50102).integers(0, NP, size=(B, NP)); idx19 = np.random.default_rng(50103).integers(0, len(P19), size=(B, len(P19)))
    fam = {}
    d = S['ALL']['FTSF']['rr'] - S['ALL']['PT']['rr']; fam['ALL|FTSF-PT'] = (d, idx22)
    for g in ('AMP', 'NONAMP', 'ALL'):
        d = (S[g]['FTSF']['rr'] - S[g]['SC']['rr'])[P19]; fam[f'{g}|FTSF-SC'] = (d, idx19)
    for a in ('FTSF', 'PT', 'SC'):
        for g in ('AMP', 'NONAMP', 'ALL'):
            if a == 'SC': d = S[g][a]['rr'][P19] - CHANCE_MRR; fam[f'{g}|{a}-chance'] = (d, idx19)
            else: d = S[g][a]['rr'] - CHANCE_MRR; fam[f'{g}|{a}-chance'] = (d, idx22)
    fin = facial_in_family(faxis)                                                          # FTSF - FACIAL, pre-specified secondary
    for g in fin:
        d = S[g]['FTSF']['rr'] - S[g][FACIAL]['rr']; fam[f'{g}|FTSF-FACIAL'] = (d, idx22)
    ps = {}; rec = {}
    for k, (d, ix) in fam.items():
        assert np.isfinite(d).all(), k
        bs = boot_mean(d, ix); ps[k] = p2(bs); rec[k] = dict(n_persons=int(len(d)), est=float(d.mean()), ci95=ci(bs), n_gt0=int((d > 0).sum()))
    hh = holm(ps)
    for k in rec: rec[k].update(hh[k])
    out['secondary'] = dict(family=f'{len(rec)} tests (13 of the PLAN + {len(fin)} FTSF - FACIAL of ADD1), Holm (alpha 0.05), two-sided person-bootstrap p',
                            tests=rec, P19=[P[i] for i in P19], facial_in_family=list(fin), faxis_decision=faxis.get('decision'))
    # ---- FACIAL block (descriptive parts): FTSF stream 0 only vs FACIAL (equal amount: one stream), FACIAL - PT, every group
    ix = np.random.default_rng(50110).integers(0, NP, size=(B, NP)); FB = {}
    r0 = gen_rows(FEAT, 'FTSF') & (FEAT['stream'] == 0)
    for g in ('AMP', 'NONAMP', 'ALL'):
        s0 = window_scores(CL.m[g]['P'][r0], FEAT['person'][r0]); m0 = pmeans(s0['rr'], FEAT['person'][r0])[0]; fc = S[g][FACIAL]['rr']
        FB[g] = dict(n_persons=int(np.isfinite(fc).sum()), mrr_FACIAL=float(np.nanmean(fc)), mrr_FTSF=float(S[g]['FTSF']['rr'].mean()), mrr_FTSF_stream0=float(m0.mean()),
                     n_windows_FACIAL=int(S[g][FACIAL]['n'].sum()), n_windows_FTSF=int(S[g]['FTSF']['n'].sum()),
                     **{k: dict(est=float(d.mean()), ci95=ci(boot_mean(d, ix)), n_gt0=int((d > 0).sum()))
                        for k, d in (('FTSF-FACIAL', S[g]['FTSF']['rr'] - fc), ('FTSF_stream0-FACIAL', m0 - fc), ('FACIAL-PT', fc - S[g]['PT']['rr']))})
    out['facial'] = dict(note='FACIAL: per-person model trained on the same ft_tr data; deterministic, one stream; FTSF 12 streams (window average per person)',
                         faxis=faxis, groups=FB)
    # ---- descriptive
    D = out['descriptive']
    ix = np.random.default_rng(50104).integers(0, NP, size=(B, NP))
    D['TOT_NONAMPX_FTSF-PT'] = {g: dict(est=float((S[g]['FTSF']['rr'] - S[g]['PT']['rr']).mean()), ci95=ci(boot_mean(S[g]['FTSF']['rr'] - S[g]['PT']['rr'], ix)))
                                for g in ('TOT', 'NONAMPX')}
    for nm, sub, sd in (('S13', P13, 50105), ('S9', P9, 50106)):
        ii = [P.index(p) for p in sub]; ix = np.random.default_rng(sd).integers(0, len(ii), size=(B, len(ii))); D[f'{nm}_FTSF-PT'] = {}
        for g in ('AMP', 'NONAMP', 'ALL'):
            d = (S[g]['FTSF']['rr'] - S[g]['PT']['rr'])[ii]
            D[f'{nm}_FTSF-PT'][g] = dict(n=len(ii), est=float(d.mean()), ci95=ci(boot_mean(d, ix)), mrr_FTSF=float(S[g]['FTSF']['rr'][ii].mean()),
                                         mrr_PT=float(S[g]['PT']['rr'][ii].mean()), mrr_REAL=float(S[g]['REAL_TEST']['rr'][ii].mean()))
    keep = [i for i, p in enumerate(P) if max(maxabs[p]['FTSF'] + maxabs[p]['PT']) <= 90.0]
    ix = np.random.default_rng(50107).integers(0, len(keep), size=(B, len(keep)))
    D['S90_main'] = dict(dropped=[p for i, p in enumerate(P) if i not in keep], n=len(keep),
                         **{g: dict(est=float((S[g]['FTSF']['rr'] - S[g]['PT']['rr'])[keep].mean()),
                                    ci975=ci(boot_mean((S[g]['FTSF']['rr'] - S[g]['PT']['rr'])[keep], ix), 1.25, 98.75)) for g in MAIN_G})
    ix = np.random.default_rng(50108).integers(0, NP, size=(B, NP)); D['C_arms'] = {}
    for g in ('AMP', 'NONAMP', 'ALL'):
        D['C_arms'][g] = {f'{a}-{b}': dict(est=float((S[g][a]['rr'] - S[g][b]['rr']).mean()), ci95=ci(boot_mean(S[g][a]['rr'] - S[g][b]['rr'], ix)))
                          for a, b in (('C_OL', 'C_PT'), ('C_CLF', 'C_OL'), ('C_CLF', 'C_PT'), ('C_OL', 'PT'), ('FTSF', 'C_OL'))
                          if a in S[g] and b in S[g]}
    rng = np.random.default_rng(50109); D['methods_vs_chance'] = {}
    for a in [x for x in arms if x.startswith('r41:') or x.startswith('r42:')]:
        D['methods_vs_chance'][a] = {}
        for g in ('AMP', 'NONAMP', 'ALL'):
            v = S[g][a]['rr']; ok = np.isfinite(v); d = v[ok] - CHANCE_MRR; ixm = rng.integers(0, ok.sum(), size=(B, int(ok.sum())))
            D['methods_vs_chance'][a][g] = dict(n=int(ok.sum()), mrr=float(v[ok].mean()), est=float(d.mean()), ci95=ci(boot_mean(d, ixm)))
    return out, S


def edist(X, Y):
    nx, ny = len(X), len(Y)
    dxy = cdist(X, Y).mean(); dx = cdist(X, X); dy = cdist(Y, Y)
    wx = dx.sum() / (nx * (nx - 1)) if nx > 1 else 0.0; wy = dy.sum() / (ny * (ny - 1)) if ny > 1 else 0.0
    return float(2 * dxy - wx - wy)


def step2(FEAT, CL, P):
    out = {}; te = FEAT['src'] == 1; tr = FEAT['src'] == 0; yte = FEAT['person'][te]; ytr = FEAT['person'][tr]
    gf = L.genfail40() if FEAT.get('_genfail') is None else FEAT['_genfail']
    ix = np.random.default_rng(50201).integers(0, NP, size=(B, NP)); ps = {}
    for g in ('AMP', 'NONAMP', 'ALL'):
        Z = CL.m[g]['Z']; Zte = Z[te]; Y = [Zte[yte == j] for j in range(NP)]; rec = {}
        srcs = {'REF_FTTR': (Z[tr], ytr)}
        for a in ('FTSF', 'PT', 'SC', 'C_OL'):
            r = gen_rows(FEAT, a); srcs[a] = (Z[r], FEAT['person'][r])
        for a, (Zs, ys) in srcs.items():
            M = np.full((NP, NP), np.nan)
            for i in range(NP):
                Xi = Zs[ys == i]
                if len(Xi) < 2: continue
                for j in range(NP): M[i, j] = edist(Xi, Y[j])
            rk = np.array([1 + int((M[i, np.arange(NP) != i] < M[i, i]).sum()) if np.isfinite(M[i, i]) else np.nan for i in range(NP)])
            dl = np.array([M[i, i] - np.nanmean(M[i, np.arange(NP) != i]) if np.isfinite(M[i, i]) else np.nan for i in range(NP)])
            rec[a] = dict(matrix=M.tolist(), rank=rk.tolist(), delta=dl.tolist(), mean_rank=float(np.nanmean(rk)), n_rank1=int(np.nansum(rk == 1)),
                          mean_delta=float(np.nanmean(dl)), n_persons=int(np.isfinite(rk).sum()))
        d = np.asarray(rec['FTSF']['delta']) - np.asarray(rec['PT']['delta']); bs = boot_mean(d, ix); ps[g] = p2(bs)
        dr = np.asarray(rec['FTSF']['rank']) - np.asarray(rec['PT']['rank'])
        rec['FTSF-PT'] = dict(delta_diff=dict(est=float(d.mean()), ci95=ci(bs), p=ps[g], n_lt0=int((d < 0).sum())),
                              rank_diff=dict(est=float(dr.mean()), ci95=ci(boot_mean(dr, ix))))
        out[g] = rec
    hh = holm(ps)
    for g in hh: out[g]['FTSF-PT']['delta_diff'].update(p_holm=hh[g]['p_holm'], reject=hh[g]['reject'])
    out['family'] = 'Holm over the 3 groups (alpha 0.05) on Delta(FTSF) - Delta(PT); negative = FTSF relatively closer to the own person'
    return out


def spearman_rows(X, Y):
    rx = rankdata(X, axis=1); ry = rankdata(Y, axis=1)
    rx = rx - rx.mean(1, keepdims=True); ry = ry - ry.mean(1, keepdims=True)
    den = np.sqrt((rx ** 2).sum(1) * (ry ** 2).sum(1))
    with np.errstate(invalid='ignore', divide='ignore'):
        return np.where(den > 0, (rx * ry).sum(1) / den, np.nan)


def step4(FEAT, P):
    F = FEAT['F']; te = FEAT['src'] == 1; tr = FEAT['src'] == 0; out = dict(features={})
    ix = np.random.default_rng(50401).integers(0, NP, size=(B, NP))
    gf = L.genfail40() if FEAT.get('_genfail') is None else FEAT['_genfail']; P19 = [i for i, p in enumerate(P) if 'SC' not in gf.get(p, [])]

    def pm(mask, f):
        c = L.COLS[f]; v = F[mask, c]; y = FEAT['person'][mask]; ok = np.isfinite(v)
        return pmeans(v[ok], y[ok])[0]
    ps = {'FTSF': {}, 'PT': {}, 'DIFF': {}}
    for f in FEAT4:
        mt = pm(te, f); mtr = pm(tr, f); rec = {}
        arms = {a: pm(gen_rows(FEAT, a), f) for a in ('FTSF', 'PT', 'SC', 'C_OL')}
        def rho(x, y, idx=None):
            ok = np.isfinite(x) & np.isfinite(y)
            if idx is None: return float(spearman_rows(x[ok][None], y[ok][None])[0])
            return spearman_rows(x[idx], y[idx])
        for nm, v in (('CEIL_FTTR', mtr), ('FTSF', arms['FTSF']), ('PT', arms['PT'])):
            b = rho(mt, v, ix); rec[nm] = dict(rho=rho(mt, v), ci95=ci(b), p=p2(b), n_nonfinite_boot=int((~np.isfinite(b)).sum()))
        bd = rho(mt, arms['FTSF'], ix) - rho(mt, arms['PT'], ix); rec['FTSF-PT'] = dict(est=rec['FTSF']['rho'] - rec['PT']['rho'], ci95=ci(bd), p=p2(bd))
        rec['SC'] = dict(rho=float(spearman_rows(mt[P19][None], arms['SC'][P19][None])[0]), n=len(P19)); rec['C_OL'] = dict(rho=rho(mt, arms['C_OL']))
        ps['FTSF'][f] = rec['FTSF']['p']; ps['PT'][f] = rec['PT']['p']; ps['DIFF'][f] = rec['FTSF-PT']['p']
        out['features'][f] = rec
    for k, key in (('FTSF', 'FTSF'), ('PT', 'PT'), ('DIFF', 'FTSF-PT')):
        hh = holm(ps[k])
        for f in FEAT4: out['features'][f][key].update(p_holm=hh[f]['p_holm'], reject=hh[f]['reject'])
    out['negative_control'] = {f: dict(FTSF_ci_contains_0=bool(out['features'][f]['FTSF']['ci95'][0] <= 0 <= out['features'][f]['FTSF']['ci95'][1]),
                                       PT_ci_contains_0=bool(out['features'][f]['PT']['ci95'][0] <= 0 <= out['features'][f]['PT']['ci95'][1])) for f in NEG_CTRL}
    out['family'] = 'Holm over the 30 features within FTSF, within PT, and within FTSF-PT (alpha 0.05); person bootstrap 10,000 (rng 50401)'
    return out


def dobs_all(FEAT, CL):
    out = {}; te = FEAT['src'] == 1; tr = FEAT['src'] == 0
    for g in ('AMP', 'NONAMP', 'ALL', 'TOT'):
        Z = CL.m[g]['Z']; out[g] = dict(REAL_TEST=dobs_ratio(Z[te], FEAT['person'][te]), REAL_FTTR=dobs_ratio(Z[tr], FEAT['person'][tr]))
        for a in ('FTSF', 'PT'):
            r = gen_rows(FEAT, a) & (FEAT['stream'] == 0); out[g][f'{a}_stream0'] = dobs_ratio(Z[r], FEAT['person'][r])
    return out


def run(FEAT, tune, maxabs, faxis):
    t0 = time.time(); P = [str(x) for x in FEAT['persons']]; assert len(P) == NP
    CL = Clf(FEAT, tune)
    res = dict(kind='R50_RESULT', groups={g: L.GROUP_ZH[g] for g in ALL_G}, classifier={g: dict(C=CL.m[g]['C'], amp_log=CL.m[g]['amp_log'], n_iter=CL.m[g]['n_iter'],
                                                                                           features=L.GROUPS[g]) for g in ALL_G})
    res['step0'] = step0(FEAT, CL, np.random.default_rng(50001), np.random.default_rng(50002), P)
    res['dobs'] = dobs_all(FEAT, CL)
    res['step1'], S = step1(FEAT, CL, P, maxabs, faxis)
    for g in MAIN_G:
        res['step1']['main'][g]['premise_PASS'] = res['step0'][g]['premise']['PASS']
        res['step1']['main'][g]['verdict'] = verdict_main(res['step1']['main'][g]['est'], res['step1']['main'][g]['ci975'], res['step0'][g]['premise']['PASS'])
    res['step2'] = step2(FEAT, CL, P)
    res['step4'] = step4(FEAT, P)
    res['persons'] = P; res['P13'] = list(P13); res['P9'] = list(P9); res['secs'] = round(time.time() - t0, 1)
    return res, CL


def jclean(o):
    if isinstance(o, dict): return {str(k): jclean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [jclean(v) for v in o]
    if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else float(o)
    if isinstance(o, (np.integer,)): return int(o)
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return jclean(o.tolist())
    return o






