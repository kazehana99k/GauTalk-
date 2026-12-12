#!/usr/bin/env python3
"""r10/train real reference pool + real-vs-real nulls of the range loss.  REAL splits 0-6 only.
  ref   : every real fit span, non-overlapping 384-frame crops from frame 0 -> statistic vectors of rt_loss.Stats (the generated batch is compared with these)
          + SIL_TOK on every real fit segment -> ref/RR_REF_main.npz
  null  : R = 50 video half splits (default_rng(20261012)); A half -> reference pool of the same construction; B half -> one REAL batch of the training batch
          shape (stage D: 256 crops; stage G: --ncrop from the smoke = median valid crops of 20 steps; SIL_TOK: 32 windows x 32 consecutive segments);
          Delta = stat(B batch) - stat(A pool) with the training code -> mean m / sd s per component -> ref/RR_NULL_<D|G>.npz
  halves: stage-D early-stop halves by video (default_rng(20261013)) -> ref/HALVES.json
usage: rt_ref.py ref | null --stage D|G [--ncrop N]"""
import sys, json, time, argparse
from pathlib import Path
import numpy as np
pass
from gtlib.rt import rt_common as K                                                                      # noqa: E402
from gtlib.core import p3_common as P3                                                                     # noqa: E402
C = P3.C
import torch                                                                               # noqa: E402
from gtlib.rt import rt_loss as RL                                                                       # noqa: E402
torch.set_num_threads(8)


def fit_spans():
    D = C.data(); ids = [s['j'] for s in D.spans if s['split'] in P3.FIT]; assert len(ids) == 697 and not {D.spans[j]['split'] for j in ids} & {7, 8, 9}; return D, ids


def sil_mask(vad, smin=K.SIL_MIN):
    x = np.r_[0, (~vad).astype(np.int8), 0]; d = np.diff(x); s = np.flatnonzero(d == 1); e = np.flatnonzero(d == -1); m = np.zeros(len(vad), bool)
    for a, b in zip(s, e):
        if b - a >= smin: m[a:b] = True
    return m


def span_real(D, j):
    s = D.spans[j]; P = np.asarray(D.F['pose'][s['fs']:s['fs'] + s['n'], :3], np.float64); vad = np.asarray(D.F['pa'][s['fs']:s['fs'] + s['n'], 0]) > 0.5
    st = np.asarray(D.S['s'][s['ss']:s['ss'] + s['nseg']], np.int64); du = np.asarray(D.S['dur'][s['ss']:s['ss'] + s['nseg']], np.int64)
    dn = np.linalg.norm(np.asarray(D.S['fine'][s['ss']:s['ss'] + s['nseg'], :3], np.float64), axis=1)
    return P, vad, sil_mask(vad), st, du, dn


def tok_silent(sil, st, du, n, thr=0.8):
    """silent / voiced token flags: share of the token frames [s, s + dur) inside silence runs (>= 0.8 -> silent; else voiced)"""
    sh = np.array([sil[a:min(a + d, n)].mean() if a < n else np.nan for a, d in zip(st, du)])
    return sh >= thr, sh < thr


def nonoverlap_crops(P, sil, n):
    return [(P[a:a + RL.NFR], sil[a:a + RL.NFR]) for a in range(0, n - RL.NFR + 1, RL.NFR)]


def stats_of(S, crops):
    R = torch.as_tensor(np.stack([c[0] for c in crops]), dtype=torch.float64); M = torch.as_tensor(np.stack([c[1] for c in crops]))
    with torch.no_grad(): return {k: v.numpy().copy() for k, v in S.stats(R, M).items()}


def pool_stats(S, items):
    """reference-pool statistics of a list of span records (non-overlapping crops of every span + SIL_TOK over all segments)"""
    crops = [c for it in items for c in it['crops']]; o = stats_of(S, crops)
    dn = np.concatenate([it['dn'] for it in items]); sl = np.concatenate([it['silent'] for it in items]); vo = np.concatenate([it['voiced'] for it in items])
    o['SIL_TOK'] = np.array([np.log(dn[sl].mean() / dn[vo].mean())]); return o, len(crops)


def load_items():
    D, ids = fit_spans(); items = []
    for j in ids:
        P, vad, sil, st, du, dn = span_real(D, j); n = len(P); silent, voiced = tok_silent(sil, st, du, n)
        items.append(dict(j=j, unit=D.spans[j]['unit'], n=n, P=P, sil=sil, st=st, du=du, dn=dn, silent=silent, voiced=voiced, crops=nonoverlap_crops(P, sil, n)))
    return D, items


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--stage', default='D'); ap.add_argument('--ncrop', type=int, default=256)
    ap.add_argument('--ntokwin', type=int, default=32); ap.add_argument('--toklen', type=int, default=32); a = ap.parse_args(); t0 = time.time()
    S = RL.Stats('cpu'); D, items = load_items(); units = sorted({it['unit'] for it in items}); assert len(units) == 202
    if a.cmd == 'ref':
        o, nc = pool_stats(S, items)
        p = K.TR / 'ref/RR_REF_main.npz'; np.savez(p, **o, n_crops=np.int64(nc), n_spans=np.int64(len(items)), fit=np.asarray(P3.FIT), P20=np.float64(RL.P20))
        rng = np.random.default_rng(K.BHALF_SEED); perm = rng.permutation(units); half = dict(A=sorted(perm[:101].tolist()), B=sorted(perm[101:].tolist()), seed=K.BHALF_SEED,
                                                                                                rule='stage-D / stage-G early-stop halves of the 202 fit videos (A trains, B selects)')
        K.dump(half, K.TR / 'ref/HALVES.json')
        K.log('ref', p, K.fmd5(p), 'crops', nc, {k: np.round(v, 4).tolist() for k, v in o.items()})
        return
    # ---- null
    N = a.ncrop if a.stage == 'G' else 256; rng = np.random.default_rng(K.NULL_SEED); bu = {}
    for it in items: bu.setdefault(it['unit'], []).append(it)
    DEL = {j: [] for j in RL.TERMS + ('SIL_TOK',)}
    for r in range(K.NULL_R):
        perm = rng.permutation(units); Ah = set(perm[:101]); Bh = [u for u in perm[101:]]
        refA, _ = pool_stats(S, [it for u in Ah for it in bu[u]])
        Bitems = [it for u in Bh for it in bu[u]]
        cand = [(i, k) for i, it in enumerate(Bitems) for k in range(len(it['st'])) if it['st'][k] + RL.NFR <= it['n']]
        pick = rng.choice(len(cand), N, replace=False)
        crops = [(Bitems[cand[c][0]]['P'][Bitems[cand[c][0]]['st'][cand[c][1]]:Bitems[cand[c][0]]['st'][cand[c][1]] + RL.NFR],
                  Bitems[cand[c][0]]['sil'][Bitems[cand[c][0]]['st'][cand[c][1]]:Bitems[cand[c][0]]['st'][cand[c][1]] + RL.NFR]) for c in pick]
        sB = stats_of(S, crops)
        tc = [(i, k) for i, it in enumerate(Bitems) for k in range(len(it['st']) - a.toklen + 1)]; tp = rng.choice(len(tc), a.ntokwin, replace=False)
        dn = np.concatenate([Bitems[tc[c][0]]['dn'][tc[c][1]:tc[c][1] + a.toklen] for c in tp]); sl = np.concatenate([Bitems[tc[c][0]]['silent'][tc[c][1]:tc[c][1] + a.toklen] for c in tp])
        vo = np.concatenate([Bitems[tc[c][0]]['voiced'][tc[c][1]:tc[c][1] + a.toklen] for c in tp])
        sB['SIL_TOK'] = np.array([np.log(dn[sl].mean() / dn[vo].mean())]) if sl.any() and vo.any() else np.array([np.nan])
        for j in DEL: DEL[j].append(sB[j] - refA[j])
        if r % 10 == 9: K.log('null', a.stage, r + 1, round(time.time() - t0, 1), 's')
    out = {}
    for j, v in DEL.items():
        V = np.stack(v); out[f'{j}__m'] = np.nanmean(V, 0); out[f'{j}__s'] = np.nanstd(V, 0, ddof=1); out[f'{j}__D'] = V; out[f'{j}__nfinite'] = np.isfinite(V).sum(0)
    ok = all(np.all(np.isfinite(out[f'{j}__s'])) and np.all(out[f'{j}__s'] > 0) for j in DEL)
    p = K.TR / f'ref/RR_NULL_{a.stage}.npz'; np.savez(p, **out, ncrop=np.int64(N), ntokwin=np.int64(a.ntokwin), toklen=np.int64(a.toklen), R=np.int64(K.NULL_R), seed=np.int64(K.NULL_SEED),
                                                     fit=np.asarray(P3.FIT))
    g = dict(gate='G-RR-NULL', stage=a.stage, ncrop=N, file=str(p), md5=K.fmd5(p), s_finite_positive=bool(ok), fit_splits_only=bool(tuple(P3.FIT) == (0, 1, 2, 3, 4, 5, 6)),
             PASS=bool(ok and tuple(P3.FIT) == (0, 1, 2, 3, 4, 5, 6)), s={j: np.round(out[f'{j}__s'], 5).tolist() for j in DEL}, m={j: np.round(out[f'{j}__m'], 5).tolist() for j in DEL},
             secs=round(time.time() - t0, 1))
    K.dump(g, K.TR / f'gates/G-RR-NULL_{a.stage}.json'); K.log('G-RR-NULL', a.stage, g['PASS'], p, g['md5'])


if __name__ == '__main__':
    main()
