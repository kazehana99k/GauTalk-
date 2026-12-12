#!/usr/bin/env python3
"""STEP SEM-FEAT part 1: CPU only, no LLM, no motion.
  sentences of every cache unit (split 0-8; punctuation / pause >= 1.0 s / max 40 words), lexicon flags L (17 CATS, [on, off + 0.2 s]),
  Qwen3 L18 PCA16 track D (SG A1 per-dim standardised PCA fit on split 0-6 words, divided by sqrt(eigenvalue)), has_word, sentence-index track.
Writes feats/part_L.npy (uint8 [N,17]), feats/<data file> (float16 [N,16]), feats/part_hw.npy (uint8 [N]), feats/part_sent.npy (int32 [N], -1 = none),
       feats/sentences.npz, feats/sentences_text.json, feats/qwen_pca16.npz, out/text.json.
Opens only the 258 cache units."""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/sg/p3/sem/scripts/sem_text.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import os, sys, json, time, re, hashlib
os.environ.setdefault('OMP_NUM_THREADS', '8')
from pathlib import Path
import numpy as np
J = Path ( _gtpaths.src('J') )
pass
from gtlib.sg import sg_harness as SH                                                                    # noqa: E402  (SG harness)
HERE = Path(_SRC).resolve().parent; ROOT = HERE.parent; FE = ROOT / 'feats'; OUT = ROOT / 'out'
pass
from gtlib.ob import os_common as O                                                                 # noqa: E402  (byte-identical copy of audit os_common.py)
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
amd5 = lambda a : hashlib . md5 ( np . ascontiguousarray ( a ) . tobytes ( ) ) . hexdigest ( )
pass
for f, m in (('SG_PHASE3_CRITERION.md', 'c3e729593a856112b9d52d1c04393137'), ('SG_PHASE3_SEM_ADDENDUM.md', '5544f46298113c4eae820a8ddb3fdd1b')):
    pass
M13 = Path(_gtpaths.src('HDD/.scratch_r91/m13')); FPS = 25
PAUSE = 1.0; MAXW = 40; MINP = 3; LAG = 0.2; MINPROB = 0.5; K = 16; FIT = (0, 1, 2, 3, 4, 5, 6)
END_RE = re.compile(r'[.?!]["\')\]]*$'); CL_RE = re.compile(r'[,;:]["\')\]]*$')
t0 = time.time()
log = lambda *a: print('%6.0fs' % (time.time() - t0), *a, flush=True)
REF_PCA = J / 'sg/harness/feats' / _gtpaths.fname('text_pca'); OUT_D = FE / _gtpaths.fname('text_part_d')   # set by the caller


def split_long(i0, i1, words, on, off):
    """recursive halving of sentence word range [i0, i1] (inclusive) until <= MAXW words; returns list of (a, b, rule_of_end_of_a_piece)"""
    if i1 - i0 + 1 <= MAXW: return [(i0, i1)]
    cand = np.arange(i0 + MINP - 1, i1 - MINP + 1)                       # boundary after word k
    gap = on[cand + 1] - off[cand]; mid = (i0 + i1) / 2
    pref = np.array([bool(CL_RE.search(words[k].strip())) for k in cand])
    pool = cand[pref] if pref.any() else cand; g = gap[pref] if pref.any() else gap
    best = np.flatnonzero(g == g.max()); k = int(pool[best[np.argmin(np.abs(pool[best] - mid))]])
    return split_long(i0, k, words, on, off) + split_long(k + 1, i1, words, on, off)


def sentences(words, on, off, toks):
    n = len(words); out = []; s = 0
    for i in range(n):
        last = i == n - 1
        if last: rule = 'eof'
        elif END_RE.search(words[i].strip()): rule = 'punct'
        elif on[i + 1] - off[i] >= PAUSE: rule = 'pause'
        else: continue
        pieces = split_long(s, i, words, on, off)
        for k, (a, b) in enumerate(pieces):
            r = rule if k == len(pieces) - 1 else 'len'
            if any(toks[a:b + 1]): out.append((a, b, r))
        s = i + 1
    return out


def main():
    D = SH.OC.Data(); spans = D.spans; units = sorted(set(s['unit'] for s in spans)); split_of = lambda u: int(u.split('_')[1]) % 10
    assert all(split_of(u) <= 8 for u in units) and len(units) == 258
    N = int(sum(s['n'] for s in spans)); assert N == 1253655
    # ------------------------------------------------------------ pass 1: words, tags, sentences, alignment, PCA accumulation
    UW = {}; cnt = 0; s1v = np.zeros(2560); s2v = np.zeros((2560, 2560)); align_max = 0.0
    for u in units:
        W = json.load(open(M13 / 'asr_snapped' / f'{u}.json'))['words']
        raw = [w['word'] for w in W]; toks, C, sid, pos, isq = O.tag_words(raw)
        on = np.array([w['start'] for w in W], float); off = np.array([w['end'] for w in W], float); pr = np.array([w.get('prob', 1.0) for w in W], float)
        z = np.load(M13 / 'qwen' / f'{u}.npz'); qw = [str(x) for x in z['word']]
        assert len(qw) == len(raw) and all(a.strip() == b.strip() for a, b in zip(qw, raw)), f'qwen / asr_snapped word mismatch in {u}'
        if len(raw): align_max = max(align_max, float(np.max(np.abs(z['start'] - on))))
        if split_of(u) in FIT:
            f = z['feat'][pr >= MINPROB].astype(np.float64); assert np.isfinite(f).all(), u
            cnt += len(f); s1v += f.sum(0); s2v += f.T @ f
        UW[u] = dict(raw=raw, toks=toks, C=C, on=on, off=off, pr=pr, sent=sentences(raw, on, off, [bool(t) for t in toks]))
    mu = s1v / cnt; cov = s2v / cnt - np.outer(mu, mu); sdq = np.sqrt(np.maximum(np.diag(cov), 1e-12))
    corr = cov / np.outer(sdq, sdq); ev_, evec = np.linalg.eigh(corr); order = np.argsort(ev_)[::-1][:K]
    PC = evec[:, order] / sdq[:, None]; eig = ev_[order]; var_share = float(eig.sum() / ev_.sum())
    log('PCA fit words', cnt, 'var share top16 %.4f' % var_share)
    ref = np.load(REF_PCA)
    mu_diff = float(np.abs(ref['mu'].astype(np.float64) - mu).max())
    a = PC / np.linalg.norm(PC, axis=0); b = ref['pc'].astype(np.float64); b = b / np.linalg.norm(b, axis=0); cosv = np.abs((a * b).sum(0))
    pca_chk = dict(n_fit_words=int(cnt), var_share_top16=var_share, mu_maxabs_vs_sg_harness=mu_diff, abs_cos_vs_sg_harness=cosv.tolist(),
                   eig_vs_sg_harness_maxrel=float(np.abs(ref['eig'] - eig).max() / eig.min()), pass_=bool(mu_diff < 1e-3 and cosv.min() >= 0.999))
    log('PCA check', {k: v for k, v in pca_chk.items() if k != 'abs_cos_vs_sg_harness'}, 'min cos %.6f' % cosv.min())
    scale = 1.0 / np.sqrt(eig)
    np.savez(FE / 'qwen_pca16.npz', mu=mu.astype(np.float32), pc=PC.astype(np.float32), eig=eig, scale=scale, n_fit=cnt)
    # ------------------------------------------------------------ pass 2: unit tracks -> cache frames
    L_all = np.zeros((N, 17), np.uint8); D_all = np.zeros((N, K), np.float16); HW = np.zeros(N, np.uint8); SI = np.full(N, -1, np.int32)
    ST = {k: [] for k in ('unit_i', 'split', 'w0', 'w1', 'on', 'off', 'f0', 'f1', 'rule', 'nw', 'ntok', 'cats_any')}; TXT = []
    Dfit_sum = np.zeros(K); Dfit_sq = np.zeros(K); Dfit_n = 0
    spans_of = {u: [s for s in spans if s['unit'] == u] for u in units}; RULES = ['punct', 'pause', 'len', 'eof']; g0 = 0
    for ui, u in enumerate(units):
        w = UW[u]; n = len(w['raw'])
        Lu = max([s['a'] + s['n'] for s in spans_of[u]] + [int(round((x + LAG) * FPS)) + 2 for x in w['off']])
        z = np.load(M13 / 'qwen' / f'{u}.npz'); proj = (((z['feat'].astype(np.float64) - mu) @ PC) * scale).astype(np.float32)
        TL = np.zeros((Lu, 17), np.uint8); TD = np.zeros((Lu, K), np.float32); TH = np.zeros(Lu, np.uint8); TS = np.full(Lu, -1, np.int32)
        keep = (w['pr'] >= MINPROB) & np.array([bool(t) for t in w['toks']])
        if split_of(u) in FIT:
            pk = proj[w['pr'] >= MINPROB]; Dfit_sum += pk.sum(0); Dfit_sq += (pk.astype(np.float64) ** 2).sum(0); Dfit_n += len(pk)
        for i in np.flatnonzero(keep):
            s = int(round(w['on'][i] * FPS)); eL = max(int(round((w['off'][i] + LAG) * FPS)), s + 1); eD = max(int(round(w['off'][i] * FPS)), s + 1)
            TL[s:eL] |= w['C'][i].astype(np.uint8); TD[s:eD] = proj[i]; TH[s:eD] = 1
        for k, (a_, b_, r) in enumerate(w['sent']):
            f0 = int(round(w['on'][a_] * FPS)); f1 = max(int(round((w['off'][b_] + LAG) * FPS)), f0 + 1)
            TS[f0:f1] = g0 + k
            kk = np.arange(a_, b_ + 1); kk = kk[keep[kk]]
            ST['unit_i'].append(ui); ST['split'].append(split_of(u)); ST['w0'].append(a_); ST['w1'].append(b_ + 1); ST['on'].append(w['on'][a_]); ST['off'].append(w['off'][b_])
            ST['f0'].append(f0); ST['f1'].append(f1); ST['rule'].append(RULES.index(r)); ST['nw'].append(b_ - a_ + 1); ST['ntok'].append(int(sum(bool(t) for t in w['toks'][a_:b_ + 1])))
            ST['cats_any'].append(w['C'][kk].any(0) if len(kk) else np.zeros(17, bool))
            TXT.append(' '.join(x.strip() for x in w['raw'][a_:b_ + 1]))
        g0 += len(w['sent'])
        for s in spans_of[u]:
            a_, n_, fs = s['a'], s['n'], s['fs']; assert a_ + n_ <= Lu
            L_all[fs:fs + n_] = TL[a_:a_ + n_]; D_all[fs:fs + n_] = TD[a_:a_ + n_]; HW[fs:fs + n_] = TH[a_:a_ + n_]; SI[fs:fs + n_] = TS[a_:a_ + n_]
        if ui % 40 == 0: log('unit', ui, u, 'sentences so far', g0)
    STn = {k: np.asarray(v) for k, v in ST.items()}; STn['units'] = np.array(units)
    np.savez(FE / 'sentences.npz', **STn)
    json.dump(dict(units=units, text=TXT, rules=RULES, cats=O.CATS), open(FE / 'sentences_text.json', 'w'))
    np.save(FE / 'part_L.npy', L_all); np.save(OUT_D, D_all); np.save(FE / 'part_hw.npy', HW); np.save(FE / 'part_sent.npy', SI)
    Dvar = (Dfit_sq / Dfit_n - (Dfit_sum / Dfit_n) ** 2)
    nw = STn['nw']; sp = STn['split']
    info = dict(plan='PLAN_semfeat.txt 8b16ad51', script_md5=fmd5(__file__), os_common_md5=fmd5(O.__file__), n_units=len(units), N=N,
                n_sentences=int(len(nw)), sentences_by_split={int(k): int((sp == k).sum()) for k in range(9)},
                words_per_sentence=dict(mean=float(nw.mean()), p10=float(np.percentile(nw, 10)), p50=float(np.percentile(nw, 50)), p90=float(np.percentile(nw, 90)), max=int(nw.max())),
                end_rule_share={r: float((STn['rule'] == i).mean()) for i, r in enumerate(RULES)},
                align_max_abs_start_diff_qwen_vs_snapped=align_max, pca=pca_chk, D_fit_word_var=Dvar.tolist(), D_fit_word_mean=(Dfit_sum / Dfit_n).tolist(),
                frames_with_sentence=float((SI >= 0).mean()), frames_with_word=float(HW.mean()),
                md5=dict(part_L=amd5(L_all), part_D=amd5(D_all), part_hw=amd5(HW), part_sent=amd5(SI)), secs=time.time() - t0)
    json.dump(info, open(OUT / 'text.json', 'w'), indent=1)
    log('done', json.dumps({k: info[k] for k in ('n_sentences', 'words_per_sentence', 'end_rule_share', 'frames_with_sentence', 'frames_with_word')}))


if __name__ == '__main__':
    main()
