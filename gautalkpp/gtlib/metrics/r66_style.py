#!/usr/bin/env python3
"""r66 style readout.  CPU, one thread, python -I -B through
scripts/train/r66_launch.sh (R66_DEV=cpu).  r50_lib.py (14f58fcc) and r50_stats.py (06650f97) are imported unchanged; the r50 inputs are
md5-checked.  Two readings, three groups each (AMP 风格的幅度成分, NONAMP 风格中幅度以外的成分, ALL 整体风格):
  (a) classifier MRR - made from the r58 statements (gen_rows / real_rows / mrr / build statements): part A = the r50 22-class classifier
      (FEAT_R50.npz rows + this lane's rows; fitted on the src-0 rows only); B / POOL = r58's 27-class classifier (ft_tr real windows of the 22 + of the 5 B
      persons).  Per person: MRR of the true speaker over every window of every stream.
  (b) distance to the person's own TEST recording - dist_arm() is copied text (== r50_stats.step2 /
      edist_rows statements): windows standardised with the r50 classifier's training mean / SD (Clf Z), energy distance (r50_stats.edist) of the person's
      generated windows to every person's real TEST windows; Delta_i = distance to the own TEST windows - mean distance to the other 21; own rank.
      Part A only (22 persons): no registered way exists for the B persons.
Arms: the six arms with the semantic input on (r66_common.ON).  Pairs a - b: r66_common.PAIRS, value = mean over persons of the per-person difference.
2 x 2 (PLAN 5.5): cells OLD_U / OLD_B / NEW_U / NEW_B, recipe effects NEW_U - OLD_U and NEW_B - OLD_B, bound effects OLD_B - OLD_U and NEW_B - NEW_U,
interaction = (NEW_B - OLD_B) - (NEW_U - OLD_U), total = NEW_B - OLD_U; PT_U / PT_B and PT_B - PT_U.  Strata of part A: S13 / S9 (PLAN 5.6) and R9 / U13
.  Person bootstrap B 10000, 95% percentile, uncorrected;
one resampling per (reading, person set), written here once:
   MRR  A 58101, B 58102, POOL 58103 (as r58, so the old arms' intervals are r58's);  MRR strata S13 66101, S9 66102, R9 66103, U13 66104 (new)
   dist A 62101, S13 62102, S9 62103 (as r58);  dist strata R9 66105, U13 66106 (new)
   index matrix = default_rng(seed).integers(0, n, size=(10000, n)), n = number of persons of the comparison.
Missing streams (PLAN 4): a person without a usable stream of an arm is left out of every comparison that needs that arm (n and the names are recorded
per comparison; the index matrix is then drawn with the same seed for the smaller n).
  port     G-YPORT66 -> gates/read_G-YPORT66.json (pass flags, counts, largest differences; no reading): (1) r50_stats.Clf refit -> SCORES_R50.npz;
           (2) per-person MRR of the r58 streams F_G30 / PT_G30 (and the real TEST windows, the arm means / intervals, F_G30 - PT_G30) == R58_STYLE.json
           (A 22 classes; B, POOL 27 classes); (3) distance: (3a) FEAT_R50's FTSF / PT rows -> Delta, rank, matrix == r65 STYLE_R65.json; (3b) the r48
           streams C_OL / C_CLF recomputed here -> Delta, rank, set means / intervals, C_CLF - C_OL == r62 R62_STYLE.json (and their per-person MRR)
  selftest the computing code of `read` with stand-in streams (FB -> F_G30, R -> PT_G30, RB -> F_G30, PTB -> PT_G30; stream 0 only) and once more with one
           person's R / RB rows removed (the missing-stream path); writes gates/read_SELFTEST-STYLE66.json (true / false only)
  status   which streams `read` would use / leave out now (names and counts only)
  inputs   reads no stream: writes the absolute paths (sandbox spelling) of every input file `read` opens to RT/r66_recipefix/read_tmp/INPUTS_r66_style.txt
  read [code list name in out/, default CODE_R66_READ.md5]
           ONCE, after r66.CODE.READ / r66.GATES.READ / r66.SAMPLES / r66.TRAIN / r66.GEN / / -> out/R66_STYLE.json +
           RT/r66_recipefix/style/FEAT_R66.npz.  flags.style = red flag 2 (AMP); descriptive.style_nonamp / style_all: the same pair on NONAMP / ALL with
           the same bound, descriptive only (not red flags), the distance reading of the pair beside them.
No reading is printed."""
from gtlib import paths as _gtpaths                                                        # 根目录来自命令行（--data_root 等）；收进 gtlib 时由 r66_recipefix/scripts/read/r66_style.py 改写
import os, sys
sys.dont_write_bytecode = True
from gtlib.metrics import r66_common as K                                                                    # noqa: E402  (pure python; not edited by this file)
K.check_env('r66_style')
os.environ['R50_THREADS'] = os.environ.get('OMP_NUM_THREADS', '1')
from gtlib.metrics import r50_lib as L                                                                       # noqa: E402  (read-only import)
from gtlib.metrics import r50_stats as S                                                                     # noqa: E402  (read-only import)
import json, time, pickle                                                                 # noqa: E402
from pathlib import Path                                                                  # noqa: E402
import numpy as np                                                                        # noqa: E402
J = K.J; RT = K.RT; C66 = K.C66; D66 = K.D66; C58 = K.C58; D58 = K.D58
fmd5 = K.fmd5; log = L.log
PB = tuple(K.PB); ARMS = tuple(K.ON); NP = 22; NC = NP + len(PB); B = S.B; assert B == 10000
G3 = ('AMP', 'NONAMP', 'ALL'); GZH = dict(AMP='风格的幅度成分', NONAMP='风格中幅度以外的成分', ALL='整体风格'); DELTA_NI = 0.12
SEED_MRR = dict(A=58101, B=58102, POOL=58103, S13=66101, S9=66102, R9=66103, U13=66104); SEED_DIST = dict(A=62101, S13=62102, S9=62103, R9=66105, U13=66106)
R9 = tuple(p for p in K.P22 if p in K.RAISED9); U13 = tuple(K.UNRAISED13); assert len(R9) == 9 and len(U13) == 13 and sorted(R9 + U13) == sorted(K.P22)
INPF = D66 / 'read_tmp' / 'INPUTS_r66_style.txt'
CELLS = {c: v[0] for c, v in K.CELLS.items()}; assert list(CELLS) == ['OLD_U', 'OLD_B', 'NEW_U', 'NEW_B'] and all(a in ARMS for a in CELLS.values())
PT_CELLS = dict(PT_U='PT_G30', PT_B='PTB_G30')
EFFECTS = dict(recipe_U=('NEW_U', 'OLD_U'), recipe_B=('NEW_B', 'OLD_B'), bound_OLD=('OLD_B', 'OLD_U'), bound_NEW=('NEW_B', 'NEW_U'), total=('NEW_B', 'OLD_U'))
FEATF = D66 / 'style/FEAT_R66.npz'; GATEF = K.GATES / 'read_G-YPORT66.json'; SELFF = K.GATES / 'read_SELFTEST-STYLE66.json'
R62F = J / 'r62_ftadjust/out/R62_STYLE.json'; R65F = J / 'r65_ownref/out/STYLE_R65.json'
BOUNDED = tuple(a for a in K.ARMS if K.ARMS[a][1].endswith('_B'))
_IDX = {}


def IDX(seed, n):
    if (seed, n) not in _IDX: _IDX[(seed, n)] = np.random.default_rng(seed).integers(0, n, size=(B, n))
    return _IDX[(seed, n)]




def load_feat():
    z = np.load(L.OUT / 'FEAT_R50.npz'); return {k: z[k] for k in z.files}


def port_scores(CL, FEAT, n_old):
    """refit probabilities of the old rows (float32) == SCORES_R50.npz bit for bit; row identity columns equal"""
    z = np.load(L.OUT / 'SCORES_R50.npz'); rec = {}
    for g in S.ALL_G:
        a = CL.m[g]['P'][:n_old].astype(np.float32); b = z[f'P_{g}']
        rec[g] = dict(equal=bool(a.shape == b.shape and a.tobytes() == b.tobytes()), max_abs=float(np.abs(a.astype(np.float64) - b.astype(np.float64)).max()) if a.shape == b.shape else None)
    meta = all(np.array_equal(FEAT[k][:n_old], z[k]) for k in ('src', 'person', 'arm', 'stream'))
    return dict(PASS=bool(meta and all(v['equal'] for v in rec.values())), groups=rec, meta_equal=bool(meta), ref=str(L.OUT / 'SCORES_R50.npz'), ref_md5=fmd5(L.OUT / 'SCORES_R50.npz'))


def shard(p):
    if p not in PB: return L.shard(p)
    d = pickle.load(open(K.shard('B', p), 'rb')); assert d['person'] == p; return d


def part_of(p): return 'B' if p in PB else 'A'


def afile(p, a): return K.afile(part_of(p), p, a)


def gen_rows(P, pidx, W, S0, arm_index, fmap=afile, max_streams=None, skip=()):
    """window features of the arms on every person's TEST pieces (a (person, arm) in `skip` is left out)"""
    rows = []; mx = {}; files = {}
    for p in P:
        d = shard(p); te = L.pieces(d, 'test'); te_n = [int(s['n']) for s in te]; o = np.r_[0, np.cumsum(te_n)]
        PA = [s['frames']['pa'] for s in te]; WD = [L.words_piece(s) for s in te]; mx[p] = {}; files[p] = {}
        for a in arm_index:
            if (p, a) in skip: continue
            f = fmap(p, a); z = np.load(f); assert [int(t) for t in z['T']] == te_n, (p, a)
            rot = z['rot'].astype(np.float64); nd = int(z['nd']); seed = np.arange(len(rot)) // nd; files[p][a] = str(f)
            if not np.isfinite(rot).all(): raise SystemExit(f'r66_style: non-finite rotation in {f}')
            mx[p][a] = [float(np.abs(rot[j]).max()) for j in range(len(rot))]
            for j in range(len(rot) if max_streams is None else min(len(rot), max_streams)):
                for k in range(len(te)):
                    F, sw, st = L.stream_feats(rot[j, o[k]:o[k + 1]], PA[k], WD[k], W, S0)
                    rows.append((F, np.c_[np.full(len(F), 2), np.full(len(F), pidx[p]), np.full(len(F), arm_index[a]), np.full(len(F), j), np.full(len(F), int(seed[j])),
                                          np.full(len(F), k), st]))
        log('feat', p, 'done')
    if not rows: return np.zeros((0, len(L.ALLF))), np.zeros((0, 7), np.int64), mx, files
    F = np.concatenate([r[0] for r in rows]); Mt = np.concatenate([r[1] for r in rows]).astype(np.int64)
    return F, Mt, mx, files


def real_rows(P, pidx, W, S0):
    """ft_tr (src 0) and TEST (src 1) real windows of the B persons"""
    rows = []
    for p in P:
        d = shard(p)
        for src, role in ((0, 'ft_tr'), (1, 'test')):
            for k, s in enumerate(L.pieces(d, role)):
                F, sw, st = L.stream_feats(s['frames']['pose'][:, :3], s['frames']['pa'], L.words_piece(s), W, S0)
                rows.append((F, np.c_[np.full(len(F), src), np.full(len(F), pidx[p]), np.full(len(F), -1), np.full(len(F), -1), np.full(len(F), -1), np.full(len(F), k), st]))
    F = np.concatenate([r[0] for r in rows]); Mt = np.concatenate([r[1] for r in rows]).astype(np.int64)
    return F, Mt


COLS7 = (('src', 0), ('person', 1), ('arm', 2), ('stream', 3), ('seed', 4), ('piece', 5), ('start', 6))


def build(FEAT, tune, armsA, armsB, fmap=afile, max_streams=None, skip=()):
    """r58_style.build statements -> the 22-class matrix XA (FEAT_R50 rows + the A rows of armsA) and the 27-class matrix X27 (r50 real rows of the 22, the B
    persons' real rows, the A and B rows of armsB)"""
    W = int(tune['W_star']); S0 = float(tune['S0'][str(W)]); P22 = [str(x) for x in FEAT['persons']]; assert P22 == L.persons() == list(K.P22)
    pidx22 = {p: i for i, p in enumerate(P22)}; pidx27 = dict(pidx22, **{p: NP + i for i, p in enumerate(PB)})
    arms0 = [str(a) for a in FEAT['arms']]; names = list(armsA) + [a for a in armsB if a not in armsA]; assert not any(a in arms0 for a in names)
    code = {a: len(arms0) + i for i, a in enumerate(names)}
    FA, MA, mxA, flA = gen_rows(P22, pidx22, W, S0, {a: code[a] for a in armsA}, fmap, max_streams, skip)
    FB, MB, mxB, flB = gen_rows(list(PB), pidx27, W, S0, {a: code[a] for a in armsB}, fmap, max_streams, skip)
    FR, MR = real_rows(list(PB), pidx27, W, S0)
    return assemble(FEAT, dict(W=W, S0=S0, P22=P22, P27=P22 + list(PB), code=code, armsA=list(armsA), armsB=list(armsB), FA=FA, MA=MA, FB=FB, MB=MB, FR=FR, MR=MR,
                               mx={**mxA, **mxB}, files={**flA, **flB}))


def assemble(FEAT, bd):
    arms0 = [str(a) for a in FEAT['arms']]; FA, MA, FB, MB, FR, MR = (bd[k] for k in ('FA', 'MA', 'FB', 'MB', 'FR', 'MR'))
    XA = dict(FEAT); XA['F'] = np.concatenate([FEAT['F'], FA]); XA['arms'] = np.array(arms0 + list(bd['code']))
    for k, c in COLS7: XA[k] = np.concatenate([FEAT[k], MA[:, c]])
    keep = FEAT['src'] != 2; inB = np.isin(MA[:, 2], [bd['code'][a] for a in bd['armsB']])
    X27 = dict(F=np.concatenate([FEAT['F'][keep], FR, FA[inB], FB]))
    for k, c in COLS7: X27[k] = np.concatenate([FEAT[k][keep], MR[:, c], MA[inB, c], MB[:, c]])
    bd.update(XA=XA, X27=X27, n_old=len(FEAT['F'])); return bd


def mrr(CL, X, arm_codes, n):
    """per group: per-person MRR / top-1 / window count over every window of every stream for each arm (src 2, arm code) and the real TEST windows (src 1)
    (a person without windows of an arm gets NaN)"""
    out = {}
    for g in G3:
        out[g] = {}; te = X['src'] == 1; s = S.window_scores(CL.m[g]['P'][te], X['person'][te])
        out[g]['REAL_TEST'] = dict(rr=S.pmeans(s['rr'], X['person'][te], n)[0], top=S.pmeans(s['top'], X['person'][te], n)[0], n=S.pmeans(s['rr'], X['person'][te], n)[1])
        for a, c in arm_codes.items():
            r = (X['src'] == 2) & (X['arm'] == c); y = X['person'][r]
            if not r.any(): out[g][a] = dict(rr=np.full(n, np.nan), top=np.full(n, np.nan), n=np.zeros(n, np.int64)); continue
            s = S.window_scores(CL.m[g]['P'][r], y)
            out[g][a] = dict(rr=S.pmeans(s['rr'], y, n)[0], top=S.pmeans(s['top'], y, n)[0], n=S.pmeans(s['rr'], y, n)[1])
    return out


def dist_arm(CL, X, code, g):
    """energy distance of the person's generated windows to every person's real TEST windows (as in r50_stats.step2)"""
    te = X['src'] == 1; yte = X['person'][te]; Z = CL.m[g]['Z']; Zte = Z[te]; Y = [Zte[yte == j] for j in range(NP)]
    r = (X['src'] == 2) & (X['arm'] == code); Zs, ys = Z[r], X['person'][r]; M = np.full((NP, NP), np.nan)
    for i in range(NP):
        Xi = Zs[ys == i]
        if len(Xi) < 2: continue
        for j in range(NP): M[i, j] = S.edist(Xi, Y[j])
    rk = np.array([1 + int((M[i, np.arange(NP) != i] < M[i, i]).sum()) if np.isfinite(M[i, i]) else np.nan for i in range(NP)])
    dl = np.array([M[i, i] - np.nanmean(M[i, np.arange(NP) != i]) if np.isfinite(M[i, i]) else np.nan for i in range(NP)])
    return M, rk, dl


def stat(d, pix, seed, names, pp=True):
    """mean over the persons pix of a per-person quantity d (persons with a non-finite value are left out and named), person bootstrap of the given seed
    (est = d.mean(), ci95 = S.ci(S.boot_mean(d, idx)), p = S.p2)"""
    d = np.asarray(d, float)[pix]; ok = np.isfinite(d); used = [names[i] for i, o in zip(pix, ok) if o]; out_ = [names[i] for i, o in zip(pix, ok) if not o]; d = d[ok]
    if len(d) < 2: return dict(est=None, ci95=[None, None], p=None, n=int(len(d)), persons_left_out=out_)
    bs = S.boot_mean(d, IDX(seed, len(d)))
    r = dict(est=float(d.mean()), ci95=S.ci(bs), p=S.p2(bs), n_gt0=int((d > 0).sum()), n_lt0=int((d < 0).sum()), n=int(len(d)), persons_left_out=out_)
    if pp: r['per_person'] = {nm: float(v) for nm, v in zip(used, d)}
    return r


def block(V, pix, seed, names, arms=ARMS, pairs=K.PAIRS, real=None, top=None):
    """V {arm: per-person values over the index space of `names`} on the persons pix: arm means, pairs a - b, the 2 x 2 and the PT cells"""
    out = dict(n_persons=len(pix), persons=[names[i] for i in pix], boot_seed=seed, arms={}, pairs={}, twoxtwo={}, pt={})
    for a in ((real,) if real else ()) + tuple(arms):
        out['arms'][a] = stat(V[a], pix, seed, names)
        if top is not None:
            t = np.asarray(top[a], float)[pix]; t = t[np.isfinite(t)]; out['arms'][a]['top1'] = float(np.mean(t)) if len(t) else None
    for x, y in pairs: out['pairs'][f'{x}-{y}'] = stat(np.asarray(V[x], float) - np.asarray(V[y], float), pix, seed, names)
    if all(a in V for a in CELLS.values()):
        e = {nm: np.asarray(V[CELLS[x]], float) - np.asarray(V[CELLS[y]], float) for nm, (x, y) in EFFECTS.items()}; e['interaction'] = e['recipe_B'] - e['recipe_U']
        out['twoxtwo'] = dict(cells={c: dict(arm=a, **stat(V[a], pix, seed, names, pp=False)) for c, a in CELLS.items()}, effects={nm: stat(d, pix, seed, names) for nm, d in e.items()})
    if all(a in V for a in PT_CELLS.values()):
        out['pt'] = dict(cells={c: dict(arm=a, **stat(V[a], pix, seed, names, pp=False)) for c, a in PT_CELLS.items()},
                         effects=dict(bound_PT=stat(np.asarray(V['PTB_G30'], float) - np.asarray(V['PT_G30'], float), pix, seed, names)))
    return out


def analyse(bd, tune, arms=ARMS, pairs=K.PAIRS, dist_arms=None):
    """-> results {mrr: {A, S13, S9, R9, U13, B, POOL: {group: block}}, dist: {A, S13, S9, R9, U13: {group: block}}, rank: {group: {arm: ...}}}, the
    in-memory port record, raw tables"""
    CLA = S.Clf(bd['XA'], tune); pc = port_scores(CLA, bd['XA'], bd['n_old'])
    if not pc['PASS']: raise SystemExit('r66_style: the 22-class classifier on the extended matrix does not reproduce SCORES_R50 on the old rows; nothing is written')
    code = bd['code']; names = bd['P27']; MA = mrr(CLA, bd['XA'], {a: code[a] for a in bd['armsA']}, NP)
    CL27 = S.Clf(bd['X27'], tune); M27 = mrr(CL27, bd['X27'], {a: code[a] for a in bd['armsB']}, NC)
    pA = list(range(NP)); p13 = [names.index(p) for p in K.P13]; p9 = [names.index(p) for p in K.P9]; pB = list(range(NP, NC)); pP = list(range(NC))
    pR9 = [names.index(p) for p in R9]; pU13 = [names.index(p) for p in U13]
    assert tuple(K.P13) == tuple(S.P13) and tuple(sorted(K.P9)) == tuple(sorted(S.P9)), 'r66_common strata differ from r50_stats.P13 / P9 (== r46_chk)'
    R = dict(mrr={}, dist={}, rank={})
    for nm, M, pix, cls in (('A', MA, pA, NP), ('S13', MA, p13, NP), ('S9', MA, p9, NP), ('R9', MA, pR9, NP), ('U13', MA, pU13, NP), ('B', M27, pB, NC), ('POOL', M27, pP, NC)):
        R['mrr'][nm] = {g: dict(block({a: M[g][a]['rr'] for a in M[g]}, pix, SEED_MRR[nm], names, arms, pairs, real='REAL_TEST', top={a: M[g][a]['top'] for a in M[g]}),
                                classes=cls, chance_mrr=(S.CHANCE_MRR if cls == NP else L.harmonic(NC) / NC)) for g in G3}
    DL = {g: {} for g in G3}; RK = {g: {} for g in G3}; MM = {g: {} for g in G3}
    for g in G3:
        for a in (arms if dist_arms is None else dist_arms): MM[g][a], RK[g][a], DL[g][a] = dist_arm(CLA, bd['XA'], code[a], g)
    da = tuple(arms if dist_arms is None else dist_arms); dp = tuple((x, y) for x, y in pairs if x in da and y in da)
    for nm, pix in (('A', pA), ('S13', p13), ('S9', p9), ('R9', pR9), ('U13', pU13)):
        R['dist'][nm] = {g: block(DL[g], pix, SEED_DIST[nm], names, da, dp) for g in G3}
    R['rank'] = {g: {a: dict(mean_rank=(float(np.nanmean(RK[g][a])) if np.isfinite(RK[g][a]).any() else None), n_rank1=int(np.nansum(RK[g][a] == 1)), n=int(np.isfinite(RK[g][a]).sum()),
                             per_person={names[i]: (float(RK[g][a][i]) if np.isfinite(RK[g][a][i]) else None) for i in range(NP)}) for a in da} for g in G3}
    raw = dict(MA=MA, M27=M27, DL=DL, RK=RK, MM=MM, CLA=CLA, CL27=CL27)
    return R, pc, raw, dict(A={g: CLA.m[g]['n_iter'] for g in S.ALL_G}, X27={g: CL27.m[g]['n_iter'] for g in S.ALL_G})


def flag_style(R):
    """PLAN 6 red flag 2 (part A): classifier MRR, AMP, RB_G30 - F_G30, 95% lower bound < -0.12"""
    c = R['mrr']['A']['AMP']['pairs'][f'{K.MAIN}-{K.OLD}']; lo = c['ci95'][0]
    return dict(quantity=f'part A, classifier MRR, AMP (风格的幅度成分): {K.MAIN} - {K.OLD}, mean over persons of the per-person difference', est=c['est'], ci95=c['ci95'], p=c['p'],
                flag=bool(not (lo is not None and lo >= -DELTA_NI)), bound=-DELTA_NI, rule='flag when the 95% lower bound < -0.12 (PLAN 6, 2; the non-inferiority bound registered in r58)',
                n_persons=c['n'], persons_left_out=c['persons_left_out'])


def descriptive(R):
    """part A, classifier MRR of NONAMP and of ALL, RB_G30 - F_G30, against the bound of red flag 2 - DESCRIPTIVE ONLY, not red flags; the distance
    reading (Delta_i) of the same pair beside them, and for the three groups"""
    pair = f'{K.MAIN}-{K.OLD}'; out = {}; dd = lambda g: {k: R['dist']['A'][g]['pairs'][pair].get(k) for k in ('est', 'ci95', 'p', 'n', 'persons_left_out')}
    for key, g in (('style_nonamp', 'NONAMP'), ('style_all', 'ALL')):
        c = R['mrr']['A'][g]['pairs'][pair]; lo = c['ci95'][0]
        out[key] = dict(quantity=f'part A, classifier MRR, {g} ({GZH[g]}): {pair}, mean over persons of the per-person difference', est=c['est'], ci95=c['ci95'], p=c['p'],
                        below_bound=(None if lo is None else bool(lo < -DELTA_NI)), bound=-DELTA_NI, rule='below_bound = the 95% lower bound < -0.12', n_persons=c['n'],
                        persons_left_out=c['persons_left_out'], status='只作描述，不是红旗 (descriptive only, not a red flag)',
                        dist_same_pair=dict(quantity=f'part A, distance reading Delta_i, {g}: {pair} (negative = {K.MAIN} relatively closer to the own person)', **dd(g)))
    out['dist_pair'] = dict(quantity=f'part A, distance reading Delta_i: {pair}, the three groups (negative = {K.MAIN} relatively closer to the own person); descriptive',
                            **{g: dd(g) for g in G3})
    return out








def eq(a, b):
    """exact equality of two numbers / lists of numbers (None == None)"""
    a = np.asarray([np.nan if v is None else v for v in np.ravel(np.asarray(a, object))], float); b = np.asarray([np.nan if v is None else v for v in np.ravel(np.asarray(b, object))], float)
    return bool(a.shape == b.shape and np.array_equal(a, b, equal_nan=True))


def mad(a, b):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel(); return float(np.nanmax(np.abs(a - b))) if a.shape == b.shape and a.size else None


























