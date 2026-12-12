#!/usr/bin/env python3
"""r66 reading 5.2: FD / FGD / FGD-c (+ FD-6 = FD without the three acceleration
dimensions) of the six semantics-on arms with the person's own TEST reference (r40_pose.one(te, te, ...), r49 / r58 statement, collect mode C), read
under the four preprocessing settings of r64 C2:
    RAW_STORED  our streams as stored, no filter                 (= the r58 reading)
    RAW_CANON   every arm canonicalised per TEST piece (r41_common.canon_rotvec_deg), no filter
    LP_STORED   as stored; 4 Hz zero-phase low-pass (butter(4, 4.0, fs=25, sos) + sosfiltfilt, per piece, per axis) on the real reference, the real
                TEST blocks and every arm
    LP_CANON    canonicalised, then low-passed  = THE MAIN SETTING (red flag 3 is read here, part A)
The real TEST / ft_tr pieces are used as stored in the shard in the two RAW settings (they are canonical per piece already, as in r41 / r49 / r64 C2).
CPU, one thread, readout-type process (CUDA_VISIBLE_DEVICES=-1 RT_CPU=1 R66_ENV=1, python -I -B).
The two marked regions below are copied VERBATIM from earlier readout scripts; the md5 of each source text is in its
BEGIN line (R48_MET_MD5 = 3477f3ef, the r48 script, is recorded for reference).
`B` is a namespace with log and D40 (the root whose b4/<P>.pkl person_spans reads: RT/r40_multiid for part A, RT/r58_confirm for part
B), `K` the names defined in the first region.  collect() runs in mode C; one default_rng(40018) over the persons in sorted order (block and seed weights depend on the
TEST pieces only, not on the arms and not on the setting, so the four settings and r58 / r64 C2 share the draws replicate by replicate); floor
default_rng(46018); population() with default_rng(40019) (draw order W, W_13, W_9).
In-memory layers only (no file of another lane is changed): install_wrapper() (verbatim: FD_kin6); the module names load_arm / person_spans that
collect() calls are re-bound to the setting's transform (canon_arm / lp / lp_spans).
New resampling of this lane (person level only, B = 10,000, each person's point estimate; r64 C2 sec. 3.3 item 2 construction), written here once:
    default_rng(66201) part A all persons | (66202) part A the 13 other-video persons | (66203) part A the 9 same-video persons |
    (66204) part B | (66205) pooled A + B | (66206) part A the 9 persons whose own bounds are raised above the population constants (R9) |
    (66207) part A the 13 others (U13).   Each: rng.integers(0, n, size=(10000, n)), one index set shared by every pair and metric of that set.
    Two-level person weights of R9 / U13 (not drawn by population()): one default_rng(66208), multinomial(n, 1/n) x 2000, order R9 then U13.
 additions: strata R9 / U13 (r66_common.RAISED9 / UNRAISED13, raised_check() at the start of a readout) with the same content as S13 / S9;
`descriptive.main_reading` (LP_CANON, part A: FGD / FGD-c / FD-6 of RB_G30 - F_G30; descriptive, NOT a red flag); `total` = NEW_B - OLD_U in the 2 x 2.
Pooled A + B person weights of the two-level construction: default_rng(58019) (pool statement).
  port               G-MPORT66 -> gates/read_G-MPORT66.json : (1) RAW_STORED, first 2 persons, r58 arms F_G30 / PT_G30: every per-person replicate vector
                     (20 keys) == RT/r58_confirm/met/BOOT_MET_R58_A.npz bit for bit; (2) the four settings on r40's FTSF / PT (old seeds), first 2
                     persons: 7 keys == RT/r64_reinforce/C2_unify/pose/BOOT_R64C2_P_TEST.npz (raw / lp x FTSF, PT / FTSF_c, PT_c) bit for bit;
                     FD-6 cut at 9 dimensions == FD_kin on the first 64 read calls of every setting.  Timing per arm.
  selftest           the computing code of `read` and `pool` (all four settings, 2 A + 2 B persons, B = 40) on stand-in streams (= the real TEST motion;
                     + 5 deg on the second axis for R_G30 / RB_G30) written under RT/r66_recipefix/read_tmp; prints PASS / FAIL only
  precheck --part    which streams / generation records of the six arms are there (counts only)
  read --mode M --part A|B   ONCE each
                     -> out/R66_MET_<M>_<part>.json + RT/r66_recipefix/met/BOOT_MET_R66_<M>_<part>.npz
  pool --mode M      ONCE each, after both parts of M -> out/R66_MET_<M>_POOL.json + RT/r66_recipefix/met/BOOT_MET_R66_<M>_POOL.npz (descriptive)
Pairs a - b: negative = a's distance to the person's TEST real motion is smaller.  No metric value is printed."""
import sys; sys.dont_write_bytecode = True
import os, json, time, pickle, types, hashlib, argparse                                   # noqa: E401
from pathlib import Path
pass
from gtlib.metrics import r66_common as RC                                                                    # noqa: E402  (pure python)
RC.check_env('r66_met')                                                                    # BEFORE r40_pose is imported
MODES = dict(RAW_STORED=(False, False), RAW_CANON=(True, False), LP_STORED=(False, True), LP_CANON=(True, True)); MAIN_MODE = 'LP_CANON'   # (canon, low-pass)


def _args():
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['port', 'selftest', 'precheck', 'read', 'pool'])
    ap.add_argument('--mode', choices=list(MODES)); ap.add_argument('--part', choices=['A', 'B']); ap.add_argument('--allow-drop', action='store_true')
    A = ap.parse_args()
    if A.cmd == 'read': assert A.mode and A.part, 'usage: r66_met.py read --mode RAW_STORED|RAW_CANON|LP_STORED|LP_CANON --part A|B'
    if A.cmd == 'pool': assert A.mode, 'usage: r66_met.py pool --mode <M>'
    if A.cmd == 'precheck': assert A.part, 'usage: r66_met.py precheck --part A|B'
    return A


ARGS = _args() if __name__ == '__main__' else None
RAISED_OK = RC.raised_check() if (ARGS is not None and ARGS.cmd in ('read', 'pool')) else None   # RAISED9 == the per-person bound file
import numpy as np                                                                         # noqa: E402
from scipy.signal import butter, sosfiltfilt                                               # noqa: E402
J, RT, C66, D66, D40, D58 = RC.J, RC.RT, RC.C66, RC.D66, RC.D40, RC.D58
pass
from gtlib.gen import r40_pose as P40                                                                     # noqa: E402  (read-only import; brings r31_lib = P40.L, r33_lib = P40.L33)
pass
from gtlib.metrics import r41_common as K41                                                                   # noqa: E402  (read-only import; canon_rotvec_deg loads m13_build lazily)
_log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
B = types.SimpleNamespace(log=_log, D40=D40)                                               # the two names the copied text uses
fmd5 = RC.fmd5
R48_MET = J / 'r48_supp/scripts/r48_met.py'; R48_MET_MD5 = '3477f3ef9ad29c7a7b8ccd44376ac574'; K41_MD5 = 'ae0e3e5d0334879bd1f0b7709ba57e63'
PERSONS = RC.P22

# The region below is copied text, unchanged ('plan' in its comments is r46's plan 49b4a018).
# ---- BEGIN VERBATIM (e6c84e6453e3312fc26fe5a5db5593a1) ----
MET = ('FD_kin', 'FGD', 'FGD_c')                                                           # Q2 main family (plan 7.2)
# plan 6.3: persons whose TEST pieces and ft_tr pieces are in different videos (13), and the 9 others with their overlap index (frozen constants)
P13 = ('AmyKlobuchar', 'BenCardin', 'CarolynMaloney', 'ChrisMurphy', 'ChrisVanHollen', 'DebFischer', 'FrankPallone', 'JamesClyburn', 'JeanneShaheen',
       'JeffMerkley', 'RichardNeal', 'SheldonWhitehouse', 'SherrodBrown')
OVL = dict(JeffFlake=1.00, KristiNoem=0.90, CathyMcMorrisRodgers=0.45, RonWyden=0.22, PatrickLeahy=0.18, TerriSewell=0.14, JackyRosen=0.11, DebbieDingell=0.09,
           JohnLewis=0.08)
P9 = tuple(sorted(OVL))
BONF_LO, BONF_HI = 0.8333, 99.1667                                                         # plan 7.2 (== r40_pose.summ ci_bonf3)


def pop_of(D, W):
    """population replicates: D [n, B+1] per-person replicates (column 0 = point estimate), W [B, n] person weights"""
    D = np.asarray(D, float); n = D.shape[0]; assert W.shape == (D.shape[1] - 1, n), (W.shape, D.shape)
    return np.r_[D[:, 0].mean(), np.einsum('bp,pb->b', W, D[:, 1:]) / n]


def summ_pop(v):
    """est, uncorrected 95% percentile interval, Bonferroni-3 percentile interval (0.8333 / 99.1667); null when no finite replicate (plan sec. 6)"""
    v = np.asarray(v, float); b = v[1:][np.isfinite(v[1:])]; ok = len(b) > 0
    return dict(est=float(v[0]), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if ok else None,
                ci_bonf3=[float(np.percentile(b, BONF_LO)), float(np.percentile(b, BONF_HI))] if ok else None, n_finite=int(len(b)))


def verdict3(cis):
    """all upper < 0 BETTER, all lower > 0 WORSE, else NOT_DETECTED (a null interval counts as not detected)"""
    if any(c is None for c in cis): return 'NOT_DETECTED'
    if all(c[1] < 0 for c in cis): return 'BETTER'
    if all(c[0] > 0 for c in cis): return 'WORSE'
    return 'NOT_DETECTED'
# ---- END VERBATIM ----
K_NAMES = ('MET', 'BONF_LO', 'BONF_HI', 'P13', 'OVL', 'P9', 'pop_of', 'summ_pop', 'verdict3')
K = types.SimpleNamespace(**{n: globals()[n] for n in K_NAMES})                           # the names of the first region under the name K
assert tuple(vars(K)) == K_NAMES and K.MET == ('FD_kin', 'FGD', 'FGD_c') and (K.BONF_LO, K.BONF_HI) == (0.8333, 99.1667) and K.P9 == tuple(sorted(K.OVL))
assert sorted(K.P13 + K.P9) == list(PERSONS) and len(K.P13) == 13 and len(K.P9) == 9
assert tuple(RC.P13) == tuple(K.P13) and tuple(RC.P9) == tuple(K.P9), 'r66_common P13 / P9 differ from the r46_chk text'

# The region below is copied text, unchanged ('plan' in its comments is r46's plan 49b4a018; B here is the namespace above, K the names of the first region).
# ---- BEGIN VERBATIM (4b0936f9cfc44b7ae399d8e9e3273222) ----
L = P40.L; log = B.log
MET = K.MET; K6 = 'FD_kin6'; REPORT = ('FD_kin', 'FGD', 'FGD_c', 'P_FID', 'W1_w', 'W1_a', 'FD_win')
INTER = (('FTSF_OWN', 'FTSF'), ('PT_OWN', 'PT')); INTER_NAME = 'INT:(FTSF_OWN-FTSF)-(PT_OWN-PT)'
WR = dict(installed=False, calls=0, checked=0, mismatch=0)


def install_wrapper():
    """plan 6.3: wrap r31_lib.read in memory.  The first 64 calls also recompute FD_kin from the same (mu, C) to confirm the 6-column value is cut from the
    very moments FD_kin uses (counter only; the returned dict is the original one plus one key)."""
    if WR['installed']: return
    orig = L.read; assert orig.__name__ == 'read' and orig.__module__.rsplit('.', 1)[-1] == 'r31_lib' and P40.L is L, (orig.__name__, orig.__module__)

    def read(x, ref):
        o = orig(x, ref)
        mu, C = L.mom_k(L.g(x, 'kin'), 9, ref.sc_kin); mr, Cr = ref.kin
        o['FD_kin6'] = float(L.ER.frechet(mu[:6], C[:6, :6], mr[:6], Cr[:6, :6]))
        WR['calls'] += 1
        if WR['checked'] < 64:
            f9 = float(L.ER.frechet(mu, C, mr, Cr)); WR['checked'] += 1; WR['mismatch'] += int(not (f9 == o['FD_kin'] or (np.isnan(f9) and np.isnan(o['FD_kin']))))
        return o
    P40.L.read = read; WR.update(installed=True, orig=orig); assert P40.L.read is read and L.read is read


def person_spans(p):
    """== r40_pose.cmd_persons L132-133"""
    d = pickle.load(open(B.D40 / 'b4' / f'{p}.pkl', 'rb')); assert d['person'] == p
    tr = [s for s in d['spans'] if s['role'] == 'ft_tr' and int(s['nseg']) >= 17]; te = [s for s in d['spans'] if s['role'] == 'test' and int(s['nseg']) >= 17]
    return tr, te


def load_arm(p, a, afile):
    """== r40_pose.gen_arm statements, file from afile"""
    f = afile(p, a); z = np.load(f); nd = int(z['nd']); rot = z['rot'].astype(np.float64)
    return rot, np.arange(len(rot)) // nd, str(f), np.asarray(z['off'])


def collect(mode, P, arms, pairs, afile, inter=INTER, floor=True):
    """the per-person part of one readout, in memory: P40.one per person with one default_rng(40018), tables, replicate vectors, floor (C / CLP)"""
    assert mode in ('B', 'C', 'CLP') and WR['installed']
    t0 = time.time(); NB = int(P40.B); rng = np.random.default_rng(40018); rng46 = np.random.default_rng(46018); LP = lowpass_fn() if mode == 'CLP' else None
    DISTK = tuple(P40.DIST); KEYS = ('FD_kin', K6, 'FGD', 'FGD_c') if mode == 'CLP' else DISTK + (K6,)
    arms = tuple(arms); pairs = [tuple(pr) for pr in pairs if pr[0] in arms and pr[1] in arms]; has_inter = inter is not None and all(a in arms for pr in inter for a in pr)
    PER = {}; TB = {}; BS = {}; MX = {}; FLOOR = {}; META = {}; src = {}
    for p in P:
        tr, te = person_spans(p); o = np.r_[0, np.cumsum([len(s['frames']['pose']) for s in te])]; A = {}; MX[p] = {}
        for a in arms:
            rot, seed, f, off = load_arm(p, a, afile); assert np.array_equal(off, o), (p, a, 'off'); MX[p][a] = float(np.abs(rot).max()); src[f'{p}/{a}'] = f
            A[a] = (lp_rot(rot, o, LP) if LP is not None else rot, seed, f)
        te_u, tr_u = ([lp_span(s, LP) for s in te], [lp_span(s, LP) for s in tr]) if LP is not None else (te, tr)
        R, names, meta = P40.one(tr_u if mode == 'B' else te_u, te_u, A, rng); tb = P40.tables(R, names, pairs)
        assert K6 in R['REAL'][0] and all(K6 in R[a][0] for a in names) and len(R['REAL']) == NB + 1 and set(names) == set(arms)
        rep = {a: {**{k: np.asarray([r['_dist'][k] for r in R[a]], float) for k in DISTK if k in R[a][0]['_dist']}, K6: np.asarray([r[K6] for r in R[a]], float)} for a in names}
        assert all(k in rep[a] for a in names for k in KEYS), 'r46: a reported key is missing from the replicate dicts'
        for a in names:
            tb['dist'][a][K6] = P40.summ(rep[a][K6])
            for k in KEYS: BS[f'{p}__{a}__{k}'] = rep[a][k]
        for a, b in pairs: tb['paired'][f'{a}-{b}'][K6] = P40.summ(rep[a][K6] - rep[b][K6])
        rec = dict(meta=meta, maxabs_deg=MX[p], dist={a: {k: tb['dist'][a][k] for k in KEYS} for a in names},
                   paired={f'{a}-{b}': {k: tb['paired'][f'{a}-{b}'][k] for k in KEYS} for a, b in pairs},
                   verdict95={f'{a}-{b}': K.verdict3([tb['paired'][f'{a}-{b}'][k]['ci'] for k in MET]) for a, b in pairs})
        if has_inter:
            (a, b), (c, d) = inter; rec['interaction'] = {k: P40.summ((rep[a][k] - rep[b][k]) - (rep[c][k] - rep[d][k])) for k in KEYS}
        if mode == 'B': rec['raw_REAL'] = {k: tb['raw']['REAL'][k] for k in REPORT + (K6,)}
        elif floor:
            Rb, nb_, mb = P40.one(te_u, tr_u, {}, rng46); assert nb_ == [] and list(Rb) == ['REAL']
            FLOOR[p] = {k: float(Rb['REAL'][0][k]) for k in MET + (K6,)}; rec['floor'] = dict(FLOOR[p], n_blocks=mb['n_blocks'], n_frames=mb['n_test'])
        TB[p] = tb; PER[p] = rec; META[p] = meta; log('pose', mode, p, meta['n_blocks'], 'blocks', len(names), 'arms', round(time.time() - t0, 1))
    return dict(mode=mode, P=list(P), arms=arms, pairs=pairs, inter=inter if has_inter else None, KEYS=KEYS, NB=NB, PER=PER, TB=TB, BS=BS, MX=MX, FLOOR=FLOOR, META=META, src=src,
                floor=bool(mode != 'B' and floor), secs=round(time.time() - t0, 1))


def population(st, p13, p9, thr90=90.0):
    """the population level of one readout (plan 6.2): person weights from one default_rng(40019), drawn in the fixed order W (all persons), W_13, W_9, then one
    multinomial(n, 1/n) per pair of the pair table in written order (interaction last) whose S-90 list is non-empty; a pair nobody is dropped from draws nothing
    and its S-90 row is the main row.  pop = [mean of the point estimates, W-weighted mean of the persons' own replicates]."""
    mode, P, arms, pairs, inter, KEYS, NB, PER, TB, BS, MX, FLOOR = (st[k] for k in ('mode', 'P', 'arms', 'pairs', 'inter', 'KEYS', 'NB', 'PER', 'TB', 'BS', 'MX', 'FLOOR'))
    has_inter = inter is not None
    G = np.random.default_rng(40019); mk = lambda m_: G.multinomial(m_, np.full(m_, 1 / m_), size=NB).astype(float)
    s13 = [p for p in P if p in set(p13)]; s9 = [p for p in P if p in set(p9)]
    W = mk(len(P)); W13 = mk(len(s13)) if s13 else None; W9 = mk(len(s9)) if s9 else None
    Dk = lambda a, k, PP: np.stack([BS[f'{p}__{a}__{k}'] for p in PP])

    def block(PP, WW, prs, with_inter):
        blk = dict(persons=list(PP), n=len(PP), arm_mean={a: {k: float(np.mean([BS[f'{p}__{a}__{k}'][0] for p in PP])) for k in KEYS} for a in arms}, pairs={})
        if mode == 'B': blk['real_mean'] = {k: float(np.mean([TB[p]['raw']['REAL'][k]['est'] for p in PP])) for k in REPORT + (K6,) if all(k in TB[p]['raw']['REAL'] for p in PP)}
        elif FLOOR: blk['floor_mean'] = {k: float(np.mean([FLOOR[p][k] for p in PP])) for k in MET + (K6,)}
        for a, b in prs:
            r_ = {}
            for k in KEYS:
                Dm = Dk(a, k, PP) - Dk(b, k, PP); s = K.summ_pop(K.pop_of(Dm, WW)); den = blk['arm_mean'][b][k]
                s.update(denom=den, rel=(s['est'] / den if np.isfinite(den) and den != 0 and np.isfinite(s['est']) else None), n_est_lt0=int((Dm[:, 0] < 0).sum()),
                         n_est_gt0=int((Dm[:, 0] > 0).sum()), median_person_est=float(np.median(Dm[:, 0])))
                r_[k] = s
            blk['pairs'][f'{a}-{b}'] = r_
        if with_inter:
            (a, b), (c, d) = inter; blk['interaction'] = {k: K.summ_pop(K.pop_of((Dk(a, k, PP) - Dk(b, k, PP)) - (Dk(c, k, PP) - Dk(d, k, PP)), WW)) for k in KEYS}
        return blk
    sets = dict(main=block(P, W, pairs, has_inter)); sets['S13'] = block(s13, W13, pairs, has_inter) if s13 else None; sets['S9'] = block(s9, W9, pairs, has_inter) if s9 else None
    order = [(f'{a}-{b}', (a, b), [(a, b)], False) for a, b in pairs] + ([(INTER_NAME, tuple(x for pr in inter for x in pr), [], True)] if has_inter else [])
    t90 = float(thr90(MX)) if callable(thr90) else float(thr90); S90 = {}
    for nm, arms_in, prs, wi in order:
        keep = [p for p in P if max(MX[p][a] for a in arms_in) <= t90]; dropped = [p for p in P if p not in keep]
        if not dropped: S90[nm] = dict(same_as_main=True, n=len(P), dropped=[]); continue
        if not keep: S90[nm] = dict(same_as_main=False, n=0, dropped=dropped, empty=True); continue
        S90[nm] = dict(same_as_main=False, dropped=dropped, **block(keep, mk(len(keep)), prs, wi))
    counts = {f'{a}-{b}': {v: int(sum(PER[p]['verdict95'][f'{a}-{b}'] == v for p in P)) for v in ('BETTER', 'WORSE', 'NOT_DETECTED')} for a, b in pairs}
    out = dict(mode=mode, reference={'B': 'ft_tr REAL pieces of the person', 'C': 'TEST REAL pieces of the person', 'CLP': 'TEST REAL pieces, low-passed'}[mode],
               persons=list(P), arms=list(arms), pairs=[f'{a}-{b}' for a, b in pairs], interaction_name=INTER_NAME if has_inter else None, keys=list(KEYS),
               boot=dict(B=NB, person_seed=40018, population_seed=40019, floor_seed=46018 if st['floor'] else None,
                         draw_order=['W'] + (['W_13'] if s13 else []) + (['W_9'] if s9 else []) + [f'S90:{nm}' for nm in S90 if not S90[nm]['same_as_main'] and S90[nm].get('n', 0) > 0],
                         ci95='percentiles 2.5 / 97.5 (uncorrected)', ci_bonf3=f'percentiles {K.BONF_LO} / {K.BONF_HI}'),
               s90_threshold_deg=t90, maxabs_deg=MX, sets=sets, S90=S90, counts=counts, per_person=PER, files=st['src'],
               wrapper=dict(calls=WR['calls'], checked=WR['checked'], mismatch=WR['mismatch']),
               rel_def='rel = population point estimate / mean over the same persons of the dist value of the SECOND arm of the pair (the arm that is subtracted)',
               secs_run=st['secs'])
    if ('FTSF_OWN', 'FTSF') in pairs:
        out['overlap_table'] = {p: dict(overlap_index=float(K.OVL.get(p, 0.0)), same_video=bool(p in K.OVL), **{k: PER[p]['paired']['FTSF_OWN-FTSF'][k] for k in MET + (K6,)}) for p in P}
    return out
# ---- END VERBATIM ----
assert MET is K.MET and K6 == 'FD_kin6' and L is P40.L and not WR['installed'] and int(P40.B) == 2000


# ------------------------------------------------------------------ r66 tables (PLAN sec. 5.2, 5.5, 5.6, 5.9)
ARMS6 = tuple(RC.ON); PAIRS = tuple(tuple(p) for p in RC.PAIRS); FLAG_PAIR = (RC.MAIN, RC.OLD); FLAG_KEY = 'FD_kin'
assert PAIRS[0] == FLAG_PAIR == ('RB_G30', 'F_G30') and all(a in ARMS6 and b in ARMS6 for a, b in PAIRS)
TK = ('FD_kin', 'FD_kin6', 'FGD', 'FGD_c', 'P_FID', 'W1_w', 'W1_a')                        # keys of the tables (FD, FD-6, FGD, FGD-c judged / described)
MET6 = ('FD_kin6', 'FGD', 'FGD_c')                                                         # the three-metric family with FD-6 in place of FD
C2KEYS = ('FD_kin', 'FGD', 'FGD_c', 'P_FID', 'W1_w', 'W1_a', 'FD_kin6')                    # the keys r64 C2 stored
SOS = butter(4, 4.0, fs=25, output='sos')                                                  # r64 C2 PLAN 2
NBP = 10000; PSEED = {'A.main': 66201, 'A.S13': 66202, 'A.S9': 66203, 'B.main': 66204, 'POOL.main': 66205, 'A.R9': 66206, 'A.U13': 66207}; POOL_SEED = 58019
RAISED_W_SEED = 66208                                                                      # two-level person weights of R9, then U13
STRATA = {'S13_minus_S9': ('S13', 'S9'), 'R9_minus_U13': ('R9', 'U13')}
assert sorted(RC.RAISED9 + RC.UNRAISED13) == list(PERSONS) and len(RC.RAISED9) == 9 and len(RC.UNRAISED13) == 13
_F, _FB, _R, _RB = (RC.CELLS[c][0] for c in ('OLD_U', 'OLD_B', 'NEW_U', 'NEW_B')); assert (_F, _FB, _R, _RB) == ('F_G30', 'FB_G30', 'R_G30', 'RB_G30')
X22 = {'cell_OLD_U': [(1.0, _F)], 'cell_OLD_B': [(1.0, _FB)], 'cell_NEW_U': [(1.0, _R)], 'cell_NEW_B': [(1.0, _RB)],
       'recipe_U': [(1.0, _R), (-1.0, _F)], 'recipe_B': [(1.0, _RB), (-1.0, _FB)], 'bound_OLD': [(1.0, _FB), (-1.0, _F)], 'bound_NEW': [(1.0, _RB), (-1.0, _R)],
       'interaction': [(1.0, _RB), (-1.0, _R), (-1.0, _FB), (1.0, _F)], 'total': [(1.0, _RB), (-1.0, _F)]}
X22_DEF = dict(cell_OLD_U='F_G30 (old recipe, unbounded)', cell_OLD_B='FB_G30 (old recipe, bounded)', cell_NEW_U='R_G30 (new recipe, unbounded)',
               cell_NEW_B='RB_G30 (new recipe, bounded)', recipe_U='R_G30 - F_G30 (recipe effect, unbounded sampler)', recipe_B='RB_G30 - FB_G30 (recipe effect, bounded sampler)',
               bound_OLD='FB_G30 - F_G30 (bound effect, old recipe)', bound_NEW='RB_G30 - R_G30 (bound effect, new recipe)',
               interaction='(RB_G30 - R_G30) - (FB_G30 - F_G30) = (RB_G30 - FB_G30) - (R_G30 - F_G30)', total='RB_G30 - F_G30 (NEW_B - OLD_U: recipe and bound together)')
BOOT58 = D58 / 'met/BOOT_MET_R58_A.npz'; BOOTC2 = RT / 'r64_reinforce/C2_unify/pose/BOOT_R64C2_P_TEST.npz'
GATE_PORT = RC.GATES / 'read_G-MPORT66.json'
TF = dict(mode='RAW_STORED', MX0={})
_load_arm_v, _person_spans_v = load_arm, person_spans                                     # the verbatim functions


def outf(mode, part): return RC.OUT / f'R66_MET_{mode}_{part}.json'


def bootf(mode, part): return D66 / 'met' / f'BOOT_MET_R66_{mode}_{part}.npz'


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


def write_json(obj, path):
    path = Path(path); tmp = path.with_name(f'{path.name}.tmp{os.getpid()}')
    with open(tmp, 'w') as f: json.dump(jz(obj), f, indent=1, ensure_ascii=False)
    os.replace(tmp, path); return fmd5(path)


def write_npz(d, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = path.with_name(f'tmp{os.getpid()}_{path.name}')
    np.savez_compressed(str(tmp), **d); os.replace(str(tmp), str(path)); return fmd5(path)


def bitwise(a, b):
    a = np.ascontiguousarray(np.asarray(a, np.float64)); b = np.ascontiguousarray(np.asarray(b, np.float64)); return bool(a.shape == b.shape and a.tobytes() == b.tobytes())


def eqv(a, b):
    """equality of two JSON-like values; None and NaN count as equal"""
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)): return len(a) == len(b) and all(eqv(x, y) for x, y in zip(a, b))
    na = a is None or (isinstance(a, float) and not np.isfinite(a)); nb = b is None or (isinstance(b, float) and not np.isfinite(b))
    if na or nb: return na and nb
    return a == b


def p2(v):
    """two-sided bootstrap p on replicates v[1:]"""
    b = np.asarray(v, float)[1:]; b = b[np.isfinite(b)]
    if not len(b): return float('nan')
    return float(min(1.0, 2 * min((1 + (b <= 0).sum()) / (len(b) + 1), (1 + (b >= 0).sum()) / (len(b) + 1))))


# ------------------------------------------------------------------ in-memory layers: the four settings
def lp(x): return sosfiltfilt(SOS, np.asarray(x, np.float64), axis=0)


def per_piece(rot, T, f):
    """every path, every TEST piece through f"""
    o = np.r_[0, np.cumsum(T)]; out = np.zeros_like(rot)
    for s in range(len(rot)):
        for i in range(len(T)): out[s, o[i]:o[i + 1]] = f(rot[s, o[i]:o[i + 1]])
    return out


def lp_span4(s):
    """low-passed pose (first three columns) and pa of one span"""
    return dict(frames=dict(pose=lp(np.asarray(s['frames']['pose'][:, :3], np.float64)), pa=np.asarray(s['frames']['pa'])))


def load_arm_t(p, a, afile):
    rot, seed, f, off = _load_arm_v(p, a, afile); T = [int(x) for x in np.diff(np.asarray(off))]; canon, low = MODES[TF['mode']]
    assert rot.dtype == np.float64 and rot.shape[1] == sum(T)
    TF['MX0'].setdefault(p, {})[a] = [float(np.abs(rot[d]).max()) for d in range(len(rot))]   # per path, as stored
    if canon: rot = per_piece(rot, T, K41.canon_rotvec_deg)
    if low: rot = per_piece(rot, T, lp)                                                    # canonicalise first, then low-pass (r64 C2 PLAN 2)
    return rot, seed, f, off


def person_spans_t(p):
    tr, te = _person_spans_v(p)
    if MODES[TF['mode']][1]: tr = [lp_span4(s) for s in tr]; te = [lp_span4(s) for s in te]
    return tr, te


def set_mode(mode):
    assert mode in MODES; TF.update(mode=mode, MX0={}); WR['checked'] = 0; WR['mismatch'] = 0   # the 9-dimension check runs on the first 64 read calls of every setting
    g = globals(); g['load_arm'] = load_arm_t; g['person_spans'] = person_spans_t


# ------------------------------------------------------------------ population rows beyond population()
def weights3(P, NB):
    """W, W_13, W_9 drawn exactly as population() draws them (one default_rng(40019), order W, W_13, W_9)"""
    G = np.random.default_rng(40019); mk = lambda m_: G.multinomial(m_, np.full(m_, 1 / m_), size=NB).astype(float)
    s13 = [p for p in P if p in set(K.P13)]; s9 = [p for p in P if p in set(K.P9)]
    W = mk(len(P)); W13 = mk(len(s13)) if s13 else None; W9 = mk(len(s9)) if s9 else None
    return dict(main=(list(P), W), S13=(s13, W13), S9=(s9, W9))


def weights_raised(P, NB):
    """two-level person weights of R9 (own bounds raised) and U13 (own bounds = population bounds), their own generator (not part of population())"""
    G = np.random.default_rng(RAISED_W_SEED); mk = lambda m_: G.multinomial(m_, np.full(m_, 1 / m_), size=NB).astype(float)
    r9 = [p for p in P if p in set(RC.RAISED9)]; u13 = [p for p in P if p in set(RC.UNRAISED13)]
    W9 = mk(len(r9)) if r9 else None; W13 = mk(len(u13)) if u13 else None
    return dict(R9=(r9, W9), U13=(u13, W13))


def pidx(tag, n):
    """person-level resampling indices of one set (docstring)"""
    return np.random.default_rng(PSEED[tag]).integers(0, n, size=(NBP, n))


def pop_row(Dm, PP, WW, idx):
    """Dm [n, B + 1]: the persons' replicate vectors of one quantity.  Two-level row (pop_of / summ_pop of the copied region) + the person-level-only interval"""
    v = K.pop_of(Dm, WW); s = K.summ_pop(v); d0 = np.asarray(Dm[:, 0], float); ok = bool(np.isfinite(d0).all())
    bm = d0[idx].mean(1) if ok else None
    s.update(p=p2(v), ci95_person=[float(np.percentile(bm, 2.5)), float(np.percentile(bm, 97.5))] if ok else None, n=int(len(d0)), n_est_lt0=int((d0 < 0).sum()),
             n_est_gt0=int((d0 > 0).sum()), median_person_est=float(np.median(d0)), per_person_est={p: float(d0[i]) for i, p in enumerate(PP)})
    return s, v


def lin_table(BS, PP, WW, idx, specs, keys, vec=None, tag=''):
    """specs {name: [(coef, arm), ...]}: per key the population row of the linear combination of the persons' replicate vectors"""
    out = {}
    for nm, comb in specs.items():
        out[nm] = {}
        for k in keys:
            Dm = sum(c * np.stack([BS[f'{p}__{a}__{k}'] for p in PP]) for c, a in comb); s, v = pop_row(Dm, PP, WW, idx); out[nm][k] = s
            if vec is not None: vec[f'POP__{tag}__{nm}__{k}'] = v
        if not nm.startswith('cell_') and all(k in out[nm] for k in MET):
            out[nm]['verdict3_95'] = K.verdict3([out[nm][k]['ci95'] for k in MET]); out[nm]['verdict3_95_person'] = K.verdict3([out[nm][k]['ci95_person'] for k in MET])
            out[nm]['verdict3_fd6_95'] = K.verdict3([out[nm][k]['ci95'] for k in MET6]); out[nm]['verdict3_fd6_95_person'] = K.verdict3([out[nm][k]['ci95_person'] for k in MET6])
    return out


def tables(BS, sets, part, vec):
    """sets {name: (persons, W)}; -> pair table, 2 x 2 table per set, and the differences of STRATA (S13 - S9, R9 - U13) of the pairs"""
    pair_specs = {f'{a}-{b}': [(1.0, a), (-1.0, b)] for a, b in PAIRS}; T = {}; X = {}; IDX = {}
    for nm, (PP, WW) in sets.items():
        if not PP: continue
        IDX[nm] = pidx(f'{part}.{nm}', len(PP))
        T[nm] = lin_table(BS, PP, WW, IDX[nm], pair_specs, TK, vec, nm); X[nm] = lin_table(BS, PP, WW, IDX[nm], X22, TK, vec, f'{nm}__X22')
    D = {}
    for dn, (sa, sb) in STRATA.items():
        if not (sa in T and sb in T): D[dn] = None; continue
        D[dn] = {}
        for pr in pair_specs:
            D[dn][pr] = {}
            for k in TK:
                va = vec[f'POP__{sa}__{pr}__{k}']; vb = vec[f'POP__{sb}__{pr}__{k}']; b = va[1:] - vb[1:]; b = b[np.isfinite(b)]
                da = np.array(list(T[sa][pr][k]['per_person_est'].values())); db = np.array(list(T[sb][pr][k]['per_person_est'].values()))
                bp = da[IDX[sa]].mean(1) - db[IDX[sb]].mean(1)
                D[dn][pr][k] = dict(est=float(va[0] - vb[0]), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else None,
                                    ci95_person=[float(np.percentile(bp, 2.5)), float(np.percentile(bp, 97.5))] if np.isfinite(bp).all() else None)
    return T, X, D


def flag_fd(T, mode, part):
    r = T['main'][f'{FLAG_PAIR[0]}-{FLAG_PAIR[1]}'][FLAG_KEY]; ci = r['ci95']
    return dict(quantity='FD(RB_G30) - FD(F_G30), code key FD_kin, two-level bootstrap (persons x blocks x seeds), uncorrected 95% percentile interval',
                pair=f'{FLAG_PAIR[0]}-{FLAG_PAIR[1]}', key=FLAG_KEY, est=r['est'], ci95=ci, n_persons=r['n'], flag=bool(ci is not None and ci[0] > 0),
                judged=bool(mode == MAIN_MODE and part == 'A'), rule='PLAN 6 red flag 3: lower end of ci95 > 0 in LP_CANON, part A (judged = this is that reading)',
                ci95_person=r['ci95_person'], fd6=dict(est=T['main'][f'{FLAG_PAIR[0]}-{FLAG_PAIR[1]}']['FD_kin6']['est'], ci95=T['main'][f'{FLAG_PAIR[0]}-{FLAG_PAIR[1]}']['FD_kin6']['ci95']))


def main_reading(T, mode, part):
    """LP_CANON, part A: FGD / FGD-c / FD-6 of RB_G30 - F_G30.  Descriptive, NOT a red flag (PLAN 6 judges FD only)"""
    if not (mode == MAIN_MODE and part == 'A'): return None
    pr = f'{FLAG_PAIR[0]}-{FLAG_PAIR[1]}'; rows = {}
    for k in ('FGD', 'FGD_c', 'FD_kin6'):
        r = T['main'][pr][k]; c2, cp = r['ci95'], r['ci95_person']
        rows[k] = dict(est=r['est'], ci95=c2, lower_gt0=bool(c2 is not None and c2[0] > 0), upper_lt0=bool(c2 is not None and c2[1] < 0), ci95_person=cp,
                       lower_gt0_person=bool(cp is not None and cp[0] > 0), upper_lt0_person=bool(cp is not None and cp[1] < 0), n_persons=r['n'], n_est_gt0=r['n_est_gt0'], n_est_lt0=r['n_est_lt0'])
    return dict(pair=pr, setting=mode, part=part, rows=rows, intervals='ci95 = two-level bootstrap (persons x blocks x seeds), uncorrected 95%; ci95_person = persons only',
                note='只作描述，不是红旗；两层重抽的区间宽、功效有限', note_en='descriptive only, not a red flag; the two-level intervals are wide and the power is limited')


# ------------------------------------------------------------------ generation records (PLAN 4: no silent skip)
def stream_state(part, p, a):
    """('ok', None) | ('genfail', text) = a recorded generation failure | ('missing', text) = not generated / record or file not as registered"""
    f = RC.afile(part, p, a); src = RC.ARMS[a][0]; bounded = RC.ARMS[a][1].endswith('_B')
    g = (RC.C58 / 'gates' / f'GEN_{part}_{p}_{a}.json') if src == 'r58' else (RC.GATES / f'gen_GEN_{part}_{p}_{a}.json')
    if not g.exists(): return 'missing', f'no generation record {g.name}'
    r = json.load(open(g))
    if r.get('genfail') is not None: return 'genfail', str(r['genfail'])[:200]
    if r.get('G_GEN40') is not True: return 'missing', 'G_GEN40 not passed in the generation record'
    if src == 'r66' and bounded and r.get('G_BND66') is not True: return 'missing', 'G_BND66 not passed in the generation record'
    js = f.with_suffix('.json')
    if not f.exists() or not js.exists(): return 'missing', 'the stream or its json is missing'
    j = json.load(open(js))
    if j.get('G_GEN40') is not True: return 'missing', 'G_GEN40 not passed in the json beside the stream'
    if not (fmd5(f) == r.get('out_md5') == j.get('out_md5')): return 'missing', 'the stream md5 differs from its records'
    if src == 'r66' and bounded:
        sb = f.with_suffix('.bound.npz')
        if not sb.exists() or fmd5(sb) != r.get('bound_npz_md5'): return 'missing', 'the .bound.npz is missing or differs from its record'
    return 'ok', None


def streams(part, P, arms):
    st = {p: {a: stream_state(part, p, a) for a in arms} for p in P}
    miss = {f'{p}/{a}': v[1] for p in P for a, v in st[p].items() if v[0] == 'missing'}; gf = {p: {a: v[1] for a, v in st[p].items() if v[0] == 'genfail'} for p in P}
    return miss, {p: v for p, v in gf.items() if v}


# ------------------------------------------------------------------ one reading
def compute(mode, part, P, afile, floor=True):
    set_mode(mode); B.D40 = D58 if part == 'B' else D40; t0 = time.time()
    st = collect('C', list(P), ARMS6, PAIRS, afile, inter=None, floor=floor)
    op = population(st, K.P13, K.P9, thr90=90.0)
    WS = weights3(list(P), int(st['NB'])); n3 = [s for s in WS if WS[s][0]]; WS.update(weights_raised(list(P), int(st['NB']))); vec = {}; T, X, D = tables(st['BS'], WS, part, vec)
    rp = all(eqv(T[s][nm][k][f], op['sets'][s]['pairs'][nm][k][f]) for s in n3 for nm in T[s] for k in TK for f in ('est', 'ci95', 'ci_bonf3'))   # the population() sets
    return dict(st=st, op=op, T=T, X=X, D=D, vec=vec, replay_ok=bool(rp), secs=round(time.time() - t0, 1), mx0={p: dict(v) for p, v in TF['MX0'].items()},
                wrapper=dict(calls=WR['calls'], checked=WR['checked'], mismatch=WR['mismatch']))


def run_reading(mode, part, P, afile, oj, ob, dropped, floor=True):
    """compute + write (the code path of `read`; `selftest` runs it on stand-in streams)"""
    t0 = time.time(); R = compute(mode, part, P, afile, floor=floor); st, op = R['st'], R['op']
    if not R['replay_ok']: raise SystemExit('r66_met: the replayed population rows do not reproduce population(); nothing is written')
    if R['wrapper']['mismatch'] or R['wrapper']['checked'] < 64: raise SystemExit('r66_met: FD-6 cut at 9 dimensions != FD_kin; nothing is written')
    reps = {**{k: np.asarray(v, float) for k, v in st['BS'].items()}, **R['vec']}; bm = write_npz(reps, ob)
    canon, low = MODES[mode]
    out = dict(kind='R66_MET', mode=mode, part=part, main_setting=MAIN_MODE, plan=RC.PLAN_MD5, code=fmd5(__file__), common=fmd5(RC.__file__),
               reference='TEST REAL pieces of the person (r46 readout C = r40_pose.one(te, te, ...))',
               transform=dict(arms_canonicalised_per_TEST_piece=canon, lowpass=low, lowpass_def='butter(4, 4.0, fs=25, sos) + sosfiltfilt per piece per axis: real reference, real TEST blocks, every arm; after the canonicalisation',
                              real='as stored in the shard (canonical per piece already)'),
               persons=list(P), n_persons=len(P), dropped_genfail=dropped, shard_root=str(B.D40), arms=list(ARMS6), arm_codes={a: RC.ARMS[a][1] for a in ARMS6},
               arm_zh={a: RC.ARMS[a][3] for a in ARMS6}, pairs=[f'{a}-{b}' for a, b in PAIRS], keys_tables=list(TK), keys_stored=list(st['KEYS']),
               key_zh=dict(FD_kin='FD', FD_kin6='FD-6（去掉加速度三维）', FGD='FGD', FGD_c='FGD-c', P_FID='P-FID', W1_w='速度 W1', W1_a='加速度 W1'),
               flags=dict(fd=flag_fd(R['T'], mode, part)) if 'main' in R['T'] else None,
               descriptive=dict(main_reading=main_reading(R['T'], mode, part)), raised_check=RAISED_OK,
               table=R['T'], two_by_two=dict(defs=X22_DEF, sets=R['X']), strata_S13_minus_S9=R['D']['S13_minus_S9'], strata_R9_minus_U13=R['D']['R9_minus_U13'],
               intervals=dict(ci95='two-level bootstrap (persons x blocks x seeds; default_rng(40018) per person, person weights default_rng(40019) in the order W, W_13, W_9), percentiles 2.5 / 97.5, uncorrected',
                              ci_bonf3='the same replicates, percentiles 0.8333 / 99.1667', ci95_person=f'persons only: each person\'s point estimate resampled {NBP} times, percentiles 2.5 / 97.5',
                              person_seeds={k: v for k, v in PSEED.items() if k.startswith(part + '.')}, sets='main = all persons of the part; S13 = test pieces in another video than ft_tr (13); S9 = same video (9); R9 = own bounds raised above the population constants (9); U13 = the 13 others (r66.ADD1 A2 / ADD2)',
                              raised_weights=f'two-level person weights of R9 then U13: default_rng({RAISED_W_SEED}), multinomial(n, 1/n), not part of population()',
                              S13_minus_S9='two-level: replicate-wise difference of the two independently weighted sets; person level: the two index sets (R9_minus_U13 the same)'),
               population=op, maxabs_stored_deg=R['mx0'], replay_check=R['replay_ok'], wrapper=R['wrapper'], boot_file=str(ob), boot_md5=bm, secs=round(time.time() - t0, 1),
               threads=os.environ.get('OMP_NUM_THREADS'), t=time.strftime('%F %T'),
               note='population = the verbatim r46 / r48 / r58 population() output (sets main / S13 / S9, S90, per_person); maxabs_deg and S90 there use the streams as read in this setting, maxabs_stored_deg the stored streams.  '
                    'table[set][pair][key] = est, ci95, ci_bonf3, p, ci95_person, n, per_person_est; pair a-b negative = a closer to the person\'s own TEST motion.')
    m5 = write_json(out, oj); return out, m5


def run_pool(mode, jA, jB, bA, bB, oj, ob):
    a = json.load(open(jA)); b = json.load(open(jB)); zA = np.load(bA); zB = np.load(bB)
    assert a['boot_md5'] == fmd5(bA) and b['boot_md5'] == fmd5(bB) and a['mode'] == b['mode'] == mode and a['part'] == 'A' and b['part'] == 'B'
    P = list(a['persons']) + list(b['persons']); BS = {}
    for z, PP in ((zA, a['persons']), (zB, b['persons'])):
        for p in PP:
            for arm in ARMS6:
                for k in TK: BS[f'{p}__{arm}__{k}'] = z[f'{p}__{arm}__{k}']
    NB = len(BS[f'{P[0]}__{ARMS6[0]}__{TK[0]}']) - 1; n = len(P)
    W = np.random.default_rng(POOL_SEED).multinomial(n, np.full(n, 1 / n), size=NB).astype(float); vec = {}
    idx = pidx('POOL.main', n); pair_specs = {f'{x}-{y}': [(1.0, x), (-1.0, y)] for x, y in PAIRS}
    T = lin_table(BS, P, W, idx, pair_specs, TK, vec, 'pool'); X = lin_table(BS, P, W, idx, X22, TK, vec, 'pool__X22'); bm = write_npz(vec, ob)
    out = dict(kind='R66_MET_POOL', mode=mode, plan=RC.PLAN_MD5, code=fmd5(__file__), persons=P, n=n, n_A=len(a['persons']), n_B=len(b['persons']),
               weights=f'default_rng({POOL_SEED}) multinomial(n, 1/n), {NB} rows (r58_met pool statement); person level default_rng({PSEED["POOL.main"]})', table=T,
               two_by_two=dict(defs=X22_DEF, pool=X), inputs={str(jA): fmd5(jA), str(jB): fmd5(jB), str(bA): fmd5(bA), str(bB): fmd5(bB)}, boot_file=str(ob), boot_md5=bm,
               note='descriptive (PLAN 5.9); the red flags are judged on part A only', t=time.strftime('%F %T'))
    return out, write_json(out, oj)


# ------------------------------------------------------------------ commands
def cmd_port(A):
    install_wrapper(); t0 = time.time(); P2 = list(PERSONS[:2]); z58 = np.load(BOOT58); zc = np.load(BOOTC2)
    af = lambda p, a: (D40 / 'gen' / p / f'{a}.npz') if a in ('FTSF', 'PT') else RC.afile('A', p, a)
    res = dict(gate='G-MPORT66', code=fmd5(__file__), common=fmd5(RC.__file__), persons=P2, modes={},
               refs={str(BOOT58): fmd5(BOOT58), str(BOOTC2): fmd5(BOOTC2)}, threads=os.environ.get('OMP_NUM_THREADS'))
    miss, gf = streams('A', P2, ('F_G30', 'PT_G30')); res['r58_records_ok'] = bool(not miss and not gf)
    for mode, (canon, low) in MODES.items():
        arms = ('F_G30', 'PT_G30', 'FTSF', 'PT') if mode == 'RAW_STORED' else ('FTSF', 'PT'); t1 = time.time(); set_mode(mode); B.D40 = D40
        st = collect('C', P2, arms, (), af, inter=None, floor=(mode == 'RAW_STORED')); rec = dict(arms=list(arms), secs=round(time.time() - t1, 1))
        if mode == 'RAW_STORED':
            n = 0; bad = []
            for p in P2:
                for a in ('F_G30', 'PT_G30'):
                    for k in st['KEYS']:
                        key = f'{p}__{a}__{k}'; n += 1
                        if key not in z58.files or not bitwise(st['BS'][key], z58[key]): bad.append(key)
            rec['r58'] = dict(PASS=bool(n == 2 * 2 * 20 and not bad), n_compared=n, n_bad=len(bad), bad=bad[:20], rule='per-person replicate vectors (20 keys) == BOOT_MET_R58_A.npz, bytes equal')
        n = 0; bad = []; flt = 'lp' if low else 'raw'; sfx = '_c' if canon else ''
        for p in P2:
            for a in ('FTSF', 'PT'):
                for k in C2KEYS:
                    n += 1; ref = f'{flt}__{p}__{a}{sfx}__{k}'
                    if ref not in zc.files or not bitwise(st['BS'][f'{p}__{a}__{k}'], zc[ref]): bad.append(ref)
        rec['r64c2'] = dict(PASS=bool(n == 2 * 2 * 7 and not bad), n_compared=n, n_bad=len(bad), bad=bad[:20], ref_keys=f'{flt}__<P>__<FTSF|PT>{sfx}__<key>', rule='per-person replicate vectors (7 keys) == BOOT_R64C2_P_TEST.npz, bytes equal')
        rec['fd6_at_9'] = dict(checked=WR['checked'], mismatch=WR['mismatch'], PASS=bool(WR['checked'] == 64 and WR['mismatch'] == 0))
        rec['PASS'] = bool(rec['r64c2']['PASS'] and rec['fd6_at_9']['PASS'] and rec.get('r58', dict(PASS=True))['PASS']); res['modes'][mode] = rec
        _log('port', mode, 'PASS', rec['PASS'], {k: (v['n_compared'], v['n_bad']) for k, v in rec.items() if isinstance(v, dict) and 'n_compared' in v}, rec['secs'], 's')
    n_arm = {m: len(r['arms']) + 1 for m, r in res['modes'].items()}                        # + REAL
    res['timing'] = dict(secs_per_mode={m: r['secs'] for m, r in res['modes'].items()}, persons=len(P2),
                         secs_per_arm_person={m: round(r['secs'] / (len(P2) * n_arm[m]), 2) for m, r in res['modes'].items()},
                         note='arms + REAL counted as units; RAW_STORED includes the floor pass; B = 2000')
    res['PASS'] = bool(res['r58_records_ok'] and all(r['PASS'] for r in res['modes'].values())); res['secs'] = round(time.time() - t0, 1); res['t'] = time.strftime('%F %T')
    m5 = write_json(res, GATE_PORT); _log('G-MPORT66', res['PASS'], m5, res['secs'], 's'); return 0 if res['PASS'] else 3


def cmd_selftest(A):
    import tempfile
    install_wrapper(); t0 = time.time(); P40.B = 40
    (D66 / 'read_tmp').mkdir(parents=True, exist_ok=True); tmp = Path(tempfile.mkdtemp(dir=str(D66 / 'read_tmp'), prefix='selftest_met_'))
    PP = dict(A=['AmyKlobuchar', 'BenCardin', 'CathyMcMorrisRodgers', 'DebbieDingell'], B=list(RC.PB[:2]))     # A: S13 x R9, S13 x U13, S9 x R9, S9 x U13
    assert PP['A'] == sorted(PP['A']) and [p in K.P13 for p in PP['A']] == [True, True, False, False] and [p in RC.RAISED9 for p in PP['A']] == [True, False, True, False]
    for part, P in PP.items():
        B.D40 = D58 if part == 'B' else D40
        for p in P:
            tr, te = _person_spans_v(p); real = np.concatenate([np.asarray(s['frames']['pose'][:, :3], np.float64) for s in te]); o = np.r_[0, np.cumsum([len(s['frames']['pose']) for s in te])]
            (tmp / part / p).mkdir(parents=True)
            for a in ARMS6:
                r = real.copy()
                if a in ('R_G30', 'RB_G30'): r[:, 1] += 5.0
                np.savez(tmp / part / p / f'{a}.npz', rot=np.repeat(r[None], 3, axis=0).astype(np.float32), T=np.diff(o), nd=1, off=o)   # 3 seeds
    ok = {}; O = {}
    for mode in MODES:
        for part, P in PP.items():
            af = lambda p, a, part=part: tmp / part / p / f'{a}.npz'
            O[mode, part], _ = run_reading(mode, part, P, af, tmp / f'R66_MET_{mode}_{part}.json', tmp / f'BOOT_MET_R66_{mode}_{part}.npz', {})
        O[mode, 'POOL'], _ = run_pool(mode, tmp / f'R66_MET_{mode}_A.json', tmp / f'R66_MET_{mode}_B.json', tmp / f'BOOT_MET_R66_{mode}_A.npz', tmp / f'BOOT_MET_R66_{mode}_B.npz',
                                      tmp / f'R66_MET_{mode}_POOL.json', tmp / f'BOOT_MET_R66_{mode}_POOL.npz')
    g = lambda mode, part, pr, k: O[mode, part]['table']['main'][pr][k]['est']
    ok['identical_arms_zero'] = bool(all(g(m, pt, 'FB_G30-F_G30', k) == 0.0 and g(m, pt, 'RB_G30-R_G30', k) == 0.0 for m in MODES for pt in PP for k in TK))
    ok['offset_raises_fd_stored'] = bool(all(g('RAW_STORED', pt, 'R_G30-F_G30', 'FD_kin') > 0 and g('LP_STORED', pt, 'R_G30-F_G30', 'FD_kin') > 0 for pt in PP))
    ok['canon_removes_offset'] = bool(all(abs(g('RAW_CANON', pt, 'R_G30-F_G30', 'FD_kin')) < 0.1 * g('RAW_STORED', pt, 'R_G30-F_G30', 'FD_kin') and
                                          abs(g('LP_CANON', pt, 'R_G30-F_G30', 'FD_kin')) < 0.1 * g('LP_STORED', pt, 'R_G30-F_G30', 'FD_kin') for pt in PP))
    ok['interaction_zero'] = bool(all(abs(O[m, pt]['two_by_two']['sets']['main']['interaction'][k]['est']) < 1e-9 for m in MODES for pt in PP for k in TK))
    ok['flag_judged_only_main_A'] = bool(all(O[m, pt]['flags']['fd']['judged'] == (m == MAIN_MODE and pt == 'A') and isinstance(O[m, pt]['flags']['fd']['flag'], bool) for m in MODES for pt in PP))
    ok['replay'] = bool(all(O[m, pt]['replay_check'] for m in MODES for pt in PP)); ok['pool_n'] = bool(all(O[m, 'POOL']['n'] == 6 for m in MODES))
    ok['intervals_present'] = bool(all(O[m, pt]['table']['main'][f'{a}-{b}'][k]['ci95'] is not None and O[m, pt]['table']['main'][f'{a}-{b}'][k]['ci95_person'] is not None
                                       for m in MODES for pt in PP for a, b in PAIRS for k in MET + (K6,)))
    ok['json_reload'] = bool(all(json.load(open(tmp / f'R66_MET_{m}_{pt}.json'))['kind'].startswith('R66_MET') for m in MODES for pt in ('A', 'B', 'POOL')))
    ok['strata_sets'] = bool(all(set(O[m, 'A']['table']) == {'main', 'S13', 'S9', 'R9', 'U13'} == set(O[m, 'A']['two_by_two']['sets']) and set(O[m, 'B']['table']) == {'main'} for m in MODES))
    ok['strata_diffs'] = bool(all(O[m, 'A'][dn][f'{a}-{b}'][k]['ci95'] is not None and O[m, 'A'][dn][f'{a}-{b}'][k]['ci95_person'] is not None
                                  for m in MODES for dn in ('strata_S13_minus_S9', 'strata_R9_minus_U13') for a, b in PAIRS for k in MET + (K6,)) and
                              all(O[m, 'B']['strata_S13_minus_S9'] is None and O[m, 'B']['strata_R9_minus_U13'] is None for m in MODES))
    ok['strata_persons'] = bool(all(list(O[m, 'A']['table']['R9']['RB_G30-F_G30']['FD_kin']['per_person_est']) == ['AmyKlobuchar', 'CathyMcMorrisRodgers'] and
                                    list(O[m, 'A']['table']['U13']['RB_G30-F_G30']['FD_kin']['per_person_est']) == ['BenCardin', 'DebbieDingell'] for m in MODES))
    ok['total_is_main_pair'] = bool(all(O[m, pt]['two_by_two']['sets']['main']['total'][k][f] == O[m, pt]['table']['main']['RB_G30-F_G30'][k][f] for m in MODES for pt in PP for k in TK for f in ('est', 'ci95', 'ci95_person')) and
                                    all('total' in O[m, 'POOL']['two_by_two']['pool'] for m in MODES))
    mr = {(m, pt): O[m, pt]['descriptive']['main_reading'] for m in MODES for pt in PP}
    ok['main_reading_only_main_A'] = bool(all((v is not None) == (m == MAIN_MODE and pt == 'A') for (m, pt), v in mr.items()) and set(mr[MAIN_MODE, 'A']['rows']) == {'FGD', 'FGD_c', 'FD_kin6'} and
                                          all(isinstance(r['lower_gt0'], bool) and r['ci95'] is not None and r['ci95_person'] is not None for r in mr[MAIN_MODE, 'A']['rows'].values()))
    _log('selftest', ok, 'PASS' if all(ok.values()) else 'FAIL', 'secs', round(time.time() - t0, 1), 'tmp', tmp); return 0 if all(ok.values()) else 1


def cmd_precheck(A):
    P = list(RC.PERSONS[A.part]); miss, gf = streams(A.part, P, ARMS6)
    _log('precheck part', A.part, 'persons', len(P), 'arms', len(ARMS6), '| missing', len(miss), '| persons with a recorded generation failure', len(gf))
    for k, v in sorted(miss.items())[:40]: _log('  missing', k, v)
    for p, v in gf.items(): _log('  GEN-FAIL', p, sorted(v))
    return 0 if not miss and not gf else 1


def record_path(part, p, a):
    return (RC.C58 / 'gates' / f'GEN_{part}_{p}_{a}.json') if RC.ARMS[a][0] == 'r58' else (RC.GATES / f'gen_GEN_{part}_{p}_{a}.json')


def cmd_read(A):
    mode, part = A.mode, A.part; oj, ob = outf(mode, part), bootf(mode, part)
    RC.refuse_existing(oj, ob)
    PP = list(RC.PERSONS[part]); miss, gf = streams(part, PP, ARMS6)
    if miss: raise SystemExit(f'r66_met read: {len(miss)} streams are missing or not as recorded (first: {sorted(miss.items())[:3]}); nothing is read')
    if gf and not A.allow_drop:
        raise SystemExit(f'r66_met read: recorded generation failures {dict((p, sorted(v)) for p, v in gf.items())}; rerun with --allow-drop to read without these persons, nothing is read')
    P = [p for p in PP if p not in gf]; _log('[check] generation records ok; mode', mode, 'part', part, 'persons', len(P), 'dropped', sorted(gf))
    install_wrapper(); af = lambda p, a: RC.afile(part, p, a)
    out, m5 = run_reading(mode, part, P, af, oj, ob, {p: sorted(v) for p, v in gf.items()})
    os.chmod(str(oj), 0o444); os.chmod(str(ob), 0o444); _log('wrote', oj, m5, '| boot', out['boot_md5'], '| persons', len(P), '| secs', out['secs']); return 0


def cmd_pool(A):
    mode = A.mode; oj, ob = outf(mode, 'POOL'), bootf(mode, 'POOL')
    RC.refuse_existing(oj, ob)
    for part in ('A', 'B'):
        if not (outf(mode, part).exists() and bootf(mode, part).exists()): raise SystemExit(f'r66_met pool: part {part} of {mode} has not been read')
    out, m5 = run_pool(mode, outf(mode, 'A'), outf(mode, 'B'), bootf(mode, 'A'), bootf(mode, 'B'), oj, ob)
    os.chmod(str(oj), 0o444); os.chmod(str(ob), 0o444); _log('wrote', oj, m5, 'persons', out['n']); return 0


if __name__ == '__main__':
    A = ARGS
    pass
    assert int(os.environ.get('OMP_NUM_THREADS', '0')) == 1, 'r66_met: one thread'
    sys.exit({'port': cmd_port, 'selftest': cmd_selftest, 'precheck': cmd_precheck, 'read': cmd_read, 'pool': cmd_pool}[A.cmd](A))
