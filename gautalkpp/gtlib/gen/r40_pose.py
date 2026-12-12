#!/usr/bin/env python3
"""r40 pose-level metrics per person on the TEST pieces.  CPU (any job wrapper), project environment, python -I -B.
the r31 / r33 statements (r31_lib.span_vec / RefStats / read and r33_lib.span_vec / ref_of / read imported unchanged), generalised to several pieces:
  reference statistics from the person's ft_tr REAL pieces: span vectors summed over pieces (additive sufficient statistics), JS upper edges p99.5 and onset
  threshold p85 over the concatenated per-piece quantities / ctx, window-feature scale = std over the concatenated per-piece window features;
  (one piece = exactly the single-piece statements).  Blocks = consecutive 200-frame blocks inside each test piece (remainder dropped).
  Bootstrap per person: blocks x seeds (3), multinomial weights, B 2000, one default_rng(40018) used for the persons in sorted order; common to all arms.
  gate     G-POSEPORT40: the r37 Jeff test span / ft_tr span and r37 streams with default_rng(37018) must reproduce r37 out/POSE_JEFF.json (|d| <= 1e-9)
  persons  -> out/POSE_R40.json + DH/pose/BOOT_POSE_R40.npz (per-person replicate arrays of the paired differences, for the population verdict)"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r40_multiid/scripts/r40_pose.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import sys, json, time, hashlib, pickle
from pathlib import Path
import numpy as np
J = Path(_gtpaths.src('J')); C40 = J / 'r40_multiid'; DH = Path(_gtpaths.src('RT/r40_multiid'))
R37 = Path(_gtpaths.src('RT/r37_hdtfid'))
pass; pass; sys.dont_write_bytecode = True
from gtlib.metrics import r31_lib as L                                                                        # noqa: E402
from gtlib.metrics import r33_lib as L33                                                                      # noqa: E402
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
PLAN_MD5 = '8a01e50e425802aa8357c2e9e496fdc3'; BL = 200; B = 2000
DIST = {'FD_kin': 'm', 'FD_win': 'm', 'WDIV': 'abs', 'BA': 'abs', 'L1': 'm', 'L1c': 'm', 'W1_w': 'm', 'W1_a': 'm', 'JS_w': 'm', 'JS_a': 'm',
        'SDR_p': 'alog', 'SDR_y': 'alog', 'SDR_r': 'alog', 'P_FID': 'm', 'P_FID_c': 'm', 'P_FID_GT': 'm', 'FGD': 'm', 'FGD_c': 'm', 'CCA': 'abs'}
ARMS = ('FTSF', 'FTSFNULL', 'PT', 'PTNULL', 'SC')
PAIRS = (('FTSF', 'PT'), ('FTSF', 'SC'), ('PT', 'SC'), ('FTSF', 'FTSFNULL'), ('PT', 'PTNULL'))
KEEP = ('FD_kin', 'FGD', 'FGD_c', 'P_FID', 'P_FID_c', 'W1_w', 'W1_a', 'SDR_y', 'CCA', 'WDIV')


def ctx_of(f):
    pa = np.asarray(f['pa'], np.float64); return np.c_[(pa[:, 0] > 0.5).astype(np.float64), pa[:, 1], pa[:, 2]]


def summ(v):
    v = np.asarray(v, float); b = v[1:][np.isfinite(v[1:])]
    return dict(est=float(v[0]), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else None,
                ci_bonf3=[float(np.percentile(b, 0.8333)), float(np.percentile(b, 99.1667))] if len(b) else None)


def one(tr_sp, te_sp, arm_rot, rng, nseed=3):
    """tr_sp / te_sp: lists of span dicts (frames pose / pa); arm_rot: {name: (rot [M, sum T_test, 3], seed [M], src)} on the concatenated test pieces.
    Returns (R replicate dicts per arm incl. REAL, meta)."""
    rtr = [s['frames']['pose'][:, :3].astype(np.float64) for s in tr_sp]; ctr = [ctx_of(s['frames']) for s in tr_sp]
    rte = [s['frames']['pose'][:, :3].astype(np.float64) for s in te_sp]; cte = [ctx_of(s['frames']) for s in te_sp]
    thr = float(np.percentile(np.concatenate([c[:, 2] for c in ctr]), 85))
    Qs = [L.quantities(r, L.ER.euler_to_R(r)) for r in rtr]
    js_hi = np.array([np.percentile(np.concatenate([q[k] for q in Qs]), 99.5) for k in range(L.NQ)])
    scw = np.concatenate([L.win_feats(r) for r in rtr]).std(0); scw = np.where(scw > 1e-8, scw, 1.0)
    VF = sum(L.span_vec(r, c[:, 2], thr, js_hi) for r, c in zip(rtr, ctr)); kin = VF[L.LAY['kin']]
    fs = np.sqrt(np.maximum(np.diag(kin[10:].reshape(9, 9)) / kin[0] - (kin[1:10] / kin[0]) ** 2, 0)); sck = np.where(fs > 1e-8, fs, 1.0)
    REF = L.RefStats(VF, sck, scw); enc = L33.Enc(); REF33 = L33.ref_of(sum(L33.span_vec(r, c, enc) for r, c in zip(rtr, ctr)))
    o = np.r_[0, np.cumsum([len(r) for r in rte])]
    blk = [(i, slice(b * BL, (b + 1) * BL)) for i, r in enumerate(rte) for b in range(len(r) // BL)]; NBLK = len(blk)

    def vecs(rot):
        M = len(rot); A = np.zeros((M, NBLK, L.FLAT)); Bv = np.zeros((M, NBLK, L33.FLAT))
        for d in range(M):
            for b, (i, s) in enumerate(blk):
                x = rot[d, o[i]:o[i + 1]][s]; A[d, b] = L.span_vec(x, cte[i][s, 2], thr, js_hi, rte[i][s]); Bv[d, b] = L33.span_vec(x, cte[i][s], enc)
        return A, Bv
    arms = {'REAL': dict(rot=np.concatenate(rte)[None], seed=np.zeros(1, int))}
    for nm, (rot, seed, src) in arm_rot.items():
        assert rot.shape[1:] == (o[-1], 3) and np.isfinite(rot).all(), (nm, rot.shape, o[-1]); arms[nm] = dict(rot=rot, seed=seed)
    V31, V33 = {}, {}
    for nm, a in arms.items(): V31[nm], V33[nm] = vecs(a['rot'])
    names = [n for n in arms if n != 'REAL']; R = {}

    def agg(nm, w, u):
        s = arms[nm]['seed']; ws = u[s]
        return np.einsum('d,b,dbf->f', ws, w, V31[nm]), np.einsum('d,b,dbf->f', ws, w, V33[nm])
    for rep in range(B + 1):
        w = np.ones(NBLK) if rep == 0 else rng.multinomial(NBLK, np.full(NBLK, 1 / NBLK)).astype(float)
        u = np.ones(nseed) if rep == 0 else rng.multinomial(nseed, np.full(nseed, 1 / nseed)).astype(float)
        xr31, xr33 = agg('REAL', w, np.ones(1) * 1.0)
        gt = L33.ref_of(xr33); rr = {**L.read(xr31, REF), **L33.read(xr33, REF33, gt)}
        R.setdefault('REAL', []).append(rr)
        for nm in names:
            x31, x33 = agg(nm, w, u); oo = {**L.read(x31, REF), **L33.read(x33, REF33, gt)}
            d = {}
            for k, how in DIST.items():
                if k not in oo: continue
                d[k] = oo[k] if how == 'm' else (abs(oo[k] - rr[k]) if how == 'abs' else abs(np.log(oo[k])) if oo[k] and oo[k] > 0 else np.nan)
            oo['_dist'] = d; R.setdefault(nm, []).append(oo)
    meta = dict(thr_onset=thr, js_hi=js_hi.tolist(), n_ref=int(sum(len(r) for r in rtr)), n_test=int(o[-1]), n_blocks=NBLK, n_tr_pieces=len(rtr), n_te_pieces=len(rte))
    return R, names, meta


def tables(R, names, pairs):
    keys = [k for k in R['REAL'][0] if not k.startswith('_')]; out = dict(raw={}, dist={}, paired={})
    out['raw']['REAL'] = {k: summ([r[k] for r in R['REAL']]) for k in keys}
    for nm in names:
        out['raw'][nm] = {k: summ([r[k] for r in R[nm]]) for k in keys if k in R[nm][0]}
        out['dist'][nm] = {k: summ([r['_dist'][k] for r in R[nm]]) for k in DIST if k in R[nm][0]['_dist']}
    for a, b in pairs:
        if a in names and b in names:
            out['paired'][f'{a}-{b}'] = {k: summ([ra['_dist'][k] - rb['_dist'][k] for ra, rb in zip(R[a], R[b])]) for k in DIST if k in R[a][0]['_dist']}
    return out


def gen_arm(p, nm):
    z = np.load(DH / 'gen' / p / f'{nm}.npz'); nd = int(z['nd']); rot = z['rot'].astype(np.float64)
    return rot, np.arange(len(rot)) // nd, str(DH / 'gen' / p / f'{nm}.npz')


def cmd_gate():
    jd = pickle.load(open(R37 / 'b4/JeffFlake.pkl', 'rb')); sp = {s['role']: s for s in jd['spans']}
    arms = {}
    for nm in ('OURS', 'PT', 'OURSNULL'):
        z = np.load(R37 / 'gen' / f'{nm}.npz'); off = z['off']; nd = int(z['nd']); rot = z['rot'][:, off[0]:off[1]].astype(np.float64); arms[nm] = (rot, np.arange(len(rot)) // nd, nm)
    R, names, meta = one([sp['ft_tr']], [sp['test']], arms, np.random.default_rng(37018))
    ours = tables(R, names, [(a, b) for a in names for b in names if a != b]); ref = json.load(open(J / 'r37_hdtfid/out/POSE_JEFF.json'))
    worst = 0.0; n = 0; miss = []
    for sec in ('raw', 'dist', 'paired'):
        for arm, d in ours[sec].items():
            if arm not in ref[sec]: continue
            for k, v in d.items():
                r = ref[sec][arm].get(k)
                if r is None: miss.append(f'{sec}/{arm}/{k}'); continue
                for f in ('est', 'ci', 'ci_bonf3'):
                    a_, b_ = np.asarray(v[f], float), np.asarray(r[f], float)
                    dd = float(np.nanmax(np.abs(a_ - b_))) if a_.shape == b_.shape and np.isfinite(a_).any() else (0.0 if np.array_equal(np.isnan(a_), np.isnan(b_)) else np.inf)
                    worst = max(worst, dd); n += 1
    ok = bool(n > 0 and worst <= 1e-9)
    json.dump(dict(gate='G-POSEPORT40', n_compared=n, worst_abs=worst, missing=miss[:20], meta=meta, PASS=ok, code=fmd5(__file__)), open(C40 / 'gates/G-POSEPORT40.json', 'w'), indent=1)
    log('G-POSEPORT40', ok, n, worst); sys.exit(0 if ok else 3)


def cmd_persons():
    t0 = time.time(); sp = json.load(open(_gtpaths.split_file())); P = sorted(sp['persons']); rng = np.random.default_rng(40018)
    GF = json.load(open(C40 / 'out/GENFAIL_R40.json'))['fail']                             # GEN-FAIL arms have no stream; the replicate weights do not depend on the arms
    out = dict(kind='R40_POSE', plan=PLAN_MD5, code=fmd5(__file__), boot=dict(B=B, seed=40018, unit='blocks (200 frames) x seeds, persons sorted, one generator'), persons={})
    BS = {}
    for p in P:
        d = pickle.load(open(DH / 'b4' / f'{p}.pkl', 'rb')); assert d['person'] == p
        tr = [s for s in d['spans'] if s['role'] == 'ft_tr' and int(s['nseg']) >= 17]; te = [s for s in d['spans'] if s['role'] == 'test' and int(s['nseg']) >= 17]
        arms = {nm: gen_arm(p, nm) for nm in ARMS if nm not in GF.get(p, [])}
        assert all((DH / 'gen' / p / f'{nm}.npz').exists() == (nm in arms) for nm in ARMS), p
        R, names, meta = one(tr, te, arms, rng); tb = tables(R, names, PAIRS)
        out['persons'][p] = dict(meta=meta, gen_fail=GF.get(p, []), arms={nm: dict(src=arms[nm][2], md5=fmd5(arms[nm][2]), draws=int(len(arms[nm][0]))) for nm in arms}, **tb)
        for a, b in PAIRS:
            if a not in arms or b not in arms: continue
            for k in KEEP:
                BS[f'{p}__{a}-{b}__{k}'] = np.asarray([ra['_dist'][k] - rb['_dist'][k] for ra, rb in zip(R[a], R[b])], float)
        for nm in names:
            for k in KEEP: BS[f'{p}__{nm}__{k}'] = np.asarray([r['_dist'][k] for r in R[nm]], float)
        log(p, meta['n_blocks'], 'blocks', {f'{a}-{b}': round(tb['paired'][f'{a}-{b}']['FD_kin']['est'], 3) for a, b in PAIRS[:2] if f'{a}-{b}' in tb['paired']}, round(time.time() - t0, 1))
    (DH / 'pose').mkdir(exist_ok=True); np.savez_compressed(DH / 'pose/BOOT_POSE_R40.npz', **BS)
    out['boot_file'] = str(DH / 'pose/BOOT_POSE_R40.npz'); out['boot_md5'] = fmd5(DH / 'pose/BOOT_POSE_R40.npz'); out['secs'] = round(time.time() - t0, 1)
    json.dump(out, open(C40 / 'out/POSE_R40.json', 'w'), indent=1, default=float); log('wrote POSE_R40', out['secs'])


if __name__ == '__main__':
    pass
    {'gate': cmd_gate, 'persons': cmd_persons}[sys.argv[1]]()
