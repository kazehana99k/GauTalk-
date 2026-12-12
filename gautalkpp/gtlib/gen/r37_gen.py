#!/usr/bin/env python3
"""r37 generation on HDTF spans.  GPU (any job wrapper), python -I -B, env R30H_DH = DH37, R30H_CH = C37, R30H_PROD = 0.
Imports r30_hdtf/scripts/crit/r30_gen.py READ-ONLY through r30h_lib and calls rt_gencore.gen_ld exactly as r30_gen.run_fold_core does
(analyse=False, t1=False, keep_rots=True: R3PAS LD realisation, own0 retrieval, CFG 1.5, gsem 3.0, no limiter / clamp / rescale).
Only change: rt_gencore.setup is replaced by setup_frames(), which returns the same E dict built from a given list of bank frame dicts
(HDTF shard spans via r30h_data.hdtf_frames, sem(41) from the shard) instead of C.frames(j) / PM.add_sem / OC.rows_for (ROWS = empty word lists:
the per-draw monitor stats_of is then computed on no rows; rotations do not depend on ROWS).
NOLEAK OFF (PLAN 4): Jeff test span off <- Jeff ft_tr span off; va spans off <- off of HDTF tr spans (JeffFlake excluded) drawn with default_rng(37070).
semantic null arm: model.sem_z -> sem_null.
  gate   G-GENPORT: (A) r30_gen statements on reference-speaker split 7 (C.frames + install_off samp06), r34 Z seed 0 ckpt (sem_null patch as above), nd 4
         vs r34 stream R34_Z.npz draws 0-3 (max |d| <= 1e-3 deg); (B) setup_frames fed the SAME frame dicts must equal (A) bitwise.
  run    --name N --ck 0=p,1=p,2=p --target jeff|pool [--semnull] [--seeds 0,1,2] [--nd 4] -> DH/gen/<N>.npz (+ json, gate G-GEN37)"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r37_hdtfid/scripts/r37_gen.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import sys as _s, os as _o
import os, sys, json, time, argparse, types, pickle, hashlib
from pathlib import Path
import numpy as np
from gtlib.hdtf import r30h_lib as HL                                                                      # noqa: E402
L = HL.L
pass
from gtlib.hdtf import r30_gen as G0                                                                       # noqa: E402  (read-only import)
from gtlib.hdtf import r30h_data as HDX                                                                    # noqa: E402
GC, C, P3, PM = G0.GC, G0.C, G0.P3, G0.PM
DH = HL.DH; CH = HL.CH
JEFF = DH / 'b4/JeffFlake.pkl'; R34Z = Path(_gtpaths.src('RT/r34_lowdata/streams/R34_Z.npz'))
R34ZCK = Path(_gtpaths.src('RT/r34_lowdata/runs/Z_s0/Z_cl_s0.pt'))
amd5 = lambda a : hashlib . md5 ( np . ascontiguousarray ( a ) . tobytes ( ) ) . hexdigest ( )
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
_ORIG_SETUP = GC.setup


def setup_frames(frs_all, names):
    def setup(ids, T, cond):
        assert cond == 'true'
        D = C.data(); h = np.load(C.H_REF); de = np.load(C.DUR_EDGES); PS = P3.PS()
        frs = [frs_all[int(j)] for j in ids]; fuse = frs
        BASE = [GC.B3.slow_base(f) for f in fuse]; ROWS = [[] for _ in ids]
        c_slot, Kc = P3.load_classes(); lib, linfo = P3.library(c_slot, Kc, de=de); lg, cnt = P3.legal(lib)
        Dst = types.SimpleNamespace(spans=[dict(unit=f'{names[k]}_{k}') for k in range(len(frs_all))], meta=D.meta)
        return dict(D=Dst, h=h, de=de, PS=PS, frs=frs, fuse=fuse, minfo=None, BASE=BASE, ROWS=ROWS, lib=lib, linfo=linfo, lg=lg, cnt=cnt, meta=D.meta)
    return setup


def loader_of(cks, semnull, rec):
    def loader(g):
        ck = cks[int(g)]; m, dev_sd, bm, fmu, fsd, md5, jj = G0.load_any('dep', ck)
        sn_train = bool((jj.get('r16') or {}).get('sem_null_all'))
        if semnull or sn_train:
            _sn = m.sem_null; m.sem_z = lambda semwin, snull=None, _sn=_sn: _sn.expand(semwin.shape[0], _sn.shape[-1])
        rec[int(g)] = dict(ckpt=str(ck), md5=md5, sem_on=bool(m.sem_on), semnull_inference=bool(semnull), sem_null_all_train=sn_train)
        return m, dev_sd, bm, fmu, fsd, md5, None
    return loader


def gen(frs_all, names, T, cks, seeds, nd, semnull, patched=True):
    rec = {}
    if patched: GC.setup = setup_frames(frs_all, names)
    try:
        R, ROT = GC.gen_ld(loader_of(cks, semnull, rec), list(range(len(frs_all))), np.asarray(T, np.int64), 'true', seeds, nd, G0.ld_of,
                           analyse=False, t1=False, keep_rots=True, split=0)
    finally:
        GC.setup = _ORIG_SETUP
    rot = np.stack([np.concatenate([np.asarray(r, np.float32) for r in rd]) for rd in ROT])      # [len(seeds)*nd, sum T, 3], k = seed_index * nd + d
    return R, rot, rec


def ref_frames():
    D = C.data(); ids7, T7, _ = C.split_info(7); G0.install_off('samp06', D, ids7)
    frs = [C.frames(int(j), es=True) for j in ids7]; frs = PM.add_sem(frs, ids7, GC.SEMKIND['true'])
    return D, ids7, T7, frs


def cmd_gate(A):
    G0.check_ld(); D, ids7, T7, frs = ref_frames(); cks = {0: R34ZCK}
    # (A) unpatched r30_gen statements (setup = rt_gencore.setup on the split-7 ids)
    recA = {}
    R_A, ROT_A = GC.gen_ld(loader_of(cks, False, recA), ids7, T7, 'true', [0], 4, G0.ld_of, analyse=False, t1=False, keep_rots=True, split=0)
    rotA = np.stack([np.concatenate([np.asarray(r, np.float32) for r in rd]) for rd in ROT_A])
    z = np.load(R34Z); ref = z['rot'][:4].astype(np.float32); dA = float(np.abs(rotA - ref).max())
    # (B) patched setup fed the same frame dicts
    R_B, rotB, recB = gen(frs, ['ob'] * len(frs), T7, cks, [0], 4, False, patched=True)
    eqB = bool(np.array_equal(rotA, rotB)); tokeq = bool(all(np.array_equal(R_A['tok'][k], R_B['tok'][k]) for k in R_A['tok']))
    res = dict(gate='G-GENPORT', ckpt=str(R34ZCK), r34_stream=str(R34Z), r34_stream_md5=HDX.fmd5(R34Z), A_vs_r34_maxabs_deg=dA, B_equal_A=eqB, tokens_equal=tokeq,
               rec=recA, shapes=[list(rotA.shape), list(ref.shape)], PASS=bool(dA <= 1e-3 and eqB and tokeq), code=HDX.fmd5(__file__))
    json.dump(res, open(CH / 'gates/G-GENPORT.json', 'w'), indent=1, default=str); log('G-GENPORT', res['PASS'], dA, eqB, tokeq)
    sys.exit(0 if res['PASS'] else 3)


def shards(role_filter):
    """load_hdtf('AB') order and filters (sorted person, shard order, nseg >= 17, md5 checked) but one shard at a time, keeping only persons whose
    index role passes role_filter"""
    ixf = HDX.index_file('AB'); ix = json.load(open(ixf))
    for p in sorted(ix['persons']):
        e = ix['persons'][p]
        if not role_filter(e['role']): continue
        f = Path(e['file']); pass; d = pickle.load(open(f, 'rb')); assert d['person'] == p
        for s in d['spans']:
            if int(s['nseg']) >= 17: yield s


def donor_offs():
    """off of every HDTF tr span (JeffFlake excluded), load_hdtf('AB') order (cached in DH/meta/offdonor.npz)"""
    p = DH / 'meta/offdonor.npz'
    if p.exists(): z = np.load(p); return z['off'], [str(x) for x in z['key']]
    O, K = [], []
    for s in shards(lambda r: r == 'tr'):
        if s['role'] == 'tr' and s['person'] != 'JeffFlake': O.append(np.asarray(s['off'], np.float32)); K.append(f"{s['person']}|{s['unit']}|{s['a']}")
    p.parent.mkdir(parents=True, exist_ok=True); np.savez(p, off=np.stack(O), key=np.asarray(K)); return np.stack(O), K


def targets(which):
    """-> list of (name, span dict with frames, off_used, off_src)"""
    jd = pickle.load(open(JEFF, 'rb')); jsp = {s['role']: s for s in jd['spans']}
    out = [('JeffTest', jsp['test'], np.asarray(jsp['ft_tr']['off'], np.float32), 'jeff ft_tr span off')]
    if which == 'pool':
        va = [s for s in shards(lambda r: r == 'va') if s['role'] == 'va']
        O, K = donor_offs(); rng = np.random.default_rng(37070)
        for s in va:
            k = int(rng.integers(len(O))); out.append((s['person'], s, O[k], f'donor {K[k]}'))
    return out


def cmd_run(A):
    G0.check_ld(); tg = targets(A.target); cks = dict(G0.parse_ck(A.ck)); seeds = [int(x) for x in A.seeds.split(',')]
    frs, names, T, meta = [], [], [], []
    for nm, s, off, src in tg:
        f = HDX.hdtf_frames(s); f['off'] = np.asarray(off, np.float32); frs.append(f); names.append(nm.replace('_', '')); T.append(int(s['n']))
        meta.append(dict(name=nm, person=s.get('person', 'JeffFlake'), unit=s['unit'], a=int(s['a']), n=int(s['n']), role=s['role'], off_src=src, off_used=np.asarray(off).tolist(),
                         off_real=np.asarray(s['off']).tolist()))
    t0 = time.time(); R, rot, rec = gen(frs, names, T, cks, seeds, A.nd, A.semnull)
    off = np.r_[0, np.cumsum(T)].astype(np.int64); out = DH / 'gen' / f'{A.name}.npz'
    tok = {k: v for k, v in R['tok'].items()}
    np.savez(out, rot=rot, off=off, T=np.asarray(T), seeds=np.asarray(seeds), nd=A.nd, **tok)
    inf = R['info']; ok = bool(all(c == 1.0 for c in inf['cover']) and R['dec'][('own', 0.0)]['fallbacks'] == 0 and int(inf['n_tokens_illegal_cell']) == 0
                               and np.isfinite(rot).all() and rot.shape[1] == int(sum(T)))
    js = dict(name=A.name, target=A.target, semnull=A.semnull, seeds=seeds, nd=A.nd, ck=A.ck, rec=rec, spans=meta, out=str(out), out_md5=HDX.fmd5(out),
              cover=inf['cover'], fallbacks=R['dec'][('own', 0.0)]['fallbacks'], illegal=int(inf['n_tokens_illegal_cell']), n_tokens=int(inf['n_tokens']),
              ld=inf['ld'], secs=round(time.time() - t0, 1), code=HDX.fmd5(__file__), plan='e2ccc8adc362968917b88ddce8b852c7', G_GEN37=ok)
    json.dump(js, open(out.with_suffix('.json'), 'w'), indent=1, default=str)
    json.dump(dict(gate='G-GEN37', name=A.name, PASS=ok, cover=inf['cover'], fallbacks=js['fallbacks'], illegal=js['illegal'], finite=bool(np.isfinite(rot).all())),
              open(CH / 'gates' / f'G-GEN37_{A.name}.json', 'w'), indent=1)
    log('G-GEN37', A.name, ok, rot.shape, js['secs']); sys.exit(0 if ok else 3)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['gate', 'run']); ap.add_argument('--name'); ap.add_argument('--ck', default='')
    ap.add_argument('--target', default='jeff', choices=['jeff', 'pool']); ap.add_argument('--semnull', action='store_true')
    ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--nd', type=int, default=4); A = ap.parse_args(); G0.T0 = time.time(); G0.PG.guard_emt()
    HL.make_dirs(); (DH / 'gen').mkdir(parents=True, exist_ok=True); (CH / 'gates').mkdir(parents=True, exist_ok=True)
    {'gate': cmd_gate, 'run': cmd_run}[A.cmd](A)
