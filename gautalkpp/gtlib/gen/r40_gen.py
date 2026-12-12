#!/usr/bin/env python3
"""r40 generation.  GPU (any job wrapper), python -I -B, env R30H_DH = DH40, R30H_CH = C40, R30H_PROD = 0.
r37_gen statements (r37_hdtfid/scripts/r37_gen.py, imported READ-ONLY: setup_frames / loader_of / gen / ref_frames / shards) with the r40 targets:
  test  : the person's r40 test pieces (--mode split), off <- frame-weighted mean of the person's ft_tr pieces' off (NOLEAK, all arms equal)
  all   : the person's original AB shard spans (nseg >= 17), off <- donor table (HDTF tr spans of non-target persons, default_rng(40070), persons sorted,
          spans in shard order; DH/meta/donor_all.json)
  ref   : reference-speaker split 7 (C.frames + r30_gen.install_off samp06 + PM.add_sem 'true'), = r34 / r35 generation inputs
  jeffr37 (gate only): the r37 Jeff shard test span, off <- its ft_tr span off (= r37_gen targets('jeff'))
semantic null arm: model.sem_z -> sem_null (as in r37_gen).
  gate  G-GENPORT40: (a) ref target, r35 FTSF5 seeds 0-2, nd 4 vs R35_FTSF5.npz (max |d| <= 1e-3 deg); (b) jeffr37 target, r37 FTJ seeds 0-2 vs r37 OURS.npz (bitwise)
  run   --person P --target test|all|ref --arms NAME=0:ck,1:ck,2:ck[@null] ...  -> DH/gen/<P>/<NAME>.npz (+ json, gate G-GEN40 per arm)"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r40_multiid/scripts/r40_gen.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import sys as _s, os as _o
import os, sys, json, time, argparse, pickle, hashlib
from pathlib import Path
import numpy as np
pass
from gtlib.gen import r37_gen as G37                                                                      # noqa: E402  (read-only import; its module-level dirs are r37's, not written here)
G0, GC, C, P3, PM, HDX = G37.G0, G37.GC, G37.C, G37.P3, G37.PM, G37.HDX
DH = Path(_gtpaths.src('RT/r40_multiid')); CH = Path(_gtpaths.src('J/r40_multiid'))
_gtpaths.mkdir(DH / 'gen'); _gtpaths.mkdir(CH / 'gates')
PLAN_MD5 = '8a01e50e425802aa8357c2e9e496fdc3'
R35S = Path(_gtpaths.src('RT/r35_ftsem/streams/R35_FTSF5.npz')); R35R = Path(_gtpaths.src('RT/r35_ftsem/runs'))
R37 = Path(_gtpaths.src('RT/r37_hdtfid'))
fmd5 = HDX.fmd5
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def split():
    return json.load(open(_gtpaths.split_file()))


def donor_table():
    """PLAN 4.2: donor off for every AB span (nseg >= 17) of every target person; donors = HDTF tr spans (nseg >= 17) of non-target persons in load_hdtf order"""
    p = DH / 'meta/donor_all.json'
    if p.exists(): return json.load(open(p))
    sp = split(); tg = set(sp['persons'])
    O, K = [], []
    for s in G37.shards(lambda r: r == 'tr'):
        if s['role'] == 'tr' and s['person'] not in tg: O.append(np.asarray(s['off'], np.float32).tolist()); K.append(f"{s['person']}|{s['unit']}|{s['a']}")
    rng = np.random.default_rng(40070); tab = {}
    for q in sorted(tg):
        d = pickle.load(open(sp['persons'][q]['shard'], 'rb'))
        for s in d['spans']:
            if int(s['nseg']) < 17: continue
            k = int(rng.integers(len(O))); tab[f"{q}|{s['unit']}|{s['a']}"] = dict(off=O[k], src=K[k])
    p.parent.mkdir(parents=True, exist_ok=True); json.dump(dict(n_donors=len(O), rule='default_rng(40070); persons sorted; spans in shard order', table=tab), open(p, 'w'))
    return json.load(open(p))


def targets(P, which):
    """-> list of (name, span dict with frames, off_used, off_src)"""
    if which == 'jeffr37':
        jd = pickle.load(open(R37 / 'b4/JeffFlake.pkl', 'rb')); jsp = {s['role']: s for s in jd['spans']}
        return [('JeffTest', jsp['test'], np.asarray(jsp['ft_tr']['off'], np.float32), 'jeff ft_tr span off')]
    if which == 'test':
        d = pickle.load(open(DH / 'b4' / f'{P}.pkl', 'rb')); assert d['person'] == P
        tr = [s for s in d['spans'] if s['role'] == 'ft_tr' and int(s['nseg']) >= 17]; w = np.array([int(s['n']) for s in tr], np.float64)
        off = (np.stack([np.asarray(s['off'], np.float64) for s in tr]) * w[:, None]).sum(0) / w.sum()
        return [(f"{P}|{s['unit']}|{s['a']}", s, off.astype(np.float32), 'ft_tr pieces frame-weighted mean off') for s in d['spans'] if s['role'] == 'test' and int(s['nseg']) >= 17]
    if which == 'all':
        sp = split(); d = pickle.load(open(sp['persons'][P]['shard'], 'rb')); assert d['person'] == P; tab = donor_table()['table']
        out = []
        for s in d['spans']:
            if int(s['nseg']) < 17: continue
            e = tab[f"{P}|{s['unit']}|{s['a']}"]; out.append((f"{P}|{s['unit']}|{s['a']}", s, np.asarray(e['off'], np.float32), f"donor {e['src']}"))
        return out
    raise SystemExit(which)


def gen_hdtf(tg, cks, seeds, nd, semnull):
    frs, names, T, meta = [], [], [], []
    for nm, s, off, src in tg:
        f = HDX.hdtf_frames(s); f['off'] = np.asarray(off, np.float32); frs.append(f); names.append(nm.replace('_', '').replace('|', '')); T.append(int(s['n']))
        meta.append(dict(name=nm, person=s.get('person'), unit=s['unit'], a=int(s['a']), n=int(s['n']), role=s['role'], off_src=src, off_used=np.asarray(off).tolist(),
                         off_real=np.asarray(s['off']).tolist()))
    R, rot, rec = G37.gen(frs, names, T, cks, seeds, nd, semnull)
    return R, rot, rec, T, meta, None


def gen_ref(cks, seeds, nd, semnull):
    D, ids7, T7, frs = G37.ref_frames(); rec = {}
    R, ROT = GC.gen_ld(G37.loader_of(cks, semnull, rec), ids7, T7, 'true', seeds, nd, G0.ld_of, analyse=False, t1=False, keep_rots=True, split=0)
    rot = np.stack([np.concatenate([np.asarray(r, np.float32) for r in rd]) for rd in ROT])
    return R, rot, rec, [int(t) for t in T7], [dict(name='ob', j=int(j)) for j in ids7], np.asarray(ids7)


def save(out, R, rot, rec, T, meta, ids, js_extra):
    off = np.r_[0, np.cumsum(T)].astype(np.int64); tok = {k: v for k, v in R['tok'].items()}
    extra = dict(ids=ids) if ids is not None else {}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, rot=rot, off=off, T=np.asarray(T), seeds=np.asarray(js_extra['seeds']), nd=js_extra['nd'], **extra, **tok)
    inf = R['info']; ok = bool(all(c == 1.0 for c in inf['cover']) and R['dec'][('own', 0.0)]['fallbacks'] == 0 and int(inf['n_tokens_illegal_cell']) == 0
                               and np.isfinite(rot).all() and rot.shape[1] == int(sum(T)))
    js = dict(**js_extra, rec=rec, spans=meta, out=str(out), out_md5=fmd5(out), cover=inf['cover'], fallbacks=R['dec'][('own', 0.0)]['fallbacks'],
              illegal=int(inf['n_tokens_illegal_cell']), n_tokens=int(inf['n_tokens']), ld=inf['ld'], code=fmd5(__file__), plan=PLAN_MD5, G_GEN40=ok)
    json.dump(js, open(out.with_suffix('.json'), 'w'), indent=1, default=str)
    return ok, js


def cmd_gate(A):
    G0.check_ld(); res = dict(gate='G-GENPORT40', code=fmd5(__file__))
    cks = {s: R35R / f'FTSF5_s{s}' / f'FTSF5_cl_s{s}.pt' for s in (0, 1, 2)}
    R, rot, rec, T, meta, ids = gen_ref(cks, [0, 1, 2], 4, False); z = np.load(R35S)
    res['a'] = dict(ref=str(R35S), ref_md5=fmd5(R35S), shapes=[list(rot.shape), list(z['rot'].shape)], ids_equal=bool(np.array_equal(ids, z['ids'])) if 'ids' in z else None,
                    maxabs_deg=float(np.abs(rot - z['rot'].astype(np.float32)).max()) if rot.shape == z['rot'].shape else None, rec=rec)
    res['a']['PASS'] = bool(res['a']['maxabs_deg'] is not None and res['a']['maxabs_deg'] <= 1e-3)
    cks = {s: R37 / f'runs/FTJ_s{s}/FTJ_cl_s{s}.pt' for s in (0, 1, 2)}
    R, rot, rec, T, meta, _ = gen_hdtf(targets('JeffFlake', 'jeffr37'), cks, [0, 1, 2], 4, False); z = np.load(R37 / 'gen/OURS.npz')
    res['b'] = dict(ref=str(R37 / 'gen/OURS.npz'), ref_md5=fmd5(R37 / 'gen/OURS.npz'), shapes=[list(rot.shape), list(z['rot'].shape)],
                    equal=bool(rot.shape == z['rot'].shape and np.array_equal(rot, z['rot'])), maxabs_deg=float(np.abs(rot - z['rot']).max()) if rot.shape == z['rot'].shape else None)
    res['b']['PASS'] = res['b']['equal']; res['PASS'] = bool(res['a']['PASS'] and res['b']['PASS'])
    json.dump(res, open(CH / 'gates/G-GENPORT40.json', 'w'), indent=1, default=str); log('G-GENPORT40', res['PASS'], res['a']['maxabs_deg'], res['b']['maxabs_deg'])
    sys.exit(0 if res['PASS'] else 3)


def cmd_run(A):
    G0.check_ld(); seeds = [int(x) for x in A.seeds.split(',')]; allok = True
    tg = targets(A.person, A.target) if A.target != 'ref' else None
    for spec in A.arms:
        nm, rest = spec.split('=', 1); semnull = rest.endswith('@null'); rest = rest[:-5] if semnull else rest
        cks = dict(G0.parse_ck(rest)); out = DH / 'gen' / A.person / f'{nm}.npz'
        if out.exists() and out.with_suffix('.json').exists() and json.load(open(out.with_suffix('.json'))).get('G_GEN40'): log('skip', out); continue
        t0 = time.time()
        R, rot, rec, T, meta, ids = gen_ref(cks, seeds, A.nd, semnull) if A.target == 'ref' else gen_hdtf(tg, cks, seeds, A.nd, semnull)
        ok, js = save(out, R, rot, rec, T, meta, ids, dict(name=nm, person=A.person, target=A.target, semnull=semnull, seeds=seeds, nd=A.nd, ck=rest, secs=round(time.time() - t0, 1)))
        json.dump(dict(gate='G-GEN40', person=A.person, name=nm, PASS=ok, cover=js['cover'], fallbacks=js['fallbacks'], illegal=js['illegal'], finite=bool(np.isfinite(rot).all())),
                  open(CH / 'gates' / f'G-GEN40_{A.person}_{nm}.json', 'w'), indent=1)
        log('G-GEN40', A.person, nm, ok, rot.shape, js['secs']); allok &= ok
    sys.exit(0 if allok else 3)


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['gate', 'run', 'donors']); ap.add_argument('--person'); ap.add_argument('--target', choices=['test', 'all', 'ref'])
    ap.add_argument('--arms', nargs='*', default=[]); ap.add_argument('--seeds', default='0,1,2'); ap.add_argument('--nd', type=int, default=4); A = ap.parse_args()
    pass; G0.T0 = time.time(); G0.PG.guard_emt()
    if A.cmd == 'donors': t = donor_table(); log('donors', t['n_donors'], len(t['table'])); sys.exit(0)
    {'gate': cmd_gate, 'run': cmd_run}[A.cmd](A)
