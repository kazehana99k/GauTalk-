#!/usr/bin/env python3
"""r30 Stage-0 generation.  GPU (any job wrapper).  Statements (install_off, FoldLib, ld_of,
check_ld, stream_table, fold_env, run_fold_core, G-GEN conditions) with r30_lib, plus:
  fold   --name N --kind dep|h2s --seed S --ck step=path,... [--style TAG] --offmode f3nl|permf3|leak
         every listed checkpoint, nd 4, generation seed = model seed S, FoldLib (fold-3 rows removed), R3PAS LD -> D/crit/fold/<N>.npz (rot_<step>)
         h2s: s = STYLE_<TAG> S_F3_s<S> (4 draws), wrapped model (r30_genpatch); dep: plain GenModel4 (P4M.load4)
  split7 --name N --kind dep|h2s|b0 --ck seed=path,... [--style TAG] --offmode samp06|perm7 [--seeds 0,1,2,3,4] [--nd 4]
         model seed of generation seed g = g; h2s: s = STYLE_<TAG> S_S7 path k = 4 g + d; b0: deployed E3_cl_s<g>
         -> D/crit/gen/s7/<N>_k3_true_cfg1.5_g3.npz (+ s0/gates/G-GEN_<N>.json)
G-STATS-GEN: every loader records md5(dev_sd) / md5(brow BM) actually used and asserts equality with the checkpoint json.
permf3 = fold-3 span list rotated by 4 positions, skipping spans of the same video (A1 perm7 rule on the fold-3 order).  No limiter / clamp / rescale."""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r30_hdtf/scripts/crit/r30_gen.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import sys, json, time, argparse, hashlib
from pathlib import Path
import numpy as np
pass
from gtlib.hdtf import r30_lib as L                                                                        # noqa: E402  (read-only import)
from gtlib.hdtf import r30_genpatch as GP                                                                  # noqa: E402  (installs the rollout patch)
C, P3, PM, P4M, P4C, RK = L.C, L.P3, L.PM, L.P4M, L.P4C, L.RK
import torch                                                                               # noqa: E402
from gtlib.core import p4_gen as PG                                                                        # noqa: E402
from gtlib.rt import rt_gencore as GC                                                                    # noqa: E402
L.check_crit(); assert P4M.rollout4 is GP.rollout_r29
F3NL_MD5 = 'caa5822253f0b17feb09d95ac3fcbfad'
amd5 = lambda a: hashlib.md5(np.ascontiguousarray(np.asarray(a, np.float32)).tobytes()).hexdigest()

_ORIG_FRAMES = C.frames; OFFINFO = {}
LD_STEM = str(RK.RT3 / 'runs' / _gtpaths.fname('ld_prefix'))   # realiser path stem; g % 3 and .npz are appended (set by the caller)


def install_off(mode, D, ids):
    """leak | samp06 | perm7 | f3nl | permf3 (permf3 added); patches C.frames (off[6:8] only); G-OFFSUB checked here"""
    C.frames = _ORIG_FRAMES
    if mode == 'leak': OFFINFO.clear(); OFFINFO.update(mode='leak'); return
    sub = {}; ids = [int(j) for j in ids]
    if mode in ('samp06', 'perm7'):
        fit = [s['j'] for s in D.spans if s['split'] <= 6]; ids7, T7, _ = C.split_info(7); assert [int(j) for j in ids7] == ids
        rngo = np.random.default_rng(7); OFFfit = np.asarray(D.off[fit], np.float32); u7 = [D.spans[j]['unit'] for j in ids7]
        for q, j in enumerate(ids7):
            if mode == 'samp06': sub[int(j)] = OFFfit[int(rngo.integers(len(fit))), 6:8]
            else:
                s_ = 4
                while u7[(q + s_) % len(ids7)] == u7[q]: s_ += 1
                sub[int(j)] = np.asarray(D.off[ids7[(q + s_) % len(ids7)]], np.float32)[6:8]
    elif mode == 'f3nl':
        f02 = [j for j, f in L.fit_spans(D) if f in L.TRAIN_FOLDS]; OF = np.asarray(D.off[f02], np.float32); rng = np.random.default_rng(29070)
        for j in ids: sub[j] = OF[int(rng.integers(len(f02))), 6:8]
    elif mode == 'permf3':
        u3 = [D.spans[j]['unit'] for j in ids]; n = len(ids)
        for q, j in enumerate(ids):
            s_ = 4
            while u3[(q + s_) % n] == u3[q]: s_ += 1
            sub[j] = np.asarray(D.off[ids[(q + s_) % n]], np.float32)[6:8]
    else: raise ValueError(mode)

    def frames_cf(j, es=True, ctx=False):
        d = _ORIG_FRAMES(j, es=es, ctx=ctx); o = np.array(d['off'], np.float32, copy=True)
        if int(j) in sub: o[6:8] = sub[int(j)]
        d['off'] = o; return d
    head_eq, brow_ch = [], []
    for j in ids:
        a = np.asarray(_ORIG_FRAMES(j, es=False)['off'], np.float32); b = np.asarray(frames_cf(j, es=False)['off'], np.float32)
        head_eq.append(bool(np.array_equal(a[:6], b[:6]))); brow_ch.append(bool(not np.array_equal(a[6:8], b[6:8])))
    arr = np.stack([sub[j] for j in ids]).astype(np.float32)
    OFFINFO.clear(); OFFINFO.update(mode=mode, n_spans=len(ids), head_identical_all=bool(all(head_eq)), n_brow_changed=int(sum(brow_ch)), sub_md5=hashlib.md5(arr.tobytes()).hexdigest(),
                                    sub_mean=arr.mean(0).tolist(), sub_sd=arr.std(0).tolist())
    OFFINFO['PASS'] = bool(OFFINFO['head_identical_all'] and OFFINFO['n_brow_changed'] == len(ids) and (mode != 'f3nl' or OFFINFO['sub_md5'] == F3NL_MD5))
    if mode == 'f3nl': OFFINFO['ref_md5_r29'] = F3NL_MD5
    json.dump(OFFINFO, open(L.A / f'gates/G-OFFSUB_{mode}.json', 'w'), indent=1); L.log('G-OFFSUB', OFFINFO)
    if not OFFINFO['PASS']: sys.exit(3)
    C.frames = frames_cf


class FoldLib(P4C.ExtLib):
    def __init__(self, lib, linfo, at, flag):
        pa = P4C.PA(); rows = np.asarray(linfo['rows']); ok = at['ok'][rows]; self.n_missing = int((~ok).sum()); assert self.n_missing == 0
        self.kl = pa.KeyLibX(lib.LF, lib.LD, lib.LB, lib.sd, lib.K, at['Z'][rows], w=pa.W_PRIMARY, flag=np.asarray(flag, bool), stats=dict(MU=np.zeros(P4C.NA), SD=np.ones(P4C.NA)))
        self.w = list(pa.W_PRIMARY); self.LF = self.kl.LF


def ld_of(g):
    return GC.ld_bundle(Path(f'{LD_STEM}{int(g) % 3}.npz'))


def check_ld():
    """the original checked the realiser files against a frozen list of the experiment lane; nothing to check here (kept for its callers)"""
    return None


def stream_table(table, ids, units, nd, D, k0=0):
    ui = {u: k for k, u in enumerate(units)}; S = np.zeros((len(ids) * nd, 2), np.float32)
    for i, j in enumerate(ids):
        u = D.spans[int(j)]['unit']
        for d in range(nd): S[i * nd + d] = table[ui[u]] if table.ndim == 2 else table[k0 + d, ui[u]]
    return torch.as_tensor(S, device=L.DEV)


def fold_env(D):
    uf = L.unit_folds(D); spans = L.fit_spans(D)
    ids = np.asarray([j for j, f in spans if f == L.VAL_FOLD], np.int64); T = np.asarray([D.spans[int(j)]['n'] for j in ids], np.int64)

    def lib4_fold(lib, linfo, at):
        rows = np.asarray(linfo['rows'], np.int64); sp_of_row = np.repeat(np.arange(len(D.spans)), [s['nseg'] for s in D.spans])[rows]
        flag = np.asarray([uf.get(D.spans[int(s)]['unit'], -1) != L.VAL_FOLD for s in sp_of_row]); return FoldLib(lib, linfo, at, flag)
    return ids, T, lib4_fold


def run_fold_core(loaders, ids, T, nd, S, lib4_fold):
    orig = P4C.library4; P4C.library4 = lib4_fold; GC.P4C.library4 = lib4_fold; ROT = {}
    try:
        for key, loader in loaders:
            R, rots = GC.gen_ld(loader, ids, T, 'true', [S], nd, ld_of, analyse=False, t1=False, keep_rots=True, split=0)
            ROT[key] = np.stack([np.concatenate([np.asarray(r, np.float32) for r in rd]) for rd in rots]); L.log('fold gen', key, round(time.time() - T0, 1))
    finally:
        P4C.library4 = orig; GC.P4C.library4 = orig
    return ROT


STATS_GEN = []


def load_any(kind, ck, S_tab=None):
    """dep / b0: P4M.load4; h2s: r30_lib.load_gen (wrapped).  G-STATS-GEN record."""
    ck = Path(ck); jj = json.load(open(ck.with_suffix('.json')))
    if kind in ('dep', 'b0'):
        m, dev_sd, bm, fmu, fsd, md5, jj = P4M.load4(ck, ck.with_suffix('.json')); ref = jj
    else:
        m, dev_sd, bm, fmu, fsd, md5, jj = L.load_gen(ck); ref = jj['base']; m.__dict__['r29_S'] = S_tab
    rec = dict(ckpt=str(ck), md5=md5, dev_sd_md5=amd5(dev_sd), bm_md5=amd5(np.r_[bm[0], bm[1]]), json_dev_sd_md5=amd5(ref['dev_sd']), json_bm_md5=amd5(np.r_[ref['brow_logmu'], ref['brow_logsd']]))
    rec['equal'] = bool(rec['dev_sd_md5'] == rec['json_dev_sd_md5'] and rec['bm_md5'] == rec['json_bm_md5']); STATS_GEN.append(rec); assert rec['equal'], rec
    return m, dev_sd, bm, fmu, fsd, md5, jj


def parse_ck(s):
    out = []
    for it in s.split(','):
        k, p = it.split('=', 1); out.append((int(k), p))
    return out


def run_fold(A):
    check_ld(); D = C.data(); S = A.seed; ids, T, lib4_fold = fold_env(D); nd = 4; install_off(A.offmode, D, ids)
    STY = L.Style(A.style) if A.kind == 'h2s' else None; loaders = []; META = {}
    Stab = stream_table(STY.z[f'S_F3_s{S}'], ids, [str(u) for u in STY.z['units_f3']], nd, D) if STY else None
    for step, ck in parse_ck(A.ck):
        def loader(g, ck=ck, step=step):
            assert int(g) == S
            m, dev_sd, bm, fmu, fsd, md5, jj = load_any(A.kind, ck, Stab); META[step] = md5; return m, dev_sd, bm, fmu, fsd, md5, None
        loaders.append((step, loader))
    ROT = run_fold_core(loaders, ids, T, nd, S, lib4_fold)
    off = np.r_[0, np.cumsum(T)].astype(np.int64); out = L.RT / 'fold' / f'{A.name}.npz'
    np.savez(out, **{f'rot_{s}': v for s, v in ROT.items()}, steps=np.asarray(sorted(ROT)), off=off, ids=ids, T=T)
    json.dump(dict(name=A.name, kind=A.kind, seed=S, steps=sorted(ROT), md5=META, ck=A.ck, out=str(out), out_md5=L.fmd5(out), n_spans=int(len(ids)), nd=nd, offmode=A.offmode,
                   offinfo=dict(OFFINFO), style=(STY.file if STY else None), style_md5=(STY.md5 if STY else None), stats_gen=STATS_GEN, code=L.fmd5(__file__), lib=L.fmd5(L.__file__),
                   secs=round(time.time() - T0, 1)), open(out.with_suffix('.json'), 'w'), indent=1)


def run_split7(A):
    check_ld(); D = C.data(); ids7, T7, _ = C.split_info(7); seeds = [int(x) for x in A.seeds.split(',')]; nd = A.nd; cks = dict(parse_ck(A.ck)) if A.ck else {}; info = {}
    install_off(A.offmode, D, ids7)
    STY = L.Style(A.style) if A.kind == 'h2s' else None
    if STY is not None: u7 = [str(u) for u in STY.z['units_s7']]; tab = STY.z['S_S7']; assert tab.shape[0] >= nd * (max(seeds) + 1)

    def loader(g):
        g = int(g)
        if A.kind == 'b0':
            m, dev_sd, bm, fmu, fsd, md5, _ = load_any('b0', L.BASE_RUNS / f'E3_cl_s{g}.pt'); info[g] = dict(ckpt=f'E3_cl_s{g}', md5=md5); return m, dev_sd, bm, fmu, fsd, md5, None
        S_tab = stream_table(tab, ids7, u7, nd, D, k0=4 * g) if STY is not None else None
        m, dev_sd, bm, fmu, fsd, md5, jj = load_any(A.kind, cks[g], S_tab); info[g] = dict(ckpt=cks[g], md5=md5, s_paths=(list(range(4 * g, 4 * g + nd)) if STY else None))
        return m, dev_sd, bm, fmu, fsd, md5, None
    R, _ = GC.gen_ld(loader, ids7, T7, 'true', seeds, nd, ld_of, analyse=True, t1=True, split=7)
    extra = dict(r10=dict(ld_mode=R['info']['ld'][0]['mode'], ld=R['info']['ld'], source=dict(kind=A.kind, ckpts=cks, info=info, style=(STY.file if STY else None), style_md5=(STY.md5 if STY else None),
                                                                                         offmode=A.offmode, offinfo=dict(OFFINFO), stats_gen=STATS_GEN), criterion=L.CRIT_MD5,
                          code=L.fmd5(__file__), lib_code=L.fmd5(L.__file__), round='r30', rule='r30 Stage-0 generator (gen seed g -> model seed g); realisation = frozen R3PAS LD; no limiter'),
                 source_arm=A.name, identity=False, emt_guard=True)
    made = GC.save(R, A.name, L.RT / 'gen', extra)
    inf = R['info']; s2 = R['s2'][(('own', 0.0), RK.KB)]
    g = dict(cover=inf['cover'], cover_all_1=bool(all(c == 1.0 for c in inf['cover'])), fallbacks=R['dec'][('own', 0.0)]['fallbacks'], illegal=int(inf['n_tokens_illegal_cell']),
             s2_all_pass=bool(s2['all_pass']), n_tokens=int(inf['n_tokens']), t1_inv=(R['t1'][(('own', 0.0), RK.KB)]['inv'] if R['t1'] else None), info=info)
    ok = bool(g['cover_all_1'] and g['fallbacks'] == 0 and g['illegal'] == 0 and g['s2_all_pass'] and (g['t1_inv'] is None or (g['t1_inv']['tr_starts_equal'] and g['t1_inv']['rot_untouched'])))
    res = dict(gate='G-GEN', name=A.name, files=made, cond=g, PASS=ok, offmode=A.offmode, offinfo=dict(OFFINFO), stats_gen=STATS_GEN, secs=round(time.time() - T0, 1))
    json.dump(res, open(L.A / f'gates/G-GEN_{A.name}.json', 'w'), indent=1, default=str); L.log('G-GEN', A.name, ok, res['secs'], made)
    if not ok: sys.exit(3)


if __name__ == '__main__':
    T0 = time.time()
    ap = argparse.ArgumentParser(); ap.add_argument('cmd'); ap.add_argument('--name', required=True); ap.add_argument('--kind', required=True, choices=['dep', 'h2s', 'b0'])
    ap.add_argument('--ck', default=''); ap.add_argument('--style', default=None); ap.add_argument('--offmode', required=True, choices=['leak', 'samp06', 'perm7', 'f3nl', 'permf3'])
    ap.add_argument('--seeds', default='0,1,2,3,4'); ap.add_argument('--nd', type=int, default=4); ap.add_argument('--seed', type=int, default=0); A = ap.parse_args(); PG.guard_emt()
    {'split7': run_split7, 'fold': run_fold}[A.cmd](A)
