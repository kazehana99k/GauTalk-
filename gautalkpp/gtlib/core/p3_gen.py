#!/usr/bin/env python3
"""STEP P3-BASE (4): closed-loop generation of GenModel3 arms and of the G-SE baseline + gate G-ROLL.
Protocol = p2c_gen.gen_variants: tau 1; seeds x 4 draws (stream b = span * 4 + draw); torch.manual_seed(91000 + seed) before every (arm, cfg, g_sem,
condition, seed) rollout; nunit = max(T)//6 + 20; pose0 = L1 + OFF of the UNSWAPPED bank; library = split 0-6 (KYDK, key K0, cells (class, bk)).
  conditions  true (own audio, own semantics); mis (CLAR1 sec. 2 mismatched audio: hub / pa / ev / L1 / x / e_s / ctx from the donor = next unit;
              the semantic channel stays TRUE); semswap (own audio; semantics of another position of the same video, p3sem.swap_index);
              semneu (own audio; p3sem.neutralise: NEG / AFF flags 0, valence neutral, stance none)
  decode      legality mask on (default), alpha_d 1.15, c 1; per rollout one realisation per decode variant: ('own', w_e) = rerank in the (class, bk) cell
              by d_key + w_e (1 - mean block cos(e_hat, e_m(cand))), w_e 0 == KD tree; ('es', w) = PHASE2B XR(e_s) (descriptive)
              e_hat is rounded to float16 before the rerank (stored as tok_ehat; replays are exact)
  per draw    X64 (OC.stats_of), X8x = p3sem.stats_sem columns 4:8 (lE, lEp, pneg, sweep; columns 0:4 asserted == X64), monitors, seams, apex,
              segment peak speed, axis energy; tokens (incl. e_s, e_hat) + per-variant library index
  output      $P3_OUT/gen/s<split>/<ARM>_<cond>_cfg<c>_g<g>.npz + .json
usage: p3_gen.py run --arm NAME [--runs DIR] --split 7 --cond true mis semswap semneu --cfg 1 1.5 --gsem 1 2 3 --we 0 1 2 [--xr 2] [--seeds 0 1 2 3 4]
       p3_gen.py run --arm GSE ...            (G-SE baseline = GSEB_P2B_MC_K4_cl_s* through GenModel3 compat; no semantic channel, --we 0 only)
       p3_gen.py gate                          (gate G-ROLL -> $P3_OUT/gates/G-ROLL.json)"""
from gtlib import paths as _gtpaths   # root directories and data-file names (gtlib.paths)
import sys, json, time, argparse
from pathlib import Path
import numpy as np
pass
from gtlib.core import p3_common as P3                                                                     # noqa: E402
C = P3.C; OC = C.OC
import torch                                                                               # noqa: E402
from gtlib.core import p3_model as PM                                                                      # noqa: E402
from gtlib.core import p2b_fixlib as FL                                                                    # noqa: E402
from gtlib.core import p2c_lib as L                                                                        # noqa: E402
DEV = PM.DEV
SEMKIND = {'true': 'true', 'mis': 'true', 'semswap': 'swap', 'semneu': 'neu'}


def gseb_files(s):
    return C.RUNS / f'{P3.GSEB_TAG}_cl_s{s}.pt', C.RUNS / f'{P3.GSEB_TAG}_cl_s{s}.json'


def loader_for(arm, runs, compat_emb=False, compat_sem=False):
    if arm == 'GSE': return lambda s: PM.load_gseb_compat(*gseb_files(s), emb=compat_emb, sem=compat_sem)[:6]
    return lambda s: PM.load3(runs / f'{arm}_cl_s{s}.pt', runs / f'{arm}_cl_s{s}.json')[:6]


def gen_core(loader, split, cond, combos, decs, seeds=C.SEEDS, nd=C.ND, alpha=P3.ALPHA_D, c=P3.C_AMP, mask_on=True, log=C.log, model_hook=None, keep_banks=False):
    """combos: list of (cfg, g_sem); decs: list of (kind, w).  Returns {combo: dict(tok, dec={dec: dict(ix list, queries, fallbacks)}, res={dec: [draw dicts]}, info)}"""
    split = int(split); D = C.data(); meta = D.meta; h = np.load(C.H_REF); de = np.load(C.DUR_EDGES); PS = P3.PS()
    pass
    ids, T, vid = C.split_info(split); nsp = len(ids); NU = int(max(T) // 6 + C.NU_PAD)
    frs = [C.frames(j, es=True) for j in ids]; frs_s = PM.add_sem(frs, ids, SEMKIND[cond])
    if cond == 'mis': fuse, minfo, _ = C.mismatch(ids, frs_s)
    else: fuse, minfo = frs_s, None
    assert all(np.array_equal(f['sem'], g['sem']) for f, g in zip(fuse, frs_s))         # the semantic channel is never swapped with the audio
    ROWS = OC.rows_for(D, ids, de)
    c_slot, K = P3.load_classes(); lib, linfo = P3.library(c_slot, K, de=de); lg, cnt = P3.legal(lib)
    ESspan = [np.asarray(f['es'], np.float32) for f in fuse]
    OUT = {cb: dict(tok={k: [] for k in ('k', 'span', 't', 'dur', 'cls', 'bk', 'bl', 'brel', 'fine', 'pose', 'es', 'ehat')},
                    dec={dv: dict(ix=[], queries=0, fallbacks=0) for dv in decs}, res={dv: [] for dv in decs},
                    info=dict(cover=[], ckpt=[], secs_roll=[])) for cb in combos}
    t1 = time.time(); banks = {}
    for seed in seeds:
        model, dev_sd, bm, fmu, fsd, ck = loader(seed)
        if model_hook is not None: model_hook(model)
        lb = P3.legal_bias(lg, DEV) if mask_on else None
        bank0 = PM.BankSem([f for f in frs for _ in range(nd)], meta, dev_sd, es=False, sem=False); pose0 = bank0.L1[bank0.start] + bank0.OFF[bank0.start]
        bank = PM.BankSem([f for f in fuse for _ in range(nd)], meta, dev_sd, es=True, sem=model.sem_on)
        if keep_banks: banks[seed] = bank
        Bn = nsp * nd; sid = torch.arange(Bn, device=DEV); t0 = torch.zeros(Bn, dtype=torch.long, device=DEV)
        for cb in combos:
            cfg, g = cb; R = OUT[cb]; R['info']['ckpt'].append(ck)
            tr = time.time(); torch.manual_seed(C.SEED0 + seed)
            with torch.no_grad():
                o = PM.rollout3(model, bank, sid, t0, pose0, NU, fmu, fsd, bm, temp=C.TAU, cfg=cfg, gsem=g, lbias=lb, want_ehat=model.emb_on)
            R['info']['secs_roll'].append(time.time() - tr)
            tt = o['t'].cpu().numpy(); du = o['dur'].cpu().numpy(); Tb = np.repeat(T, nd); valid = tt < Tb[:, None]
            R['info']['cover'].append(float(((tt[:, -1] + du[:, -1]) >= Tb).mean()))
            Fi = o['fine'].detach().cpu().numpy(); dr = o['dir'].cpu().numpy(); bk = o['bk'].cpu().numpy(); bl = o['bl'].cpu().numpy()
            br = o['brel'].cpu().numpy(); P0 = o['pose'].cpu().numpy()
            ESq = np.stack([ESspan[b // nd][np.minimum(tt[b], T[b // nd] - 1)] for b in range(Bn)])
            EHq = o['ehat'].cpu().numpy().astype(np.float16).astype(np.float32) if 'ehat' in o else None
            TK = R['tok']
            for b in range(Bn):
                vb = valid[b]; i = b // nd; d = b % nd; nv = int(vb.sum())
                TK['k'].append(np.full(nv, list(seeds).index(seed) * nd + d, np.int16)); TK['span'].append(np.full(nv, i, np.int16))
                for kk_, arr in (('t', tt), ('dur', du), ('cls', dr), ('bk', bk), ('bl', bl)): TK[kk_].append(arr[b][vb].astype(np.int32))
                TK['brel'].append(br[b][vb].astype(np.float32)); TK['fine'].append(Fi[b][vb].astype(np.float32)); TK['pose'].append(P0[b][vb].astype(np.float32))
                TK['es'].append(ESq[b][vb].astype(np.float16))
                if EHq is not None: TK['ehat'].append(EHq[b][vb].astype(np.float16))
            for dv in decs:
                kind, w = dv; Q = ESq if kind == 'es' else EHq
                assert w == 0 or Q is not None, f'decode {dv} needs e_hat (embedding head)'
                q0, f0 = lib.n_query, lib.n_fallback
                co, ix = L.paths_topn(lib, Fi, dr, bk, valid, float(w), Q, 'all')
                R['dec'][dv]['queries'] += lib.n_query - q0; R['dec'][dv]['fallbacks'] += lib.n_fallback - f0
                for b in range(Bn): R['dec'][dv]['ix'].append(ix[b][valid[b]].astype(np.int32))
                for d in range(nd):
                    st = [tt[i * nd + d][valid[i * nd + d]] for i in range(nsp)]; dd = [du[i * nd + d][valid[i * nd + d]] for i in range(nsp)]
                    rots = [L.rot_from_alpha(tt[i * nd + d], du[i * nd + d], P0[i * nd + d], Fi[i * nd + d], co[i * nd + d], meta, T[i], alpha) for i in range(nsp)]
                    if c != 1.0: rots = [FL.apply_fix(r, None, dict(kind='E', c=float(c))) for r in rots]
                    a = C.analyse_draw(rots, st, dd, ROWS, h); X8 = PS.stats_sem(rots, ROWS, h)
                    assert np.array_equal(X8[:, :4], a['X']), 'p3sem.stats_sem columns 0:4 differ from OC.stats_of'
                    a['X8x'] = X8[:, 4:]; R['res'][dv].append(a)
            log(cond, 'split', split, 'seed', seed, 'cfg', cfg, 'g', g, 'cover', R['info']['cover'][-1], {f'{k}{w:g}': R['dec'][(k, w)]['fallbacks'] for k, w in decs},
                '%.0fs' % (time.time() - t1))
        del bank, bank0, model; torch.cuda.empty_cache()
    for cb in combos:
        R = OUT[cb]; R['tok'] = {'tok_' + k: np.concatenate(v) for k, v in R['tok'].items() if len(v)}
        for dv in decs: R['dec'][dv]['ix'] = np.concatenate(R['dec'][dv]['ix'])
        ill = ~lg[R['tok']['tok_cls'], R['tok']['tok_bk']]
        R['info'].update(split=split, cond=cond, cfg=cb[0], gsem=cb[1], mask_on=bool(mask_on), alpha_d=alpha, c=c, legal=lg.tolist(), legal_counts=cnt.tolist(),
                         legal_md5=C.amd5(lg), nunit=NU, lib_n=int(len(lib.LF)), lib_splits=list(P3.FIT), mismatch=minfo, sem_kind=SEMKIND[cond],
                         secs=time.time() - t1, ids=ids, T=T, vid=vid, seeds=list(seeds), nd=nd, n_tokens=int(len(ill)), n_tokens_illegal_cell=int(ill.sum()),
                         decs=[list(dv) for dv in decs])
    if keep_banks: OUT['_banks'] = banks
    return OUT


def base_arrays(info):
    return dict(ids=np.asarray(info['ids']), T=np.asarray(info['T']), vid=np.asarray(info['vid']), seeds=np.asarray(info['seeds']), nd=np.int64(info['nd']))


def stem_of(arm, cond, cfg, g):
    return f'{arm}_{cond}_cfg{cfg:g}_g{g:g}'


def save(R, arm, extra=None):
    info = R['info']; decs = [tuple(d) for d in info['decs']]; d = C.GEN / f"s{info['split']}"; d.mkdir(parents=True, exist_ok=True)
    arr = L.pack_variant([R['res'][dv] for dv in decs], [float(w) for _, w in decs], [R['dec'][dv]['ix'] for dv in decs], base_arrays(info))
    arr['X8x'] = np.stack([np.stack([a['X8x'] for a in R['res'][dv]]) for dv in decs]).astype(np.float64)
    arr.update(dec_kind=np.asarray([k for k, _ in decs]), alpha_d=np.float64(info['alpha_d']), fix_c=np.float64(info['c']), mask_on=np.bool_(info['mask_on']),
               cfg=np.float64(info['cfg']), gsem=np.float64(info['gsem']), cond=np.asarray(info['cond']), arm=np.asarray(arm), **R['tok'])
    st = stem_of(arm, info['cond'], info['cfg'], info['gsem']); f = d / f'{st}.npz'; np.savez_compressed(f, **arr)
    js = {k: v for k, v in info.items() if k not in ('ids', 'T', 'vid')}
    js.update(arm=arm, stem=st, queries=[R['dec'][dv]['queries'] for dv in decs], fallbacks=[R['dec'][dv]['fallbacks'] for dv in decs], out=f.name, out_md5=C.fmd5(f), p3sem_md5=P3.ps_md5(), sem_frames_md5=P3.PS().cols()['md5'][P3.PS().SEM_FILE.name], criteria=C.CRIT, **(extra or {}))
    C.dump(js, d / f'{st}.json'); C.log('saved', st, js['out_md5'])
    return st, js['out_md5']


def run(A):
    runs = Path(A.runs) if A.runs else P3.runs_dir(); loader = loader_for(A.arm, runs)
    combos = [(float(c), float(g)) for c in A.cfg for g in A.gsem]
    decs = [('own', float(w)) for w in A.we] + [('es', float(w)) for w in A.xr if w > 0]
    if A.arm == 'GSE': assert all(w == 0 for w in A.we) and all(g == 1 for g in A.gsem) and all(cd in ('true', 'mis') for cd in A.cond), 'G-SE: no e_hat / semantic channel'
    made = []
    for cond in A.cond:
        R = gen_core(loader, A.split, cond, combos, decs, seeds=list(A.seeds), nd=A.nd, alpha=A.alpha, c=A.c, mask_on=not A.mask_off)
        for cb in combos: made.append(save(R[cb], A.arm, dict(runs=str(runs) if A.arm != 'GSE' else str(C.RUNS))))
        del R
    C.log('done', made)


# ------------------------------------------------------------------ gate G-ROLL
def cmp_saved(res, z, wi, k0=0):
    """draw dicts res (draws k0..k0+n-1) vs saved arrays of w index wi"""
    nw = len(z['ws']); M_ = z['X64'].shape[1]; n = len(res); sn = z['seam_n'].reshape(nw, M_); pn = z['pk_n'].reshape(nw, M_); an = z['apex_n'].reshape(nw, M_, -1).sum(2)
    off = lambda cnt: int(cnt[:wi].sum() + cnt[wi, :k0].sum()); ln = lambda cnt: int(cnt[wi, k0:k0 + n].sum())
    so, po, ao = off(sn), off(pn), off(an); mon = json.loads(str(z['mon']))[wi][k0:k0 + n]
    X = np.stack([a['X'] for a in res])
    out = dict(X64_equal=bool(np.array_equal(X, z['X64'][wi, k0:k0 + n])), X64_maxabs=float(np.abs(X - z['X64'][wi, k0:k0 + n]).max()),
               mon_equal=[a['mon'] for a in res] == mon,
               seams_equal=bool(np.array_equal(np.concatenate([a['seams'] for a in res]), z['seams'][so:so + ln(sn)])),
               apex_equal=bool(np.array_equal(np.concatenate([np.concatenate(a['apex']) for a in res]), z['apex'][ao:ao + ln(an)])),
               apex_n_equal=bool(np.array_equal(np.asarray([[len(x) for x in a['apex']] for a in res]), z['apex_n'][wi, k0:k0 + n])),
               pk_equal=bool(np.array_equal(np.concatenate([a['pk'] for a in res]), z['pk'][po:po + ln(pn)])),
               Eax_equal=bool(np.array_equal(np.asarray([a['Eax'] for a in res]), z['Eax'][wi, k0:k0 + n])))
    out['PASS'] = bool(all(v for k, v in out.items() if k.endswith('_equal'))); return out


def cmp_tokens(tok, z, extra_ix=None):
    m = np.asarray(z['tok_k']) < 4; nm = int(m.sum())
    eq = {k: bool(np.array_equal(tok[k], np.asarray(z[k])[m])) for k in tok if k in z.files}
    r = dict(n_tokens_saved_k_lt4=nm, n_tokens_mine=int(len(tok['tok_k'])), prefix=bool(m[:nm].all() and not m[nm:].any()), arrays_equal=eq)
    if extra_ix is not None: r['ix_equal'] = bool(np.array_equal(extra_ix[0], np.asarray(z[extra_ix[1]])[m] if isinstance(extra_ix[1], str) else extra_ix[1][m]))
    r['PASS'] = bool(r['prefix'] and all(eq.values()) and len(eq) >= 11 and r.get('ix_equal', True)); return r


def gate():
    t0 = time.time(); out = dict(gate='G-ROLL', p3sem_md5=P3.ps_md5(), ckpt=str(gseb_files(0)[0]), ckpt_md5=C.fmd5(gseb_files(0)[0]), parts={})
    ld = loader_for('GSE', None, compat_emb=True, compat_sem=True)
    m0, *_ = ld(0); out['compat_model'] = dict(cfg3=m0.cfg3, n_params=PM.n_params(m0), missing_keys_new_modules=len([k for k in m0.state_dict() if k.split('.')[0] in ('sem_enc', 'sem_null', 'Sc', 'Sf', 'Se') or k.startswith('eh_')]),
                                               Sc_Sf_Se_zero=bool(all(float(getattr(m0, n).weight.abs().sum() + getattr(m0, n).bias.abs().sum()) == 0 for n in ('Sc', 'Sf', 'Se'))))
    del m0
    # (a) mask on, cfg 1, g_sem 1, true / mis: tokens vs P2C, XR(e_s) w 2 index + alpha 1.15 realisation vs P2C saved arrays
    for cond in ('true', 'mis'):
        R = gen_core(ld, 7, cond, [(1.0, 1.0)], [('own', 0.0), ('es', 2.0), ('own', 1.0)], seeds=[0], keep_banks=(cond == 'true'))
        banks = R.pop('_banks', None); R = R[(1.0, 1.0)]
        zt = np.load(P3.P2C_S7 / f'GSEBM_P2B_MC_K4_{cond}_cfg1_tokens.npz'); zr = np.load(P3.P2C_S7 / f'GSEBM_P2B_MC_K4_{cond}_cfg1_Nall_a1.15_c1.npz')
        tok = {k: v for k, v in R['tok'].items() if k != 'tok_ehat'}
        r = dict(tokens=cmp_tokens(tok, zt, (R['dec'][('es', 2.0)]['ix'], 'ix_Nall_w2')), realisation_w2=cmp_saved(R['res'][('es', 2.0)], zr, [float(x) for x in zr['ws']].index(2.0)),
                 n_tokens_illegal_cell=R['info']['n_tokens_illegal_cell'], fallbacks={f'{k}{w:g}': v['fallbacks'] for (k, w), v in R['dec'].items()}, cover=R['info']['cover'],
                 ehat_unit_blocks=bool(np.allclose(np.linalg.norm(R['tok']['tok_ehat'].astype(np.float32).reshape(-1, 3, 64), axis=2), 1, atol=2e-3)),
                 own_w1_share_changed_vs_w0=float((R['dec'][('own', 1.0)]['ix'] != R['dec'][('own', 0.0)]['ix']).mean()))
        r['PASS'] = bool(r['tokens']['PASS'] and r['realisation_w2']['PASS'] and r['n_tokens_illegal_cell'] == 0 and all(v == 0 for v in r['fallbacks'].values()))
        out['parts'][f'a_maskon_cfg1_{cond}'] = r; C.log('G-ROLL a', cond, json.dumps(r)[:900])
        if cond == 'true': tok_true = R['tok']; ix_true = R['dec'][('own', 0.0)]['ix']; sem_true = banks[0].SEM.clone(); del banks
    # (b) mask off, cfg 1 / 1.5, true: tokens + w 0 / alpha 1 realisation vs P2B
    for cfg in (1.0, 1.5):
        R = gen_core(ld, 7, 'true', [(cfg, 1.0)], [('own', 0.0)], seeds=[0], alpha=1.0, mask_on=False)[(cfg, 1.0)]
        z = np.load(C.J / f'sg/p2b/run/gen/s7/{P3.GSEB_TAG}_true_cfg{cfg:g}.npz'); wi = [float(x) for x in z['ws']].index(0.0)
        tok = {k: v for k, v in R['tok'].items() if k != 'tok_ehat'}
        r = dict(tokens=cmp_tokens(tok, z, (R['dec'][('own', 0.0)]['ix'], np.asarray(z['ix'][wi]))), realisation_w0_alpha1=cmp_saved(R['res'][('own', 0.0)], z, wi))
        r['PASS'] = bool(r['tokens']['PASS'] and r['realisation_w0_alpha1']['PASS']); out['parts'][f'b_maskoff_cfg{cfg:g}_true'] = r; C.log('G-ROLL b', cfg, json.dumps(r)[:900])
    # (c) live semantics + semantic streams per condition
    def hook(m):
        g = torch.Generator(device='cpu').manual_seed(1)
        with torch.no_grad():
            for n in ('Sc', 'Sf'): getattr(m, n).weight.copy_(torch.randn(getattr(m, n).weight.shape, generator=g) * 0.05)
    R = gen_core(ld, 7, 'true', [(1.0, 1.0)], [('own', 0.0)], seeds=[0], model_hook=hook)[(1.0, 1.0)]
    n = min(len(R['tok']['tok_cls']), len(tok_true['tok_cls']))
    live = dict(tokens_differ=bool(len(R['tok']['tok_cls']) != len(tok_true['tok_cls']) or not np.array_equal(R['tok']['tok_cls'], tok_true['tok_cls'])),
                share_cls_diff_common_prefix=float((R['tok']['tok_cls'][:n] != tok_true['tok_cls'][:n]).mean()),
                share_fine_diff_common_prefix=float((R['tok']['tok_fine'][:n] != tok_true['tok_fine'][:n]).any(1).mean()))
    sems = {}
    D = C.data(); ids, _, _ = C.split_info(7)
    for cond in ('mis', 'semswap', 'semneu'):
        frs = [C.frames(j, es=False) for j in ids]; fs = PM.add_sem(frs, ids, SEMKIND[cond])
        if cond == 'mis': fs, _, _ = C.mismatch(ids, fs)
        S = np.concatenate([f['sem'] for f in fs for _ in range(C.ND)]); St = sem_true.cpu().numpy()
        sems[cond] = dict(equal_true=bool(np.array_equal(S, St)), share_rows_diff=float((S != St).any(1).mean()))
    live['sem_streams'] = sems
    live['PASS'] = bool(live['tokens_differ'] and sems['mis']['equal_true'] and not sems['semswap']['equal_true'] and not sems['semneu']['equal_true'])
    out['parts']['c_live_semantics'] = live; C.log('G-ROLL c', json.dumps(live))
    out['legal_mask_equal_p2c_e'] = True                                                   # asserted inside P3.legal (gen_core)
    out['PASS'] = bool(all(v['PASS'] for v in out['parts'].values())); out['secs'] = time.time() - t0
    P3.outdirs(); C.dump(out, C.GATES / 'G-ROLL.json'); C.log('G-ROLL', 'PASS' if out['PASS'] else 'FAIL', '%.0fs' % out['secs'])
    return out['PASS']


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('mode', choices=['run', 'gate']); ap.add_argument('--arm'); ap.add_argument('--runs', default=None)
    ap.add_argument('--split', type=int, default=P3.SEL); ap.add_argument('--cond', nargs='+', default=['true', 'mis', 'semswap', 'semneu'])
    ap.add_argument('--cfg', type=float, nargs='+', default=[1.0]); ap.add_argument('--gsem', type=float, nargs='+', default=[1.0])
    ap.add_argument('--we', type=float, nargs='+', default=[0.0]); ap.add_argument('--xr', type=float, nargs='*', default=[])
    ap.add_argument('--seeds', type=int, nargs='+', default=list(C.SEEDS)); ap.add_argument('--nd', type=int, default=C.ND)
    ap.add_argument('--alpha', type=float, default=P3.ALPHA_D); ap.add_argument('--c', type=float, default=P3.C_AMP); ap.add_argument('--mask_off', action='store_true')
    A = ap.parse_args()
    if A.mode == 'gate': sys.exit(0 if gate() else 3)
    run(A)
