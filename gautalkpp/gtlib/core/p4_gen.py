#!/usr/bin/env python3
"""STEP P4-BUILD: split-7 closed-loop generation of GenModel4 arms and of the reference arms.
Protocol == p3c_gen.gen_core_c with w_c 0 (3C selected S2 only): tau 1; seeds x 4 draws (stream b = span * 4 + draw); torch.manual_seed(91000 + seed) before
every (condition, seed) rollout; nunit = max(T)//6 + 20; pose0 = L1 + OFF of the UNSWAPPED bank; library = split 0-6 (KYDK; KYDK4 extended key for E2 / E3);
legality mask on; conditions true / mis (CLAR1 donor audio, semantics TRUE) / semneu / semswap.
  rollout    p4_model.rollout4 (flags off == p3b_core.rollout3b with g_emb = g_sem); g_sem on the intent / attribute heads, audio cfg on the class head
  decode     body own0 (w_e 0): KYDK4.paths_x(F, z(A)) for E2 / E3, L.paths_topn(w 0) otherwise; flags-off reference arms may also use own<w> / es<w>
  realise    p3b_core.realise_cal (per-decode fit calibration: alpha_d -> s_ax -> E c 1) -> p3c_core.hermite_blend(k) per stream (S2 invariants asserted)
             -> analyse_draw + stats_sem;  k list (default 3; 0 = no blend)
  T1         true condition, every k >= 2 variant (the realised rotation of that variant): tr_from + p3d_fix.t1_translation (exlib e15b9b7f, ref_fit beta);
             token-start translation and the rotation asserted unchanged; stiff.py unit statistics for SQ (tr_from) and T1 translation -> unitstats npz
  fidelity   E2 / E3, true condition, largest k: realised attributes of the final rotation (p4attr.span_attr_matrix) vs the sampled z(A) -> json attr_fidelity
  output     $P3_OUT/gen/s<split>/<OUTARM>_k<k>_<cond>_cfg<c>_g<g_sem>.npz + .json (p3 gen format; gsem = g_sem; tok_att = sampled z(A), tok_att_raw = the same
             attributes in raw units [YD, log(ns+1), logpeak] (z * sd + mu); tok_ehat = e fed downstream)
  e_m        never read: P3.emt is replaced by a function that raises while this module generates (gate G4-NOEM b)
usage: p4_gen.py --arm NAME [--runs DIR] --out_arm LABEL --cfg C --gsem G --decs own0 [...] --cond true mis semneu semswap (--calib_dir DIR | --cal dec=FILE ... | --identity)
                 [--ks 3] [--seeds 0 1 2 3 4] [--nd 4] [--split 7] [--attr_dir DIR]"""
from gtlib import paths as _gtpaths   # root directories and data-file names (gtlib.paths)
import sys, json, time, argparse
from pathlib import Path
import numpy as np
pass
from gtlib.core import p3_common as P3                                                                     # noqa: E402
C = P3.C; OC = C.OC
import torch                                                                               # noqa: E402
from gtlib.core import p3_model as PM                                                                      # noqa: E402
from gtlib.core import p2c_lib as L                                                                        # noqa: E402
from gtlib.core import p3_gen as PG3                                                                       # noqa: E402  (unchanged copy: base_arrays)
from gtlib.core import p3b_core as B3                                                                      # noqa: E402
from gtlib.core import p3c_core as C3                                                                      # noqa: E402
from gtlib.core import p3d_fix as FX                                                                       # noqa: E402
from gtlib.core import p4_common as P4C                                                                    # noqa: E402
from gtlib.core import p4_model as P4M                                                                     # noqa: E402
ST = FX.ST
DEV = PM.DEV
SEMKIND = {'true': 'true', 'mis': 'true', 'semswap': 'swap', 'semneu': 'neu'}


def _no_emt(*a, **k):
    raise RuntimeError('G4-NOEM: e_m_target must never be read during generation')


def guard_emt():
    P3.emt = _no_emt; PM.P3.emt = _no_emt
    return True


def default_runs(arm):
    return {'GEMBMLM': P4C.MLM_RUNS, 'GEMBPOE': P4C.GEMB_RUNS_A, 'GEMB': P4C.GEMB_RUNS_A, 'GSE': C.RUNS}.get(arm, P3.runs_dir())


def loader_for(arm, runs):
    if arm == 'GSE': return lambda s: P4M.load_gseb4(C.RUNS / f'{P3.GSEB_TAG}_cl_s{s}.pt', C.RUNS / f'{P3.GSEB_TAG}_cl_s{s}.json', emb=False, sem=False)[:6]
    return lambda s: P4M.load4(Path(runs) / f'{arm}_cl_s{s}.pt', Path(runs) / f'{arm}_cl_s{s}.json')[:6]


# ------------------------------------------------------------------ calibrations (3B procedure, p4_calib) and their files
def cal_name(arm, cfg, gsem, kind, w):
    return f'CAL4_{arm}_cfg{float(cfg):g}_gs{float(gsem):g}_{B3.dec_label(kind, w)}.json'


def load_cal4(p):
    js = json.load(open(p))
    if js.get('kind') == 'p3b_calibration': return B3.Cal.load(p)                         # 3B file (SEM full decode reference)
    assert js.get('kind') == 'p4_calibration', p
    return B3.Cal(js['alpha_d'], js['s_ax'], src=str(p), md5=C.fmd5(p), info=dict(fold=js.get('fold'), arm=js.get('arm'), cfg=js.get('cfg'), gemb=js.get('gsem'),
                                                                                   decode=js.get('decode'), identity=bool(js.get('identity', False))))


def load_cals(decs, arm, cfg, gsem, calib_dir=None, cal_files=None, identity=False):
    if identity: return {dv: B3.Cal.identity() for dv in decs}
    out = {}; cal_files = cal_files or {}
    for dv in decs:
        lab = B3.dec_label(*dv); p = Path(cal_files[lab]) if lab in cal_files else Path(calib_dir) / cal_name(arm, cfg, gsem, *dv)
        assert p.exists(), f'missing calibration {p}'; out[dv] = load_cal4(p)
    return out


# ------------------------------------------------------------------ shared pieces (generation and calibration)
def retrieve(model, lib, lib4, Fi, dr, bk, valid, dv, ESq, EHq, Zq):
    """library rows + path codes of one decode.  E2 / E3 body: extended key; everything else == p3 / 3B / 3C (L.paths_topn)"""
    kind, w = dv
    if getattr(model, 'extra_attrs', False):
        assert kind == 'own' and float(w) == 0.0, 'E2 / E3: body decode own0 only'
        return lib4.paths_x(Fi, Zq, dr, bk, valid)
    Q = ESq if kind == 'es' else EHq; assert w == 0 or Q is not None, f'decode {dv} needs a query'
    return L.paths_topn(lib, Fi, dr, bk, valid, float(w), Q, 'all')


def needs_attrs(arm, runs, seed):
    """True when the arm's checkpoint (json cfg4) has the attribute head (E2 / E3) -> the attribute table must be loaded"""
    if arm == 'GSE': return False
    js = json.load(open(Path(runs) / f'{arm}_cl_s{int(seed)}.json')); return bool((js.get('cfg4') or {}).get('extra_attrs'))


def check_model_decs(model, decs, gsem):
    if model.any4: assert all(dv == ('own', 0.0) for dv in decs), 'phase-4 arms: body decode own0 only (w_e 0)'
    if not model.sem_on: assert float(gsem) == 1.0, 'g_sem needs the semantic channel'


def t1_streams(ex, ref):
    return dict(ex=ex, ref=ref, beta=ref.beta)


def gen_core4(loader, split, cond, cfg, gsem, decs, cals, ks=(P4C.K_BLEND,), seeds=C.SEEDS, nd=C.ND, mask_on=True, at=None, t1=True, fid=True, log=C.log, roll_hook=None):
    """one (cfg, g_sem), one condition.  Returns R: tok, dec {dv: ix / counters}, res {(dv, k): [draw dicts]}, s2 {(dv, k): counts}, t1 {(dv, k): Acc pair + inv}, info"""
    split = int(split); D = C.data(); meta = D.meta; h = np.load(C.H_REF); de = np.load(C.DUR_EDGES); PS = P3.PS()
    pass
    ids, T, vid = C.split_info(split); nsp = len(ids); NU = int(max(T) // 6 + C.NU_PAD)
    frs = [C.frames(j, es=True) for j in ids]; frs_s = PM.add_sem(frs, ids, SEMKIND[cond])
    if cond == 'mis': fuse, minfo, _ = C.mismatch(ids, frs_s)
    else: fuse, minfo = frs_s, None
    assert all(np.array_equal(f['sem'], g['sem']) for f, g in zip(fuse, frs_s))         # the semantic channel is never swapped with the audio
    BASE = [B3.slow_base(f) for f in fuse]
    ROWS = OC.rows_for(D, ids, de)
    c_slot, K = P3.load_classes(); lib, linfo = P3.library(c_slot, K, de=de); lg, cnt = P3.legal(lib)
    lib4 = P4C.library4(lib, linfo, at) if at is not None else None
    ESspan = [np.asarray(f['es'], np.float32) for f in fuse]
    do_t1 = bool(t1 and cond == 'true'); do_fid = bool(fid and cond == 'true' and at is not None); kfid = max(ks)
    if do_t1:
        ex = FX.ExLib.load(P4C.EXLIB); assert np.array_equal(np.asarray(lib.LF), ex.LF), 'ExLib rows != library rows'
        ref = ST.Ref.load(P4C.REF_FIT); pass; units = [D.spans[j]['unit'] for j in ids]; U = sorted(set(units))
    R = dict(tok={k: [] for k in ('k', 'span', 't', 'dur', 'cls', 'bk', 'bl', 'brel', 'fine', 'pose', 'es', 'ehat', 'att', 'att_raw')},
             dec={dv: dict(ix=[], queries=0, fallbacks=0) for dv in decs}, res={(dv, k): [] for dv in decs for k in ks},
             s2={(dv, k): dict(n_junctions=0, n_right=0, n_left=0, n_frames_modified=0, n_streams=0, all_pass=True) for dv in decs for k in ks},
             t1={(dv, k): dict(SQ=ST.Acc(U), T1=ST.Acc(U), inv=dict(tr_starts_equal=True, rot_untouched=True, streams=0)) for dv in decs for k in ks if k >= 2} if do_t1 else {},
             info=dict(cover=[], ckpt=[], secs_roll=[]), fid={dv: np.zeros((P4C.NA, 7)) for dv in decs})
    t1_ = time.time(); flags = None
    for seed in seeds:
        model, dev_sd, bm, fmu, fsd, ck = loader(seed); check_model_decs(model, decs, gsem)
        flags = dict(intent_first=bool(getattr(model, 'intent_first', False)), extra_attrs=bool(getattr(model, 'extra_attrs', False)), dual_path=bool(getattr(model, 'dual_path', False)))
        assert not flags['extra_attrs'] or lib4 is not None, 'E2 / E3 generation needs the attribute table'
        lb = P3.legal_bias(lg, DEV) if mask_on else None
        bank0 = PM.BankSem([f for f in frs for _ in range(nd)], meta, dev_sd, es=False, sem=False); pose0 = bank0.L1[bank0.start] + bank0.OFF[bank0.start]
        bank = PM.BankSem([f for f in fuse for _ in range(nd)], meta, dev_sd, es=True, sem=model.sem_on)
        Bn = nsp * nd; sid = torch.arange(Bn, device=DEV); t0 = torch.zeros(Bn, dtype=torch.long, device=DEV)
        R['info']['ckpt'].append(ck); tr = time.time(); torch.manual_seed(C.SEED0 + seed)
        with torch.no_grad():
            o = P4M.rollout4(model, bank, sid, t0, pose0, NU, fmu, fsd, bm, temp=C.TAU, cfg=cfg, gsem=gsem, lbias=lb, want_ehat=model.emb_on)
        R['info']['secs_roll'].append(time.time() - tr)
        tt = o['t'].cpu().numpy(); du = o['dur'].cpu().numpy(); Tb = np.repeat(T, nd); valid = tt < Tb[:, None]
        R['info']['cover'].append(float(((tt[:, -1] + du[:, -1]) >= Tb).mean()))
        Fi = o['fine'].detach().cpu().numpy(); dr = o['dir'].cpu().numpy(); bk = o['bk'].cpu().numpy(); bl = o['bl'].cpu().numpy()
        br = o['brel'].cpu().numpy(); P0 = o['pose'].cpu().numpy()
        ESq = np.stack([ESspan[b // nd][np.minimum(tt[b], T[b // nd] - 1)] for b in range(Bn)])
        EHq = o['ehat'].cpu().numpy().astype(np.float16).astype(np.float32) if 'ehat' in o else None
        Zq = o['att'].cpu().numpy().astype(np.float64) if 'att' in o else None
        TK = R['tok']
        for b in range(Bn):
            vb = valid[b]; i = b // nd; d = b % nd; nv = int(vb.sum())
            TK['k'].append(np.full(nv, list(seeds).index(seed) * nd + d, np.int16)); TK['span'].append(np.full(nv, i, np.int16))
            for kk_, arr in (('t', tt), ('dur', du), ('cls', dr), ('bk', bk), ('bl', bl)): TK[kk_].append(arr[b][vb].astype(np.int32))
            TK['brel'].append(br[b][vb].astype(np.float32)); TK['fine'].append(Fi[b][vb].astype(np.float32)); TK['pose'].append(P0[b][vb].astype(np.float32))
            TK['es'].append(ESq[b][vb].astype(np.float16))
            if EHq is not None: TK['ehat'].append(EHq[b][vb].astype(np.float16))
            if Zq is not None:
                TK['att'].append(Zq[b][vb].astype(np.float32)); TK['att_raw'].append((Zq[b][vb] * at['sd'] + at['mu']).astype(np.float32))   # raw [YD, log(ns+1), logpeak]
        if roll_hook is not None: roll_hook(seed, dict(o=o, model=model, valid=valid))
        for dv in decs:
            cal = cals[dv]; q0, f0 = lib.n_query, lib.n_fallback; lq0 = (lib4.n_query, lib4.n_fallback) if lib4 is not None else (0, 0)
            co, ix = retrieve(model, lib, lib4, Fi, dr, bk, valid, dv, ESq, EHq, Zq)
            dq = lib.n_query - q0 + ((lib4.n_query - lq0[0]) if lib4 is not None else 0); dfb = lib.n_fallback - f0 + ((lib4.n_fallback - lq0[1]) if lib4 is not None else 0)
            R['dec'][dv]['queries'] += dq; R['dec'][dv]['fallbacks'] += dfb
            for b in range(Bn): R['dec'][dv]['ix'].append(ix[b][valid[b]].astype(np.int32))
            for d in range(nd):
                st = [tt[i * nd + d][valid[i * nd + d]] for i in range(nsp)]; dd = [du[i * nd + d][valid[i * nd + d]] for i in range(nsp)]
                rots0 = [B3.realise_cal(tt[i * nd + d], du[i * nd + d], P0[i * nd + d], Fi[i * nd + d], co[i * nd + d], meta, T[i], cal, BASE[i], c=1.0) for i in range(nsp)]
                for k in ks:
                    if k >= 2:
                        rots = [C3.hermite_blend(r_, st[i], k) for i, r_ in enumerate(rots0)]; S2 = R['s2'][(dv, k)]
                        for i in range(nsp):
                            cb = C3.check_blend(rots0[i], rots[i], st[i], k); assert cb['PASS'], ('S2 invariant violated', i, cb)
                            for kk_ in ('n_junctions', 'n_right', 'n_left', 'n_frames_modified'): S2[kk_] += cb[kk_]
                            S2['n_streams'] += 1
                    else:
                        rots = rots0
                    a = C.analyse_draw(rots, st, dd, ROWS, h); X8 = PS.stats_sem(rots, ROWS, h)
                    assert np.array_equal(X8[:, :4], a['X']), 'p3sem.stats_sem columns 0:4 differ from OC.stats_of'
                    a['X8x'] = X8[:, 4:]; R['res'][(dv, k)].append(a)
                    if do_t1 and k >= 2:
                        TT = R['t1'][(dv, k)]
                        for i in range(nsp):
                            b = i * nd + d; m = valid[b]; t_ = tt[b][m]; du_ = du[b][m]; P0_ = P0[b][m]; Fi_ = Fi[b][m]; rows = ix[b][m].astype(np.int64); n = int(T[i])
                            tr_sq = C.tr_from(t_, du_, P0_, Fi_, n); r_keep = np.array(rots[i], copy=True)
                            tr_t1 = FX.t1_translation(tr_sq, rots[i], t_, du_, rows, ex, ref.beta)
                            TT['inv']['tr_starts_equal'] &= FX.starts_equal(tr_t1, tr_sq, t_, n); TT['inv']['rot_untouched'] &= bool(np.array_equal(r_keep, rots[i]))
                            TT['inv']['streams'] += 1; s_rel = t_.astype(np.int64) - int(t_[0])
                            TT['SQ'].add(units[i], ST.stream_stats(rots[i], tr_sq, s_rel, du_.astype(np.int64), ref))
                            TT['T1'].add(units[i], ST.stream_stats(rots[i], tr_t1, s_rel, du_.astype(np.int64), ref))
                        assert TT['inv']['tr_starts_equal'] and TT['inv']['rot_untouched'], ('T1 invariant violated', TT['inv'])
                    if do_fid and k == kfid and Zq is not None:                            # realised attributes of the final rotation vs the sampled z(A)
                        PA = P4C.PA(); FS = R['fid'][dv]
                        for i in range(nsp):
                            b = i * nd + d; m = valid[b] & (tt[b] < int(T[i]) - 1); s0 = tt[b][m].astype(np.int64)
                            Zr = (PA.span_attr_matrix(rots[i], s0, du[b][m].astype(np.int64)) - at['mu']) / at['sd']; Zs = Zq[b][m]
                            for a_ in range(P4C.NA):
                                x, y = Zs[:, a_], Zr[:, a_]; FS[a_] += [len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum(), np.abs(x - y).sum()]
        log(cond, 'split', split, 'seed', seed, 'cfg', cfg, 'gsem', gsem, 'cover', R['info']['cover'][-1], {B3.dec_label(*dv): R['dec'][dv]['fallbacks'] for dv in decs},
            '%.0fs' % (time.time() - t1_))
        del bank, bank0, model; torch.cuda.empty_cache()
    R['tok'] = {'tok_' + k: np.concatenate(v) for k, v in R['tok'].items() if len(v)}
    for dv in decs: R['dec'][dv]['ix'] = np.concatenate(R['dec'][dv]['ix'])
    ill = ~lg[R['tok']['tok_cls'], R['tok']['tok_bk']]
    al = sorted({cals[dv].alpha_d for dv in decs})
    R['info'].update(split=split, cond=cond, cfg=float(cfg), gsem=float(gsem), mask_on=bool(mask_on), alpha_d=(al[0] if len(al) == 1 else float('nan')), c=1.0,
                     calibration={B3.dec_label(*dv): cals[dv].tag() for dv in decs}, legal=lg.tolist(), legal_counts=cnt.tolist(), legal_md5=C.amd5(lg), nunit=NU,
                     lib_n=int(len(lib.LF)), lib_splits=list(P3.FIT), mismatch=minfo, sem_kind=SEMKIND[cond], secs=time.time() - t1_, ids=ids, T=T, vid=vid, seeds=list(seeds),
                     nd=nd, n_tokens=int(len(ill)), n_tokens_illegal_cell=int(ill.sum()), decs=[list(dv) for dv in decs], ks=list(ks), flags=flags,
                     attr=(P4C.attr_tag(at) if at is not None else None), key_ext=(dict(w=lib4.w, n_missing_lib=lib4.n_missing) if lib4 is not None else None),
                     slow_base='L1[:, :3] + off[:3] of the bank frames', t1_applied=do_t1, attr_fidelity_applied=bool(do_fid))
    return R


def pack_k(R, k):
    info = R['info']; decs = [tuple(d) for d in info['decs']]
    arr = L.pack_variant([R['res'][(dv, k)] for dv in decs], [float(w) for _, w in decs], [R['dec'][dv]['ix'] for dv in decs], PG3.base_arrays(info))
    arr['X8x'] = np.stack([np.stack([a['X8x'] for a in R['res'][(dv, k)]]) for dv in decs]).astype(np.float64)
    cal = info['calibration']; labs = [B3.dec_label(*dv) for dv in decs]
    arr.update(dec_kind=np.asarray([kd for kd, _ in decs]), alpha_d=np.float64(info['alpha_d']), fix_c=np.float64(1.0), mask_on=np.bool_(info['mask_on']),
               cfg=np.float64(info['cfg']), gsem=np.float64(info['gsem']), gemb=np.float64(info['gsem']), cond=np.asarray(info['cond']),
               alpha_d_dec=np.asarray([cal[l]['alpha_d'] for l in labs], np.float64), s_ax_dec=np.asarray([cal[l]['s_ax'] for l in labs], np.float64),
               cal_md5_dec=np.asarray([str(cal[l]['md5']) for l in labs]), wc=np.float64(0.0), k_blend=np.int64(k), **R['tok'])
    return arr


def save(R, out_arm, extra=None):
    info = R['info']; d = C.GEN / f"s{info['split']}"; d.mkdir(parents=True, exist_ok=True); made = []; decs = [tuple(x) for x in info['decs']]
    for k in info['ks']:
        arm_k = f'{out_arm}_k{k}'; arr = pack_k(R, k); arr['arm'] = np.asarray(arm_k)
        st = PG3.stem_of(arm_k, info['cond'], info['cfg'], info['gsem']); f = d / f'{st}.npz'; np.savez_compressed(f, **arr)
        js = {kk: v for kk, v in info.items() if kk not in ('ids', 'T', 'vid')}
        js['s2'] = {B3.dec_label(*dv): (R['s2'][(dv, k)] if k >= 2 else dict(identity=True)) for dv in decs}
        if R['t1']:
            t1j = {}
            for dv in decs:
                if (dv, k) not in R['t1']: continue
                TT = R['t1'][(dv, k)]; uf = d / f'{st}_unitstats_{B3.dec_label(*dv)}.npz'
                np.savez(uf, **{f'SQ_{kk}': v for kk, v in TT['SQ'].arrays().items()}, **{f'T1_{kk}': v for kk, v in TT['T1'].arrays().items()})
                t1j[B3.dec_label(*dv)] = dict(inv=TT['inv'], unitstats=uf.name, unitstats_md5=C.fmd5(uf))
            js['t1'] = t1j
        if info.get('attr_fidelity_applied') and k == max(info['ks']):
            fj = {}
            for dv in decs:
                F_ = R['fid'][dv]; n_ = F_[:, 0]; mx = F_[:, 1] / n_; my = F_[:, 2] / n_
                cov = F_[:, 5] / n_ - mx * my; vx = F_[:, 3] / n_ - mx ** 2; vy = F_[:, 4] / n_ - my ** 2
                fj[B3.dec_label(*dv)] = dict(names=list(P4C.ATTR_NAMES), n=n_.tolist(), pearson_r=(cov / np.sqrt(vx * vy)).tolist(), mae_z=(F_[:, 6] / n_).tolist(),
                                             mean_sampled_z=mx.tolist(), mean_realised_z=my.tolist(), sd_sampled_z=np.sqrt(vx).tolist(), sd_realised_z=np.sqrt(vy).tolist(),
                                             note='true condition, final rotation of this variant, tokens with start < n - 1, p4attr.span_attr_matrix (descriptive)')
            js['attr_fidelity'] = fj
        js.update(arm=arm_k, k_blend=k, wc=0.0, stem=st, queries=[R['dec'][dv]['queries'] for dv in decs], fallbacks=[R['dec'][dv]['fallbacks'] for dv in decs], out=f.name,
                  out_md5=C.fmd5(f), p3sem_md5=P3.ps_md5(), sem_frames_md5=P3.PS().cols()['md5'][P3.PS().SEM_FILE.name], criteria=C.CRIT,
                  criterion4_md5=P4C.CRIT_MD5, plan_md5=P4C.PLAN_MD5, **(extra or {}))
        C.dump(js, d / f'{st}.json'); C.log('saved', st, js['out_md5']); made.append((st, js['out_md5']))
    return made


def run(A):
    guard_emt()
    runs = Path(A.runs) if A.runs else default_runs(A.arm); loader = loader_for(A.arm, runs)
    decs = [B3.parse_dec(l) for l in A.decs]; cfg = float(A.cfg); gsem = float(A.gsem)
    cal_files = dict(x.split('=', 1) for x in (A.cal or []))
    cals = load_cals(decs, A.arm, cfg, gsem, A.calib_dir, cal_files, identity=A.identity)
    at = P4C.load_attr(A.attr_dir) if (A.attrs or needs_attrs(A.arm, runs, A.seeds[0])) else None
    made = []
    for cond in A.cond:
        R = gen_core4(loader, A.split, cond, cfg, gsem, decs, cals, ks=tuple(A.ks), seeds=list(A.seeds), nd=A.nd, at=at, t1=not A.no_t1, fid=not A.no_fid)
        made += save(R, A.out_arm, dict(runs=str(runs) if A.arm != 'GSE' else str(C.RUNS), source_arm=A.arm, identity=bool(A.identity), emt_guard=True))
        del R
    C.log('done', made)
    return made


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--arm', required=True); ap.add_argument('--runs', default=None); ap.add_argument('--out_arm', required=True)
    ap.add_argument('--split', type=int, default=P3.SEL); ap.add_argument('--cond', nargs='+', default=['true', 'mis', 'semneu', 'semswap'])
    ap.add_argument('--cfg', type=float, required=True); ap.add_argument('--gsem', type=float, default=1.0); ap.add_argument('--decs', nargs='+', default=['own0'])
    ap.add_argument('--calib_dir', default=None); ap.add_argument('--cal', nargs='*', default=None); ap.add_argument('--identity', action='store_true')
    ap.add_argument('--ks', type=int, nargs='+', default=[P4C.K_BLEND]); ap.add_argument('--no_t1', action='store_true'); ap.add_argument('--no_fid', action='store_true')
    ap.add_argument('--attrs', action='store_true', help='load the attribute table (automatic for E2 / E3 checkpoints)'); ap.add_argument('--attr_dir', default=None)
    ap.add_argument('--seeds', type=int, nargs='+', default=list(C.SEEDS)); ap.add_argument('--nd', type=int, default=C.ND)
    A = ap.parse_args(); assert A.identity or A.calib_dir or A.cal, 'give --calib_dir / --cal (fitted calibrations) or --identity (gates only)'
    run(A)
