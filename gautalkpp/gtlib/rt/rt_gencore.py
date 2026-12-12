#!/usr/bin/env python3
"""r10/train generation core with the learned realisation layer.  Import AFTER rt_common.
gen_ld(...) == p4_gen.gen_core4 (frozen p4lib; same banks, seeds torch.manual_seed(91000 + g), legality mask, own0 retrieval, S2 k3, T1, analyse_draw, stats_sem)
  except the realisation: p3b_core.realise_cal(CAL4) is replaced by the arm's LD (numpy twin rt_ld.realise_np; per-token per-axis gains from the token features,
  axis scale exp(sigma)); H / HD arms roll out with rt_heads.rollout_rt (pause / state heads; att / state generators seeded torch.initial_seed() + 4004 / 5005)
  and read the audio state (VAD share, envelope) of the CONDITION's frames (mis: donor audio).  The per-token gains / axis scale are stored (tok_ldg, tok_lds)
  so that every later realisation of the file (scorer, collector, renderer) is a pure function of the file.
rereal_ld(...): the same realisation / analysis on STORED tokens (LD0 and the G4* reference families: G4* split-7 tokens, LD seed = gen seed mod 3).
LD loaders: ld_bundle(npz) -> (LDnp, FeatStats, mode, n_extra)."""
import json, time
from pathlib import Path
import numpy as np
import torch
from gtlib.rt import rt_common as K
from gtlib.core import p3_common as P3
C = P3.C; OC = C.OC
from gtlib.core import p3_model as PM                                                                      # noqa: E402
from gtlib.core import p3b_core as B3                                                                      # noqa: E402
from gtlib.core import p3c_core as C3                                                                      # noqa: E402
from gtlib.core import p3d_fix as FX                                                                       # noqa: E402
from gtlib.core import p4_common as P4C                                                                    # noqa: E402
from gtlib.core import p4_model as P4M                                                                     # noqa: E402
from gtlib.core import p4_gen as PG                                                                        # noqa: E402
from gtlib.core import p2c_lib as L                                                                        # noqa: E402
from gtlib.core import p3_gen as PG3                                                                       # noqa: E402
from gtlib.rt import rt_ld as LDM                                                                        # noqa: E402
from gtlib.rt import rt_heads as RH                                                                      # noqa: E402
ST = FX.ST; DEV = PM.DEV; SEMKIND = PG.SEMKIND


def ld_bundle(p):
    z = np.load(p); n_extra = int(z['n_extra']); mode = str(z['mode'])
    return dict(ld=LDM.LDnp(z, mode=mode), fs=LDM.FeatStats(z['feat_mu'], z['feat_sd'], LDM.BASE_FEATS), mode=mode, n_extra=n_extra, file=str(p), md5=K.fmd5(p))


def libconst(lib, linfo, meta, need_full):
    LC = LDM.LibConst(lib.LF, linfo['rows'], meta, full=False)
    if need_full:
        z = np.load(K.RT / 'lib/LIBCONST_main.npz')
        for k_ in ('RR', 'Roff', 'RL', 'src', 'lexrms_full'): setattr(LC, k_, z[k_])
        assert np.array_equal(z['rows_cache'], LC.rows_cache)
    return LC


def tok_gains(LB, LC, Fi, du, bk, cls, Zq, rows, extra=None):
    X = LDM.feats_np(Fi, du, bk, cls, Zq, rows, LC, LB['mode'])
    Xs = LB['fs'].apply_np(X)
    if LB['n_extra']:
        assert extra is not None and extra.shape[1] == LB['n_extra']; Xs = np.c_[Xs, extra]
    return LB['ld'].gains(Xs), LB['ld'].sax()


def h_extra_np(frs_c, i, t, du, n, pause_p, state):
    pa = np.asarray(frs_c[i]['pa'], np.float64); vad = pa[:, 0] > 0.5; env = pa[:, 1]
    ve = np.array([[vad[a:min(a + d, n)].mean() if a < n else np.nan, env[a:min(a + d, n)].mean() if a < n else np.nan] for a, d in zip(t, du)])
    return np.c_[ve, pause_p, np.eye(3)[np.asarray(state, np.int64)]]


def new_R(decs, ks, U, do_t1):
    return dict(tok={k: [] for k in ('k', 'span', 't', 'dur', 'cls', 'bk', 'bl', 'brel', 'fine', 'pose', 'es', 'ehat', 'att', 'att_raw', 'ldg', 'lds', 'pause', 'state')},
                dec={dv: dict(ix=[], queries=0, fallbacks=0) for dv in decs}, res={(dv, k): [] for dv in decs for k in ks},
                s2={(dv, k): dict(n_junctions=0, n_right=0, n_left=0, n_frames_modified=0, n_streams=0, all_pass=True) for dv in decs for k in ks},
                t1={(dv, k): dict(SQ=ST.Acc(U), T1=ST.Acc(U), inv=dict(tr_starts_equal=True, rot_untouched=True, streams=0)) for dv in decs for k in ks if k >= 2} if do_t1 else {},
                info=dict(cover=[], ckpt=[], secs_roll=[], ld=[]), fid={dv: np.zeros((P4C.NA, 7)) for dv in decs})


def realise_draws(R, dv, k, nd, nsp, T, tt, du, P0, Fi, ix, valid, G, S, BASE, meta, LC, mode, ROWS, h, PS, do_t1, ex, ref, units, analyse=True, keep_rots=False):
    """per draw: LD realisation of every stream -> S2 -> analyse_draw / stats_sem (-> T1 for true): == gen_core4's per-draw block with realise_cal replaced"""
    allrots = []
    for d in range(nd):
        st = [tt[i * nd + d][valid[i * nd + d]] for i in range(nsp)]; dd = [du[i * nd + d][valid[i * nd + d]] for i in range(nsp)]
        rots0, rots = [], []
        for i in range(nsp):
            b = i * nd + d; m = valid[b]
            r0, r = LDM.realise_np(tt[b], du[b], P0[b], Fi[b], np.where(m, ix[b], 0), LC, meta, int(T[i]), BASE[i], G[b], S[b][m][0], mode, k)
            rots0.append(r0); rots.append(r)
        S2 = R['s2'][(dv, k)]
        for i in range(nsp):
            cb = C3.check_blend(rots0[i], rots[i], st[i], k); assert cb['PASS'], ('S2 invariant violated', i, cb)
            for kk_ in ('n_junctions', 'n_right', 'n_left', 'n_frames_modified'): S2[kk_] += cb[kk_]
            S2['n_streams'] += 1
        if analyse:
            a = C.analyse_draw(rots, st, dd, ROWS, h); X8 = PS.stats_sem(rots, ROWS, h)
            assert np.array_equal(X8[:, :4], a['X']); a['X8x'] = X8[:, 4:]; R['res'][(dv, k)].append(a)
        else:
            X, mon = OC.stats_of(rots, ROWS, h); R['res'][(dv, k)].append(dict(X=X, mon=mon))
        if keep_rots: allrots.append(rots)
        if do_t1:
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
    return allrots


def setup(ids, T, cond):
    D = C.data(); h = np.load(C.H_REF); de = np.load(C.DUR_EDGES); PS = P3.PS()
    frs = [C.frames(j, es=True) for j in ids]; frs_s = PM.add_sem(frs, ids, SEMKIND[cond])
    if cond == 'mis': fuse, minfo, _ = C.mismatch(ids, frs_s)
    else: fuse, minfo = frs_s, None
    BASE = [B3.slow_base(f) for f in fuse]; ROWS = OC.rows_for(D, ids, de)
    c_slot, Kc = P3.load_classes(); lib, linfo = P3.library(c_slot, Kc, de=de); lg, cnt = P3.legal(lib)
    return dict(D=D, h=h, de=de, PS=PS, frs=frs, fuse=fuse, minfo=minfo, BASE=BASE, ROWS=ROWS, lib=lib, linfo=linfo, lg=lg, cnt=cnt, meta=D.meta)


def gen_ld(loader, ids, T, cond, seeds, nd, ld_of_seed, analyse=True, t1=True, at=None, log=K.log, keep_rots=False, split=7):
    """loader(g) -> (model, dev_sd, bm, fmu, fsd, ck, Hheads | None); ld_of_seed(g) -> LD bundle.  Returns R (gen_core4 layout) [+ rotations]"""
    E = setup(ids, T, cond); D = E['D']; meta = E['meta']; nsp = len(ids); NU = int(max(T) // 6 + C.NU_PAD); decs = [('own', 0.0)]; ks = (K.KB,)
    at = at or P4C.load_attr(None); lib4 = P4C.library4(E['lib'], E['linfo'], at)
    need_full = any(ld_of_seed(g)['mode'] == 'full' for g in seeds); LC = libconst(E['lib'], E['linfo'], meta, need_full)
    do_t1 = bool(t1 and cond == 'true')
    if do_t1:
        ex = FX.ExLib.load(P4C.EXLIB); assert np.array_equal(np.asarray(E['lib'].LF), ex.LF); ref = ST.Ref.load(P4C.REF_FIT); units = [D.spans[j]['unit'] for j in ids]; U = sorted(set(units))
    else: ex = ref = None; units = [D.spans[j]['unit'] for j in ids]; U = sorted(set(units))
    R = new_R(decs, ks, U, do_t1); t0 = time.time(); ESspan = [np.asarray(f['es'], np.float32) for f in E['fuse']]; ROT = []
    for seed in seeds:
        model, dev_sd, bm, fmu, fsd, ck, Hh = loader(seed); LB = ld_of_seed(seed)
        lb = P3.legal_bias(E['lg'], DEV)
        bank0 = PM.BankSem([f for f in E['frs'] for _ in range(nd)], meta, dev_sd, es=False, sem=False); pose0 = bank0.L1[bank0.start] + bank0.OFF[bank0.start]
        bank = PM.BankSem([f for f in E['fuse'] for _ in range(nd)], meta, dev_sd, es=True, sem=model.sem_on)
        Bn = nsp * nd; sid = torch.arange(Bn, device=DEV); t0_ = torch.zeros(Bn, dtype=torch.long, device=DEV)
        R['info']['ckpt'].append(ck); R['info']['ld'].append(dict(seed=int(seed), file=LB['file'], md5=LB['md5'], mode=LB['mode'], n_extra=LB['n_extra']))
        tr = time.time(); torch.manual_seed(C.SEED0 + seed)
        with torch.no_grad():
            if Hh is None:
                o = P4M.rollout4(model, bank, sid, t0_, pose0, NU, fmu, fsd, bm, temp=C.TAU, cfg=K.CFG, gsem=K.GSEM, lbias=lb, want_ehat=model.emb_on)
            else:
                o = RH.rollout_rt(model, bank, sid, t0_, pose0, NU, fmu, fsd, bm, temp=C.TAU, cfg=K.CFG, gsem=K.GSEM, lbias=lb, want_ehat=model.emb_on, H=Hh)
        R['info']['secs_roll'].append(time.time() - tr)
        tt = o['t'].cpu().numpy(); du = o['dur'].cpu().numpy(); Tb = np.repeat(T, nd); valid = tt < Tb[:, None]
        R['info']['cover'].append(float(((tt[:, -1] + du[:, -1]) >= Tb).mean()))
        Fi = o['fine'].detach().cpu().numpy(); dr = o['dir'].cpu().numpy(); bk = o['bk'].cpu().numpy(); bl = o['bl'].cpu().numpy(); br = o['brel'].cpu().numpy(); P0 = o['pose'].cpu().numpy()
        ESq = np.stack([ESspan[b // nd][np.minimum(tt[b], T[b // nd] - 1)] for b in range(Bn)])
        EHq = o['ehat'].cpu().numpy().astype(np.float16).astype(np.float32) if 'ehat' in o else None; Zq = o['att'].cpu().numpy().astype(np.float64)
        PP = o['pause_p'].cpu().numpy().astype(np.float64) if 'pause_p' in o else None; SSt = o['state'].cpu().numpy() if 'state' in o else None
        dv = decs[0]; q0, f0 = lib4.n_query, lib4.n_fallback
        co, ix = PG.retrieve(model, E['lib'], lib4, Fi, dr, bk, valid, dv, ESq, EHq, Zq)
        R['dec'][dv]['queries'] += lib4.n_query - q0; R['dec'][dv]['fallbacks'] += lib4.n_fallback - f0
        G = np.zeros(Fi.shape[:2] + (3,)); S = np.zeros(Fi.shape[:2] + (3,))
        for b in range(Bn):
            vb = valid[b]; i = b // nd
            extra = h_extra_np(E['fuse'], i, tt[b][vb], du[b][vb], int(T[i]), PP[b][vb], SSt[b][vb]) if LB['n_extra'] else None
            g_, s_ = tok_gains(LB, LC, Fi[b][vb], du[b][vb], bk[b][vb], dr[b][vb], Zq[b][vb], ix[b][vb], extra); G[b][vb] = g_; S[b][vb] = s_[None]
        TK = R['tok']
        for b in range(Bn):
            vb = valid[b]; i = b // nd; d = b % nd; nv = int(vb.sum())
            TK['k'].append(np.full(nv, list(seeds).index(seed) * nd + d, np.int16)); TK['span'].append(np.full(nv, i, np.int16))
            for kk_, arr in (('t', tt), ('dur', du), ('cls', dr), ('bk', bk), ('bl', bl)): TK[kk_].append(arr[b][vb].astype(np.int32))
            TK['brel'].append(br[b][vb].astype(np.float32)); TK['fine'].append(Fi[b][vb].astype(np.float32)); TK['pose'].append(P0[b][vb].astype(np.float32))
            TK['es'].append(ESq[b][vb].astype(np.float16))
            if EHq is not None: TK['ehat'].append(EHq[b][vb].astype(np.float16))
            TK['att'].append(Zq[b][vb].astype(np.float32)); TK['att_raw'].append((Zq[b][vb] * at['sd'] + at['mu']).astype(np.float32))
            TK['ldg'].append(G[b][vb]); TK['lds'].append(S[b][vb])
            if PP is not None: TK['pause'].append(PP[b][vb].astype(np.float32)); TK['state'].append(SSt[b][vb].astype(np.int8))
        for b in range(Bn): R['dec'][dv]['ix'].append(ix[b][valid[b]].astype(np.int32))
        ROT += realise_draws(R, dv, K.KB, nd, nsp, T, tt, du, P0, Fi, ix, valid, G, S, E['BASE'], meta, LC, LB['mode'], E['ROWS'], E['h'], E['PS'], do_t1, ex, ref, units, analyse, keep_rots)
        log(cond, 'seed', seed, 'cover', R['info']['cover'][-1], 'fallbacks', R['dec'][dv]['fallbacks'], '%.0fs' % (time.time() - t0))
        del bank, bank0, model; torch.cuda.empty_cache()
    return finish(R, E, cond, seeds, nd, decs, ks, T, ids, at, lib4, do_t1, split), ROT


def finish(R, E, cond, seeds, nd, decs, ks, T, ids, at, lib4, do_t1, split=7):
    R['tok'] = {'tok_' + k: np.concatenate(v) for k, v in R['tok'].items() if len(v)}
    for dv in decs: R['dec'][dv]['ix'] = np.concatenate(R['dec'][dv]['ix'])
    ill = ~E['lg'][R['tok']['tok_cls'], R['tok']['tok_bk']]
    calib = {B3.dec_label(*dv): dict(alpha_d=float('nan'), s_ax=[float('nan')] * 3, src='r10 LD (per-token per-axis gains tok_ldg, axis scale tok_lds; no calibration)',
                                     md5='+'.join(x['md5'][:8] for x in R['info']['ld'])) for dv in decs}
    R['info'].update(split=split, cond=cond, cfg=float(K.CFG), gsem=float(K.GSEM), mask_on=True, alpha_d=float('nan'), c=1.0, calibration=calib, legal=E['lg'].tolist(),
                     legal_counts=E['cnt'].tolist(), legal_md5=C.amd5(E['lg']), nunit=int(max(T) // 6 + C.NU_PAD), lib_n=int(len(E['lib'].LF)), lib_splits=list(P3.FIT), mismatch=E['minfo'],
                     sem_kind=SEMKIND[cond], ids=np.asarray(ids), T=np.asarray(T), vid=np.asarray([int(E['D'].spans[j]['unit'].split('_')[1]) for j in ids]), seeds=list(seeds), nd=nd,
                     n_tokens=int(len(ill)), n_tokens_illegal_cell=int(ill.sum()), decs=[list(dv) for dv in decs], ks=list(ks),
                     flags=dict(intent_first=True, extra_attrs=True, dual_path=True), attr=P4C.attr_tag(at), key_ext=dict(w=lib4.w, n_missing_lib=lib4.n_missing),
                     slow_base='L1[:, :3] + off[:3] of the bank frames', t1_applied=do_t1, attr_fidelity_applied=False, realisation='r10 LD numpy twin (rt_ld.realise_np)')
    return R


def rereal_ld(z, ld_of_seed, cond, analyse=True, t1=True, log=K.log):
    """stored p4-format tokens (dict z of a split-7 file) -> R with the LD realisation (LD seed = gen seed mod 3 via ld_of_seed(gen seed))"""
    ids = [int(x) for x in z['ids']]; T = np.asarray(z['T']); nsp = len(ids); nd = int(z['nd']); seeds = [int(x) for x in z['seeds']]; decs = [('own', 0.0)]; ks = (K.KB,)
    E = setup(ids, T, cond); D = E['D']; meta = E['meta']; at = P4C.load_attr(None); lib4 = P4C.library4(E['lib'], E['linfo'], at)
    LC = libconst(E['lib'], E['linfo'], meta, any(ld_of_seed(g)['mode'] == 'full' for g in seeds)); do_t1 = bool(t1 and cond == 'true')
    units = [D.spans[j]['unit'] for j in ids]; U = sorted(set(units))
    if do_t1: ex = FX.ExLib.load(P4C.EXLIB); ref = ST.Ref.load(P4C.REF_FIT)
    else: ex = ref = None
    R = new_R(decs, ks, U, do_t1); kinds = [str(x) for x in z['dec_kind']]; ws = np.asarray(z['ws'], float); wi = [f'{k}{w:g}' for k, w in zip(kinds, ws)].index('own0')
    kk = z['tok_k'].astype(np.int64); spn = z['tok_span'].astype(np.int64); ix_all = z['ix'][wi].astype(np.int64); Nt = len(kk); Gall = np.zeros((Nt, 3)); Sall = np.zeros((Nt, 3))
    t0 = time.time()
    for si, seed in enumerate(seeds):
        LB = ld_of_seed(seed); R['info']['ld'].append(dict(seed=int(seed), file=LB['file'], md5=LB['md5'], mode=LB['mode'], n_extra=LB['n_extra'])); assert LB['n_extra'] == 0
        Lmax = int(max(T) // 6 + C.NU_PAD); Bn = nsp * nd
        tt = np.full((Bn, Lmax), 10 ** 9, np.int64); du = np.ones((Bn, Lmax), np.int64); P0 = np.zeros((Bn, Lmax, 8), np.float32); Fi = np.zeros((Bn, Lmax, 26), np.float32)
        ix = np.zeros((Bn, Lmax), np.int64); G = np.ones((Bn, Lmax, 3)); S = np.ones((Bn, Lmax, 3)); valid = np.zeros((Bn, Lmax), bool)
        for d in range(nd):
            for i in range(nsp):
                m = np.flatnonzero((kk == si * nd + d) & (spn == i)); m = m[np.argsort(z['tok_t'][m], kind='stable')]; b = i * nd + d; L_ = len(m)
                tt[b, :L_] = z['tok_t'][m]; du[b, :L_] = z['tok_dur'][m]; P0[b, :L_] = z['tok_pose'][m]; Fi[b, :L_] = z['tok_fine'][m]; ix[b, :L_] = ix_all[m]; valid[b, :L_] = True
                g_, s_ = tok_gains(LB, LC, z['tok_fine'][m], z['tok_dur'][m], z['tok_bk'][m], z['tok_cls'][m], z['tok_att'][m], ix_all[m]); G[b, :L_] = g_; S[b, :L_] = s_[None]
                Gall[m] = g_; Sall[m] = s_[None]
        realise_draws(R, decs[0], K.KB, nd, nsp, T, tt, du, P0, Fi, ix, valid, G, S, E['BASE'], meta, LC, LB['mode'], E['ROWS'], E['h'], E['PS'], do_t1, ex, ref, units, analyse)
        log('rereal', cond, 'seed', seed, '%.0fs' % (time.time() - t0))
    R['tok'] = {k: z[k] for k in z if k.startswith('tok_')}; R['tok']['tok_ldg'] = Gall; R['tok']['tok_lds'] = Sall
    R['dec'][decs[0]]['ix'] = z['ix'][wi]; R['info']['cover'] = [1.0] * len(seeds)
    R2 = finish_rereal(R, E, cond, seeds, nd, decs, ks, T, ids, at, lib4, do_t1, z)
    return R2


def finish_rereal(R, E, cond, seeds, nd, decs, ks, T, ids, at, lib4, do_t1, z):
    calib = {B3.dec_label(*dv): dict(alpha_d=float('nan'), s_ax=[float('nan')] * 3, src='r10 LD (per-token per-axis gains tok_ldg, axis scale tok_lds; no calibration)',
                                     md5='+'.join(x['md5'][:8] for x in R['info']['ld'])) for dv in decs}
    ill = ~E['lg'][R['tok']['tok_cls'], R['tok']['tok_bk']]
    R['info'].update(split=7, cond=cond, cfg=float(K.CFG), gsem=float(K.GSEM), mask_on=True, alpha_d=float('nan'), c=1.0, calibration=calib, legal=E['lg'].tolist(),
                     legal_counts=E['cnt'].tolist(), legal_md5=C.amd5(E['lg']), nunit=int(max(T) // 6 + C.NU_PAD), lib_n=int(len(E['lib'].LF)), lib_splits=list(P3.FIT), mismatch=E['minfo'],
                     sem_kind=SEMKIND[cond], ids=np.asarray(ids), T=np.asarray(T), vid=np.asarray(z['vid']), seeds=list(seeds), nd=nd, n_tokens=int(len(ill)),
                     n_tokens_illegal_cell=int(ill.sum()), decs=[list(dv) for dv in decs], ks=list(ks), flags=dict(intent_first=True, extra_attrs=True, dual_path=True),
                     attr=P4C.attr_tag(at), key_ext=dict(w=lib4.w, n_missing_lib=lib4.n_missing), slow_base='L1[:, :3] + off[:3] of the bank frames', t1_applied=do_t1,
                     attr_fidelity_applied=False, realisation='r10 LD numpy twin on stored tokens (rt_gencore.rereal_ld)')
    return R


def save(R, out_arm, out_dir, extra=None):
    """PG.save layout under out_dir/s<split> (p4 format; tok_ldg / tok_lds / tok_pause / tok_state included through R['tok'])"""
    C.GEN = Path(out_dir); return PG.save(R, out_arm, extra)
