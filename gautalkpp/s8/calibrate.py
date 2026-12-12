#!/usr/bin/env python3
"""E3 的拟合段标定 CAL4（s_ax 与 α_d）的新入口。

用途：在 40 个拟合段上用 E3 闭环检查点（3 个种子 × 2 次）生成，按 α 网格 {1.00 … 1.20} 求每轴 s_ax（夹 [0.85, 1.15]）与 α_d（kin_p90 比最接近 1 者）。
输入：--runs 下的 <arm>_<cl_tag>_s<seed>.{pt,json}；片段库（类别表、em_seg、形态量表①）、合法掩码、参照说话人语义帧——经 --参数 与 gauhead/redirect.py。
输出：<out_dir>/CAL4_<arm>_cfg<c>_gs<g>_<dec>.json（与原脚本同一 kind / 字段，多 redirect / sentinel / cl_tag / threads）。已存在则拒绝。
语句与原脚本的 calibrate() 相同（逐句照抄），只改：检查点名带 --cl_tag；
      code_md5 记冻结库文件与本文件；输出不覆盖。模型、生成、检索全部 import 冻结的 p4_model / p4_gen / p3b_core。
等价门：--paths original 与原脚本同机同线程逐位（G-EQ-OFF 第 8 项，完整运行）。"""
import sys, json, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from gauhead import runtime as _RT; sys.path.pop(0); _RT.early_env(__file__, sys.argv[1:]) if __name__ == '__main__' else None   # T2：import numpy 之前；不给新参数时只执行无副作用的空操作
import numpy as np
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
from gauhead import config as CF                                                           # noqa: E402
from gauhead.arguments import PathParams, AuditParams, write_cfg, PipelineParams, RootParams, apply_roots   # noqa: E402


def calibrate(A, mods, redir):
    P3, C, torch, PM, P4C, P4M = mods['P3'], mods['C'], mods['torch'], mods['PM'], mods['P4C'], mods['P4M']
    OC = C.OC; DEV = PM.DEV
    from gtlib.core import p2c_lib as L                                                                     # noqa: E402
    from gtlib.core import p3b_core as B3                                                                   # noqa: E402
    from gtlib.core import p4_gen as G4                                                                     # noqa: E402
    from gauhead import redirect as RD, common as CM, runtime as RTX
    out = Path(A.out_dir); out.mkdir(parents=True, exist_ok=True)
    decs0 = [B3.parse_dec(l) for l in A.decs]
    CM.no_clobber([out / G4.cal_name(A.arm, float(A.cfg), float(A.gsem), k, w) for k, w in decs0], A.allow_overwrite)
    # ---------------- 原脚本语句（逐句；loader 带 cl_tag）
    G4.guard_emt()
    t0 = time.time(); D = C.data(); meta = D.meta; h = np.load(C.H_REF); de = np.load(C.DUR_EDGES)
    pass
    fold = B3.fold_name(); runs = Path(A.runs); cfg = float(A.cfg); gsem = float(A.gsem)
    decs = [B3.parse_dec(l) for l in A.decs]
    ids = B3.calib_spans(A.n_spans, A.span_seed); forb = B3.forbidden_splits()
    spl = [int(D.spans[j]['split']) for j in ids]; assert set(spl) <= set(P3.FIT) and not set(spl) & set(forb)
    T = np.array([D.spans[j]['n'] for j in ids]); nsp = len(ids); nd = int(A.nd); seeds = [int(s) for s in A.seeds]; NU = int(max(T) // 6 + C.NU_PAD)
    frs = [C.frames(j, es=True) for j in ids]; frs_s = PM.add_sem(frs, ids, 'true')
    BASE = [B3.slow_base(f) for f in frs_s]
    rr = [np.asarray(D.F['pose'][D.spans[j]['fs']:D.spans[j]['fs'] + D.spans[j]['n'], :3], np.float32) for j in ids]
    real = dict(rot_std_dev=B3.rot_std_pooled(rr, BASE).tolist(), rot_std_abs=B3.rot_std_pooled(rr).tolist(), kin_p90=B3.kin_p90(rr), n_frames=int(T.sum()))
    ROWS = OC.rows_for(D, ids, de); _, monr = OC.stats_of(rr, ROWS, h)
    selfchk = dict(real_kin_equal=bool(monr['kin_p90'] == real['kin_p90']), real_rot_std_abs_maxdiff=float(np.abs(np.asarray(monr['rot_std']) - real['rot_std_abs']).max()))
    c_slot, K = P3.load_classes(); lib, linfo = P3.library(c_slot, K, de=de); lg, cnt = P3.legal(lib)
    assert sorted({int(D.spans[j]['split']) for j in linfo['ids']}) == sorted(P3.FIT), 'library must be the fold FIT splits'
    at = P4C.load_attr(A.attr_dir) if A.attrs else None; lib4 = P4C.library4(lib, linfo, at) if at is not None else None
    lib_span = np.repeat(np.asarray(linfo['ids']), [D.spans[j]['nseg'] for j in linfo['ids']]); assert len(lib_span) == len(lib.LF)
    lib_unit = np.asarray([D.spans[j]['unit'] for j in lib_span])
    ESspan = [np.asarray(f['es'], np.float32) for f in frs_s]
    loader = lambda s: P4M.load4(runs / f'{A.arm}_{A.cl_tag}_s{s}.pt', runs / f'{A.arm}_{A.cl_tag}_s{s}.json')[:6]   # == G4.loader_for(arm, runs) when cl_tag == 'cl'
    STORE = {dv: [] for dv in decs}
    info = dict(cover=[], ckpt=[], fallbacks={B3.dec_label(*dv): 0 for dv in decs}, queries={B3.dec_label(*dv): 0 for dv in decs}, n_tokens=0, n_tokens_illegal_cell=0,
                own_span_share={}, own_unit_share={})
    own_sp = {dv: [] for dv in decs}; own_un = {dv: [] for dv in decs}; flags = None
    for seed in seeds:
        model, dev_sd, bm, fmu, fsd, ck = loader(seed); info['ckpt'].append(ck); G4.check_model_decs(model, decs, gsem)
        flags = dict(intent_first=bool(getattr(model, 'intent_first', False)), extra_attrs=bool(getattr(model, 'extra_attrs', False)), dual_path=bool(getattr(model, 'dual_path', False)))
        assert model.ncls == K and (not flags['extra_attrs'] or lib4 is not None)
        lb = P3.legal_bias(lg, DEV)
        bank0 = PM.BankSem([f for f in frs for _ in range(nd)], meta, dev_sd, es=False, sem=False); pose0 = bank0.L1[bank0.start] + bank0.OFF[bank0.start]
        bank = PM.BankSem([f for f in frs_s for _ in range(nd)], meta, dev_sd, es=True, sem=model.sem_on)
        Bn = nsp * nd; sid = torch.arange(Bn, device=DEV); t0_ = torch.zeros(Bn, dtype=torch.long, device=DEV)
        torch.manual_seed(C.SEED0 + seed)
        with torch.no_grad():
            o = P4M.rollout4(model, bank, sid, t0_, pose0, NU, fmu, fsd, bm, temp=C.TAU, cfg=cfg, gsem=gsem, lbias=lb, want_ehat=model.emb_on)
        tt = o['t'].cpu().numpy(); du = o['dur'].cpu().numpy(); Tb = np.repeat(T, nd); valid = tt < Tb[:, None]
        info['cover'].append(float(((tt[:, -1] + du[:, -1]) >= Tb).mean()))
        Fi = o['fine'].detach().cpu().numpy(); dr = o['dir'].cpu().numpy(); bk = o['bk'].cpu().numpy(); P0 = o['pose'].cpu().numpy()
        ill = ~lg[dr[valid], bk[valid]]; info['n_tokens'] += int(valid.sum()); info['n_tokens_illegal_cell'] += int(ill.sum())
        ESq = np.stack([ESspan[b // nd][np.minimum(tt[b], T[b // nd] - 1)] for b in range(Bn)])
        EHq = o['ehat'].cpu().numpy().astype(np.float16).astype(np.float32) if 'ehat' in o else None
        Zq = o['att'].cpu().numpy().astype(np.float64) if 'att' in o else None
        for dv in decs:
            q0, f0 = lib.n_query, lib.n_fallback; lq0 = (lib4.n_query, lib4.n_fallback) if lib4 is not None else (0, 0)
            co, ix = G4.retrieve(model, lib, lib4, Fi, dr, bk, valid, dv, ESq, EHq, Zq)
            info['queries'][B3.dec_label(*dv)] += lib.n_query - q0 + ((lib4.n_query - lq0[0]) if lib4 is not None else 0)
            info['fallbacks'][B3.dec_label(*dv)] += lib.n_fallback - f0 + ((lib4.n_fallback - lq0[1]) if lib4 is not None else 0)
            for b in range(Bn):
                i = b // nd; vb = valid[b]; own_sp[dv].append(lib_span[ix[b][vb]] == ids[i]); own_un[dv].append(lib_unit[ix[b][vb]] == D.spans[ids[i]]['unit'])
            for d in range(nd):
                STORE[dv].append([(tt[i * nd + d], du[i * nd + d], P0[i * nd + d], Fi[i * nd + d], co[i * nd + d]) for i in range(nsp)])
        del bank, bank0, model
        if torch.cuda.is_available(): torch.cuda.empty_cache()
    for dv in decs:
        lab = B3.dec_label(*dv); info['own_span_share'][lab] = float(np.concatenate(own_sp[dv]).mean()); info['own_unit_share'][lab] = float(np.concatenate(own_un[dv]).mean())
    made = []
    for dv in decs:
        kind, w = dv; lab = B3.dec_label(*dv); draws = STORE[dv]; nD = len(draws); grid = []; rots_a = {}
        for a in B3.ALPHA_GRID:
            rots = [[L.rot_from_alpha(*x, meta, int(T[i]), a) for i, x in enumerate(dr_)] for dr_ in draws]; rots_a[a] = rots
            g_dev = np.mean([B3.rot_std_pooled(r, BASE) for r in rots], 0); g_abs = np.mean([B3.rot_std_pooled(r) for r in rots], 0)
            s_raw = np.asarray(real['rot_std_dev']) / g_dev; s = np.clip(s_raw, *B3.S_CLIP)
            sc = [[B3.apply_sax(r, BASE[i], s) for i, r in enumerate(rr_)] for rr_ in rots]
            k_before = float(np.mean([B3.kin_p90(r) for r in rots])); k_after = float(np.mean([B3.kin_p90(r) for r in sc]))
            a_dev = np.mean([B3.rot_std_pooled(r, BASE) for r in sc], 0); a_abs = np.mean([B3.rot_std_pooled(r) for r in sc], 0)
            grid.append(dict(alpha=a, gen_rot_std_dev=g_dev.tolist(), gen_rot_std_abs=g_abs.tolist(), s_raw=s_raw.tolist(), s_ax=s.tolist(), clipped=(s != s_raw).tolist(),
                             kin_ratio_before=k_before / real['kin_p90'], kin_ratio_after=k_after / real['kin_p90'],
                             dev_ratio_after=(a_dev / np.asarray(real['rot_std_dev'])).tolist(), abs_ratio_before=(g_abs / np.asarray(real['rot_std_abs'])).tolist(),
                             abs_ratio_after=(a_abs / np.asarray(real['rot_std_abs'])).tolist()))
        dist = [abs(gr['kin_ratio_after'] - 1) for gr in grid]; pick = int(np.argmin(dist)); ch = grid[pick]
        s_seq = np.asarray(grid[0]['s_ax']); seq = []
        for a in B3.ALPHA_GRID:
            sc = [[B3.apply_sax(r, BASE[i], s_seq) for i, r in enumerate(rr_)] for rr_ in rots_a[a]]
            seq.append(dict(alpha=a, kin_ratio_after=float(np.mean([B3.kin_p90(r) for r in sc])) / real['kin_p90'],
                            abs_ratio_after=(np.mean([B3.rot_std_pooled(r) for r in sc], 0) / np.asarray(real['rot_std_abs'])).tolist()))
        ps = int(np.argmin([abs(x['kin_ratio_after'] - 1) for x in seq]))
        r0 = [B3.apply_sax(r, BASE[i], ch['s_ax']) for i, r in enumerate(rots_a[ch['alpha']][0])]; _, m0 = OC.stats_of(r0, ROWS, h)
        sck = dict(selfchk, gen_kin_equal=bool(m0['kin_p90'] == B3.kin_p90(r0)), gen_rot_std_abs_maxdiff=float(np.abs(np.asarray(m0['rot_std']) - B3.rot_std_pooled(r0)).max()))
        js = dict(kind='p4_calibration', identity=False, criterion_md5=P4C.CRIT_MD5, plan_md5=P4C.PLAN_MD5, addendum_md5=B3.ADDENDUM_MD5, fold=fold, arm=A.arm, runs=str(runs),
                  ckpt_md5=info['ckpt'], cfg=cfg, gsem=gsem, decode=[kind, w], flags=flags, attr=(P4C.attr_tag(at) if at is not None else None),
                  fit_splits=list(P3.FIT), forbidden_splits=forb, lib_splits=sorted({int(D.spans[j]['split']) for j in linfo['ids']}), lib_n=int(len(lib.LF)),
                  spans=dict(ids=ids, splits=spl, units=[D.spans[j]['unit'] for j in ids], n=nsp, rng='numpy default_rng(%d).choice(sorted FIT span ids, %d, replace=False), sorted' % (A.span_seed, A.n_spans),
                             T=T.tolist()),
                  generation=dict(cond='true', seeds=seeds, nd=nd, n_draws=nD, torch_seed='91000 + seed', tau=C.TAU, mask_on=True, c=1.0, nunit=NU, cover=info['cover'],
                                  fallbacks=info['fallbacks'][lab], queries=info['queries'][lab], n_tokens=info['n_tokens'], n_tokens_illegal_cell=info['n_tokens_illegal_cell'],
                                  own_span_retrieval_share=info['own_span_share'][lab], own_unit_retrieval_share=info['own_unit_share'][lab], rollout='p4_model.rollout4'),
                  real=real, slow_base='L1[:, :3] + off[:3] (true-condition frames of the 40 spans)', grid=grid,
                  rule='for each alpha: s_ax(alpha) = clip(real / gen rot_std of (rot - B), 0.85, 1.15), applied as B + s (rot - B); alpha_d = argmin |kin_p90 ratio after s - 1|, ties -> smaller alpha',
                  alpha_d=float(ch['alpha']), s_ax=[float(x) for x in ch['s_ax']], kin_ratio=float(ch['kin_ratio_after']), dev_ratio_after=ch['dev_ratio_after'],
                  abs_ratio_after=ch['abs_ratio_after'], s_clipped=ch['clipped'],
                  descriptive_sequential=dict(s_ax_at_alpha1=s_seq.tolist(), grid=seq, alpha_pick=float(B3.ALPHA_GRID[ps]), kin_ratio=seq[ps]['kin_ratio_after']),
                  self_check=sck,
                  secs=time.time() - t0, created=time.strftime('%Y-%m-%dT%H:%M:%S'), cl_tag=A.cl_tag, redirect=redir, sentinel=RD.STATE['sentinel'], threads=RTX.thread_record())
        p = out / G4.cal_name(A.arm, cfg, gsem, kind, w); C.dump(js, p)
        made.append((p.name, C.fmd5(p), js['alpha_d'], [round(x, 4) for x in js['s_ax']], round(js['kin_ratio'], 4)))
        C.log('calibration', fold, A.arm, f'cfg{cfg:g}', f'gs{gsem:g}', lab, 'alpha_d', js['alpha_d'], 's_ax', js['s_ax'], 'kin', js['kin_ratio'], 'selfchk', sck)
    C.log('done', made, '%.0fs' % (time.time() - t0))
    return made


def main():
    ap = argparse.ArgumentParser(description='r80 S8.4 CAL4（p4_calib.py 的参数化入口）')
    pp = PathParams(ap, lib='p4l'); au = AuditParams(ap); PipelineParams(ap); RootParams(ap, model_path=False)
    g = ap.add_argument_group('本程序')
    g.add_argument('--arm', default='E3', help='检查点名前缀'); g.add_argument('--runs', required=True, help='E3 检查点目录')
    g.add_argument('--cl_tag', default='cl', choices=['cl', 'cl1'], help='检查点名中的阶段：cl（两阶段）或 cl1')
    g.add_argument('--cfg', type=float, default=CF.CFG, help='音频 CFG'); g.add_argument('--gsem', type=float, default=CF.GSEM, help='语义 g_sem')
    g.add_argument('--decs', nargs='+', default=['own0'], help='解码（E3 只许 own0）'); g.add_argument('--out_dir', required=True, help='输出目录')
    g.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2], help='模型种子（p3b_core.CAL_SEEDS）')
    g.add_argument('--nd', type=int, default=2, help='每段生成次数（p3b_core.CAL_ND）'); g.add_argument('--n_spans', type=int, default=40, help='标定段数（p3b_core.N_SPANS）')
    g.add_argument('--span_seed', type=int, default=20261008, help='选段种子（p3b_core.SPAN_SEED）')
    g.add_argument('--attrs', action='store_true', help='载入形态量表并用扩展键检索（E3 必须给）')
    A = ap.parse_args()
    _RT.check_parsed(A, __file__); _RT.apply_device(A, CF.J); apply_roots(ap, A)                      # T2：设备（载入冻结库之前）与数据根；不给新参数时只执行无副作用的空操作
    from gauhead import common as CM, redirect as RD
    mods = CM.load_lib(A.lib)
    from gtlib.core import p2c_lib; from gtlib.core import p3b_core; from gtlib.core import p4_gen                                                        # noqa: E401,F401  (原脚本的 import 顺序)
    redir = RD.install(pp.extract(A), mods['C'], mods['P3'], mods['P4C'], mods['lib_dir'])
    made = calibrate(A, mods, redir)
    for nm, *_ in made: write_cfg((Path(A.out_dir) / nm).with_suffix('.cfg_args.json'), A)   # T1：每个 CAL4 json 旁写 cfg_args（产物写完之后）


if __name__ == '__main__':
    main()
