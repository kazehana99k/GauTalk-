#!/usr/bin/env python3
"""实现层 LD 的特征常量与训练的新入口。

子命令
  stats  在 token 库 token_lib_s0–2 的全部 token 上拟合 LD 连续特征的均值 / 标准差（pca 与 full 两种库模式）-> <out>（realiser_feat_stats.npz）。
         语句：原脚本的特征常量部分（原脚本同时写 RT/r10/lib/LIBCONST_main.npz 与 G-LD-INIT 等门，
         那些写在冻结目录里，本程序不写）；token 库载入 = rt_data.load_g4lib 第 53–66 行的语句，目录来自 --libs。
：LibConst(full=True)（rt_ld.py:43）整表读段起点 / 段时长表会读到参照说话人 split 8 的行；现在用 gauhead/libview.py 的
         split07_view 包住这一句，LibConst 只看到 split 0–7 行（语句不变；库行全在 split 0–6，结果逐位不变，门 G-EQ_stats07 核对）。
  fit    冻结 E3 不动，训练 LD-PA（L_R + P + B + AX(c 0) + K(c 0)），AdamW 1e-3，批 256，3000 步，每 250 步在 B 半 8 个固定批上评估，留 B 半最好点。
         语句：原脚本 --mode main 部分逐句照抄，只改：
           * G4LIB 目录、CAL4、LD_FEAT_STATS、E3 检查点目录、输出目录来自参数；
           * 不调 check_in_c()（输入 md5 核对，已去掉），CAL4 md5 不再对旧常量断言；
           * 第 53 行 assert alpha_d == 1.2 按 --alpha_d_policy：assert（--paths original 的默认，等于原语句）/ record。LD 偏置初值仍是 rt_ld.LD 的默认 log 1.2；
           * G-NLL-D：redirect 时只比较训练前后 E3 检查点 md5（旧常量 E3CL_FILE_MD5 属旧 E3）；不调用 r3_common.incident()，不过时写门文件并以 rc 3 退出。
         沿用：HALVES.json、RR_REF_main / RR_NULL_D / RR_REF_V_main / RR_NULL_V_D（r3_common 的 md5 断言照旧）、RR_REF_C_main / RR_NULL_C_D。
输入 / 输出：见各参数说明。已存在的输出拒绝覆盖（--allow_overwrite 除外）。
等价门：fit --paths original --steps 250 与原脚本 --arm PA --seed 0 --steps 250（输出目录 RT/r10/round3/runs 用 tmpfs 盖住）同机逐位（G-EQ-OFF 第 10 项）；
        stats --paths original --libs RT/r10/lib 与现存 J/r10/train/ref/realiser_feat_stats.npz 逐位（本轮补充的门）。"""
import sys, json, time, argparse
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent)); from gauhead import runtime as _RT; sys.path.pop(0); _RT.early_env(__file__, sys.argv[1:]) if __name__ == '__main__' else None   # T2：import numpy 之前；不给新参数时只执行无副作用的空操作
import numpy as np
HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path: sys.path.insert(0, str(HERE))
from gauhead import config as CF                                                           # noqa: E402
from gauhead.arguments import PathParams, AuditParams, write_cfg, PipelineParams, RootParams, apply_roots   # noqa: E402


def load_libdir(C, d, seeds, fmd5):
    """== rt_data.load_g4lib / r3_data.load_lib 的语句，目录 d 来自参数"""
    D = C.data(); TK = {}; ST = {k: [] for k in ('span', 'n', 'a', 'b', 'unit', 'seed', 'draw')}; off = 0
    for s in seeds:
        p = Path(d) / f"{CF.FN('token_lib_prefix')}{s}.npz"; js = json.load(open(p.with_suffix('.json'))); assert __import__('hashlib').md5(open(p, 'rb').read()).hexdigest() == js['out_md5'] and js['illegal'] == 0 and js['fallbacks'] == 0
        z = np.load(p); strm = z['tok_stream'] - z['tok_stream'].min(); ns = len(z['str_span'])
        order = np.lexsort((z['tok_t'], strm)); assert np.array_equal(order, np.arange(len(order))), 'library tokens must be stream / time ordered'
        b = np.searchsorted(strm, np.arange(ns + 1))
        for k in ('t', 'dur', 'cls', 'bk', 'bl', 'fine', 'pose', 'att', 'ix'): TK.setdefault(k, []).append(z['tok_' + k])
        for i in range(ns):
            j = int(z['str_span'][i]); ST['span'].append(j); ST['n'].append(int(z['str_n'][i])); ST['a'].append(off + int(b[i])); ST['b'].append(off + int(b[i + 1]))
            ST['unit'].append(D.spans[j]['unit']); ST['seed'].append(s); ST['draw'].append(int(z['str_draw'][i]))
        off += len(z['tok_t'])
    tok = {k: np.concatenate(v) for k, v in TK.items()}; tok['rows'] = tok.pop('ix').astype(np.int64)
    return tok, {k: np.asarray(v) for k, v in ST.items()}


def cmd_stats(A, pp):
    from gtlib.rt import rt_common as K                                                                   # noqa: E402  (原脚本的 import 顺序)
    from gauhead import common as CM, redirect as RD, runtime as RTX, libview as LV
    mods = CM.load_lib('p4l'); P3, C = mods['P3'], mods['C']
    from gtlib.rt import rt_ld as LDM                                                                     # noqa: E402
    from gtlib.rt import rt_data as RDT                                                                   # noqa: E402
    redir = RD.install(pp.extract(A), C, P3, mods['P4C'], mods['lib_dir'])
    out = Path(A.out); out.parent.mkdir(parents=True, exist_ok=True); CM.no_clobber([out], A.allow_overwrite)
    t0 = time.time()
    D = C.data(); meta = D.meta; lib, linfo, c_slot, Kc = RDT.library_main()
    with LV.split07_view(D, linfo['rows']) as view:                                         # LibConst 只看到 split 0–7 行（语句不变）
        LC = LDM.LibConst(lib.LF, linfo['rows'], meta, full=True)
    K.log('LibConst', len(LC.LF), 'rows', round(time.time() - t0, 1), 's', 'view', [(t['key'], t['rows_copied'], t['rows_sentinel']) for t in view['tables']])
    tok, strm = load_libdir(C, A.libs, A.seeds, K.fmd5); K.log('G4LIB tokens', len(tok['t']), 'streams', len(strm['span']))
    X = LDM.feats_np(tok['fine'], tok['dur'], tok['bk'], tok['cls'], tok['att'], tok['rows'], LC, 'pca')
    Xf = LDM.feats_np(tok['fine'], tok['dur'], tok['bk'], tok['cls'], tok['att'], tok['rows'], LC, 'full')
    FS = LDM.FeatStats.fit(X, LDM.BASE_FEATS); FSf = LDM.FeatStats.fit(Xf, LDM.BASE_FEATS)
    np.savez(out, mu_pca=FS.mu, sd_pca=FS.sd, mu_full=FSf.mu, sd_full=FSf.sd, names=np.asarray(LDM.BASE_FEATS), n_tokens=np.int64(len(X)), src=('token libraries, seeds 0-2 (fit splits 0-6)' if list(A.seeds) == [0, 1, 2] else f'token libraries, seeds {A.seeds} (fit splits 0-6)'))   # fixed description (does not depend on the file names)
    cont = list(LDM.CONT); finite = bool(np.isfinite(X).all()); sdpos = bool((FS.sd[cont] > 0).all())
    info = dict(kind='r80_ld_feat_stats', out=str(out), out_md5=K.fmd5(out), libs=str(A.libs), seeds=A.seeds, n_tokens=int(len(X)), finite_all_22=finite, cont_sd_positive=sdpos,
                z_cols_14_16=dict(mu=FS.mu[14:17].tolist(), sd=FS.sd[14:17].tolist()), redirect=redir, sentinel=RD.STATE['sentinel'],
                libconst_view=view, script_md5=K.fmd5(Path(__file__).resolve()), secs=round(time.time() - t0, 1), threads=RTX.thread_record())
    CM.dump(info, out.with_suffix('.json')); K.log('wrote', out, info['out_md5'], 'finite', finite, 'cont sd > 0', sdpos)
    if not (finite and sdpos): raise SystemExit(3)                                           # 不满足即停


def cmd_fit(A, pp):
    from gtlib.r3 import r3_common as K                                                                   # noqa: E402
    ENV = K.setup('main')
    from gauhead import common as CM, redirect as RD, runtime as RTX
    from gtlib.core import p3_common as P3                                                                  # noqa: E402  (原脚本的 import 顺序)
    C = P3.C
    import torch                                                                            # noqa: E402
    from gtlib.rt import rt_ld as LDM                                                                     # noqa: E402
    from gtlib.rt import rt_loss as RL                                                                    # noqa: E402
    from gtlib.r3 import r3_data as RD3                                                                   # noqa: E402
    RD3.LIB_PREFIX = CF.FN('token_lib_prefix')                                                                            # file-name prefix of the token libraries in --libs
    from gtlib.r3 import r3_pbk as PB                                                                     # noqa: E402
    from gtlib.core import p4_common as P4C                                                                 # noqa: E402
    redir = RD.install(pp.extract(A), C, P3, P4C, CF.P4L)
    original = A.paths == 'original'
    policy = A.alpha_d_policy or ('assert' if original else 'record')
    OUTD = Path(A.out); OUTD.mkdir(parents=True, exist_ok=True); out = OUTD / f'LD_{A.arm}_s{A.seed}.npz'
    CM.no_clobber([out, out.with_suffix('.json')], A.allow_overwrite)
    # ---------------- 原脚本语句（main 模式，逐句；改动见头注）
    DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; t0 = time.time()
    E3CL = {s: Path(A.e3_runs) / f'{A.e3_arm}_{A.cl_tag}_s{s}.pt' for s in A.e3_seeds}
    nll0 = {s: K.fmd5(p) for s, p in E3CL.items()}
    torch.manual_seed(A.seed); D = C.data(); meta = D.meta
    calp = Path(A.cal4)
    if original: pass
    half_p = Path(A.ref_dir) / 'HALVES.json'; fsp = Path(A.feat_stats); fold = None
    refRp, nullRp = K.RR_REF_MAIN, K.RR_NULL_D; pass
    refVp, nullVp = K.RR_REF_V_MAIN, K.RR_NULL_V_D; pass
    refCp, nullCp = Path(A.rt3_ref) / 'RR_REF_C_main.npz', Path(A.rt3_ref) / 'RR_NULL_C_D.npz'
    cj = json.load(open(calp)); SAX = [float(v) for v in cj['s_ax']]; alpha_d = float(cj['alpha_d']); redflag_alpha = bool(abs(alpha_d - 1.2) > 0.05)
    if policy == 'assert': assert alpha_d == 1.2
    elif redflag_alpha:
        mk = Path(A.markers); mk.mkdir(parents=True, exist_ok=True)
        (mk / 'REDFLAG_ALPHA_D').write_text(f'{time.strftime("%Y-%m-%dT%H:%M:%S")} alpha_d_cal4={alpha_d} (|alpha_d - 1.2| > 0.05); LD bias init stays log 1.2 (plan 2.7)\n')
    half = json.load(open(half_p)); UA, UB = set(half['A']), set(half['B'])
    refR = np.load(refRp); nullR = np.load(nullRp); refC = np.load(refCp); nullC = np.load(nullCp); refV = np.load(refVp); nullV = np.load(nullVp)
    LOSS = PB.LossC({j: refR[j] for j in RL.TERMS}, {j: (nullR[f'{j}__m'], nullR[f'{j}__s']) for j in RL.TERMS}, refC, nullC, refV, nullV, A.arm, DEV)
    mode = 'pca'; lib, linfo, c_slot, Kc = RD3.library_check(fold); LC = LDM.LibConst(lib.LF, linfo['rows'], meta, full=False)
    ts = RD3.load_lib(fold, seeds=tuple(A.lib_seeds), d=A.libs); tok = ts.tok
    X = LDM.feats_np(tok['fine'], tok['dur'], tok['bk'], tok['cls'], tok['att'], tok['rows'], LC, mode)
    fz = np.load(fsp); FSn = LDM.FeatStats.fit(X, LDM.BASE_FEATS)
    assert np.array_equal(fz['mu_pca'], FSn.mu) and np.array_equal(fz['sd_pca'], FSn.sd), 'feature constants differ from the stored file'
    FS = LDM.FeatStats(fz['mu_pca'], fz['sd_pca'], LDM.BASE_FEATS)
    Xs = FS.apply_np(X); ld = LDM.LD(sig0=np.log(SAX), seed=A.seed)
    poolA = RD3.CropPool(ts, LC, mode, units=UA); poolB = RD3.CropPool(ts, LC, mode, units=UB)
    ld = ld.to(DEV); K.log('arm', A.arm, 'mode main', 'tokens', ts.ntok, 'crops A / B', poolA.n, poolB.n, 'terms', LOSS.terms, round(time.time() - t0, 1), 's')
    for p_ in (poolA, poolB): p_.torch(DEV)
    T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=DEV)
    P0 = T(tok['pose'][:, :3]); F3 = T(tok['fine'][:, :3]); XT = T(Xs)

    def objective(pool, crops):
        R, sil = RD3.realise_batch(pool, crops, P0, F3, ld.gains(XT), ld.sax())
        L, parts, Dl = LOSS.loss(R, sil); return dict(L=L, parts=parts, obj=L)

    rngB = np.random.default_rng(K.BHALF_SEED + 1); EB = [np.sort(rngB.choice(poolB.n, A.bs, replace=False)) for _ in range(A.nb_eval)]

    def evalB():
        with torch.no_grad():
            o = [objective(poolB, c) for c in EB]
            return float(np.mean([float(x['obj']) for x in o])), {j: float(np.mean([float(x['parts'][j]) for x in o])) for j in o[0]['parts']}

    opt = torch.optim.AdamW(ld.parameters(), lr=1e-3, weight_decay=1e-4); rng = np.random.default_rng(A.seed)
    b0, p0 = evalB(); best = dict(step=0, obj=b0, state=ld.export(), parts=p0); curve = [dict(step=0, B_obj=b0, B_parts=p0)]
    K.log('step 0 B', b0, {k: round(v, 3) for k, v in p0.items()})
    nonfinite = 0
    for step in range(1, A.steps + 1):
        crops = np.sort(rng.choice(poolA.n, A.bs, replace=False))
        o = objective(poolA, crops); opt.zero_grad(set_to_none=True); o['obj'].backward()
        if not torch.isfinite(o['obj']): nonfinite += 1; continue
        opt.step()
        if step % A.every == 0 or step == A.steps:
            bo, bp = evalB(); g = ld.gains(XT).detach()
            rec = dict(step=step, A_obj=float(o['obj']), A_parts={j: float(v) for j, v in o['parts'].items()}, B_obj=bo, B_parts=bp,
                       gain_q=torch.quantile(g[::7].reshape(-1), torch.as_tensor([0.05, 0.5, 0.95], dtype=g.dtype, device=g.device)).tolist(), sax=ld.sax().tolist(), secs=round(time.time() - t0, 1))
            curve.append(rec); K.log(json.dumps({k: (round(v, 4) if isinstance(v, float) else v) for k, v in rec.items() if k not in ('A_parts',)}))
            if bo < best['obj']: best = dict(step=step, obj=bo, state=ld.export(), parts=bp)
    np.savez(out, **best['state'], mode=np.asarray(mode), n_extra=np.int64(0), feat_mu=fz['mu_pca'], feat_sd=fz['sd_pca'], best_step=np.int64(best['step']))
    nll1 = {s: K.fmd5(p) for s, p in E3CL.items()}
    if original: g_nll = dict(gate='G-NLL-D', before=nll0, after=nll1, PASS=bool(all(nll0[s] == nll1[s] for s in A.e3_seeds)))
    else: g_nll = dict(gate='G-NLL-D', before=nll0, after=nll1, PASS=bool(all(nll0[s] == nll1[s] for s in A.e3_seeds)), rule='new E3 checkpoints unchanged by LD training (plan S8.6)')
    res = dict(kind='r10c_LD_stageD', arm=A.arm, arm_name=K.ARMS[A.arm]['name'], seed=A.seed, mode_env='main', fold=fold, ld_mode=mode,
               objective={'P': 'L_R(c=1) + P(c=1) + B(c=1)', 'PA': 'L_R(c=1) + P(c=1) + B(c=1) + AX(c=0) + K(c=0)'}[A.arm],
               best_step=best['step'], best_B_obj=best['obj'], best_B_parts=best['parts'], step0_B_obj=b0, step0_B_parts=p0, curve=curve, nonfinite_steps=nonfinite, finite=bool(nonfinite == 0),
               out=str(out), out_md5=K.fmd5(out), refs={n: dict(file=str(p), md5=K.fmd5(p)) for n, p in (('L_R_ref', refRp), ('L_R_null', nullRp), ('PBK_ref', refCp), ('PBK_null', nullCp),
                                                                                                        ('AX_ref', refVp), ('AX_null', nullVp))},
               feat_stats=dict(file=str(fsp), md5=K.fmd5(fsp)), halves=dict(file=str(half_p), md5=K.fmd5(half_p)), cal4=dict(file=str(calp), md5=K.fmd5(calp), s_ax=SAX),
               alpha_d_cal4=alpha_d, alpha_d_policy=policy, redflag_alpha_d=redflag_alpha, ld_bias_init='log 1.2 (rt_ld.LD default b0)',
               token_library=str(A.libs), hp=dict(lr=1e-3, wd=1e-4, bs=A.bs, steps=A.steps, every=A.every, nb_eval=A.nb_eval, c=PB.C_HINGE, c_R=1.0, terms=list(LOSS.terms)),
               crops=dict(A=poolA.n, B=poolB.n), device=DEV, criterion=K.CRIT_MD5, code=dict(train_realiser_py=K.fmd5(Path(__file__).resolve())),
               secs=round(time.time() - t0, 1), G_NLL_D=g_nll, generator='frozen E3_cl (not loaded; LD only)',
               e3_runs=str(A.e3_runs), cl_tag=A.cl_tag, redirect=redir, sentinel=RD.STATE['sentinel'], threads=RTX.thread_record())
    K.dump(res, out.with_suffix('.json')); K.log('wrote', out, res['out_md5'], 'best step', best['step'], 'B obj', best['obj'], 'from', b0, 'G-NLL-D', g_nll['PASS'])
    if not g_nll['PASS']: CM.dump(g_nll, OUTD / f'G-NLL-D_{A.arm}_s{A.seed}.json'); sys.exit(3)


def main():
    ap = argparse.ArgumentParser(description='r80 S8.5–S8.6 实现层 LD：特征常量（stats）与训练（fit）')
    sub = ap.add_subparsers(dest='cmd', required=True)
    ps = sub.add_parser('stats', help='LD_FEAT_STATS（rt_gates_ld.py 的特征常量部分）')
    pps = PathParams(ps, lib='p4l'); AuditParams(ps); PipelineParams(ps); RootParams(ps, model_path=False)
    ps.add_argument('--libs', required=True, help='token_lib_s<seed>.npz 所在目录'); ps.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2], help='token 库种子')
    ps.add_argument('--out', required=True, help='输出 realiser_feat_stats.npz（旁边写同名 .json）')
    pf = sub.add_parser('fit', help='LD 训练（r3_stageD.py --mode main）')
    ppf = PathParams(pf, lib='p4l'); AuditParams(pf); PipelineParams(pf); RootParams(pf, model_path=False)
    pf.add_argument('--arm', default='PA', choices=['P', 'PA'], help='LD 目标（PA = 新主模型用的）'); pf.add_argument('--seed', type=int, required=True, help='LD 种子（W1 初始化 / 取批）')
    pf.add_argument('--libs', required=True, help='token_lib_s0–2 目录'); pf.add_argument('--cal4', required=True, help='CAL4 json（s_ax 作 σ 初值）')
    pf.add_argument('--feat_stats', required=True, help='realiser_feat_stats.npz（由 stats 子命令在同一组 --libs 上写出）；fit 在 --libs 上重算 pca 模式的均值 / 标准差，与文件里的 mu_pca / sd_pca 逐位比较，不同即停；其余键不核')
    pf.add_argument('--e3_runs', required=True, help='E3 检查点目录（只为 G-NLL-D 记 md5，不载入）'); pf.add_argument('--e3_arm', default='E3', help='E3 检查点名前缀')
    pf.add_argument('--cl_tag', default='cl', choices=['cl', 'cl1'], help='E3 检查点名中的阶段')
    pf.add_argument('--lib_seeds', type=int, nargs='+', default=[0, 1, 2], help='读哪几个 G4LIB 种子（生产 = 0 1 2；冒烟只有 0）')
    pf.add_argument('--e3_seeds', type=int, nargs='+', default=[0, 1, 2], help='G-NLL-D 核对哪几个 E3 检查点（生产 = 0 1 2）')
    pf.add_argument('--ref_dir', default=str(CF.R10_REF['train_ref']), help='HALVES.json 所在目录（沿用 r10 文件）')
    pf.add_argument('--rt3_ref', default=str(CF.R10_REF['rt3_ref']), help='RR_REF_C_main / RR_NULL_C_D 所在目录')
    pf.add_argument('--alpha_d_policy', default='', choices=['', 'assert', 'record'], help='CAL4 α_d：assert = 原断言 == 1.2；record = 只记录并按红旗线写 marker（空 = original 时 assert、redirect 时 record）')
    pf.add_argument('--markers', default=str(CF.R8 / 'markers'), help='红旗 marker 目录')
    pf.add_argument('--steps', type=int, default=3000, help='训练步数'); pf.add_argument('--bs', type=int, default=256, help='批大小（crop 数）')
    pf.add_argument('--every', type=int, default=250, help='每多少步在 B 半评估'); pf.add_argument('--nb_eval', type=int, default=8, help='B 半固定批数')
    pf.add_argument('--out', required=True, help='输出目录（LD_<arm>_s<seed>.npz / .json）')
    A = ap.parse_args()
    _RT.check_parsed(A, __file__); _RT.apply_device(A, CF.J); apply_roots(ps if A.cmd == 'stats' else pf, A)   # T2：设备与数据根；不给新参数时只执行无副作用的空操作
    if A.cmd == 'stats': cmd_stats(A, pps)
    else: cmd_fit(A, ppf)
    write_cfg((Path(A.out) if A.cmd == 'stats' else Path(A.out) / f'LD_{A.arm}_s{A.seed}.npz').with_suffix('.cfg_args.json'), A)   # T1：产物旁写 cfg_args（正常结束时）


if __name__ == '__main__':
    main()
