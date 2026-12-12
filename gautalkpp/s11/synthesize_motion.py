#!/usr/bin/env python3
"""头部运动生成的新入口。处理器、只推理。

用途：给定模型检查点（按人 / 种子的模板）、实现层 LD、片段库输入（经 gauhead/redirect.py 的 --参数），对每位人物的测试片段生成头部转动流，
      并按设计把平移 tr、tr_zero_res 与每个 token 的库行号 tok_ix 存进流文件。一次运行 = 一个臂（--arm）× 若干人物（--persons）。
      覆盖的场合：S11.1 主模型生成（打开 / 关闭语义、逐人界 own）、仅预训练（人群界 pop）、中途否定检查（6.3：仅预训练、种子 3、pop）、
      臂选择探针（6.4：--inject <类> --bounds none，种子 0，r74 注入位置）、S11.1b 单位对照（--query_attr_units 三种取值）。
语句出处（逐句照抄的部分；只改入口与路径）：
  人物目标片段         targets()  = r40_multiid/scripts/r40_gen.py:57-61（'test'），分片目录来自 --person_shards
  注入探针             paint()    （r74 注入位置 sites/<P>.json；arm 名 BASE / NULL / L_<类>）
  加界层与记录 / 核对   s11lib/r66_copy.py（r66 生成程序 11 个函数的逐字副本）
  load_bounds          两份界文件之间的一致性核对
  一臂生成 gen_arm()   γ_a（rt_common.CFG）与 γ_s 一样在调用前后设 / 复原；单位换算层（s11lib/units.py）在加界层外面装、先拆
  生成本体             r40_gen.gen_hdtf → r37_gen.gen → rt_gencore.gen_ld（只读 import，原样调用；r30_gen.ld_of 换成 --ld_dir 下的 LD，记进 redirect）
  环境核对 check_env() 线程数取 OMP_NUM_THREADS（可不等于 1）
  存盘 save()          = r40_gen.save + .bound.npz；npz 另加 tr、tr_zero_res、tok_ix（与 tok_* 同序，R['dec'][own0]['ix']），
                         ref 两处换算时另加 tok_att_spk（换算前的 z）
  每臂判定 G_GEN       = r40_gen.save 的 ok（覆盖 1、回退 0、非法 0、rot 有限、帧数对）+ tr 有限；加界臂另加 tok_check
                         （越界 0、不可行 0；不满足 = genfail 'bound'，流不存）；“被重抽或截断的 token 占比”逐人超过上限只记红旗（全部流合计的判定不在本程序内）
                         （口径：并集 b_nre > 0 或截断 / 全部存盘 token）
检查点：--ckpt_tpl 的占位符 {P} 人物、{s} 生成种子、{k} = s − --ckpt_seed_offset、{G} = 组名（--group_names 按 SPLIT_R40.json 的组号取）；
      组号 0（ALL）若给了 --ckpt_tpl_all 就用它。r66 part A：主模型 {k} 不用、种子 3–5；仅预训练 k = s − 3。
种子：torch.manual_seed(91000 + s)（rt_gencore.py:129，C.SEED0）；路径排列 rot[k]，k = 种子序号 × nd + 路径号。LD：每个生成种子 g 用 --ld_tpl.format(m = g % 3)
。
输出：<out>/<P>/<arm>.npz（+ .json、加界臂 .bound.npz）、
      <out>/gates/GEN_<P>_<arm>.json（每臂判定）、<out>/SAMPLES_<arm>.md5（本次写出的流清单）、<out>/RUN_<arm>.json（本次运行记录）。
      已存在的输出：判定 PASS 且 md5 对得上就跳过，否则拒绝（--allow_overwrite 除外）。退出码：0 全部通过；3 有臂 G_GEN 不过；4 加界层问题（r66 同义）。
import 时不读盘、不断言、不装钩子。"""
import sys, os, json, time, hashlib, argparse, gc, traceback, pickle
from pathlib import Path
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent; S8 = HERE.parent / 's8'
for _p in (str(S8), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
from gauhead import runtime as _RT; _RT.early_env(__file__, sys.argv[1:]) if __name__ == '__main__' else None                 # noqa: E402,E702  T2：import 数值库之前；不给新参数时只执行无副作用的空操作
from gauhead import config as CF                                                           # noqa: E402  (纯常量)
from gauhead.arguments import ParamGroup, PathParams, AuditParams, GenParams, write_cfg, get_combined_args, GEN_CFG_WHITELIST, PipelineParams, RootParams, apply_roots   # noqa: E402  (T1：GenParams 搬到 arguments/)
from s11lib import common11 as C11                                                         # noqa: E402

fmd5 = C11.fmd5
SELF_MD5 = fmd5(__file__)                                                                   # 进程启动时算
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------ 模块（main 里 import 后填）
G40 = G0 = GC = C = P3 = PM = P4M = P4C = FX = RTC = torch = R6 = None


def check_env():
    """线程数 = OMP_NUM_THREADS"""
    assert RTC.MODE == 'main', RTC.MODE
    assert tuple(P3.FIT) == (0, 1, 2, 3, 4, 5, 6), P3.FIT
    assert PM.DEV == 'cpu' and GC.DEV == 'cpu' and P4M.DEV == 'cpu', (PM.DEV, GC.DEV, P4M.DEV)
    assert not torch.cuda.is_available() and not torch.cuda.is_initialized()
    assert GC.P4M is P4M and G0.P4M is P4M and getattr(P4M.rollout4, '_r29', False), 'the r30_genpatch layer around P4M.rollout4 is missing'
    m = fmd5(GC.__file__)                                                                   # 只记录（库已收进 gtlib，md5 不再与登记值比）
    NT = int(os.environ['OMP_NUM_THREADS']); torch.set_num_threads(NT); assert torch.get_num_threads() == NT
    if int(C.SEED0) != C11.SEED0: raise SystemExit(f'synthesize_motion: C.SEED0 is {C.SEED0}, need 91000')
    import numpy as np
    return dict(threads=NT, torch=str(torch.__version__), numpy=str(np.__version__), rt_gencore_md5=m, cfg=float(RTC.CFG), gsem=float(RTC.GSEM), kb=int(RTC.KB),
                dev=dict(PM=str(PM.DEV), GC=str(GC.DEV), P4M=str(P4M.DEV)), cvd=os.environ.get('CUDA_VISIBLE_DEVICES'), rt_cpu=os.environ.get('RT_CPU'), seed0=int(C.SEED0),
                python=sys.version.split()[0])


def load_bounds(fp, fq):
    """两份界文件之间的一致性核对"""
    import numpy as np
    m1, m2 = fmd5(fp), fmd5(fq)
    b = json.load(open(fp)); q = json.load(open(fq)); assert q['base']['md5'] == m1 and q['population']['D'] == b['D'] and q['population']['E'] == b['E'] and int(q['axes_bounded']) == 3
    f32 = lambda v: np.asarray(v, np.float32)
    per = {p: (f32(v['D']), f32(v['E'])) for p, v in q['persons'].items()}; pop = (f32(b['D']), f32(b['E']))
    assert all(d.shape == (R6.NAX,) and e.shape == (R6.NAX,) and (d >= pop[0]).all() and (e >= pop[1]).all() for d, e in per.values())
    return dict(pop=pop, per=per, md5=dict(pop=m1, per=m2), persons_A=list(q['inputs']['persons_A']), persons_B=list(q['inputs']['persons_B']))


def targets(shard_dir, P):
    """== r40_gen.targets(P, 'test')（r40_gen.py:57-61）；分片目录来自 --person_shards"""
    import numpy as np
    d = pickle.load(open(Path(shard_dir) / f'{P}.pkl', 'rb')); assert d['person'] == P
    tr = [s for s in d['spans'] if s['role'] == 'ft_tr' and int(s['nseg']) >= 17]; w = np.array([int(s['n']) for s in tr], np.float64)
    off = (np.stack([np.asarray(s['off'], np.float64) for s in tr]) * w[:, None]).sum(0) / w.sum()
    return [(f"{P}|{s['unit']}|{s['a']}", s, off.astype(np.float32), 'ft_tr pieces frame-weighted mean off') for s in d['spans'] if s['role'] == 'test' and int(s['nseg']) >= 17]


def paint(tg, S, cat):
    """注入位置核对 + 词表标签列置 1；cat 为 None 时只核对、不改值"""
    import numpy as np
    assert len(tg) == len(S['units']) and all(t[1]['unit'] == u and int(t[1]['a']) == a and int(t[1]['n']) == n for t, u, a, n in zip(tg, S['units'], S['a'], S['n']))
    tg2 = []; col = C11.CATS.index(cat) if cat is not None else None
    for k, (nm, s, off, src) in enumerate(tg):
        sem = np.array(s['frames']['sem'], copy=True)
        if col is not None:
            for a_, b_ in S['paint'][k]: sem[a_:b_, col] = 1
        s2 = dict(s); s2['frames'] = dict(s['frames'], sem=sem); tg2.append((nm, s2, off, src))
    return tg2


def ckpt_paths(A, P, groups, gname):
    g = int(groups[P]); tpl0 = A.ckpt_tpl_all if (g == 0 and A.ckpt_tpl_all) else A.ckpt_tpl
    if '{G}' in tpl0 and g not in gname: raise SystemExit(f'synthesize_motion: --group_names has no name for group {g} ({P}); the template uses {{G}}')
    G = gname.get(g, ''); tpl = A.ckpt_tpl_all if (g == 0 and A.ckpt_tpl_all) else A.ckpt_tpl
    seed_tpl = {}
    if getattr(A, 'ckpt_tpl_seed', '') and not (g == 0 and A.ckpt_tpl_all):                  # 按生成种子换模板（默认空 = 原行为）
        seed_tpl = {int(k_): v_ for k_, v_ in (x.split('=', 1) for x in A.ckpt_tpl_seed.split('|') if x)}
    return {int(s): Path(seed_tpl.get(int(s), tpl).format(P=P, s=int(s), k=int(s) - int(A.ckpt_seed_offset), G=G)) for s in A.seeds}


def ckpt_check(cks, at):
    """检查点与其训练 json 一致（ckpt_md5、finite）；训练所用形态量表 md5 = 生成时载入的
    （json 没有 attr.md5 时记录“无记录”）。不一致即退出。"""
    out = {}
    for s, pt in cks.items():
        jj = json.load(open(Path(pt).with_suffix('.json'))); m = fmd5(pt)
        r = dict(ckpt_md5_json=jj.get('ckpt_md5'), ckpt_md5=m, finite=jj.get('finite'), attr_md5_json=(jj.get('attr') or {}).get('md5'), attr_md5_loaded=at['md5'])
        if jj.get('ckpt_md5') != m: raise SystemExit(f'synthesize_motion: {pt} is not the checkpoint its training json describes (ckpt_md5)')
        if 'finite' in jj and jj['finite'] is not True: raise SystemExit(f'synthesize_motion: training json of {pt} says finite = {jj["finite"]}')
        if r['attr_md5_json'] is not None and r['attr_md5_json'] != at['md5']: raise SystemExit(f'synthesize_motion: {pt} was trained with attribute table md5 {r["attr_md5_json"]}, generation loads {at["md5"]}')
        out[str(s)] = r
    return out


def gen_arm(tg, cks, gamma_s, gamma_a, semnull, seeds, nd, bound, units):
    """生成一臂（含 γ_a 与单位换算层）。-> dict(ok, R, rot, rec, T, meta, ids, secs, checks[, bstats]) or dict(ok=False, genfail)"""
    assert all(Path(p).is_file() and Path(p).with_suffix('.json').is_file() for p in cks.values()), cks
    gs0, cf0 = float(RTC.GSEM), float(RTC.CFG)                                               # 调用前的值（frozen：3.0 / 1.5），调用后原样复原
    assert (gs0, cf0) == (3.0, 1.5), ('rt_common.GSEM / CFG are not the frozen values', gs0, cf0)
    t0 = time.time(); RTC.GSEM = float(gamma_s); RTC.CFG = float(gamma_a); st = None
    if bound is not None: R6.layer_install(bound)
    if units is not None: units.install()
    try:
        R, rot, rec, T, meta, ids = G40.gen_hdtf(tg, cks, list(seeds), nd, semnull)
    except C11.GENFAIL_TYPES as e:
        if type(e) not in C11.GENFAIL_TYPES: raise
        tb = traceback.extract_tb(e.__traceback__)[-1]
        return dict(ok=False, genfail=dict(type=type(e).__name__, msg=str(e)[:300], file=tb.filename, line=tb.lineno), secs=round(time.time() - t0, 1))
    finally:
        RTC.GSEM = gs0; RTC.CFG = cf0
        if units is not None: units.remove()
        if bound is not None: st = R6.layer_remove()
    ch = dict(gsem_info=float(R['info']['gsem']), cfg_info=float(R['info']['cfg']))
    ch['gsem_ok'] = bool(ch['gsem_info'] == float(gamma_s)); ch['cfg_ok'] = bool(ch['cfg_info'] == float(gamma_a))
    ch['loader_ok'] = bool(all(rec[int(s)]['ckpt'] == str(cks[s]) and rec[int(s)]['sem_on'] is True and rec[int(s)]['sem_null_all_train'] is False
                               and rec[int(s)]['semnull_inference'] is bool(semnull) for s in seeds))
    if not (ch['gsem_ok'] and ch['cfg_ok'] and ch['loader_ok']): raise SystemExit(f'synthesize_motion: gsem / cfg / loader check failed: {ch}')
    g = dict(ok=True, R=R, rot=rot, rec=rec, T=[int(x) for x in T], meta=meta, ids=ids, secs=round(time.time() - t0, 1), checks=ch)
    if bound is not None: g['bstats'] = R6.tok_stats(st, g, seeds, bound)
    return g


def save(out, g, js_extra, extra_arrays, bound):
    """== r40_gen.save（r40_gen.py:89-99）+ 附加数组 + .bound.npz"""
    import numpy as np
    R, rot, rec, T, meta, ids = g['R'], g['rot'], g['rec'], g['T'], g['meta'], g['ids']
    off = np.r_[0, np.cumsum(T)].astype(np.int64); tok = {k: v for k, v in R['tok'].items()}
    extra = dict(ids=ids) if ids is not None else {}
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, rot=rot, off=off, T=np.asarray(T), seeds=np.asarray(js_extra['seeds']), nd=js_extra['nd'], **extra, **tok, **extra_arrays)
    inf = R['info']; ok = bool(all(c == 1.0 for c in inf['cover']) and R['dec'][('own', 0.0)]['fallbacks'] == 0 and int(inf['n_tokens_illegal_cell']) == 0
                               and np.isfinite(rot).all() and rot.shape[1] == int(sum(T)))
    fin_tr = bool(all(np.isfinite(v).all() for k, v in extra_arrays.items() if k in ('tr', 'tr_zero_res')))
    js = dict(**js_extra, rec=rec, spans=meta, out=str(out), out_md5=fmd5(out), cover=inf['cover'], fallbacks=R['dec'][('own', 0.0)]['fallbacks'],
              illegal=int(inf['n_tokens_illegal_cell']), n_tokens=int(inf['n_tokens']), ld=inf['ld'], code=SELF_MD5, G_GEN40=ok, tr_finite=fin_tr)
    if bound is not None:
        sb = out.with_suffix('.bound.npz'); np.savez(sb, D=bound['D'], E=bound['E'], **g['bstats']['tok']); js['bound_npz_md5'] = fmd5(sb)
    json.dump(js, open(out.with_suffix('.json'), 'w'), indent=1, default=str)
    return bool(ok and fin_tr), js


def units_any_left():
    return bool(getattr(P4M.rollout4, '_units', False) or getattr(GC.PG.retrieve, '__self__', None) is not None)


def main():
    ap = argparse.ArgumentParser(description='r80 第 11 步头部运动生成（r66_gen / r40_gen / rt_gencore 语句的参数化入口；处理器）')
    pp = PathParams(ap, lib='p4l'); gp = GenParams(ap); au = AuditParams(ap); PipelineParams(ap); RootParams(ap)
    A = ap.parse_args(); t_start = time.time()
    from gtlib import paths as _gtp; _gtp.set_split_file(A.split_file)                      # library functions read the same split file
    rb = get_combined_args(ap, A, A.load_cfg, GEN_CFG_WHITELIST) if A.load_cfg else None          # T1：--load_cfg 默认空 = 不读回
    _RT.check_parsed(A, __file__); _RT.apply_device(A, CF.J); roots = apply_roots(ap, A, skip=(rb['applied'] if rb else ()))   # T2：读回优先于路径根；不给新参数时只执行无副作用的空操作
    if A.model_path and not A.out: A.out = A.model_path                                      # T2：产物根
    global G40, G0, GC, C, P3, PM, P4M, P4C, FX, RTC, torch, R6
    assert A.lib == 'p4l', 'generation uses the p4lib copy (rt_gencore imports p4lib)'
    assert A.arm and A.persons and A.ckpt_tpl and A.out, '--arm / --persons / --ckpt_tpl / --out are required'
    from gauhead import common as CM, redirect as RD, runtime as RTX
    torch_before = 'torch' in sys.modules                                                   # RT_CPU=1 时 gtlib.runtime 已 import torch（r66 的断言在这里只记录）
    from gtlib.gen import r40_gen as _G40                                                                  # noqa: E402  (只读 import；带入 r37_gen / r30_gen / rt_gencore / p4lib)
    G40 = _G40; G0, GC, C, P3, PM = G40.G0, G40.GC, G40.C, G40.P3, G40.PM; RTC = GC.K; P4M = GC.P4M; P4C = GC.P4C; FX = GC.FX
    import torch as _torch; torch = _torch                                                 # noqa: E402
    import numpy as np                                                                      # noqa: E402
    from s11lib import r66_copy as _R6, units as UN, trsave as TS                          # noqa: E402
    R6 = _R6; R6.bind(torch, PM, P4M, A.nd)
    redir = RD.install(pp.extract(A), C, P3, P4C, CF.P4L)
    env = check_env(); env['torch_imported_before_entry'] = torch_before
    # ---- 实现层：r30_gen.ld_of（RK.RT3 / runs / realiser_s{g % 3}）换成 --ld_dir / --ld_tpl
    ld_files = {int(s): Path(A.ld_dir) / A.ld_tpl.format(m=int(s) % 3) for s in A.seeds}
    orig_ld = os.path.realpath(str(C11.OLD_LD_DIR)) == os.path.realpath(A.ld_dir) and A.ld_tpl == CF.FN('ld_prefix') + '{m}.npz'
    if A.paths == 'original':
        assert orig_ld, '--paths original uses the frozen LD (RT/r10/round3/runs) only'
        G0.check_ld(); ld_note = 'r30_gen.ld_of unchanged; r30_gen.check_ld() passed (FROZEN_ARMS_C md5)'
    else:
        _ld_dir, _ld_tpl = Path(A.ld_dir), A.ld_tpl
        G0.ld_of = lambda g: GC.ld_bundle(_ld_dir / _ld_tpl.format(m=int(g) % 3))
        if orig_ld: G0.check_ld()
        redir['items'].append(dict(target='r30_gen.ld_of', old='RK.RT3/runs/' + CF.FN('ld_prefix') + '{g % 3}.npz', new=str(_ld_dir / _ld_tpl)))
        ld_note = 'r30_gen.ld_of replaced' + ('; frozen LD, check_ld() passed' if orig_ld else '')
    G0.T0 = time.time(); G0.PG.guard_emt()                                                  # r40_gen.py:137
    # ---- 人物、分组、检查点
    wrapper = json.loads(os.environ['S11_WRAPPER']) if os.environ.get('S11_WRAPPER') else None    # 经 beat/synthesize_beat.py 包装时它写的记录
    if wrapper is not None: pass
    pass
    groups = {p: int(v['group']) for p, v in json.load(open(A.split_file))['persons'].items()}
    gname = {int(k): v for k, v in (x.split('=') for x in A.group_names.split(',') if x)}
    PP = [p for p in A.persons.split(',') if p]; assert PP and all(p in groups for p in PP), PP
    cks_all = {P: ckpt_paths(A, P, groups, gname) for P in PP}
    semnull = A.sem == 'null'; cat = None if A.inject == 'none' else A.inject
    assert cat is None or cat in C11.CATS, A.inject
    assert not (cat is not None and not A.sites_dir), '--inject needs --sites_dir'
    BD = load_bounds(A.bounds_pop, A.bounds_person) if A.bounds != 'none' else None
    if BD is not None and A.bounds == 'own' and [p for p in PP if p not in BD['per']]:
        raise SystemExit(f'--bounds own: {A.bounds_person} has no per-person bound for {[p for p in PP if p not in BD["per"]]}; give a file that lists them or --bounds pop')
    at = P4C.load_attr(None)                                                                # 形态量表（redirect 后为 --attr_dir；单位换算用其 mu / sd）
    ex = FX.ExLib.load(A.exlib) if A.save_tr == 't1' else None; beta = FX.ST.Ref.load(A.ref_fit).beta if A.save_tr == 't1' else None
    if A.save_tr == 't1':
        pass
        c_slot, Kc = P3.load_classes(); lib_, _li = P3.library(c_slot, Kc, de=np.load(C.DUR_EDGES))
        assert np.array_equal(np.asarray(lib_.LF), ex.LF), 'exlib rows differ from the library rows (rt_gencore.py:119)'; del lib_, _li
    # ---- 生成
    outd = Path(A.out); (outd / 'gates').mkdir(parents=True, exist_ok=True)
    fails, layer_fails, done, samples = [], [], [], []
    for P in PP:
        t0 = time.time(); tg = targets(A.person_shards, P)
        assert len(tg) > 0 and all(s['role'] == 'test' and int(s['nseg']) >= 17 for _, s, _, _ in tg), P
        site_rec = None
        if A.sites_dir:
            sf = Path(A.sites_dir) / f'{P}.json'; S = json.load(open(sf)); tg = paint(tg, S, cat); site_rec = dict(file=str(sf), md5=fmd5(sf), n_sites=len(S['rows']), inject=cat)
        cks = cks_all[P]; out = outd / P / f'{A.arm}.npz'; gr = outd / 'gates' / f'GEN_{P}_{A.arm}.json'
        if out.exists() or gr.exists():
            r = json.load(open(gr)) if gr.exists() else {}
            if r.get('PASS') and out.exists() and fmd5(out) == r.get('out_md5'): log('skip', P, A.arm, 'done'); done.append(P); samples.append(out); continue
            if not A.allow_overwrite: raise SystemExit(f'synthesize_motion: {out} / {gr} exist but do not match a passed record; look at them first')
        miss_ck = [str(p) for p in cks.values() if not (p.is_file() and p.with_suffix('.json').is_file())]
        if miss_ck: raise SystemExit(f'synthesize_motion: checkpoint missing for {P}: {miss_ck}')
        ck_rec = ckpt_check(cks, at)
        bound = None if A.bounds == 'none' else R6.bound_spec(BD, A.bounds, P, axes=A.bound_axes)
        units = None
        if A.query_attr_units != 'speaker':
            mu_p, sd_p = UN.person_stats(A.person_attr, P); units = UN.Units(A.query_attr_units, GC, P4M, torch, at, mu_p, sd_p)
        g = gen_arm(tg, cks, A.gamma_s, A.gamma_a, semnull, A.seeds, A.nd, bound, units)
        rec = dict(gate='G_GEN', person=P, arm=A.arm, code=SELF_MD5, t=time.strftime('%F %T'))
        if not g['ok']:
            rec.update(PASS=False, genfail=g['genfail'], secs=g['secs']); json.dump(rec, open(gr, 'w'), indent=1, default=str)
            fails.append((P, g['genfail'])); log('GEN-FAIL', P, A.arm, g['genfail']['type'], f"{g['genfail']['file']}:{g['genfail']['line']}")
            if os.path.basename(str(g['genfail']['file'])) in ('r66_copy.py', 'units.py'): layer_fails.append(P)
            continue
        nk = len(A.seeds) * A.nd; chk = None; share = None
        if bound is not None:
            chk = R6.tok_check(g['R']['tok'], g['rot'], tg, bound['D'], bound['E'], nk); sm = g['bstats']['summary']; bt = g['bstats']['tok']
            un = (np.asarray(bt['b_nre']) > 0) | (np.asarray(bt['b_c1']) | np.asarray(bt['b_c2'])).any(1)              # 并集口径
            n_union = int(un.sum()); n_tok_b = int(len(un)); share = float(n_union) / max(n_tok_b, 1)
            if not (chk['n_above_D'] == 0 and chk['n_above_E'] == 0 and sm['n_infeasible'] == 0):
                rec.update(PASS=False, genfail='bound', G_BND66=False, bound=sm, check=chk); json.dump(rec, open(gr, 'w'), indent=1, default=str)
                fails.append((P, 'bound')); layer_fails.append(P); log('G-BND FAIL', P, A.arm, 'stream not saved'); continue
        ix = np.asarray(g['R']['dec'][('own', 0.0)]['ix'], np.int32); assert len(ix) == len(g['R']['tok']['tok_t'])
        extra_arr = dict(tok_ix=ix)
        if units is not None and units.mode == 'ref':                                    # 三种单位都另存模型原始输出的形态量（说话人单位）
            spk = np.concatenate(units.spk); assert spk.shape == g['R']['tok']['tok_att'].shape; extra_arr['tok_att_model'] = spk
        else: extra_arr['tok_att_model'] = np.array(g['R']['tok']['tok_att'], np.float32, copy=True)
        att_units = dict(tok_att=('ref' if A.query_attr_units == 'ref' else 'speaker'), tok_att_model='speaker（模型形态头原始输出）',
                         retrieval_query=('speaker' if A.query_attr_units == 'speaker' else 'ref'), realiser_input=('ref' if A.query_attr_units == 'ref' else 'speaker'))
        inv = None
        if A.save_tr == 't1':
            tr, tr0, inv = TS.t1_all(g['R']['tok'], ix, np.asarray(g['rot'], np.float32), g['T'], nk, C, FX, ex, beta)
            assert inv['starts_equal'] and inv['starts_equal_zero'] and inv['all_tokens_used'], inv
            extra_arr.update(tr=tr, tr_zero_res=tr0)
        js_extra = dict(name=A.arm, person=P, target='test', semnull=bool(semnull), seeds=[int(s) for s in A.seeds], nd=int(A.nd),
                        ck=','.join(f'{s}={cks[s]}' for s in A.seeds), secs=g['secs'],
                        s11=dict(code=SELF_MD5, arm=A.arm, gamma_s=float(A.gamma_s), gamma_a=float(A.gamma_a), sem=A.sem, bounds=A.bounds, inject=cat, sites=site_rec,
                                 query_attr_units=A.query_attr_units, units=(units.record() if units is not None else None), att_units=att_units, save_tr=A.save_tr, t1_invariants=inv, smoke=bool(A.smoke), wrapper=wrapper, split_file=dict(file=str(A.split_file), md5=fmd5(A.split_file)),
                                 ckpt_check=ck_rec, max_redraw_share=float(A.max_redraw_share), nd_expected=int(A.nd),
                                 bound_record=(None if bound is None else dict(g['bstats']['summary'], bounds_md5=bound['md5'], nre_max=R6.NRE, private_seed_offset=R6.BSEED, n_union=n_union, n_tok_union=n_tok_b, share_union=share)),
                                 checks=g['checks'], env=env, ckpt={str(s): dict(ckpt=str(cks[s]), md5=fmd5(cks[s])) for s in A.seeds},
                                 ld={str(s): dict(file=str(ld_files[int(s)]), md5=fmd5(ld_files[int(s)])) for s in A.seeds}, attr=dict(src=str(at['src']), md5=at['md5']),
                                 person_shard=dict(file=str(Path(A.person_shards) / f'{P}.pkl'), md5=fmd5(Path(A.person_shards) / f'{P}.pkl'))))
        ok, js = save(out, g, js_extra, extra_arr, bound)
        red_person = bool(share is not None and share > float(A.max_redraw_share))          # 逐人超过只记红旗；判定在 ggen 的合计上
        rec.update(PASS=bool(ok), G_GEN40=ok, cover=js['cover'], fallbacks=js['fallbacks'], illegal=js['illegal'], finite=bool(np.isfinite(g['rot']).all()), tr_finite=js['tr_finite'],
                   share_redrawn=share, n_union=(None if bound is None else n_union), n_tok_union=(None if bound is None else n_tok_b), red_redraw_person=red_person,
                   max_redraw_share=float(A.max_redraw_share), G_BND66=(None if bound is None else True), check=chk,
                   out=str(out), out_md5=js['out_md5'], bound_npz_md5=js.get('bound_npz_md5'), secs=g['secs'])
        json.dump(rec, open(gr, 'w'), indent=1, default=str); samples += [out, out.with_suffix('.json')] + ([out.with_suffix('.bound.npz')] if bound is not None else [])
        if not rec['PASS']: fails.append((P, 'G_GEN'))
        log('G_GEN', P, A.arm, rec['PASS'], 'tokens', js['n_tokens'], 'share_redrawn', share, g['secs'], 's'); done.append(P)
        del g; gc.collect()
    assert getattr(P4M.rollout4, '_r29', False) and not getattr(P4M.rollout4, '_r66', False) and not getattr(P4M.rollout4, '_units', False)
    assert float(RTC.GSEM) == 3.0 and float(RTC.CFG) == 1.5 and not torch.cuda.is_initialized()
    if units_any_left(): raise SystemExit('synthesize_motion: a units wrapper is still installed')
    sp = outd / f'SAMPLES_{A.arm}.md5'
    with open(sp, 'a') as f:
        for x in samples: f.write(f'{fmd5(x)}  {x}\n')
    inputs = dict(ckpts=sorted({str(c) for P in PP for c in cks_all[P].values()}), ld=sorted({str(x) for x in ld_files.values()}), person_shards=A.person_shards, persons=PP,
                  person_attr=(A.person_attr if A.query_attr_units != 'speaker' else None), sites_dir=(A.sites_dir or None), bounds=(A.bounds != 'none'), save_tr=A.save_tr,
                  attr_dir=str(at['src']), ref_sem=(A.ref_sem if A.paths == 'redirect' else None))
    run = dict(kind='R80_S11_GEN_RUN', argv=sys.argv, args=vars(A), inputs=inputs, env=env, redirect=redir, sentinel=RD.STATE['sentinel'], ld_note=ld_note, smoke=bool(A.smoke), wrapper=wrapper, persons=PP, done=done, fails=[(p, str(f)) for p, f in fails], layer_fails=layer_fails, secs=round(time.time() - t_start, 1), threads=RTX.thread_record(),
               code=dict(synthesize_motion=SELF_MD5, r66_copy=fmd5(R6.__file__), units=fmd5(UN.__file__), trsave=fmd5(TS.__file__)), t=time.strftime('%F %T'))
    json.dump(run, open(outd / f'RUN_{A.arm}.{os.getpid()}.json', 'w'), indent=1, default=str, ensure_ascii=False)
    write_cfg(outd / f'CFG_{A.arm}.{os.getpid()}.cfg_args.json', A, dict(load_cfg=rb, roots=roots))      # T1：cfg_args（文件名不匹配下游的 RUN_*.json / GEN_*.json / */*.npz 扫描）
    log('synthesize_motion', A.arm, 'done', len(done), 'fails', len(fails), 'layer', len(layer_fails), round(time.time() - t_start, 1), 's')
    return 4 if layer_fails else (3 if fails else 0)


if __name__ == '__main__':
    sys.exit(main())
