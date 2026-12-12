#!/usr/bin/env python3
"""r80 第 8 步读数副本：否定词处语义读数 + 方法流载入 + V 档 S1 读数副本 + 移植门 G-SEMPORT-M。

依据：（读数进程、S37 垫片）、第 7 节（方法流与种子切片写成临时 npz 并进流清单）、第 8.2 节（读数代码、
      臂集合、移植门 G-SEMPORT-M (a)(b)(c)）、第 9.2 节（read_*.py）。方法名单。
进程类型：读数进程（只读旧流与旧读数，不训练、不生成、不用显卡）。照抄模块的全局名 S37 换成垫片（第 2.1 节）。
子命令（python -I -B read_sem80.py <子命令> --参数）：
  prepare   把方法流（r41 base_arm 规范化缓存 / r42 p_arm 逐片规范化）与 r66 流的种子切片写成带 rot、off 的临时 npz
            （--tmp_dir，默认 RT/r80_noqwen/s8/read_tmp/thr/<P>/<臂>.npz），并写输入清单（--samples_out，每行 "md5  路径"，
            含临时 npz、其来源、分片、参照读数与本读数要打开的其余数据文件）。不读任何读数。
  port      移植门 G-SEMPORT-M（--part a|b|c，各写一个 json）：
            (a) 副本在硬判据族 13 个方法（22 人；KDTalker 不在 r45.X4 里）上的 Δ（yd、shake、vy）与 r45.X4.RESULT 826a338d
                X4_DIMS_PUB.json readings[量][方法]['delta'] 逐位相同；
            (b) 副本在 RB_G30（r66 已登记流）上的 ρ（三个量）与 r66.RESULT.SEM 6cd62627 逐位相同（json 摘要 + BOOT_SEM_R66.npz 复本向量）；
            (c) V 档 S1 副本在 4 个次要方法上的 ρ（yd、shake）与 r42 SEM_R42V_A.json 逐位相同（json 摘要 + BOOT_SEM_R42V_A.npz 复本向量）。
本文件里的照抄部分（逐字，出处标在各处）：
  compute()      逐字照抄的读数语句。
  模块全局量     D / PS / S40 / S37 / MEAS / clean / log；改动：S40 直接用 r40_sem（r66 的 _Shim 只为 B 组 5 人，
                   本读数只有 22 人，_Shim 对这 22 人就是调 r40_sem.person_spans）；S37 在 setup() 里先取 D.S37，
                   再按设计换成 gauhead.s37_shim（垫片），compute() 正文不动。
  r41 方法载入   = r41_cmp/scripts/r41_common.py:63-75 base_arm(canon=True)；改动：缓存不存在或 src_md5 不符时只在内存里规范化，不写缓存。
  r42 方法载入   p_arm（逐字照抄）。
  V 档读数       run_spans、cmd_v（只取 S1 一档）与 run_slices；
                   改动：臂集合 = 名单内 4 个次要方法 + 调用者给的本文一侧臂（不再固定 FTSF / FTSFNULL / PT），PAIRS 为空，不写文件，
                   S37 用垫片；统计 r40_sem.readout 原样 import。"""
import sys, os, json, time, hashlib, inspect, ast, argparse
from pathlib import Path
S8 = Path(__file__).resolve().parent
if str(S8) not in sys.path: sys.path.insert(0, str(S8))
if str(S8.parent) not in sys.path: sys.path.append(str(S8.parent))                 # repo root (gtlib) when run directly

from gtlib import paths as _gtpaths                                                        # noqa: E402  (根目录来自命令行 --data_root / --runtime_root)
J = _gtpaths.root('J'); RT = _gtpaths.root('RT')
C80 = J / 'r80_noqwen'; D80 = RT / 'r80_noqwen'; R8 = D80 / 's8'
C40 = J / 'r40_multiid'; D40 = RT / 'r40_multiid'; C66 = J / 'r66_recipefix'; D66 = RT / 'r66_recipefix'
DH41 = RT / 'r41_cmp'; C42 = J / 'r42_more'; DH42 = RT / 'r42_more'; C45 = J / 'r45_semcmp'
# 第 0 节
HARD_R42 = ('artalk', 'ethead', 'dualtalk', 'difface3d', 'joyvasa', 'anitalker', 'emage')
HARD_R41 = ('dpt', 'diffsheg', 'dawn', 'aniportrait', 'kdtalker', 'ditto', 'unils')
HARD = HARD_R42 + HARD_R41
HARD22 = tuple(m for m in HARD if m != 'kdtalker')                      # 22 人一次调用的 13 个
SECONDARY = ('float', 'dystream', 'avatarforcing', 'soulx')
R41_ALL = ('audio2head', 'sadtalker', 'dpt', 'diffsheg', 'dawn', 'aniportrait', 'kdtalker', 'ditto', 'unils')   # r41_common.py:10
R66_STREAM_ARMS = ('RB_G30', 'RB_NULL', 'PTB_G30', 'PTB_NULL')
def fmd5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


clean = lambda d: {a: b for a, b in d.items() if a != 'bs'}
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)

# 由 setup() 填（import 时不读盘）
np = None; D = None; PS = None; S40 = None; S37 = None; MEAS = None; K41 = None; S37_ORIG = None
SPLIT_FILE = None; REAL_SHARDS = None          # set by read_s11 (--split_file / --real_shards); None = the original locations


def split_file():
    return Path(SPLIT_FILE) if SPLIT_FILE else _gtpaths.split_file()


def threads_record():
    rec = {k: os.environ.get(k) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'CUDA_VISIBLE_DEVICES', 'RT_CPU')}
    try:
        from threadpoolctl import threadpool_info
        rec['threadpool'] = [dict(api=x.get('user_api'), lib=x.get('internal_api'), n=x.get('num_threads')) for x in threadpool_info()]
    except Exception as e:
        rec['threadpool'] = f'threadpoolctl unavailable: {type(e).__name__}'
    rec['torch_imported'] = 'torch' in sys.modules
    from gtlib import paths as _gtp; rec['roots'] = _gtp.used()                             # roots / file names given on the command line
    return rec


# ------------------------------------------------------------------ 载入照抄模块与垫片
def setup():
    global np, D, PS, S40, S37, MEAS, K41, S37_ORIG
    if D is not None: return
    import numpy as _np; np = _np
    from gtlib.gen import r45_dims as _D                                                                  # 只读 import；带入 r40_sem、r37_sem、p3sem
    from gtlib.metrics import r41_common as _K41                                                              # 只读 import（纯载入层）
    D = _D; PS = D.PS; S40 = D.S40; S37 = D.S37; S37_ORIG = S37; K41 = _K41                # S40 改动见文件头
    MEAS = tuple(D.MEAS); assert len(MEAS) == 18 and MEAS[:8] == tuple(PS.MEAS)
    if SPLIT_FILE: _gtpaths.set_split_file(SPLIT_FILE)                                     # r40_sem.person_spans reads gtlib.paths.split_file() (defaults unchanged)
    if REAL_SHARDS: S40.TEST_SHARDS = Path(REAL_SHARDS)
    install_shim()


def install_shim():
    """照抄模块的全局名 S37 换成 gauhead.s37_shim（compute() 正文不动）"""
    global S37
    from gauhead import s37_shim
    assert s37_shim.R37 is S37_ORIG, 's37_shim 载入的 r37_sem 与照抄模块用的不是同一个模块对象'
    S37 = s37_shim


# ------------------------------------------------------------------ compute(): copied text
def compute(P, arms, pairs, afile, per_arms=()):
    """r45_dims.cmd_read L61-86 on the persons P.  Returns (out, BS, PP): readings, replicate vectors, per-person rows / X for the per-person readout."""
    t0 = time.time(); recid = {}; SP = []; XR = []; PER = []; XGs = {a: [] for a in arms}; PP = {}; files = {}
    for p in P:
        sp = S40.person_spans(p, 'test', recid); rows = S37.Rows(sp); xr = D.both([x['rot'] for x in sp], rows.rows_list); XR.append(xr); xg = {}
        for a in arms:
            f = afile(p, a); z = np.load(f); rot = z['rot']; off = z['off']; T = [s['n'] for s in sp]; assert list(np.diff(off)) == T, (p, a)
            xg[a] = np.stack([D.both([rot[d, off[i]:off[i + 1]] for i in range(len(T))], rows.rows_list) for d in range(rot.shape[0])])
            XGs[a].append(xg[a]); files[f'{p}/{a}'] = str(f)
        PP[p] = dict(rows=rows, Xr=xr, XG={a: xg[a] for a in per_arms})
        SP += sp; PER += [P.index(p)] * int(rows.R); log('sem', p, 'rows', int(rows.R), round(time.time() - t0, 1))
    rows = S37.Rows(SP); Xr = np.concatenate(XR); XG = {a: np.concatenate(v, axis=1) for a, v in XGs.items()}; per = np.asarray(PER); assert rows.R == len(per) == len(Xr)
    e, k = rows.masks('NEG'); boot = PS.Boot(per)
    out = dict(measures=list(MEAS), arms=list(arms), pairs=[f'{a}-{b}' for a, b in pairs], n_rows=int(rows.R), n_events=int(e.sum()), n_persons=len(P),
               paths={a: int(XG[a].shape[0]) for a in arms}, readings={}); BS = {}
    for j, m in enumerate(MEAS):
        xr = Xr[:, j]; res, idx = PS.residuals(xr, e, k, rows.strata); dr = PS.delta(xr, e, k, rows.strata, per, boot)
        ctrl_mean = float(xr[np.asarray(k, bool) & ~np.asarray(e, bool)].mean()); ev_mean = float(xr[idx].mean())
        rec = dict(real=clean(dr), real_sd_res=float(res.std()), real_d=float(res.mean() / max(res.std(), 1e-12)), real_event_mean=ev_mean, real_control_mean=ctrl_mean)
        BS[f'REAL__{m}__delta'] = dr['bs']
        for a in arms:
            xg = XG[a][..., j]; dg = PS.delta(xg, e, k, rows.strata, per, boot); r = PS.rho(xg, xr, e, k, rows.strata, per, boot)
            rec[a] = dict(delta=clean(dg), rho=clean(r), event_mean=float(xg.mean(0)[idx].mean())); BS[f'{a}__{m}__delta'] = dg['bs']; BS[f'{a}__{m}__rho'] = r['bs']
        for a_, b_ in pairs:
            dd = PS.delta_diff(XG[a_][..., j], XG[b_][..., j], e, k, rows.strata, per, boot); rec[f'{a_}-{b_}'] = clean(dd); BS[f'{a_}-{b_}__{m}__ddiff'] = dd['bs']
        out['readings'][m] = rec
    ps = sorted((out['readings'][m]['real']['p'], m) for m in MEAS); n = len(ps); holm = {}; worst = 0.0
    for i, (p_, m) in enumerate(ps):
        worst = max(worst, min(1.0, p_ * (n - i))); holm[m] = worst
    out['holm_p_real'] = holm; out['files'] = files; out['secs_compute'] = round(time.time() - t0, 1)
    return out, BS, PP
# ------------------------------------------------------------------ end of the copied text


# ------------------------------------------------------------------ 人物、名单
def persons():
    """== r45_dims.persons() == r41_common.persons()：SPLIT_R40.json 的 22 人，排序"""
    return sorted(json.load(open(split_file()))['persons'])


def groups():
    return {p: int(v['group']) for p, v in json.load(open(split_file()))['persons'].items()}   # persons[p] 是 dict，组号在 'group'


# ------------------------------------------------------------------ 方法流载入（照抄，见文件头）
def methods_check():
    """方法名单与各方法表一致：r42 硬方法全为 P 档、次要方法全为 V 档 S1 级，r41 硬方法都在 r41 名单里，名单个数 14 + 4（不一致即停）"""
    M42 = json.load(open(C42 / 'out/METHODS_R42.json'))
    ok = dict(r42_P=all(M42[m]['tier'] == 'P' for m in HARD_R42), r42_V_S1=all(M42[m]['tier'] == 'V' and M42[m].get('level') == 'S1' for m in SECONDARY),
              r41=all(m in R41_ALL for m in HARD_R41), n=bool(len(HARD) == 14 and len(set(HARD)) == 14 and len(SECONDARY) == 4))
    return dict(checks=ok, PASS=bool(all(ok.values())))


def r41_rot(p, m):
    """r41_common.py:63-75 base_arm(p, m, canon=True)；缓存可用就读缓存，否则只在内存里规范化（不写缓存）。-> (rot, piece_n, src, canon_file, how)"""
    f = DH41 / 'base' / p / f'{m}.npz'; z = np.load(f); R = z['rot_raw'].astype(np.float64); pn = z['piece_n']; o = np.r_[0, np.cumsum(pn)]
    assert o[-1] == R.shape[1] and np.isfinite(R).all(), (p, m)
    cf = DH41 / 'canon' / p / f'{m}.npz'
    if cf.exists() and str(np.load(cf)['src_md5']) == fmd5(f): R = np.load(cf)['rot']; how = 'canon cache'
    else:
        out = np.zeros_like(R)
        for s in range(len(R)):
            for i in range(len(pn)): out[s, o[i]:o[i + 1]] = K41.canon_rotvec_deg(R[s, o[i]:o[i + 1]])
        R = out; how = 'canonicalised in memory (cache absent or stale; not written)'
    return R, np.asarray(pn), f, cf, how


def r42_rot(p, m):
    """r42_pose.py:27-33 p_arm（逐字）。-> (out, seeds, src) or None"""
    f = DH42 / 'base' / p / f'{m}.npz'
    if not f.exists(): return None
    z = np.load(f); R = z['rot_raw'].astype(np.float64); pn = z['piece_n']; o = np.r_[0, np.cumsum(pn)]; out = np.zeros_like(R)
    for s in range(len(R)):
        for i in range(len(pn)): out[s, o[i]:o[i + 1]] = K41.canon_rotvec_deg(R[s, o[i]:o[i + 1]])
    return out, np.asarray(z['seeds'], int), str(f)


def method_present(p, m):
    if m in R41_ALL: return (DH41 / 'base' / p / f'{m}.npz').exists() and m not in K41.genfail().get(p, [])
    return (DH42 / 'base' / p / f'{m}.npz').exists()


def r66_stream(p, a):
    return D66 / 'gen' / 'A' / p / f'{a}.npz'


def make_afile(tmp_dir):
    tmp_dir = Path(tmp_dir)
    def afile(p, a):
        return r66_stream(p, a) if a in R66_STREAM_ARMS else tmp_dir / p / f'{a}.npz'
    return afile


def seed_slice(z, seed):
    """r66 流的路径排列：rot[k]，k = 种子序号 × nd + 路径号（r40_gen.save 存 seeds、nd）"""
    seeds = [int(s) for s in z['seeds']]; nd = int(z['nd']); i = seeds.index(int(seed)); assert z['rot'].shape[0] == len(seeds) * nd
    return z['rot'][i * nd:(i + 1) * nd], i, nd, seeds


# ------------------------------------------------------------------ V 档 S1（照抄，见文件头）
def run_slices(pv, te, lv):
    """r42_pose.py:89-92（逐字）"""
    runs = pv['runs'] if lv == 'S1' else [r for r in pv['runs'] if r['k'] == 1]
    return [(r['i'], r['start'], r['start'] + (200 if lv == 'S3' else r['n'])) for r in runs]


def run_spans(p, pv, te, lv, recid):
    """r42_sem.py:58-65（逐字）"""
    out = []
    for i, a, b in run_slices(pv, te, lv):
        s = te[i]; r = S40.span_rec(s, recid.setdefault(s['video'], len(recid)))
        r.update(a=int(s['a']) + a, n=b - a, pa=np.asarray(s['frames']['pa'])[a:b], rot=K41.canon_rotvec_deg(np.asarray(s['frames']['pose'][a:b, :3], np.float64)).astype(np.float32))
        out.append(r)
    return out


def v_s1(P, ms, ours):
    """r42_sem.cmd_v（:68-96）只取 lv = 'S1'；ours = {臂名: 流文件函数 f(p)}（本文一侧，r42 里是 r40 的 FTSF / FTSFNULL / PT）。
    -> (rd, bs, meta)；rd / bs 为 r40_sem.readout 的输出（NEG|yd、NEG|shake；按人聚类重抽 PS.Boot(per)，种子 0，B 2000）。"""
    lv = 'S1'; inv = json.load(open(C42 / 'out/INV_R42.json')); MJ = json.load(open(C42 / 'out/METHODS_R42.json'))
    assert all(MJ[m].get('level', 'S1') == lv for m in ms) and all((DH42 / 'vbase' / p / f'{m}.npz').exists() for m in ms for p in P)
    recid = {}; SP, XR, PER = [], [], []; XGs = {a: [] for a in tuple(ours) + tuple(ms)}; files = {}
    for p in P:
        d, tr, te = K41.b4(p); pv = inv['persons'][p]; sp = run_spans(p, pv, te, lv, recid); rows = S37.Rows(sp)
        Xr = PS.stats_sem([x['rot'] for x in sp], rows.rows_list, S40.H); sl = run_slices(pv, te, lv); o = np.r_[0, np.cumsum([int(s['n']) for s in te])]
        off = np.r_[0, np.cumsum([x['n'] for x in sp])]
        for a, ff in ours.items():
            f = ff(p); z = np.load(f); assert np.array_equal(np.asarray(z['off'], np.int64), o.astype(np.int64)), (p, a, 'off'); rot = z['rot'].astype(np.float64)
            rr = np.stack([np.concatenate([K41.canon_rotvec_deg(rot[dd, o[i] + x:o[i] + y]) for i, x, y in sl]) for dd in range(len(rot))])
            XGs[a].append(S40.arm_X(rr, off, sp, rows)); files[f'{p}/{a}'] = str(f)
        for m in ms:
            f = DH42 / 'vbase' / p / f'{m}.npz'; z = np.load(f); rr = np.concatenate([K41.canon_rotvec_deg(x.astype(np.float64)) for x in z['rot_runs']])
            XGs[m].append(S40.arm_X(np.repeat(rr[None], 3, 0), off, sp, rows)); files[f'{p}/{m}'] = str(f)
        SP += sp; XR.append(Xr); PER += [P.index(p)] * int(rows.R); log('v_s1', p, int(rows.R))
    rows = S37.Rows(SP); Xr = np.concatenate(XR); XG = {a: np.concatenate(v, axis=1) for a, v in XGs.items()}
    rd, bs = S40.readout(rows, Xr, XG, (), np.asarray(PER)); nu = rd['NEG|yd'].get('n_used', 0)
    return rd, bs, dict(level=lv, methods=list(ms), ours=list(ours), n_rows=int(rows.R), n_recordings=len(recid), n_used_NEG_yd=int(nu), too_few=bool(nu < 10), files=files)


# ------------------------------------------------------------------ prepare：临时 npz 与流清单
def cmd_prepare(A):
    setup(); P = persons(); G = groups(); tmp = Path(A.tmp_dir)
    if Path(A.samples_out).exists(): raise SystemExit(f'{A.samples_out} exists (a samples list is written once)')
    files = []; manifest = {}
    for p in P:
        (tmp / p).mkdir(parents=True, exist_ok=True); T = [int(s['n']) for s in K41.b4(p)[2]]
        for m in HARD:
            if not method_present(p, m): manifest[f'{p}/{m}'] = 'absent (GEN-FAIL)'; continue
            if m in R41_ALL:
                R, pn, src, cf, how = r41_rot(p, m); extra = [str(src)] + ([str(cf)] if how == 'canon cache' else [])
            else:
                R, seeds, src = r42_rot(p, m); pn = np.load(src)['piece_n']; how = 'p_arm per-piece canonicalisation'; extra = [src]
            assert [int(x) for x in pn] == T, (p, m, 'piece_n differs from the test pieces')
            out = tmp / p / f'{m}.npz'
            if out.exists(): raise SystemExit(f'{out} exists')
            np.savez(out, rot=np.asarray(R, np.float64), off=np.r_[0, np.cumsum(pn)].astype(np.int64), src=np.array(str(src)), src_md5=np.array(fmd5(src)), how=np.array(how))
            files += extra + [str(out)]; manifest[f'{p}/{m}'] = how
        for a, seeds in (('RB_G30', (3, 4, 5)), ('RB_NULL', ()), ('PTB_G30', (3,)), ('PTB_NULL', (3,))):
            f = r66_stream(p, a); z = np.load(f); files.append(str(f))
            for s in seeds:
                if a.startswith('PTB') and G[p] == 0: continue                              # 中途检查只用组 1–3 的 21 人
                rot, i, nd, ss = seed_slice(z, s); out = tmp / p / f'{a}_s{s}.npz'
                if out.exists(): raise SystemExit(f'{out} exists')
                np.savez(out, rot=rot, off=np.asarray(z['off']), seed=np.array(s), seed_index=np.array(i), nd=np.array(nd), src=np.array(str(f)), src_md5=np.array(fmd5(f)))
                files.append(str(out)); manifest[f'{p}/{a}_s{s}'] = f'rot[{i * nd}:{(i + 1) * nd}] of {f.name} (seeds {ss}, nd {nd})'
            if a in ('RB_G30', 'RB_NULL'): files.append(str(f.with_suffix('.json')))
        files.append(str(D40 / 'b4' / f'{p}.pkl'))
        for m in SECONDARY: files.append(str(DH42 / 'vbase' / p / f'{m}.npz'))
        log('prepare', p)
    files += [str(split_file()), str(C42 / 'out/INV_R42.json'), str(C42 / 'out/METHODS_R42.json'), str(C45 / 'out/X4_DIMS_PUB.json'),
              str(C66 / 'out/R66_SEM.json'), str(D66 / 'sem/BOOT_SEM_R66.npz'), str(C66 / 'out/SAMPLES_R66.md5'), str(C42 / 'out/SEM_R42V_A.json'),
              str(DH42 / 'sem/BOOT_SEM_R42V_A.npz'), str(C45 / 'out/X6_TRANST1.json'), str(J / 'sg/p3d/diag/out/ref_fit.npz')] + list(A.extra or [])
    seen = set(); lines = []
    for x in files:
        if x in seen: continue
        seen.add(x); lines.append(f'{fmd5(x)}  {x}\n')
    Path(A.samples_out).parent.mkdir(parents=True, exist_ok=True); open(A.samples_out, 'w').write(''.join(lines))
    json.dump(dict(kind='R80_S8_THR_PREPARE', code=fmd5(__file__), tmp_dir=str(tmp), n_files=len(lines), manifest=manifest, threads=threads_record(),
                   t=time.strftime('%F %T')), open(Path(A.samples_out).with_suffix('.prepare.json'), 'w'), indent=1)
    log('samples', len(lines), fmd5(A.samples_out)); return 0


# ------------------------------------------------------------------ port：G-SEMPORT-M
def same_dict(a, b, keys=None):
    """逐键相等（float 按值，即逐位；list 逐项）；返回 (全等, 不等的键)"""
    keys = sorted(set(a) | set(b)) if keys is None else keys; bad = []
    for k in keys:
        x, y = a.get(k), b.get(k)
        if isinstance(x, (list, tuple)) or isinstance(y, (list, tuple)):
            if x is None or y is None or len(x) != len(y) or any(float(u) != float(v) for u, v in zip(x, y)): bad.append(k)
        elif isinstance(x, float) or isinstance(y, float):
            if x is None or y is None or float(x) != float(y): bad.append(k)
        elif x != y: bad.append(k)
    return (not bad), bad


def bitwise(a, b):
    a = np.ascontiguousarray(np.asarray(a, np.float64)); b = np.ascontiguousarray(np.asarray(b, np.float64)); return bool(a.shape == b.shape and a.tobytes() == b.tobytes())


def port_a(A):
    P = persons(); X4 = json.load(open(C45 / 'out/X4_DIMS_PUB.json')); assert all(m in X4['methods'] for m in HARD22)
    out, BS, _ = compute(P, HARD22, (), make_afile(A.tmp_dir)); res = {}; npass = ntot = 0
    for m in MEAS:
        for a in HARD22:
            ok, bad = same_dict(out['readings'][m][a]['delta'], X4['readings'][m][a]['delta']); okr, badr = same_dict(out['readings'][m][a]['rho'], X4['readings'][m][a]['rho'])
            res[f'{m}/{a}'] = dict(delta_equal=ok, delta_bad=bad, rho_equal=okr, rho_bad=badr)
            if m in ('yd', 'shake', 'vy'): ntot += 1; npass += int(ok)
    realok = {m: same_dict(out['readings'][m]['real'], X4['readings'][m]['real'])[0] for m in MEAS}
    crit = bool(ntot == 3 * len(HARD22) and npass == ntot)
    return dict(part='a', rule='副本在 13 个方法（22 人）上的 Δ（yd、shake、vy）与 X4_DIMS_PUB.json readings[量][方法][delta] 的 est / ci / se / n_ev / n_used / n_vid / p 逐位相同',
                n_compared=ntot, n_equal=npass, all18_delta_equal=sum(v['delta_equal'] for v in res.values()), all18_rho_equal=sum(v['rho_equal'] for v in res.values()),
                n_all18=len(res), real_equal=realok, n_rows=out['n_rows'], n_events=out['n_events'], x4_n_events=X4['n_events'],
                not_equal={k: v for k, v in res.items() if not (v['delta_equal'] and v['rho_equal'])}, ref=str(C45 / 'out/X4_DIMS_PUB.json'),
                ref_md5=fmd5(C45 / 'out/X4_DIMS_PUB.json'), secs=out['secs_compute'], PASS=crit)


def port_b(A):
    P = persons(); R66 = json.load(open(C66 / 'out/R66_SEM.json')); ref = np.load(D66 / 'sem/BOOT_SEM_R66.npz')
    assert list(R66['meta']['A']['persons']) == P and not R66['persons_dropped']
    s66 = {}
    for line in open(C66 / 'out/SAMPLES_R66.md5', encoding='utf-8'):
        if line.strip(): h, f = line.split(None, 1); f = f.strip(); s66[f if f.startswith('/') else str(J / f)] = h
    streams_ok = all(s66.get(str(r66_stream(p, a))) == fmd5(r66_stream(p, a)) for p in P for a in ('RB_G30', 'RB_NULL'))
    out, BS, _ = compute(P, ('RB_G30', 'RB_NULL'), (('RB_G30', 'RB_NULL'),), make_afile(A.tmp_dir)); res = {}
    for m in MEAS:
        r = dict(rho_vec=bitwise(BS[f'RB_G30__{m}__rho'], ref[f'A__RB_G30__{m}__rho']), delta_vec=bitwise(BS[f'RB_G30__{m}__delta'], ref[f'A__RB_G30__{m}__delta']),
                 null_delta_vec=bitwise(BS[f'RB_NULL__{m}__delta'], ref[f'A__RB_NULL__{m}__delta']), real_vec=bitwise(BS[f'REAL__{m}__delta'], ref[f'A__REAL__{m}__delta']),
                 T_vec=bitwise(BS[f'RB_G30-RB_NULL__{m}__ddiff'], ref[f'A__RB_G30-RB_NULL__{m}__ddiff']))
        if m in ('yd', 'shake', 'vy'):
            s = PS.summ(BS[f'RB_G30__{m}__rho']); mine = dict(est=s['est'], ci95=s['ci'], se=s['se'], p=PS.p_two_sided(BS[f'RB_G30__{m}__rho']))
            r['rho_json'] = same_dict(mine, R66['results']['A']['arms'][m]['RB_G30']['rho'])[0]
        res[m] = r
    crit = bool(all(res[m]['rho_vec'] and res[m]['rho_json'] for m in ('yd', 'shake', 'vy')))
    return dict(part='b', rule='副本在 RB_G30（22 人）上的 ρ（yd、shake、vy）：复本向量与 BOOT_SEM_R66.npz A__RB_G30__<量>__rho 逐位相同，摘要（est / ci95 / se / p）与 R66_SEM.json results.A.arms 逐位相同',
                streams_md5_as_registered_in_SAMPLES_R66=bool(streams_ok), checks=res, n_rows=out['n_rows'], n_events=out['n_events'], ref_json=str(C66 / 'out/R66_SEM.json'),
                ref_json_md5=fmd5(C66 / 'out/R66_SEM.json'), ref_boot=str(D66 / 'sem/BOOT_SEM_R66.npz'), ref_boot_md5=fmd5(D66 / 'sem/BOOT_SEM_R66.npz'),
                all18_rho_vec_equal=sum(v['rho_vec'] for v in res.values()), secs=out['secs_compute'], PASS=bool(crit and streams_ok))


def port_c(A):
    P = persons(); ref = json.load(open(C42 / 'out/SEM_R42V_A.json')); rb = np.load(DH42 / 'sem/BOOT_SEM_R42V_A.npz')
    rd, bs, meta = v_s1(P, SECONDARY, {}); res = {}
    for key in ('NEG|yd', 'NEG|shake'):
        for m in SECONDARY:
            r = dict(rho_json=same_dict(rd[key][m]['rho'], ref['readings']['S1'][key][m]['rho'])[0], delta_json=same_dict(rd[key][m]['delta'], ref['readings']['S1'][key][m]['delta'])[0],
                     rho_vec=bitwise(bs[f'{m}__{key}__rho'], rb[f'S1__POOLED__{m}__{key}__rho']) if f'S1__POOLED__{m}__{key}__rho' in rb.files else None)
            res[f'{key}/{m}'] = r
        res[f'{key}/real'] = dict(real_json=same_dict(rd[key]['real'], ref['readings']['S1'][key]['real'])[0])
    crit = bool(all(v['rho_json'] for k, v in res.items() if 'rho_json' in v))
    return dict(part='c', rule='V 档 S1 副本在 4 个次要方法上的 ρ（NEG|yd、NEG|shake）与 SEM_R42V_A.json readings.S1 逐位相同（复本向量另与 BOOT_SEM_R42V_A.npz 比较，只报告）',
                checks=res, meta={k: v for k, v in meta.items() if k != 'files'}, ref=str(C42 / 'out/SEM_R42V_A.json'), ref_md5=fmd5(C42 / 'out/SEM_R42V_A.json'),
                ref_boot_md5=fmd5(DH42 / 'sem/BOOT_SEM_R42V_A.npz'), PASS=crit)


def cmd_port(A):
    setup(); t0 = time.time(); out = Path(A.out_dir) / f'G-SEMPORT-M_{A.part}.json'
    if out.exists(): raise SystemExit(f'{out} exists')
    rec = {'a': port_a, 'b': port_b, 'c': port_c}[A.part](A)
    rec.update(gate='G-SEMPORT-M', plan='r80.S8.PLAN 90723d58 sec. 8.2', process='readout (no R80_NOQ)', code=fmd5(__file__), shim=fmd5(S8 / 'gauhead/s37_shim.py'),
               semcols=fmd5(S8 / 'gauhead/semcols.py'), threads=threads_record(), S37_is_shim=bool(getattr(S37, '__name__', '') == 'gauhead.s37_shim'),
               secs_total=round(time.time() - t0, 1), t=time.strftime('%F %T'))
    rec['PASS'] = bool(rec['PASS'] and rec['S37_is_shim'])
    out.parent.mkdir(parents=True, exist_ok=True); json.dump(rec, open(out, 'w'), indent=1, ensure_ascii=False, default=float)
    log('G-SEMPORT-M', A.part, 'PASS' if rec['PASS'] else 'FAIL', 'secs', rec['secs_total']); return 0 if rec['PASS'] else 3


def main():
    ap = argparse.ArgumentParser(description='r80 第 8 步读数副本（r66_sem.compute 副本 + 方法流载入 + V 档 S1）与移植门 G-SEMPORT-M')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('prepare', help='写临时 npz（方法流、r66 流的种子切片）与流清单')
    p.add_argument('--tmp_dir', default=str(R8 / 'read_tmp/thr'), help='临时 npz 目录（<P>/<臂>.npz）')
    p.add_argument('--samples_out', default=str(C80 / 'out/S8_THR_SAMPLES.md5'), help='输入清单（每行 "md5  路径"；已存在则拒绝）')
    p.add_argument('--extra', nargs='*', default=[], help='另外要列进流清单的输入文件（如旧训练 json）')
    q = sub.add_parser('port', help='移植门 G-SEMPORT-M 的一项')
    q.add_argument('--part', required=True, choices=['a', 'b', 'c'], help='a = r45 X4 的 Δ；b = r66 RB_G30 的 ρ；c = r42 V 档 A 批的 ρ')
    q.add_argument('--tmp_dir', default=str(R8 / 'read_tmp/thr'), help='prepare 写的临时 npz 目录')
    q.add_argument('--out_dir', default=str(C80 / 'gates'), help='门结果目录（G-SEMPORT-M_<part>.json，已存在则拒绝）')
    A = ap.parse_args()
    if A.cmd == 'prepare': return cmd_prepare(A)
    return cmd_port(A)


if __name__ == '__main__':
    sys.exit(main())
