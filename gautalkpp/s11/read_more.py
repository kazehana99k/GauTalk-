#!/usr/bin/env python3
"""第 11 步的补充读数。处理器、读数进程。

统计语句一律 import 已登记脚本，不重写；本文件只做入口、臂与人的映射、输出：
  style      8.4 第 1 条 MRR（幅度 / 幅度以外 / 全部）与风格距离、设计的幅度风格并列：r66_recipefix/scripts/read/r66_style.py 的 check_inputs / load_feat /
             build / analyse（r75 读数的调用写法）。
  met        8.4 第 4 条 FD / FGD / FGD-c / P-FID / 速度加速度 W1：r66_met.py 主口径 LP_CANON 的 collect('C') / weights3 / lin_table（三种子；
             --one_seed = cmd_met1 的单种子写法）。
  ldprep 实现层输入出界（逐人逐轴）的输入：把一个臂全部人的流合成一份 token npz（tok_fine / dur / bk / cls / ix、逐 token 人名 tok_person），
             att 有两份：tok_att = 送进实现层的值（--kind feat）或检索实际收到的查询（--kind query；只换检索的臂按流 json 记的换算式现算），供
             实现层出界读数的 --group_key tok_person 用。
  trainsteps：逐人微调早停步数的分布（训练 json 的 best_step / steps），“固定步数 vs 早停”只在存了固定步数检查点时可读，否则写明读不了。
  classpause：生成 token 的类别占比对真人（逐人，真人类别 = 该臂所用类别表下测试片段的 k4）；停顿指标（静止帧占比、静止段时长分布）用
             r10/measure/scripts/rm_lib.py 的 frame_feats（still < thresholds_fit.json still_speed、runs）作用于新 / 旧 / 真人的转动。
  cmp20      8.4 第 4 条描述项“对 20 个 P 档方法的判定计数”：用 s11lib/r66cmp_copy.py（r66_cmp 总体语句的逐字副本）的
             cell()（两级区间 Bonferroni 9 / 11、只按人 BCa、FD / FGD / FGD-c 三项判“更接近 / 更远 / 未检出”），方法一侧 = r64 C2 登记的
             逐人复本（BOOT_R64C2_P_TEST.npz，LP_CANON = lp__），我们一侧 = 本程序 met --boot_out 存的逐人复本。配对成立的条件：met 读了全部 22 人、
             人序 = r66_common.P22、每人一个 default_rng(40018)（r40_pose.one 每个复本抽一次权重，与臂无关）；否则拒绝。只描述。
  samples    style / met / cmp20 的流清单：各臂各人的流与其 json / .bound.npz（cmp20：met 的输出与复本文件），写成 md5sum 文本；先登记后读数。
  attr87     8.7 三轴形态量的描述读数：从 read_s11.py armsel 的输出（实验臂 = 新模型、对照臂 = 旧设计）取 r75 主读数（17 类俯仰角速度逐类相关）、五类量级、
             普通词水平，新 / 旧 / 真人三列并列（primary / five_classes_vp / control_word_levels 三项）。
：style / met / cmp20 按验收读数的规矩——
  流配置核对：--expect_cfg 臂=键=值,...（同 read_s11.py 的写法：seeds / nd / bounds / units / gamma_s / gamma_a / production / semnull）逐人逐流核，不符即停；
  判定字段：style 的 8.4 第 1 条（MRR 新 − RB 的 95% 下界 ≥ −0.12，幅度 / 幅度以外两组；风格距离新 − RB 的 95% 上界 ≤ +0.20，同两组；整体风格只描述），
    met 的 8.4 第 4 条（FD / FGD / FGD-c 新 − RB 的 95% 下界 > 0 → 照实报告）；两条都不自动停。
：试跑流（s11.smoke 为真）只给带 --smoke 的读数与清单；非试跑时 --new 臂必须给 --expect_cfg；
  退出码 3 = 读数之前退出、没写结果。samples 自动列入流记录的检查点训练 json。
输出：--out json（已存在则拒绝）。"""
import sys, os, json, time, argparse, hashlib, pickle, functools
from pathlib import Path
HERE = Path(__file__).resolve().parent; S8 = HERE.parent / 's8'
for _p in (str(S8), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
from s11lib import common11 as C11                                                         # noqa: E402
from gtlib import paths as _gtpaths                                                        # noqa: E402

fmd5 = C11.fmd5
SELF_MD5 = fmd5(__file__)                                                                   # 进程启动时算
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
J = C11.J
FIVE = ('INCL', 'INTENS', 'EMO', 'ADDR', 'TEMP')
MRR_LOW, DIST_HIGH = -0.12, 0.20                                                            # （r66_style.DELTA_NI = 0.12 同值）
STYLE_JUDGED = ('AMP', 'NONAMP')                                                            # 8.4 第 1 条：幅度与幅度以外；ALL 只描述
MET_FLAG_KEYS = ('FD_kin', 'FGD', 'FGD_c')                                                  # 8.4 第 4 条


def stream_files(tpl, arms, P):
    out = []
    for a in arms:
        for p in P:
            f = Path(tpl[a].format(P=p))
            if not f.exists(): continue
            out.append(f)
            for x in (f.with_suffix('.json'), f.with_suffix('.bound.npz')):
                if x.exists(): out.append(x)
    return out


def require_streams(A, tpl, arms, P):
    """--persons 里的人在任一所读臂上缺流 → 非 --smoke 时读数之前退出 3（不写结果）；冒烟时记下来"""
    miss = [f'{p}/{a}' for a in arms for p in P if not Path(tpl[a].format(P=p)).exists()]
    if miss and not A.smoke:
        log('missing streams, nothing read or written:', miss[:8]); raise SystemExit(3)
    return miss


def check_stream_cfgs(A, tpl, arms, P):
    """--expect_cfg 臂=键=值,...：用 read_s11.stream_cfg / parse_expect 逐人逐流核，不符即停；返回读到的配置"""
    import numpy as np
    sys.path.insert(0, str(HERE)); import read_s11 as R11                                     # noqa: E402（import 时不读盘）
    want = {}
    for s_ in A.expect_cfg or []:
        a, spec = s_.split('=', 1); want[a] = R11.parse_expect(spec)
    if not A.smoke and getattr(A, 'new', '') and A.new not in want:
        log('a readout without --smoke needs --expect_cfg for the --new arm', A.new); raise SystemExit(3)
    miss = [a for a in want if a not in arms]
    if miss: raise SystemExit(f'--expect_cfg names arms that are not read: {miss}')
    rec = {}; bad = []; smk = []
    for a in arms:
        for p in P:
            f = Path(tpl[a].format(P=p))
            if not f.exists(): continue
            c = R11.stream_cfg(f, np); rec.setdefault(a, {})[p] = (None if c is None else {k: c[k] for k in ('kind', 'bounds', 'units', 'gamma_s', 'gamma_a', 'production', 'semnull', 'seeds', 'nd', 'ckpt', 'md5', 'smoke')})
            if c is not None and c.get('smoke') and not A.smoke: smk.append(f'{a}/{p}')
            if a not in want: continue
            if c is None: bad.append((a, p, 'no stream json')); continue
            for k, v in want[a].items():
                if c.get(k) != v: bad.append((a, p, k, c.get(k), v))
    if smk: log('smoke streams in a readout without --smoke, nothing read or written:', smk[:6]); raise SystemExit(3)
    if bad: log('stream configuration does not match the readout, nothing written:', bad[:8]); raise SystemExit(3)
    return dict(expect={a: v for a, v in want.items()}, streams=rec, unchecked_arms=[a for a in arms if a not in want])


def arms_of(A):
    d = {}
    for s in A.arm:
        k, v = s.split('=', 1); d[k] = v
    return d


def persons(spec):
    sp = json.load(open(_gtpaths.split_file()))['persons']
    if spec == '22': return sorted(sp)
    if spec == '21': return sorted(p for p, v in sp.items() if v['group'] in (1, 2, 3))
    return [p for p in spec.split(',') if p]


def dump(A, R, t0, extra_code=()):
    R.setdefault('SMOKE', bool(getattr(A, 'smoke', False)))
    R.update(code=dict(read_more=SELF_MD5, **{os.path.basename(f): fmd5(f) for f in extra_code}), argv=sys.argv, secs=round(time.time() - t0, 1), t=time.strftime('%F %T'),
             threads=os.environ.get('OMP_NUM_THREADS'))
    json.dump(R, open(A.out, 'w'), indent=1, ensure_ascii=False, default=lambda o: o.tolist() if hasattr(o, 'tolist') else (float(o) if hasattr(o, '__float__') else str(o)))
    log('wrote', A.out, fmd5(A.out), R['secs'])


def r66_env():
    """r66_style / r66_met 在 import 时核启动环境（r66_common.check_env：R66_ENV=1、CUDA_VISIBLE_DEVICES=-1、RT_CPU=1、python -I）。gtlib.runtime（RT_CPU=1）
    已把 CUDA_VISIBLE_DEVICES 设成 99（torch 已看不到显卡）；这里把这两个变量设回，只为过这道启动检查，
    设备仍是处理器（下面断言）。"""
    import torch
    assert not torch.cuda.is_available() and os.environ.get('RT_CPU') == '1'
    os.environ['R66_ENV'] = '1'; os.environ['CUDA_VISIBLE_DEVICES'] = '-1'
    return dict(R66_ENV='1', CUDA_VISIBLE_DEVICES='-1 (gtlib.runtime had set 99; torch cuda unavailable)')


def cmd_style(A):
    """r66_style 原样调用；arms / pairs / persons 来自参数；缺流的人按 skip 跳过（r66_style.build 的参数）。
：流配置核对、8.4 第 1 条判定字段（--new / --rb 两臂之差）。"""
    tpl = arms_of(A); arms = tuple(A.arms.split(',')); P = persons(A.persons); miss = require_streams(A, tpl, arms, P); cfg = check_stream_cfgs(A, tpl, arms, P)
    envrec = r66_env(); from gtlib.metrics import r66_style as Y                            # noqa: E402
    t0 = time.time(); FEAT = Y.load_feat(); tune = json.load(open(Y.L.OUT / 'TUNE_R50.json'))
    af = lambda p, a: Path(tpl[a].format(P=p))
    skip = {(p, a) for p in list(Y.K.P22) + list(Y.PB) if p not in P for a in arms} | {(p, a) for p in P for a in arms if not af(p, a).exists()}
    bd = Y.build(FEAT, tune, arms, arms, fmap=af, skip=skip); pairs = tuple(tuple(x.split('-')) for x in A.pairs.split(',') if x)
    R_, pc, raw, iters = Y.analyse(bd, tune, arms=arms, pairs=pairs, dist_arms=arms)
    R = dict(kind='R80_S11_STYLE', env=envrec, descriptive=True, r66_style=fmd5(Y.__file__), port=pc, persons=P, arms=list(arms), arm_files=tpl, pairs=[list(x) for x in pairs],
             mrr_A={g: R_['mrr']['A'][g] for g in Y.G3}, dist_A={g: R_['dist']['A'][g] for g in Y.G3}, rank=R_['rank'], iters=iters, n_skipped=len(skip),
             skipped=dict(not_requested_persons=sorted({p for p, a in skip if p not in P}), missing_streams=miss, note='非 --smoke 时 missing_streams 必为空（缺流即在读数之前退出）'),
             note='8.4 第 1 条：MRR（幅度、幅度以外）新 − RB 下界 ≥ −0.12；风格距离新 − RB 上界 ≤ +0.20（不过不自动停）；增补 1 第 2.1 条幅度风格并列')
    if A.new and A.rb:
        pr = f'{A.new}-{A.rb}'
        if pr not in {f'{a}-{b}' for a, b in pairs}: raise SystemExit(f'--pairs must contain {pr} for the 8.4 sec. 1 decision')
        mr = {g: dict(est=R_['mrr']['A'][g]['pairs'][pr]['est'], ci95=R_['mrr']['A'][g]['pairs'][pr]['ci95'], n=R_['mrr']['A'][g]['pairs'][pr]['n']) for g in Y.G3}
        ds = {g: dict(est=R_['dist']['A'][g]['pairs'][pr]['est'], ci95=R_['dist']['A'][g]['pairs'][pr]['ci95'], n=R_['dist']['A'][g]['pairs'][pr]['n']) for g in Y.G3}
        for g in Y.G3:
            lo = mr[g]['ci95'][0] if mr[g]['ci95'] else None; hi = ds[g]['ci95'][1] if ds[g]['ci95'] else None
            mr[g]['ok'] = bool(lo is not None and lo >= MRR_LOW); ds[g]['ok'] = bool(hi is not None and hi <= DIST_HIGH); mr[g]['judged'] = ds[g]['judged'] = g in STYLE_JUDGED
        R['decision_8_4_1'] = dict(pair=pr, rule=f'MRR 新 − RB 的 95% 下界 ≥ {MRR_LOW}，风格距离新 − RB 的 95% 上界 ≤ +{DIST_HIGH}；判 {list(STYLE_JUDGED)}，ALL 只描述；不过照实报告、不自动停',
                                   mrr=mr, dist=ds, PASS=bool(all(mr[g]['ok'] and ds[g]['ok'] for g in STYLE_JUDGED)))
    R['stream_cfg'] = cfg
    dump(A, Y.S.jclean(R), t0, (Y.__file__,)); return 0


def cmd_met(A):
    """三种子；--one_seed（每臂一个种子组，P40.one nseed = 1）；r66_met 主口径 LP_CANON。
：流配置核对、8.4 第 4 条判定字段（--new / --rb）；--boot_out 存逐人复本（键 <P>__<臂>__<量>，== r66_met read 的 BOOT 文件，供 cmp20）；
    人序取 r66_common.P22 的顺序（22 人时；r66_met read 同序），每人一个 default_rng(40018)。"""
    import numpy as np
    tpl = arms_of(A); arms = tuple(A.arms.split(',')); P = persons(A.persons); miss = require_streams(A, tpl, arms, P); cfg = check_stream_cfgs(A, tpl, arms, P)
    envrec = r66_env(); from gtlib.metrics import r66_met as M                 # noqa: E402,E401
    if A.persons == '22': P = list(M.RC.P22); assert sorted(P) == persons('22'), 'r66_common.P22 is not the 22 persons of SPLIT_R40'
    assert M.ARGS is None and not M.WR['installed']; t0 = time.time()
    pairs = tuple(tuple(x.split('-')) for x in A.pairs.split(',') if x); af = lambda p, a: Path(tpl[a].format(P=p))
    M.set_mode(M.MAIN_MODE); M.B.D40 = M.D40; M.install_wrapper()
    if A.one_seed:
        _lt = M.load_arm; _one = M.P40.one
        def load_arm_1seed(p, a, af_):
            rot, seed, f, off = _lt(p, a, af_); return rot, np.zeros_like(seed), f, off
        M.load_arm = load_arm_1seed; M.P40.one = functools.partial(_one, nseed=1)
    if getattr(A, 'seed_groups_per_arm', False):                                           # 只用于种子子集描述读数；缺省关闭 = 原 P40.one
        if A.one_seed: raise SystemExit('--seed_groups_per_arm and --one_seed are exclusive')
        from s11lib import pose_seedgroups as SG                                            # noqa: E402
        M.P40.one = SG.bind(M.P40)
    st = M.collect('C', P, arms, pairs, af, inter=None, floor=False)
    if M.WR['mismatch'] or M.WR['checked'] < 64: raise SystemExit('FD-6 check failed')
    WS = M.weights3(P, int(st['NB'])); PPm, W = WS['main']; idx = M.pidx('A.main', len(PPm)); vec = {}
    specs = {f'{a}-{b}': [(1.0, a), (-1.0, b)] for a, b in pairs}; specs.update({f'cell_{a}': [(1.0, a)] for a in arms})
    T = M.lin_table(st['BS'], PPm, W, idx, specs, M.TK, vec, 'main')
    R = dict(kind='R80_S11_MET', env=envrec, descriptive=True, r66_met=fmd5(M.__file__), setting=M.MAIN_MODE, reference='TEST REAL pieces of the person (collect mode C)', persons=P,
             arms=list(arms), arm_files=tpl, table=T, one_seed=bool(A.one_seed), missing_streams=miss, wrapper=dict(calls=M.WR['calls'], checked=M.WR['checked'], mismatch=M.WR['mismatch']), maxabs_deg=st['MX'],
             note='8.4 第 4 条：FD / FGD / FGD-c 新 − RB 下界 > 0 → 照实报告（不自动停）；P-FID、速度 / 加速度 W1 只描述')
    if getattr(A, 'seed_groups_per_arm', False):                                           # 只在打开时加这两个键（缺省输出逐键不变）
        R['seed_groups_per_arm'] = True
        R['seed_groups_note'] = ('CODE.45：种子组重抽按各臂实际种子组数 k（u_k = multinomial(k, 1/k)，每个复本在 w 之后按 k 从小到大各抽一次，同组数的臂共用）；'
                                 '与全部种子那份读数不是同一套重抽')
    if A.new and A.rb:
        pr = f'{A.new}-{A.rb}'
        if pr not in T: raise SystemExit(f'--pairs must contain {pr} for the 8.4 sec. 4 decision')
        fl = {k: dict(est=T[pr][k]['est'], ci95=T[pr][k]['ci95'], flag=bool(T[pr][k]['ci95'] is not None and T[pr][k]['ci95'][0] > 0)) for k in MET_FLAG_KEYS}
        R['decision_8_4_4'] = dict(pair=pr, rule='FD / FGD / FGD-c 新 − RB 的 95% 下界 > 0 记“新模型更远”，照实报告（不自动停）', keys=fl, any_flag=bool(any(v['flag'] for v in fl.values())))
    if A.boot_out:
        if Path(A.boot_out).exists(): raise SystemExit(f'{A.boot_out} exists')
        np.savez(A.boot_out, **{k: np.asarray(v, float) for k, v in st['BS'].items()}); R['boot_file'] = str(A.boot_out); R['boot_md5'] = fmd5(A.boot_out)
        R['boot_note'] = '逐人复本（键 <P>__<臂>__<量>）；人序 = r66_common.P22，default_rng(40018)，== r66_met read 的 BOOT 文件写法（未压缩）'
    R['stream_cfg'] = cfg
    dump(A, M.jz(R), t0, (M.__file__,)); return 0


def cmd_cmp20(A):
    """8.4 第 4 条描述项：对 20 个 P 档方法的判定计数（LP_CANON）。--met 是本程序 met 的输出（带 --boot_out），--ours 两臂（第一臂 = 新模型）"""
    import numpy as np
    t0 = time.time()
    from s11lib import r66cmp_copy as CM                                                      # r66_cmp 总体语句的逐字副本（r66_cmp 本身 import 时断言 torch 未载入，读数进程里已载入）
    mj = json.load(open(A.met)); ours = tuple(A.ours.split(',')); assert len(ours) == 2 and all(a in mj['arms'] for a in ours), (ours, mj['arms'])
    P = list(CM.RC.P22)
    if list(mj['persons']) != P or mj.get('one_seed') or mj.get('setting') != CM.MAIN_MODE or not mj.get('boot_file'):
        raise SystemExit('cmp20: the met readout must cover the 22 persons in r66_common.P22 order, three seeds, LP_CANON, with --boot_out (the replicate pairing with r64 C2)')
    bf = mj['boot_file']; pass
    z = np.load(bf); zf = set(z.files); zc = np.load(CM.BOOTC2); cr = json.load(open(CM.C2R)); MS = CM.methods_of(cr); flt, cc = CM.MODES[CM.MAIN_MODE]
    go = lambda p, a, k: (z[f'{p}__{a}__{k}'] if f'{p}__{a}__{k}' in zf else None); _, gm = CM.c2_getters(zc, flt)
    c = CM.jz(CM.cell(go, gm, P, ours, MS)); r = cr['parts']['P_TEST']['cells'][f'{flt}|{cc}']
    R = dict(kind='R80_S11_CMP20', descriptive=True, plan='方案 8.4 第 4 条（只描述，变化照实写）', r66cmp_copy=fmd5(CM.__file__), setting=CM.MAIN_MODE, ours=list(ours), methods=MS,
             families=[dict(name=n_, seed=s_, bonferroni=b_) for n_, s_, b_ in CM.FAMS], keys=list(CM.KEYS), zh=CM.ZH, met=str(A.met), met_md5=fmd5(A.met), boot_file=bf, boot_md5=mj['boot_md5'],
             cell=c, counts=c['counts'], labels={m: {a: dict(two=c['two'][f'{a}-{m}'].get('verdict'), person=c['person'][f'{a}-{m}'].get('verdict_pct')) for a in ours} for m in MS},
             r64c2_same_cell=dict(cell=f'{flt}|{cc}', counts=r['counts'], note='r64 C2 的 FTSF / PT（旧种子、旧配方、不加界）同口径计数，并列'),
             refs={str(CM.BOOTC2): fmd5(CM.BOOTC2), str(CM.C2R): fmd5(CM.C2R)},
             note='配对：met 读全部 22 人（r66_common.P22 序）、每人 default_rng(40018)，与 r64 C2 的方法复本逐个复本配对（r66_cmp 的条件）；只描述')
    dump(A, R, t0, (CM.__file__,)); return 0


def cmd_samples(A):
    """style / met / cmp20 的流清单：各臂各人的流与 json / .bound.npz，另加 --extra（cmp20：met 输出与复本文件）；md5sum 文本，已存在则拒绝"""
    tpl = arms_of(A); arms = tuple(A.arms.split(',')) if A.arms else tuple(tpl); P = persons(A.persons); fs = [str(x) for x in stream_files(tpl, arms, P)] + list(A.extra or [])
    smk = []; ckj = []                                                                     # 试跑流拒收；流记录的检查点训练 json 一并列入
    for x in list(fs):
        if not x.endswith('.json') or not Path(x).exists() or Path(x).name.startswith(('RUN_', 'GEN_', 'TARGETS')): continue
        try: js = json.load(open(x))
        except Exception: continue
        if not isinstance(js, dict) or 'ck' not in js: continue
        if (js.get('s11') or {}).get('smoke') and not A.smoke: smk.append(x)
        ck = [kv.split('=', 1)[1] for kv in str(js['ck']).split(',') if '=' in kv] or ([str(js['ck'])] if js.get('ck') and '=' not in str(js['ck']) else [])
        ckj += [str(Path(c_).with_suffix('.json')) for c_ in ck if Path(c_).with_suffix('.json').exists()]
    if smk: log('samples: smoke streams without --smoke, no list written:', smk[:5]); return 3
    fs += sorted(set(ckj))
    miss = [(a, p) for a in arms for p in P if not Path(tpl[a].format(P=p)).exists()]
    if Path(A.out).exists(): raise SystemExit(f'{A.out} exists')
    if miss and not A.allow_missing: log('samples: missing streams, no list written:', [f'{p}/{a}' for a, p in miss][:8]); return 3
    seen = set(); lines = []
    for x in fs:
        if x in seen: continue
        seen.add(x); lines.append(f'{fmd5(x)}  {x}\n')
    Path(A.out).parent.mkdir(parents=True, exist_ok=True); open(A.out, 'w').write(''.join(lines))
    json.dump(dict(kind='R80_S11_MORE_SAMPLES', arms=list(arms), arm_files=tpl, persons=P, missing_streams=[f'{p}/{a}' for a, p in miss], n_files=len(lines), code=SELF_MD5),
              open(str(A.out) + '.json', 'w'), indent=1)
    log('samples', A.out, len(lines), fmd5(A.out), 'missing streams', len(miss)); return 0


def cmd_ldprep(A):
    """一个臂全部人的 token 合成一份 npz（逐 token 人名 tok_person）；--kind feat：tok_att = 实现层实际收到的值（三种单位都 = 存盘 tok_att）；
    --kind query：tok_att = 检索实际收到的查询（ref：存盘 tok_att；speaker：存盘 tok_att；ref_retrieval：用流 json 记的 mu_p / sd_p / mu_ref / sd_ref
    把 tok_att（说话人单位）按 s11lib/units.py 的式子换算）。"""
    import numpy as np
    t0 = time.time(); P = persons(A.persons); T = {k: [] for k in ('fine', 'dur', 'bk', 'cls', 'ix', 'att')}; who = []; rec = {}
    for p in P:
        f = Path(A.tpl.format(P=p)); z = np.load(f); js = json.load(open(f.with_suffix('.json'))); s11 = js.get('s11') or {}; mode = s11.get('query_attr_units', 'speaker')
        att = np.asarray(z['tok_att'], np.float64)
        if A.kind == 'query' and mode == 'ref_retrieval':
            u = s11['units']; att = (att * np.asarray(u['sd_p']) + np.asarray(u['mu_p']) - np.asarray(u['mu_ref'])) / np.asarray(u['sd_ref'])
        for k in ('fine', 'dur', 'bk', 'cls', 'ix'): T[k].append(np.asarray(z['tok_' + k]))
        T['att'].append(att.astype(np.float32)); who.append(np.full(len(z['tok_ix']), p)); rec[p] = dict(file=str(f), md5=fmd5(f), mode=mode, n_tok=int(len(z['tok_ix'])))
    out = Path(A.out)
    if out.exists(): raise SystemExit(f'{out} exists')
    np.savez(out, **{f'tok_{k}': np.concatenate(v) for k, v in T.items()}, tok_person=np.concatenate(who))
    json.dump(dict(kind='R80_S11_LDPREP', what=A.kind, persons=P, streams=rec, out=str(out), out_md5=fmd5(out), code=SELF_MD5, secs=round(time.time() - t0, 1)),
              open(str(out) + '.json', 'w'), indent=1)
    log('ldprep', out, fmd5(out))


def cmd_trainsteps(A):
    """训练 json 模板（{P}、{s}）→ 逐人逐种子 best_step / steps；“固定步数 vs 早停”是否可读按阶段分开报：
    --snap_glob 阶段=glob（可多个，如 ol=.../FT_ol_s*_step*.pt cl=.../FT_cl_s*_step*.pt）；某阶段找不到固定步数检查点就写明读不了"""
    import numpy as np, glob
    t0 = time.time(); P = persons(A.persons); seeds = [int(x) for x in A.seeds.split(',')]; rows = {}
    for p in P:
        for s in seeds:
            f = Path(A.tpl.format(P=p, s=s))
            if not f.exists(): rows[f'{p}/s{s}'] = None; continue
            j = json.load(open(f)); rows[f'{p}/s{s}'] = dict(best_step=j.get('best_step'), steps=j.get('steps'), val_best=j.get('val_best'), file=str(f), md5=fmd5(f))
    bs = np.asarray([v['best_step'] for v in rows.values() if v and v['best_step'] is not None], float)
    stages = {}
    for spec in A.snap_glob or []:
        st_, _, g = spec.partition('=')
        if not g: raise SystemExit('--snap_glob takes STAGE=GLOB')
        snaps = sorted(glob.glob(g)); stages[st_] = dict(glob=g, snapshots_found=len(snaps), readable=bool(snaps),
                                                        note=('有固定步数检查点，可另生成读数' if snaps else '这一阶段没有存固定步数的检查点：读不了，照实写'))
    R = dict(kind='R80_S11_TRAINSTEPS', descriptive=True, rule='增补 1 第 5 节：早停步数分布；“固定步数 vs 早停”在主量上的差只在该阶段存了固定步数检查点时可读（按阶段分开）', n=len(bs),
             best_step=dict(values=bs.tolist(), hist={str(int(k)): int(v) for k, v in zip(*np.unique(bs, return_counts=True))} if len(bs) else {},
                            median=(float(np.median(bs)) if len(bs) else None), share_250=(float((bs == 250).mean()) if len(bs) else None)),
             rows=rows, fixed_vs_early=dict(stages=stages, note=('没有给 --snap_glob：各阶段都没查' if not stages else '按阶段分开；读不了的阶段照实写')))
    dump(A, R, t0)


def cmd_classpause(A):
    """类别占比（逐人）与停顿指标（静止帧占比、静止段时长）：rm_lib.frame_feats（r10/measure，冻结）。
    """
    import numpy as np
    from gtlib.metrics import rm_lib as RM                 # noqa: E402,E401
    t0 = time.time(); P = persons(A.persons); tpl = arms_of(A); K = 4
    thr = json.load(open(RM.THR_FILE)); R = dict(kind='R80_S11_CLASSPAUSE', descriptive=True, persons=P, arms={}, real={})
    def pause(rots):
        st, hl = [], []
        for r in rots:
            ff = RM.frame_feats(r, np.zeros((len(r), 3)), thr); st.append(ff['still']); hl += list(ff['hl'][ff['hl'] >= RM.HOLD_MIN])
        st = np.concatenate(st); hl = np.asarray(hl, float)
        return dict(still_share=float(st.mean()), n_holds=int(len(hl)), hold_len_q=[float(x) for x in np.quantile(hl, (0.25, 0.5, 0.75, 0.9))] if len(hl) else None,
                    hold_per_min=float(len(hl) / (len(st) / 25 / 60)))
    for p in P:
        d = pickle.load(open(Path(A.real_shards) / f'{p}.pkl', 'rb')); ss = [s for s in d['spans'] if s['role'] == 'test' and int(s['nseg']) >= 17]
        k4 = np.concatenate([np.asarray(s['k4']) for s in ss]).astype(int)
        R['real'][p] = dict(class_share=np.bincount(k4[k4 >= 0], minlength=K).astype(float).tolist(), pause=pause([np.asarray(s['frames']['pose'])[:, :3] for s in ss]))
        R['real'][p]['class_share'] = (np.asarray(R['real'][p]['class_share']) / max(sum(R['real'][p]['class_share']), 1)).tolist()
        for a, t in tpl.items():
            f = Path(t.format(P=p)); z = np.load(f); off = z['off']; cls = np.asarray(z['tok_cls'], int)
            rots = [np.asarray(z['rot'][k, off[i]:off[i + 1]], np.float64) for k in range(z['rot'].shape[0]) for i in range(len(off) - 1)]
            R['arms'].setdefault(a, {})[p] = dict(class_share=(np.bincount(cls, minlength=K) / len(cls)).tolist(), pause=pause(rots), file=str(f), md5=fmd5(f))
    R['summary'] = {who: dict(class_share_mean=np.mean([v['class_share'] for v in src.values()], 0).tolist(), still_share_mean=float(np.mean([v['pause']['still_share'] for v in src.values()])))
                    for who, src in [('real', R['real'])] + [(a, v) for a, v in R['arms'].items()]}
    R['note'] = ('增补 2 第 2 节：只描述；真人类别 = --real_shards 分片的 k4（新链用新分片 D80/r40/b4，旧主模型用旧分片），须与该臂的类别表一致；'
                 '静止 = rm_lib.frame_feats 的 still（低通转速 < thresholds_fit.json still_speed，参照说话人拟合），静止段 = 长度 ≥ HOLD_MIN 帧的连续静止')
    dump(A, R, t0, (RM.__file__,))
    return 0


def cmd_attr87(A):
    """8.7：从 armsel 输出取三列（新 = exp、对照列 = ctrl、真人）。ctrl 一列是什么由 --old_label 写明（必给），
    不再写死“旧设计”；在臂选择之后直接运行时 ctrl = 新链臂 A（预训练层）。"""
    t0 = time.time(); a = json.load(open(A.armsel)); E = a['exp']; Cc = a.get('ctrl'); real = a['real']
    R = dict(kind='R80_S11_ATTR87', descriptive=True, source=A.armsel, source_md5=fmd5(A.armsel),
             primary=dict(quantity='vp', new_r=E['corr']['vp']['r'], new_ci=E['corr']['vp']['ci'], old_r=(Cc['corr']['vp']['r'] if Cc else None)),
             five_classes_vp={c: dict(real=real[c]['vp'], new=E['effects'][c]['vp'], old=(Cc['effects'][c]['vp'] if Cc else None)) for c in FIVE},   # 新 / 旧取 est 与 ci
             control_word_levels={q: dict(real=a.get('control_word_levels_real', {}).get(q), new=a['control_word_levels']['exp'][q], old=a['control_word_levels'].get('ctrl', {}).get(q))
                                  for q in a['control_word_levels']['exp']},
             old_label=A.old_label, note='8.7（不停）：r75 的主读数（17 类注入的俯仰角速度逐类相关）、五类量级、普通词水平；old 列 = ' + A.old_label + '（不是 RB）')
    dump(A, R, t0)


def main():
    ap = argparse.ArgumentParser(description='第 11 步的补充读数（style / met / cmp20 / samples / ldprep / trainsteps / classpause / attr87）；读数进程、处理器')
    ap.add_argument('--split_file', default='', help='人物分组文件（--persons 22 / 21 的人群；放在子命令前）；空 = <data_root>/r40_multiid/out/SPLIT_R40.json')
    sub = ap.add_subparsers(dest='cmd', required=True)
    def smoke_arg(p):
        p.add_argument('--smoke', action='store_true', help='冒烟：允许缺流、试跑流（结果只用于核对程序）')
    for nm, h in (('style', '8.4 第 1 条 MRR 与风格距离（r66_style）'), ('met', '8.4 第 4 条 FD / FGD（r66_met LP_CANON）')):
        p = sub.add_parser(nm, help=h); p.add_argument('--arm', action='append', default=[], help='臂 NAME=路径模板（{P}）'); p.add_argument('--arms', required=True, help='读哪些臂，逗号分隔')
        p.add_argument('--pairs', default='', help='并报差值的臂对 A-B，逗号分隔'); p.add_argument('--persons', default='22', help='22 / 21 / 逗号分隔'); p.add_argument('--out', required=True, help='结果 json')
        p.add_argument('--new', default='', help='新模型臂名（判定字段：--new − --rb 须在 --pairs 里）'); p.add_argument('--rb', default='', help='对照（RB / 旧主模型）臂名')
        p.add_argument('--expect_cfg', action='append', default=[], help='臂=键=值,...（每条流 json 里必须是这些配置；同 read_s11.py 的写法）'); smoke_arg(p)
        if nm == 'met':
            p.add_argument('--one_seed', action='store_true', help='每臂一个种子组（r75 cmd_met1 写法；单种子的臂用）')
            p.add_argument('--seed_groups_per_arm', action='store_true', help='种子组重抽按各臂实际组数（种子子集描述读数用；缺省关闭 = 原 P40.one）')
            p.add_argument('--boot_out', default='', help='逐人复本 npz（cmp20 用；已存在则拒绝）')
    p = sub.add_parser('cmp20', help='8.4 第 4 条：对 20 个 P 档方法的判定计数（r66_cmp.cell）'); p.add_argument('--met', required=True, help='met 的输出 json（带 --boot_out）')
    p.add_argument('--ours', required=True, help='两臂，逗号分隔（第一臂 = 新模型）'); p.add_argument('--out', required=True, help='结果 json'); smoke_arg(p)
    p = sub.add_parser('samples', help='style / met / cmp20 的流清单'); p.add_argument('--arm', action='append', default=[], help='臂 NAME=路径模板（{P}）')
    p.add_argument('--arms', default='', help='列哪些臂（空 = 全部 --arm）'); p.add_argument('--persons', default='22', help='22 / 21 / 逗号分隔')
    p.add_argument('--extra', nargs='*', default=[], help='另列的文件（cmp20：met 输出与复本文件）'); p.add_argument('--out', required=True, help='清单（已存在则拒绝）')
    p.add_argument('--allow_missing', action='store_true', help='冒烟：缺流时照写清单（缺的人列进 .json）；正式不得带')
    p.add_argument('--smoke', action='store_true', help='试跑：允许试跑流（s11.smoke 为真）进清单；正式不得带')
    p = sub.add_parser('ldprep', help='实现层输入出界的输入 npz'); p.add_argument('--tpl', required=True, help='一个臂的流模板（{P}）'); p.add_argument('--persons', default='22', help='22 / 21 / 逗号分隔')
    p.add_argument('--kind', required=True, choices=['feat', 'query'], help='feat = 实现层输入；query = 检索查询'); p.add_argument('--out', required=True, help='输出 npz')
    p = sub.add_parser('trainsteps', help='早停步数描述'); p.add_argument('--tpl', required=True, help='训练 json 模板（{P}、{s}）'); p.add_argument('--seeds', default='3,4,5', help='种子')
    p.add_argument('--persons', default='22', help='22 / 21 / 逗号分隔'); p.add_argument('--snap_glob', nargs='*', default=[], help='阶段=固定步数检查点的 glob（可多个；空 = 不查）'); p.add_argument('--out', required=True, help='结果 json')
    p = sub.add_parser('classpause', help='类别占比与停顿指标'); p.add_argument('--arm', action='append', default=[], help='臂 NAME=路径模板（{P}）')
    p.add_argument('--real_shards', required=True, help='真人分片目录（类别表须与各臂一致）'); p.add_argument('--persons', default='22', help='22 / 21 / 逗号分隔'); p.add_argument('--out', required=True, help='结果 json')
    p.add_argument('--smoke', action='store_true', help='冒烟：结果只用于核对程序')
    p = sub.add_parser('attr87', help='8.7 三轴形态量描述'); p.add_argument('--armsel', required=True, help='read_s11.py armsel 的输出'); p.add_argument('--out', required=True, help='结果 json')
    p.add_argument('--old_label', required=True, help='armsel 输出里 ctrl 一列是什么（例：“新链臂 A（对照臂，预训练层）”；只有 ctrl 确为旧设计流时才写旧设计）')
    A = ap.parse_args(); _gtpaths.set_split_file(A.split_file)
    if A.cmd not in ('ldprep', 'samples') and Path(A.out).exists(): raise SystemExit(f'{A.out} exists')
    return dict(style=cmd_style, met=cmd_met, cmp20=cmd_cmp20, samples=cmd_samples, ldprep=cmd_ldprep, trainsteps=cmd_trainsteps, classpause=cmd_classpause, attr87=cmd_attr87)[A.cmd](A)


if __name__ == '__main__':
    sys.exit(main())
