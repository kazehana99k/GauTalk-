#!/usr/bin/env python3
"""第 11 步读数程序。处理器、读数进程。

进程类型：读数进程（处理器；只读流与参照）。照抄的读数正文一律 import s8 的读数模块：
  read_sem80.compute、read_sem80 的方法载入与 V 档 S1（v_s1）、
  s11lib/pooled_stats.py 的 bsum / rsum / pooled / masks。S37 垫片由 read_sem80.setup() 装好。
臂的给法：--arm NAME=路径模板（{P} = 人物），可多次；或 --arms_file（prepare 写的 ARMS.json）。
输出已存在即拒绝（--once 语义，恒开）。
子命令：
  prepare  把带 @种子 的臂（NAME=模板@s）按 r40_gen.save 的路径排列 rot[k]、k = 种子序号 × nd + 路径号切成临时 npz
           （<tmp_dir>/<P>/<NAME>.npz：rot、off，以及有的话 tr、tr_zero_res 的同一切片）；--canon NAME 另写逐片规范化的副本
           （r41_common.canon_rotvec_deg，8.2 对称口径读数）；写 ARMS.json 与输入清单（每行 "md5  路径"：流、json、.bound.npz、临时 npz、分片、参照）。
  midchk   6.3 中途否定检查：每个待判臂 X（X_ON / X_OFF，21 位组内人物）一次 compute，T = Δ(ON) − Δ(OFF)（yd，PS.delta_diff），PS.summ 的 95% 下界；
           对 S8_THRESHOLDS.json midcheck.line = 0.5 × T_ref：下界 < line 即不过；按方案写出“A 不过→整条停 / 只 B 不过→淘汰 B /
           都过→进 S11.0”的判定；顺带报加界臂被重抽 / 截断的 token 占比（只描述）。
  armsel   6.4 臂选择探针（输入路径由参数给）；
           G4 按设计在除肯定外的 16 类上算（门槛 0.8），17 类的值并列；--only_m12 = 终模型层面只判 M1、M2（单臂）。
  units    S11.1b 单位对照：每臂 X 的 X_ON / X_OFF 一次 compute（21 人），报 T（yd、shake、vy）、ρ、普通词处五个量水平，并列；只描述。
  axes     8.9 六个自由度逐轴读数 -> R80_S11_AXES.json：否定 / 肯定 / 转折词真实词窗口的 Δ（新 / RB / 真人 / 14 个方法）、否定与转折的打开减关闭、
           肯定注入探针（AFF − BASE）；转动 vp / vy / vr，平移 tvx / tvy / tvz（真人跟踪与真人 T1 零残差、新模型存盘 tr 与 tr_zero_res、RB 零残差还原）；
           “未复现”按设计认定。
  accept   8.1–8.4 的读数：8.1 T 下界 > 0；8.2 对 14 个方法 ρ_yd 之差的 Bonferroni 下界
           （并报 |ρ − 1|、ρ > 1.5 红旗、点估计 − 2.91 × 标准误、≤ 0 的复本数、分子点估计与标准误、21 / 22 人两种人群、对称口径、V 档 4 个）；
           8.3 T 与三个 ρ 相对 RB 的非劣界；8.4 普通词处水平与红旗线；8.5 汇总所给门 json
           （--gate_files 与 --train_gate_files 都没给 = 没有门记录：8.5 记“未运行”，不计入 hard_stop）。
输出：--out json（已存在则拒绝）。"""
import sys, os, json, time, math, argparse, pickle
from pathlib import Path
HERE = Path(__file__).resolve().parent; S8 = HERE.parent / 's8'
for _p in (str(S8), str(HERE)):
    if _p not in sys.path: sys.path.insert(0, _p)
from gauhead import runtime as _RT; _RT.early_env(__file__, sys.argv[1:]) if __name__ == '__main__' else None                 # noqa: E402,E702  T2：不给新参数时只执行无副作用的空操作
import read_sem80 as RS                                                                    # noqa: E402  (import 时不读盘)
from s11lib import pooled_stats as CT                                                      # noqa: E402  (bsum / rsum / pooled / masks)
from s11lib import common11 as C11                                                         # noqa: E402

fmd5 = C11.fmd5; log = RS.log
SELF_MD5 = fmd5(__file__); START_MD5 = dict(read_sem80=fmd5(RS.__file__), pooled_stats=fmd5(CT.__file__), s37_shim=fmd5(S8 / 'gauhead/s37_shim.py'))   # 进程启动时算
SEM3 = ('yd', 'shake', 'vy'); OW5 = ('nod', 'shake', 'vp', 'vy', 'lE')
M8 = ('yd', 'shake', 'nod', 'vp', 'vy', 'lE', 'pneg', 'ry')
CATS = list(C11.CATS)
F_REAL61 = C11.J / 'r61_prosodycls/out/R61_READ.json'                                   # 真人逐类参照（--real61 可换）
F_REF_FIT = C11.J / 'sg/p3d/diag/out/ref_fit.npz'                                          # M1 回归系数（--ref_fit 可换）
REAL_SHARDS = C11.D40 / 'b4'                                                                # 真人一侧分片
REAL_SHARDS_RUN = [str(REAL_SHARDS)]                                                        # axes 用的真人分片目录（--real_shards 设；原写死）
RED_HIGH, RED_LOW = 0.20, -0.10                                                             # 8.4 第 3 条
RED_RHO = 1.5                                                                               # 8.2：ρ_yd(新) > 1.5 红旗
SMALL_VP = 0.3                                                                              # r79 第 5 节：俯仰点估计 < 0.3 度/秒“量级很小”
G4_MIN = 0.8                                                                                # 16 类相关门槛
XS19 = ['BASE', 'NULL'] + [f'L_{c}' for c in C11.CATS]                                     # 探针 19 条流名


# ------------------------------------------------------------------ 通用
def arms_of(A):
    d = {}
    if getattr(A, 'arms_file', ''): d.update(json.load(open(A.arms_file)))
    for s in getattr(A, 'arm', []) or []:
        k, v = s.split('=', 1); d[k] = v
    return d


def afile_of(tpl):
    return lambda p, a: Path(tpl[a].split('@')[0].format(P=p))


def thr():
    pass; return json.load(open(C11.THR))


def stream_cfg(f, np):
    """一条流的配置：从流的 json 取语义开关、种子、路径数、界、单位、γ、注入、是否生产进程、检查点；prepare 写的切片 npz 取其 seed 与来源流的 json。
    支持三种 json：新入口（s11）、r66 生成程序、r40 / r75 探针（其余，只记）。没有 json（方法流）返回 None。"""
    z = np.load(f); seed = int(z['seed']) if 'seed' in z.files else None; js = stream_json(f)
    if js is None: return None
    ck = {}
    for x in str(js.get('ck', '')).split(','):
        if '=' in x: k, v = x.split('=', 1); ck[int(k)] = v
    if not ck and js.get('ck') and '=' not in str(js['ck']) and js.get('seeds'): ck[int(js['seeds'][0])] = str(js['ck'])      # r75 流的 ck 是不带种子号的单个路径
    seeds = [int(x) for x in js['seeds']]
    if seed is not None: seeds = [seed]; ck = {seed: ck.get(seed)}
    sub_ = [int(x) for x in z['seed_subset']] if 'seed_subset' in z.files else None                  # 多种子子集切片（prepare @4,5）
    if sub_ is not None: seeds = sub_; ck = {x: ck.get(x) for x in sub_}
    if 's11' in js:
        s = js['s11']; c = dict(kind='s11', bounds=s['bounds'], units=s['query_attr_units'], gamma_s=float(s['gamma_s']), gamma_a=float(s['gamma_a']), inject=s.get('inject'),
                                production=bool(s.get('production')))
    elif 'r66' in js:
        r = js['r66']; c = dict(kind='r66', bounds=(r.get('bound') or 'none'), units='speaker', gamma_s=float(r['gamma']), gamma_a=1.5, inject=None, production=False)
    else:
        c = dict(kind='other', bounds='none', units=((js.get('r75_add3') or {}).get('query_unit') or 'speaker'), gamma_s=3.0, gamma_a=1.5, inject=None, production=False)
    c.update(semnull=bool(js['semnull']), seeds=seeds, nd=int(z['rot'].shape[0]) if seed is not None else (int(z['nd']) if sub_ is not None else int(js['nd'])), ckpt={str(k): v for k, v in ck.items()}, file=str(f), md5=fmd5(f),
             smoke=bool((js.get('s11') or {}).get('smoke')))                                        # 试跑流
    return c


def smoke_refused(c, A):
    """试跑流（s11.smoke 为真）只给带 --smoke 的读数"""
    return bool(c is not None and c.get('smoke') and not getattr(A, 'smoke', False))


def parse_expect(spec):
    """--expect_cfg 'seeds=3,nd=4,bounds=pop,units=ref,gamma_s=3.0,gamma_a=1.5'（空项 = 不核）"""
    out = {}
    for x in [y for y in spec.split(',') if y]:
        k, v = x.split('=', 1)
        out[k] = ([int(t) for t in v.split()] if k == 'seeds' else int(v) if k == 'nd' else float(v) if k.startswith('gamma') else (v == '1') if k == 'production' else v)
    return out


def check_cfgs(tpl, pairs, P, expect, np, smoke_ok=False):
    """pairs = [(ON 臂, OFF 臂), ...]：ON 的语义开关为开、OFF 为关；两者其余配置等于 expect；同一人 ON / OFF 的检查点相同。不符即停（SystemExit）。
    返回每臂每人的配置记录（读了哪些流与检查点）。"""
    rec = {}; bad = []
    for on, off in pairs:
        for p in P:
            co = stream_cfg(afile_of(tpl)(p, on), np); cf = stream_cfg(afile_of(tpl)(p, off), np)
            rec.setdefault(on, {})[p] = co; rec.setdefault(off, {})[p] = cf
            if co is None or cf is None: bad.append((p, on, off, 'no stream json')); continue
            if co['semnull'] or not cf['semnull']: bad.append((p, on, off, 'semantics switch: ON must be on, OFF must be null'))
            if co['ckpt'] != cf['ckpt']: bad.append((p, on, off, 'ON / OFF use different checkpoints'))
            for c_, nm_ in ((co, on), (cf, off)):
                if c_.get('smoke') and not smoke_ok: bad.append((p, nm_, 'smoke stream (s11.smoke true) in a readout without --smoke'))
                if c_['kind'] == 's11' and not c_['ckpt']: bad.append((p, nm_, 'stream records no checkpoint'))
            for c, nm in ((co, on), (cf, off)):
                for k, v in expect.items():
                    if c.get(k) != v: bad.append((p, nm, k, c.get(k), v))
    if bad: raise SystemExit(f'stream configuration does not match the readout : {bad[:8]}')
    return rec


def start(A):
    if Path(A.out).exists(): raise SystemExit(f'{A.out} exists (each readout is run once)')
    RS.setup()
    return {}


def finish(A, out, pre, t0):
    """写结果"""
    out['SMOKE'] = bool(A.smoke)
    out.update(pre=pre, code=dict(read_s11=SELF_MD5, **START_MD5, md5_when='process start'),
               S37_is_shim=bool(getattr(RS.S37, '__name__', '') == 'gauhead.s37_shim'),
               threads=RS.threads_record(), argv=sys.argv, secs=round(time.time() - t0, 1), t=time.strftime('%F %T'))
    Path(A.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(A.out, 'w'), indent=1, ensure_ascii=False, default=float)
    log('wrote', A.out, fmd5(A.out), out['secs'], 's')
    return 0


def persons21():
    G = RS.groups(); return [p for p in RS.persons() if G[p] in (1, 2, 3)]


def pick_persons(A):
    if A.persons == '22': return RS.persons()
    if A.persons == '21': return persons21()
    return [p for p in A.persons.split(',') if p]


def stream_json(f):
    """流的 json；prepare 写的临时 npz 没有 json，就按其中记的来源流找"""
    import numpy as np
    j = Path(f).with_suffix('.json')
    if j.exists(): return json.load(open(j))
    z = np.load(f)
    if 'src' in z.files:
        j = Path(str(z['src'])).with_suffix('.json'); return json.load(open(j)) if j.exists() else None
    return None


def share_redrawn(js):
    """加界臂被重抽 / 截断的 token 占比（新入口 s11.bound_record，或 r66 流的 r66.bound_record）"""
    if js is None: return None
    br = (js.get('s11') or {}).get('bound_record') or (js.get('r66') or {}).get('bound_record')
    if not br: return None
    return dict(n_tok=br.get('n_tok'), share_redrawn=br.get('share_redrawn'), share_clamped=br.get('share_clamped'))


# ------------------------------------------------------------------ prepare
def cmd_prepare(A):
    """种子切片 / 对称口径临时 npz、ARMS.json 与流清单。
      - 模板里的 {X} 按 --xs（默认探针 19 条）展开；
      - 清单列全读数会打开的数据文件：流与其 json / .bound.npz、临时 npz、真人分片、SPLIT_R40、门槛文件、dur_edges、参照说话人转折点门限（--file_names 的 ref_hyst），
        并按 --for 加各读数自己的静态文件（axes：ref_fit；accept --v_tier：INV_R42 / METHODS_R42 / V 档流；armsel：R61_READ 与注入位置）；ASR 词表由本进程
        对这些人实际走一遍 r40_sem.person_spans + Rows 后从运行中打开的文件记下；
      - --new_arms 列出的臂必须是新入口的生产流（json s11.production 为真），否则拒绝；冒烟用 --allow_nonprod。"""
    import numpy as np
    RS.setup(); tpl = arms_of(A); P = pick_persons(A); tmp = Path(A.tmp_dir); out_arms = {}; files = []; manifest = {}; nonprod = []; smokes = []
    if Path(A.samples_out).exists(): raise SystemExit(f'{A.samples_out} exists (a samples list is written once)')
    xs = A.xs.split(',') if A.xs else XS19
    def expand(t): return [t.replace('{X}', x) for x in xs] if '{X}' in t else [t]
    for name, spec in tpl.items():
        path_t, _, seed = spec.partition('@'); canon = name in (A.canon or [])
        if not seed and not canon: out_arms[name] = path_t; continue
        assert '{X}' not in path_t, 'seed slices / canonical copies take one stream per person'
        out_arms[name] = str(tmp / '{P}' / f'{name}.npz')
        for p in P:
            src = Path(path_t.format(P=p)); z = np.load(src); files += [str(src)] + [str(x) for x in (src.with_suffix('.json'), src.with_suffix('.bound.npz')) if x.exists()]
            if seed and ',' in seed:                                                         # 多种子子集：按 rot[k]，k = 种子序号 × nd + 路径号 取这些种子的全部路径，另存 nd / T / seeds
                sub = [int(x) for x in seed.split(',') if x]; ss = [int(x) for x in z['seeds']]; nd = int(z['nd']); assert z['rot'].shape[0] == len(ss) * nd and all(x in ss for x in sub), (ss, sub)
                idx = np.concatenate([np.arange(ss.index(x) * nd, (ss.index(x) + 1) * nd) for x in sub]); rot = z['rot'][idx]; sl = idx
                how = f'rot[{idx.tolist()}] (seeds {sub} of {ss}, nd {nd})'
                ext = {k: z[k][sl] for k in ('tr', 'tr_zero_res') if k in z.files}; ext.update(seeds=np.array(sub), nd=np.array(nd), seed_subset=np.array(sub))
                if 'T' in z.files: ext['T'] = np.asarray(z['T'])
            else:
                if seed:
                    rot, i, nd, ss = RS.seed_slice(z, int(seed)); sl = slice(i * nd, (i + 1) * nd); how = f'rot[{i * nd}:{(i + 1) * nd}] (seeds {ss}, nd {nd})'
                else: rot = z['rot']; sl = slice(0, z['rot'].shape[0]); how = 'all paths'
                ext = {k: z[k][sl] for k in ('tr', 'tr_zero_res') if k in z.files}
                if seed: ext['seed'] = np.array(int(seed))
            if canon:
                pn = np.diff(np.asarray(z['off'], np.int64)); o = np.r_[0, np.cumsum(pn)]; R = np.asarray(rot, np.float64); outr = np.zeros_like(R)
                for s_ in range(len(R)):
                    for k in range(len(pn)): outr[s_, o[k]:o[k + 1]] = RS.K41.canon_rotvec_deg(R[s_, o[k]:o[k + 1]])      # == r41_common 的逐片规范化
                rot = outr; how += ' + per-piece canon_rotvec_deg (8.2 symmetric reading)'
            dst = tmp / p / f'{name}.npz'; dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists(): raise SystemExit(f'{dst} exists')
            np.savez(dst, rot=rot, off=np.asarray(z['off']), src=np.array(str(src)), src_md5=np.array(fmd5(src)), how=np.array(how), **ext)
            files.append(str(dst)); manifest[f'{p}/{name}'] = how
    for m in (A.methods_tmp or []):                                                       # 全体方法并列（8.2 末条）：其余方法的临时 npz（== read_sem80 prepare 的方法载入：r41 base_arm / r42 p_arm）
        out_arms[m] = str(tmp / '{P}' / f'{m}.npz')
        for p in P:
            if m in RS.R41_ALL:
                if not RS.method_present(p, m): manifest[f'{p}/{m}'] = 'absent (GEN-FAIL)'; continue
                R_, pn, src, cf, how = RS.r41_rot(p, m); extra = [str(src)] + ([str(cf)] if how == 'canon cache' else [])
            else:
                rr = RS.r42_rot(p, m)
                if rr is None: manifest[f'{p}/{m}'] = 'absent (no stream)'; continue
                R_, seeds_, src = rr; pn = np.load(src)['piece_n']; how = 'p_arm per-piece canonicalisation'; extra = [src]
            dst = tmp / p / f'{m}.npz'; dst.parent.mkdir(parents=True, exist_ok=True)
            if dst.exists(): raise SystemExit(f'{dst} exists')
            np.savez(dst, rot=np.asarray(R_, np.float64), off=np.r_[0, np.cumsum(pn)].astype(np.int64), src=np.array(str(src)), src_md5=np.array(fmd5(src)), how=np.array(how))
            files += extra; manifest[f'{p}/{m}'] = how
    for name, t in out_arms.items():
        for p in P:
            for tx in expand(t):
                f = Path(tx.format(P=p))
                if not f.exists() and (name in RS.HARD or name in (A.methods_tmp or [])) and manifest.get(f'{p}/{name}', '').startswith('absent') or \
                        (not f.exists() and name in RS.HARD and not RS.method_present(p, name)):     # 方法缺流（KDTalker 少 1 人，GEN-FAIL）照实记、不列
                    manifest[f'{p}/{name}'] = 'absent (GEN-FAIL; method has no stream for this person)'; continue
                files.append(str(f))
                for x in (f.with_suffix('.json'), f.with_suffix('.bound.npz')):
                    if x.exists(): files.append(str(x))
                if 'accept' in A.for_ and f.with_suffix('.json').exists():                  # 8.5 覆盖核对要读的生成记录（GEN_<P>_<臂>.json、RUN_<臂>.<pid>.json）
                    try: arm_ = json.load(open(f.with_suffix('.json'))).get('name')
                    except Exception: arm_ = None
                    if arm_:
                        gx = f.parent.parent / 'gates' / f'GEN_{p}_{arm_}.json'
                        if gx.exists(): files.append(str(gx))
                        files += [str(x) for x in sorted(f.parent.parent.glob(f'RUN_{arm_}.*.json'))]
                _js = stream_json(f); c = stream_cfg(f, np) if (isinstance(_js, dict) and 's11' in _js) else None    # 只有新入口的流（有 s11 段）才可能是试跑流；方法流的 json 没有 semnull 等键
                if smoke_refused(c, A): smokes.append(str(f))
                if name in (A.new_arms or []):
                    if not (c and c['kind'] == 's11' and c['production']): nonprod.append(str(f))
    if smokes: log('prepare: smoke streams (s11.smoke true) without --smoke, no list written:', smokes[:5]); return 3
    if nonprod and not A.allow_nonprod: raise SystemExit(f'prepare: new-model arms must be production streams of synthesize_motion.py: {nonprod[:5]}')
    stat = [str(C11.J / 'ob_base_r1/build/dur_edges.npy'), str(C11.J / 'ob_base_r1/build' / C11.CF.FN('ref_hyst')), str(A.split_file)]
    if 'midchk' in A.for_ or ('accept' in A.for_ and f'{A.rb}_ON' in tpl and f'{A.rb}_OFF' in tpl): stat.append(str(C11.THR))   # thresholds: midchk, accept with RB
    if 'axes' in A.for_: stat.append(str(A.ref_fit))
    if 'accept' in A.for_ and A.v_tier:
        stat += [str(C11.J / 'r42_more/out/INV_R42.json'), str(C11.J / 'r42_more/out/METHODS_R42.json')] + [str(RS.DH42 / 'vbase' / p / f'{m}.npz') for p in P for m in RS.SECONDARY]
    if 'armsel' in A.for_ or 'axes' in A.for_:
        for p in P:
            f_ = Path(A.sites_dir) / f'{p}.json'
            if f_.exists(): stat.append(str(f_))
            else: log(f'prepare: no injection-site file {f_}: left out of the list (axes / armsel cannot read {p})')
    if 'armsel' in A.for_: stat.append(str(A.real61))
    miss = [p for p in P if not (Path(A.real_shards) / f'{p}.pkl').exists()]
    if miss: log(f'prepare: no real-side shard in {A.real_shards} for {miss}: left out of the list (the readouts need it for these persons)')
    files += [str(Path(A.real_shards) / f'{p}.pkl') for p in P if p not in miss] + stat + list(A.extra or [])
    if 'midchk' in A.for_ or 'armsel' in A.for_:                                           # midchk / armsel 由检查点的训练 json 断言臂的角色，列进清单
        for x in list(files):
            if not x.endswith('.json') or not Path(x).exists(): continue
            try: js_ = json.load(open(x))
            except Exception: continue
            for kv in str(js_.get('ck', '') if isinstance(js_, dict) else '').split(','):
                if '=' in kv:
                    cj = Path(kv.split('=', 1)[1]).with_suffix('.json')
                    if cj.exists(): files.append(str(cj))
    seen = set(); lines = []
    for x in files:
        if x in seen: continue
        seen.add(x); lines.append(f'{fmd5(x)}  {x}\n')
    tmp.mkdir(parents=True, exist_ok=True); af = tmp / 'ARMS.json'; json.dump(out_arms, open(af, 'w'), indent=1)
    Path(A.samples_out).parent.mkdir(parents=True, exist_ok=True); open(A.samples_out, 'w').write(''.join(lines) + f'{fmd5(af)}  {af}\n')
    json.dump(dict(kind='R80_S11_PREPARE', code=SELF_MD5, tmp_dir=str(tmp), arms=out_arms, n_files=len(lines) + 1, manifest=manifest, nonprod=nonprod,
                   allow_nonprod=bool(A.allow_nonprod), purpose=A.for_, threads=RS.threads_record(), t=time.strftime('%F %T')),
              open(Path(A.samples_out).with_suffix('.prepare.json'), 'w'), indent=1)
    log('samples', len(lines) + 1, fmd5(A.samples_out), 'arms file', af, 'nonprod', len(nonprod)); return 0


# ------------------------------------------------------------------ midchk（6.3）
def bound_union(f, np):
    """加界流被重抽或截断的 token（并集口径）与存盘 token 数；切片 npz 取来源流（来源流全部种子）。无 .bound.npz 返回 None"""
    z = np.load(f); src = Path(str(z['src'])) if 'src' in z.files else Path(f); b = src.with_suffix('.bound.npz')
    if not b.exists(): return None
    zb = np.load(b); un = (np.asarray(zb['b_nre']) > 0) | (np.asarray(zb['b_c1']) | np.asarray(zb['b_c2'])).any(1)
    return int(un.sum()), int(len(un))


def ckpt_role(path):
    """检查点的训练 json（同名 .json）里 s9.beat：有 = BEAT 臂（B），None = 对照臂（A）；没有 s9 段 = unknown"""
    j = Path(str(path)).with_suffix('.json')
    if not j.exists(): return 'unknown'
    js = json.load(open(j)); s9 = js.get('s9') if isinstance(js, dict) else None
    if not isinstance(s9, dict) or 'beat' not in s9: return 'unknown'
    return 'beat' if s9.get('beat') else 'control'


def ckpt_role_chain(path, max_hops=4, hops_required=None, group=None):
    """检查点沿训练 json 的 s9.init_file 上溯到预训练闭环检查点（s9.stage == 'cl'），由它的 s9.beat 定角色。
    每一跳核 init_file_md5；原路径不在本机时取当前检查点同目录下同名文件，md5 须相同。
    另核：跳数等于 hops_required（给了时）；终点路径含 /G<group>_s（该人所在组）。任一项不符 -> 'unknown'。
    -> (role, [打开过的文件：各跳 json 与算过 md5 的 .pt])"""
    cur = Path(str(path)); seen = []
    for hops in range(max_hops + 1):
        j = cur.with_suffix('.json')
        if not (cur.is_file() and j.is_file()): return 'unknown', seen
        seen.append(j); js = json.load(open(j)); s9 = js.get('s9') if isinstance(js, dict) else None          # 只列真正打开的文件：各跳的 json；.pt 只在算 md5 时（见下）
        if not isinstance(s9, dict): return 'unknown', seen
        if s9.get('stage') == 'cl':                                                         # 终点 = 预训练闭环终态
            if hops_required is not None and hops != hops_required: return 'unknown', seen
            if group is not None and f'/G{int(group)}_s' not in str(cur): return 'unknown', seen
            return ckpt_role(cur), seen
        nf, nm = s9.get('init_file'), s9.get('init_file_md5')
        if not (nf and nm): return 'unknown', seen
        cand = [Path(nf), cur.parent / Path(nf).name]; nxt = next((c for c in cand if c.is_file() and fmd5(c) == nm), None)
        if nxt is None: return 'unknown', seen
        seen.append(nxt); cur = nxt
    return 'unknown', seen


def arm_roles(A, X, cfg, a_, b_):
    """哪个臂是对照臂由流的 json 断言，不靠命令行命名。
    对照臂名须在所读的臂里，所读的臂只能是对照臂与 BEAT 臂；每臂全部流（ON / OFF、全部人、全部种子）的检查点：
      --role_by json（默认，生产）：检查点训练 json 的 s9.beat 决定角色（对照臂全为 None、BEAT 臂全有），unknown 即停；
      --role_by path（只许 --smoke，旧流没有 s9 段）：检查点路径含 --control_ckpt_has / --beat_ckpt_has 的字样决定角色；
    另给了这两个字样时，json 模式下也核路径；两臂检查点集合须不相交。不符即停（SystemExit）。"""
    if a_ not in X: raise SystemExit(f'midchk: control arm {a_!r} is not among the arms read {X}')
    other = [x for x in X if x not in (a_, b_)]
    if other: raise SystemExit(f'midchk: arms {other} are neither the control arm {a_!r} nor the BEAT arm {b_!r}')
    if A.role_by == 'path' and not (A.smoke and A.control_ckpt_has and A.beat_ckpt_has):
        raise SystemExit('midchk: --role_by path only for --smoke runs and needs both --control_ckpt_has and --beat_ckpt_has')
    rec = {}; cks = {}
    for x in X:
        empty = [f'{x}_{side}/{p_}' for side in ('ON', 'OFF') for p_, c in cfg[f'{x}_{side}'].items() if not (c or {}).get('ckpt')]
        if empty: raise SystemExit(f'midchk: streams record no checkpoint (CODE.22, per stream): {empty[:4]}')
        ck = sorted({str(v) for side in ('ON', 'OFF') for c in cfg[f'{x}_{side}'].values() for v in (c or {}).get('ckpt', {}).values() if v})
        if not ck: raise SystemExit(f'midchk: arm {x} streams record no checkpoint')
        want = 'control' if x == a_ else 'beat'
        if A.role_by == 'json': r = {v: ckpt_role(v) for v in ck}
        else: r = {v: ('control' if A.control_ckpt_has in v and A.beat_ckpt_has not in v else 'beat' if A.beat_ckpt_has in v and A.control_ckpt_has not in v else 'unknown') for v in ck}
        badr = [v for v, t in r.items() if t != want]
        has = A.control_ckpt_has if want == 'control' else A.beat_ckpt_has
        badp = [v for v in ck if has and has not in v]
        if badr or badp: raise SystemExit(f'midchk: arm {x} should be the {want} arm but its checkpoints say otherwise (role_by {A.role_by}): {(badr or badp)[:4]}')
        rec[x] = dict(want=want, role_by=A.role_by, n_ckpt=len(ck), roles=sorted(set(r.values())), ckpts=ck); cks[x] = set(ck)
    if len(X) == 2 and cks[X[0]] & cks[X[1]]: raise SystemExit(f'midchk: the two arms share checkpoints {sorted(cks[X[0]] & cks[X[1]])[:3]}')
    return rec


def beat_available(A, groups):
    """BEAT 臂某组可用 ⇔ 该组闭环终态检查点（--beat_ckpt_tpl 展开）的 .pt 与同名 .json 都存在，并且 --beat_judge_dir 下的第 9 步阶段裁判记录里
    以该检查点训练 json 为对象的闭环记录（judge = stage、kind = cl）至少一条、且全部 PASS。
    模板展开后三组都不存在 → 报错（模板写错不得当成“三组都缺”）。"""
    gname = {int(k): v for k, v in (x.split('=') for x in A.beat_group_names.split(',') if x)}
    jd = Path(A.beat_judge_dir)
    if not jd.is_dir(): raise SystemExit(f'--beat_judge_dir {jd} is not a directory (stage judge records of the BEAT arm)')
    judge = {}
    for f in sorted(jd.rglob('*.json')):
        try: j = json.load(open(f))
        except Exception: continue
        if isinstance(j, dict) and j.get('judge') == 'stage' and j.get('kind') == 'cl' and j.get('json'):
            judge.setdefault(norm_path(j['json']), []).append(dict(file=str(f), PASS=bool(j.get('PASS'))))
    rec = {}
    for g in groups:
        f = Path(A.beat_ckpt_tpl.format(G=gname[g], g=g)); js = f.with_suffix('.json'); jr = judge.get(norm_path(js), [])
        judged = bool(jr) and all(x['PASS'] for x in jr)
        rec[gname[g]] = dict(file=str(f), exists=f.is_file(), json_exists=js.is_file(), judge_records=[x['file'] for x in jr], judged_pass=judged,
                             available=bool(f.is_file() and js.is_file() and judged))
    if not any(v['exists'] for v in rec.values()):
        raise SystemExit(f'--beat_ckpt_tpl {A.beat_ckpt_tpl} matches no file: wrong template, not "all groups missing"')
    return dict(template=str(A.beat_ckpt_tpl), groups=rec)


def cmd_midchk(A):
    """6.3 中途否定检查。
      读任何结果数值之前先核配置（check_cfgs、角色）与流清单覆盖（要读的流、流 json、.bound.npz、切片的来源流、检查点训练 json、真人分片与 ASR 词表、
      静态文件）：不过就退出、不写结果，退出码 3；结果写出之后才发现覆盖不全（不该发生）→ 结果保留、退出码 4。
      BEAT 臂缺组（--beat_ckpt_tpl 给出 BEAT 臂闭环终态检查点模板，G1–G3 任一组不存在）：不读 BEAT 臂（给了 B 臂的流就报错），对照臂照常在 21 人上读；
      对照臂过 → DROP_BEAT（视同淘汰，退出码 11），不过 → STOP（10）。输出 beat_status / beat_missing_groups / beat_ckpt_check。
      --trial_persons 只在 --smoke 下可给（只有一组两人的试跑），正式运行不得带。"""
    import numpy as np
    t0 = time.time(); pre = start(A); PS = RS.PS; tpl = arms_of(A); th = thr()['midcheck']
    if A.trial_persons and not A.smoke: raise SystemExit('midchk: --trial_persons only with --smoke')
    P = [p for p in A.trial_persons.split(',') if p] if A.trial_persons else persons21()
    X = sorted({k.rsplit('_', 1)[0] for k in tpl if k.endswith(('_ON', '_OFF'))}); assert X and all(f'{x}_ON' in tpl and f'{x}_OFF' in tpl for x in X), tpl
    a_ = A.control_arm; b_ = A.beat_arm
    # BEAT 臂缺组的判断
    bchk = None; missing = []
    if A.beat_withheld:                                                                     # BEAT 臂读数暂缓，只读对照臂；不哈希 B 的检查点、不读 clB 判定
        if b_ in X or A.beat_ckpt_tpl:
            raise SystemExit('midchk: --beat_withheld reads the control arm only; do not give the BEAT arm or --beat_ckpt_tpl')
    elif A.beat_ckpt_tpl:                                                                   # 各组检查点是否存在
        bav = beat_available(A, (1, 2, 3)); bchk = bav; missing = [k for k, v in bav['groups'].items() if not v['available']]
        if missing and b_ in X: raise SystemExit(f'midchk: the BEAT arm is not available in {missing}; do not read it')
        if not missing and b_ not in X: raise SystemExit('midchk: the BEAT arm is available in all three groups; read the BEAT arm')
    elif b_ not in X and not A.smoke:
        raise SystemExit('midchk: the BEAT arm is not read; give --beat_ckpt_tpl to show which group lacks it')
    beat_status = 'withheld' if A.beat_withheld else ('read' if b_ in X else ('missing_checkpoint' if missing else 'not_read_smoke'))
    # 读任何数值之前：配置与覆盖（退出码 3，不写结果）
    try:
        exp = parse_expect(A.expect_cfg); cfg = check_cfgs(tpl, [(f'{x}_ON', f'{x}_OFF') for x in X], P, exp, np, smoke_ok=A.smoke)
        roles = arm_roles(A, X, cfg, a_, b_)
    except SystemExit as e:
        log('midchk precheck (configuration / roles) failed, nothing written:', e); return 3
    out = dict(kind='R80_S11_MIDCHK', rule=th['rule'], T_ref=th['T_ref'], line=th['line'], persons=P, arms={}, plan='r80.S8.PLAN 90723d58 第 6.3 节；增补 10 第 1、2 节', expect_cfg=exp,
               streams={a: {p: dict(file=c['file'], md5=c['md5'], ckpt=c['ckpt'], kind=c['kind'], production=c['production']) for p, c in v.items()} for a, v in cfg.items()},
               precheck=dict(PASS=True, rule='读任何结果数值之前：配置、角色都过'), roles=roles,
               trial=(dict(persons=P, note='试跑（--smoke --trial_persons）：只验证流程与断言，数值不作任何解读') if A.trial_persons else None),
               beat_status=beat_status, beat_missing_groups=missing, beat_ckpt_check=bchk)
    for x in X:
        o, B, _ = RS.compute(P, (f'{x}_ON', f'{x}_OFF'), ((f'{x}_ON', f'{x}_OFF'),), afile_of(tpl))
        T = {q: PS.summ(B[f'{x}_ON-{x}_OFF__{q}__ddiff']) for q in SEM3}
        bu = {a: {p: bound_union(afile_of(tpl)(p, f'{x}_{a}'), np) for p in P} for a in ('ON', 'OFF')}
        per = {f'{a}/{p}': (v[0] / v[1]) for a, d in bu.items() for p, v in d.items() if v}; nu = sum(v[0] for d in bu.values() for v in d.values() if v); nt = sum(v[1] for d in bu.values() for v in d.values() if v)
        out['arms'][x] = dict(T={q: dict(est=T[q]['est'], ci95=T[q]['ci'], se=T[q]['se']) for q in SEM3}, lower=T['yd']['ci'][0], FAIL=not bool(T['yd']['ci'][0] >= th['line']),
                              n_rows=o['n_rows'], n_events=o['n_events'], paths=o['paths'],
                              redraw_share=dict(pooled={a: (sum(v[0] for v in d.values() if v) / max(sum(v[1] for v in d.values() if v), 1)) for a, d in bu.items()},
                                                pooled_both=(nu / nt if nt else None), max_person=(max(per.values()) if per else None), persons_over_2pct=[k for k, v in per.items() if v > 0.02],
                                                per_person=dict(sorted(per.items())),
                                                note='只描述（方案 6.3 末条）；并集口径（r66_drift），合计 = 该臂全部人的流；切片读数时按来源流全部种子计'))
    # 只描述的补充输出（判定之外；全部主读数算完之后再算，不影响判定所用的数）
    Gm = RS.groups()
    for x in X:
        bg = {}
        for g in (1, 2, 3):
            Pg = [p for p in P if int(Gm[p]) == g]
            if not Pg: continue
            _, Bg, _ = RS.compute(Pg, (f'{x}_ON', f'{x}_OFF'), ((f'{x}_ON', f'{x}_OFF'),), afile_of(tpl))
            bg[f'G{g}'] = dict(persons=Pg, T={q: dict(est=v['est'], ci95=v['ci'], se=v['se']) for q, v in ((q, PS.summ(Bg[f'{x}_ON-{x}_OFF__{q}__ddiff'])) for q in SEM3)})
        bp = {}
        for p in P:
            _, Bp, _ = RS.compute([p], (f'{x}_ON', f'{x}_OFF'), ((f'{x}_ON', f'{x}_OFF'),), afile_of(tpl))
            bp[p] = {q: float(PS.summ(Bp[f'{x}_ON-{x}_OFF__{q}__ddiff'])['est']) for q in SEM3}
        out['arms'][x]['by_group'] = dict(rule='只描述：同一语句在该组 7 人上算（est / 95% 区间 / se），不进判定', groups=bg)
        out['arms'][x]['by_person'] = dict(rule='只描述：同一语句在单人上算的点估计（单人区间无意义，不给），不进判定', persons=bp)
    f = {k: v['FAIL'] for k, v in out['arms'].items()}
    if f[a_]: dec = 'STOP：对照臂（臂 A）不过，整条停下报告（不换配方、不改 γ、不追加训练）'
    elif b_ in f and f[b_]: dec = 'DROP_BEAT：只有 BEAT 臂不过，淘汰 BEAT 臂，以对照臂继续'
    elif beat_status == 'withheld': dec = f'PROCEED_CONTROL：对照臂在 {len(P)} 人上过；BEAT 臂读数按增补 17 第 2 节暂缓（只读对照臂）'
    elif beat_status == 'missing_checkpoint': dec = f'DROP_BEAT：BEAT 臂在 {missing} 缺闭环终态检查点（增补 10 第 2 节），视同淘汰；对照臂在 {len(P)} 人上过，以对照臂继续'
    elif not any(f.values()): dec = 'PROCEED：所读各臂都过，进入 S11.0' + ('' if b_ in f else '（本次没有读 BEAT 臂，冒烟）')
    else: raise SystemExit(f'midchk: undecidable FAIL pattern {f}')
    out['decision'] = dec; out['control_arm'] = a_; out['beat_arm'] = b_; out['beat_arm_read'] = b_ in f
    out['exit_codes'] = dict(STOP=10, precheck_fail_nothing_written=3, coverage_fail_after_writing=4, DROP_BEAT=11, PROCEED=0, PROCEED_CONTROL=0)
    rc = finish(A, out, pre, t0); log('midchk', dec)
    return 10 if dec.startswith('STOP') else 4 if rc == 4 else 11 if dec.startswith('DROP_BEAT') else rc


# ------------------------------------------------------------------ armsel（6.4）
def corr(x, y):
    import numpy as np
    x = np.asarray(x, float) - np.mean(x); y = np.asarray(y, float) - np.mean(y); d = np.sqrt((x ** 2).sum() * (y ** 2).sum()); return float((x * y).sum() / d) if d > 0 else float('nan')


PROBE_ALT = {}                                                                               # (臂, 流名) -> 另一模板（--probe_alt；默认空 = 原行为）


def probe_file(tpl, a, p, k):
    """r79_read_a1.py:57 的命名：BASE / NULL 原名，其余 L_<类>；--name_style r74 时 BASE / AFF / NEG 不带 L_"""
    t, style = tpl[a][:2]
    if (a, k) in PROBE_ALT: t = PROBE_ALT[(a, k)]                                           # 同一时间点的部分流在另一目录（只读引用原路径，不复制）
    if k == 'NULL' and len(tpl[a]) > 2 and tpl[a][2]: return Path(tpl[a][2].format(P=p))                # --null：该臂的关闭语义流另给（旧设计冒烟：r40 FTSFNULL）
    if style == 'r74': nm = f'{k}.npz' if k in ('BASE', 'AFF', 'NEG', 'NULL') else f'L_{k}.npz'
    else: nm = f'{k}.npz' if k in ('BASE', 'NULL') else f'L_{k}.npz'
    return Path(t.format(P=p, X=nm[:-4]))


def armsel_verdict(cr):
    """总判定：M1–M3 都过且 Y1、G1–G6 都过 → established；M1–M3 都过、其余有不过 → vertical_with_cost；否则 not_established"""
    mains = all(cr[k]['PASS'] for k in ('M1', 'M2', 'M3')); rest = all(cr[k]['PASS'] for k in ('Y1', 'G1', 'G2', 'G3', 'G4', 'G5', 'G6'))
    return 'established' if (mains and rest) else ('vertical_with_cost' if mains else 'not_established')


def cmd_armsel(A):
    """6.4 臂选择探针。读任何数值之前完成全部断言——两臂时 --train_json 恰两份、两臂方向（训练 json 或路径字样）、
    BEAT 臂可用（非冒烟两臂时 --beat_ckpt_tpl，所读各组的检查点都须存在）、每条探针流的配置与试跑标记、清单覆盖（探针流、流 json、检查点训练 json、
    注入位置、R61、第二阶段训练 json、真人分片与 ASR 词表）；不过 → 退出码 3、不写结果。写出之后才发现覆盖不全 → 结果保留、退出码 4。
    --trial_persons 只在 --smoke 下可给（试跑人数），各组的核对只对所读人物所在的组做。"""
    import numpy as np
    t0 = time.time(); pre = start(A); D = RS.D; PS = RS.PS; S37 = RS.S37; MEAS = list(RS.MEAS); J8 = [MEAS.index(q) for q in M8]; recid = {}; PER = []; SITE = []; SP = []
    if A.trial_persons and not A.smoke: raise SystemExit('armsel: --trial_persons only with --smoke')
    P = [p for p in A.trial_persons.split(',') if p] if A.trial_persons else persons21()
    GRP = sorted({int(RS.groups()[p]) for p in P})
    tpl = {}
    for s in A.probe:
        k, v = s.split('=', 1); t, _, st = v.partition('@'); tpl[k] = (t, st or 'r75', dict(x.split('=', 1) for x in A.null).get(k))
    PROBE_ALT.clear()
    for s_ in getattr(A, 'probe_alt', []) or []:                                            # --probe_alt 臂=流名,流名,...=模板
        a_, ks_, t_ = s_.split('=', 2)
        for k_ in ks_.split(','): PROBE_ALT[(a_, k_)] = t_
    ARMS = ('exp', 'ctrl') if not A.only_m12 else ('exp',); assert all(a in tpl for a in ARMS), tpl
    HAS = dict(exp=A.exp_ckpt_has, ctrl=A.ctrl_ckpt_has)
    def want_role(a): return ('beat' if a.startswith('exp') else 'control') if not A.only_m12 else A.exp_role
    def pre_fail(msg):
        log('armsel precheck failed, nothing written:', msg); return 3
    if not all(HAS[a] for a in ARMS): return pre_fail('--exp_ckpt_has / --ctrl_ckpt_has are required (the arm direction must be asserted)')
    ftj = dict(x.split('=', 1) for x in getattr(A, 'ft_json', []) or [])
    if not A.only_m12 and len(A.train_json) != 2: return pre_fail(f'two arms need exactly two --train_json templates (exp, ctrl); got {len(A.train_json)}')
    need = [Path(A.real61)]; tjs = {}
    if not A.only_m12 and A.train_json:
        for i, a in enumerate(('exp', 'ctrl')):
            for g in GRP:
                tj = Path(A.train_json[i].format(g=g, stage=A.stage2_tag)); tjs[(a, g)] = tj; need.append(tj)
                if A.role_by in ('json', 'chain'):
                    r_ = ckpt_role(tj); want = 'beat' if a == 'exp' else 'control'
                    if r_ != want: return pre_fail(f'--train_json for {a} ({tj}) is role {r_}, expected {want} (training json s9.beat)')
    bav = None
    if not A.only_m12 and (A.beat_ckpt_tpl or not A.smoke):                                 # BEAT 臂可用的认定（检查点文件存在）
        if not A.beat_ckpt_tpl: return pre_fail('two-arm armsel needs --beat_ckpt_tpl (BEAT arm availability)')
        try: bav = beat_available(A, GRP)
        except SystemExit as e: return pre_fail(str(e))
        nav = [k for k, v in bav['groups'].items() if not v['available']]
        if nav: return pre_fail(f'the BEAT arm is not available in {nav}: armsel does not run')
    rolerec = {}; SRC = {}; bad = []; files = {}
    ftjs = {}
    for a, t_ in ftj.items():
        for p in P:
            for st_ in ('ol', 'cl'):
                f_ = Path(t_.format(P=p, stage=st_)); ftjs[(a, p, st_)] = f_; need.append(f_)
    for p in P:
        need.append(Path(A.sites_dir) / f'{p}.json')
        for a in ARMS:
            for k in ['BASE', 'NULL'] + CATS:
                f = probe_file(tpl, a, p, k); files[(a, p, k)] = f; need += [f] + [y for y in (f.with_suffix('.json'), f.with_suffix('.bound.npz')) if y.exists()]
                c = stream_cfg(f, np)
                if c is None: bad.append((str(f), 'no stream json')); continue
                SRC.setdefault(a, {})[f'{p}/{k}'] = dict(file=c['file'], md5=c['md5'], ckpt=c['ckpt'], kind=c['kind'], production=c['production'], smoke=c['smoke'])
                if smoke_refused(c, A): bad.append((str(f), 'smoke stream without --smoke'))
                if not c['ckpt']: bad.append((str(f), 'stream records no checkpoint'))
                want = dict(semnull=(k == 'NULL'))
                if c['kind'] == 's11': want.update(inject=(None if k in ('BASE', 'NULL') else k), seeds=[0], nd=4, bounds='none', gamma_s=float(A.gamma[0]), gamma_a=float(A.gamma[1]),
                                                   **({'production': True} if not A.smoke else {}))
                if A.role_by == 'json':
                    want_r = want_role(a)
                    got_r = sorted({ckpt_role(v) for v in c['ckpt'].values()}); rolerec.setdefault(a, set()).update(got_r)
                    if got_r != [want_r]: bad.append((str(f), f'role {got_r}, expected {want_r}'))
                    need += [Path(str(v)).with_suffix('.json') for v in c['ckpt'].values()]
                elif A.role_by == 'chain':                                                  # 微调后检查点沿 s9.init_file 上溯到预训练闭环检查点
                    want_r = want_role(a); got_r = []
                    for v in c['ckpt'].values():
                        r_, seen_ = ckpt_role_chain(v, hops_required=0, group=RS.groups()[p])
                        got_r.append(r_); need += seen_
                    got_r = sorted(set(got_r)); rolerec.setdefault(a, set()).update(got_r)
                    if got_r != [want_r]: bad.append((str(f), f'role (chain) {got_r}, expected {want_r}'))
                has = HAS[a]
                if not (c['ckpt'] and all(has in str(v) for v in c['ckpt'].values())): bad.append((str(f), f'checkpoints {c["ckpt"]} do not contain {has!r}'))
                bd = {kk: (c.get(kk), v) for kk, v in want.items() if c.get(kk) != v}
                if bd: bad.append((str(f), f'configuration differs {bd}'))
                if c['kind'] == 's11' and c['units'] != A.units: bad.append((str(f), f'units {c["units"]} != {A.units}'))
    if bad: return pre_fail(f'{len(bad)} probe-stream problems: {bad[:4]}')
    ftr = {}                                                                                # 微调训练 json 抄录（只描述），在读流数值之前
    for (a, p_, st_), f_ in ftjs.items():
        jj = json.load(open(f_)); cv = jj.get('curve') or []
        ftr.setdefault(a, {}).setdefault(p_, {})[st_] = dict(file=str(f_), md5=fmd5(f_), group=f'G{RS.groups()[p_]}', best_step=jj.get('best_step'), steps=jj.get('steps'),
                                                             val_best=jj.get('val_best'), val_at_best=jj.get('val_at_best'), finite=jj.get('finite'),
                                                             first_record_point=(cv[0] if cv else None), last_record_point=(cv[-1] if cv else None),
                                                             first_point_note='“微调前”取验证曲线的第一个记录点（不是第 0 步）',
                                                             att_at_best=((jj.get('val_at_best') or {}).get('att') if isinstance(jj.get('val_at_best'), dict) else None),
                                                             r82=jj.get('r82', {}).get('freeze_attr_path') if isinstance(jj.get('r82'), dict) else None,
                                                             other={k_: jj.get(k_) for k_ in ('val_final', 'cl_val', 'val_cl', 'cl_final') if k_ in jj})
    # ---- 读数（数值）
    REALX = []; X = {a: {k: [] for k in ['BASE', 'NULL'] + CATS} for a in ARMS}; chk = {a: dict(fallbacks=0, illegal=0, not_ok=0, n_streams=0, nonfinite=0) for a in ARMS}
    def X_of(f, rows, T):
        z = np.load(f); rot = z['rot']; off = z['off']; assert list(np.diff(off)) == T
        return np.stack([D.both([rot[d, off[i]:off[i + 1]] for i in range(len(T))], rows.rows_list) for d in range(rot.shape[0])])[..., J8]      # [paths, R, 8]
    for p in P:                                                                             # 路径取 --probe 模板
        sp = D.S40.person_spans(p, 'test', recid); rows = S37.Rows(sp); S = json.load(open(Path(A.sites_dir) / f'{p}.json')); assert S['n_rows'] == int(rows.R); T = [int(x['n']) for x in sp]
        for a in ARMS:
            for k in X[a]:
                f = files[(a, p, k)]; X[a][k].append(X_of(f, rows, T)); js = json.load(open(f.with_suffix('.json')))
                c = chk[a]; c['fallbacks'] += int(js['fallbacks']); c['illegal'] += int(js['illegal']); c['not_ok'] += int(not js.get('G_GEN40', js.get('G_GEN', False))); c['n_streams'] += 1
        REALX.append(np.asarray(D.both([x['rot'] for x in sp], rows.rows_list))[:, J8])                    # 8.7 的真人普通词水平
        m = np.zeros(int(rows.R), bool); m[np.asarray(S['rows'], int)] = True; SITE.append(m); PER += [P.index(p)] * int(rows.R); SP += sp; log(p, round(time.time() - t0, 1))
    X = {a: {k: np.concatenate(v, axis=1) for k, v in X[a].items()} for a in ARMS}; REALX = np.concatenate(REALX)
    for a in ARMS: chk[a]['nonfinite'] = int(sum((~np.isfinite(v)).sum() for v in X[a].values()))
    rows = S37.Rows(SP); per = np.asarray(PER); site = np.concatenate(SITE); boot = PS.Boot(per); W1 = boot.W1; pidx = boot.vix(per); nP = len(boot.U); ctrl = ~rows.cats.any(1); assert ctrl[site].all()
    n_ = np.bincount(pidx[site], minlength=nP).astype(float); den = np.maximum(W1 @ n_, 1e-12)
    def reps_dx(dx):
        return np.stack([(W1 @ np.bincount(pidx[site], weights=dx[site, j], minlength=nP)) / den for j in range(len(M8))])
    def summ(r): return dict(est=float(r[0]), ci=[float(np.percentile(r[1:], 2.5)), float(np.percentile(r[1:], 97.5))])
    REAL = json.load(open(A.real61))['O']['raw']; real = np.array([[REAL[c]['per'][q]['est'] for q in M8] for c in CATS])          # --real61（原写死 F_REAL61）
    i16 = [i for i, c in enumerate(CATS) if c != 'AFF']
    def block(a):                                                                          # 含设计的 16 类相关
        REP = np.stack([reps_dx(X[a][c].mean(0) - X[a]['BASE'].mean(0)) for c in CATS]); est = REP[..., 0]; lo = np.percentile(REP[..., 1:], 2.5, axis=2); hi = np.percentile(REP[..., 1:], 97.5, axis=2)
        cr = {}; cr16 = {}
        for j, q in enumerate(M8):
            rb = np.array([corr(REP[:, j, b], real[:, j]) for b in range(1, W1.shape[0])]); cr[q] = dict(r=corr(est[:, j], real[:, j]), ci=[float(np.percentile(rb, 2.5)), float(np.percentile(rb, 97.5))])
            rb16 = np.array([corr(REP[i16, j, b], real[i16, j]) for b in range(1, W1.shape[0])]); cr16[q] = dict(r=corr(est[i16, j], real[i16, j]), ci=[float(np.percentile(rb16, 2.5)), float(np.percentile(rb16, 97.5))])
        return dict(corr=cr, corr16_noAFF=cr16, effects={c: {q: dict(est=float(est[i, j]), ci=[float(lo[i, j]), float(hi[i, j])]) for j, q in enumerate(M8)} for i, c in enumerate(CATS)})
    out = dict(arm_roles=dict(role_by=A.role_by, exp_ckpt_has=A.exp_ckpt_has, ctrl_ckpt_has=A.ctrl_ckpt_has, json_roles={k: sorted(v) for k, v in rolerec.items()}, beat_available=bav),
               precheck=dict(PASS=True, n_files=len(set(map(str, need))), rule='读任何数值之前：方向、BEAT 臂可用、配置、试跑标记、清单覆盖都过'),
               trial=(dict(persons=P, groups=GRP, note='试跑（--smoke --trial_persons）：只验证流程与断言，数值不作任何解读') if A.trial_persons else None),
               streams=SRC, kind='R80_S11_ARMSEL', plan='r80.S8.PLAN 90723d58 第 6.4 节；判据 = r79.PLAN 第 5 节（一字不改），G4 按增补 5 第 1 节在 16 类上判',
               note='新链上的判定，阈值沿用 r79', n_persons=len(P), persons=P, n_sites=int(site.sum()), quantities=list(M8), cats=CATS, gen_checks=chk, probe=dict((k, list(v)) for k, v in tpl.items()),
               real={c: {q: float(real[i, j]) for j, q in enumerate(M8)} for i, c in enumerate(CATS)})
    for a in ARMS: out[a] = block(a)
    E = out['exp']['effects']; jx = {q: M8.index(q) for q in M8}; eN, kN = rows.masks('NEG'); clean = lambda d_: {k_: v_ for k_, v_ in d_.items() if k_ != 'bs'}
    nat = {a: {q: clean(PS.delta_diff(X[a]['BASE'][..., jx[q]], X[a]['NULL'][..., jx[q]], eN, kN, rows.strata, per, boot)) for q in ('shake', 'vy', 'vp', 'nod')} for a in ARMS}
    cm = ctrl & ~site; lev = {a: {q: float(X[a]['BASE'][..., jx[q]].mean(0)[cm].mean()) for q in M8} for a in ARMS}
    out['natural_neg_on_minus_off'] = nat; out['control_word_levels'] = lev
    out['control_word_levels_real'] = {q: float(REALX[cm, j].mean()) for j, q in enumerate(M8)}                                     # real 列
    cr = {}
    cr['M1'] = dict(value=E['AFF']['vp'], PASS=bool(E['AFF']['vp']['est'] > 0 and E['AFF']['vp']['ci'][0] > 0))
    cr['M2'] = dict(value=E['AFF']['nod'], PASS=bool(E['AFF']['nod']['est'] > 0 and E['AFF']['nod']['ci'][0] > 0))
    cr['magnitude_note'] = dict(vp_est=E['AFF']['vp']['est'], small=bool(E['AFF']['vp']['est'] < 0.3), text='俯仰点估计 < 0.3 度/秒 → 写“方向成立、量级很小”')
    if A.only_m12:
        cr['verdict'] = 'M1_M2_hold' if (cr['M1']['PASS'] and cr['M2']['PASS']) else 'M1_M2_not_both'
    else:
        Cc = out['ctrl']['effects']
        dd = reps_dx((X['exp']['AFF'].mean(0) - X['exp']['BASE'].mean(0)) - (X['ctrl']['AFF'].mean(0) - X['ctrl']['BASE'].mean(0)))
        out['arm_diff_AFF'] = {q: summ(dd[j]) for j, q in enumerate(M8)}
        tr = {}
        for a in (ARMS if tjs else ()):
            tr[a] = {}
            for g in GRP:
                jj = json.load(open(tjs[(a, g)])); tr[a][f'G{g}'] = dict(stage2_best_step=int(jj['best_step']), stage2_steps=int(jj['steps']), stage2_val_best=float(jj['val_best']),
                                                                       stage2_val_at_best=jj.get('val_at_best'), file=str(tjs[(a, g)]))
        out['training'] = tr
        if ftr: out['training_ft'] = ftr
        cr['M3'] = dict(value=out['arm_diff_AFF']['vp'], PASS=bool(out['arm_diff_AFF']['vp']['ci'][0] > 0))
        cr['Y1'] = dict(exp=E['AFF']['vy']['est'], ctrl=Cc['AFF']['vy']['est'], ratio=E['AFF']['vy']['est'] / Cc['AFF']['vy']['est'] if Cc['AFF']['vy']['est'] != 0 else None,
                        PASS=bool(E['AFF']['vy']['est'] <= 0.75 * Cc['AFF']['vy']['est']), shake_ratio=(E['AFF']['shake']['est'] / Cc['AFF']['shake']['est'] if Cc['AFF']['shake']['est'] != 0 else None))
        cr['G1'] = dict(vy=[E['NEG']['vy']['est'], Cc['NEG']['vy']['est']], shake=[E['NEG']['shake']['est'], Cc['NEG']['shake']['est']],
                        PASS=bool(E['NEG']['vy']['est'] >= 0.85 * Cc['NEG']['vy']['est'] and E['NEG']['shake']['est'] >= 0.80 * Cc['NEG']['shake']['est']))
        cr['G2'] = dict(exp=nat['exp']['shake'], ctrl=nat['ctrl']['shake'], PASS=bool(nat['exp']['shake']['ci'][0] > 0 and nat['exp']['shake']['est'] >= 0.75 * nat['ctrl']['shake']['est']))
        cr['G3'] = dict(exp={q: lev['exp'][q] for q in ('nod', 'shake', 'vp', 'vy')}, ctrl={q: lev['ctrl'][q] for q in ('nod', 'shake', 'vp', 'vy')},
                        PASS=bool(lev['exp']['nod'] <= lev['ctrl']['nod'] + 0.03 and lev['exp']['shake'] <= lev['ctrl']['shake'] + 0.03 and all(abs(lev['exp'][q] - lev['ctrl'][q]) <= 0.10 * abs(lev['ctrl'][q]) for q in ('vp', 'vy'))))
        g16 = out['exp']['corr16_noAFF']; g17 = out['exp']['corr']
        cr['G4'] = dict(yd_r16=g16['yd']['r'], vy_r16=g16['vy']['r'], yd_r17=g17['yd']['r'], vy_r17=g17['vy']['r'], rule='增补 5 第 1 节：除肯定外 16 类、≥ 0.8；17 类并列',
                        PASS=bool(g16['yd']['r'] >= 0.8 and g16['vy']['r'] >= 0.8), PASS_17class_reported=bool(g17['yd']['r'] >= 0.8 and g17['vy']['r'] >= 0.8))
        cr['G5'] = dict(exp=chk['exp'], ctrl=chk['ctrl'], PASS=bool(all(chk[a]['fallbacks'] == 0 and chk[a]['illegal'] == 0 and chk[a]['not_ok'] == 0 and chk[a]['nonfinite'] == 0 for a in ARMS)))
        g6 = {f'G{g}': [tr['exp'][f'G{g}']['stage2_val_best'], tr['ctrl'][f'G{g}']['stage2_val_best']] for g in GRP}
        cr['G6'] = dict(stage2_val_best_exp_ctrl=g6, PASS=bool(all(e <= 1.01 * c for e, c in g6.values())))
        cr['verdict'] = armsel_verdict(cr)
    out['criteria'] = cr
    rc = finish(A, out, pre, t0); log('armsel', cr.get('verdict')); return rc


# ------------------------------------------------------------------ units（S11.1b）与普通词处水平
def ordinary_levels(PP, P, arms, o):
    """普通词行（NEG 掩码的对照行）的五个量：真人 = compute 的 real_control_mean；生成臂 = XG[a][..., j].mean(0)[ctrl].mean()（另写的语句，非照抄）"""
    import numpy as np
    pl = CT.pooled(PP, P); e, k = CT.masks(pl['cats'], 'NEG'); ctrl = np.asarray(k, bool) & ~np.asarray(e, bool); MI = {m: i for i, m in enumerate(RS.MEAS)}; out = dict(n_ctrl_rows=int(ctrl.sum()), q={})
    for q in OW5 + ('vt',):
        j = MI[q]; real = float(pl['Xr'][ctrl, j].mean()); assert real == o['readings'][q]['real_control_mean'], (q, 'pooled rows differ from compute()')
        out['q'][q] = dict(real=real, **{a: float(pl['XG'][a][..., j].mean(0)[ctrl].mean()) for a in arms})
    return out, pl


def cmd_units(A):
    t0 = time.time(); pre = start(A); PS = RS.PS; tpl = arms_of(A); P = pick_persons(A)
    X = [x for x in A.models.split(',') if x]; arms = tuple(a for x in X for a in (f'{x}_ON', f'{x}_OFF')); assert all(a in tpl for a in arms), (arms, tpl)
    import numpy as np
    exp = parse_expect(A.expect_cfg); cfg = check_cfgs(tpl, [(f'{x}_ON', f'{x}_OFF') for x in X], P, exp, np, smoke_ok=A.smoke)
    o, B, PP = RS.compute(P, arms, tuple((f'{x}_ON', f'{x}_OFF') for x in X), afile_of(tpl), per_arms=arms)
    out = dict(expect_cfg=exp, units_by_model={x: sorted({c['units'] for c in cfg[f'{x}_ON'].values()}) for x in X},
               streams={a: {p: dict(file=c['file'], md5=c['md5'], ckpt=c['ckpt']) for p, c in v.items()} for a, v in cfg.items()}, kind='R80_S11_UNITS', descriptive=True, plan='方案 7 节 S11.1b + 增补 1 第 2.1 条（三臂）；只描述、不进任何判据', persons=P, models=X, n_rows=o['n_rows'], n_events=o['n_events'], paths=o['paths'], sem={})
    for m in SEM3:
        r = o['readings'][m]; out['sem'][m] = dict(real=r['real'], arms={a: dict(delta=r[a]['delta'], rho=r[a]['rho']) for a in arms}, T={x: r[f'{x}_ON-{x}_OFF'] for x in X})
    if A.ref_pairs:
        out['diffs'] = {}
        for pr in A.ref_pairs.split(','):
            x, y = pr.split('-'); out['diffs'][pr] = {m: dict(T=CT.rsum(B[f'{x}_ON-{x}_OFF__{m}__ddiff'] - B[f'{y}_ON-{y}_OFF__{m}__ddiff']), rho=CT.rsum(B[f'{x}_ON__{m}__rho'] - B[f'{y}_ON__{m}__rho'])) for m in SEM3}
    out['ordinary_words'], _ = ordinary_levels(PP, P, arms, o)
    out['note_magnitude_style'] = '增补 1 第 2.1 条的“幅度风格”由 read_more.py style 承担（r66_style 原样调用），不在本输出里'
    return finish(A, out, pre, t0)


# ------------------------------------------------------------------ axes（8.9）
def trans_arm(PP, P, beta, tf, arm, src, T6, T5):
    """平移三轴，一个生成臂：src = 'tr' / 'tr_zero_res'（新入口存盘值）或 'recon'（样例残差取零的还原，
    = r45_trans2.py:78-95，第 92 行的 allclose 改为记录最大偏差）。-> X [paths, R, 3], meta"""
    import numpy as np
    XG = []; dev = 0.0; ns = 0
    for p in P:
        rows = PP[p]['rows']; d = pickle.load(open(Path(REAL_SHARDS_RUN[0]) / f'{p}.pkl', 'rb')); ss = [s for s in d['spans'] if s['role'] == 'test' and int(s['nseg']) >= 17]; Tn = [int(s['n']) for s in ss]
        z = np.load(tf(p, arm)); off = z['off']; assert list(np.diff(off)) == Tn; per_path = []
        if src in ('tr', 'tr_zero_res'):
            assert src in z.files, (p, arm, src, 'not stored')
            assert z[src].shape == z['rot'].shape and np.isfinite(z[src]).all(), (p, arm, src, 'shape / finite')     # 对齐：与转动同形、有限（起点不变量由 G-TRSAVE 判）
            ns += int(z[src].shape[0]) * len(Tn)
            for dd in range(z[src].shape[0]): per_path.append(T5.tstats([np.asarray(z[src][dd, off[i]:off[i + 1]], np.float64) for i in range(len(Tn))], rows.rows_list))
        else:
            rot = z['rot']
            for dd in range(rot.shape[0]):
                trs = []
                for i in range(len(Tn)):
                    m = (z['tok_k'] == dd) & (z['tok_span'] == i); tt = z['tok_t'][m]; du = z['tok_dur'][m]; P0 = z['tok_pose'][m]
                    assert m.any() and tt[0] == 0 and np.all(np.diff(tt) == du[:-1]), (p, arm, dd, i)
                    dev = max(dev, float(np.abs(P0[0, :3] - rot[dd, off[i]]).max())); ns += 1
                    assert np.allclose(P0[0, :3], rot[dd, off[i]], atol=1e-4), (p, arm, dd, i, 'stream start rotation vs token start pose')   # r45_trans2.py:92（判，不只记录）
                    sq = T5.tr_from(tt, du, P0, z['tok_fine'][m], Tn[i]); trs.append(T6.t1_zero(sq, rot[dd, off[i]:off[i + 1]], tt, du, beta))
                per_path.append(T5.tstats(trs, rows.rows_list))
        XG.append(np.stack(per_path))
    return np.concatenate(XG, axis=1), dict(src=src, start_rot_vs_tok_pose_maxabs=dev, n_streams=ns)


def trans_real(PP, P, beta, T6, T5):
    """真人跟踪与真人 T1 零残差（= r45_trans2.py:80-86）"""
    import numpy as np
    XR, XS = [], []
    for p in P:
        rows = PP[p]['rows']; d = pickle.load(open(Path(REAL_SHARDS_RUN[0]) / f'{p}.pkl', 'rb')); ss = [s for s in d['spans'] if s['role'] == 'test' and int(s['nseg']) >= 17]; TRr = []; TRs = []
        sp = RS.S40.person_spans(p, 'test', {}); assert len(ss) == len(sp), (p, 'shard pieces vs readout rows')                           # r45_trans2.py:80
        for s, x in zip(ss, sp):
            Pz = np.asarray(s['frames']['pose']); sg = s['segs']; st = np.asarray(sg['s']).astype(int); du = np.asarray(sg['dur']).astype(int)
            assert s['unit'] == x['unit'] and len(Pz) == int(x['n']) and np.array_equal(np.asarray(Pz[:, :3], np.float32), x['rot']), (p, s['unit'], 'piece alignment')   # r45_trans2.py:82
            assert st[0] == 0 and np.all(np.diff(st) == du[:-1])
            seg = T5.tr_from(st, du, Pz[st], np.asarray(sg['fine']), len(Pz)); TRr.append(np.asarray(Pz[:, 3:6], float))
            TRs.append(T6.t1_zero(seg, np.asarray(Pz[:, :3], np.float32), st, du, beta))
        XR.append(T5.tstats(TRr, rows.rows_list)); XS.append(T5.tstats(TRs, rows.rows_list))
    return np.concatenate(XR), np.concatenate(XS)


def not_reproduced(real_d, diff_d):
    """真人 Δ 的 95% 区间不含 0，而新模型打开减关闭之差的 95% 区间含 0 或符号相反 → 未复现；真人区间含 0 → 只列不解读"""
    lo, hi = real_d['ci']; dl, dh = diff_d['ci']
    if lo <= 0 <= hi: return 'real_ci_contains_0 (listed, not interpreted)'
    sgn = 1 if real_d['est'] > 0 else -1
    if (dl <= 0 <= dh) or (sgn * diff_d['est'] < 0): return 'NOT_REPRODUCED'
    return 'reproduced'


def cmd_axes(A):
    import numpy as np
    t0 = time.time(); pre = start(A); PS = RS.PS; tpl = arms_of(A); P = pick_persons(A); af = afile_of(tpl); REAL_SHARDS_RUN[0] = str(A.real_shards)
    NEW, RB = A.new, A.rb; methods = [m for m in RS.HARD22 if m in tpl]
    cfg = check_cfgs(tpl, [(f'{NEW}_ON', f'{NEW}_OFF')], P, parse_expect(A.expect_cfg), np, smoke_ok=A.smoke); cfg.update(check_cfgs(tpl, [(f'{RB}_ON', f'{RB}_OFF')], P, parse_expect(A.rb_cfg), np, smoke_ok=A.smoke))
    if A.probe_new:                                                                         # 读数之前核探针流的试跑标记
        sm = [str(Path(A.probe_new.format(P=p, X=x))) for p in persons21() if p in P for x in ('BASE', 'L_AFF') if smoke_refused(stream_cfg(Path(A.probe_new.format(P=p, X=x)), np), A)]
        if sm: raise SystemExit(f'axes: smoke probe streams without --smoke: {sm[:4]}')
    arms = (f'{NEW}_ON', f'{NEW}_OFF', f'{RB}_ON', f'{RB}_OFF') + tuple(methods)
    o, B, PP = RS.compute(P, arms, ((f'{NEW}_ON', f'{NEW}_OFF'), (f'{RB}_ON', f'{RB}_OFF')), af, per_arms=arms)
    pl = CT.pooled(PP, P); boot = PS.Boot(pl['per']); MI = {m: i for i, m in enumerate(RS.MEAS)}; cl_ = lambda dd: {a: b for a, b in dd.items() if a != 'bs'}
    chk = RS.bitwise(PS.delta(pl['Xr'][:, MI['vy']], *CT.masks(pl['cats'], 'NEG'), pl['strata'], pl['per'], boot)['bs'], B['REAL__vy__delta'])
    KD = None
    if 'kdtalker' in tpl:
        Pkd = [p for p in P if RS.method_present(p, 'kdtalker')]; _, _, PPk = RS.compute(Pkd, ('kdtalker',), (), af, per_arms=('kdtalker',)); plk = CT.pooled(PPk, Pkd)
        KD = dict(pl=plk, boot=PS.Boot(plk['per']), persons=Pkd)
    out = dict(streams={a: {p: dict(file=c['file'], md5=c['md5'], ckpt=c['ckpt'], production=c['production']) for p, c in v.items()} for a, v in cfg.items()}, kind='R80_S11_AXES', plan='r80.S8.PLAN 90723d58 第 8.9 节（必报；侧倾与三个平移只描述）', persons=P, new=NEW, rb=RB, methods=methods, pooled_matches_compute=bool(chk),
               boot='PS.Boot(per) 种子 0、B 2000，未校正 95%', occasions={}, not_reproduced=[])
    from gtlib.gen import r45_trans2 as T6                                                   # noqa: E402
    T5 = T6.T5; beta = np.load(C11.J / 'sg/p3d/diag/out/ref_fit.npz')['beta']; assert beta.shape == (28, 3)
    Xtr, Xts = trans_real(PP, P, beta, T6, T5); TRN = {}; tmeta = {}
    srcs = {f'{NEW}_ON': A.new_trans, f'{NEW}_OFF': A.new_trans, f'{RB}_ON': 'recon', f'{RB}_OFF': 'recon'}
    for a, s in srcs.items():
        for s_ in (s.split('+')):
            TRN[f'{a}|{s_}'], tmeta[f'{a}|{s_}'] = trans_arm(PP, P, beta, af, a, s_, T6, T5)
    QT = list(T5.QT[:3])
    for c in ('NEG', 'AFF', 'CONTR'):
        e_, k_ = CT.masks(pl['cats'], c); oc = dict(n_events=int(e_.sum()), rot={}, trans={})
        for q in ('vp', 'vy', 'vr'):
            j = MI[q]; xr = pl['Xr'][:, j]; r = dict(real=cl_(PS.delta(xr, e_, k_, pl['strata'], pl['per'], boot)))
            for a in arms:
                xg = pl['XG'][a][..., j]; r[a] = dict(delta=cl_(PS.delta(xg, e_, k_, pl['strata'], pl['per'], boot)), rho=cl_(PS.rho(xg, xr, e_, k_, pl['strata'], pl['per'], boot)))
            for x in (NEW, RB): r[f'{x}_ON-{x}_OFF'] = cl_(PS.delta_diff(pl['XG'][f'{x}_ON'][..., j], pl['XG'][f'{x}_OFF'][..., j], e_, k_, pl['strata'], pl['per'], boot))
            oc['rot'][q] = r
            if c in ('NEG', 'CONTR'):
                v = not_reproduced(r['real'], r[f'{NEW}_ON-{NEW}_OFF'])
                if v == 'NOT_REPRODUCED': out['not_reproduced'].append(f'{c}/{q}/on-off')
        for jq, q in enumerate(QT):
            r = dict(real=cl_(PS.delta(Xtr[:, jq], e_, k_, pl['strata'], pl['per'], boot)), realt1=cl_(PS.delta(Xts[:, jq], e_, k_, pl['strata'], pl['per'], boot)))
            for key, Xg in TRN.items(): r[key] = cl_(PS.delta(Xg[..., jq], e_, k_, pl['strata'], pl['per'], boot))
            for x, s in ((NEW, A.new_trans), (RB, 'recon')):
                for s_ in s.split('+'):
                    r[f'{x}_ON-{x}_OFF|{s_}'] = cl_(PS.delta_diff(TRN[f'{x}_ON|{s_}'][..., jq], TRN[f'{x}_OFF|{s_}'][..., jq], e_, k_, pl['strata'], pl['per'], boot))
            oc['trans'][q] = r
            if c in ('NEG', 'CONTR'):
                for s_ in A.new_trans.split('+'):
                    v = not_reproduced(r['real'], r[f'{NEW}_ON-{NEW}_OFF|{s_}'])
                    if v == 'NOT_REPRODUCED': out['not_reproduced'].append(f'{c}/{q}/on-off/{s_}')
        if KD is not None:                                                                  # 8.9 方法列的 KDTalker（它有流的 21 人单独一次）
            e2, k2 = CT.masks(KD['pl']['cats'], c)
            for q in ('vp', 'vy', 'vr'):
                j = MI[q]; xr2 = KD['pl']['Xr'][:, j]; xg2 = KD['pl']['XG']['kdtalker'][..., j]
                oc['rot'][q]['kdtalker_21'] = dict(real=cl_(PS.delta(xr2, e2, k2, KD['pl']['strata'], KD['pl']['per'], KD['boot'])), delta=cl_(PS.delta(xg2, e2, k2, KD['pl']['strata'], KD['pl']['per'], KD['boot'])),
                                                   rho=cl_(PS.rho(xg2, xr2, e2, k2, KD['pl']['strata'], KD['pl']['per'], KD['boot'])))
        out['occasions'][f'{c}_real_window'] = oc
    out['trans_meta'] = tmeta; out['trans_rule'] = ('新模型：流文件里存的 tr（完整 T1，含参照说话人样例残差）与 tr_zero_res；RB：r45_trans2 语句的零残差还原（r66 流没存库行号）；'
                                                    '新 − RB 以零残差对零残差为准，完整 T1 只与真人并列；方法流没有平移')
    if A.probe_new:                                                                         # 肯定注入探针（AFF − BASE），r79 读数的统计
        out['occasions']['AFF_probe'] = probe_axes(A, [p for p in persons21() if p in P], T6, T5, beta)   # 所读人里的组内人
    rc = finish(A, out, pre, t0); log('axes not reproduced', out['not_reproduced']); return rc


def probe_axes(A, P, T6, T5, beta):
    """肯定注入探针（AFF − BASE）：注入处配对差先对路径平均、按人聚类重抽 2000、未校正 95%；
    转动三轴取 r45_dims 的 vp / vy / vr，平移取存盘 tr（新）或零残差还原（RB 探针流）"""
    import numpy as np
    D = RS.D; PS = RS.PS; S37 = RS.S37; MEAS = list(RS.MEAS); JR = [MEAS.index(q) for q in ('vp', 'vy', 'vr')]; recid = {}; PER = []; SITE = []; SP = []
    arms = {'new': (A.probe_new, 'L_AFF')}; arms.update({'old_design_r40': (A.probe_old, 'AFF')} if A.probe_old else {})      # 旧设计（r40 逐人微调，r74 探针流），不是 RB
    X = {a: {k: [] for k in ('BASE', 'AFF')} for a in arms}; XT = {a: {k: [] for k in ('BASE', 'AFF')} for a in arms}
    XT0 = {k: [] for k in ('BASE', 'AFF')}; cfgrec = {}                                     # 新模型另列 tr_zero_res；核探针流配置
    for p in P:
        sp = D.S40.person_spans(p, 'test', recid); rows = S37.Rows(sp); S = json.load(open(Path(A.sites_dir) / f'{p}.json')); assert S['n_rows'] == int(rows.R); T = [int(x['n']) for x in sp]
        for a, (t, affname) in arms.items():
            for k in ('BASE', 'AFF'):
                f = Path(t.format(P=p, X=('BASE' if k == 'BASE' else affname))); z = np.load(f); rot = z['rot']; off = z['off']; assert list(np.diff(off)) == T
                c = stream_cfg(f, np); cfgrec.setdefault(a, {})[f'{p}/{k}'] = (None if c is None else dict(file=c['file'], md5=c['md5'], kind=c['kind'], ckpt=c['ckpt'], production=c['production']))
                if a == 'new':
                    if c is None or c['kind'] != 's11': raise SystemExit(f'probe_axes: {f} is not a stream of synthesize_motion.py')
                    want = dict(semnull=False, inject=(None if k == 'BASE' else 'AFF'), seeds=[0], nd=4, bounds='none', gamma_s=3.0, gamma_a=1.5, **({'production': True} if not A.smoke else {}))
                    bad = {kk: (c.get(kk), v) for kk, v in want.items() if c.get(kk) != v}
                    if bad: raise SystemExit(f'probe_axes: probe stream {f} configuration differs: {bad}')
                    if 'tr_zero_res' in z.files: XT0[k].append(np.stack([T5.tstats([np.asarray(z['tr_zero_res'][d, off[i]:off[i + 1]], np.float64) for i in range(len(T))], rows.rows_list)
                                                                          for d in range(rot.shape[0])])[..., :3])
                X[a][k].append(np.stack([D.both([rot[d, off[i]:off[i + 1]] for i in range(len(T))], rows.rows_list) for d in range(rot.shape[0])])[..., JR])
                if 'tr' in z.files: trs = [[np.asarray(z['tr'][d, off[i]:off[i + 1]], np.float64) for i in range(len(T))] for d in range(rot.shape[0])]
                else:
                    trs = []
                    for d in range(rot.shape[0]):
                        tl = []
                        for i in range(len(T)):
                            m = (z['tok_k'] == d) & (z['tok_span'] == i); tt = z['tok_t'][m]; du = z['tok_dur'][m]
                            tl.append(T6.t1_zero(T5.tr_from(tt, du, z['tok_pose'][m], z['tok_fine'][m], T[i]), rot[d, off[i]:off[i + 1]], tt, du, beta))
                        trs.append(tl)
                XT[a][k].append(np.stack([T5.tstats(tl, rows.rows_list) for tl in trs])[..., :3])
        m = np.zeros(int(rows.R), bool); m[np.asarray(S['rows'], int)] = True; SITE.append(m); PER += [P.index(p)] * int(rows.R); SP += sp
    rows = S37.Rows(SP); per = np.asarray(PER); site = np.concatenate(SITE); boot = PS.Boot(per); W1 = boot.W1; pidx = boot.vix(per); nP = len(boot.U)
    n_ = np.bincount(pidx[site], minlength=nP).astype(float); den = np.maximum(W1 @ n_, 1e-12)
    rep = lambda dx: (W1 @ np.bincount(pidx[site], weights=dx[site], minlength=nP)) / den
    summ = lambda r: dict(est=float(r[0]), ci=[float(np.percentile(r[1:], 2.5)), float(np.percentile(r[1:], 97.5))])
    out = dict(n_sites=int(site.sum()), persons=P, n_persons=len(P), rot={}, trans={}, rule='AFF 注入 − BASE，注入处配对差，先对路径平均，按人聚类重抽 2000，未校正 95%',
               columns=dict(new='新模型（存盘 tr）', old_design_r40='旧设计（r40 逐人微调；r74 探针流，3 种子 × 4 路，零残差还原）——不是 RB（增补 8 第 2 节）'))
    if XT0['BASE'] and len(XT0['BASE']) == len(P) and len(XT0['AFF']) == len(P):
        T0 = {k: np.concatenate(v, axis=1) for k, v in XT0.items()}
        out['trans']['new_zero_res'] = {q: summ(rep(T0['AFF'].mean(0)[:, j] - T0['BASE'].mean(0)[:, j])) for j, q in enumerate(('tvx', 'tvy', 'tvz'))}
        out['columns']['new_zero_res'] = '新模型的零残差平移（存盘 tr_zero_res）——与旧设计一列（零残差还原）同口径（方案 8.9“新旧比较以零残差对零残差为准”）'
    out['stream_cfg'] = cfgrec
    for a in arms:
        Xa = {k: np.concatenate(v, axis=1) for k, v in X[a].items()}; Ta = {k: np.concatenate(v, axis=1) for k, v in XT[a].items()}
        out['rot'][a] = {q: summ(rep(Xa['AFF'].mean(0)[:, j] - Xa['BASE'].mean(0)[:, j])) for j, q in enumerate(('vp', 'vy', 'vr'))}
        out['trans'][a] = {q: summ(rep(Ta['AFF'].mean(0)[:, j] - Ta['BASE'].mean(0)[:, j])) for j, q in enumerate(('tvx', 'tvy', 'tvz'))}
    return out


# ------------------------------------------------------------------ accept（8.1–8.4、8.5 汇总）
R42_NOREAD = dict(sonic='V 档 B 批（S2）：语义事件太少，没有语义读数', echomimic1='同上（S2）', memo='同上（S2）', stableavatar='同上（S2）', omniavatar='同上（S2）',
                  hallo3='V 档 B 批（S3）：语义事件太少，没有语义读数', echomimic3='同上（S3）', fantasytalking='同上（S3）', infinitetalk='没有流', multitalk='没有流')
ALL_BASE = tuple(RS.R41_ALL) + ('artalk', 'ethead', 'dualtalk', 'difface3d', 'joyvasa', 'anitalker', 'makeittalk', 'talkshow', 'emage', 'facial', 'nvfa')   # r41 9 + r42 P 档 11


def vs(B, a, m, n_p, np, PS):
    """一个方法相对新模型的 8.2 量：ρ 之差（Bonferroni / 未校正 / 标准误 / ≤ 0 的复本数）、两边的 ρ、分子 = Δ(新) − Δ(方法)"""
    rec = dict(n_persons=n_p, q={})
    for q in SEM3:
        d = B[f'{a}__{q}__rho'] - B[f'{m}__{q}__rho']; dn = B[f'{a}__{q}__delta'] - B[f'{m}__{q}__delta']
        rec['q'][q] = dict(diff=CT.bsum(d), n_reps_le0=int((np.asarray(d[1:]) <= 0).sum()), rho_new=CT.rsum(B[f'{a}__{q}__rho']), rho_method=CT.rsum(B[f'{m}__{q}__rho']),
                           numerator_diff=CT.bsum(dn), delta_new=PS.summ(B[f'{a}__{q}__delta']), delta_method=PS.summ(B[f'{m}__{q}__delta']))
    rec['PASS_yd'] = bool(rec['q']['yd']['diff']['bonf_ci'][0] is not None and rec['q']['yd']['diff']['bonf_ci'][0] > 0); return rec


def verdict3(ci):
    return 'higher' if ci[0] > 0 else ('lower' if ci[1] < 0 else 'not_detected')


PATH_ALIASES = [tuple(x.split('=', 1)) for x in os.environ.get('GT_PATH_ALIASES', '').split(';') if '=' in x]   # 'a=b;c=d': spellings of one directory (e.g. host / container mount)


def norm_path(x):
    """absolute path, with every alias prefix a written as b (GT_PATH_ALIASES), so records written under two mounts of one tree compare equal"""
    x = str(x)
    for a, b in PATH_ALIASES: x = x.replace(a, b)
    return os.path.abspath(x)


def gate_coverage(A, cfg, NEW, P):
    """8.5。新模型 ON / OFF 每条流：
      G_GEN    逐流记录（流目录下 gates/GEN_<P>_<臂>.json）PASS，且其记的流 md5 = 现存流；该臂所在输出目录有一份 --gate_files 里的 G_GEN11 合计 json PASS
               （含每臂合计重抽 / 截断占比 ≤ 2%，arms[臂].PASS_pooled）；
      G-TRSAVE --gate_files 里的 G-TRSAVE json 列到它且 PASS（记了 md5 的核 md5 = 现存流）；
      运行时   生成这些流的每个进程（RUN_<臂>.<pid>.json）都有 PASS 的运行时三项（check_audit json，pid 相同）；某臂一份 RUN 记录都找不到 → 缺项；
      训练有限 流记录的每个检查点（同名 .json）都被一份 --train_gate_files 判定 json 覆盖且 PASS：第 10 步 judge_s9.py ft（字段 cl = 检查点 json）或
               第 9 步 judge_s9.py stage（kind cl，字段 json = 检查点 json）。
    缺任何一份记“不过”，不给空值。"""
    gf = [json.load(open(f)) for f in A.gate_files]; trs = {}; trs_md5 = {}; rt = {}; ggen = {}
    for g in gf:
        if g.get('gate') == 'G-TRSAVE':
            for f, r in g['files'].items():
                trs[norm_path(f)] = bool(r.get('PASS'))
                if r.get('md5'): trs_md5[norm_path(f)] = r['md5']
        if g.get('gate') == 'G_GEN11': ggen[norm_path(g['out_dir'])] = g
        if 'G_OPENSET80' in g: rt[(str(g.get('pid')), str(g.get('tag')))] = bool(g.get('PASS'))         # 按进程号 + 标签配对
    tj = {}
    for f in A.train_gate_files:
        j = json.load(open(f)); key = j.get('cl') if str(j.get('judge', '')).startswith('FT') else (j.get('json') if j.get('judge') == 'stage' and j.get('kind') == 'cl' else None)
        if key: tj.setdefault(norm_path(key), []).append(dict(file=f, PASS=bool(j.get('PASS')), judge=j.get('judge')))
    rec = dict(streams={}, runs={}, pooled={}, train={}, missing=[])
    for a in (f'{NEW}_ON', f'{NEW}_OFF'):
        arm_dirs = set(); arm_name = None
        for p in P:
            f = Path(cfg[a][p]['file']); js = stream_json(f); arm = js.get('name'); arm_name = arm; gr = f.parent.parent / 'gates' / f'GEN_{p}_{arm}.json'
            gj = json.load(open(gr)) if gr.exists() else {}; cur = fmd5(f)
            md5_gen = gj.get('out_md5') or gj.get('md5'); ok_gen = bool(gj.get('PASS')) and (md5_gen is None or md5_gen == cur)
            ok_tr = trs.get(norm_path(f)); ok_tr_md5 = (trs_md5.get(norm_path(f)) in (None, cur))
            rec['streams'][f'{a}/{p}'] = dict(G_GEN=ok_gen, G_GEN_md5=md5_gen, G_TRSAVE=ok_tr, TRSAVE_md5_ok=ok_tr_md5, md5=cur)
            if not ok_gen or not ok_tr or not ok_tr_md5: rec['missing'].append(f'{a}/{p}: G_GEN {ok_gen}, G-TRSAVE {ok_tr}, md5 {ok_tr_md5}')
            arm_dirs.add(norm_path(f.parent.parent))
            if not cfg[a][p].get('ckpt'): rec['missing'].append(f'{a}/{p}: stream records no checkpoint (training-finite cannot be checked)')
            for s_, ck in (cfg[a][p].get('ckpt') or {}).items():
                cj = norm_path(Path(str(ck)).with_suffix('.json')); hit = tj.get(cj, []); ok = bool(hit) and all(h['PASS'] for h in hit)
                rec['train'][cj] = dict(judged_by=[h['file'] for h in hit], PASS=ok)
        for d in sorted(arm_dirs):
            g = ggen.get(d); pa = ((g or {}).get('arms') or {}).get(arm_name) or {}
            ok = bool(g and g.get('PASS') and pa.get('PASS_pooled'))
            rec['pooled'][f'{a}@{d}'] = dict(G_GEN11=bool(g), PASS=(g or {}).get('PASS'), share_pooled=pa.get('share_pooled'), PASS_pooled=pa.get('PASS_pooled'), ok=ok)
            if not ok: rec['missing'].append(f'{a}@{d}: G_GEN11 aggregate (incl. pooled 2%) {ok}')
            runs = sorted(Path(d).glob(f'RUN_{arm_name}.*.json'))
            if not runs: rec['missing'].append(f'{a}@{d}: no RUN_{arm_name}.*.json (generation record missing)')
            tags = {str((stream_json(Path(cfg[a][p]['file'])).get('s11') or {}).get('role')) for p in P if norm_path(Path(cfg[a][p]['file']).parent.parent) == d}
            for rj in runs:
                pid = rj.name.split('.')[-2]; hit = [rt[(pid, t)] for t in tags if (pid, t) in rt]
                rec['runs'][rj.name] = (all(hit) if hit else None); rec.setdefault('run_tags', {})[rj.name] = sorted(tags)
    for k, v in rec['runs'].items():
        if not v: rec['missing'].append(f'{k}: runtime checks {v}')
    if not A.train_gate_files: rec['missing'].append('训练有限：没有给 --train_gate_files')
    for k, v in rec['train'].items():
        if not v['PASS']: rec['missing'].append(f'训练有限：{k} 没有 PASS 的判定 json')
    rec['PASS'] = bool(not rec['missing']); return rec


def gates_not_run(A):
    """--gate_files 与 --train_gate_files 都没给：没有门记录，8.5 未运行"""
    return not getattr(A, 'gate_files', []) and not getattr(A, 'train_gate_files', [])


HARD_STOP_NOTE = '8.5 未运行（没有门记录），hard_stop 只汇总 8.1、8.2'
NOT_RUN_85 = lambda: dict(status='not_run', PASS=None, note='没有给 --gate_files / --train_gate_files：门记录不存在，8.5 未运行（不是不过），不计入 hard_stop')


def cmd_cover85(A):
    """8.5 汇总单独跑：给 --arm NEW_ON / NEW_OFF 与人物，输出与 accept 的 8.5 一段相同"""
    import numpy as np
    t0 = time.time(); pre = start(A); tpl = arms_of(A); NEW = A.new; P = pick_persons(A)
    cfg = {}
    for a in (f'{NEW}_ON', f'{NEW}_OFF'):
        for p in P:
            c = stream_cfg(afile_of(tpl)(p, a), np)
            if c is None: raise SystemExit(f'cover85: no stream json for {p}/{a}')
            if smoke_refused(c, A): raise SystemExit(f'cover85: {p}/{a} is a smoke stream; readouts without --smoke refuse it')
            cfg.setdefault(a, {})[p] = c
    r85 = NOT_RUN_85() if gates_not_run(A) else gate_coverage(A, cfg, NEW, P)
    out = {'kind': 'R80_S11_COVER85', 'new': NEW, 'persons': P, '8.5': r85, 'note': '只读流 json 与门 json；判定与 accept 的 8.5 一段同一函数'}
    rc = finish(A, out, pre, t0); return rc if (out['8.5']['PASS'] or out['8.5'].get('status') == 'not_run') else 12   # 未运行（没有门记录）不是不过


def cmd_accept(A):
    import numpy as np
    t0 = time.time(); pre = start(A); PS = RS.PS; tpl = arms_of(A); af = afile_of(tpl)
    NEW, RB = A.new, A.rb; hard = [m for m in RS.HARD22 if m in tpl]
    has_rb = f'{RB}_ON' in tpl and f'{RB}_OFF' in tpl                                       # earlier-model streams given?
    if not has_rb: log(f'accept: no {RB}_ON / {RB}_OFF streams in the arms file; the comparison with the earlier model (8.3 and the {RB} columns) is skipped')
    th = thr() if has_rb else None; P = pick_persons(A); P21 = persons21() if A.persons in ('22', '21') else None   # in-group 21: only for the fixed person set
    miss = [p for p in P if not (Path(A.real_shards) / f'{p}.pkl').exists()]
    if miss: raise SystemExit(f'accept: no real-side shard <real_shards>/<P>.pkl for {miss} (--real_shards {A.real_shards})')
    if A.no_methods:                                                                        # no public-method streams: 8.2 and the all-methods table are skipped
        if hard or 'kdtalker' in tpl: raise SystemExit(f'accept --no_methods: the arms file has public-method streams {hard + (["kdtalker"] if "kdtalker" in tpl else [])}')
        log('accept --no_methods: no public-method streams given; the comparison with public methods (8.2) is skipped')
    elif not (len(hard) == 13 or A.smoke):
        raise SystemExit(f'accept: the arms file has {len(hard)} of the 13 public methods {list(RS.HARD22)} ({hard}); give all of them or --no_methods')
    cfg = check_cfgs(tpl, [(f'{NEW}_ON', f'{NEW}_OFF')], P, parse_expect(A.expect_cfg), np, smoke_ok=A.smoke)
    if has_rb: cfg.update(check_cfgs(tpl, [(f'{RB}_ON', f'{RB}_OFF')], P, parse_expect(A.rb_cfg), np, smoke_ok=A.smoke))
    RBA = (f'{RB}_ON', f'{RB}_OFF') if has_rb else ()
    arms1 = (f'{NEW}_ON', f'{NEW}_OFF') + RBA + tuple(hard)
    o1, B1, PP1 = RS.compute(P, arms1, ((f'{NEW}_ON', f'{NEW}_OFF'),) + ((RBA,) if has_rb else ()), af, per_arms=arms1)
    out = dict(streams={a: {p: dict(file=c['file'], md5=c['md5'], ckpt=c['ckpt'], production=c['production']) for p, c in v.items()} for a, v in cfg.items()}, kind='R80_S11_ACCEPT',
               plan='r80.S8.PLAN 90723d58 第 8.1–8.5 节；增补 4 第 3 节、增补 8 第 1 节', new=NEW, rb=(RB if has_rb else None), persons22=P, persons21_ingroup=P21, thresholds_md5=(fmd5(C11.THR) if has_rb else None))
    # 8.1
    T = PS.summ(B1[f'{NEW}_ON-{NEW}_OFF__yd__ddiff']); out['8.1'] = dict(T=T, rule='T（yd）95% 下界 > 0；不过即停', PASS=bool(T['ci'][0] > 0))
    if A.no_methods: out['8.2'] = dict(skipped='no public-method streams (--no_methods)', PASS=None)
    else:
        # 8.2 硬判据（22 人；KDTalker 在它有流的人上单独一次）
        r82 = {m: vs(B1, f'{NEW}_ON', m, len(P), np, PS) for m in hard}
        Pkd = [p for p in P if RS.method_present(p, 'kdtalker')]
        if 'kdtalker' in tpl:
            o2, B2, _ = RS.compute(Pkd, (f'{NEW}_ON', 'kdtalker'), (), af); r82['kdtalker'] = vs(B2, f'{NEW}_ON', 'kdtalker', len(Pkd), np, PS)
        rho_new = CT.rsum(B1[f'{NEW}_ON__yd__rho'])
        out['8.2'] = dict(rule='对硬判据族每个方法 m：ρ_yd(新) − ρ_yd(m) 的 Bonferroni（m = 14）下界 > 0；不过即停', methods=r82, rho_yd_new=rho_new,
                          red_rho_gt_1p5=bool(rho_new['est'] > RED_RHO), PASS=bool(r82 and all(v['PASS_yd'] for v in r82.values()) and (len(r82) == 14 or A.smoke)))
        # 组内 21 人上 14 个方法再读一遍（只描述；KDTalker 在组内 21 人里有流的人上）
        if P21 is not None:
            o4, B4, _ = RS.compute(P21, (f'{NEW}_ON',) + tuple(hard), (), af); p21 = {m: vs(B4, f'{NEW}_ON', m, len(P21), np, PS) for m in hard}
            if 'kdtalker' in tpl:
                Pk21 = [p for p in P21 if p in Pkd]; o5, B5, _ = RS.compute(Pk21, (f'{NEW}_ON', 'kdtalker'), (), af); p21['kdtalker'] = vs(B5, f'{NEW}_ON', 'kdtalker', len(Pk21), np, PS)
            out['8.2']['population_ingroup21'] = dict(rule='增补 8 第 1 节：组内 21 人（去掉 ALL 组的 PatrickLeahy），同语句、PS.Boot(per) 种子 0、B 2000，只描述', persons=P21, methods=p21)
        else: out['8.2']['population_ingroup21'] = dict(skipped='--persons is not the fixed 22-person set')
        # 转折词次要读数（8.2“次要量……及转折词”）：同一调用的逐人行，CONTR 掩码，同一组重抽
        pl = CT.pooled(PP1, P); boot = PS.Boot(pl['per']); MI = {m: i for i, m in enumerate(RS.MEAS)}; e_, k_ = CT.masks(pl['cats'], 'CONTR'); con = {}
        for q in SEM3:
            j = MI[q]; xr = pl['Xr'][:, j]; rn = PS.rho(pl['XG'][f'{NEW}_ON'][..., j], xr, e_, k_, pl['strata'], pl['per'], boot)['bs']
            con[q] = dict(rho_new=CT.rsum(rn), methods={m: CT.bsum(rn - PS.rho(pl['XG'][m][..., j], xr, e_, k_, pl['strata'], pl['per'], boot)['bs']) for m in hard})
        out['8.2']['contrast_secondary'] = dict(n_events=int(e_.sum()), rule='转折词（CONTR）次要读数：ρ(新) − ρ(方法) 同区间；与停顿混淆（r61 增补 3），只报告', q=con)
        if 'kdtalker' in tpl:                                                                   # KDTalker 在它有流的人上单独一次（同 8.2 的做法）
            _, _, PPk = RS.compute(Pkd, (f'{NEW}_ON', 'kdtalker'), (), af, per_arms=(f'{NEW}_ON', 'kdtalker')); plk = CT.pooled(PPk, Pkd); bk = PS.Boot(plk['per']); ek, kk = CT.masks(plk['cats'], 'CONTR')
            kdq = {}
            for q in SEM3:
                j = MI[q]; xr = plk['Xr'][:, j]; rn = PS.rho(plk['XG'][f'{NEW}_ON'][..., j], xr, ek, kk, plk['strata'], plk['per'], bk)['bs']
                kdq[q] = dict(rho_new=CT.rsum(rn), kdtalker=CT.bsum(rn - PS.rho(plk['XG']['kdtalker'][..., j], xr, ek, kk, plk['strata'], plk['per'], bk)['bs']))
            out['8.2']['contrast_secondary']['kdtalker'] = dict(n_persons=len(Pkd), n_events=int(ek.sum()), q=kdq, note='KDTalker 少 1 人（GEN-FAIL），在它有流的人上单独一次；新模型一列也在这些人上重算')
        # 对称口径（新模型一侧也逐片规范化），含 KDTalker
        if f'{NEW}_ON_canon' in tpl:
            o3, B3, _ = RS.compute(P, (f'{NEW}_ON_canon',) + tuple(hard), (), af); sym = {m: vs(B3, f'{NEW}_ON_canon', m, len(P), np, PS) for m in hard}
            if 'kdtalker' in tpl:
                o6, B6, _ = RS.compute(Pkd, (f'{NEW}_ON_canon', 'kdtalker'), (), af); sym['kdtalker'] = vs(B6, f'{NEW}_ON_canon', 'kdtalker', len(Pkd), np, PS)
            out['8.2']['symmetric_canon'] = dict(methods={m: v['q']['yd']['diff'] for m, v in sym.items()}, red_any_le0=bool(any(not v['PASS_yd'] for v in sym.values())))
        if A.v_tier:
            rdv, bsv, mv = RS.v_s1(P, RS.SECONDARY, {f'{NEW}_ON': (lambda p: af(p, f'{NEW}_ON')), **({f'{RB}_ON': (lambda p: af(p, f'{RB}_ON'))} if has_rb else {})})
            out['8.2']['secondary_V'] = {m: {q: dict(new=CT.bsum(bsv[f'{NEW}_ON__NEG|{q}__rho'] - bsv[f'{m}__NEG|{q}__rho']), rb=(CT.bsum(bsv[f'{RB}_ON__NEG|{q}__rho'] - bsv[f'{m}__NEG|{q}__rho']) if has_rb else None))
                                             for q in ('yd', 'shake')} for m in RS.SECONDARY}
        # 全体方法并列与计数（8.2 末条、S8_METHODS_v3 第 4 节；未校正 95%，与 RB 同口径；只描述）
        allm = [m for m in ALL_BASE if m in tpl]
        if allm:
            groups = {}
            for m in allm: groups.setdefault(tuple(p for p in P if af(p, m).exists()), []).append(m)
            al = {}
            for Pm, ms in groups.items():
                Pm = list(Pm); og, Bg, _ = RS.compute(Pm, (f'{NEW}_ON',) + RBA[:1] + tuple(ms), (), af)
                for m in ms:
                    al[m] = dict(n_persons=len(Pm), q={q: dict(new=CT.bsum(Bg[f'{NEW}_ON__{q}__rho'] - Bg[f'{m}__{q}__rho']), rb=(CT.bsum(Bg[f'{RB}_ON__{q}__rho'] - Bg[f'{m}__{q}__rho']) if has_rb else None)) for q in SEM3})
            if A.v_tier:
                for m in RS.SECONDARY: al[m] = dict(n_persons=len(P), level='V S1', q={q: out['8.2']['secondary_V'][m][q] for q in ('yd', 'shake')})
            WHO = ('new', 'rb') if has_rb else ('new',)
            cnt = {who: {q: dict(higher=0, not_detected=0, lower=0) for q in SEM3} for who in WHO}
            for m, v in al.items():
                for q, d in v['q'].items():
                    for who in WHO: cnt[who][q][verdict3(d[who]['ci95'])] += 1
            out['8.2']['all_methods'] = dict(rule='全体方法并列：ρ(新 / RB) − ρ(方法)，未校正 95%，按更高 / 未检出 / 更低计数；只描述', methods=al, counts=cnt,
                                             not_comparable={m: R42_NOREAD[m] for m in R42_NOREAD}, n_computed=len(al))
    # 8.3
    if has_rb:
        rb = th['rho_bounds']; d83 = {}
        for q in SEM3:
            d = B1[f'{NEW}_ON__{q}__rho'] - B1[f'{RB}_ON__{q}__rho']; s_ = PS.summ(d); d83[q] = dict(diff=s_, rho_new=CT.rsum(B1[f'{NEW}_ON__{q}__rho']), bound=-rb['q'][q]['b_q'], PASS=bool(s_['ci'][0] >= -rb['q'][q]['b_q']))
        dT = PS.summ(B1[f'{NEW}_ON-{NEW}_OFF__yd__ddiff'] - B1[f'{RB}_ON-{RB}_OFF__yd__ddiff'])
        out['8.3'] = dict(rule='不过不自动停，按 8.3.1 查因', T=dict(diff=dT, bound=rb['T_bound']['value'], PASS=bool(dT['ci'][0] >= rb['T_bound']['value'])), rho=d83)
    else: out['8.3'] = dict(skipped=f'no earlier-model streams ({RB}_ON / {RB}_OFF)', PASS=None)
    # 8.4 第 2、3 条
    ow, _ = ordinary_levels(PP1, P, (f'{NEW}_ON',) + RBA[:1], o1); red = {}
    for q, v in (ow['q'].items() if has_rb else ()):
        ref = th['ordinary_words']['q'].get(q); dlt = v[f'{NEW}_ON'] - v[f'{RB}_ON']; real = v['real']
        red[q] = dict(new_minus_rb=dlt, red_high=bool(q in ('nod', 'shake') and dlt > RED_HIGH * real), red_low=bool(q in ('nod', 'shake', 'vp', 'vy') and dlt < RED_LOW * real),
                      rb_matches_thresholds=(None if ref is None else bool(v[f'{RB}_ON'] == ref['RB_G30'])))
    out['8.4'] = dict(ordinary_words=ow, red_flags=red, note='8.4 第 1、4 条见 read_more.py（style / met）')
    # 8.5
    if gates_not_run(A):                                                                    # 没有门记录：8.5 记“未运行”，不计入 hard_stop
        out['8.5'] = NOT_RUN_85(); out['hard_stop'] = dict(s81=out['8.1']['PASS'], s82=out['8.2']['PASS']); out['hard_stop_note'] = HARD_STOP_NOTE
        log('8.5: no gate records given (--gate_files / --train_gate_files) -> not run; hard_stop covers 8.1 and 8.2 only')
    else:
        out['8.5'] = gate_coverage(A, cfg, NEW, P)
        out['hard_stop'] = dict(s81=out['8.1']['PASS'], s82=out['8.2']['PASS'], s85=out['8.5']['PASS'])
    if getattr(A, 'descriptive_subset', ''):                                                # 种子子集读数只作描述；过不过的字段改名，判据以全部种子的读数为准
        out['kind'] = 'R80_S11_ACCEPT_SUBSET_DESCRIPTIVE'; out['descriptive_only'] = True
        out['subset'] = dict(label=A.descriptive_subset, note='只用部分生成种子的读数：同样的界标出过不过，只作描述，不进判据；判据以全部种子的读数为准')
        out['descriptive_pass_flags_not_criteria'] = out.pop('hard_stop')
    return finish(A, out, pre, t0)


def main():
    ap = argparse.ArgumentParser(description='第 11 步读数（prepare / midchk / armsel / units / axes / accept）；读数进程、处理器')
    from gauhead.arguments import PipelineParams; PipelineParams(ap)                         # T2：--device / --threads（放在子命令之前）
    sub = ap.add_subparsers(dest='cmd', required=True)
    def common(p, out=True):
        p.add_argument('--arm', action='append', default=[], help='臂 NAME=路径模板（{P} = 人物；prepare 里可加 @种子）'); p.add_argument('--arms_file', default='', help='prepare 写的 ARMS.json')
        p.add_argument('--split_file', default=str(C11.SPLIT40), help='person split file (persons and groups of --persons 22 / 21); default <data_root>/r40_multiid/out/SPLIT_R40.json')
        p.add_argument('--real_shards', default=str(REAL_SHARDS), help='real-side per-person shards <dir>/<P>.pkl (test spans; r40_sem.person_spans); default '
                       '<runtime_root>/r40_multiid/b4; the shards written by scripts/r80_r40.py (<runtime_root>/r80_noqwen/r40/b4) work as well')
        if out:
            p.add_argument('--out', required=True, help='结果 json（已存在则拒绝）')
            p.add_argument('--smoke', action='store_true', help='冒烟：允许试跑流（结果只用于核对程序）')
    p = sub.add_parser('prepare', help='种子切片 / 对称口径临时 npz 与流清单'); common(p, out=False)
    p.add_argument('--persons', default='22', help='22 / 21 / 逗号分隔'); p.add_argument('--tmp_dir', required=True, help='临时 npz 目录'); p.add_argument('--samples_out', required=True, help='流清单（已存在则拒绝）')
    p.add_argument('--canon', nargs='*', default=[], help='另写逐片规范化副本的臂名（8.2 对称口径）'); p.add_argument('--extra', nargs='*', default=[], help='另列进清单的文件（如训练 json）')
    p.add_argument('--for', dest='for_', nargs='+', default=['midchk'], choices=['midchk', 'armsel', 'units', 'axes', 'accept', 'accept_more'], help='这份清单给哪些读数用（决定另列的静态文件）')
    p.add_argument('--xs', default='', help='模板里 {X} 的取值，逗号分隔（默认探针 19 条：BASE、NULL、L_<17 类>）')
    p.add_argument('--methods_tmp', nargs='*', default=[], help='另写临时 npz 的方法（全体方法并列用；r41 / r42 的方法载入语句）')
    p.add_argument('--rb', default='RB', help='earlier-model arm prefix: the thresholds file is listed for accept only when <rb>_ON and <rb>_OFF are given (and always for midchk)')
    p.add_argument('--new_arms', nargs='*', default=[], help='必须是新入口生产流的臂名'); p.add_argument('--allow_nonprod', action='store_true', help='冒烟：新模型臂允许非生产流')
    p.add_argument('--smoke', action='store_true', help='试跑：允许试跑流（s11.smoke 为真）进清单；正式不得带')
    p.add_argument('--v_tier', action='store_true', help='accept 并报 V 档时，把 V 档流列进清单'); p.add_argument('--sites_dir', default=str(C11.D74 / 'sites'), help='r74 注入位置')
    p.add_argument('--real61', default=str(F_REAL61), help='真人逐类参照 R61_READ.json'); p.add_argument('--ref_fit', default=str(F_REF_FIT), help='ref_fit.npz（axes 平移）')
    p = sub.add_parser('midchk', help='6.3 中途否定检查'); common(p)
    p.add_argument('--control_arm', default='A', help='对照臂名（臂 A；须在所读的臂里）'); p.add_argument('--beat_arm', default='B', help='BEAT 臂名（臂 B）')
    p.add_argument('--role_by', default='json', choices=['json', 'path'], help='臂的角色从哪里断言：json = 检查点训练 json 的 s9.beat（生产）；path = 检查点路径字样（只许 --smoke）')
    p.add_argument('--control_ckpt_has', default='', help='对照臂检查点路径须含的字样（path 模式必给；json 模式给了也核）'); p.add_argument('--beat_ckpt_has', default='', help='BEAT 臂检查点路径须含的字样')
    p.add_argument('--beat_ckpt_tpl', default='', help='BEAT 臂闭环终态检查点模板（{G} 组名）；G1–G3 任一组缺 → 不读 BEAT 臂、视同淘汰')
    p.add_argument('--beat_judge_dir', default=str(C11.D80 / 's9/judge'), help='第 9 步阶段裁判记录所在目录（递归找 judge = stage、kind = cl 的 json）；BEAT 臂某组可用须其闭环记录全部 PASS')
    p.add_argument('--beat_group_names', default='1=G1,2=G2,3=G3', help='组号 → {G}')
    p.add_argument('--beat_withheld', action='store_true', help='BEAT 臂读数暂缓：只读对照臂、不做 BEAT 可用性检查；不得同时给 B 臂、--beat_ckpt_tpl')
    p.add_argument('--trial_persons', default='', help='试跑人物（逗号分隔；只在 --smoke 下可给，正式运行不得带）')
    p.add_argument('--expect_cfg', default='seeds=3,nd=4,bounds=pop,units=ref,gamma_s=3.0,gamma_a=1.5', help='每条流 json 里必须是这些配置；冒烟时按参照流改')
    p = sub.add_parser('armsel', help='6.4 臂选择探针'); common(p)
    p.add_argument('--probe', action='append', default=[], help='exp=模板 / ctrl=模板（{P} 人物、{X} 流名 BASE / NULL / L_<类>）；加 @r74 用 r74 命名')
    p.add_argument('--sites_dir', default=str(C11.D74 / 'sites'), help='r74 注入位置'); p.add_argument('--train_json', nargs='*', default=[], help='各臂第二阶段训练 json 模板（{g} 组号、{stage}），顺序 exp ctrl')
    p.add_argument('--stage2_tag', default='s2', help='第二阶段的阶段名（新链 s2；r75 / r79 写作 ol）'); p.add_argument('--only_m12', action='store_true', help='终模型层面只判 M1、M2（单臂 exp）')
    p.add_argument('--units', default='ref', help='新入口探针流必须用的 --query_attr_units')
    p.add_argument('--null', nargs='*', default=[], help='臂=模板：该臂的 NULL 流另给（{P}）；不给时用探针目录里的 NULL.npz')
    p.add_argument('--gamma', nargs=2, type=float, default=[3.0, 1.5], help='新入口探针流必须用的 γ_s γ_a')
    p.add_argument('--exp_ckpt_has', default='', help='实验臂检查点路径须含的字样'); p.add_argument('--ctrl_ckpt_has', default='', help='对照臂检查点路径须含的字样（两臂时必给）')
    p.add_argument('--role_by', default='json', choices=['json', 'path', 'chain'], help='chain= 沿 s9.init_file 上溯到预训练闭环检查点再按 s9.beat；json = 检查点训练 json 的 s9.beat 断言两臂（6.4：exp = beat、ctrl = control；--only_m12 时 exp = --exp_role）；path = 只核路径字样（旧流与 8.6 / 8.7 对旧设计时）')
    p.add_argument('--exp_role', default='control', choices=['control', 'beat'], help='--only_m12 且 --role_by json 时实验臂应有的角色')
    p.add_argument('--trial_persons', default='', help='试跑人物（逗号分隔；只在 --smoke 下可给）'); p.add_argument('--beat_ckpt_tpl', default='', help='BEAT 臂闭环终态检查点模板'); p.add_argument('--beat_judge_dir', default=str(C11.D80 / 's9/judge'), help='第 9 步阶段裁判记录所在目录（递归找 judge = stage、kind = cl 的 json）；BEAT 臂某组可用须其闭环记录全部 PASS')
    p.add_argument('--beat_group_names', default='1=G1,2=G2,3=G3', help='组号 → {G}')
    p.add_argument('--real61', default=str(F_REAL61), help='真人逐类参照 R61_READ.json')
    p.add_argument('--ft_json', nargs='*', default=[], help='exp=模板 ctrl=模板（{P}、{stage} = ol / cl）的微调训练 json')
    p.add_argument('--probe_alt', action='append', default=[], help='臂=流名,流名,...=模板（{P}、{X}）——这些流从另一目录读（只读引用原路径）')
    p = sub.add_parser('units', help='S11.1b 单位对照（只描述）'); common(p)
    p.add_argument('--models', required=True, help='臂名前缀，逗号分隔（各有 _ON / _OFF）'); p.add_argument('--persons', default='21', help='22 / 21 / 逗号分隔')
    p.add_argument('--ref_pairs', default='', help='并报差值的臂对，如 OBA-SPK,ORT-SPK')
    p.add_argument('--expect_cfg', default='seeds=3,nd=4,bounds=pop,gamma_s=3.0,gamma_a=1.5', help='每条流 json 里必须是这些配置（单位按臂不同，只记录）')
    p = sub.add_parser('axes', help='8.9 六个自由度逐轴读数'); common(p)
    p.add_argument('--persons', default='22', help='读哪些人：22（缺省，分组文件里的全部人）/ 21 / 逗号分隔的人名；肯定探针只读其中的组内人')
    p.add_argument('--expect_cfg', default='seeds=3 4 5,nd=4,bounds=own,units=ref,gamma_s=3.0,gamma_a=1.5', help='新模型流 json 里必须是这些配置')
    p.add_argument('--rb_cfg', default='seeds=3 4 5,nd=4,bounds=own,gamma_s=3.0', help='旧主模型 RB 流（r66）必须是这些配置')
    p.add_argument('--new', default='NEW', help='新模型臂名前缀（_ON / _OFF）'); p.add_argument('--rb', default='RB', help='旧主模型臂名前缀')
    p.add_argument('--new_trans', default='tr+tr_zero_res', help='新模型平移来源：tr、tr_zero_res、recon，可用 + 连写'); p.add_argument('--probe_new', default='', help='新模型肯定探针流模板（{P}、{X}）')
    p.add_argument('--probe_old', default='', help='旧设计（r40 逐人微调）的 r74 探针流模板（{P}、{X}；文件名 BASE / AFF）'); p.add_argument('--sites_dir', default=str(C11.D74 / 'sites'), help='r74 注入位置')
    p = sub.add_parser('accept', help='8.1–8.4 读数与 8.5 汇总'); common(p)
    p.add_argument('--persons', default='22', help='读哪些人：22（缺省，分组文件里固定的 22 人）/ 逗号分隔的人名；给人名时不做组内 21 人的描述读数')
    p.add_argument('--expect_cfg', default='seeds=3 4 5,nd=4,bounds=own,units=ref,gamma_s=3.0,gamma_a=1.5', help='新模型流 json 里必须是这些配置')
    p.add_argument('--rb_cfg', default='seeds=3 4 5,nd=4,bounds=own,gamma_s=3.0', help='旧主模型 RB 流（r66）必须是这些配置')
    p.add_argument('--new', default='NEW', help='新模型臂名前缀'); p.add_argument('--rb', default='RB', help='旧主模型臂名前缀'); p.add_argument('--v_tier', action='store_true', help='并报 V 档 S1 四个次要方法')
    p.add_argument('--no_methods', action='store_true', help='没有公开方法的流：跳过与公开方法的比较（8.2 与全体方法并列），并在输出里写明')
    p.add_argument('--gate_files', nargs='*', default=[], help='8.5：G_GEN11 合计 / G-TRSAVE / 运行时三项（check_audit）的门 json')
    p.add_argument('--train_gate_files', nargs='*', default=[], help='8.5：训练有限的判定 json（第 9 / 10 步）；给了 --gate_files 而没给它时判不过；两者都没给时 8.5 记“未运行”')
    p.add_argument('--descriptive_subset', default='', help='给出（如 seeds45）时本次是种子子集读数，只作描述：kind / 字段名标明，hard_stop 改名为 descriptive_pass_flags_not_criteria；默认空 = 原行为')
    p = sub.add_parser('cover85', help='8.5 汇总单独跑（只读 json）'); common(p)
    p.add_argument('--new', default='NEW', help='新模型臂名前缀（_ON / _OFF）'); p.add_argument('--persons', default='22', help='22 / 21 / 逗号分隔')
    p.add_argument('--gate_files', nargs='*', default=[], help='G_GEN11 合计 / G-TRSAVE / 运行时三项的门 json')
    p.add_argument('--train_gate_files', nargs='*', default=[], help='训练有限的判定 json（judge_s9.py ft / stage cl）')
    A = ap.parse_args()
    from gtlib import paths as _gtp; _gtp.set_split_file(A.split_file)                      # library functions read the same split file
    RS.SPLIT_FILE = A.split_file; RS.REAL_SHARDS = A.real_shards; REAL_SHARDS_RUN[0] = str(A.real_shards)        # real side and split (defaults = the original locations)
    _RT.check_parsed(A, __file__); _RT.apply_device(A, C11.J)                                          # T2：不给新参数时只执行无副作用的空操作
    return dict(prepare=cmd_prepare, midchk=cmd_midchk, armsel=cmd_armsel, units=cmd_units, axes=cmd_axes, accept=cmd_accept, cover85=cmd_cover85)[A.cmd](A)


if __name__ == '__main__':
    sys.exit(main())
