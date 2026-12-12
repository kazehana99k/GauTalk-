#!/usr/bin/env python3
"""留出 BEAT 说话人的真实肯定词读数。处理器、读数进程。只描述。

统计语句取自已登记的 r73（BEAT 纵向阳性对照，r73_beatpc/scripts/r73_read.py、r73_lib.py；只读 import，函数原样调用）：
  词行 = r73_lib.word_rows（12 帧前后窗、短语内位置三分、时长两界、韵律显著度按录音三分位、后接停顿）；量 = r73_lib.window_q 的 Q9（点头概率 nod、俯仰角速度 vp、
  摇头概率 shake、转头角速度 vy …，3.125 Hz 低通，参照说话人转折点门限）；层 = r73_read 的 (((录音 × 3 + 位置) × 3 + 时长) × 3 + 显著度) × 2 + 后接停顿；
  事件词减同层对照词（无任何词表类的词）= r73_read.effect（p3sem.residuals 语句、聚类重抽 B 10,000、种子 73001）。
改动（标明）：
  (1) 词表：用 s9/prepare_beat.py words_of 的写法——ok_token 且可规范化的词，并把 “of course” 的肯定标签清掉（BEAT 分片的肯定窗口按这一词表定义）；
      r73 自己的读数没有清 “of course”（核对 r73 时按 r73 原样，见 repro）。
  (2) 重抽的聚类：逐人读数里只有一个说话人，r73 的说话人聚类退化，改为该人的录音聚类（21_ayana 只有 1 段，区间退化为点，照实写）；另报三人合并（录音聚类）。
  (3) 模型一侧：流文件每条路径各算 window_q，先对路径平均，再按同一行、同一层算 effect。
  (4) 真人一侧 = 该段录音动作捕捉的头相对上胸转动（r73 conv 的 rot_chest，= BEAT 分片 pose[:, :3] 的来源，prepare_beat.py:136）。
子命令：
  repro   用 r73_read.cmd_read 的语句在 r73 的全部 106 段上重算 classes（AFF、NEG 的 Q9）与 primary，与已登记的 R73_READ.json 逐项比较（核对抄来的语句）。
  read    留出说话人：--arm NAME=<流目录>（目录里 <P>/<臂名>.npz，臂名 --stream_name），真人与各臂并列，按人、三人合并。
：
  read 读任何流之前核流配置（--expect_cfg：种子、路径数、界、单位、γ、生产；语义打开）与臂别（--arm_role NAME=control|beat：检查点训练 json 的 s9.beat；
    --smoke 下可写 path:<字样>），非 --smoke 时流 json 须有 s11.wrapper（经 synthesize_beat 包装）；不过即退出、不写结果（退出码 3）。
  --mean NAME=a1,a2,a3：三组（G1–G3 种子 0 的预训练模型）点估计的平均。
输出：--out json（已存在则拒绝）。"""
import sys, os, json, time, argparse, hashlib
from pathlib import Path
import numpy as np
if os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))) not in sys.path: sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))   # repo root (gtlib)
from gtlib import paths as _gtpaths                                                        # 根目录来自命令行 --data_root
J = _gtpaths.root('J')
from gtlib.metrics import r73_lib as L                                                                         # noqa: E402  (只读 import)
from gtlib.metrics import r73_read as R73                                                   # noqa: E402  (只读 import；import 时不运行)
from gtlib.ob import os_common as O                                                                       # noqa: E402
def fmd5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


SELF_MD5 = fmd5(__file__)                                                                   # 进程启动时算


def ckpt_role(path):
    """== read_s11.ckpt_role：训练 json 的 s9.beat"""
    j = Path(str(path)).with_suffix('.json')
    if not j.exists(): return 'unknown'
    js = json.load(open(j)); s9 = js.get('s9') if isinstance(js, dict) else None
    if not isinstance(s9, dict) or 'beat' not in s9: return 'unknown'
    return 'beat' if s9.get('beat') else 'control'


def parse_expect(spec):
    out = {}
    for x in [y for y in spec.split(',') if y]:
        k, v = x.split('=', 1)
        out[k] = ([int(t) for t in v.split()] if k == 'seeds' else int(v) if k == 'nd' else float(v) if k.startswith('gamma') else (v == '1') if k == 'production' else v)
    return out
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
HOLD = ('2_scott', '21_ayana', '7_sophie'); QS = ('nod', 'vp', 'shake', 'vy'); AFF = O.CATS.index('AFF')


def words(rec, clear_of_course=True):
    """== prepare_beat.py words_of的词表（clear_of_course = False 时 = r73_read.py:86-87 原样）"""
    z = np.load(L.CONV / f'{rec}.npz', allow_pickle=False)
    W = [(float(a), float(b), str(t)) for a, b, t in zip(z['w_on'], z['w_off'], z['w_text']) if L.ok_token(str(t)) and O.norm(str(t))]
    raw = [w[2] for w in W]; toks, Cc, _, _, _ = O.tag_words(raw); toks = list(toks); Cc = np.asarray(Cc, bool).copy()
    if clear_of_course:
        for i in range(len(W) - 1):
            if toks[i] == 'of' and toks[i + 1] == 'course': Cc[i, AFF] = False; Cc[i + 1, AFF] = False
    return W, toks, Cc, z


def rows_of(rec, ri, clear_of_course=True):
    """一段录音的词行与层（r73_read.py:85-94 的语句）"""
    W, toks, Cc, z = words(rec, clear_of_course); rc = np.asarray(z['rot_chest'], np.float64); env = np.asarray(z['env'], np.float64); R = L.word_rows(W, len(rc), env)
    if len(R['j']) == 0: return None
    e3 = np.quantile(R['prom'], [1 / 3, 2 / 3]); pr = np.searchsorted(e3, R['prom'], 'right')
    st = (((ri * 3 + R['pt']) * 3 + R['dt']) * 3 + pr) * 2 + R['prepause'].astype(np.int64)
    return dict(R=R, cat=Cc[R['j']], strata=st, rc=rc, n=len(rc), tok=[toks[j] for j in R['j']])


def W1_of(n, nb, seed):
    rng = np.random.default_rng(seed); return np.vstack([np.ones((1, n)), rng.multinomial(n, np.ones(n) / n, size=nb).astype(float)])   # == r73_read.py:97


def cmd_repro(A):
    """r73_read.cmd_read 的 classes / primary 部分（同语句、同输入）对已登记 R73_READ.json"""
    t0 = time.time(); ref = json.load(open(A.r73_read))
    metas = [json.load(open(p)) for p in sorted(L.CONV.glob('*.json'))]; use = [m for m in metas if m['ok'] and m['len_ok']]
    XC = []; CAT = []; STR = []; SPK = []; spk_ids = sorted({int(m['rec'].split('_')[0]) for m in use}); smap = {s: i for i, s in enumerate(spk_ids)}
    for ri, m in enumerate(use):
        r = rows_of(m['rec'], ri, clear_of_course=False)
        if r is None: continue
        XC.append(L.window_q(r['rc'], r['R']['w0'], r['R']['w1'])); CAT.append(r['cat']); STR.append(r['strata']); SPK.append(np.full(len(r['R']['j']), smap[int(m['rec'].split('_')[0])]))
    XC = np.concatenate(XC); CAT = np.concatenate(CAT); STR = np.concatenate(STR); SPK = np.concatenate(SPK); nS = len(spk_ids)
    W1 = W1_of(nS, R73.NB, R73.SEED); ctrl = ~CAT.any(1); ci = {c: i for i, c in enumerate(O.CATS)}; res = {}; bad = []
    for c in ('AFF', 'NEG'):
        ev = CAT[:, ci[c]]
        for j, q in enumerate(L.Q9):
            mine = R73.effect(XC[:, j], ev, ctrl, STR, SPK, W1); r_ = ref['classes'][c]['q'][q]; ok = all(mine[k] == r_[k] for k in mine)
            res[f'{c}|{q}'] = dict(mine=mine, equal=ok)
            if not ok: bad.append(f'{c}|{q}')
    out = dict(kind='R80_S11_BEAT_REPRO_R73', rule='r73_read 的语句在 r73 的全部录音上重算 AFF / NEG 的 Q9 效应，与 R73_READ.json 逐项（est / ci / p / n_used / n_speakers / sd_res / d / event_mean）相同',
               ref=A.r73_read, ref_md5=fmd5(A.r73_read), n_rows=int(len(XC)), n_recordings=len(use), n_speakers=nS, n_compared=len(res), not_equal=bad, checks=res, PASS=not bad,
               code=dict(read_beat=SELF_MD5, r73_lib=fmd5(L.__file__), r73_read=fmd5(R73.__file__)), secs=round(time.time() - t0, 1))
    json.dump(out, open(A.out, 'w'), indent=1, default=float); log('repro', out['PASS'], len(res), 'compared'); return 0 if out['PASS'] else 3


def cmd_read(A):
    t0 = time.time(); P = [p for p in A.persons.split(',') if p]; arms = dict(x.split('=', 1) for x in A.arm); roles = dict(x.split('=', 1) for x in A.arm_role)
    # ---- 配置、臂别（读任何流的数值之前；不过 → 退出码 3、不写结果）
    if not A.smoke and sorted(P) != sorted(p for p in A.holdout.split(',') if p): log('read_beat precheck: a readout without --smoke reads all three holdout speakers', P); return 3
    exp = parse_expect(A.expect_cfg); cfgbad = []; rolerec = {}
    if set(roles) != set(arms): log('read_beat precheck: --arm_role must name every arm', sorted(arms), sorted(roles)); return 3
    for a, d in arms.items():
        for p in P:
            js = json.load(open(Path(d) / p / f'{A.stream_name}.json')); s11 = js.get('s11') or {}
            c = dict(seeds=[int(x) for x in js.get('seeds', [])], nd=int(js.get('nd', -1)), bounds=s11.get('bounds'), units=s11.get('query_attr_units'), gamma_s=float(s11.get('gamma_s', -1)),
                     gamma_a=float(s11.get('gamma_a', -1)), production=bool(s11.get('production')))
            cfgbad += [(a, p, k, c.get(k), v) for k, v in exp.items() if c.get(k) != v]
            if js.get('semnull') is not False: cfgbad.append((a, p, 'semnull', js.get('semnull'), False))
            if s11.get('smoke') and not A.smoke: cfgbad.append((a, p, 'smoke stream (s11.smoke true) without --smoke'))
            wr = s11.get('wrapper'); sf = s11.get('split_file') or {}
            if not A.smoke and not (wr and sf and wr.get('split_md5') and wr.get('split_md5') == sf.get('md5')): cfgbad.append((a, p, 'wrapper / split', wr, sf))   # 包装记录与流记录是同一份分组文件
            cks = [kv.split('=', 1)[1] for kv in str(js.get('ck', '')).split(',') if '=' in kv]; want = roles[a]
            if want.startswith('path:'):
                if not A.smoke: cfgbad.append((a, p, 'path roles only with --smoke')); continue
                got = ['ok' if want[5:] in c_ else 'no' for c_ in cks]; okr = bool(cks) and all(g == 'ok' for g in got)
            else:
                got = [ckpt_role(c_) for c_ in cks]; okr = bool(cks) and all(g == want for g in got)
            rolerec[f'{a}/{p}'] = dict(want=want, got=got, ckpts=cks)
            if not okr: cfgbad.append((a, p, 'arm role', want, got))
    if cfgbad: log('read_beat precheck: configuration / roles differ, nothing written', cfgbad[:6]); return 3
    for spec in A.mean:                                                                     # 三组平均的各臂检查点互不相同
        nm, lst = spec.split('=', 1); ms = lst.split(',')
        if any(m not in arms for m in ms): log('read_beat precheck: --mean names arms that are not read', spec); return 3
        cks_m = [frozenset(c_ for k, v in rolerec.items() if k.split('/')[0] == m for c_ in v['ckpts']) for m in ms]
        if len(set(cks_m)) != len(ms) or any(not x for x in cks_m) or any(a_ & b_ for i, a_ in enumerate(cks_m) for b_ in cks_m[i + 1:]):
            log('read_beat precheck: the arms of --mean', nm, 'do not use three distinct checkpoints'); return 3
    out = dict(kind='R80_S11_BEAT_HOLDOUT', descriptive=True, plan='增补 5 第 3 节 / 增补 8 第 4 节 / 增补 9 第 1 节 / 增补 10 第 3 节（只描述，不作判据）', persons=P, arms=arms, quantities=list(QS),
               boot=dict(B=A.nb, seed=A.seed, cluster='该人的录音（逐人）；三人合并也按录音聚类'), per_person={}, pooled=None,
               expect_cfg=exp, roles=rolerec,
               note=('肯定窗口数（BEAT_TAB kind==1 的口径）：留出三人共 348 个，2_scott 290 个（83%）；按“能成窗的窗口”口径为 343 / 285（第 9 步训练记录 '
                     's9.beat_holdout_log.aff_n = 343）。本读数实际进入的是词级事件（per_person.n_aff_events），2_scott 也约占八成；21_ayana 只有 1 段录音。读数主要是一个人的，按人分开报。'
                     '真人 = 动作捕捉的头相对上胸转动；模型 = 仅预训练层、不微调。'),
               deviations_from_r73=['区间按录音聚类（r73 按说话人聚类；留出侧逐人读数无法按人聚类）；21_ayana 只有 1 段录音，区间退化为点',
                                    '模型流先对路径取平均，再算窗口量（r73 没有模型臂，这一步是新加的）',
                                    '词表清掉 "of course" 里的 AFF（沿用 prepare_beat 的 words_of）；repro 一支按 r73 原样不清'],
               notes_audit3=['7_sophie 只有 2 段录音，按录音重抽只有三种组合，那个区间同样不能当区间读（21_ayana 1 段，区间是一个点）',
                             '生成时换算用的逐人均值 / 标准差（persons_beat.npz = BEAT_TAB 的 spk_mu / spk_sd）与片段 off 都取自被读数的录音本身',
                             '生成走了 beat/synthesize_beat.py 包装入口、在进程内把分组文件换成 SPLIT_BEAT.json（md5 38d36517）；流 json 的 s11.wrapper 与 RUN 记录里有这条'],
               streams={})
    ALL = {k: [] for k in ('real', 'cat', 'strata', 'clu', 'n_rows')}; ALLm = {a: [] for a in arms}; clu0 = 0
    for p in P:
        recs = [str(u) for u in json.load(open(Path(A.targets) / 'TARGETS_BEAT.json'))['persons'][p]['recordings']]
        Xr, CAT, STR, CLU = [], [], [], []; Xm = {a: [] for a in arms}
        zs = {a: np.load(Path(d) / p / f'{A.stream_name}.npz') for a, d in arms.items()}
        js = {a: json.load(open(Path(d) / p / f'{A.stream_name}.json')) for a, d in arms.items()}
        for a in arms:
            out['streams'][f'{a}/{p}'] = dict(file=str(Path(arms[a]) / p / f'{A.stream_name}.npz'), md5=fmd5(Path(arms[a]) / p / f'{A.stream_name}.npz'), ck=js[a].get('ck'),
                                              semnull=js[a].get('semnull'), seeds=js[a].get('seeds'), nd=js[a].get('nd'), production=(js[a].get('s11') or {}).get('production'))
            assert js[a].get('semnull') is False, (a, p, 'the holdout readout uses semantics-on streams')
        for ri, rec in enumerate(recs):
            r = rows_of(rec, ri)
            if r is None: continue
            Xr.append(L.window_q(r['rc'], r['R']['w0'], r['R']['w1'])); CAT.append(r['cat']); STR.append(r['strata']); CLU.append(np.full(len(r['R']['j']), ri))
            for a in arms:
                z = zs[a]; units = [s['unit'] for s in js[a]['spans']]; i = units.index(rec); o = z['off']; assert int(o[i + 1] - o[i]) == r['n'], (a, p, rec, 'frames')
                rot = np.asarray(z['rot'][:, o[i]:o[i + 1]], np.float64); assert np.isfinite(rot).all()
                Xm[a].append(np.mean([L.window_q(rot[k], r['R']['w0'], r['R']['w1']) for k in range(rot.shape[0])], axis=0))     # 改动 (3)：先对路径平均
        Xr = np.concatenate(Xr); CAT = np.concatenate(CAT); STR = np.concatenate(STR); CLU = np.concatenate(CLU); Xm = {a: np.concatenate(v) for a, v in Xm.items()}
        nC = int(CLU.max()) + 1; W1 = W1_of(nC, A.nb, A.seed); ctrl = ~CAT.any(1); ev = CAT[:, AFF]; jq = {q: L.Q9.index(q) for q in QS}
        pr = dict(n_recordings=nC, n_rows=int(len(Xr)), n_aff_events=int(ev.sum()), n_controls=int(ctrl.sum()), note=('只有 1 段录音：区间退化为点' if nC == 1 else ''),
                  real={q: R73.effect(Xr[:, jq[q]], ev, ctrl, STR, CLU, W1) for q in QS}, arms={a: {q: R73.effect(Xm[a][:, jq[q]], ev, ctrl, STR, CLU, W1) for q in QS} for a in arms},
                  control_level=dict(real={q: float(Xr[ctrl, jq[q]].mean()) for q in QS}, **{a: {q: float(Xm[a][ctrl, jq[q]].mean()) for q in QS} for a in arms}))
        out['per_person'][p] = pr; log(p, 'rows', len(Xr), 'aff events', int(ev.sum()))
        ALL['real'].append(Xr); ALL['cat'].append(CAT); ALL['strata'].append(STR + 10 ** 6 * len(ALL['n_rows'])); ALL['clu'].append(CLU + clu0); ALL['n_rows'].append(len(Xr)); clu0 += nC
        for a in arms: ALLm[a].append(Xm[a])
    Xr = np.concatenate(ALL['real']); CAT = np.concatenate(ALL['cat']); STR = np.concatenate(ALL['strata']); CLU = np.concatenate(ALL['clu']); W1 = W1_of(clu0, A.nb, A.seed)
    ctrl = ~CAT.any(1); ev = CAT[:, AFF]; jq = {q: L.Q9.index(q) for q in QS}
    out['pooled'] = dict(n_recordings=clu0, n_rows=int(len(Xr)), n_aff_events=int(ev.sum()), real={q: R73.effect(Xr[:, jq[q]], ev, ctrl, STR, CLU, W1) for q in QS},
                         arms={a: {q: R73.effect(np.concatenate(ALLm[a])[:, jq[q]], ev, ctrl, STR, CLU, W1) for q in QS} for a in arms})
    if A.mean:                                                                              # 三组点估计的平均（区间只按组各自给）
        gm = {}
        for spec in A.mean:
            nm, lst = spec.split('=', 1); ms = lst.split(',')
            gm[nm] = dict(arms=ms, per_person={p: {q: float(np.mean([out['per_person'][p]['arms'][m][q]['est'] for m in ms])) for q in QS} for p in P},
                          pooled={q: float(np.mean([out['pooled']['arms'][m][q]['est'] for m in ms])) for q in QS})
        out['group_mean'] = dict(rule='三组（G1–G3）点估计的算术平均；区间只按组各自给（增补 10 第 3 节）', means=gm)
    out['code'] = dict(read_beat=SELF_MD5, r73_lib=fmd5(L.__file__), r73_read=fmd5(R73.__file__), md5_when='process start (read_beat)'); out['secs'] = round(time.time() - t0, 1)
    json.dump(out, open(A.out, 'w'), indent=1, default=float, ensure_ascii=False); log('wrote', A.out, fmd5(A.out)); return 0


def main():
    ap = argparse.ArgumentParser(description='留出 BEAT 说话人的真实肯定词读数（r73 语句；只描述）')
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('repro', help='r73 语句对参照结果 R73_READ.json 的复现核对'); p.add_argument('--r73_read', default=str(J / 'r73_beatpc/out/R73_READ.json'), help='R73_READ.json')
    p.add_argument('--out', required=True, help='结果 json')
    p = sub.add_parser('read', help='留出说话人读数'); p.add_argument('--targets', required=True, help='make_beat_targets.py 的输出目录（TARGETS_BEAT.json）')
    p.add_argument('--arm', action='append', default=[], help='臂 NAME=流目录（<目录>/<P>/<流名>.npz）'); p.add_argument('--stream_name', default='PTB_G30', help='流文件名（不含 .npz）')
    p.add_argument('--holdout', default=','.join(HOLD), help='held-out BEAT speakers, comma separated (default the three of the paper); a readout without --smoke reads all of them')
    p.add_argument('--persons', default=','.join(HOLD), help='留出说话人'); p.add_argument('--nb', type=int, default=R73.NB, help='重抽次数（r73：10,000）')
    p.add_argument('--seed', type=int, default=R73.SEED, help='重抽种子（r73：73001）'); p.add_argument('--out', required=True, help='结果 json')
    p.add_argument('--smoke', action='store_true', help='冒烟：可用 path 臂别、不要求包装记录')
    p.add_argument('--expect_cfg', default='seeds=3,nd=4,bounds=pop,units=ref,gamma_s=3.0,gamma_a=1.5', help='每条流 json 里必须是这些配置')
    p.add_argument('--arm_role', action='append', default=[], help='NAME=control|beat（检查点训练 json 的 s9.beat）；--smoke 下可写 NAME=path:<检查点路径字样>')
    p.add_argument('--mean', action='append', default=[], help='NAME=a1,a2,a3：三组点估计的平均')
    A = ap.parse_args()
    if Path(A.out).exists(): raise SystemExit(f'{A.out} exists')
    return dict(repro=cmd_repro, read=cmd_read)[A.cmd](A)


if __name__ == '__main__':
    sys.exit(main())
