#!/usr/bin/env python3
"""表情参数流的读数（处理器；参数层，生成与真人在同一批测试片段的帧上比较，不渲染）。

子命令：
  frag       AU04–07 与眉的四个距离（gtlib/expr/metrics.py frag_metrics：D_dist、D_dyn、D_vel、D_cpl），四个臂 FRAG（本方法）/ SHUF / XID / CONST
             （synthesize_expr.py --controls 写的对照）。每个量先逐人算，再按人重抽（--nboot 次，种子 --seed）给差值的区间：
             primary.P1 = FRAG − XID 的 D_dist、primary.P2 = FRAG − SHUF 的 D_cpl（--primary_level，缺省 97.5%）；
             descriptive = FRAG 对三个对照的四个量（--level）；strata = P1 在“测试与库来自不同录像 / 同一录像”的人里分开算（各至少 3 人时）。
  intensity  AU01/02/04/05/06/07 的 D_dist、D_dyn（逐 AU 与平均；perstream = 每条流各自对真人再平均，pooled 只描述）与眨眼率（真人与生成）；
             --arm 名=模板 可加入同格式（含 brow、FRAG、a45、T）的其他流，给“本流 − 该流”的配对区间（按人重抽与配对 t，--level）。
真人一侧：逐人分片测试片段（段数 >= 17）的帧；AU 取 <of_dir>/<录像单元>.csv（不合格帧插值），frag 的眉取分片 frames.pose[:, 6:8]。
--fake：真人数值换成随机数（|N(0,1)|，种子 = 人物在分组文件里的序号），csv 只读 success / confidence 两列算合格帧比例；用于先走通整条读数路径。

用法：python -I -B expr/read_expr.py frag --expr_dir D [--stream NEW_G30] [--fake] --out F --runtime_root R --data_root J
      python -I -B expr/read_expr.py intensity --expr_dir D [--arm NAME=<模板，{P} = 人物>] --out F ..."""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 仓库根（gtlib）
sys.dont_write_bytecode = True
from gtlib import paths                                                              # noqa: E402  先取走根目录参数
import json                                                                          # noqa: E402
import time                                                                          # noqa: E402
import argparse                                                                      # noqa: E402
from pathlib import Path                                                             # noqa: E402
import numpy as np                                                                   # noqa: E402
from gtlib.expr import ParamGroup, resolve, split_persons, person_list, AU4, AU7     # noqa: E402
from gtlib.expr import library as L                                                  # noqa: E402
from gtlib.expr import openface as OF                                                # noqa: E402
from gtlib.expr import metrics as MT                                                 # noqa: E402

log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
ARMS = ['FRAG', 'SHUF', 'XID', 'CONST']
MET = ['D_dist', 'D_dyn', 'D_vel', 'D_cpl']
QS = ['D_dist', 'D_dyn']


class InputParams(ParamGroup):
    HELP = dict(
        expr_dir='表情参数流目录（synthesize_expr.py 的 --out_dir；<expr_dir>/<P>/EXPR_<stream>.npz）',
        stream='流名（文件 EXPR_<stream>.npz）',
        shard_dir='逐人分片目录（真人一侧取测试片段）',
        of_dir='OpenFace csv 目录',
        split_file='人物分组文件；空 = gtlib.paths.split_file()',
        persons='读哪些人，逗号分隔；空 = 分组文件里的全体人物',
        fake='真人数值换成随机数（只走通读数路径，不读真人 AU）',
        nboot='按人重抽次数', seed='重抽种子', level='区间水平（百分数）',
        out='输出 json',
    )

    def __init__(self, parser, seed):
        self.expr_dir = '<runtime_root>/r80_noqwen/s11/expr/A'; self.stream = 'NEW_G30'; self.shard_dir = '<runtime_root>/r80_noqwen/r40/b4'
        self.of_dir = '<runtime_root>/r30_hdtf/of'; self.split_file = ''; self.persons = ''; self.fake = False
        self.nboot = 10000; self.seed = seed; self.level = 95.0; self.out = ''
        super().__init__(parser, '输入与输出')


class FragParams(ParamGroup):
    HELP = dict(primary_level='P1、P2 两项的区间水平（百分数）')

    def __init__(self, parser):
        self.primary_level = 97.5
        super().__init__(parser, 'frag')


class IntParams(ParamGroup):
    HELP = dict(arm='其他同格式的流：名=路径模板（{P} = 人物），多个时空格分隔写在同一个 --arm 之后')
    NARGS = dict(arm='*'); TYPES = dict(arm=str)

    def __init__(self, parser):
        self.arm = []
        super().__init__(parser, 'intensity')


def setup(A):
    split = A.split_file or str(paths.split_file()); ALL = split_persons(split); P = person_list(A.persons, ALL)
    if not A.out: raise SystemExit('--out is required')
    return split, ALL, P, resolve(A.expr_dir), resolve(A.shard_dir), resolve(A.of_dir)


def real_part(s, of_dir, aus, fake, fr):
    """一个测试片段的真人 AU [n, len(aus)] 与合格帧比例；fake 时为随机数"""
    csv = of_dir / f"{s['unit']}.csv"; a, n = int(s['a']), int(s['n'])
    if fake: ok = OF.read_ok(csv, a, n); return np.abs(fr.normal(size=(n, len(aus)))), float(ok.mean())
    return OF.read_au(csv, aus, a, n)


def cmd_frag(A):
    split, ALL, P, expr_dir, shard_dir, of_dir = setup(A); n_p = len(P)
    V = np.zeros((n_p, len(ARMS), 4)); SDR = np.zeros((n_p, len(ARMS), 4)); CG = np.zeros((n_p, len(ARMS), 8)); CR = np.zeros((n_p, 8)); cross = np.zeros(n_p, bool); okf = []
    for pi, p in enumerate(P):
        z = np.load(expr_dir / p / f'EXPR_{A.stream}.npz'); _, tr, te = L.load_shard(shard_dir, p); T = [int(s['n']) for s in te]
        assert [int(t) for t in z['T']] == T, (p, 'stream T != test pieces')
        miss = [a for a in ARMS if a not in z.files]
        if miss: raise SystemExit(f'{p}: {miss} missing in the expression stream; run synthesize_expr.py with --controls')
        fr = np.random.default_rng(ALL.index(p)); R4 = []; RB = []
        for s in te:
            X, okm = real_part(s, of_dir, AU4, A.fake, fr); okf.append(okm); R4.append(X); B_ = np.asarray(s['frames']['pose'], np.float64)[:, 6:8]
            RB.append(np.abs(fr.normal(size=B_.shape)) if A.fake else B_)
        R4 = np.concatenate(R4); RB = np.concatenate(RB); cross[pi] = not (set(s['video'] for s in te) & set(s['video'] for s in tr)); GB = z['brow'].astype(np.float64)
        for ai, a in enumerate(ARMS):
            G4 = z[a].astype(np.float64) if a != 'CONST' else np.tile(z['CONST'].astype(np.float64), (GB.shape[0], GB.shape[1], 1))
            m = MT.frag_metrics(G4, GB, R4, RB, T); V[pi, ai] = m[:4]; SDR[pi, ai] = m[4]; CG[pi, ai] = m[5]; CR[pi] = m[6]
        log('frag', p, 'cross-video' if cross[pi] else 'same-video')
    BI = np.random.default_rng(A.seed).integers(0, n_p, (A.nboot, n_p))

    def diff(a, b, mi, lvl, sub=None):
        x = V[:, ARMS.index(a), mi] - V[:, ARMS.index(b), mi]
        if sub is not None: x = x[sub]; bi = np.random.default_rng(A.seed + 1).integers(0, len(x), (A.nboot, len(x)))
        else: bi = BI
        return dict(a=a, b=b, metric=MET[mi], **MT.boot_ci(x, bi, lvl))
    out = dict(kind='EXPR_FRAG', fake=A.fake, n_persons=n_p, n_cross_video=int(cross.sum()), channels=AU4, arms=ARMS, metrics=MET, window_frames=MT.WINDOW,
               bootstrap=dict(n=A.nboot, seed=A.seed, unit='person'), real_ok_fraction=float(np.mean(okf)),
               arm_means={a: {m: float(V[:, ai, mi].mean()) for mi, m in enumerate(MET)} for ai, a in enumerate(ARMS)},
               primary=dict(P1=diff('FRAG', 'XID', 0, A.primary_level), P2=diff('FRAG', 'SHUF', 3, A.primary_level)),
               descriptive={f'{a}-{b} {MET[mi]}': diff(a, b, mi, A.level) for a, b in (('FRAG', 'XID'), ('FRAG', 'SHUF'), ('FRAG', 'CONST')) for mi in range(4)},
               strata=dict(P1_cross_video=diff('FRAG', 'XID', 0, A.level, cross) if cross.sum() >= 3 else None,
                           P1_same_video=diff('FRAG', 'XID', 0, A.level, ~cross) if (~cross).sum() >= 3 else None),
               within_window_sd_ratio_gen_over_real={a: {c: float(np.mean(SDR[:, ai, ci])) for ci, c in enumerate(AU4)} for ai, a in enumerate(ARMS)},
               coupling_real_mean=[float(x) for x in CR.mean(0)], coupling_gen_mean={a: [float(x) for x in CG[:, ai].mean(0)] for ai, a in enumerate(ARMS)},
               persons=P, per_person={m: V[:, :, mi].tolist() for mi, m in enumerate(MET)}, cross_video=cross.tolist(),
               inputs=dict(expr_dir=str(expr_dir), stream=A.stream, shard_dir=str(shard_dir), of_dir=str(of_dir), split_file=split, roots=paths.used()))
    Path(A.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(A.out, 'w'), indent=1); log('wrote', A.out)


def stack7(z):
    """表情流 -> [流, 帧, 7]：AU01 AU02 | AU04 05 06 07 | AU45"""
    return np.concatenate([z['brow'], z['FRAG'], z['a45'][..., None]], 2).astype(np.float64)


def cmd_intensity(A):
    split, ALL, P, expr_dir, shard_dir, of_dir = setup(A); cols = list(range(6)); aus6 = AU7[:6]
    arms = []
    for x in A.arm:
        nm, eq, tpl = x.partition('=')
        if not eq or not nm or '{P}' not in tpl: raise SystemExit(f'--arm {x!r}: expected NAME=<path template with {{P}}>')
        arms.append((nm, tpl))
    rows = {}
    for p in P:
        z = np.load(expr_dir / p / f'EXPR_{A.stream}.npz'); _, tr, te = L.load_shard(shard_dir, p); T = [int(s['n']) for s in te]
        assert [int(t) for t in z['T']] == T, (p, 'stream T != test pieces')
        fr = np.random.default_rng(ALL.index(p)); R = []; okf = []
        for s in te: X, okm = real_part(s, of_dir, AU7, A.fake, fr); R.append(X); okf.append(okm)
        R = np.concatenate(R); G = stack7(z)
        oa = MT.stream_q(G[..., :6], R[:, :6], T, cols, 'perstream', per_au=True)
        r = dict(ours=(float(oa[0].mean()), float(oa[1].mean())), ours_pooled=MT.stream_q(G[..., :6], R[:, :6], T, cols, 'pooled'),
                 per_au=dict(D_dist=dict(zip(aus6, oa[0].tolist())), D_dyn=dict(zip(aus6, oa[1].tolist()))),
                 blink_rate=dict(real=MT.blink_rate(R[:, 6], T), ours=float(np.mean([MT.blink_rate(G[s, :, 6], T) for s in range(G.shape[0])]))),
                 real_ok_fraction=float(np.mean(okf)), cross_video=not (set(s['video'] for s in te) & set(s['video'] for s in tr)), frames=int(sum(T)), arms={})
        for nm, tpl in arms:
            za = np.load(tpl.replace('{P}', p)); assert [int(t) for t in za['T']] == T, (p, nm, 'stream T != test pieces')
            Ga = stack7(za); qa = MT.stream_q(Ga[..., :6], R[:, :6], T, cols, 'perstream')
            r['arms'][nm] = dict(q=qa, blink_rate=float(np.mean([MT.blink_rate(Ga[s, :, 6], T) for s in range(Ga.shape[0])])))
        rows[p] = r; log('intensity', p)
    R_ = [rows[p] for p in P]
    out = dict(kind='EXPR_INT', fake=A.fake, n_persons=len(P), persons=P, aus=aus6, quantities=QS, window_frames=MT.WINDOW, mode='perstream',
               means=dict(ours={q: float(np.mean([r['ours'][qi] for r in R_])) for qi, q in enumerate(QS)},
                          ours_pooled={q: float(np.mean([r['ours_pooled'][qi] for r in R_])) for qi, q in enumerate(QS)},
                          **{nm: {q: float(np.mean([r['arms'][nm]['q'][qi] for r in R_])) for qi, q in enumerate(QS)} for nm, _ in arms}),
               blink_rate_means=dict(real=float(np.mean([r['blink_rate']['real'] for r in R_])), ours=float(np.mean([r['blink_rate']['ours'] for r in R_])),
                                     **{nm: float(np.mean([r['arms'][nm]['blink_rate'] for r in R_])) for nm, _ in arms}),
               paired={nm: {q: MT.ci2([r['ours'][qi] - r['arms'][nm]['q'][qi] for r in R_], A.nboot, [A.seed, ai, qi], A.level) for qi, q in enumerate(QS)}
                       for ai, (nm, _) in enumerate(arms)},
               per_person=rows, bootstrap=dict(n=A.nboot, seed=A.seed, unit='person'),
               inputs=dict(expr_dir=str(expr_dir), stream=A.stream, arms=dict(arms), shard_dir=str(shard_dir), of_dir=str(of_dir), split_file=split, roots=paths.used()))
    Path(A.out).parent.mkdir(parents=True, exist_ok=True); json.dump(out, open(A.out, 'w'), indent=1); log('wrote', A.out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sub = ap.add_subparsers(dest='cmd', required=True)
    p1 = sub.add_parser('frag', help='AU04–07 与眉的四个距离，本方法对三个对照臂'); ip1 = InputParams(p1, 78010); fp = FragParams(p1)
    p2 = sub.add_parser('intensity', help='六个 AU 的 D_dist / D_dyn 与眨眼率；可加其他流做配对比较'); ip2 = InputParams(p2, 87010); xp = IntParams(p2)
    a = ap.parse_args()
    if a.cmd == 'frag':
        A = ip1.extract(a); A.primary_level = fp.extract(a).primary_level; cmd_frag(A)
    else:
        A = ip2.extract(a); A.arm = xp.extract(a).arm; cmd_intensity(A)


if __name__ == '__main__':
    main()
