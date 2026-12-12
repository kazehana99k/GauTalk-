#!/usr/bin/env python3
"""由头部生成流合成表情参数流（处理器，不训练，没有可训练参数）。

输入：头部生成流 <gen_dir>/<P>/<stream>.npz（synthesize_motion.py 写的；只读其中的 tok_* 与 T、seeds、nd、rot）、
      本人表情库 <lib_dir>/<P>.npz 与 <P>_au4.npz（build_expr_lib.py 写的）、逐人分片（核对目标片段帧数）。
每段按模型生成的条件（段长、首尾眉部水平、眨眼标志与位置）在本人库里检索最近的一行，眉的段内形状、眨眼波形与 AU04–07 整段曲线都取这一行
（规则见 gtlib/expr/realise.py）；按条件选取，不是随机。
输出 <out_dir>/<P>/EXPR_<stream>.npz：
  brow [流, 帧, 2]（AU01、AU02）、a45 [流, 帧]（AU45_r）、FRAG [流, 帧, 4]（AU04–07）、T（各目标片段帧数）、src（生成流文件 md5）、lib_md5（所用库文件 md5）；
  --controls 时另有 SHUF、XID [流, 帧, 4]、CONST [4]、donor（XID 的供体）：只供 read_expr.py frag 的对照，不是方法的输出。
  --export_render 时另存 <P>/EXPR_<stream>_au.npy [流, 帧, 6]，顺序 AU01 AU04 AU05 AU06 AU07 AU45（渲染器读的六个量；AU02 只用于检索）。
流的顺序与生成流的 rot 相同（种子 × 路径），帧是各目标片段依次相接。

用法：python -I -B expr/synthesize_expr.py --gen_dir D --stream NEW_G30 [--lib_dir D] [--persons A,B] [--controls] [--export_render] --out_dir D --runtime_root R --data_root J"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))   # 仓库根（gtlib）
sys.dont_write_bytecode = True
from gtlib import paths                                                              # noqa: E402  先取走根目录参数
import json                                                                          # noqa: E402
import time                                                                          # noqa: E402
import argparse                                                                      # noqa: E402
import numpy as np                                                                   # noqa: E402
from gtlib.expr import ParamGroup, resolve, split_persons, person_list               # noqa: E402
from gtlib.expr import library as L                                                  # noqa: E402
from gtlib.expr import realise as RZ                                                 # noqa: E402

log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


class SynthParams(ParamGroup):
    HELP = dict(
        gen_dir='头部生成流目录（<gen_dir>/<P>/<stream>.npz；train.sh 的 GEN_OUT/<ARM>）',
        stream='生成流文件名（不含 .npz），如 NEW_G30（语义打开）、NEW_NULL（语义置空）',
        lib_dir='本人表情库目录（build_expr_lib.py 的 --out_dir）',
        shard_dir='逐人分片目录（<P>.pkl；只用其测试片段的帧数核对生成流）',
        split_file='人物分组文件；空 = gtlib.paths.split_file()',
        persons='合成哪些人，逗号分隔；空 = 分组文件里的全体人物',
        controls='另合成三个对照臂 SHUF / XID / CONST（read_expr.py frag 需要；XID 要分组文件全体人物的库）',
        export_render='另存渲染器用的六个量 EXPR_<stream>_au.npy',
        out_dir='输出目录（<out_dir>/<P>/EXPR_<stream>.npz）',
    )

    def __init__(self, parser):
        self.gen_dir = '<runtime_root>/r80_noqwen/s11/gen/A'; self.stream = 'NEW_G30'; self.lib_dir = '<runtime_root>/r80_noqwen/expr/lib'
        self.shard_dir = '<runtime_root>/r80_noqwen/r40/b4'; self.split_file = ''; self.persons = ''; self.controls = False; self.export_render = False
        self.out_dir = '<runtime_root>/r80_noqwen/s11/expr/A'
        super().__init__(parser, '表情合成')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); sp = SynthParams(ap); A = sp.extract(ap.parse_args())
    gen_dir, lib_dir, shard_dir, out = resolve(A.gen_dir), resolve(A.lib_dir), resolve(A.shard_dir), resolve(A.out_dir)
    split = A.split_file or str(paths.split_file()); ALL = split_persons(split); P = person_list(A.persons, ALL)
    rec = dict(args=vars(A), split_file=split, roots=paths.used(), persons={})
    for p in P:
        _, _, te = L.load_shard(shard_dir, p); T = [int(s['n']) for s in te]; f = gen_dir / p / f'{A.stream}.npz'; z = dict(np.load(f))
        lib = RZ.Lib(lib_dir / f'{p}.npz'); l4 = RZ.Lib4(lib_dir / f'{p}_au4.npz'); ctl = None; extra = {}
        if A.controls:
            pi = ALL.index(p); dn = ALL[(pi + RZ.XID_SHIFT) % len(ALL)]
            ctl = dict(pi=pi, donor_lib=RZ.Lib(lib_dir / f'{dn}.npz'), donor_l4=RZ.Lib4(lib_dir / f'{dn}_au4.npz'))
            extra = dict(CONST=l4.med.astype(np.float32), donor=np.array(dn))
        Y = RZ.realise_person(z, T, lib, l4, ctl)
        (out / p).mkdir(parents=True, exist_ok=True); g = out / p / f'EXPR_{A.stream}.npz'
        np.savez(g, **Y, **extra, T=np.asarray(T), src=np.array(L.fmd5(f)), lib_md5=np.array(lib.md5))
        if A.export_render:
            np.save(out / p / f'EXPR_{A.stream}_au.npy', np.concatenate([Y['brow'][..., :1], Y['FRAG'], Y['a45'][..., None]], 2).astype(np.float32))
        rec['persons'][p] = dict(streams=int(Y['brow'].shape[0]), frames=int(sum(T)), donor=str(extra['donor']) if extra else None, md5=L.fmd5(g))
        log('expr', p, rec['persons'][p]['streams'], 'streams', rec['persons'][p]['frames'], 'frames')
    out.mkdir(parents=True, exist_ok=True); json.dump(rec, open(out / f'EXPR_RUN_{A.stream}.json', 'w'), indent=1, default=str); log('wrote', out)


if __name__ == '__main__':
    main()
