#!/usr/bin/env python3
"""建本人表情片段库（处理器，不训练）。

每个人只用自己的训练片段（逐人分片里 role == ft_tr、段数 >= 17 的片段）：眉部水平取分片的 frames.pose[:, 6:8]（OpenFace AU01_r / AU02_r），
眨眼与 AU04–07 取同一录像单元的 OpenFace csv（<of_dir>/<录像单元>.csv）。库的字段见 gtlib/expr/library.py。
输出：<out_dir>/<P>.npz（眉与眨眼）、<out_dir>/<P>_au4.npz（AU04–07）、<out_dir>/LIB_RUN.json（本次运行的参数与各人行数）。
对照臂的跨人供体按分组文件的全体人物定义，所以 synthesize_expr.py --controls 需要全体人物的库。

用法：python -I -B expr/build_expr_lib.py [--shard_dir D] [--of_dir D] [--split_file F] [--persons A,B] [--out_dir D] --runtime_root R --data_root J"""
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

log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


class LibParams(ParamGroup):
    HELP = dict(
        shard_dir='逐人分片目录（<P>.pkl；prepare 一步写的 D80/r40/b4）',
        of_dir='OpenFace csv 目录（<录像单元>.csv，需 confidence、success、AU01–07 与 AU45 的 _r、AU45_c 列）',
        split_file='人物分组文件；空 = gtlib.paths.split_file()（<data_root>/r40_multiid/out/SPLIT_R40.json）',
        persons='建哪些人的库，逗号分隔；空 = 分组文件里的全体人物',
        out_dir='输出目录',
    )

    def __init__(self, parser):
        self.shard_dir = '<runtime_root>/r80_noqwen/r40/b4'; self.of_dir = '<runtime_root>/r30_hdtf/of'; self.split_file = ''; self.persons = ''
        self.out_dir = '<runtime_root>/r80_noqwen/expr/lib'
        super().__init__(parser, '表情库')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter); lp = LibParams(ap); A = lp.extract(ap.parse_args())
    shard_dir, of_dir, out = resolve(A.shard_dir), resolve(A.of_dir), resolve(A.out_dir)
    split = A.split_file or str(paths.split_file()); P = person_list(A.persons, split_persons(split)); out.mkdir(parents=True, exist_ok=True)
    rec = dict(args=vars(A), split_file=split, roots=paths.used(), persons={})
    for p in P:
        _, tr, _ = L.load_shard(shard_dir, p)
        lib = L.build_brow_lib(tr, of_dir); f = out / f'{p}.npz'; np.savez(f, **lib, src=np.array([L.fmd5(shard_dir / f'{p}.pkl')]))
        a4 = L.build_au4(tr, of_dir, lib); f4 = out / f'{p}_au4.npz'; np.savez(f4, **a4, src_lib=np.array(L.fmd5(f)))
        rec['persons'][p] = dict(rows=int(len(lib['key'])), rows_with_blink=int(lib['hb'].sum()), frames=int(a4['frames']), lib_md5=L.fmd5(f), au4_md5=L.fmd5(f4))
        log('lib', p, rec['persons'][p]['rows'], 'rows')
    json.dump(rec, open(out / 'LIB_RUN.json', 'w'), indent=1, default=str); log('wrote', out)


if __name__ == '__main__':
    main()
