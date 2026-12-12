#!/usr/bin/env python3
"""留出 BEAT 说话人的生成入口：原样调用已登记的 s11/synthesize_motion.py 的 main()，只在本进程里把它的分组文件常量换成 BEAT 的分组文件。

为什么另写：BEAT 留出说话人不在 22 人的分组文件里。本入口先把 s11lib.common11 的 SPLIT40 / SPLIT40_MD5 设成 --beat_split 指的文件及其 md5，
再把其余参数原样交给 synthesize_motion.main()（--beat_split 须同时作为 --split_file 传入）；另核对 --persons 都是留出说话人、新写的流记录里的分组
md5 与本入口记下的相同。生成语句、门、存盘一概不变。
用法：synthesize_beat.py --beat_split <SPLIT_BEAT.json> -- <synthesize_motion.py 的参数（--split_file 同一文件、--person_shards 指 make_beat_targets 的输出目录）>
--persons 须在 --holdout（缺省为三位留出说话人）之内；
  把“走了包装入口、替换了分组文件”写进环境变量 S11_WRAPPER，synthesize_motion.py 记进流 json 的 s11.wrapper 与 RUN 记录。"""
import sys, os, argparse, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent; S11 = HERE.parent; S8 = S11.parent / 's8'
for _p in (str(S8), str(S11)):
    if _p not in sys.path: sys.path.insert(0, _p)
_REPO = str(Path(__file__).resolve().parents[2])
if _REPO not in sys.path: sys.path.append(_REPO)
import gtlib.paths                                                                         # noqa: E402,F401  (先取走根目录参数，再解析本入口的参数)


def fmd5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


HOLD = ('2_scott', '21_ayana', '7_sophie')                                                 # 的留出说话人


def opt_value(rest, name):
    """value of a synthesize_motion option in the pass-through arguments (--name value or --name=value); None if absent"""
    for i, a in enumerate(rest):
        if a == name: return rest[i + 1] if i + 1 < len(rest) else None
        if a.startswith(name + '='): return a.split('=', 1)[1]
    return None


def main():
    ap = argparse.ArgumentParser(description='留出 BEAT 说话人的生成（synthesize_motion.main 原样，分组文件换成 BEAT 的）')
    ap.add_argument('--beat_split', required=True, help='make_beat_targets.py 写的 SPLIT_BEAT.json')
    ap.add_argument('--holdout', default=','.join(HOLD), help='held-out BEAT speakers, comma separated (default the three of the paper); --persons must be among them')
    ap.add_argument('rest', nargs=argparse.REMAINDER, help='synthesize_motion.py 的参数（放在 -- 之后）')
    A = ap.parse_args(); rest = A.rest[1:] if A.rest[:1] == ['--'] else A.rest
    sf_ = opt_value(rest, '--split_file')
    if not sf_ or os.path.realpath(sf_) != os.path.realpath(A.beat_split): raise SystemExit('synthesize_beat: pass the same file as --beat_split and --split_file')
    sm = fmd5(A.beat_split)
    pp_ = opt_value(rest, '--persons')
    if not pp_: raise SystemExit('synthesize_beat: --persons is required')
    PP = [p for p in pp_.split(',') if p]
    HO = [p for p in A.holdout.split(',') if p]
    if not PP or any(p not in HO for p in PP): raise SystemExit(f'synthesize_beat: --persons must be among the holdout speakers {HO}: {PP}')
    import json
    from s11lib import common11 as C11
    orig = dict(SPLIT40=str(C11.SPLIT40), SPLIT40_MD5=C11.SPLIT40_MD5)
    C11.SPLIT40 = Path(A.beat_split); C11.SPLIT40_MD5 = sm
    os.environ['S11_WRAPPER'] = json.dumps(dict(entry='beat/synthesize_beat.py', entry_md5=fmd5(__file__), replaced='s11lib.common11.SPLIT40 / SPLIT40_MD5', original=orig,
                                                split_file=str(A.beat_split), split_md5=sm, persons=PP))
    import synthesize_motion as SM
    print('synthesize_beat: split', A.beat_split, C11.SPLIT40_MD5, 'synthesize_motion', fmd5(SM.__file__), flush=True)
    sys.argv = [SM.__file__] + list(rest); t0 = __import__('time').time(); rc = SM.main()
    out_ = opt_value(rest, '--out')
    if not rc and out_:                                                                      # 流记录的分组文件 md5 == 包装记录的分组 md5（同一份分组文件）
        bad = []; n = 0
        for f in sorted(Path(out_).glob('*/*.json')):
            if f.stat().st_mtime < t0: continue
            s11 = (json.load(open(f)).get('s11') or {}); sf = s11.get('split_file') or {}; wr = s11.get('wrapper') or {}
            if not s11: continue
            n += 1
            if not (sf.get('md5') == sm and wr.get('split_md5') == sm): bad.append(str(f))
        if not n: raise SystemExit(f'synthesize_beat: no stream record written by this run was found under {out_}')
        if bad: raise SystemExit(f'synthesize_beat: stream records do not carry the split file {sm}: {bad[:3]}')
    return rc


if __name__ == '__main__':
    sys.exit(main())
