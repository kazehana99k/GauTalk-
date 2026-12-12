#!/usr/bin/env python3
"""重定向层。

用途：冻结库（sg/p4/build/p4lib 或 sg/p3/base/p3lib）在 import 时就把输入路径算成模块全局量。新入口程序在 import 这些模块之后、读任何数据之前
      调 install(args, mods)，按命令行参数改写这些全局量，并把每一项“原值 -> 新值”记进返回的 dict（写进输出 json 的 redirect 字段）。
      --paths original 时什么都不改（G-EQ-OFF）。本文件是全部模块全局量改写的唯一所在（附二第 2 条）。
入口断言：四个缓存 p2b_common._D、p2b_common._MM、p3_common._SEM、p4_common._ATTR 为空；进程里 p2b_common / p3_common 只载入一份、
      且来自 --lib 指定的库目录。
改写表：C.FE / ES_FILE / EM_FILE；P3.CLASSES / CLASSES_MD5 / KCLS；C.load_slot -> load_slot_r80（split 8 哨兵）；P3.EMT_FILE / EMT_ROWS；
      P3.LEGAL_REF / LEGAL_REF_MD5；P4C.ATTR_DIR；P3._SEM 预置（不调 p3sem.load_sem，不打开 semantic_frames.npy / semantic_columns.json）。
      HDTF 一侧（--h2set、--hdtf_shards、--hdtf_attr、--person_attr）属第 9–10 步，本轮未实现。
import 时不读盘、不断言、不装钩子。"""
import os, sys, hashlib
from pathlib import Path
import numpy as np
from gauhead import config as CF
from gtlib import heldout as HO

STATE = dict(sentinel=None)
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()


def assert_caches_empty(C, P3, P4C):
    """install() 第一件事"""
    assert not C._D, 'p2b_common._D already filled'            # p2b_common.py:62
    assert not C._MM, 'p2b_common._MM already filled'          # p2b_common.py:94
    assert not P3._SEM, 'p3_common._SEM already filled'        # p3_common.py:69
    if P4C is not None: assert not P4C._ATTR, 'p4_common._ATTR already filled'   # p4_common.py:44


def assert_single_copy(lib_dir):
    """p2b_common / p3_common 各只载入一份，且就是 --lib 那一份（P3L 与 P4L 有同名副本）"""
    lib_dir = os.path.realpath(str(lib_dir))
    for name in ('p2b_common', 'p3_common'):
        m = sys.modules.get(name); assert m is not None, f'{name} not imported'
        f = os.path.realpath(m.__file__); assert os.path.dirname(f) == lib_dir, (name, f, lib_dir)
    for name, m in list(sys.modules.items()):
        f = getattr(m, '__file__', None) or ''
        if os.path.basename(f) in ('p2b_common.py', 'p3_common.py') and name not in ('p2b_common', 'p3_common'):
            raise AssertionError(f'second copy of {os.path.basename(f)} loaded as {name}: {f}')


SPLIT_ENV = CF.SPLIT_ENV


def assert_splits(P3):
    """冻结库实际的拟合划分 = split 0–6、验证划分 = split 7（环境变量可悄悄改它们，所以这里断言变量未设）"""
    bad = [k for k in SPLIT_ENV if k in os.environ]
    assert not bad, f'split / path environment variables must be unset: {bad}'
    assert tuple(int(x) for x in P3.FIT) == (0, 1, 2, 3, 4, 5, 6) and int(P3.SEL) == 7, (P3.FIT, P3.SEL)


def seg_split(C):
    """每段所属 split（只用 spans.json 的 split 标签，不读数据列）"""
    D = C.data(); out = np.full(CF.NSEG_ALL, -1, np.int64)
    for s in D.spans: out[s['ss']:s['ss'] + s['nseg']] = s['split']
    return out


def make_load_slot_r80(C, orig_load_slot):
    """读文件 -> 断言长度、split 0–7 行在 [0, K)；本流程（D80 下）的类别表另断言 split 8 行 == -1（占位值），
    并在内存里把它们换成哨兵 SENT = 1 << 40。任何类别表的 split 8 行都无条件换成哨兵（不读其原值）；只对本流程的表
    另核 -1 占位值（G-EQ-ON 上替换行数因此也是 6,623）。'dir7' 照原函数。"""
    def load_slot_r80(name, path=None, K=None):
        if name == 'dir7': return orig_load_slot(name, path, K)
        assert path is not None and K is not None, 'non-dir7 slots need --classes and --K'
        sp = seg_split(C); ok07 = (sp >= 0) & (sp <= 7); s8 = sp == 8
        rp = os.path.realpath(str(path)); ours = rp.startswith(os.path.realpath(str(CF.D80)) + '/')
        if ours:                                                                            # this lane's class tables hold the -1 placeholder in split-8 rows: check it, then fill
            raw = np.load(path, mmap_mode='r'); assert raw.shape == (CF.NSEG_ALL,)
            assert bool((np.asarray(raw[np.flatnonzero(s8)]) == -1).all()), 'split-8 rows of an r80 class table must be the -1 placeholder'
        c = HO.load_per_segment(path).astype(np.int64)                                     # registered tables: held-out (split 8, 9) rows filled with 0
        assert c.shape == (CF.NSEG_ALL,) and c[ok07].min() >= 0 and c[ok07].max() < K, (c.shape, int(c[ok07].min()), int(c[ok07].max()), K)
        c[s8] = CF.SENT; n = int(s8.sum())                                                  # 无条件替换，不以“文件在 D80 下”为条件；旧表的 split 8 行不读
        STATE['sentinel'] = dict(file=rp, r80_placeholder_file=ours, n_split8_rows=int(s8.sum()), n_replaced=n, sentinel=CF.SENT)
        return c, int(K)
    return load_slot_r80


def install(args, C, P3, P4C=None, lib_dir=None):
    """args：PathParams 的取值（paths、feats_dir、classes、emt、legal_mask、ref_sem、sem_zero、attr_dir）。返回 redirect 记录 dict。"""
    assert_caches_empty(C, P3, P4C)
    assert_splits(P3)
    rec = dict(mode=args.paths, items=[], splits=dict(FIT=list(P3.FIT), SEL=int(P3.SEL)))
    if args.paths == 'original':
        rec['note'] = 'G-EQ-OFF: no module global changed'; return rec

    def setv(mod, name, new):
        old = getattr(mod, name); setattr(mod, name, new); rec['items'].append(dict(target=f'{mod.__name__}.{name}', old=str(old), new=str(new)))

    fe = Path(args.feats_dir)
    setv(C, 'FE', fe); setv(C, 'ES_FILE', fe / CF.FN('speech_frames')); setv(C, 'EM_FILE', fe / CF.FN('motion_emb'))        # p2b_common.py:18,42（三个都要重设）
    cls = Path(args.classes)
    HO.register(cls, fe / CF.FN('motion_emb'), args.emt, Path(args.emt).with_name(Path(args.emt).stem + '_rows.npy'), Path(args.attr_dir) / 'out/attr_seg.npz')
    setv(P3, 'CLASSES', cls); setv(P3, 'CLASSES_MD5', C.fmd5(cls)); setv(P3, 'KCLS', 4)                    # p3_common.py:19-20
    setv(C, 'load_slot', make_load_slot_r80(C, C.load_slot))                                               # p2b_common.py:72-81
    emt = Path(args.emt)
    setv(P3, 'EMT_FILE', emt); setv(P3, 'EMT_ROWS', emt.with_name(emt.stem + '_rows.npy'))                  # p3_common.py:18
    lg = Path(args.legal_mask)
    setv(P3, 'LEGAL_REF', lg); setv(P3, 'LEGAL_REF_MD5', C.fmd5(lg)[:8])                                    # p3_common.py:21
    if P4C is not None: setv(P4C, 'ATTR_DIR', Path(args.attr_dir))                                         # p4_common.py:24
    if P4C is not None: P4C.STATS_REL = 'out/' + CF.FN('attr_stats')                                             # statistics file inside the attribute directory (gtlib default is unset; not a recorded redirect)
    # 参照说话人语义帧：预置 _SEM（p3_common.py:72-75），不调用 PS().load_sem / cols()
    sp = Path(args.ref_sem); S = np.load(sp, mmap_mode='r'); assert S.shape == (CF.NF_ALL, 41), S.shape
    P3._SEM['S'] = S; P3._SEM['md5'] = C.fmd5(sp)
    rec['items'].append(dict(target='p3_common._SEM', old='(empty; p3sem.load_sem on first use)', new=f'{sp} md5 {P3._SEM["md5"]}'))
    rec['sem_zero'] = check_sem_zero(C, S, args.sem_zero)
    return rec


def check_sem_zero(C, S, spec):
    """语义帧指定列在 split 0–7 全部行上恒为 0（split 8 行由 G-SEM80 在门进程里核对）"""
    if spec in ('', 'none', None): return dict(checked=False)
    a, b = (int(x) for x in spec.split(':')); D = C.data(); nz = 0; nrow = 0
    for s in D.spans:
        if s['split'] > 7: continue
        blk = np.asarray(S[s['fs']:s['fs'] + s['n']])[:, a:b]; nz += int(np.count_nonzero(blk)); nrow += len(blk)
    assert nz == 0, f'semantic columns {spec} not all zero on split 0-7 rows ({nz} non-zero)'
    return dict(checked=True, cols=spec, rows_split0_7=nrow, nonzero=nz)


def sem_md5(P3):
    """json 记录里的 sem_frames_md5：redirect 时取 _SEM['md5']，original 时照原语句"""
    return P3._SEM['md5'] if 'md5' in P3._SEM else P3.PS().cols()['md5'][CF.FN('sem_frames')]
