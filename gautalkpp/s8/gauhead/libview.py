#!/usr/bin/env python3
"""参照说话人缓存段表的“只含 split 0–7 行”视图。

用途：实现层特征统计（train_realiser.py stats）里 `rt_ld.LibConst(..., full=True)`（rt_ld.py:43）执行
      `S_s = np.asarray(D.S['s']); S_d = np.asarray(D.S['dur'])`，会把缓存段起点表、段时长表整表读进内存（含参照说话人 split 8 的 6,623 段）。
      本模块在调用 LibConst 之前，把已缓存的 Data 对象（p2b_common._D['D']，即 LibConst 内部 `C.data()` 取到的同一个对象）里的这两张表
      临时换成“只含 split 0–7 行”的普通数组：split ≤ 7 的段按段切片从内存映射里拷出，
      split 8 的行一律不读、填哨兵（整数表填该 dtype 的最小值，浮点表填 NaN）；LibConst 调用完毕后原样换回。
      LibConst 的语句一字不动；它只按片段库行号（split 0–6，G-SLOT80 已核）取 S_s[r] / S_d[r]，所以结果与整表读入时逐位相同
      （等价核对：新入口输出与现存 realiser_feat_stats.npz 逐位相同，门 G-EQ_stats07）。
      进入视图前断言：所给的库行号全部落在 split ≤ 7 的段里（否则抛错，不会读到哨兵）。
输入：Data 对象（obr_common.Data：.S 为段表字典、.spans 为段信息）、库行号。
输出：无文件；返回记录（替换了哪些表、拷贝的行数、填哨兵的行数），由调用者写进输出 json。
语句出处：段的 split 标签与段起止 = obr_common.Data.spans（ob_base_r1/scripts/obr_common.py:34-35）。import 时不读盘。"""
from contextlib import contextmanager
import numpy as np


def ok_segments(D, max_split=7):
    """每个缓存段是否属于 split ≤ max_split 的段（长度 = 段总数 61,353）"""
    return np.repeat(np.asarray([int(s['split']) <= max_split for s in D.spans]), [int(s['nseg']) for s in D.spans])


def _fill(dt):
    dt = np.dtype(dt)
    if np.issubdtype(dt, np.floating): return np.nan
    if np.issubdtype(dt, np.integer): return np.iinfo(dt).min
    raise TypeError(f'no sentinel for dtype {dt}')


def split07_copy(D, key, max_split=7):
    """段表 D.S[key] 的 split ≤ max_split 行拷贝（按段切片读，split 8 行不读、填哨兵）"""
    mm = D.S[key]; n = int(mm.shape[0]); out = np.full(mm.shape, _fill(mm.dtype), dtype=mm.dtype); kept = 0
    for s in D.spans:
        if int(s['split']) <= max_split and int(s['nseg']):
            a = int(s['ss']); b = a + int(s['nseg']); out[a:b] = np.asarray(mm[a:b]); kept += b - a
    return out, dict(key=key, n_rows=n, rows_copied=kept, rows_sentinel=n - kept, fill=str(_fill(mm.dtype)), dtype=str(mm.dtype))


@contextmanager
def split07_view(D, rows, keys=('s', 'dur'), max_split=7):
    """with split07_view(D, rows) as rec: LC = LibConst(...)   —— 视图只在 with 块内有效，退出时换回原表"""
    rows = np.asarray(rows, np.int64); ok = ok_segments(D, max_split)
    assert len(ok) == int(D.S[keys[0]].shape[0]), 'segment count mismatch'
    assert rows.size and int(rows.min()) >= 0 and bool(ok[rows].all()), 'library rows outside split <= 7 segments: the view would expose sentinels'
    orig = {k: D.S[k] for k in keys}; rec = dict(view='split 0-7 rows only (plan ADD6 sec. 1)', max_split=max_split, n_rows_checked=int(rows.size), tables=[])
    try:
        for k in keys:
            arr, info = split07_copy(D, k, max_split); D.S[k] = arr; rec['tables'].append(info)
        yield rec
    finally:
        for k, v in orig.items(): D.S[k] = v
