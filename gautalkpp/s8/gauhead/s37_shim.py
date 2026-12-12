#!/usr/bin/env python3
"""读数侧 S37 垫片。

用途：照抄的读数正文里写的是不带参数的 S37.Rows(sp)；r37_sem.py:58 在 prom_edges 为 None 时调 p3sem.cols()
      打开 semantic_columns.json。读数入口在 import 照抄模块之后、调用之前，把该模块的全局名 S37 换成本模块，正文一字不动。
输入：spans（r40_sem.span_rec 产出的 dict 列表），可选 prom_edges。
输出：r37_sem.Rows 对象（同一个类，同一组语句），prom_edges 默认取 gauhead.semcols.PROM_EDGES。
语句出处：r37_hdtfid/scripts/r37_sem.py:43-63（Rows，按 import 原样调用，不复制）。
import 时只 import r37_sem（它本身在 import 时读 dur_edges.npy 与参照说话人转折点门限文件（ref_hyst），与照抄模块 import r45_dims 时相同），不打开 semantic_columns.json。"""
import sys
from gtlib.gen import r37_sem as _R37                                                                     # noqa: E402  (只读 import，与 r40_sem.S37 是同一个模块对象)
from gauhead import semcols as _SC                                                         # noqa: E402

R37 = _R37
words_hdtf = _R37.words_hdtf
H = _R37.H
PS = _R37.PS


def Rows(spans, prom_edges=None):
    """== r37_sem.Rows(spans, prom_edges=semcols.PROM_EDGES)；显式给 prom_edges 时原样转交"""
    return _R37.Rows(spans, prom_edges=list(_SC.PROM_EDGES) if prom_edges is None else prom_edges)
