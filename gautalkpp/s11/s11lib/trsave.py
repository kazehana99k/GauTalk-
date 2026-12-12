#!/usr/bin/env python3
"""平移存盘。import 时不读盘。

每条路径 k、每个测试片段 i：用流文件里存的 tok_*（t、dur、pose、fine）、tok_ix（库行号）与 rot（float32）按 rt_gencore.py:91-93 的语句算
  tr_sq = C.tr_from(t, dur, P0, Fi, n)                                         （p2b_common.py:259-269：片段起点位置 + 片段内线性位移）
  tr    = FX.t1_translation(tr_sq, rot, t, dur, rows, ex, beta)                 （p3d_fix.py:105-117：+ M1 回归偏移减端点连线 + 样例残差 ExLib.t1_res）
  tr_zero_res = FX.t1_translation(..., zero_res=True)                          （样例残差取零，与 RB 一侧 r45_trans2.t1_zero 对称的口径）
存成 float32 [路径, 帧, 3]。与 rt_gencore 的不同只有一处：rt_gencore 的 T1 统计用 realise 后的 float64 转动，这里用存盘的 float32 rot，
  保证 tr 能由流文件逐位重算（G-TRSAVE 第 2 条）；两者差别在 float32 舍入量级（rot 只进 M1 回归一项）。
不变量（G-TRSAVE 第 1 条）：每条路径每个 token 起点处 tr == tr_sq（FX.starts_equal，T1 的定义）。"""
import numpy as np


def t1_all(tok, ix, rot, T, nk, C, FX, ex, beta):
    """tok：tok_* 字典；ix：与 tok 同序的库行号；rot [K, ΣT, 3]；T 各片段帧数；nk = 路径数。-> (tr, tr_zero_res, inv)"""
    T = [int(x) for x in T]; off = np.r_[0, np.cumsum(T)].astype(np.int64)
    kk = np.asarray(tok['tok_k'], np.int64); sp = np.asarray(tok['tok_span'], np.int64); ix = np.asarray(ix, np.int64)
    TR = np.zeros((nk, int(off[-1]), 3), np.float32); TR0 = np.zeros_like(TR); inv = dict(starts_equal=True, starts_equal_zero=True, n_streams=0, n_tok=0)
    for k in range(nk):
        for i in range(len(T)):
            m = np.flatnonzero((kk == k) & (sp == i)); n = T[i]
            tt = np.asarray(tok['tok_t'], np.int64)[m]; du = np.asarray(tok['tok_dur'], np.int64)[m]
            assert len(m) and tt[0] == 0 and np.all(np.diff(tt) == du[:-1]), (k, i, 'tokens of a stream must start at 0 and be contiguous')
            P0 = np.asarray(tok['tok_pose'])[m]; Fi = np.asarray(tok['tok_fine'])[m]; rows = ix[m]; r = np.asarray(rot[k, off[i]:off[i + 1]])
            sq = C.tr_from(tt, du, P0, Fi, n)
            tr = FX.t1_translation(sq, r, tt, du, rows, ex, beta); tr0 = FX.t1_translation(sq, r, tt, du, rows, ex, beta, zero_res=True)
            inv['starts_equal'] &= bool(FX.starts_equal(tr, sq, tt, n)); inv['starts_equal_zero'] &= bool(FX.starts_equal(tr0, sq, tt, n))
            TR[k, off[i]:off[i + 1]] = tr; TR0[k, off[i]:off[i + 1]] = tr0; inv['n_streams'] += 1; inv['n_tok'] += int(len(m))
    inv['n_tok_all'] = int(len(kk)); inv['all_tokens_used'] = bool(inv['n_tok'] == len(kk))
    return TR, TR0, inv
