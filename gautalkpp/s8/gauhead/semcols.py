#!/usr/bin/env python3
"""语义帧 41 列的列号与读数用常量。

用途：生产进程与读数进程一律从这里取语义列号与 prom_edges，不再打开 semantic_columns.json（r80 的 NOQ 正则会拒读该文件）。
输入：无（纯常量；import 时不读盘）。
输出：无。
语句出处：数值逐项取自 J/sg/p3/sem/feats/semantic_columns.json（md5 14521fe5dae32ed4da4ded6f9a5d8e5a）的 groups / columns / prom_edges / md5 字段，
         类名顺序同 J/ob_base_r1/scripts/os_common.py:17 的 CATS 与 J/sg/p3/sem/p3sem.py:31-35 的 CATS / GROUPS / COL。
核对门 G-SEMCOLS80（门进程，不带 R80_NOQ）逐项比较本文件与 semantic_columns.json。"""

D_SEM = 41
L = slice(0, 17)            # 词表标签（os_common.tag_words，17 类）
D = slice(17, 33)           # 原为 Qwen3 词向量 PCA16；新链恒为 0
P = slice(33, 39)           # 原为句级概率（Qwen 问答）；新链恒为 0
HAS_TEXT = 39
HAS_WORD = 40
CATS = ('NEG', 'AFF', 'SELF', 'WE', 'ADDR', 'NUM', 'ENUM', 'CONTR', 'QUEST', 'INTENS', 'HEDGE', 'THANK', 'DEIX', 'TEMP', 'INCL', 'COMP', 'EMO')
PCOLS = ('p_positive', 'p_negative', 'p_neutral', 'p_affirm', 'p_deny', 'p_none')
COL = {**{f'L_{c}': i for i, c in enumerate(CATS)}, **{f'D_pc{k + 1:02d}': 17 + k for k in range(16)}, **{c: 33 + i for i, c in enumerate(PCOLS)},
       'has_text': HAS_TEXT, 'has_word': HAS_WORD}
NAMES = tuple(sorted(COL, key=COL.get))          # 41 个列名，按列号排
NEG = COL['L_NEG']; AFF = COL['L_AFF']; CONTR = COL['L_CONTR']
# 词显著度三分位界（semantic_columns.json 'prom_edges'；读数侧 r37_sem.Rows / p3sem.SemRows 的 prom_edges 参数用）
PROM_EDGES = (0.8957594037055969, 1.2711060047149658)
# 只作记录（不用于任何核对以外的用途）
SEM_FRAMES_MD5_OLD = '0b7e024312193b7a7a9abbcaabc1189f'      # semantic_columns.json md5['semantic_frames.npy']
SEM_COLS_MD5_OLD = '14521fe5dae32ed4da4ded6f9a5d8e5a'        # semantic_columns.json 文件本身
