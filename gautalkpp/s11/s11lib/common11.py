#!/usr/bin/env python3
"""第 11 步的默认路径与常量（纯常量 + 两个小工具；import 时不读盘）。

所有位置都由根目录参数（gtlib/paths.py）推出，代码里没有写死的目录。
语句出处写在各常量旁。s8 的 gauhead.config 只读引用（CF）。"""
import hashlib, os
from pathlib import Path
from gauhead import config as CF

J = CF.J; RT = CF.RT; C80 = CF.C80; D80 = CF.D80; R8 = CF.R8
S11 = C80 / 's11'                                                           # 本步代码
R11 = D80 / 's11'                                                           # 本步运行产物
C66 = J / 'r66_recipefix'; D66 = RT / 'r66_recipefix'; D40 = RT / 'r40_multiid'; D35 = RT / 'r35_ftsem'
D74 = RT / 'r74_labelprobe'; C75 = J / 'r75_axisattr'; D75 = RT / 'r75_axisattr'
SPLIT40 = J / 'r40_multiid/out/SPLIT_R40.json'; SPLIT40_MD5 = 'c3af4740cb9f81be2d7664d33f9c9146'
B_POP = C66 / 'out/gen_bounds/BOUNDS_R66.json'; B_PER = C66 / 'out/gen_bounds/BOUNDS_R66_PERSON.json'
SEED0 = 91000                                                                                         # C.SEED0
RT_GENCORE_MD5 = '99186ad0d23a8a03225cc819444d8416'
LIB_MD5 = dict(p2b_model='2bc863513c373434fadd0003268dd0d1', p4_model='4d23cc408c7b05b3a941c5ccbee316b8', s3r4_model='8472789c2c9800c7ec121edbeb15a140')
GENFAIL_TYPES = (RuntimeError, AssertionError, FloatingPointError, ValueError, IndexError)
CATS = ('NEG', 'AFF', 'SELF', 'WE', 'ADDR', 'NUM', 'ENUM', 'CONTR', 'QUEST', 'INTENS', 'HEDGE', 'THANK', 'DEIX', 'TEMP', 'INCL', 'COMP', 'EMO')   # == semcols.CATS
NEW_LD_DIR = R8 / CF.FN('ref_name') / 'ld'; NEW_PERSON_ATTR = CF.NEW['person_attr']; NEW_PERSON_SHARDS = CF.NEW['person_shards']
OLD_LD_DIR = RT / 'r10/round3/runs'                                                                   # r30_gen.ld_of（RK.RT3 / 'runs'）
THR = C80 / 'gates/S8_THRESHOLDS.json'; THR_MD5 = '322b8205251a077169a9599644b8d5e1'
def fmd5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()
