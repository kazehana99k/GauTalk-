#!/usr/bin/env python3
"""r66 readout common: lane paths, persons, the arm table (which stream file is which arm), the pairs of
PLAN 5.2.  Pure python (json / hashlib only): safe to import before numpy / torch / r40_pose.
Readout-type processes start through scripts/train/r66_launch.sh with R66_DEV=cpu (CUDA_VISIBLE_DEVICES=-1, RT_CPU=1, R66_ENV=1), python -I -B.
Arms (stream file = <root>/gen/<part>/<person>/<arm>.npz; 3 seeds x 4 paths; gamma_s 3.0 everywhere, *_NULL = semantic input off):
  F_G30  F_NULL    OLD_U  per-person fine-tuning (final), old recipe, unbounded sampler      r58 streams (r58.GEN), not regenerated
  PT_G30 PT_NULL   PT_U   multi-person pre-training only, unbounded                          r58 streams
  FB_G30 FB_NULL   OLD_B  old recipe (the r58 checkpoints), bounded sampler (own bounds)     r66 streams
  R_G30  R_NULL    NEW_U  new recipe, unbounded                                              r66 streams
  RB_G30 RB_NULL   NEW_B  new recipe, bounded (own bounds): the main-model candidate         r66 streams
  PTB_G30 PTB_NULL PT_B   pre-training only, bounded (population bounds)                     r66 streams
Parts: A = the 22 r40 persons (seeds 3-5), B = the 5 r58 B persons (seeds 0-2).  The red flags of PLAN 6 are judged on part A only."""
from gtlib import paths as _gtpaths
import os, sys, json, hashlib
from pathlib import Path

J = Path(_gtpaths.src('J')); RT = Path(_gtpaths.src('RT'))
C66 = J / 'r66_recipefix'; D66 = RT / 'r66_recipefix'; C58 = J / 'r58_confirm'; D58 = RT / 'r58_confirm'; D40 = RT / 'r40_multiid'
OUT = C66 / 'out'; GATES = C66 / 'gates'
PLAN_MD5 = '9d92b07ec16ca08161f24c6987cfd5f7'
P22 = ('AmyKlobuchar', 'BenCardin', 'CarolynMaloney', 'CathyMcMorrisRodgers', 'ChrisMurphy', 'ChrisVanHollen', 'DebFischer', 'DebbieDingell', 'FrankPallone',
       'JackyRosen', 'JamesClyburn', 'JeanneShaheen', 'JeffFlake', 'JeffMerkley', 'JohnLewis', 'KristiNoem', 'PatrickLeahy', 'RichardNeal', 'RonWyden',
       'SheldonWhitehouse', 'SherrodBrown', 'TerriSewell')
PB = ('DebHaaland', 'DougJones', 'JoeCrowley', 'MikeEnzi', 'MikeThompson')
PERSONS = dict(A=P22, B=PB); SEEDS = dict(A=(3, 4, 5), B=(0, 1, 2)); ND = 4
# persons whose TEST pieces and ft_tr pieces are in different videos (13) / the same video (9) (checked by the readouts)
P13 = ('AmyKlobuchar', 'BenCardin', 'CarolynMaloney', 'ChrisMurphy', 'ChrisVanHollen', 'DebFischer', 'FrankPallone', 'JamesClyburn', 'JeanneShaheen',
       'JeffMerkley', 'RichardNeal', 'SheldonWhitehouse', 'SherrodBrown')
P9 = tuple(p for p in P22 if p not in P13)
# part-A persons whose own bounds are raised above the population constants on a bounded rotation axis (9; BOUNDS_R66_PERSON.json
# 20849d6c raised_D / raised_E, axes 0-2) and the 13 others (fine-tuned arms and pre-training-only arms have the SAME bounds for these 13)
RAISED9 = ('AmyKlobuchar', 'CarolynMaloney', 'CathyMcMorrisRodgers', 'ChrisMurphy', 'ChrisVanHollen', 'FrankPallone', 'JackyRosen', 'JeffFlake', 'SherrodBrown')
UNRAISED13 = tuple(p for p in P22 if p not in RAISED9)
BOUNDS_POP = C66 / 'out/gen_bounds/BOUNDS_R66.json'; BOUNDS_PERSON = C66 / 'out/gen_bounds/BOUNDS_R66_PERSON.json'   # r66.BOUNDS d5ecb778 / r66.BOUNDS.2 20849d6c


def raised_check():
    """RAISED9 == the part-A persons with raised_D or raised_E true on an axis 0-2 in the per-person bound file (-> True / raises)"""
    b = json.load(open(BOUNDS_PERSON))['persons']
    got = tuple(sorted(p for p in P22 if any(b[p]['raised_D'][:3]) or any(b[p]['raised_E'][:3])))
    if got != tuple(sorted(RAISED9)): raise SystemExit(f'r66: RAISED9 differs from the bound file: {got}')
    return True
# arm -> (source lane, table code, semantic input on, paper wording)
ARMS = dict(
    F_G30=('r58', 'OLD_U', True, '逐人微调（终态），旧配方，不加界，打开语义输入'), F_NULL=('r58', 'OLD_U', False, '逐人微调（终态），旧配方，不加界，关闭语义输入'),
    PT_G30=('r58', 'PT_U', True, '仅做多人预训练，不加界，打开语义输入'), PT_NULL=('r58', 'PT_U', False, '仅做多人预训练，不加界，关闭语义输入'),
    FB_G30=('r66', 'OLD_B', True, '逐人微调（终态），旧配方，加界，打开语义输入'), FB_NULL=('r66', 'OLD_B', False, '逐人微调（终态），旧配方，加界，关闭语义输入'),
    R_G30=('r66', 'NEW_U', True, '逐人微调（终态），新配方，不加界，打开语义输入'), R_NULL=('r66', 'NEW_U', False, '逐人微调（终态），新配方，不加界，关闭语义输入'),
    RB_G30=('r66', 'NEW_B', True, '逐人微调（终态），新配方，加界，打开语义输入'), RB_NULL=('r66', 'NEW_B', False, '逐人微调（终态），新配方，加界，关闭语义输入'),
    PTB_G30=('r66', 'PT_B', True, '仅做多人预训练，加界，打开语义输入'), PTB_NULL=('r66', 'PT_B', False, '仅做多人预训练，加界，关闭语义输入'))
ON = ('F_G30', 'PT_G30', 'FB_G30', 'R_G30', 'RB_G30', 'PTB_G30')
OFF_OF = dict(F_G30='F_NULL', PT_G30='PT_NULL', FB_G30='FB_NULL', R_G30='R_NULL', RB_G30='RB_NULL', PTB_G30='PTB_NULL')
OLD_ARMS = ('F_G30', 'F_NULL', 'PT_G30', 'PT_NULL'); NEW_ARMS = tuple(a for a in ARMS if a not in OLD_ARMS)
MAIN, OLD, PTB = 'RB_G30', 'F_G30', 'PTB_G30'                                               # main-model candidate / old main model / bounded pre-training only
# PLAN 5.2 pairs a - b (negative = a closer to the person's own TEST real motion); the first is the red-flag pair
PAIRS = (('RB_G30', 'F_G30'), ('RB_G30', 'PTB_G30'), ('RB_G30', 'PT_G30'), ('RB_G30', 'R_G30'), ('RB_G30', 'FB_G30'), ('FB_G30', 'F_G30'), ('R_G30', 'F_G30'),
         ('PTB_G30', 'PT_G30'))
# PLAN 5.5: the 2 x 2 cells (recipe x bounds) of the fine-tuned model, semantic input on / off
CELLS = dict(OLD_U=('F_G30', 'F_NULL'), OLD_B=('FB_G30', 'FB_NULL'), NEW_U=('R_G30', 'R_NULL'), NEW_B=('RB_G30', 'RB_NULL'))
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()


def afile(part, P, arm):
    """the stream file of an arm (npz; its json and, for bounded arms, .bound.npz lie beside it)"""
    assert part in PERSONS and P in PERSONS[part] and arm in ARMS, (part, P, arm)
    return (D58 if ARMS[arm][0] == 'r58' else D66) / 'gen' / part / P / f'{arm}.npz'


def shard(part, P):
    """the person's shard (ft_tr / ft_va / test pieces): A = r40's, B = r58's"""
    return (D58 if part == 'B' else D40) / 'b4' / f'{P}.pkl'


def check_env(who):
    if os.environ.get('R66_ENV') != '1' or os.environ.get('CUDA_VISIBLE_DEVICES') != '-1' or os.environ.get('RT_CPU') != '1':
        raise SystemExit(f'{who}: start through scripts/train/r66_launch.sh + r66_env.sh with R66_DEV=cpu')
    if not sys.flags.isolated: raise SystemExit(f'{who}: python -I -B')


def refuse_existing(*paths):
    """a readout runs ONCE: refuse when an output is already there"""
    for p in paths:
        if Path(p).exists(): raise SystemExit(f'r66: {p} exists, the readout has been run (use another output path to rerun)')
