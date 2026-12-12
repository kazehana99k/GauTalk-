#!/usr/bin/env python3
"""默认路径与常量的唯一集中处。

用途：各程序 argparse 的默认值都从这里取；程序内部不再写死路径。
输入 / 输出：无（纯常量；import 时不读盘、不断言、不装钩子）。
路径：根目录全部来自命令行参数（gtlib.paths），这里只拼相对位置。
语句出处：各常量后注明来源文件:行。"""
import os, sys
from pathlib import Path
_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _REPO not in sys.path: sys.path.append(_REPO)
from gtlib import paths as _gtpaths                                            # 根目录由命令行 --data_root / --runtime_root 等给（gtlib.paths 在 import 时取走）
FN = _gtpaths.fname                                                           # data-file names (gtlib.paths --file_names)

# ------------------------------------------------------------------ 根目录
J = _gtpaths.root('J')                                                         # 方案记号 J（--data_root）
RT = _gtpaths.root('RT')                                                       # 方案记号 RT（--runtime_root）
C80 = J / 'r80_noqwen'                                                         # 本流程的门记录与参照文件目录
D80 = RT / 'r80_noqwen'                                                        # 步骤 1–7 的运行产物
S8 = C80 / 's8'                                                                # 本步代码
R8 = D80 / 's8'                                                                # 本步运行产物（方案记号 $R）
P4L = J / 'sg/p4/build/p4lib'                                                  # 冻结库（E3 / CAL4 / G4LIB / LD 用）
P3L = J / 'sg/p3/base/p3lib'                                                   # 冻结库（参照说话人 MLM 用）
C75 = J / 'r75_axisattr'; D75 = RT / 'r75_axisattr'

# ------------------------------------------------------------------ 新链输入
NEW = dict(
    feats_dir=D80 / 'feats',                                                   # speech_frames.npy、motion_emb.npy、e_m_target(_rows).npy
    classes=D80 / 'coarse' / FN('k4_classes'),
    centroids=D80 / 'coarse' / FN('k4_centroids'),
    emt=D80 / 'feats' / FN('motion_target'),
    legal_mask=D80 / 'coarse' / FN('legal_mask'),
    ref_sem=R8 / 'sem/sem_noq.npy',                                          # S8.0 产物
    attr_dir=C75 / 'attr',                                                     # ①（r75.ATTR bccf753a）
    hdtf_shards=D80 / 'b4/AB', h2set=D80 / 'h2set' / FN('h2set'),
    hdtf_attr=D75 / 'attr/hdtf_attr_v2.npz',                                   # ②（r75.V2.ATTRFIX 1e78c2d3）
    person_shards=D80 / 'r40/b4', person_attr=R8 / 'attr/persons_v2.npz',      # ③
)

# ------------------------------------------------------------------ 旧输入（等价核对 G-EQ-ON 指回旧文件时用）
OLD = dict(
    feats_dir=J / 'sg/p2b/gen/feats',                                          # p2b_common.py:18 FE
    classes=J / 'sg/p2b/coarse/codes' / FN('k4_classes'),                            # p3_common.py:19
    emt=J / 'sg/p3/base/feats' / FN('motion_target'),                                 # p3_common.py:18
    legal_mask=J / 'sg/p2c_e/gates' / FN('legal_mask'),                            # p3_common.py:21
    ref_sem=J / 'sg/p3/sem/feats' / FN('sem_frames'),                            # p3sem.load_sem
    attr_dir_p4=J / 'sg/p4/attr',                                              # p4_common.py:24 ATTR_DIR_MAIN
    mlm_runs=J / 'sg/p3/armsB/mlm/runs', e3_runs=J / 'sg/p4/train/runs',
    cal4=J / 'sg/p4/train/calib' / FN('cal4'),
    g4lib_dir=RT / 'r10/lib', ld_runs=RT / 'r10/round3/runs', ld_feat_stats=J / 'r10/train/ref' / FN('ld_feat_stats'),
    h2set=RT / 'r30_hdtf_H/h2set' / FN('h2set'), hdtf_shards=RT / 'r30_hdtf/b4/AB',
)

# ------------------------------------------------------------------ 沿用的真人参照
R10_REF = dict(train_ref=J / 'r10/train/ref', rt3_ref=RT / 'r10/round3/ref', rt2_ref=RT / 'r10/round2/ref')

# ------------------------------------------------------------------ 冻结常量（照用，不作参数；附二第 3 条）
LIB_SEED = 20261012
CFG, GSEM = 1.5, 3.0         # rt_common.py:47 / r3_common.py:32（判据第 2 节第 3 条的解码）
SENT = 1 << 40               # split 8 类别哨兵
NSEG_ALL, NF_ALL = 61353, 1253655
N_SPLIT8_SEG = 6623         # 参照说话人 split 8 的段数
THREADS_EQ = 8               # 逐位门的线程数

# ------------------------------------------------------------------ 质量门判定
THR = dict(base=C80 / 'gates/S8_THRESHOLDS.json', base_md5='322b8205251a077169a9599644b8d5e1',
           add1=C80 / 'gates/S8_THRESHOLDS_ADD1.json', add1_md5='610920a966d4085cf0d854a3d73f997a',     # （只改 Q_E3.blk 停止线）
           clend_draft=C80 / 'gates/S8_THRESHOLDS_CLEND_DRAFT.json',                                    # 闭环结束线草案
           add2=C80 / 'gates/S8_THRESHOLDS_ADD2.json', add2_md5='56ed6d9416fd404b1d1bc05a35876eb5')                                                  # 闭环结束的红旗线
MIN_BEST_STEP = 250                     # Q-MLM / Q-E3 (a)：最好点 ≥ 第 250 步
OLD_REC = dict(mlm=J / 'sg/p3/armsB/mlm/runs', e3=J / 'sg/p4/train/runs', cal4=OLD['cal4'], g4lib=RT / 'r10/lib', ld=RT / 'r10/round3/runs',
               ld_feat_stats=OLD['ld_feat_stats'])                                                        # 自检用的旧模型训练记录（门进程读）
OLD_CAL4 = dict(alpha_d=1.2, s_ax=[0.904707078208904, 1.0074955842878288, 1.0008622393322584], s_clipped=[False, False, False])   # 旧 CAL4 json
OLD_G4LIB_TOKENS = {0: 98755, 1: 98020, 2: 96499}                                                         # 旧 RT/r10/lib/token_lib_s*.json n_tokens
ALPHA_D_REF, ALPHA_D_TOL = 1.2, 0.05    # |α_d − 1.2| > 0.05（一个网格步）记 REDFLAG_ALPHA_D

SPLIT_ENV = ('P3_FIT', 'P3_SEL', 'P3_CLASSES', 'P3_K', 'P3_EMT_FILE', 'P4_ATTR_DIR', 'P3CV_FOLD_DIR')   # 冻结库 import 时读的划分 / 路径变量
EXPECT_MD5 = C80 / 'gates/S8_EXPECT_MD5.json'                                                  # 第 8 步冻结输入的 {路径: md5}

