"""本人表情片段库：每人一份，只用此人的训练片段（role == ft_tr、段数 >= MIN_SEGMENTS）。

库的一行 = 训练片段里的一段（片段内的 segs，末段越出片段的不要）：
  key    检索键：段首 AU01、段首 AU02、段末 AU01、段末 AU02、log(段长)（眉部水平取分片 frames.pose[:, 6:8] = OpenFace AU01_r / AU02_r）
  sd     检索键各维的标准化尺度（段首与段末合在一起算眉部两维的标准差）
  res    眉的段内残差曲线（减去首尾连线），res_off 为各行在 res 里的起止
  on     段内眨眼起点（AU45_c 上升沿，相对段首）；on_g 为在全部训练帧里的帧号；on_L 为该次眨眼的持续帧数；on_off 为各行起止
  hb     该段是否有眨眼（检索按有 / 无眨眼分两格）
  a45r   全部训练帧的 AU45_r（眨眼波形从这里取）
  unit / span / s / d   来源录像单元、片段序号、段起点、段长
AU04–07 另存一份 <P>_au4.npz：cur（与上面同一批行、同一顺序的整段曲线，含段末一帧）、off（= res_off）、med（全部训练帧的中位数）、frames。"""
import pickle
import hashlib
import numpy as np
from . import MIN_SEGMENTS, AU4
from .openface import read_blink, read_au, blink_onsets_c, runlen_c

fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()


def load_shard(shard_dir, p):
    """逐人分片 <P>.pkl -> (分片, 训练片段, 测试片段)；两类片段都只取段数 >= MIN_SEGMENTS 的"""
    d = pickle.load(open(f'{shard_dir}/{p}.pkl', 'rb')); assert d['person'] == p, (p, d['person'])
    tr = [s for s in d['spans'] if s['role'] == 'ft_tr' and int(s['nseg']) >= MIN_SEGMENTS]
    te = [s for s in d['spans'] if s['role'] == 'test' and int(s['nseg']) >= MIN_SEGMENTS]
    return d, tr, te


def build_brow_lib(tr, of_dir):
    """眉与眨眼库（键见模块说明） -> dict of arrays"""
    K_, RES, ROFF, ON, OOFF, HB, UN, SPN, S0, DD, OG, OL = [], [], [0], [], [0], [], [], [], [], [], [], []
    a45r_all = []; o_all = 0
    for i, s in enumerate(tr):
        u, a, n = s['unit'], int(s['a']), int(s['n']); P = np.asarray(s['frames']['pose'], np.float64); a01, a02 = P[:, 6], P[:, 7]
        a45r, c45, _ = read_blink(f'{of_dir}/{u}.csv', a, n); on = blink_onsets_c(c45); a45r_all.append(a45r.astype(np.float32))
        sg = s['segs']; S_, D_ = np.asarray(sg['s'], int), np.asarray(sg['dur'], int)
        for s0, d0 in zip(S_, D_):
            m = (on >= s0) & (on < s0 + d0); k_on = on[m] - s0
            if s0 + d0 >= n: continue
            K_.append([a01[s0], a02[s0], a01[s0 + d0], a02[s0 + d0], np.log(d0)])
            t = np.arange(d0 + 1) / d0; ch01 = a01[s0] + t * (a01[s0 + d0] - a01[s0]); ch02 = a02[s0] + t * (a02[s0 + d0] - a02[s0])
            RES.append(np.c_[a01[s0:s0 + d0 + 1] - ch01, a02[s0:s0 + d0 + 1] - ch02].astype(np.float32)); ROFF.append(ROFF[-1] + d0 + 1)
            ON.append(k_on); OOFF.append(OOFF[-1] + len(k_on)); HB.append(int(len(k_on) > 0)); UN.append(str(u)); SPN.append(i); S0.append(s0); DD.append(d0)
            OG.append(o_all + s0 + k_on); OL.append([runlen_c(c45, int(o)) for o in on[m]])
        o_all += n
    K_ = np.asarray(K_); sdl = np.array([np.std(np.r_[K_[:, 0], K_[:, 2]]), np.std(np.r_[K_[:, 1], K_[:, 3]])]); sdd = np.std(K_[:, 4])
    sd = np.array([sdl[0], sdl[1], sdl[0], sdl[1], sdd])
    return dict(key=K_, sd=sd, res=np.concatenate(RES), res_off=np.asarray(ROFF), on=np.concatenate(ON).astype(np.int64), on_off=np.asarray(OOFF),
                on_g=np.concatenate(OG).astype(np.int64), on_L=np.concatenate([np.asarray(x, np.int64) for x in OL]), hb=np.asarray(HB, np.int8),
                unit=np.asarray(UN), span=np.asarray(SPN), s=np.asarray(S0), d=np.asarray(DD), a45r=np.concatenate(a45r_all))


def build_au4(tr, of_dir, lib):
    """AU04–07 库：与眉库同一批行、同一顺序（逐行核对片段序号、段起点、段长、起止） -> dict of arrays"""
    CUR = []; SP = []; S0 = []; DD = []; ALL = []
    for i, s in enumerate(tr):
        u, a, n = s['unit'], int(s['a']), int(s['n']); X, _ = read_au(f'{of_dir}/{u}.csv', AU4, a, n); ALL.append(X); sg = s['segs']
        for s0, d0 in zip(np.asarray(sg['s'], int), np.asarray(sg['dur'], int)):
            if s0 + d0 >= n: continue
            CUR.append(X[s0:s0 + d0 + 1].astype(np.float32)); SP.append(i); S0.append(s0); DD.append(d0)
    off = np.r_[0, np.cumsum([len(c) for c in CUR])]
    assert len(CUR) == len(lib['key']) and np.array_equal(SP, lib['span']) and np.array_equal(S0, lib['s']) and np.array_equal(DD, lib['d']) \
        and np.array_equal(off, lib['res_off']), 'AU04-07 rows do not match the brow / blink library rows'
    A = np.concatenate(ALL)
    return dict(cur=np.concatenate(CUR), off=off, med=np.median(A, 0).astype(np.float32), frames=np.array(len(A)))
