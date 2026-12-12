"""从头部生成流合成表情参数流。

生成流（synthesize_motion.py 写的 <P>/<臂>.npz）里每个 token 是一段：tok_t 起点、tok_dur 段长、tok_pose[:, 6:8] 段首眉部水平（AU01 / AU02）、
tok_fine[:, 22:24] 段末眉部水平、tok_bl 是否眨眼、tok_brel 眨眼在段内的相对位置；tok_k 为流序号（种子 × 路径），tok_span 为目标片段序号。

每段的合成规则（按条件选取，不是随机）：
  1. 检索：以 (段首 AU01, 段首 AU02, max(段末 AU01, 0), max(段末 AU02, 0), log 段长) 为键、按库的 sd 标准化，在本人库同一眨眼格（有 / 无）里取欧氏最近的一行；
  2. 眉：模型的首尾连线 + 该行的段内残差（按段长线性伸缩），最后取 max(眉, min(首尾连线, 0))；
  3. 眨眼：段有眨眼标志时，第一次眨眼放在模型给的位置，其后按该行库内的间隔排，AU45_r 波形取该行对应的库内原波形（前后各多 2 帧，取逐帧最大）；
  4. AU04–07：取同一行的整段曲线，按段长线性伸缩；段与段的接缝跳变在接缝前后各 JOIN_FRAMES 帧内线性摊开；截到 0..5。
对照臂（只供读数）：SHUF = 同一眨眼格里 log 段长最近的 SHUF_K 行中随机取一（随机数 default_rng([SHUF_SEED, 人物序号])）；
  XID = 用另一个人的库按同一规则检索（分组文件全体人物排序后第 i + XID_SHIFT 位）；CONST = 本人库 AU04–07 的中位数（常数）。"""
import hashlib
import numpy as np

JOIN_FRAMES = 3
SHUF_K = 32
SHUF_SEED = 78001
XID_SHIFT = 11
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()


def token_slices(z, nsp):
    """按 (流序号, 目标片段序号) 分组的 token 下标 -> 流数 M, [M][nsp] 个下标数组（组内保持原顺序）"""
    M_ = int(len(z['seeds']) * int(z['nd'])); kk = z['tok_k'].astype(np.int64); spn = z['tok_span'].astype(np.int64)
    key = kk * nsp + spn; order = np.argsort(key, kind='stable'); bounds = np.searchsorted(key[order], np.arange(M_ * nsp + 1))
    return M_, [[order[bounds[k * nsp + i]:bounds[k * nsp + i + 1]] for i in range(nsp)] for k in range(M_)]


def v5_brow_blink(tt, du, P0, Fi, bl, brel, n):
    """只由模型给的首尾眉部水平连线得到眉 [n, 2]，眨眼位置 = 段起点 + brel × 段长"""
    brow = np.full((n, 2), np.nan); bls = []; t00_ = tt[0]
    for k in range(len(tt)):
        s = int(tt[k] - t00_); d = int(du[k])
        if s >= n: break
        tau = np.linspace(0, 1, d + 1)[:-1]; e = min(s + d, n)
        brow[s:e] = np.asarray(P0[k, 6:8], float) + tau[:e - s, None] * (np.maximum(np.asarray(Fi[k, None, 22:24], float), 0) - np.asarray(P0[k, None, 6:8], float))
        if bl[k] == 1: bls.append(s + int(brel[k] * du[k]))
    bad = np.isnan(brow).any(1)
    if bad.any() and (~bad).any(): last = np.flatnonzero(~bad)[-1]; brow[last + 1:] = brow[last]
    return brow, np.array([b for b in bls if b < n], np.int64)


class Lib:
    """眉与眨眼库（library.build_brow_lib 写的 <P>.npz）；按眨眼格各建一棵 KD 树"""
    def __init__(self, path):
        from scipy.spatial import cKDTree
        z = np.load(path); self.z = {k: z[k] for k in z.files}; self.sd = self.z['sd']; self.md5 = fmd5(path)
        Ks = self.z['key'] / self.sd; self.cells = {}
        for b in (0, 1):
            m = np.flatnonzero(self.z['hb'] == b); self.cells[b] = (cKDTree(Ks[m]), m)

    def query(self, keys, bls):
        out = np.empty(len(keys), np.int64); q = np.asarray(keys, np.float64) / self.sd
        for b in (0, 1):
            ii = np.flatnonzero(np.asarray(bls) == b)
            if not len(ii): continue
            t, m = self.cells[b]; dd, ix = t.query(q[ii], k=1); ix = np.atleast_2d(ix.reshape(len(ii), -1)); out[ii] = m[ix[:, 0]]
        return out

    def res(self, r):
        o = self.z['res_off']; return self.z['res'][o[r]:o[r + 1]].astype(np.float64)

    def onsets(self, r):
        o = self.z['on_off']; return self.z['on'][o[r]:o[r + 1]], self.z['on_g'][o[r]:o[r + 1]], self.z['on_L'][o[r]:o[r + 1]]


class Lib4:
    """AU04–07 库（library.build_au4 写的 <P>_au4.npz）"""
    def __init__(self, path):
        z = np.load(path); self.cur_ = z['cur'].astype(np.float64); self.off = z['off']; self.med = z['med'].astype(np.float64)

    def cur(self, r): return self.cur_[self.off[r]:self.off[r + 1]]


def seg_keys(tt, du, P0, Fi, n):
    """片段内起点落在前 n 帧的 token：下标、检索键 [k, 5]、(起点, 段长, 截到 n 的终点)"""
    t00 = tt[0]; ks = [q for q in range(len(tt)) if int(tt[q] - t00) < n]
    keys = np.array([[P0[q, 6], P0[q, 7], max(Fi[q, 22], 0), max(Fi[q, 23], 0), np.log(du[q])] for q in ks], np.float64)
    segs = [(int(tt[q] - t00), int(du[q]), min(int(tt[q] - t00) + int(du[q]), n)) for q in ks]
    return ks, keys, segs


def realise_brow_blink(tt, du, P0, Fi, bl, brel, n, lib, w=1.0, blink_mode='anchor', want_a45=True):
    """规则 1–3（模块说明）。w = 残差权重（0 = 只有首尾连线）；blink_mode：anchor = 首次眨眼在模型位置、其后按库内间隔，
    lib = 全部按库内位置伸缩，v5 = 只用模型位置。-> 眉 [n, 2]、眨眼起点、AU45_r [n]（want_a45）、所取库行"""
    brow, bls = v5_brow_blink(tt, du, P0, Fi, bl, brel, n)
    a45 = np.zeros(n, np.float32) if want_a45 else None
    if w == 0 and blink_mode == 'v5': return brow, bls, a45, None
    t00 = tt[0]; ks = [k for k in range(len(tt)) if int(tt[k] - t00) < n]
    keys = np.array([[P0[k, 6], P0[k, 7], max(Fi[k, 22], 0), max(Fi[k, 23], 0), np.log(du[k])] for k in ks], np.float64)
    ix = lib.query(keys, np.asarray(bl)[ks]); ramp = brow.copy(); newbl = []
    for k, r in zip(ks, ix):
        s = int(tt[k] - t00); d = int(du[k]); e = min(s + d, n); rs = lib.res(r); dc = len(rs) - 1
        if w != 0:
            x = np.arange(e - s) * dc / d
            brow[s:e, 0] += w * np.interp(x, np.arange(dc + 1), rs[:, 0]); brow[s:e, 1] += w * np.interp(x, np.arange(dc + 1), rs[:, 1])
        if blink_mode in ('lib', 'anchor') and bl[k] == 1:
            on, og, oL = lib.onsets(r); p0 = s + int(brel[k] * du[k])
            for o, g, L in zip(on, og, oL):
                p = s + int(round(o * d / dc)) if blink_mode == 'lib' else p0 + int(o - on[0])
                if p < e:
                    newbl.append(p)
                    if want_a45:
                        for j in range(-2, int(L) + 2):
                            if 0 <= p + j < n and 0 <= g + j < len(lib.z['a45r']): a45[p + j] = max(a45[p + j], lib.z['a45r'][g + j])
    brow = np.maximum(brow, np.minimum(ramp, 0))
    if blink_mode in ('lib', 'anchor'): bls = np.unique(np.asarray(newbl, np.int64)); bls = bls[bls < n]
    return brow, bls, a45, ix


def paste_au4(l4, rows, segs, n):
    """规则 4：库行的 AU04–07 曲线伸缩到各段，接缝跳变摊开，截到 0..5 -> [n, 4]"""
    y = np.full((n, 4), np.nan)
    for (s, d, e), r in zip(segs, rows):
        c = l4.cur(r); dc = len(c) - 1; x = np.arange(e - s) * dc / d
        for j in range(4): y[s:e, j] = np.interp(x, np.arange(dc + 1), c[:, j])
    g = np.isfinite(y[:, 0]); assert g.any()
    if (~g).any(): idx = np.maximum.accumulate(np.where(g, np.arange(n), -1)); idx[idx < 0] = np.flatnonzero(g)[0]; y = y[idx]
    y0 = y.copy()
    for (s, d, e) in segs:
        if 0 < s < n:
            dl = y0[s] - y0[s - 1]
            for j in range(1, JOIN_FRAMES + 1):
                w = (JOIN_FRAMES + 1 - j) / (JOIN_FRAMES + 1) / 2
                if s - j >= 0: y[s - j] += dl * w
                if s + j - 1 < n: y[s + j - 1] -= dl * w
    return np.clip(y, 0, 5)


def realise_person(z, T, lib, l4, controls=None):
    """一个人的全部流 × 目标片段。z = 生成流（dict），T = 目标片段帧数（须等于 z['T']）。
    controls = None，或 dict(pi = 人物序号, donor_lib = Lib, donor_l4 = Lib4)：另合成 SHUF / XID 两个对照臂。
    -> dict：brow [M, ΣT, 2]、a45 [M, ΣT]、FRAG [M, ΣT, 4]（及 SHUF、XID）"""
    M_, SL = token_slices(z, len(T))
    assert M_ == z['rot'].shape[0] and [int(t) for t in z['T']] == [int(t) for t in T], ('stream layout does not match the target pieces', M_, z['T'], T)
    Tt = int(sum(T)); o = np.r_[0, np.cumsum(T)]
    out = dict(brow=np.zeros((M_, Tt, 2), np.float32), a45=np.zeros((M_, Tt), np.float32), FRAG=np.zeros((M_, Tt, 4), np.float32))
    if controls is not None:
        rng = np.random.default_rng([SHUF_SEED, controls['pi']]); hb = lib.z['hb']; ld = np.log(lib.z['d'].astype(np.float64))
        cell = {b: np.flatnonzero(hb == b) for b in (0, 1)}; out['SHUF'] = np.zeros((M_, Tt, 4), np.float32); out['XID'] = np.zeros((M_, Tt, 4), np.float32)
    for k in range(M_):
        for i in range(len(T)):
            m = SL[k][i]; tt, du, P0, Fi, bl, brel = z['tok_t'][m], z['tok_dur'][m], z['tok_pose'][m], z['tok_fine'][m], z['tok_bl'][m], z['tok_brel'][m]; n = int(T[i])
            b, _, a, ix = realise_brow_blink(tt, du, P0, Fi, bl, brel, n, lib, 1.0, 'anchor', True); assert np.isfinite(b).all()
            ks, keys, segs = seg_keys(tt, du, P0, Fi, n); sl = slice(o[i], o[i + 1])
            out['brow'][k, sl] = b; out['a45'][k, sl] = a; out['FRAG'][k, sl] = paste_au4(l4, ix, segs, n)
            if controls is not None:
                blk = np.asarray(bl)[ks]; ixd = controls['donor_lib'].query(keys, blk); ixs = np.empty(len(ks), np.int64)
                for j, q in enumerate(ks):
                    c = cell[int(blk[j])] if len(cell[int(blk[j])]) else np.arange(len(hb))
                    near = c[np.argsort(np.abs(ld[c] - np.log(du[q])), kind='stable')[:SHUF_K]]; ixs[j] = rng.choice(near)
                out['SHUF'][k, sl] = paste_au4(l4, ixs, segs, n); out['XID'][k, sl] = paste_au4(controls['donor_l4'], ixd, segs, n)
    return out
