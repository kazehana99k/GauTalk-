"""表情读数用的量（参数层；生成 G 与真人 R 在同一批测试片段的帧上比较）。

  frag_metrics   AU04–07 四个通道：D_dist（逐帧值分布的一维 Wasserstein 距离，四通道平均）、D_dyn（窗口内标准差之差的绝对值）、
                 D_vel（逐帧差分分布的 Wasserstein 距离）、D_cpl（眉两通道与 AU04–07 在窗口内相关系数之差的绝对值，8 对平均）
  dist_dyn_au    任意通道：逐通道的 D_dist 与 D_dyn
  stream_q       多条生成流：perstream = 每条流各自对真人再平均；pooled = 全部流合在一起对真人
  blink_rate     AU45_r >= 0.50 的上升沿次数 / 秒（只描述）
  ci2 / boot_ci  按人重抽（bootstrap）的百分位区间；ci2 另给配对 t 区间
窗口 = 每个片段内连续 WINDOW 帧（不跨片段，片段尾部不足一窗的帧不用）。"""
import numpy as np

WINDOW = 100
BLINK_THETA = 0.50
FPS = 25.0


def windows(T):
    o = np.r_[0, np.cumsum(T)]; return [(o[i] + w * WINDOW, o[i] + (w + 1) * WINDOW) for i in range(len(T)) for w in range(int(T[i]) // WINDOW)]


def wstats(X, win):
    """X [S, Tt, C]：各窗口去均值后合并的平方和矩阵 [C, C] 与帧数"""
    S = np.zeros((X.shape[2], X.shape[2])); n = 0
    for a, b in win:
        d = X[:, a:b] - X[:, a:b].mean(1, keepdims=True); S += np.einsum('stc,std->cd', d, d); n += d.shape[0] * d.shape[1]
    return S, n


def frag_metrics(G4, GB, R4, RB, T):
    """G4 [M, Tt, 4] 生成 AU04–07，GB [M, Tt, 2] 生成眉；R4 [Tt, 4]、RB [Tt, 2] 真人。
    -> D_dist, D_dyn, D_vel, D_cpl, 窗口内标准差之比（生成 / 真人）[4], 联动相关（生成）[8], 联动相关（真人）[8]"""
    from scipy.stats import wasserstein_distance as W1
    o = np.r_[0, np.cumsum(T)]; win = windows(T); dist = np.mean([W1(G4[..., c].ravel(), R4[:, c]) for c in range(4)])
    dg = np.concatenate([np.diff(G4[:, o[i]:o[i + 1]], axis=1).reshape(-1, 4) for i in range(len(T))]); dr = np.concatenate([np.diff(R4[o[i]:o[i + 1]], axis=0) for i in range(len(T))])
    vel = np.mean([W1(dg[:, c], dr[:, c]) for c in range(4)])
    Sg, ng = wstats(np.concatenate([GB, G4], 2), win); Sr, nr = wstats(np.concatenate([RB, R4], 1)[None], win); sdg = np.sqrt(np.diag(Sg)[2:] / ng); sdr = np.sqrt(np.diag(Sr)[2:] / nr)
    dyn = float(np.mean(np.abs(sdg - sdr)))

    def cpl(S):
        r = np.zeros((2, 4))
        for b in range(2):
            for c in range(4):
                den = np.sqrt(S[b, b] * S[2 + c, 2 + c]); r[b, c] = S[b, 2 + c] / den if den > 1e-12 else 0.0
        return r.reshape(-1)
    cg, cr = cpl(Sg), cpl(Sr)
    return float(dist), dyn, float(vel), float(np.mean(np.abs(cg - cr))), sdg / np.maximum(sdr, 1e-9), cg, cr


def dist_dyn_au(G, R, T, cols):
    """G [S, Tt, C] 生成（S 条流合在一起），R [Tt, C] 真人；cols = 通道下标 -> 逐通道 (D_dist, D_dyn)"""
    from scipy.stats import wasserstein_distance as W1
    win = windows(T); dist = np.array([W1(G[..., c].ravel(), R[:, c]) for c in cols])
    Sg, ng = wstats(G, win); Sr, nr = wstats(R[None], win); sdg = np.sqrt(np.diag(Sg) / ng); sdr = np.sqrt(np.diag(Sr) / nr)
    return dist, np.abs(sdg[cols] - sdr[cols])


def dist_dyn(G, R, T, cols):
    """-> (D_dist, D_dyn)，各为 cols 各通道的平均"""
    d, s = dist_dyn_au(G, R, T, cols); return float(d.mean()), float(s.mean())


def stream_q(G, R, T, cols, mode, per_au=False):
    """mode：pooled = 全部流合在一起对真人；perstream = 每条流各自对真人、再对流平均（两个量都如此）"""
    if mode == 'pooled': q = [dist_dyn_au(G, R, T, cols)]
    else: q = [dist_dyn_au(G[s:s + 1], R, T, cols) for s in range(G.shape[0])]
    d = np.mean([x[0] for x in q], 0); s = np.mean([x[1] for x in q], 0)
    return (d, s) if per_au else (float(d.mean()), float(s.mean()))


def blink_rate(b45, T):
    """每秒眨眼次数：各片段内 AU45_r >= 0.50 的上升沿（片段首帧已在阈上也算一次），(次数 + 0.5) / 秒"""
    o = np.r_[0, np.cumsum(T)]; c = 0
    for i in range(len(T)):
        x = (b45[o[i]:o[i + 1]] >= BLINK_THETA).astype(np.int8); c += int(x[0]) + int(np.sum(np.diff(x) == 1))
    return (c + 0.5) / (sum(T) / FPS)


def t_ci(x, level):
    """均值的双侧 t 区间（level 为百分数）；少于 2 人为 nan"""
    from scipy.stats import t as tdist
    x = np.asarray(x, np.float64); n = len(x); d = float(x.mean())
    if n < 2: return [float('nan'), float('nan')]
    h = float(tdist.ppf(1 - (1 - level / 100) / 2, n - 1) * x.std(ddof=1) / np.sqrt(n)); return [d - h, d + h]


def ci2(x, nb, seed, level):
    """按人重抽的百分位区间与配对 t 区间（同一水平）"""
    x = np.asarray(x, np.float64); bi = np.random.default_rng(seed).integers(0, len(x), (nb, len(x))); bs = x[bi].mean(1); q = (100 - level) / 2
    return dict(d=float(x.mean()), ci_boot=[float(np.percentile(bs, q)), float(np.percentile(bs, 100 - q))], ci_t=t_ci(x, level), level=level,
                n=int(len(x)), n_neg=int((x < 0).sum()), n_pos=int((x > 0).sum()))


def boot_ci(x, bi, level):
    """x [人]：给定重抽下标 bi [nb, 人] 的均值百分位区间"""
    x = np.asarray(x, np.float64); bs = x[bi].mean(1); q = (100 - level) / 2
    return dict(d=float(x.mean()), ci=[float(np.percentile(bs, q)), float(np.percentile(bs, 100 - q))], level=level, n_persons=int(len(x)),
                n_neg=int((x < 0).sum()), n_pos=int((x > 0).sum()))
