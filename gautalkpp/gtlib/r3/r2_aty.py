#!/usr/bin/env python3
"""r10 round 2 new loss terms + the combined loss block L_V = L_R + ATY + AX.  Pure torch (float64) + an independent numpy twin.
Signal == round-1 rt_loss (imported, unchanged): crop R [N, 384, 3] -> exact low-pass operator (lowpass_matrix(384)) -> velocity d25 -> interior frames [16, 368).
ATY (anti "too typical", B0 surrogate):
  windows   3 non-overlapping 100-frame windows of the 352 interior frames: [0,100), [100,200), [200,300)
  keys      std_y, std_p   ddof-0 std of the low-passed yaw / pitch in the window
            sp50, sp90     torch.quantile of the speed |v| (== rt_loss: sqrt(sum v^2 + 1e-12)) in the window
            still_soft     mean of m_t = sigmoid((P20 - |v|) / (0.1 P20)) in the window
            sc_f           spectral centroid of the de-meaned window velocity x Hann(100) (np.hanning), power summed over 3 axes, 0.25-5 Hz (== rm_lib sc_f)
  n-score   F = piecewise-linear mid-rank ECDF of the reference window values ((i - 0.5) / N at the i-th sorted value), clipped to [0.5/N, 1 - 0.5/N]; z = ndtri(F)
  d2        z^T S^-1 z, S = covariance (ddof 1) of the reference window z; thr6 = q0.95 of the reference d2
  vector    log Q_l(d2) l in (0.25, 0.5, 0.75, 0.9, 0.95) (5); mean sigmoid((thr6 - d2) / (0.05 thr6)) (1); log(Q0.9 - Q0.1) of each RAW key over the windows (6)  -> 12
AX (per-axis amplitude incl. roll, G2 surrogate): log sqrt(mean over crops of the ddof-0 variance of the RAW interior rotation), pitch / yaw / roll -> 3
Delta = stat(batch | reference constants) - stat(reference pool | same constants); hinge L_j = mean_l relu(|Delta_l - m_jl| / s_jl - c_j)^2 with the real-vs-real null (m, s);
c: L_R and ATY 1 (stage D) / 0.5 (stage G), AX 0 always.  L_V = L_R + ATY + AX (weights 1)."""
import numpy as np
import torch
from scipy.special import ndtri
from gtlib.rt import rt_loss as RL                                                                       # round-1 L_R block (82112ffc), unchanged
FPS = RL.FPS; NFR = RL.NFR; TRIM = RL.TRIM; NI = RL.NI; P20 = RL.P20; TAU = RL.TAU
W = 100; NW = 3; KEYS = ('std_y', 'std_p', 'sp50', 'sp90', 'still_soft', 'sc_f'); NK = len(KEYS)
QD2 = (0.25, 0.50, 0.75, 0.90, 0.95)
HANN = np.hanning(W); FREQ = np.fft.rfftfreq(W, 1.0 / FPS); FMASK = (FREQ >= 0.25) & (FREQ <= 5.0)
N_ATY = 12; N_AX = 3


# ------------------------------------------------------------------ torch
def window_keys_t(LPi, vi, fr_t, hann_t, fmask_t):
    """LPi, vi [N, NI, 3] (interior low-passed rotation, velocity) -> keys [N * 3, 6]"""
    N = LPi.shape[0]; lp = LPi[:, :NW * W].reshape(N, NW, W, 3); v = vi[:, :NW * W].reshape(N, NW, W, 3)
    std = lambda x: torch.sqrt(((x - x.mean(-1, keepdim=True)) ** 2).mean(-1) + 1e-30)
    sp = torch.sqrt((v ** 2).sum(-1) + 1e-12)                                              # [N, NW, W]
    m = torch.sigmoid((P20 - sp) / TAU)
    q = torch.quantile(sp, torch.as_tensor([0.5, 0.9], dtype=sp.dtype, device=sp.device), dim=-1)   # [2, N, NW]
    vc = v - v.mean(2, keepdim=True); X = torch.fft.rfft(vc * hann_t[None, None, :, None], dim=2); P = (X.real ** 2 + X.imag ** 2).sum(-1)[..., fmask_t]   # [N, NW, nf]
    f = fr_t[fmask_t]; sc = (P * f).sum(-1) / torch.clamp(P.sum(-1), min=1e-30)
    K = torch.stack([std(lp[..., 1]), std(lp[..., 0]), q[0], q[1], m.mean(-1), sc], -1)    # [N, NW, 6]
    return K.reshape(N * NW, NK)


def ecdf_z_t(x, r):
    """x [M] values, r [N] sorted reference values -> z = ndtri(clip(F))"""
    N = r.shape[0]; idx = torch.searchsorted(r, x.contiguous(), right=True)                # number of r <= x
    i1 = torch.clamp(idx, 1, N - 1); x0 = r[i1 - 1]; x1 = r[i1]
    F = (i1.to(x.dtype) - 0.5 + (x - x0) / (x1 - x0)) / N
    F = torch.where(idx <= 0, torch.full_like(x, 0.5 / N), torch.where(idx >= N, torch.full_like(x, 1 - 0.5 / N), F))
    F = torch.clamp(F, 0.5 / N, 1 - 0.5 / N)
    return torch.special.ndtri(F)


class RefConst:
    """reference constants of one pool (numpy): sorted key values, S^-1, thr6, the pool's own ATY / AX statistic vectors"""
    def __init__(self, srt, Sinv, thr6, aty_ref, ax_ref, n_windows, n_crops):
        self.srt = [np.asarray(s, np.float64) for s in srt]; self.Sinv = np.asarray(Sinv, np.float64); self.thr6 = float(thr6)
        self.aty_ref = np.asarray(aty_ref, np.float64); self.ax_ref = np.asarray(ax_ref, np.float64); self.n_windows = int(n_windows); self.n_crops = int(n_crops)

    def arrays(self, pre='aty'):
        d = {f'{pre}__srt_{k}': s for k, s in zip(KEYS, self.srt)}
        d.update({f'{pre}__Sinv': self.Sinv, f'{pre}__thr6': np.float64(self.thr6), f'{pre}__ref': self.aty_ref, f'{pre}__ax_ref': self.ax_ref,
                  f'{pre}__n_windows': np.int64(self.n_windows), f'{pre}__n_crops': np.int64(self.n_crops)})
        return d

    @staticmethod
    def load(z, pre='aty'):
        return RefConst([z[f'{pre}__srt_{k}'] for k in KEYS], z[f'{pre}__Sinv'], z[f'{pre}__thr6'], z[f'{pre}__ref'], z[f'{pre}__ax_ref'], z[f'{pre}__n_windows'], z[f'{pre}__n_crops'])


class ATYStats:
    """torch statistic vectors of a batch of crops against fixed reference constants"""
    def __init__(self, device, rc=None):
        self.dev = device; T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)
        self.S = RL.Stats(device); self.fr = T(FREQ); self.hann = T(HANN); self.fmask = torch.as_tensor(FMASK, device=device); self.qd2 = T(QD2)
        self.q19 = T([0.1, 0.9])
        if rc is not None: self.set_ref(rc)

    def set_ref(self, rc):
        T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=self.dev)
        self.rc = rc; self.srt = [T(s) for s in rc.srt]; self.Sinv = T(rc.Sinv); self.thr6 = float(rc.thr6)

    def keys(self, R):
        LPi, vi = self.S.frame(R); return window_keys_t(LPi, vi, self.fr, self.hann, self.fmask)

    def aty_from_keys(self, Kw):
        Z = torch.stack([ecdf_z_t(Kw[:, j], self.srt[j]) for j in range(NK)], 1); d2 = ((Z @ self.Sinv) * Z).sum(-1)
        qd = torch.quantile(d2, self.qd2); soft = torch.sigmoid((self.thr6 - d2) / (0.05 * self.thr6)).mean()
        qk = torch.quantile(Kw, self.q19, dim=0)                                           # [2, 6]
        return torch.cat([torch.log(qd), soft[None], torch.log(qk[1] - qk[0])])

    def ax(self, R):
        X = R[:, TRIM:NFR - TRIM]; var = ((X - X.mean(1, keepdim=True)) ** 2).mean(1)    # [N, 3]
        return torch.log(torch.sqrt(var.mean(0)))

    def stats(self, R):
        return dict(ATY=self.aty_from_keys(self.keys(R)), AX=self.ax(R))


# ------------------------------------------------------------------ numpy twin (independent statements; G-ATY-REF)
def lowpass_np(R):
    A = RL.lowpass_matrix(NFR); return np.einsum('ij,bjk->bik', A, R)


def d25_np(x):
    return np.gradient(x, axis=1) * FPS


def window_keys_np(R):
    LP = lowpass_np(np.asarray(R, np.float64)); v = d25_np(LP); LPi = LP[:, TRIM:NFR - TRIM]; vi = v[:, TRIM:NFR - TRIM]; out = []
    for c in range(len(R)):
        for w in range(NW):
            a, b = w * W, (w + 1) * W; lw = LPi[c, a:b]; vw = vi[c, a:b]; sp = np.sqrt((vw ** 2).sum(1) + 1e-12); mt = 1.0 / (1.0 + np.exp(-(P20 - sp) / TAU))
            vcw = vw - vw.mean(0); P = (np.abs(np.fft.rfft(vcw * HANN[:, None], axis=0)) ** 2).sum(1)[FMASK]; f = FREQ[FMASK]
            out.append([np.sqrt(lw[:, 1].var() + 1e-30), np.sqrt(lw[:, 0].var() + 1e-30), np.quantile(sp, 0.5), np.quantile(sp, 0.9), mt.mean(), (P * f).sum() / max(P.sum(), 1e-30)])
    return np.asarray(out, np.float64)


def ecdf_z_np(x, r):
    N = len(r); out = np.empty(len(x))
    for i, xv in enumerate(x):
        k = int(np.searchsorted(r, xv, 'right'))
        if k <= 0: F = 0.5 / N
        elif k >= N: F = 1 - 0.5 / N
        else: F = (k - 0.5 + (xv - r[k - 1]) / (r[k] - r[k - 1])) / N
        out[i] = ndtri(min(max(F, 0.5 / N), 1 - 0.5 / N))
    return out


def refconst_np(R):
    """reference constants + the pool's own statistic vectors from reference crops R [N, 384, 3] (numpy; used to build every reference pool)"""
    Kw = window_keys_np(R); srt = [np.sort(Kw[:, j]) for j in range(NK)]
    Z = np.stack([ecdf_z_np(Kw[:, j], srt[j]) for j in range(NK)], 1); Sinv = np.linalg.inv(np.cov(Z.T)); d2 = np.einsum('ij,jk,ik->i', Z, Sinv, Z); thr6 = float(np.percentile(d2, 95))
    rc = RefConst(srt, Sinv, thr6, np.zeros(N_ATY), np.zeros(N_AX), len(Kw), len(R)); rc.aty_ref = aty_np(Kw, rc); rc.ax_ref = ax_np(R); return rc, Kw


def aty_np(Kw, rc):
    Z = np.stack([ecdf_z_np(Kw[:, j], rc.srt[j]) for j in range(NK)], 1); d2 = np.einsum('ij,jk,ik->i', Z, rc.Sinv, Z)
    soft = np.mean(1.0 / (1.0 + np.exp(-(rc.thr6 - d2) / (0.05 * rc.thr6))))
    return np.r_[np.log(np.quantile(d2, QD2)), soft, [np.log(np.quantile(Kw[:, j], 0.9) - np.quantile(Kw[:, j], 0.1)) for j in range(NK)]]


def ax_np(R):
    X = np.asarray(R, np.float64)[:, TRIM:NFR - TRIM]; return np.log(np.sqrt(X.var(1).mean(0)))


# ------------------------------------------------------------------ combined loss
class LossV:
    """L_V = L_R (round-1 RangeLoss, 8 terms, c_R) + ATY (c_aty) + AX (c = 0); refs / nulls from an RR_REF_V / RR_NULL_V npz"""
    def __init__(self, refz, nullz, c_R, c_aty, device, with_new=True):
        self.LR = RL.RangeLoss({j: refz[j] for j in RL.TERMS}, {j: (nullz[f'{j}__m'], nullz[f'{j}__s']) for j in RL.TERMS}, c_R, device)
        self.with_new = with_new; self.dev = device
        if with_new:
            T = lambda a: torch.as_tensor(np.asarray(a, np.float64), device=device)
            self.rc = RefConst.load(refz); self.AS = ATYStats(device, self.rc)
            self.ref = dict(ATY=T(self.rc.aty_ref), AX=T(self.rc.ax_ref)); self.m = {j: T(nullz[f'{j}__m']) for j in ('ATY', 'AX')}; self.s = {j: T(nullz[f'{j}__s']) for j in ('ATY', 'AX')}
            self.c = dict(ATY=float(c_aty), AX=0.0)

    def loss(self, R, sil):
        L, parts, D = self.LR.loss(R, sil)
        if self.with_new:
            st = self.AS.stats(R)
            for j in ('ATY', 'AX'):
                d = st[j] - self.ref[j]; z = (d - self.m[j]).abs() / self.s[j]
                if torch.isnan(z).any(): z = z[~torch.isnan(z)]
                parts[j] = (torch.relu(z - self.c[j]) ** 2).mean() if z.numel() else torch.zeros((), dtype=torch.float64, device=d.device); D[j] = d
                L = L + parts[j]
        return L, parts, D
