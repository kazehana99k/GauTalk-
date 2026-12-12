#!/usr/bin/env python3
"""r10 round 3 new loss terms P / B / K + the combined loss block L_C (4.7).  Pure torch (float64) + an independent numpy twin
+ the numpy hard versions used by G-SURR-REF (ii).
Signal (== round-1 rt_loss, imported unchanged): crop R [N, 384, 3] (columns pitch, yaw, roll) -> exact low-pass operator lowpass_matrix(384) -> v = d25 (np.gradient x 25)
-> interior frames [16, 368); neighbours / windows / the Schmitt recursion use the full 384-frame crop.  Speed sp = sqrt(sum v^2 + 1e-12) (== rt_loss).
P  (10, c 1): per axis a in (p, y, r): log Q0.90(|v_a|), log Q0.99(|v_a|) (torch.quantile linear, all interior frames of the batch)            -> 6
              log rho(sp) (prominence peak_prom of the thresholds file)                                                                        -> 1
              per axis log rho(|v_a|) (prominence prom_a = 0.5 x median |v_a| over the reference-pool interior frames, stored in RR_REF_C)   -> 3
              soft peak m_t = s((x_t - x_{t-1}) / tau) s((x_t - x_{t+1}) / tau) s((x_t - base_t - prom) / tau), base_t = max(min x[t-12..t], min x[t..t+12]),
              tau = 0.1 prom; rho = sum over the batch interior of m_t / (interior frames / 25)  [per s]
B  (3, c 1):  a in (y, p), h_a = thresholds rev_h1 (0.1 x fit velocity sd), tau_a = 0.25 h_a; alpha_t = s((v_a,t - h_a) / tau_a), beta_t = s((-v_a,t - h_a) / tau_a),
              q_t = alpha_t + (1 - alpha_t - beta_t) q_{t-1} from frame 0 of the crop, q_{-1} = 0.5; flips = sum over interior t of sqrt((q_t - q_{t-1})^2 + eps^2) - eps,
              eps 1e-3; r_a = sum flips / (interior frames / 25); components log r_y, log r_p, log(r_y + r_p)
K  (1, c 0):  log Q0.90 of sp_bd,t = 25 ||lr_t - lr_{t-1}|| over interior frames (lr = low-passed rotation; norm with + 1e-12 inside the root as sp)
AX (3, c 0):  == round-2 AX (r2_aty.py 1bcc1102 ATYStats.ax, imported unchanged): log sqrt(mean over crops of the ddof-0 variance of the RAW interior rotation)
Delta = stat(batch) - stat(reference pool); hinge L_j = mean_l relu(|Delta_l - m_jl| / s_jl - c_j)^2 (null m, s of the same batch shape).
L_C = L_R (round-1 RangeLoss, 8 terms, c 1) + sum of the arm terms (weights 1): LD-P = + P + B; LD-PA = + P + B + AX + K; R0 (G-LD-REPRO) = L_R only."""
import numpy as np
import torch
from scipy.special import expit
from gtlib.rt import rt_loss as RL                                                                       # round-1 L_R block (82112ffc), unchanged
from gtlib.r3 import r2_aty as AT                                                                        # round-2 AX (1bcc1102), unchanged
FPS = RL.FPS; NFR = RL.NFR; TRIM = RL.TRIM; NI = RL.NI
PK_W = 12; TAU_P = 0.1; TAU_B = 0.25; EPS_FLIP = 1e-3
P_NAMES = ('q90_p', 'q99_p', 'q90_y', 'q99_y', 'q90_r', 'q99_r', 'rho_sp', 'rho_p', 'rho_y', 'rho_r')
B_NAMES = ('r_y', 'r_p', 'r_any'); K_NAMES = ('kin_q90',); AX_NAMES = ('ax_p', 'ax_y', 'ax_r')
NAMES = dict(P=P_NAMES, B=B_NAMES, K=K_NAMES, AX=AX_NAMES)
C_HINGE = dict(P=1.0, B=1.0, AX=0.0, K=0.0)
ARM_TERMS = dict(P=('P', 'B'), PA=('P', 'B', 'AX', 'K'), R0=())


class Consts:
    """P / B / K constants: peak_prom (thresholds), prom_a (reference pool, axes p, y, r), rev_h1 (thresholds, axes p, y)"""
    def __init__(self, peak_prom, prom_ax, h_p, h_y):
        self.peak_prom = float(peak_prom); self.prom_ax = np.asarray(prom_ax, np.float64); self.h_p = float(h_p); self.h_y = float(h_y)

    def arrays(self):
        return dict(c__peak_prom=np.float64(self.peak_prom), c__prom_ax=self.prom_ax, c__rev_h1_p=np.float64(self.h_p), c__rev_h1_y=np.float64(self.h_y))

    @staticmethod
    def load(z):
        return Consts(z['c__peak_prom'], z['c__prom_ax'], z['c__rev_h1_p'], z['c__rev_h1_y'])


# ------------------------------------------------------------------ torch
class PBKStats:
    def __init__(self, device, cst, tau_mult=1.0):
        self.dev = device; self.cst = cst; self.tm = float(tau_mult)
        T = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)
        self.A = T(RL.lowpass_matrix(NFR)); self.q = T([0.90, 0.99]); self.q9 = T([0.90]); self.hyp = T([cst.h_y, cst.h_p])
        self.AXS = AT.ATYStats(device)

    def signals(self, R):
        LP = torch.einsum('ij,bjk->bik', self.A, R); return LP, RL.d25_t(LP, 1)

    def soft_peaks(self, x, prom):
        """x [N, 384] -> per-crop soft peak counts [N] over the interior"""
        tau = TAU_P * prom * self.tm; a, b = TRIM, NFR - TRIM
        xt = x[:, a:b]; xm = x[:, a - 1:b - 1]; xp = x[:, a + 1:b + 1]
        mn = x.unfold(1, PK_W + 1, 1).min(-1).values                                      # mn[:, s] = min x[s .. s + 12]
        base = torch.maximum(mn[:, a - PK_W:b - PK_W], mn[:, a:b])
        m = torch.sigmoid((xt - xm) / tau) * torch.sigmoid((xt - xp) / tau) * torch.sigmoid((xt - base - prom) / tau)
        return m.sum(1)

    def soft_flips(self, v2):
        """v2 [N, 384, 2] (yaw, pitch velocity) -> per-crop soft flip counts [N, 2] over the interior"""
        tau = TAU_B * self.hyp * self.tm; al = torch.sigmoid((v2 - self.hyp) / tau); be = torch.sigmoid((-v2 - self.hyp) / tau); cc = 1.0 - al - be
        q = torch.full((v2.shape[0], 2), 0.5, dtype=v2.dtype, device=v2.device); fl = torch.zeros_like(q)
        for t in range(NFR):
            qn = al[:, t] + cc[:, t] * q
            if TRIM <= t < NFR - TRIM: fl = fl + torch.sqrt((qn - q) ** 2 + EPS_FLIP ** 2) - EPS_FLIP
            q = qn
        return fl

    def stats(self, R, terms=('P', 'B', 'K', 'AX'), per_crop=False):
        LP, v = self.signals(R); N = R.shape[0]; Ts = N * NI / FPS; o = {}; pc = {}
        if 'P' in terms:
            av = v[:, TRIM:NFR - TRIM].abs(); comp = []
            for a in range(3):
                qa = torch.quantile(av[..., a].reshape(-1), self.q); comp += [torch.log(qa[0]), torch.log(qa[1])]
            sp = torch.sqrt((v ** 2).sum(-1) + 1e-12); cs = self.soft_peaks(sp, self.cst.peak_prom); comp.append(torch.log(cs.sum() / Ts)); pc['pk_sp'] = cs
            for a in range(3):
                ca = self.soft_peaks(v[..., a].abs(), float(self.cst.prom_ax[a])); comp.append(torch.log(ca.sum() / Ts)); pc[f'pk_{"pyr"[a]}'] = ca
            o['P'] = torch.stack(comp)
        if 'B' in terms:
            fl = self.soft_flips(torch.stack([v[..., 1], v[..., 0]], -1)); ry = fl[:, 0].sum() / Ts; rp = fl[:, 1].sum() / Ts
            o['B'] = torch.stack([torch.log(ry), torch.log(rp), torch.log(ry + rp)]); pc['fl_y'] = fl[:, 0]; pc['fl_p'] = fl[:, 1]
        if 'K' in terms:
            d = LP[:, TRIM:NFR - TRIM] - LP[:, TRIM - 1:NFR - TRIM - 1]; spbd = FPS * torch.sqrt((d ** 2).sum(-1) + 1e-12)
            o['K'] = torch.log(torch.quantile(spbd.reshape(-1), self.q9)); pc['kin_q90'] = torch.quantile(spbd, 0.9, dim=1)
        if 'AX' in terms: o['AX'] = self.AXS.ax(R)
        return (o, pc) if per_crop else o


class LossC:
    """L_C = L_R (8 terms, c 1) + the arm terms.  refR / nullR: dicts term -> vector / (m, s) for the eight L_R terms; refC / nullC: RR_REF_C / RR_NULL_C_D npz;
    refV / nullV: round-2 RR_REF_V / RR_NULL_V_D npz (AX part)"""
    def __init__(self, refR, nullR, refC, nullC, refV, nullV, arm, device, tau_mult=1.0):
        self.LR = RL.RangeLoss(refR, nullR, 1.0, device); self.terms = ARM_TERMS[arm]; self.arm = arm; self.dev = device
        T = lambda a: torch.as_tensor(np.asarray(a, np.float64), device=device)
        self.PS = PBKStats(device, Consts.load(refC), tau_mult)
        self.ref, self.m, self.s = {}, {}, {}
        for j in self.terms:
            if j == 'AX': self.ref[j] = T(refV['aty__ax_ref']); self.m[j] = T(nullV['AX__m']); self.s[j] = T(nullV['AX__s'])
            else: self.ref[j] = T(refC[f'{j}__ref']); self.m[j] = T(nullC[f'{j}__m']); self.s[j] = T(nullC[f'{j}__s'])

    def loss(self, R, sil):
        L, parts, D = self.LR.loss(R, sil)
        if self.terms:
            st = self.PS.stats(R, self.terms)
            for j in self.terms:
                d = st[j] - self.ref[j]; z = (d - self.m[j]).abs() / self.s[j]
                if torch.isnan(z).any(): z = z[~torch.isnan(z)]
                parts[j] = (torch.relu(z - C_HINGE[j]) ** 2).mean() if z.numel() else torch.zeros((), dtype=torch.float64, device=d.device); D[j] = d
                L = L + parts[j]
        return L, parts, D


# ------------------------------------------------------------------ numpy twin (independent statements; G-SURR-REF (i))
def signals_np(R):
    R = np.asarray(R, np.float64); A = RL.lowpass_matrix(NFR); LP = np.einsum('ij,bjk->bik', A, R); v = np.gradient(LP, axis=1) * FPS
    return LP, v


def _sig(x):
    return expit(x)


def soft_peaks_np(x, prom, tm=1.0):
    tau = TAU_P * prom * tm; N = x.shape[0]; out = np.zeros(N)
    for t in range(TRIM, NFR - TRIM):
        base = np.maximum(x[:, t - PK_W:t + 1].min(1), x[:, t:t + PK_W + 1].min(1))
        out += _sig((x[:, t] - x[:, t - 1]) / tau) * _sig((x[:, t] - x[:, t + 1]) / tau) * _sig((x[:, t] - base - prom) / tau)
    return out


def soft_flips_np(va, h, tm=1.0):
    tau = TAU_B * h * tm; N = va.shape[0]; q = np.full(N, 0.5); fl = np.zeros(N)
    for t in range(NFR):
        al = _sig((va[:, t] - h) / tau); be = _sig((-va[:, t] - h) / tau); qn = al + (1.0 - al - be) * q
        if TRIM <= t < NFR - TRIM: fl += np.sqrt((qn - q) ** 2 + EPS_FLIP ** 2) - EPS_FLIP
        q = qn
    return fl


def stats_np(R, cst, terms=('P', 'B', 'K', 'AX'), tm=1.0):
    LP, v = signals_np(R); N = len(LP); Ts = N * NI / FPS; o = {}; pc = {}
    vi = v[:, TRIM:NFR - TRIM]
    if 'P' in terms:
        comp = []
        for a in range(3):
            x = np.abs(vi[..., a]).ravel(); comp += [np.log(np.quantile(x, 0.90)), np.log(np.quantile(x, 0.99))]
        sp = np.sqrt((v ** 2).sum(-1) + 1e-12); cs = soft_peaks_np(sp, cst.peak_prom, tm); comp.append(np.log(cs.sum() / Ts)); pc['pk_sp'] = cs
        for a in range(3):
            ca = soft_peaks_np(np.abs(v[..., a]), float(cst.prom_ax[a]), tm); comp.append(np.log(ca.sum() / Ts)); pc[f'pk_{"pyr"[a]}'] = ca
        o['P'] = np.asarray(comp)
    if 'B' in terms:
        fy = soft_flips_np(v[..., 1], cst.h_y, tm); fp = soft_flips_np(v[..., 0], cst.h_p, tm); ry = fy.sum() / Ts; rp = fp.sum() / Ts
        o['B'] = np.asarray([np.log(ry), np.log(rp), np.log(ry + rp)]); pc['fl_y'] = fy; pc['fl_p'] = fp
    if 'K' in terms:
        d = LP[:, TRIM:NFR - TRIM] - LP[:, TRIM - 1:NFR - TRIM - 1]; spbd = FPS * np.sqrt((d ** 2).sum(-1) + 1e-12)
        o['K'] = np.asarray([np.log(np.quantile(spbd.ravel(), 0.90))]); pc['kin_q90'] = np.quantile(spbd, 0.9, axis=1)
    if 'AX' in terms: o['AX'] = AT.ax_np(R)
    return o, pc


# ------------------------------------------------------------------ numpy hard versions (G-SURR-REF (ii))
def hard_peaks_np(x, prom):
    """per-crop count of interior t with x_t > x_{t-1}, x_t > x_{t+1}, x_t - base_t > prom (the same rule with indicator functions)"""
    N = x.shape[0]; out = np.zeros(N, np.int64)
    for t in range(TRIM, NFR - TRIM):
        base = np.maximum(x[:, t - PK_W:t + 1].min(1), x[:, t:t + PK_W + 1].min(1))
        out += ((x[:, t] > x[:, t - 1]) & (x[:, t] > x[:, t + 1]) & (x[:, t] - base - prom > 0)).astype(np.int64)
    return out


def hard_flips_np(va, h):
    """hard Schmitt state machine of the same recursion (alpha = [v > h], beta = [v < -h], q_{-1} = 0.5, from frame 0): sum over interior t of |q_t - q_{t-1}|
    (q in {0, 0.5, 1}: a reversal counts 1, the first entry from the undefined start state counts 0.5)"""
    N = va.shape[0]; q = np.full(N, 0.5); fl = np.zeros(N)
    for t in range(NFR):
        al = (va[:, t] > h).astype(np.float64); be = (va[:, t] < -h).astype(np.float64); qn = al + (1.0 - al - be) * q
        if TRIM <= t < NFR - TRIM: fl += np.abs(qn - q)
        q = qn
    return fl
