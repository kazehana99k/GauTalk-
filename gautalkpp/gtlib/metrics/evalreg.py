#!/usr/bin/env python3
"""evalreg.py -- R1-REG single scorer entry for EVAL_REGISTRY_v1.

One call scores one generation family (true file [+ mis, semneu]) of the p4 token format (G4*, G4s, any later p4-format challenger whose json records
calibration / trmode / g_eps / t2c_fit) against the REAL split-7 reference and writes every registry metric that is implemented in this version:
  score block   (reused, byte-copied library erlib/ == sg/p4d/fix/d4lib): p4_score -> ES / ES_mis / dES_audio / semantics / guards (HR1, HS1, HM1, HR2, K8.2)
                + the ES split into its two terms (HR1b accuracy E|X-y|, HR1c dispersion 0.5 E|X-X'|; ES = HR1b - HR1c exactly)
  realisation   (== d4_jit): realise_cal (json calibration) -> hermite_blend k -> translation (sampled tr_from | T2C) -> T1; gate G-POSE vs the saved X64 / X8x
  reused metric code (read-only): jitter.py (JI + 12 items: K3.2, K5.3, HJI), stiff.py (SI / SI_alt: HR5; M1 / M5: K9.1), the 4C / 4D collectors
                (copies below, '== d4_common'): windows, amplitudes incl. per-axis translation (K9.4), RHO (K9.1), sway AMP / W3 / SH (K9.2), activity (K4.2)
  new K-suite code (T1 section 2): K1.1-K1.4, K2.1, K2.2, K3.1, K4.1, K4.3, K5.1 (== t1_inspect seq code), K5.2, K6.1 (FD + KID), K6.2 (FGD-kin,
                reference-speaker re-implementation), K7.1, K7.3, K7.4, half-split floors (K0.1), K_held (provisional membership until the M-VAL addendum)
  not computed here (status written to the output): instrument floor values K0.2 (R1-2 lane via compare API), bad-arm runs K0.3 (M-VAL lane; transforms
                badarm_* provided), C2ST K6.3 / FD-ind HR3 / SR HS2 / R-DGG HS3 (R1-3 instruments), K8.1, expression / joint / render / MEAD rows (own criteria).
Statistics: 28-video clustered bootstrap, rows W = stiff.boot_matrix(28, 2000, seed 0) (row 0 = point); half-split floor = median over 20 x 14/14 halves of
the REAL units, default_rng(20261010) (T1 K0.1).  Distances are reported raw and as x-floor (distance / floor median).
usage:
  evalreg.py selftest                                  synthetic unit tests (no data)
  evalreg.py build_ref                                 fit-split reference (REAL splits 0-6 only) -> out/er_ref_fit.npz
  evalreg.py score --true <..._true_cfg<c>_g<g>.npz> [--mis] [--semneu] [--dec own0] --tag NAME [--kin_mis] [--no_score]
  evalreg.py gate                                      G-REG: bit-exact comparison with the existing scorers on G4* (+ G4s) split-7 files
  evalreg.py pair --a TAG --b TAG                      paired differences a - b of every K / sway reading (same real reference, same bootstrap rows)"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r1/registry/scripts/evalreg.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import os, sys, json, time, hashlib, argparse, itertools
from pathlib import Path

J = Path(_gtpaths.src('J')); REG = J / 'r1/registry'; LIB = REG / 'erlib'; OUTD = REG / 'out'
WORK = REG / 'work'; GATES = REG / 'gates'; SRC_LIB = J / 'sg/p4d/fix/d4lib'
os.environ['P3_OUT'] = str(WORK)                                                          # p3_score / p4_score write only under r1/registry/work
for _k in ('P3CV_FOLD_DIR', 'P3_RUNS', 'P3_FIT', 'P3_SEL', 'P4_ATTR_DIR', 'P3_CLASSES', 'P3_K', 'P3_EMT_FILE'): os.environ.pop(_k, None)
pass
import numpy as np                                                                         # noqa: E402
from scipy.signal import butter, sosfiltfilt, welch                                        # noqa: E402
from scipy.stats import spearmanr                                                          # noqa: E402
from scipy import linalg as sla                                                            # noqa: E402

fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
DG = J / 'sg/p4b/diag'; DGD = J / 'sg/p3d/diag'; FXP = J / 'sg/p3d/fix'
F = dict(
    stiff=(DGD / 'stiff.py', 'b2a3fc5926a9320a301e08a71368101a'),
    jitter=(DG / 'jitter.py', '8eb487ad3b04f4b3300275b6b1aaaef4'),
    jref=(DG / 'out/jref.npz', '62c219749f7e5033ec666ee67b8234ae'),
    ref_fit=(DGD / 'out/ref_fit.npz', 'b2eae8a480e5acfaf06c523be133cbbc'),
    real7=(DGD / 'out/real7.npz', '45d0d07234b846d6f3ef4041b3bfb86b'),
    unitstats_REAL=(DGD / 'out/unitstats_REAL.npz', None),
    exlib=(FXP / 'out/exlib.npz', 'e15b9b7f227cdafacfd7166507eb93dc'),
    conv=(J / 'sg/render_cmp/conv/conv.json', 'bea1eba6d88ebd0246ab34f4847d48bb'),
    clips=(J / 'sg/render_sem/clips.json', 'b245fa0f877233d5eb28297dda69fe45'),
    confirmed=(J / 'sg/p3/sem/assoc/out/confirmed.json', '1a33d5f77f164914ec8ef235a364e599'),
    SEM_full=(J / 'sg/p3c/seam/gen/s7/GEMBMLM3C_wc0_k3_true_cfg1_g3.npz', 'd849481b9f2f9d4d66e961cb064fc386'),
)


def check_inputs():
    bad = [k for k, (p, m) in F.items() if m is not None and fmd5(p) != m]
    return dict(inputs={k: [str(p), m] for k, (p, m) in F.items()}, bad=bad, PASS=not bad)




_L = {}


def libs():
    """lazy import of the byte-copied library + read-only metric code"""
    if not _L:
        from gtlib.core import p2b_common as C                                                             # noqa: E402
        from gtlib.core import p2b_fixlib as FL; from gtlib.core import p3_common as P3; from gtlib.core import p3b_core as B3; from gtlib.core import p3c_core as C3; from gtlib.core import p3d_fix as FX3   # noqa: E401,E402
        from gtlib.core import p3_score as PSC; from gtlib.core import p2b_score as SC; from gtlib.core import p4_score as P4S; from gtlib.core import d4_t2c as T2              # noqa: E401,E402
        pass
        if str(DG) not in sys.path: pass
        from gtlib.sg import jitter as JT                                                                # noqa: E402 (asserts the 4B criterion md5)
        _L.update(C=C, FL=FL, P3=P3, B3=B3, C3=C3, FX3=FX3, PSC=PSC, SC=SC, P4S=P4S, T2=T2, JT=JT, ST=FX3.ST, RU=C.RU)
    return _L


def ST_():
    """stiff.py only (no library import; used by selftest / pure-metric code)"""
    if 'ST' not in _L:
        if str(DGD) not in sys.path: pass
        pass
        from gtlib.sg import stiff as ST                                                                 # noqa: E402
        _L['ST'] = ST
    return _L['ST']


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def dump(o, p):
    json.dump(o, open(p, 'w'), indent=1, ensure_ascii=False, default=lambda x: x.tolist() if hasattr(x, 'tolist') else (float(x) if np.isscalar(x) else str(x)))


def jdump(o):
    return json.dumps(o, sort_keys=True, default=str)


# =====================================================================================================================================================
# constants of the new K-suite code
# =====================================================================================================================================================
FPS = 25
B_BOOT = 2000; SEED_BOOT = 0; FLOOR_SEED = 20261010; FLOOR_REP = 20
QS = (10, 25, 50, 75, 90, 99)                                                              # quantile profile (T1 2.1 K1.1)
QS_T1 = (10, 25, 50, 75, 90, 95, 99)                                                       # t1_inspect Q1 (gate only)
SD_BIN = 0.002; SD_LIM = 25.0; NB = int(round(2 * SD_LIM / SD_BIN)); ZERO_BIN = NB // 2 + 1  # standardized signed histograms [under, NB bins, over]
KIN_BIN = 0.01                                                                             # == jitter.KIN_BIN (speed-norm histogram, deg/s)
ROT = ('pitch', 'yaw', 'roll'); TRX = ('x', 'y', 'z')
HCH = tuple([f'rv_{a}' for a in ROT] + [f'ra_{a}' for a in ROT] + [f'rj_{a}' for a in ROT] + [f'tv_{a}' for a in TRX])
SOS_BP13 = butter(4, [1.0, 3.0], btype='bandpass', fs=FPS, output='sos')                   # K1.4 micro-motion band
NPERSEG, NOVERLAP = 256, 128; FREQS = np.fft.rfftfreq(NPERSEG, 1.0 / FPS)                  # == stiff Welch settings
BANDS3 = ((0.3, 1.0), (1.0, 2.0), (2.0, 3.0)); BAND3_BINS = [np.flatnonzero((FREQS >= lo) & (FREQS < hi)) for lo, hi in BANDS3]
WIN_ACT = (625, 125); ACT_Q = ('log_yaw_std', 'log_dev_std', 'log_kin_p90', 'log_hpos_std')  # K4.1 / K4.3
EPS_LOG = 1e-9
K61_W, K61_HOP = 100, 50; K61_BANDS = ((0.25, 1.0), (1.0, 3.0)); K61_F = np.fft.rfftfreq(K61_W, 1.0 / FPS)
K61_BB = [np.flatnonzero((K61_F >= lo) & (K61_F < hi)) for lo, hi in K61_BANDS]; K61_HANN = np.hanning(K61_W)
K61_CH = ROT + TRX; K61_FEATS = ('log_sd', 'log_p90abs', 'log_P_0.25-1', 'log_P_1-3', 'rev_rate'); K61_D = len(K61_CH) * len(K61_FEATS)
K61_REV_H = 0.1                                                                            # reversal hysteresis = 0.1 x fit-split sd of the channel velocity
APEX_IV_NB = 750; FANO_W = 125
SEG_BINS = dict(YD=(0.0, 1.0, 0.002), logpeak=(-10.0, 10.0, 0.01), logns1=(0.0, 2.0, 0.001), dur=(0.0, 150.0, 1.0))
HALF_SPLIT_T1 = dict(rep=20, seed=20261010)


def boot_matrix(n_units, B=B_BOOT, seed=SEED_BOOT):
    return ST_().boot_matrix(n_units, B, seed)


def summ(x):
    return ST_().summ(np.asarray(x, np.float64))


# ------------------------------------------------------------------ histogram helpers
def shist(x):
    """standardized values -> counts [NB + 2]: bin 0 = below -SD_LIM, bins 1..NB = [-SD_LIM + (j-1) SD_BIN, -SD_LIM + j SD_BIN), bin NB+1 = above"""
    b = np.floor((np.asarray(x, np.float64) + SD_LIM) / SD_BIN).astype(np.int64) + 1
    return np.bincount(np.clip(b, 0, NB + 1), minlength=NB + 2).astype(np.int64)


def fold_abs(H):
    """signed histogram rows [.., NB + 2] -> |x| histogram rows [.., NB/2 + 1] (bin m = [m SD_BIN, (m+1) SD_BIN), last = overflow under + over)"""
    H = np.asarray(H); half = NB // 2; pos = H[..., ZERO_BIN:ZERO_BIN + half]; neg = H[..., 1:ZERO_BIN][..., ::-1]
    assert neg.shape[-1] == half and pos.shape[-1] == half
    return np.concatenate([pos + neg, (H[..., :1] + H[..., -1:])], -1)


def cdf_rows(H):
    c = np.cumsum(np.asarray(H, np.float64), -1); return c / c[..., -1:]


def quant_lower_edge(H, qs, width, origin=0.0):
    """== t1_inspect.quant_rows: quantile = lower edge of the first bin whose CDF >= q (origin + index x width)"""
    c = cdf_rows(H); return np.stack([origin + (c < q / 100).sum(-1) * width for q in qs], -1)


def ks_w1(Hr, Hg, width):
    """== t1_inspect.w1_ks: W1 = sum |dCDF| x width, KS = max |dCDF|"""
    cr, cg = cdf_rows(Hr), cdf_rows(Hg); d = np.abs(cr - cg); return d.sum(-1) * width, d.max(-1)


def wks(vr, ur, vg, ug, W, chunk=50):
    """weighted two-sample KS per bootstrap row: values with unit indices, sample weight = W[row, unit] (normalised per sample set)"""
    v = np.r_[np.asarray(vr, np.float64), np.asarray(vg, np.float64)]; isg = np.r_[np.zeros(len(vr), bool), np.ones(len(vg), bool)]
    u = np.r_[np.asarray(ur, np.int64), np.asarray(ug, np.int64)]; o = np.argsort(v, kind='stable'); v, isg, u = v[o], isg[o], u[o]
    last = np.r_[v[1:] != v[:-1], True]; out = np.empty(len(W))
    for a in range(0, len(W), chunk):
        w = W[a:a + chunk][:, u]; wg = np.where(isg[None], w, 0.0); wr = np.where(isg[None], 0.0, w)
        cg = np.cumsum(wg, 1); cr = np.cumsum(wr, 1); cg /= np.maximum(cg[:, -1:], 1e-300); cr /= np.maximum(cr[:, -1:], 1e-300)
        out[a:a + chunk] = np.abs(cg - cr)[:, last].max(1)
    return out


def wmedian(vals, uidx, W):
    return ST_().wmedian(np.asarray(vals, np.float64), np.asarray(uidx, np.int64), W)


def frechet(mu1, C1, mu2, C2):
    d = mu1 - mu2; cm, _ = sla.sqrtm(C1 @ C2, disp=False)
    if not np.isfinite(cm).all():
        e = 1e-6 * np.eye(len(C1)); cm, _ = sla.sqrtm((C1 + e) @ (C2 + e), disp=False)
    return float(d @ d + np.trace(C1) + np.trace(C2) - 2 * np.trace(np.real(cm)))


# ------------------------------------------------------------------ rotation helpers for K6.2 (declared Euler convention: R = Rz(roll) Ry(yaw) Rx(pitch))
def euler_to_R(rot_deg):
    p, y, r = np.deg2rad(np.asarray(rot_deg, np.float64)).T; cp, sp, cy, sy, cr, sr = np.cos(p), np.sin(p), np.cos(y), np.sin(y), np.cos(r), np.sin(r)
    Rx = np.zeros((len(p), 3, 3)); Rx[:, 0, 0] = 1; Rx[:, 1, 1] = cp; Rx[:, 1, 2] = -sp; Rx[:, 2, 1] = sp; Rx[:, 2, 2] = cp
    Ry = np.zeros((len(p), 3, 3)); Ry[:, 1, 1] = 1; Ry[:, 0, 0] = cy; Ry[:, 0, 2] = sy; Ry[:, 2, 0] = -sy; Ry[:, 2, 2] = cy
    Rz = np.zeros((len(p), 3, 3)); Rz[:, 2, 2] = 1; Rz[:, 0, 0] = cr; Rz[:, 0, 1] = -sr; Rz[:, 1, 0] = sr; Rz[:, 1, 1] = cr
    return Rz @ Ry @ Rx


def so3_log(Rm):
    """rotation matrices [n,3,3] -> axis-angle vectors [n,3] (rad)"""
    tr = np.clip((np.trace(Rm, axis1=1, axis2=2) - 1) / 2, -1.0, 1.0); th = np.arccos(tr)
    w = np.stack([Rm[:, 2, 1] - Rm[:, 1, 2], Rm[:, 0, 2] - Rm[:, 2, 0], Rm[:, 1, 0] - Rm[:, 0, 1]], 1) / 2
    s = np.sin(th); f = np.where(th > 1e-8, th / np.where(s > 1e-12, s, 1.0), 1.0); return w * f[:, None]


def fgdkin_features(rot_deg, neutral_R):
    """r54_common.kinematic_features re-implemented on reference-speaker Euler angles (caller passes the 3.125 Hz LP rotation): [orientation log(N^T R)[1:-1],
    body velocity[1:], acceleration] (rad, rad/s, rad/s^2)"""
    Rm = euler_to_R(rot_deg); n = len(Rm)
    if n < 4: return np.zeros((0, 9))
    ori = so3_log(np.einsum('ij,tjk->tik', neutral_R.T, Rm)); vel = so3_log(np.einsum('tji,tjk->tik', Rm[:-1], Rm[1:])) * FPS
    acc = np.diff(vel, axis=0) * FPS
    return np.concatenate([ori[1:-1], vel[1:], acc], 1)


# =====================================================================================================================================================
# per-stream sufficient statistics of the new K-suite rows
# =====================================================================================================================================================
class ErRef:
    """fit-split reference (REAL splits 0-6): channel velocity / acceleration / jerk sd (standardisation), stiff P20 rate, K6.1 feature mean / sd,
    K6.1 fit library (standardized windows, K7.3), FGD-kin neutral rotation"""
    def __init__(self, d):
        self.d = {k: np.asarray(v) for k, v in d.items()}
        self.sd = {c: float(self.d['sd_' + c]) for c in HCH}; self.sdv = {c: float(self.d['sdv_' + c]) for c in K61_CH}
        self.P20 = float(self.d['P20_rate']); self.k61_mu = self.d['k61_mu']; self.k61_sd = self.d['k61_sd']; self.neutral = self.d['neutral_R']

    @staticmethod
    def load(p):
        z = np.load(p); return ErRef({k: z[k] for k in z.files})


def stream_core(rot, tr):
    """LP signals and derivatives (stiff.lowpass / stiff.d25)"""
    ST = ST_(); rot = np.asarray(rot, np.float64); tr = np.asarray(tr, np.float64)
    lr, lt = ST.lowpass(rot), ST.lowpass(tr); v = ST.d25(lr); a = ST.d25(v); j = ST.d25(a); vt = ST.d25(lt)
    return rot, tr, lr, lt, v, a, j, vt


def k61_windows(v, vt, sdv):
    """K6.1 4-s window features (100 frames, hop 50) of one stream: [n_win, 30] (raw, before fit-split standardisation)"""
    V = np.c_[v, vt]; n = len(V); rows = []
    for a0 in range(0, n - K61_W + 1, K61_HOP):
        w = V[a0:a0 + K61_W]; f = []
        X = np.abs(np.fft.rfft((w - w.mean(0)) * K61_HANN[:, None], axis=0)) ** 2
        for ci, c in enumerate(K61_CH):
            eps = 1e-3 * sdv[c]; x = w[:, ci]
            f += [np.log(x.std() + eps), np.log(np.percentile(np.abs(x), 90) + eps), np.log(X[K61_BB[0], ci].mean() + eps ** 2),
                  np.log(X[K61_BB[1], ci].mean() + eps ** 2), reversals(x, K61_REV_H * sdv[c]) / (K61_W / FPS)]
        rows.append(f)
    return np.asarray(rows, np.float64).reshape(-1, K61_D)


def reversals(v, h):
    """== jitter.reversals (Schmitt-trigger sign changes of |v| > h frames)"""
    v = np.asarray(v, np.float64); s = np.sign(v[np.abs(v) > h])
    return int((s[1:] != s[:-1]).sum()) if len(s) > 1 else 0


def act_windows(rot, tr, L1, kin):
    """K4.1 / K4.3 window log-activity rows {w: [n_win, 4]} (yaw std, slow-layer deviation std, kin p90, horizontal position std)"""
    dev = rot - np.asarray(L1, np.float64)[:, :3]; n = len(rot); out = {}
    for w in WIN_ACT:
        rows = [(np.log(max(rot[a:a + w, 1].std(), EPS_LOG)), np.log(max(np.sqrt(dev[a:a + w].var(0).sum()), EPS_LOG)),
                 np.log(max(np.percentile(kin[a:a + w], 90), EPS_LOG)), np.log(max(tr[a:a + w, 0].std(), EPS_LOG))) for a in range(0, n - w + 1, w)]
        out[w] = np.asarray(rows, np.float64).reshape(-1, 4)
    return out


class KinAcc:
    """per-unit accumulation of the new K-suite statistics (one set = REAL or one generated arm).  Window-level rows are kept with (unit, span, draw)."""
    def __init__(self, U, ref):
        self.U = list(U); self.ix = {u: i for i, u in enumerate(self.U)}; self.ref = ref; nU = len(self.U)
        self.S = dict(hist=np.zeros((len(HCH), nU, NB + 2), np.int64), mom=np.zeros((len(HCH), nU, 3)), still=np.zeros((nU, 3)),
                      welch=np.zeros((nU, 1 + 3 * len(FREQS))), apiv=np.zeros((nU, APEX_IV_NB + 1), np.int64), fano=np.zeros((nU, 3)),
                      fgd=np.zeros((nU, 1 + 9 + 81)), k61_n=np.zeros(nU), k61_s1=np.zeros((nU, K61_D)), k61_s2=np.zeros((nU, K61_D, K61_D)))
        self.win = {w: [] for w in WIN_ACT}; self.k61 = []; self.k61u = []; self.rots = {}

    def add(self, unit, rot, tr, L1, span, draw, apex=None, keep_rot=False):
        ST = ST_(); u = self.ix[unit]; rot, tr, lr, lt, v, a, j, vt = stream_core(rot, tr); n = len(rot); ref = self.ref
        ch = dict(zip(HCH, [v[:, 0], v[:, 1], v[:, 2], a[:, 0], a[:, 1], a[:, 2], j[:, 0], j[:, 1], j[:, 2], vt[:, 0], vt[:, 1], vt[:, 2]]))
        for ci, c in enumerate(HCH):
            x = ch[c]; self.S['hist'][ci, u] += shist(x / ref.sd[c]); self.S['mom'][ci, u] += np.r_[n, x.sum(), (x * x).sum()]
        rate = np.linalg.norm(v, axis=1); still = rate < ref.P20; mic = ST.d25(ST.bandpass(rot, SOS_BP13))
        self.S['still'][u] += np.r_[n, still.sum(), (mic[still] ** 2).sum()]
        if n >= NPERSEG:
            _, Pv = welch(ST.d25(rot), fs=FPS, window='hann', nperseg=NPERSEG, noverlap=NOVERLAP, detrend='constant', scaling='density', axis=0)
            nw = (n - NPERSEG) // (NPERSEG - NOVERLAP) + 1; self.S['welch'][u] += np.r_[nw, (Pv * nw).T.ravel()]
        kin = kin_speed(rot)
        for w, arr in act_windows(rot, tr, L1, kin).items():
            if len(arr): self.win[w].append(np.c_[np.full(len(arr), u), np.full(len(arr), span), np.full(len(arr), draw), np.arange(len(arr)), arr])
        if apex is not None:
            ap = np.sort(np.asarray(apex, np.int64)); iv = np.diff(ap)
            if len(iv): self.S['apiv'][u] += np.bincount(np.minimum(iv, APEX_IV_NB), minlength=APEX_IV_NB + 1)
            nwin = n // FANO_W
            if nwin: c = np.bincount(np.minimum(ap // FANO_W, nwin), minlength=nwin + 1)[:nwin].astype(float); self.S['fano'][u] += np.r_[nwin, c.sum(), (c * c).sum()]
        fg = fgdkin_features(lr, ref.neutral)                                              # LP rotation (T1 2.0 rule; r54 used raw)
        if len(fg): self.S['fgd'][u] += np.r_[len(fg), fg.sum(0), (fg.T @ fg).ravel()]
        kw = k61_windows(v, vt, ref.sdv)
        if len(kw):
            z = (kw - ref.k61_mu[None]) / ref.k61_sd[None]; self.k61.append(z); self.k61u.append(np.full(len(z), u))
            self.S['k61_n'][u] += len(z); self.S['k61_s1'][u] += z.sum(0); self.S['k61_s2'][u] += z.T @ z
        if keep_rot: self.rots[(draw, span)] = (u, np.asarray(rot, np.float32))

    def finish(self):
        A = dict(self.S); A['units'] = np.asarray(self.U)
        for w in WIN_ACT: A[f'win{w}'] = np.concatenate(self.win[w], 0) if self.win[w] else np.zeros((0, 8))
        A['k61'] = np.concatenate(self.k61, 0) if self.k61 else np.zeros((0, K61_D)); A['k61u'] = np.concatenate(self.k61u) if self.k61u else np.zeros(0, np.int64)
        if self.rots: A['div'] = div_sums(self.rots, len(self.U))
        return A


def kin_speed(rot):
    """== jitter.kin_speed == p3b_core.kin_speed"""
    ST = ST_(); lp = ST.lowpass(np.asarray(rot, np.float64)); v = np.diff(lp, axis=0, prepend=lp[:1]); return np.sqrt((v ** 2).sum(1)) * FPS


def div_sums(rots, nU):
    """K7.1: per unit [frame-pairs, sum of per-frame Euler-angle distances (deg)] over all draw pairs of the same span"""
    out = np.zeros((nU, 2)); spans = sorted({s for _, s in rots}); draws = sorted({d for d, _ in rots})
    for s in spans:
        R = [rots[(d, s)] for d in draws if (d, s) in rots]
        if len(R) < 2: continue
        u = R[0][0]
        for (_, a), (_, b) in itertools.combinations(R, 2):
            d = np.linalg.norm(a.astype(np.float64) - b.astype(np.float64), axis=1); out[u] += np.r_[len(d), d.sum()]
    return out


def kid_sums(Z, uidx, nU, d=K61_D, chunk=1000):
    """K6.1 KID: per-unit sums of the explicit cubic-polynomial feature map phi (k(x,y) = (x.y/d + 1)^3) and of k(x,x)"""
    dim = 1 + d + d * d + d ** 3; S = np.zeros((nU, dim)); Q = np.zeros(nU); n = np.zeros(nU)
    c1, c2, c3 = np.sqrt(3.0 / d), np.sqrt(3.0) / d, d ** -1.5
    for a in range(0, len(Z), chunk):
        x = Z[a:a + chunk]; m = len(x); u = uidx[a:a + chunk]
        phi = np.concatenate([np.ones((m, 1)), c1 * x, c2 * np.einsum('ni,nj->nij', x, x).reshape(m, -1), c3 * np.einsum('ni,nj,nk->nijk', x, x, x).reshape(m, -1)], 1)
        oh = np.zeros((nU, m)); oh[u, np.arange(m)] = 1.0; S += oh @ phi; Q += oh @ ((1 + (x * x).sum(1) / d) ** 3); n += oh.sum(1)
    return S, Q, n


def kid_rows(Sr, Qr, nr, Sg, Qg, ng, W, chunk=100):
    out = np.empty(len(W))
    for a in range(0, len(W), chunk):
        w = W[a:a + chunk]; sr = w @ Sr; sg = w @ Sg; qr = w @ Qr; qg = w @ Qg; Nr = w @ nr; Ng = w @ ng
        kgg = ((sg * sg).sum(1) - qg) / (Ng * (Ng - 1)); krr = ((sr * sr).sum(1) - qr) / (Nr * (Nr - 1)); kgr = (sg * sr).sum(1) / (Ng * Nr)
        out[a:a + chunk] = kgg + krr - 2 * kgr
    return out


def fd_rows(Ar_n, Ar_s1, Ar_s2, Ag_n, Ag_s1, Ag_s2, W):
    """Frechet distance per bootstrap row from per-unit sums (n, sum x, sum x x^T)"""
    out = np.empty(len(W)); d = Ar_s1.shape[1]
    for r in range(len(W)):
        w = W[r]
        nr_ = w @ Ar_n; mr = (w @ Ar_s1) / nr_; Cr = (np.tensordot(w, Ar_s2, 1) - nr_ * np.outer(mr, mr)) / (nr_ - 1)
        ng_ = w @ Ag_n; mg = (w @ Ag_s1) / ng_; Cg = (np.tensordot(w, Ag_s2, 1) - ng_ * np.outer(mg, mg)) / (ng_ - 1)
        out[r] = frechet(mg, Cg, mr, Cr)
    return out


# =====================================================================================================================================================
# readings (gen vs real) over bootstrap rows; every function returns a flat dict name -> array [rows]
# =====================================================================================================================================================
def read_K1(Ar, Ag, W, chunk=100):
    """K1.1 (per-axis angular velocity), K1.2 (acceleration, jerk), K1.3 (translation velocity): KS on signed standardized histograms; quantile
    profile QP = mean_q |log Q_g(q) / Q_r(q)| on |x| (q in QS); log sd ratio; W1(|x|) / IQR_real (x-floor via half-split)"""
    o = {}
    for ci, c in enumerate(HCH):
        Hr = Ar['hist'][ci].astype(np.float64); Hg = Ag['hist'][ci].astype(np.float64)
        ks = np.empty(len(W)); qp = np.empty(len(W)); w1i = np.empty(len(W)); qrat = np.empty((len(W), len(QS)))
        for a in range(0, len(W), chunk):
            hr = W[a:a + chunk] @ Hr; hg = W[a:a + chunk] @ Hg; _, ks[a:a + chunk] = ks_w1(hr, hg, SD_BIN)
            fr = fold_abs(hr); fg = fold_abs(hg); qr = quant_lower_edge(fr, QS, SD_BIN); qg = quant_lower_edge(fg, QS, SD_BIN)
            qr = np.maximum(qr, SD_BIN / 2); qg = np.maximum(qg, SD_BIN / 2); lr = np.log(qg / qr); qrat[a:a + chunk] = qg / qr; qp[a:a + chunk] = np.abs(lr).mean(1)
            w1, _ = ks_w1(fr, fg, SD_BIN); iq = quant_lower_edge(fr, (25, 75), SD_BIN); w1i[a:a + chunk] = w1 / np.maximum(iq[:, 1] - iq[:, 0], SD_BIN)
        mr = W @ Ar['mom'][ci]; mg = W @ Ag['mom'][ci]
        sdr = np.sqrt(np.maximum(mr[:, 2] / mr[:, 0] - (mr[:, 1] / mr[:, 0]) ** 2, 0)); sdg = np.sqrt(np.maximum(mg[:, 2] / mg[:, 0] - (mg[:, 1] / mg[:, 0]) ** 2, 0))
        o[f'{c}|KS'] = ks; o[f'{c}|QP'] = qp; o[f'{c}|W1_IQR'] = w1i; o[f'{c}|logsd'] = np.log(sdg / sdr)
        for qi, q in enumerate(QS): o[f'{c}|q{q}_ratio'] = qrat[:, qi]
    return o


def read_K1_speed(JAr, JAg, W, chunk=100, qs=QS):
    """K1.1 speed norm (jitter kin histogram, 0.01 deg/s; == t1_inspect Q1 rules): KS, W1, quantile ratios, QP; HR2b quantile-profile guard pieces;
    Hellinger on 1-deg/s bins (descriptive)"""
    Kr = JAr['kin'].astype(np.float64); Kg = JAg['kin'].astype(np.float64); o = {}
    ks = np.empty(len(W)); w1 = np.empty(len(W)); qrat = np.empty((len(W), len(qs))); hel = np.empty(len(W))
    nb = Kr.shape[1]; nc = (nb - 1) // 100
    for a in range(0, len(W), chunk):
        hr = W[a:a + chunk] @ Kr; hg = W[a:a + chunk] @ Kg; w1[a:a + chunk], ks[a:a + chunk] = ks_w1(hr, hg, KIN_BIN)
        qr = quant_lower_edge(hr, qs, KIN_BIN); qg = quant_lower_edge(hg, qs, KIN_BIN); qrat[a:a + chunk] = qg / qr
        cr = np.c_[hr[:, :nc * 100].reshape(len(hr), nc, 100).sum(2), hr[:, nc * 100:].sum(1)]; cg = np.c_[hg[:, :nc * 100].reshape(len(hg), nc, 100).sum(2), hg[:, nc * 100:].sum(1)]
        pr = cr / cr.sum(1, keepdims=True); pg = cg / cg.sum(1, keepdims=True); hel[a:a + chunk] = np.sqrt(np.maximum(1 - np.sqrt(pr * pg).sum(1), 0))
    o['speed|KS'] = ks; o['speed|W1'] = w1; o['speed|Hellinger'] = hel; o['speed|QP'] = np.abs(np.log(qrat)).mean(1)
    for qi, q in enumerate(qs): o[f'speed|q{q}_ratio'] = qrat[:, qi]
    return o


def read_K1_4(Ar, Ag, W):
    sr = W @ Ar['still']; sg = W @ Ag['still']
    shr = sr[:, 1] / sr[:, 0]; shg = sg[:, 1] / sg[:, 0]; mr = np.sqrt(sr[:, 2] / sr[:, 1]); mg = np.sqrt(sg[:, 2] / sg[:, 1])
    return {'K1.4|still_share_gen': shg, 'K1.4|still_share_real': shr, 'K1.4|still_share_diff': shg - shr, 'K1.4|abs_share_diff': np.abs(shg - shr),
            'K1.4|micro_logratio': np.log(mg / mr), 'K1.4|abs_micro_logratio': np.abs(np.log(mg / mr))}


def read_K3_1(Ar, Ag, W):
    o = {}; L = []
    for tag, A in (('r', Ar), ('g', Ag)):
        s = W @ A['welch']; P = (s[:, 1:] / s[:, :1]).reshape(len(W), 3, len(FREQS)); o[tag] = np.stack([np.stack([P[:, ax, b].mean(1) for b in BAND3_BINS], 1) for ax in range(3)], 1)
    out = {}
    for ax in range(3):
        for bi, (lo, hi) in enumerate(BANDS3):
            lr = np.log(o['g'][:, ax, bi] / o['r'][:, ax, bi]); out[f'K3.1|{ROT[ax]}|{lo:g}-{hi:g}Hz_logratio'] = lr; L.append(np.abs(lr))
    out['K3.1|mean_abs_logratio'] = np.mean(L, 0)
    return out


def read_K4_1(Ar, Ag, W):
    """K4.1 single-draw window log activity: within-stream pooled sd ratio gen / real; weighted KS of the window values"""
    out = {}; nU = W.shape[1]
    for w in WIN_ACT:
        R = Ar[f'win{w}']; G = Ag[f'win{w}']
        for qi, q in enumerate(ACT_Q):
            sp = {}
            for tag, A in (('r', R), ('g', G)):
                SS = np.zeros(nU); DF = np.zeros(nU)
                if len(A):
                    key = A[:, 1] * 1000 + A[:, 2]; uu = A[:, 0].astype(np.int64)
                    for kv in np.unique(key):
                        m = key == kv
                        if m.sum() >= 2: x = A[m, 4 + qi]; SS[uu[m][0]] += ((x - x.mean()) ** 2).sum(); DF[uu[m][0]] += m.sum() - 1
                sp[tag] = np.sqrt((W @ SS) / (W @ DF))
            out[f'K4.1|{w}|{q}|spread_ratio'] = sp['g'] / sp['r']; out[f'K4.1|{w}|{q}|abs_log_spread'] = np.abs(np.log(sp['g'] / sp['r']))
            out[f'K4.1|{w}|{q}|KS'] = wks(R[:, 4 + qi], R[:, 0].astype(np.int64), G[:, 4 + qi], G[:, 0].astype(np.int64), W)
        out[f'K4.1|{w}|mean_abs_log_spread'] = np.mean([out[f'K4.1|{w}|{q}|abs_log_spread'] for q in ACT_Q], 0)
    return out


def read_K4_3(Ar, Ag, W, Am=None):
    """K4.3 window conditional fair energy score (M draws per window, 4-D log activity standardized by the real window sd); with Am (mis): dES_win"""
    RU = libs()['RU']; out = {}
    for w in WIN_ACT:
        R = Ar[f'win{w}']; G = Ag[f'win{w}']
        if not len(R) or not len(G): continue
        sd = R[:, 4:].std(0); key_r = {(int(s), int(i)): j for j, (s, i) in enumerate(zip(R[:, 1], R[:, 3]))}

        def es_win(G_):
            draws = np.unique(G_[:, 2]); M = len(draws); dpos = {int(d): k for k, d in enumerate(draws)}
            Z = np.full((M, len(R), 4), np.nan)
            for row in G_: Z[dpos[int(row[2])], key_r[(int(row[1]), int(row[3]))]] = row[4:]
            assert np.isfinite(Z).all(), 'generated windows do not cover the real windows'
            t1, Db = RU.es_terms(Z / sd, R[:, 4:] / sd); return t1 - 0.5 * Db, t1, 0.5 * Db
        uw = R[:, 0].astype(np.int64); nU = W.shape[1]; cnt = np.bincount(uw, minlength=nU).astype(float)
        rm = lambda x: (W @ np.bincount(uw, weights=x, minlength=nU)) / (W @ cnt)
        es, acc, dis = es_win(G); out[f'K4.3|{w}|ES'] = rm(es); out[f'K4.3|{w}|acc'] = rm(acc); out[f'K4.3|{w}|disp'] = rm(dis)
        if Am is not None and len(Am[f'win{w}']):
            em, _, _ = es_win(Am[f'win{w}']); out[f'K4.3|{w}|dES_audio'] = rm(em - es)
    return out


def t1_stream_tables(z, real):
    """== t1_inspect.stream_tables"""
    if real:
        sp = z['i'].astype(int); st = z['s'].astype(int); dr = np.zeros(len(sp), int); keep = np.isfinite(z['logpeak'])
    else:
        sp = z['span'].astype(int); st = z['t'].astype(int); dr = z['k'].astype(int); keep = z['keep'].astype(bool) & np.isfinite(z['logpeak'])
    key = dr * 1000 + sp; o = np.lexsort((st, key)); out = {}
    for idx in np.split(o, np.flatnonzero(np.diff(key[o])) + 1):
        idx = idx[keep[idx]]
        if len(idx) < 8: continue
        out[(int(dr[idx[0]]), int(sp[idx[0]]))] = dict(t=st[idx], lp=z['logpeak'][idx].astype(float), YD=z['YD'][idx].astype(float), ns=z['ns'][idx].astype(float))
    return out


def t1_seq_stats(S, span_unit, nU, lags=(1, 2, 3, 5, 10), win=625):
    """== t1_inspect.seq_stats"""
    keys = ('lp', 'YD', 'ns'); acc = {k: np.zeros((nU, 2 + len(lags) * 2 + 4)) for k in keys}
    for (d, s), T in S.items():
        u = span_unit[s]
        for k in keys:
            x = T[k]; m = x.mean(); xc = x - m; row = [len(x), (xc * xc).sum()]
            for L in lags: row += [(xc[L:] * xc[:-L]).sum(), max(len(x) - L, 0)]
            wi = T['t'] // win; wm = np.array([x[wi == w].mean() for w in np.unique(wi) if (wi == w).sum() >= 3])
            row += [len(wm), ((wm - wm.mean()) ** 2).sum() if len(wm) > 1 else 0.0, m, 1.0]
            acc[k][u] += np.asarray(row)
    return acc


def t1_seq_read(A, W, lags=(1, 2, 3, 5, 10)):
    """== t1_inspect.seq_read"""
    out = {}
    for k, a in A.items():
        n, ss = W @ a[:, 0], W @ a[:, 1]; o = {}
        for j, L in enumerate(lags):
            o[f'acf{L}'] = (W @ a[:, 2 + 2 * j]) / ss * (n / np.maximum(W @ a[:, 3 + 2 * j], 1))
        b = 2 + 2 * len(lags); o['win25_sd_within_span'] = np.sqrt((W @ a[:, b + 1]) / np.maximum(W @ a[:, b] - (W @ a[:, b + 3]), 1))
        o['within_span_sd'] = np.sqrt(ss / np.maximum(n - (W @ a[:, b + 3]), 1))
        out[k] = o
    return out


def read_K5_1(seg_r, seg_g, span_unit, W):
    nU = W.shape[1]
    Rr = t1_seq_read(t1_seq_stats(t1_stream_tables(seg_r, True), span_unit, nU), W); Rg = t1_seq_read(t1_seq_stats(t1_stream_tables(seg_g, False), span_unit, nU), W)
    out = {}
    for k in ('lp', 'YD', 'ns'):
        for q in Rg[k]: out[f'K5.1|{k}|{q}|gen'] = Rg[k][q]; out[f'K5.1|{k}|{q}|real'] = Rr[k][q]
        out[f'K5.1|{k}|acf1_diff'] = Rg[k]['acf1'] - Rr[k]['acf1']; out[f'K5.1|{k}|abs_acf1_diff'] = np.abs(out[f'K5.1|{k}|acf1_diff'])
        out[f'K5.1|{k}|win25_sd_ratio'] = Rg[k]['win25_sd_within_span'] / Rr[k]['win25_sd_within_span']
    return out


def read_K5_2(Ar, Ag, W):
    _, ks = ks_w1(W @ Ar['apiv'].astype(np.float64), W @ Ag['apiv'].astype(np.float64), 1.0)
    fr = W @ Ar['fano']; fg = W @ Ag['fano']
    fano = lambda f: (f[:, 2] / f[:, 0] - (f[:, 1] / f[:, 0]) ** 2) / (f[:, 1] / f[:, 0])
    return {'K5.2|interval_KS': ks, 'K5.2|fano_logratio': np.log(fano(fg) / fano(fr)), 'K5.2|abs_fano_logratio': np.abs(np.log(fano(fg) / fano(fr))),
            'K5.2|fano_gen': fano(fg), 'K5.2|fano_real': fano(fr)}


def read_K6(Ar, Ag, W, kidS=None):
    o = {}
    o['K6.1|FD'] = fd_rows(Ar['k61_n'], Ar['k61_s1'], Ar['k61_s2'], Ag['k61_n'], Ag['k61_s1'], Ag['k61_s2'], W)
    kr = kidS['r'] if kidS else kid_sums(Ar['k61'], Ar['k61u'].astype(np.int64), W.shape[1]); kg = kidS['g'] if kidS else kid_sums(Ag['k61'], Ag['k61u'].astype(np.int64), W.shape[1])
    o['K6.1|KID'] = kid_rows(kr[0], kr[1], kr[2], kg[0], kg[1], kg[2], W)
    fr, fg = Ar['fgd'], Ag['fgd']
    o['K6.2|FGDkin'] = fd_rows(fr[:, 0], fr[:, 1:10], fr[:, 10:].reshape(-1, 9, 9), fg[:, 0], fg[:, 1:10], fg[:, 10:].reshape(-1, 9, 9), W)
    return o


def read_K7(Ar, Ag, W, lib=None):
    o = {}
    if 'div' in Ag:
        d = W @ Ag['div']; o['K7.1|Div_deg'] = d[:, 1] / d[:, 0]
    if lib is not None and len(Ag['k61']) and len(Ar['k61']):
        dg = nn_dist(Ag['k61'], lib); dr = nn_dist(Ar['k61'], lib)
        from scipy.stats import mannwhitneyu
        U_ = mannwhitneyu(dg, dr, alternative='two-sided').statistic; n1, n2 = len(dg), len(dr)
        z = (U_ - n1 * n2 / 2) / np.sqrt(n1 * n2 * (n1 + n2 + 1) / 12)
        mg = wmedian(dg, Ag['k61u'], W); mr = wmedian(dr, Ar['k61u'], W)
        o['K7.3|MW_z'] = np.full(len(W), np.nan); o['K7.3|MW_z'][0] = z; o['K7.3|median_nn_ratio'] = mg / mr
    return o


def nn_dist(X, L, chunk=1000):
    X = np.asarray(X, np.float32); L = np.asarray(L, np.float32); l2 = (L * L).sum(1); out = np.empty(len(X))
    for a in range(0, len(X), chunk):
        x = X[a:a + chunk]; d2 = (x * x).sum(1)[:, None] + l2[None] - 2 * x @ L.T; out[a:a + chunk] = np.sqrt(np.maximum(d2.min(1), 0))
    return out


def read_K2_1(seg_r, seg_g, uni_r, uni_g, W, dlj=None):
    """K2.1 segment attribute distributions: KS (weighted) of YD, logpeak, logns1, dur; JS of ns categories; DLJ / peak position KS from stiff seg arrays"""
    o = {}
    kr = np.isfinite(seg_r['logpeak']); kg = seg_g['keep'].astype(bool) & np.isfinite(seg_g['logpeak'])
    for a in ('YD', 'logpeak', 'logns1'):
        o[f'K2.1|{a}|KS'] = wks(seg_r[a][kr], uni_r[kr], seg_g[a][kg], uni_g[kg], W)
    o['K2.1|dur|KS'] = wks(seg_r['d'].astype(float), uni_r, seg_g['dur'].astype(float), uni_g, W)
    nU = W.shape[1]; Hr = np.zeros((nU, 6)); Hg = np.zeros((nU, 6))
    np.add.at(Hr, (uni_r[kr], np.minimum(seg_r['ns'][kr], 5)), 1); np.add.at(Hg, (uni_g[kg], np.minimum(seg_g['ns'][kg], 5)), 1)
    pr = W @ Hr; pg = W @ Hg; pr /= pr.sum(1, keepdims=True); pg /= pg.sum(1, keepdims=True); m = 0.5 * (pr + pg)
    kl = lambda p, q: np.where(p > 0, p * np.log(np.where(p > 0, p, 1) / np.where(q > 0, q, 1)), 0).sum(1)
    o['K2.1|ns|JS'] = 0.5 * kl(pr, m) + 0.5 * kl(pg, m)
    if dlj is not None:
        (dr, ur, pr_, ), (dg, ug, pg_) = dlj
        o['K2.1|logDLJ|KS'] = wks(np.log(dr), ur, np.log(dg), ug, W); o['K2.1|peakpos|KS'] = wks(pr_, ur, pg_, ug, W)
    return o


def k2_2_fidelity(seg_g, att_raw):
    """K2.2 (== t1_transfer realised_vs_sampled): per attribute Pearson r, OLS slope, mean difference (point values, descriptive)"""
    keep = seg_g['keep'].astype(bool) & np.isfinite(seg_g['logpeak']) & np.isfinite(seg_g['YD']); ar = np.asarray(att_raw, np.float64)[keep]
    S = dict(YD=ar[:, 0], logns1=ar[:, 1], logpeak=ar[:, 2]); R = dict(YD=seg_g['YD'][keep].astype(float), logns1=np.log(seg_g['ns'][keep].astype(float) + 1.0),
                                                                      logpeak=seg_g['logpeak'][keep].astype(float))
    st = lambda x, y: dict(r=float(np.corrcoef(x, y)[0, 1]), slope=float(np.cov(x, y)[0, 1] / np.var(x)), mean_diff=float((y - x).mean()), sd_x=float(x.std()), sd_y=float(y.std()))
    return dict(n=int(keep.sum()), **{k: st(S[k], R[k]) for k in S})


# =====================================================================================================================================================
# 4C / 4D collectors (copied; gate G-REG-COLL / G-REG-VAL)
# =====================================================================================================================================================
SOS_LO = butter(4, [0.3, 2.0], btype='bandpass', fs=FPS, output='sos')
WINS = (625, 125); WQ = ('yaw_std', 'hpos_std', 'hvel_std', 'kin_p90')


def amp_stats(rot, tr):
    """== d4_common.amp_stats"""
    JT = libs()['JT']; rot = np.asarray(rot, np.float64); tr = np.asarray(tr, np.float64); n = len(rot); o = {}; v = JT.d25(tr[:, :2])
    o['pos'] = np.r_[n, n * tr[:, 0].var(), n * tr[:, 1].var()]; o['ang'] = np.r_[n, n * rot.var(0)]
    o['mom'] = np.r_[n, v[:, 0].sum(), (v[:, 0] ** 2).sum(), v[:, 1].sum(), (v[:, 1] ** 2).sum()]
    if n >= JT.MIN_BAND:
        b = sosfiltfilt(SOS_LO, v, axis=0); o['lo'] = np.r_[n, (b ** 2).sum(0)]
    else: o['lo'] = np.zeros(3)
    o['pos3'] = np.r_[n, n * tr[:, :3].var(0)]
    return o


def rho_mom(trx, ydk):
    """== d4_common.rho_mom"""
    a = np.asarray(trx, np.float64); b = np.asarray(ydk, np.float64); a = a - a.mean(); b = b - b.mean(); return np.r_[len(a), (a * a).sum(), (b * b).sum(), (a * b).sum()]


def rho_rows(M, W):
    s = W @ M; return s[:, 3] / np.sqrt(s[:, 1] * s[:, 2])


def win_stats(rot, tr):
    """== d4_common.win_stats"""
    JT = libs()['JT']; rot = np.asarray(rot, np.float64); tr = np.asarray(tr, np.float64); n = len(rot); k = JT.kin_speed(rot); vh = JT.d25(tr[:, 0]); out = {}
    for w in WINS:
        rows = [(rot[a:a + w, 1].std(), tr[a:a + w, 0].std(), vh[a:a + w].std(), np.percentile(k[a:a + w], 90)) for a in range(0, n - w + 1, w)]
        out[w] = np.asarray(rows, np.float64).reshape(-1, 4)
    return out, k, vh


class Coll:
    """== d4_common.Coll"""
    def __init__(self, U, clips, spaces):
        self.U = list(U); self.ix = {u: i for i, u in enumerate(self.U)}; self.sp = tuple(spaces); self.amp = {sp: {} for sp in spaces}; self.win = {sp: {} for sp in spaces}
        self.nd = {}; self.clipv = {sp: {c['clip']: [] for c in clips} for sp in spaces}; self.clips = clips

    def add_amp(self, sp, unit, key, v):
        u = self.ix[unit]
        if key not in self.amp[sp]: self.amp[sp][key] = np.zeros((len(self.U), len(v)))
        self.amp[sp][key][u] += v

    def add(self, sp, i, unit, rot, tr):
        a = amp_stats(rot, tr)
        for k, v in a.items(): self.add_amp(sp, unit, k, v)
        ws, kk, vh = win_stats(rot, tr)
        for w, arr in ws.items():
            key = (i, w)
            if key not in self.win[sp]: self.win[sp][key] = np.zeros_like(arr); self.nd[(sp, key)] = 0
            self.win[sp][key] += arr; self.nd[(sp, key)] += 1
        for c in self.clips:
            if c['i'] == i:
                a0, b0 = c['t0'], c['t0'] + c['n']
                self.clipv[sp][c['clip']].append([rot[a0:b0, 1].std(), tr[a0:b0, 0].std(), vh[a0:b0].std(), np.percentile(kk[a0:b0], 90)])

    def windows(self, sp, w, nsp):
        parts = [self.win[sp][(i, w)] / self.nd[(sp, (i, w))] for i in range(nsp) if (i, w) in self.win[sp]]
        span = np.concatenate([np.full(len(self.win[sp][(i, w)]), i) for i in range(nsp) if (i, w) in self.win[sp]]) if parts else np.zeros(0, int)
        return (np.concatenate(parts, 0) if parts else np.zeros((0, 4))), span

    def to_npz(self, p, nsp):
        d = {}
        for sp in self.sp:
            for k, v in self.amp[sp].items(): d[f'{sp}__amp__{k}'] = v
            for w in WINS: arr, span = self.windows(sp, w, nsp); d[f'{sp}__win__{w}'] = arr; d[f'{sp}__wspan__{w}'] = span
            for c in self.clips: d[f'{sp}__clip__{c["clip"]}'] = np.asarray(self.clipv[sp][c['clip']], np.float64)
        np.savez_compressed(p, **d)


def load_coll(p):
    z = np.load(p); out = {}
    for f in z.files:
        sp, kind, key = f.split('__', 2); out.setdefault(sp, dict(amp={}, win={}, wspan={}, clip={}))[kind][int(key) if kind in ('win', 'wspan') else key] = z[f]
    return out


def clips_list(ids):
    jpos = {int(j): i for i, j in enumerate(ids)}
    return [dict(clip=c['clip'], i=jpos[int(c['j'])], t0=int(c['t0']), n=int(c['n'])) for c in json.load(open(F['clips'][0]))['clips']]


def ampv(A, W_):
    """== d4_common.ampv"""
    p = W_ @ A['pos']; a = W_ @ A['ang']; m = W_ @ A['mom']; N = m[:, 0]; lo = W_ @ A['lo']
    o = dict(hpos_std=np.sqrt(p[:, 1] / p[:, 0]), vpos_std=np.sqrt(p[:, 2] / p[:, 0]), pitch_std=np.sqrt(a[:, 1] / a[:, 0]), yaw_std=np.sqrt(a[:, 2] / a[:, 0]),
             roll_std=np.sqrt(a[:, 3] / a[:, 0]), hvel_sd=np.sqrt(np.maximum(m[:, 2] / N - (m[:, 1] / N) ** 2, 0)),
             vvel_sd=np.sqrt(np.maximum(m[:, 4] / N - (m[:, 3] / N) ** 2, 0)), vh_lo=lo[:, 1] / lo[:, 0], vv_lo=lo[:, 2] / lo[:, 0])
    if 'pos3' in A:
        q = W_ @ A['pos3']
        for j, ax in enumerate('xyz'): o[f'tr{ax}_std'] = np.sqrt(q[:, 1 + j] / q[:, 0])
    return o


def wboot(rr, gg, uidx, W):
    """== d4_common.wboot"""
    ok = (rr > 0) & (gg > 0); rr, gg, uidx = rr[ok], gg[ok], uidx[ok]; ratio = gg / rr; x = np.log(rr); y = np.log(gg)
    Ww = W[:, uidx]; sw = Ww.sum(1); xm = (Ww @ x) / sw; ym = (Ww @ y) / sw
    sxy = (Ww * (x[None] - xm[:, None]) * (y[None] - ym[:, None])).sum(1); sxx = (Ww * (x[None] - xm[:, None]) ** 2).sum(1); slope = sxy / sxx
    s13 = (Ww @ (ratio > 1.3).astype(float)) / sw; s15 = (Ww @ (ratio > 1.5).astype(float)) / sw
    o = np.argsort(ratio, kind='stable'); cs = np.cumsum(Ww[:, o], 1); med = ratio[o][np.argmax(cs >= 0.5 * cs[:, -1:], 1)]
    slope[0] = float(np.polyfit(x, y, 1)[0]); s13[0] = float((ratio > 1.3).mean()); s15[0] = float((ratio > 1.5).mean()); med[0] = float(np.median(ratio))
    return dict(slope=slope, share_gt_1p3=s13, share_gt_1p5=s15, median=med, spearman=float(spearmanr(rr, gg)[0]), n=int(ok.sum()))


def wrows(Rc, G, U, units, W):
    """== d4_eval.wrows"""
    ui = {u: i for i, u in enumerate(U)}; out = {}
    for sp in ('pose', 'camera'):
        for w in WINS:
            Rw = Rc[sp]['win'][w]; Gw = G[sp]['win'][w]; span = Rc[sp]['wspan'][w]; assert Gw.shape == Rw.shape and np.array_equal(G[sp]['wspan'][w], span)
            uidx = np.asarray([ui[units[i]] for i in span], np.int64)
            for qi, q in enumerate(WQ): out[(sp, w, q)] = wboot(Rw[:, qi], Gw[:, qi], uidx, W)
    return out


def sway_values(Rc, G, JAr, JAg, si_rows_, U, units, W):
    """== d4_eval value block (AMP / W3 / SH / RHO / activity / JI / SI / amplitude / items) + raw row arrays for pairing"""
    JT = libs()['JT']; S = summ
    wr = wrows(Rc, G, U, units, W); ar = {sp: {q: x for q, x in (lambda vg, vr: {q: vg[q] / vr[q] for q in vg if q in vr})(ampv(G[sp]['amp'], W), ampv(Rc[sp]['amp'], W)).items()} for sp in ('pose', 'camera')}
    vr = {sp: JT.item_values(JAr[sp], W) for sp in ('pose', 'camera')}; ev = {sp: JT.evaluate(JAr[sp], JAg[sp], W, vr=vr[sp]) for sp in ('pose', 'camera')}
    rho_g = rho_rows(G['pose']['amp']['rho'], W); rho_r = rho_rows(Rc['pose']['amp']['rho'], W); si, si_alt = si_rows_
    v = dict(AMP=S(ar['camera']['hpos_std']), W3=S(wr[('camera', 625, 'hpos_std')]['median']), SH=S(wr[('camera', 625, 'hpos_std')]['share_gt_1p3']),
             SH15=S(wr[('camera', 625, 'hpos_std')]['share_gt_1p5']), cam_slope_25=S(wr[('camera', 625, 'hpos_std')]['slope']),
             W3_5=S(wr[('camera', 125, 'hpos_std')]['median']), SH_5=S(wr[('camera', 125, 'hpos_std')]['share_gt_1p3']),
             RHO=S(rho_g), RHO_real=S(rho_r), RHO_minus_real=S(rho_g - rho_r),
             yaw_share13=S(wr[('pose', 625, 'yaw_std')]['share_gt_1p3']), yaw_share15=S(wr[('pose', 625, 'yaw_std')]['share_gt_1p5']),
             yaw_median_25=S(wr[('pose', 625, 'yaw_std')]['median']), W1_25=S(wr[('pose', 625, 'yaw_std')]['slope']), W1_5=S(wr[('pose', 125, 'yaw_std')]['slope']),
             spearman_25=wr[('pose', 625, 'yaw_std')]['spearman'], spearman_5=wr[('pose', 125, 'yaw_std')]['spearman'],
             pose_hpos_median_25=S(wr[('pose', 625, 'hpos_std')]['median']), cam_hvel_median_25=S(wr[('camera', 625, 'hvel_std')]['median']),
             JI_pose=S(ev['pose']['JI']), JI_camera=S(ev['camera']['JI']), SI=ST_().summ(si), SI_alt=ST_().summ(si_alt),
             amp_pose={q: S(x) for q, x in ar['pose'].items()}, amp_camera={q: S(x) for q, x in ar['camera'].items()},
             items_pose={i: S(ev['pose']['ratio'][i]) for i in JT.ITEMS}, items_camera={i: S(ev['camera']['ratio'][i]) for i in JT.ITEMS})
    rows = {'K9.2|AMP': ar['camera']['hpos_std'], 'K9.2|W3': wr[('camera', 625, 'hpos_std')]['median'], 'K9.2|SH': wr[('camera', 625, 'hpos_std')]['share_gt_1p3'],
            'K9.1|RHO': rho_g, 'K9.1|RHO_minus_real': rho_g - rho_r, 'K9.1|abs_RHO_minus_real': np.abs(rho_g - rho_r),
            'K4.2|yaw_share15': wr[('pose', 625, 'yaw_std')]['share_gt_1p5'], 'K4.2|yaw_share13': wr[('pose', 625, 'yaw_std')]['share_gt_1p3'],
            'K4.2|W1_25': wr[('pose', 625, 'yaw_std')]['slope'], 'HJI|JI_pose': ev['pose']['JI'], 'HJI|JI_camera': ev['camera']['JI'], 'HR5|SI': si, 'HR5|SI_alt': si_alt}
    for sp in ('pose', 'camera'):
        for ax in 'xyz': rows[f'K9.4|{sp}|tr{ax}_std_ratio'] = ar[sp][f'tr{ax}_std']
    for i in JT.ITEMS: rows[f'HJI|pose|{i}'] = ev['pose']['ratio'][i]
    return v, rows


# =====================================================================================================================================================
# real reference + generated-file realisation
# =====================================================================================================================================================
class Real7:
    """== d4_common.Real7 (sg/p3d/diag/out/real7.npz)"""
    def __init__(self):
        p, m = F['real7']; pass; z = np.load(p)
        self.pose6 = z['pose6']; self.L1ref = z['L1ref']; self.starts = z['starts']; self.durs = z['durs']; self.seg_n = z['seg_n']; self.T = z['T']; self.ids = z['ids']
        self.units = [str(u) for u in z['units']]; self.vid = z['vid']; self.off = np.r_[0, np.cumsum(self.T)]; self.so = np.r_[0, np.cumsum(self.seg_n)]
        self.U = sorted(set(self.units)); self.nsp = len(self.T)

    def span(self, i):
        a, b = self.off[i], self.off[i + 1]; s0, s1 = self.so[i], self.so[i + 1]
        return self.pose6[a:b], self.L1ref[a:b, :6], self.starts[s0:s1], self.durs[s0:s1]


def real_block(ref):
    """REAL split-7 statistics: jitter (pose, camera), Coll (pose, camera + rho), KinAcc, segment table, stiff (from the saved unitstats_REAL)"""
    L = libs(); C, JT, ST = L['C'], L['JT'], L['ST']; R7 = Real7(); ids, T, vid = C.split_info(7); assert np.array_equal(R7.ids, ids)
    jref = JT.Ref.load(F['jref'][0]); co = JT.conv_const(); U = R7.U; clips = clips_list(ids)
    acc = {sp: JT.Acc(U) for sp in ('pose', 'camera')}; colR = Coll(U, clips, ('pose', 'camera')); ka = KinAcc(U, ref)
    seg = {k: [] for k in ('i', 's', 'd', 'YD', 'ns', 'pk', 'logpeak', 'logns1')}
    for i in range(R7.nsp):
        P, L1, st, du = R7.span(i); u = R7.units[i]
        o = JT.stream_j(P[:, :3], P[:, 3:], st, du, jref.h_th['pose'], want_seg=True); acc['pose'].add(u, o)
        rc, tc = JT.to_camera(P[:, :3], P[:, 3:], L1, st, co); acc['camera'].add(u, JT.stream_j(rc, tc, st, du, jref.h_th['camera']))
        colR.add('pose', i, u, P[:, :3], P[:, 3:]); colR.add('camera', i, u, rc, tc)
        _, ydk = ST.knots_ydk(np.asarray(P[:, :3], np.float64), np.asarray(L1, np.float64), st); colR.add_amp('pose', u, 'rho', rho_mom(np.asarray(P[:, 3], np.float64), ydk))
        ka.add(u, P[:, :3], P[:, 3:], L1, i, 0, apex=C.head_apex(np.asarray(P[:, :3], np.float64)))
        sg = o['seg']
        for k in ('YD', 'ns', 'pk', 'logpeak', 'logns1'): seg[k].append(sg[k])
        seg['i'].append(np.full(len(st), i)); seg['s'].append(np.asarray(st, np.int64)); seg['d'].append(np.asarray(du, np.int64))
    seg = {k: np.concatenate(v) for k, v in seg.items()}
    return dict(R7=R7, acc=acc, coll=colR, kin=ka.finish(), seg=seg, U=U)


def realise(path, dec, ref, want=('jit', 'coll', 'kin', 'stiff', 'seg', 'div'), cmp=True):
    """re-realise one saved p4-format generation (== d4_jit main loop, with the translation mode read from the generation json); accumulate statistics"""
    L = libs(); C, JT, B3, C3, FX3, FL, P3, T2, ST = L['C'], L['JT'], L['B3'], L['C3'], L['FX3'], L['FL'], L['P3'], L['T2'], L['ST']
    t0 = time.time(); f = Path(path); js = json.load(open(f.with_suffix('.json'))); pass
    z = dict(np.load(f))
    kinds = [str(x) for x in np.asarray(z['dec_kind'])]; ws = np.asarray(z['ws'], float); labs = [f'{k}{w:g}' for k, w in zip(kinds, ws)]; wi = labs.index(dec)
    calj = js['calibration'][dec]; calp = calj['src']; pass; cj = json.load(open(calp))
    assert cj['alpha_d'] == float(z['alpha_d_dec'][wi]) and cj['s_ax'] == z['s_ax_dec'][wi].tolist()
    cal = B3.Cal(cj['alpha_d'], cj['s_ax'], src=calp, md5=fmd5(calp)); kb = int(z['k_blend'])
    mode = js.get('trmode', 'sampled'); g = float(js.get('g_eps', 0.0)); fit = None
    if mode == 't2c':
        tf = js['t2c_fit']; pass; fit = T2.Fit.load(tf['src'], scale=tf['scale'])
    D = C.data(); meta = D.meta; R7 = Real7(); ids, T, vid = C.split_info(int(js['split'])); nsp = len(ids); assert int(js['split']) == 7 and np.array_equal(z['ids'], ids)
    RL = FL.Realiser(7); ex = FX3.ExLib.load(F['exlib'][0]); assert np.array_equal(RL.LF, ex.LF); stref = ST.Ref.load(F['ref_fit'][0]); beta = stref.beta
    jref = JT.Ref.load(F['jref'][0]); co = JT.conv_const(); PS = P3.PS(); cond = str(z['cond']); frs = [C.frames(j, es=False) for j in ids]
    if cond == 'mis': frs, _, _ = C.mismatch(ids, frs)                                    # == p4_gen: mis slow base = donor L1 + own off (CLAR1)
    BASE = [B3.slow_base(f_) for f_ in frs]; del frs
    U = R7.U; units = R7.units; clips = clips_list(ids)
    acc = {sp: JT.Acc(U) for sp in ('pose', 'camera')}; stA = ST.Acc(U); col = Coll(U, clips, ('pose', 'camera')); ka = KinAcc(U, ref)
    Nt = len(z['tok_t']); seg = {k: np.full(Nt, np.nan) for k in ('YD', 'pk', 'logpeak', 'logns1')}; seg['ns'] = np.zeros(Nt, np.int64); seg['keep'] = np.zeros(Nt, bool)
    M_, SL = token_slices(z, nsp); ixs = z['ix'][wi].astype(np.int64); res = []; blend_ok = True; inv = True; t2ok = True; n_streams = 0
    for k in range(M_):
        rots, st_l, dd_l = [], [], []; streams = []
        for i in range(nsp):
            m = SL[k][i]; t = z['tok_t'][m]; du = z['tok_dur'][m]; P0 = z['tok_pose'][m]; Fi = z['tok_fine'][m]; rows = ixs[m]; n = int(T[i])
            t64 = t.astype(np.int64); du64 = du.astype(np.int64); assert int(t64[0]) == 0
            cof = RL.LF[rows, 6:22].astype(np.float32)
            r0 = B3.realise_cal(t, du, P0, Fi, cof, meta, n, cal, BASE[i], c=1.0); r = C3.hermite_blend(r0, t64, kb)
            if cmp: blend_ok &= bool(C3.check_blend(r0, r, t64, kb)['PASS'])
            rots.append(r); st_l.append(t64); dd_l.append(du64)
            if mode == 'sampled': tr_sq = C.tr_from(t, du, P0, Fi, n)
            else:
                r_pre = np.array(r, copy=True); xi_ = T2.xi(k, i, len(t)) if g != 0.0 else None
                P0n, Fin, _ = T2.t2c_inputs(t, du, P0, Fi, r, n, fit, g, xi_); tr_sq = C.tr_from(t, du, P0n, Fin, n)
                t2ok &= T2.knots_ok(tr_sq, t, P0n, n) and bool(np.array_equal(r_pre, r))
            tr = FX3.t1_translation(tr_sq, r, t, du, rows, ex, beta); inv &= FX3.starts_equal(tr, tr_sq, t, n)
            streams.append((i, m, r, tr, t64, du64)); n_streams += 1
        a = C.analyse_draw(rots, st_l, dd_l, RL.ROWS, RL.h)
        if cmp: X8 = PS.stats_sem(rots, RL.ROWS, RL.h); assert np.array_equal(X8[:, :4], a['X']); a['X8x'] = X8[:, 4:]
        res.append(a)
        for (i, m, r, tr, t64, du64) in streams:
            u = units[i]; L1 = R7.L1ref[R7.off[i]:R7.off[i + 1], :6]
            if 'jit' in want:
                o = JT.stream_j(r, tr, t64, du64, jref.h_th['pose'], want_seg=('seg' in want)); acc['pose'].add(u, o)
                if 'seg' in want:
                    for kk in ('YD', 'pk', 'logpeak', 'logns1', 'ns', 'keep'): seg[kk][m] = o['seg'][kk]
                rc, tc = JT.to_camera(r, tr, L1, t64, co); acc['camera'].add(u, JT.stream_j(rc, tc, t64, du64, jref.h_th['camera']))
            if 'coll' in want:
                col.add('pose', i, u, r, tr); _, ydk = ST.knots_ydk(np.asarray(r, np.float64), np.asarray(L1, np.float64), t64)
                col.add_amp('pose', u, 'rho', rho_mom(np.asarray(tr, np.float64)[:, 0], ydk))
                if 'jit' not in want: rc, tc = JT.to_camera(r, tr, L1, t64, co)
                col.add('camera', i, u, rc, tc)
            if 'stiff' in want: stA.add(u, ST.stream_stats(r, tr, t64, du64, stref))
            if 'kin' in want: ka.add(u, r, tr, L1, i, k, apex=a['apex'][i], keep_rot=('div' in want))
        if k % 5 == 4: log(f.name, 'draw', k, round(time.time() - t0, 1), 's')
    out = dict(file=str(f), md5=js['out_md5'], cond=cond, dec=dec, wi=wi, trmode=mode, g_eps=g, t2c_fit=(fit.tag() if fit else None), cal=dict(src=calp, md5=fmd5(calp), alpha_d=cal.alpha_d, s_ax=cal.s_ax),
               k_blend=kb, n_streams=n_streams, draws=M_, z=z, js=js, U=U, units=units)
    if cmp:
        c_ = FL.Realiser.compare(res, z, wi); c_['X8x_equal'] = bool(np.array_equal(np.stack([a_['X8x'] for a_ in res]), z['X8x'][wi]))
        c_['check_blend_all'] = bool(blend_ok); c_['t1_starts_invariant'] = bool(inv); c_['t2c_ok'] = bool(t2ok)
        tu = (js.get('t1') or {}).get(dec)
        if tu and 'stiff' in want:
            us = f.parent / tu['unitstats']; pass; c_['units_T1'] = unit_compare(dict(np.load(us)), 'T1_', stA.arrays(), U)
        else: c_['units_T1'] = dict(all_equal=None, note='no unitstats in the generation json or stiff not collected')
        c_['PASS'] = bool(c_['PASS'] and c_['X8x_equal'] and blend_ok and inv and t2ok and c_['units_T1'].get('all_equal') is not False)
        out['G_POSE'] = {kk: vv for kk, vv in c_.items()}
    out.update(acc=acc, stiff=stA.arrays() if 'stiff' in want else None, coll=col, kin=ka.finish() if 'kin' in want else None, seg=seg, secs=round(time.time() - t0, 1))
    return out


def token_slices(z, nsp):
    """== d4_common.token_slices"""
    M_ = int(len(z['seeds']) * int(z['nd'])); kk = z['tok_k'].astype(np.int64); spn = z['tok_span'].astype(np.int64)
    key = kk * nsp + spn; order = np.argsort(key, kind='stable'); bounds = np.searchsorted(key[order], np.arange(M_ * nsp + 1))
    return M_, [[order[bounds[k * nsp + i]:bounds[k * nsp + i + 1]] for i in range(nsp)] for k in range(M_)]


def unit_compare(Zs, prefix, A, U):
    """== d4_jit.unit_compare"""
    ST = ST_(); bad = []
    for key in ST.ADD_KEYS:
        if prefix + key in Zs and not np.array_equal(Zs[prefix + key], A[key]): bad.append(key)
    su = Zs[prefix + 'seg_u']
    for ui in range(len(U)):
        for key in ('seg_dlj', 'seg_ppos', 'seg_skew3'):
            if not np.array_equal(Zs[prefix + key][su == ui], A[key][A['seg_u'] == ui]): bad.append(f'{key}[{U[ui]}]')
    return dict(all_equal=not bad, unequal=bad[:20], n_unequal=len(bad))


# =====================================================================================================================================================
# score block (reused p4_score / p3_score) + ES three columns
# =====================================================================================================================================================
SEL_FIELDS = ('guards_original_all_pass', 'n_tokens_illegal', 'guards_original', 'ES', 'ES_minus_sem_full', 'rho_NEG', 'dgen_NEG', 'gate1', 'gate2_direction',
              'gate3_neutralise', 'neutralise_drop_NEG', 'R_sem', 'neutralise_share', 'dES_audio', 'seam_p95')


def parse_stem(true_path):
    p = Path(true_path); s = p.stem; assert '_true_cfg' in s, s; arm, rest = s.split('_true_'); return p.parent, f'{arm}_{rest}'


def score_block(true_path, tag, sem_full=None, rho_mis=True):
    """p4_score.main (byte copy) on the family of `true_path` (mis / semneu found by name); outputs in work/score/s7; + ES three columns"""
    L = libs(); P4S, PSC, SC, RU = L['P4S'], L['PSC'], L['SC'], L['RU']
    gdir, item = parse_stem(true_path); sem_full = sem_full or f"{F['SEM_full'][0]}@own2"
    A = argparse.Namespace(split=7, items=[item], gen_dir=str(gdir), confirmed=str(F['confirmed'][0]), sem_full=sem_full, tag=tag, rho_mis=rho_mis)
    out3, out4 = P4S.main(A)
    rows = np.load(WORK / 'score/s7' / f'rows_{tag}.npz'); R = SC.Real(7); res = dict(score3=f'score_{tag}.json', score4=f'score4_{tag}.json', configs={})
    for key, c in out3['configs'].items():
        lab = key.split('|')[1]; g = {cd: PSC.GenFile(R, gdir / fn) for cd, fn in c['files'].items()}; e3 = {}
        for cd, gf in g.items():
            X64 = gf.per_w[gf.wi(lab)]['X64']; t1, Db = RU.es_terms(RU.feat(X64) / R.SDz, R.zr); e3[cd] = (t1 - 0.5 * Db, t1, 0.5 * Db)
        es_eq = bool(np.array_equal(e3['true'][0], rows[f'ES|{key}']))
        d_eq = bool(np.array_equal(e3['mis'][0] - e3['true'][0], rows[f'dES|{key}'])) if 'mis' in e3 and f'dES|{key}' in rows.files else None
        three = {cd: dict(ES=summ(R.BT.row_mean(v[0])), acc=summ(R.BT.row_mean(v[1])), disp=summ(R.BT.row_mean(v[2]))) for cd, v in e3.items()}
        if 'mis' in e3:
            three['dES_audio'] = dict(ES=summ(R.BT.row_mean(e3['mis'][0] - e3['true'][0])), acc=summ(R.BT.row_mean(e3['mis'][1] - e3['true'][1])),
                                      disp=summ(R.BT.row_mean(e3['mis'][2] - e3['true'][2])))
        res['configs'][key] = dict(selection_fields=out4['configs'][key]['selection_fields'], stiff=out4['configs'][key]['stiff'], sem4=out4['configs'][key].get('sem4'),
                                   rho_mis=out4['configs'][key].get('rho_mis'), ES_three=three, ES_rows_equal_scorer=es_eq, dES_rows_equal_scorer=d_eq,
                                   ES=c['ES'], ES_mis=c.get('ES_mis'), dES_audio=c.get('dES_audio'), ES_semneu=c.get('ES_semneu'), H1type_dES_minus_ARE=c.get('H1type_dES_minus_ARE'),
                                   H2type_ES_minus_ARE=c['H2type_ES_minus_ARE'], speech_lock_vad_80ms=c['speech_lock_vad_80ms'], semantic=c.get('semantic'),
                                   guards_original=c['guards_original'], mon=c['mon'], seg_peak_p90=c['seg_peak_p90'])
    res['W1_equal_stiff_boot'] = bool(np.array_equal(R.BT.W1, boot_matrix(R.NV)))
    return res


# =====================================================================================================================================================
# floors, readings, K_held
# =====================================================================================================================================================
HELD = ('K1.2', 'K1.3', 'K5.2', 'K6.1', 'K6.2', 'K6.3')                                   # T1 4.4 held-out group (K6.3 pending instrument)
TRAIN = ('K1.1', 'K1.4', 'K3.1', 'K4.1', 'K5.1', 'K9.1')                                   # T1 4.4 train-used group
MEMBER = {                                                                                # registry: reading used as the group member (distance >= 0)
    'K1.1': ('mean', [f'rv_{a}|QP' for a in ROT]), 'K1.4': ('mean', ['K1.4|abs_share_diff']), 'K3.1': ('mean', ['K3.1|mean_abs_logratio']),
    'K4.1': ('mean', ['K4.1|625|mean_abs_log_spread']), 'K5.1': ('mean', ['K5.1|YD|abs_acf1_diff', 'K5.1|lp|abs_acf1_diff']), 'K9.1': ('mean', ['K9.1|abs_RHO_minus_real']),
    'K1.2': ('mean', [f'ra_{a}|QP' for a in ROT]), 'K1.3': ('mean', [f'tv_{a}|KS' for a in TRX]), 'K5.2': ('mean', ['K5.2|interval_KS']),
    'K6.1': ('mean', ['K6.1|KID']), 'K6.2': ('mean', ['K6.2|FGDkin']), 'K6.3': ('pending', [])}


def all_readings(RB, GB, W, lib=None, kidS=None, Am=None, si_rows_=None):
    """every implemented K / sway reading as row arrays (gen GB vs real RB)"""
    o = {}
    o.update(read_K1(RB['kin'], GB['kin'], W)); o.update(read_K1_speed(RB['jit']['pose'], GB['jit']['pose'], W)); o.update(read_K1_4(RB['kin'], GB['kin'], W))
    o.update(read_K3_1(RB['kin'], GB['kin'], W)); o.update(read_K4_1(RB['kin'], GB['kin'], W)); o.update(read_K4_3(RB['kin'], GB['kin'], W, Am=Am))
    o.update(read_K5_1(RB['seg'], GB['seg'], RB['span_unit'], W)); o.update(read_K5_2(RB['kin'], GB['kin'], W)); o.update(read_K6(RB['kin'], GB['kin'], W, kidS=kidS))
    o.update(read_K7(RB['kin'], GB['kin'], W, lib=lib))
    o.update(read_K2_1(RB['seg'], GB['seg'], RB['seg_unit'], GB['seg_unit'], W, dlj=(RB.get('dlj'), GB.get('dlj')) if GB.get('dlj') else None))
    if 'coll' in GB and GB['coll'] is not None:
        v, rows = sway_values(RB['coll'], GB['coll'], RB['jit'], GB['jit'], si_rows_, RB['U'], RB['units'], W); o.update(rows); o['_sway_values'] = v
    # HR2b quantile-profile guard pieces (speed norm): p50 / p90 |log ratio|
    o['HR2b|p50_abs_log'] = np.abs(np.log(o['speed|q50_ratio'])); o['HR2b|p90_abs_log'] = np.abs(np.log(o['speed|q90_ratio']))
    return o


def half_split_floor(RB, W_unused=None, keys=None, lib=None):
    """K0.1: 20 random 14/14 halves of the REAL units (default_rng(20261010)); reading(half A as 'real', half B as 'gen'); median per reading"""
    nU = len(RB['U']); rng = np.random.default_rng(FLOOR_SEED); vals = {}
    for _ in range(FLOOR_REP):
        p = rng.permutation(nU); wa = np.zeros(nU); wa[p[:nU // 2]] = 1.0; wb = 1.0 - wa
        o = floor_pair(RB, wa, wb)
        for k, v in o.items(): vals.setdefault(k, []).append(float(v))
    return {k: dict(median=float(np.median(v)), values=v) for k, v in vals.items()}


def floor_pair(RB, wa, wb):
    """one half-split: every distance reading with REAL half A as reference and REAL half B as 'generated' (unit weights wa / wb)"""
    A = RB['kin']; o = {}
    Wa, Wb = wa[None], wb[None]
    for ci, c in enumerate(HCH):
        hr = Wa @ A['hist'][ci].astype(np.float64); hg = Wb @ A['hist'][ci].astype(np.float64); _, ks = ks_w1(hr, hg, SD_BIN)
        fr, fg = fold_abs(hr), fold_abs(hg); qr = np.maximum(quant_lower_edge(fr, QS, SD_BIN), SD_BIN / 2); qg = np.maximum(quant_lower_edge(fg, QS, SD_BIN), SD_BIN / 2)
        o[f'{c}|KS'] = ks[0]; o[f'{c}|QP'] = np.abs(np.log(qg / qr)).mean(1)[0]
        mr = Wa @ A['mom'][ci]; mg = Wb @ A['mom'][ci]
        sdr = np.sqrt(mr[:, 2] / mr[:, 0] - (mr[:, 1] / mr[:, 0]) ** 2); sdg = np.sqrt(mg[:, 2] / mg[:, 0] - (mg[:, 1] / mg[:, 0]) ** 2); o[f'{c}|abs_logsd'] = abs(np.log(sdg / sdr))[0]
    K = RB['jit']['pose']['kin'].astype(np.float64); hr = Wa @ K; hg = Wb @ K; w1, ks = ks_w1(hr, hg, KIN_BIN)
    qr = quant_lower_edge(hr, QS, KIN_BIN); qg = quant_lower_edge(hg, QS, KIN_BIN); lr = np.log(qg / qr)
    o['speed|KS'] = ks[0]; o['speed|W1'] = w1[0]; o['speed|QP'] = np.abs(lr).mean(1)[0]; o['HR2b|p50_abs_log'] = abs(lr[0, QS.index(50)]); o['HR2b|p90_abs_log'] = abs(lr[0, QS.index(90)])
    qr7 = quant_lower_edge(hr, QS_T1, KIN_BIN); qg7 = quant_lower_edge(hg, QS_T1, KIN_BIN); o['speed|T1_logratio_abs_mean'] = float(np.mean(np.abs(np.log(qr7 / qg7))))
    sr = Wa @ A['still']; sg = Wb @ A['still']; o['K1.4|abs_share_diff'] = abs(sg[0, 1] / sg[0, 0] - sr[0, 1] / sr[0, 0])
    o['K1.4|abs_micro_logratio'] = abs(np.log(np.sqrt(sg[0, 2] / sg[0, 1]) / np.sqrt(sr[0, 2] / sr[0, 1])))
    sa = Wa @ A['welch']; sb = Wb @ A['welch']; Pa = (sa[:, 1:] / sa[:, :1]).reshape(1, 3, len(FREQS)); Pb = (sb[:, 1:] / sb[:, :1]).reshape(1, 3, len(FREQS))
    o['K3.1|mean_abs_logratio'] = float(np.mean([abs(np.log(Pb[0, ax, bb].mean() / Pa[0, ax, bb].mean())) for ax in range(3) for bb in BAND3_BINS]))
    for w in WIN_ACT:
        Wn = A[f'win{w}']; ms = []
        for qi, q in enumerate(ACT_Q):
            sp = []
            for wv in (wa, wb):
                SS = 0.0; DF = 0.0; key = Wn[:, 1] * 1000 + Wn[:, 2]
                for kv in np.unique(key):
                    m = key == kv; uu = int(Wn[m, 0][0])
                    if m.sum() >= 2 and wv[uu] > 0: x = Wn[m, 4 + qi]; SS += ((x - x.mean()) ** 2).sum(); DF += m.sum() - 1
                sp.append(np.sqrt(SS / DF))
            o[f'K4.1|{w}|{q}|abs_log_spread'] = abs(np.log(sp[1] / sp[0])); ms.append(o[f'K4.1|{w}|{q}|abs_log_spread'])
            ua = Wn[:, 0].astype(np.int64); ia = wa[ua] > 0; ib = wb[ua] > 0
            o[f'K4.1|{w}|{q}|KS'] = float(wks(Wn[ia, 4 + qi], ua[ia], Wn[ib, 4 + qi], ua[ib], np.ones((1, len(wa))))[0])
        o[f'K4.1|{w}|mean_abs_log_spread'] = float(np.mean(ms))
    # K5.1 (real segments split by unit halves)
    seg = RB['seg']; su = RB['span_unit']; ua = wa[su[seg['i']]] > 0
    sA = {k: v[ua] for k, v in seg.items()}; sB = {k: v[~ua] for k, v in seg.items()}; nU = len(wa); one = np.ones((1, nU))
    Ra = t1_seq_read(t1_seq_stats(t1_stream_tables(sA, True), su, nU), one); Rb = t1_seq_read(t1_seq_stats(t1_stream_tables(sB, True), su, nU), one)
    for k in ('lp', 'YD', 'ns'): o[f'K5.1|{k}|abs_acf1_diff'] = abs(float(Rb[k]['acf1'][0] - Ra[k]['acf1'][0]))
    # K5.2
    _, ks = ks_w1(Wa @ A['apiv'].astype(np.float64), Wb @ A['apiv'].astype(np.float64), 1.0); o['K5.2|interval_KS'] = ks[0]
    fa = Wa @ A['fano']; fb = Wb @ A['fano']; fano = lambda f: (f[:, 2] / f[:, 0] - (f[:, 1] / f[:, 0]) ** 2) / (f[:, 1] / f[:, 0])
    o['K5.2|abs_fano_logratio'] = abs(np.log(fano(fb) / fano(fa)))[0]
    # K6.1 / K6.2
    o['K6.1|FD'] = fd_rows(A['k61_n'] * wa, A['k61_s1'] * wa[:, None], A['k61_s2'] * wa[:, None, None], A['k61_n'] * wb, A['k61_s1'] * wb[:, None], A['k61_s2'] * wb[:, None, None], one)[0]
    kr = RB['_kid']; o['K6.1|KID'] = abs(kid_rows(kr[0] * wa[:, None], kr[1] * wa, kr[2] * wa, kr[0] * wb[:, None], kr[1] * wb, kr[2] * wb, one)[0])   # KID floor = |KID| of the half split
    fg = A['fgd']; o['K6.2|FGDkin'] = fd_rows(fg[:, 0] * wa, fg[:, 1:10] * wa[:, None], fg[:, 10:].reshape(-1, 9, 9) * wa[:, None, None],
                                               fg[:, 0] * wb, fg[:, 1:10] * wb[:, None], fg[:, 10:].reshape(-1, 9, 9) * wb[:, None, None], one)[0]
    # K2.1
    sgu = RB['seg_unit']; ia = wa[sgu] > 0; ib = ~ia; kr_ = np.isfinite(seg['logpeak'])
    for a_ in ('YD', 'logpeak', 'logns1'): o[f'K2.1|{a_}|KS'] = float(wks(seg[a_][ia & kr_], sgu[ia & kr_], seg[a_][ib & kr_], sgu[ib & kr_], one)[0])
    o['K2.1|dur|KS'] = float(wks(seg['d'][ia].astype(float), sgu[ia], seg['d'][ib].astype(float), sgu[ib], one)[0])
    # K9.1 RHO
    M = RB['coll'].amp['pose']['rho'] if hasattr(RB['coll'], 'amp') else RB['coll']['pose']['amp']['rho']
    o['K9.1|abs_RHO_minus_real'] = abs(float(rho_rows(M, Wb)[0] - rho_rows(M, Wa)[0]))
    return o


def x_floor(o, fl):
    """distance readings divided by their half-split floor median (x-floor units) for the readings that have a floor"""
    out = {}
    for k, v in o.items():
        if k.startswith('_'): continue
        fk = k if k in fl else (k.replace('|logsd', '|abs_logsd') if k.replace('|logsd', '|abs_logsd') in fl else None)
        if fk is None: continue
        f = fl[fk]['median']
        out[k] = (np.abs(v) if fk != k else v) / max(f, 1e-12)
    return out


def k_groups(o, fl):
    xf = x_floor(o, fl); res = {}
    for g, names in (('held', HELD), ('train', TRAIN)):
        mem = {}; arrs = []
        for mid in names:
            kind, keys = MEMBER[mid]
            if kind == 'pending' or not keys or any(k not in xf for k in keys): mem[mid] = 'pending'; continue
            x = np.mean([xf[k] for k in keys], 0); mem[mid] = summ(x); arrs.append(x)
        res[g] = dict(members=mem, mean=summ(np.mean(arrs, 0)) if arrs else None, n_members=len(arrs), rows=np.mean(arrs, 0) if arrs else None)
    return res, xf


# =====================================================================================================================================================
# fit-split reference
# =====================================================================================================================================================
def build_ref():
    L = libs(); C, ST = L['C'], L['ST']; t0 = time.time(); D = C.data(); fit_ids = D.ids(list(range(7)))
    assert len(fit_ids) == 697 and all(D.spans[j]['split'] in range(7) for j in fit_ids), 'fit reference must read REAL splits 0-6 only'
    mom = {c: np.zeros(3) for c in HCH}; stref = ST.Ref.load(F['ref_fit'][0]); eul = np.zeros(4)
    for j in fit_ids:
        sp = D.spans[j]; P = np.asarray(D.F['pose'][sp['fs']:sp['fs'] + sp['n'], :6], np.float64)
        rot, tr, lr, lt, v, a, jj, vt = stream_core(P[:, :3], P[:, 3:])
        for c, x in zip(HCH, [v[:, 0], v[:, 1], v[:, 2], a[:, 0], a[:, 1], a[:, 2], jj[:, 0], jj[:, 1], jj[:, 2], vt[:, 0], vt[:, 1], vt[:, 2]]): mom[c] += np.r_[len(x), x.sum(), (x * x).sum()]
        eul += np.r_[len(rot), rot.sum(0)]
    sd = {c: float(np.sqrt(m[2] / m[0] - (m[1] / m[0]) ** 2)) for c, m in mom.items()}
    sdv = {c: sd[f'rv_{c}'] if c in ROT else sd[f'tv_{c}'] for c in K61_CH}
    feats = []
    for j in fit_ids:
        sp = D.spans[j]; P = np.asarray(D.F['pose'][sp['fs']:sp['fs'] + sp['n'], :6], np.float64); _, _, _, _, v, _, _, vt = stream_core(P[:, :3], P[:, 3:])
        kw = k61_windows(v, vt, sdv)
        if len(kw): feats.append(kw)
    Fm = np.concatenate(feats, 0); mu = Fm.mean(0); sdf = Fm.std(0); sdf = np.where(sdf > 0, sdf, 1.0)
    neutral = euler_to_R((eul[1:] / eul[0])[None])[0]
    d = dict(**{f'sd_{c}': sd[c] for c in HCH}, **{f'sdv_{c}': sdv[c] for c in K61_CH}, P20_rate=float(stref.P20_rate), k61_mu=mu, k61_sd=sdf,
             k61_lib=((Fm - mu) / sdf).astype(np.float32), neutral_R=neutral, neutral_euler=eul[1:] / eul[0], n_spans=len(fit_ids), n_frames=eul[0], fit_splits=np.arange(7))
    p = OUTD / 'er_ref_fit.npz'; np.savez(p, **d)
    info = dict(file=str(p), md5=fmd5(p), n_spans=len(fit_ids), n_frames=int(eul[0]), n_lib_windows=int(len(Fm)), sd={c: sd[c] for c in HCH}, P20_rate=float(stref.P20_rate),
                neutral_euler=(eul[1:] / eul[0]).tolist(), secs=round(time.time() - t0, 1), rule='REAL splits 0-6 (697 spans) only; split 7 / 8 / 9 never read here')
    dump(info, OUTD / 'er_ref_fit.json'); log('build_ref', jdump({k: info[k] for k in ('md5', 'n_spans', 'n_frames', 'n_lib_windows', 'secs')}))
    return info


# =====================================================================================================================================================
# drivers
# =====================================================================================================================================================
def real_reference(ref):
    RBp = OUTD / 'real7_block.npz'
    rb = real_block(ref); R7 = rb['R7']; ui = {u: i for i, u in enumerate(rb['U'])}
    RB = dict(U=rb['U'], units=R7.units, jit={sp: a.arrays() for sp, a in rb['acc'].items()}, kin=rb['kin'], seg=rb['seg'], coll=rb['coll'],
              span_unit=np.asarray([ui[u] for u in R7.units], np.int64))
    RB['seg_unit'] = RB['span_unit'][rb['seg']['i']]
    ST = libs()['ST']; Zr = ST.load_unitstats('REAL'); RB['dlj'] = (Zr['seg_dlj'], Zr['seg_u'], Zr['seg_ppos'])
    RB['_kid'] = kid_sums(rb['kin']['k61'], rb['kin']['k61u'].astype(np.int64), len(rb['U']))
    return RB


def gen_block(rz, RB):
    ST = libs()['ST']; z = rz['z']; ui = {u: i for i, u in enumerate(RB['U'])}; span_unit = RB['span_unit']
    seg = dict(rz['seg']); seg['k'] = z['tok_k']; seg['span'] = z['tok_span']; seg['t'] = z['tok_t']; seg['dur'] = z['tok_dur']
    GB = dict(jit={sp: a.arrays() for sp, a in rz['acc'].items()}, kin=rz['kin'], seg=seg, coll=rz['coll'], seg_unit=span_unit[z['tok_span'].astype(np.int64)])
    if rz['stiff'] is not None: A = rz['stiff']; GB['dlj'] = (A['seg_dlj'], A['seg_u'], A['seg_ppos'])
    return GB


def coll_as_dict(col, nsp, p):
    col.to_npz(p, nsp); return load_coll(p)


def score_main(a):
    t0 = time.time(); gi = check_inputs(); assert gi['PASS'], gi['bad']; L = libs(); ST, JT = L['ST'], L['JT']
    ref = ErRef.load(OUTD / 'er_ref_fit.npz'); tag = a.tag; od = OUTD / tag; od.mkdir(parents=True, exist_ok=True)
    out = dict(kind='evalreg', version='v1', tag=tag, code_md5=fmd5(__file__), inputs=gi, er_ref=dict(file=str(OUTD / 'er_ref_fit.npz'), md5=fmd5(OUTD / 'er_ref_fit.npz')),
               files=dict(true=a.true, mis=a.mis, semneu=a.semneu), dec=a.dec, criterion=crit_info(), time=time.strftime('%Y-%m-%dT%H:%M:%S'))
    if not a.no_score:
        out['score'] = score_block(a.true, tag); log('score block done', round(time.time() - t0, 1))
    RB = real_reference(ref); W = boot_matrix(len(RB['U'])); log('real reference done', round(time.time() - t0, 1))
    rz = realise(a.true, a.dec, ref); log('realised true', rz['secs'], 'G-POSE', rz['G_POSE']['PASS'])
    nsp = len(RB['units'])
    Rc = coll_as_dict(RB['coll'], nsp, od / 'coll_REAL.npz'); Gc = coll_as_dict(rz['coll'], nsp, od / 'coll_gen.npz')
    np.savez_compressed(od / 'ustats_gen.npz', **{f'{sp}__{k}': v for sp, a_ in rz['acc'].items() for k, v in a_.arrays().items()})
    np.savez_compressed(od / 'ustats_REAL.npz', **{f'{sp}__{k}': v for sp, a_ in RB['jit'].items() for k, v in a_.items()})
    np.savez_compressed(od / 'stiff_gen.npz', **rz['stiff']); np.savez_compressed(od / 'kin_gen.npz', **rz['kin']); np.savez_compressed(od / 'kin_REAL.npz', **RB['kin'])
    np.savez_compressed(od / 'seg_gen.npz', **gen_block(rz, RB)['seg']); np.savez_compressed(od / 'seg_REAL.npz', **RB['seg'])
    GB = gen_block(rz, RB); RBd = dict(RB, coll=Rc); GB['coll'] = Gc
    Am = None
    if a.kin_mis and a.mis:
        rm = realise(a.mis, a.dec, ref, want=('kin',), cmp=True); Am = rm['kin']; out['G_POSE_mis'] = rm['G_POSE']; log('realised mis', rm['secs'], rm['G_POSE']['PASS'])
    t = ST.evaluate({k: v for k, v in rz['stiff'].items() if k != 'units'})[0]; si_r = (t['SI'], t['SI_alt'])
    lib = np.load(OUTD / 'er_ref_fit.npz')['k61_lib']
    kidS = dict(r=RB['_kid'], g=kid_sums(rz['kin']['k61'], rz['kin']['k61u'].astype(np.int64), len(RB['U'])))
    o = all_readings(RBd, GB, W, lib=lib, kidS=kidS, Am=Am, si_rows_=si_r); log('readings done', round(time.time() - t0, 1))
    fl = half_split_floor(dict(RBd, coll=RB['coll'])); log('floors done', round(time.time() - t0, 1))
    grp, xf = k_groups(o, fl)
    sway = o.pop('_sway_values', None)
    out['G_POSE'] = rz['G_POSE']; out['realisation'] = {k: rz[k] for k in ('file', 'md5', 'dec', 'trmode', 'g_eps', 't2c_fit', 'cal', 'k_blend', 'n_streams', 'draws', 'secs')}
    out['K2.2'] = k2_2_fidelity(rz['seg'], rz['z']['tok_att_raw'])
    out['K7.4'] = dict(distinct_row_share=float(len(np.unique(rz['z']['ix'][rz['wi']])) / len(rz['z']['ix'][rz['wi']])), max_reuse=int(np.bincount(rz['z']['ix'][rz['wi']]).max()))
    out['readings'] = {k: summ(v) for k, v in o.items()}; out['x_floor'] = {k: summ(v) for k, v in xf.items()}
    out['floors'] = {k: dict(median=v['median']) for k, v in fl.items()}; out['K_groups'] = {g: {k: v for k, v in d.items() if k != 'rows'} for g, d in grp.items()}
    out['sway_values'] = sway; out['status'] = STATUS
    np.savez_compressed(od / 'rows.npz', **{k.replace('|', '__'): v for k, v in o.items()}, **{f'xfloor__{k.replace("|", "__")}': v for k, v in xf.items()},
                        **{f'group__{g}': d['rows'] for g, d in grp.items() if d['rows'] is not None})
    dump(dict(floors=fl), od / 'floors.json')
    out['secs'] = round(time.time() - t0, 1); p = od / f'evalreg_{tag}.json'; dump(out, p); log('wrote', p, out['secs'], 's')
    return out, dict(RB=RB, rz=rz, o=o, fl=fl, W=W, Rc=Rc, Gc=Gc)


def crit_info():
    p = REG / 'EVAL_CRITERION_v1.md'; q = REG / 'EVAL_REGISTRY_v1.tsv'
    return dict(criterion=(fmd5(p) if p.exists() else None), registry=(fmd5(q) if q.exists() else None))


STATUS = {
    'K0.2': 'pending: instrument floor values come from the R1-2 lane (EMICA vs OpenFace pose on split 0-6 frames) through compare API (KinAcc + all_readings)',
    'K0.3': 'pending: bad-arm runs belong to M-VAL (R1-2); transforms badarm_* provided here',
    'K6.3': 'pending instrument (R1-3: C2ST GBT + 1D-CNN trained on fit splits); K_held member left out until the M-VAL addendum',
    'HR3': 'pending instrument (R1-3: FD-ind autoencoder)', 'HS2': 'pending instrument (R1-3: SR judge)', 'HS3': 'pending instrument (R1-3: R-DGG ridge)',
    'K8.1': 'pending port (P0 WP1 cross-correlogram needs prominence features)', 'K3.3': 'not implemented in v1 (descriptive)', 'K7.2': 'not implemented in v1 (secondary)',
    'X*': 'expression / joint rows: EX_CRITERION_0 first (EX0 lane); not computed here', 'R*/M1/XL11': 'render level (QD / QP renders)', 'MD1/XN5': 'MEAD criterion',
}


# =====================================================================================================================================================
# known-bad arm transforms (K0.3 / M-VAL; applied to REAL streams by the M-VAL lane)
# =====================================================================================================================================================
def badarm_amp(pose6, L1ref6, x):
    return np.asarray(L1ref6) + x * (np.asarray(pose6) - np.asarray(L1ref6))


def badarm_lp(pose6, fc=1.0):
    sos = butter(4, fc, fs=FPS, output='sos'); P = np.asarray(pose6, np.float64); return sosfiltfilt(sos, P, axis=0) if len(P) > 30 else P.copy()


def badarm_shift(pose6, frac=0.5):
    P = np.asarray(pose6); return np.roll(P, int(len(P) * frac), axis=0)


def badarm_mirror(pose6, L1ref6):
    P = np.array(pose6, np.float64, copy=True); L = np.asarray(L1ref6, np.float64)
    for c in (1, 2, 3): P[:, c] = L[:, c] - (P[:, c] - L[:, c])
    return P


def badarm_noise(pose6, sd, band=None, seed=0):
    rng = np.random.default_rng(seed); e = rng.standard_normal(np.shape(pose6)) * np.asarray(sd)[None]
    if band is not None: e = sosfiltfilt(butter(4, band, btype='bandpass', fs=FPS, output='sos'), e, axis=0)
    return np.asarray(pose6) + e


def badarm_phase(pose6, seed=0):
    """phase-randomised surrogate per axis (same amplitude spectrum; DC and, for even n, Nyquist phases kept)"""
    P = np.asarray(pose6, np.float64); rng = np.random.default_rng(seed); X = np.fft.rfft(P - P.mean(0), axis=0)
    ph = np.exp(1j * rng.uniform(0, 2 * np.pi, X.shape)); ph[0] = 1
    if len(P) % 2 == 0: ph[-1] = 1
    return np.fft.irfft(X * ph, n=len(P), axis=0) + P.mean(0)


def badarm_segshuffle(pose6, starts, seed=0):
    """segment order shuffled inside the span with end-point continuation: the frame increments of each segment are kept, segments re-ordered"""
    P = np.asarray(pose6, np.float64); n = len(P); d = np.diff(P, axis=0); st = np.asarray(starts, np.int64)
    b = np.unique(np.r_[0, st[(st > 0) & (st < n - 1)], n - 1]); segs = [d[b[i]:b[i + 1]] for i in range(len(b) - 1)]
    o = np.random.default_rng(seed).permutation(len(segs)); return P[0] + np.r_[np.zeros((1, P.shape[1])), np.cumsum(np.concatenate([segs[i] for i in o], 0), 0)]


# =====================================================================================================================================================
# selftest (synthetic only)
# =====================================================================================================================================================
def selftest():
    out = {}; rng = np.random.default_rng(1)
    x = rng.standard_normal(200000); H = shist(x)[None].astype(float); q = quant_lower_edge(fold_abs(H), QS, SD_BIN)[0]; qn = np.percentile(np.abs(x), QS)
    out['quantile_fold'] = dict(hist=q.tolist(), numpy=qn.tolist(), PASS=bool(np.abs(q - qn).max() <= 2 * SD_BIN))
    H2 = shist(1.3 * x)[None].astype(float); q2 = quant_lower_edge(fold_abs(H2), QS, SD_BIN)[0]; out['amp13_ratio'] = dict(r=(q2 / q).tolist(), PASS=bool(np.all(np.abs(q2 / q - 1.3) < 0.03)))
    _, ks = ks_w1(H, H2, SD_BIN); out['ks_amp13'] = dict(ks=float(ks[0]), PASS=bool(0.05 < ks[0] < 0.2))
    a = rng.standard_normal(3000); b = rng.standard_normal(4000) + 0.5; from scipy.stats import ks_2samp
    k1 = wks(a, np.zeros(3000, int), b, np.zeros(4000, int), np.ones((1, 1)))[0]; k2 = ks_2samp(a, b).statistic; out['wks'] = dict(mine=float(k1), scipy=float(k2), PASS=bool(abs(k1 - k2) < 1e-12))
    X = rng.standard_normal((600, 4)); Y = rng.standard_normal((500, 4)) * 1.2 + 0.3; d = 4
    S, Q, n = kid_sums(X, np.zeros(600, int), 1, d=d); S2, Q2, n2 = kid_sums(Y, np.zeros(500, int), 1, d=d); kid = kid_rows(S, Q, n, S2, Q2, n2, np.ones((1, 1)))[0]
    K = lambda A_, B_: (A_ @ B_.T / d + 1) ** 3; kxx = K(X, X); kyy = K(Y, Y); kxy = K(X, Y)
    ref_ = (kxx.sum() - np.trace(kxx)) / (600 * 599) + (kyy.sum() - np.trace(kyy)) / (500 * 499) - 2 * kxy.mean()
    out['kid_closed_form'] = dict(mine=float(kid), direct=float(ref_), PASS=bool(abs(kid - ref_) < 1e-9 * max(1, abs(ref_))))
    mu1, C1 = X.mean(0), np.cov(X.T); mu2, C2 = Y.mean(0), np.cov(Y.T); fd1 = frechet(mu1, C1, mu2, C2)
    fd2 = fd_rows(np.r_[600.0], X.sum(0)[None], (X.T @ X)[None], np.r_[500.0], Y.sum(0)[None], (Y.T @ Y)[None], np.ones((1, 1)))[0]
    out['fd_sums'] = dict(direct=fd1, sums=float(fd2), PASS=bool(abs(fd1 - fd2) < 1e-8))
    eul = np.c_[rng.uniform(-20, 20, 50), rng.uniform(-30, 30, 50), rng.uniform(-15, 15, 50)]; Rm = euler_to_R(eul)
    ortho = float(np.abs(np.einsum('tij,tkj->tik', Rm, Rm) - np.eye(3)[None]).max()); lg = so3_log(Rm); th = np.linalg.norm(lg, axis=1)
    tr = np.trace(Rm, axis1=1, axis2=2); out['so3'] = dict(ortho=ortho, PASS=bool(ortho < 1e-12 and np.allclose(np.cos(th), (tr - 1) / 2, atol=1e-10)))
    t = np.arange(3000) / FPS; sig = np.c_[np.sin(2 * np.pi * 0.5 * t), np.sin(2 * np.pi * 1.5 * t), np.sin(2 * np.pi * 2.5 * t)]
    _, Pv = welch(np.gradient(sig, axis=0) * FPS, fs=FPS, window='hann', nperseg=NPERSEG, noverlap=NOVERLAP, detrend='constant', scaling='density', axis=0)
    band = np.array([[Pv[b, ax].mean() for b in BAND3_BINS] for ax in range(3)]); out['welch_bands'] = dict(argmax=band.argmax(1).tolist(), PASS=bool(band.argmax(1).tolist() == [0, 1, 2]))
    P = np.c_[np.cumsum(rng.standard_normal((1000, 6)) * 0.1, 0)]; L1 = np.zeros((1000, 6)); m = badarm_mirror(P, L1)
    out['badarm_mirror'] = dict(PASS=bool(np.allclose(m[:, 1], -P[:, 1]) and np.allclose(m[:, 0], P[:, 0]) and np.allclose(m[:, 3], -P[:, 3])))
    ph = badarm_phase(P[:, :3], seed=3); out['badarm_phase_power'] = dict(PASS=bool(np.allclose(np.abs(np.fft.rfft(ph - ph.mean(0), axis=0))[1:], np.abs(np.fft.rfft(P[:, :3] - P[:, :3].mean(0), axis=0))[1:], rtol=1e-8, atol=1e-8)))
    sh = badarm_segshuffle(P, np.arange(0, 1000, 37), seed=2); out['badarm_segshuffle'] = dict(PASS=bool(np.allclose(np.sort(np.round(np.diff(sh, axis=0), 12), 0), np.sort(np.round(np.diff(P, axis=0), 12), 0))))
    rv = np.r_[np.full(10, 1.0), np.full(10, -1.0), np.full(10, 1.0)]; out['reversals'] = dict(n=reversals(rv, 0.5), PASS=bool(reversals(rv, 0.5) == 2))
    out['PASS'] = bool(all(v['PASS'] for v in out.values() if isinstance(v, dict)))
    return out


# =====================================================================================================================================================
# gate G-REG (bit-exact vs the existing scorers) and pairing
# =====================================================================================================================================================
G4 = dict(true=J / 'sg/p4/train/gen/s7/P4E3_k3_true_cfg1.5_g3.npz', mis=J / 'sg/p4/train/gen/s7/P4E3_k3_mis_cfg1.5_g3.npz', semneu=J / 'sg/p4/train/gen/s7/P4E3_k3_semneu_cfg1.5_g3.npz',
          score7=J / 'sg/p4/train/score7.json', key7='P4E3_k3_cfg1.5_g3|own0', ustats=DG / 'out/ustats_G4.npz', ustats_REAL=DG / 'out/ustats_REAL.npz',
          coll=J / 'sg/p4c/fix/out/coll_C4t100.npz', coll_REAL=J / 'sg/p4c/fix/out/coll_REAL.npz', seg=DG / 'out/seg_G4.npz', seg_REAL=DG / 'out/seg_REAL.npz',
          eval4d=J / 'sg/p4d/fix/out/eval4d.json', label4d='D4t100s', t1=J / 'plan_1010/t1/out/t1_inspect.json', t1_transfer=J / 'plan_1010/t1/out/t1_transfer.json')
G4S = dict(true=J / 'sg/p4d/fix/gen/s7/D4t085g0_k3_true_cfg1.5_g3.npz', mis=J / 'sg/p4d/fix/gen/s7/D4t085g0_k3_mis_cfg1.5_g3.npz', semneu=J / 'sg/p4d/fix/gen/s7/D4t085g0_k3_semneu_cfg1.5_g3.npz',
           score4=J / 'sg/p4d/fix/score/s7/score4_d4.json', key4='D4t085g0_k3_cfg1.5_g3|own0', ustats=J / 'sg/p4d/fix/out/ustats_D4t085g0.npz',
           coll=J / 'sg/p4d/fix/out/coll_D4t085g0.npz', stiff=J / 'sg/p4d/fix/out/stiff_D4t085g0.npz', eval4d=J / 'sg/p4d/fix/out/eval4d.json', label4d='D4t085g0')
VAL_KEYS = ('AMP', 'W3', 'SH', 'SH15', 'cam_slope_25', 'W3_5', 'SH_5', 'RHO', 'RHO_real', 'RHO_minus_real', 'yaw_share13', 'yaw_share15', 'yaw_median_25', 'W1_25', 'W1_5',
            'spearman_25', 'spearman_5', 'pose_hpos_median_25', 'cam_hvel_median_25', 'JI_pose', 'JI_camera', 'SI', 'SI_alt', 'amp_pose', 'amp_camera', 'items_pose', 'items_camera')


def aeq(a, b):
    a = np.asarray(a); b = np.asarray(b); return bool(np.array_equal(a, b, equal_nan=(a.dtype.kind == 'f' and b.dtype.kind == 'f')))


def same_keys(mine, theirs, spaces=('pose', 'camera')):
    a = np.load(mine); b = np.load(theirs); ks = [k for k in b.files if k.split('__')[0] in spaces]
    return dict(n_keys=len(ks), missing=[k for k in ks if k not in a.files], unequal=[k for k in ks if k in a.files and not aeq(a[k], b[k])])


def gate_one(name, spec, out, ctx):
    g = {}; od = OUTD / out['tag']; sc = out['score']['configs']
    key = list(sc.keys()); assert len(key) == 1; c = sc[key[0]]
    if 'score7' in spec:
        ref = json.load(open(spec['score7']))['configs'][spec['key7']]; rsf = ref['selection_fields']
    else:
        ref = json.load(open(spec['score4']))['configs'][spec['key4']]; rsf = ref['selection_fields']
    neq = [k for k in SEL_FIELDS if jdump(c['selection_fields'][k]) != jdump(rsf[k])]
    extra = {}
    if 'score7' in spec:
        for k in ('ES', 'ES_mis', 'dES_audio', 'ES_semneu', 'H1type_dES_minus_ARE', 'H2type_ES_minus_ARE', 'speech_lock_vad_80ms', 'seg_peak_p90'):
            extra[k] = bool(jdump(c[k]) == jdump(ref[k]))
        extra['sem4'] = bool(jdump(c['sem4']) == jdump(ref['sem4'])); extra['rho_mis'] = bool(jdump(c['rho_mis']) == jdump(ref['rho_mis']))
        extra['stiff_T1'] = bool(jdump(c['stiff']['T1']) == jdump(ref['stiff']['T1']))
    else:
        extra['stiff_T1'] = bool(jdump(c['stiff']['T1']) == jdump(ref['stiff']['T1'])); extra['sem4'] = bool(jdump(c['sem4']) == jdump(ref['sem4']))
    g['G-REG-SCORE'] = dict(unequal_selection_fields=neq, extra=extra, ES_rows_equal=c['ES_rows_equal_scorer'], dES_rows_equal=c['dES_rows_equal_scorer'],
                            PASS=bool(not neq and all(extra.values()) and c['ES_rows_equal_scorer'] and c['dES_rows_equal_scorer'] is not False))
    g['G-REG-ES3'] = dict(ES_equals_acc_minus_disp=c['ES_rows_equal_scorer'], ES_est=c['ES_three']['true']['ES']['est'], ES_scorer=c['selection_fields']['ES']['est'],
                          PASS=bool(c['ES_rows_equal_scorer'] and c['ES_three']['true']['ES']['est'] == c['selection_fields']['ES']['est']))
    g['G-POSE'] = dict(PASS=bool(out['G_POSE']['PASS']), detail={k: v for k, v in out['G_POSE'].items() if k in ('X64_equal', 'X8x_equal', 'check_blend_all', 't1_starts_invariant', 't2c_ok', 'units_T1', 'PASS')})
    us = same_keys(od / 'ustats_gen.npz', spec['ustats']); g['G-REG-JI'] = dict(**us, PASS=bool(not us['missing'] and not us['unequal']))
    cs = same_keys(od / 'coll_gen.npz', spec['coll']); g['G-REG-COLL'] = dict(**cs, PASS=bool(not cs['missing'] and not cs['unequal']))
    if 'stiff' in spec:
        a_ = np.load(od / 'stiff_gen.npz'); b_ = np.load(spec['stiff']); bad = [k for k in b_.files if k not in a_.files or not np.array_equal(a_[k], b_[k])]
        g['G-REG-STIFF'] = dict(unequal=bad, n_keys=len(b_.files), PASS=not bad)
    ev = json.load(open(spec['eval4d']))['Cd'][spec['label4d']]['values']; sv = out['sway_values']
    bad = [k for k in VAL_KEYS if jdump(sv[k]) != jdump(ev[k])]; g['G-REG-VAL'] = dict(unequal=bad, n_keys=len(VAL_KEYS), PASS=not bad)
    if name == 'G4':
        cr = same_keys(od / 'coll_REAL.npz', spec['coll_REAL']); g['G-REG-COLL-REAL'] = dict(**cr, PASS=bool(not cr['missing'] and not cr['unequal']))
        ur = same_keys(od / 'ustats_REAL.npz', spec['ustats_REAL']); g['G-REG-JI-REAL'] = dict(**ur, PASS=bool(not ur['missing'] and not ur['unequal']))
        sg = np.load(od / 'seg_gen.npz'); sr = np.load(spec['seg']); bad = [k for k in ('YD', 'pk', 'logpeak', 'logns1', 'ns', 'keep', 'k', 'span', 't', 'dur') if not aeq(sg[k], sr[k])]
        g['G-REG-SEG'] = dict(unequal=bad, PASS=not bad)
        sgr = np.load(od / 'seg_REAL.npz'); srr = np.load(spec['seg_REAL']); bad = [k for k in ('i', 's', 'd', 'YD', 'ns', 'pk', 'logpeak', 'logns1') if not aeq(sgr[k], srr[k])]
        g['G-REG-SEG-REAL'] = dict(unequal=bad, PASS=not bad)
        g['G-REG-T1'] = gate_t1(out, ctx, spec)
        g['G-REG-K2.2'] = gate_t1_transfer(out, spec)
    return g


def t1_boot_w(n, B=1000, seed=0):
    """== t1_inspect.boot_w (B 1000, seed 0)"""
    rng = np.random.default_rng(seed); W = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float); return np.vstack([np.ones((1, n)), W])


def gate_t1(out, ctx, spec):
    """K1.1 speed-norm and K5.1 functions reproduce t1_inspect.json point values (G4 and REAL) when fed the gated per-unit inputs with t1's own
    bootstrap matrix (B 1000, seed 0) and t1's half-split loop ((a @ K)[None]); inputs = this run's jitter histograms / segment tables"""
    t1 = json.load(open(spec['t1'])); RB = ctx['RB']; nU = len(RB['U']); Wt = t1_boot_w(nU); chk = {}
    Kr = RB['jit']['pose']['kin'].astype(np.float64); Kg = np.load(OUTD / out['tag'] / 'ustats_gen.npz')['pose__kin'].astype(np.float64)
    Hr = Wt @ Kr; Hg = Wt @ Kg; qr = quant_lower_edge(Hr, QS_T1, KIN_BIN); qg = quant_lower_edge(Hg, QS_T1, KIN_BIN); w1, ks = ks_w1(Hr, Hg, KIN_BIN)
    q1 = t1['Q1_speed']['G4']; chk['KS'] = bool(ks[0] == q1['KS']['est']); chk['W1'] = bool(w1[0] == q1['W1']['est'])
    for i, q in enumerate(QS_T1): chk[f'p{q}'] = bool((qg[:, i] / qr[:, i])[0] == q1['ratio'][f'p{q}']['est'])
    chk['QP7'] = bool(np.mean(np.abs(np.log(qg / qr)), 1)[0] == q1['logratio_abs_mean']['est'])
    chk['REAL_quantiles'] = bool(all(qr[0, i] == t1['Q1_speed']['REAL_quantiles'][f'p{q}']['est'] for i, q in enumerate(QS_T1)))
    rng = np.random.default_rng(20261010); fl = []
    for _ in range(20):
        p = rng.permutation(nU); a_ = np.zeros(nU); a_[p[:nU // 2]] = 1
        w1_, ks_ = ks_w1((a_ @ Kr)[None], ((1 - a_) @ Kr)[None], KIN_BIN); qa = quant_lower_edge((a_ @ Kr)[None], QS_T1, KIN_BIN)[0]; qb = quant_lower_edge(((1 - a_) @ Kr)[None], QS_T1, KIN_BIN)[0]
        fl.append(dict(W1=float(w1_[0]), KS=float(ks_[0]), logratio_abs_mean=float(np.mean(np.abs(np.log(qa / qb))))))
    t1f = t1['Q1_speed']['floor_half_split_median']
    for k in ('W1', 'KS', 'logratio_abs_mean'): chk[f'floor_{k}'] = bool(float(np.median([f[k] for f in fl])) == t1f[k])
    chk['floor_KS_equals_evalreg_floor'] = bool(abs(ctx['fl']['speed|KS']['median'] - t1f['KS']) <= 1e-15)
    sr = dict(np.load(OUTD / out['tag'] / 'seg_REAL.npz')); sg = dict(np.load(OUTD / out['tag'] / 'seg_gen.npz')); su = RB['span_unit']
    Rr = t1_seq_read(t1_seq_stats(t1_stream_tables(sr, True), su, nU), Wt); Rg = t1_seq_read(t1_seq_stats(t1_stream_tables(sg, False), su, nU), Wt); q2 = t1['Q2_sequence']
    for k in ('lp', 'YD', 'ns'):
        for m in ('acf1', 'acf2', 'acf3', 'acf5', 'acf10', 'win25_sd_within_span', 'within_span_sd'):
            chk[f'seq_G4_{k}_{m}'] = bool(Rg[k][m][0] == q2['G4'][k][m]['est']); chk[f'seq_REAL_{k}_{m}'] = bool(Rr[k][m][0] == q2['REAL'][k][m]['est'])
            chk[f'seq_G4_{k}_{m}_evalreg_row0'] = bool(abs(ctx['o'][f'K5.1|{k}|{m}|gen'][0] - q2['G4'][k][m]['est']) <= 1e-12)
    return dict(n_checks=len(chk), failed=[k for k, v in chk.items() if not v], PASS=bool(all(v for k, v in chk.items())))


def gate_t1_transfer(out, spec):
    t = json.load(open(spec['t1_transfer'])); k = out['K2.2']; chk = {'n': k['n'] == t['n']}
    for a in ('YD', 'logns1', 'logpeak'):
        for m in ('r', 'slope', 'mean_diff', 'sd_x', 'sd_y'): chk[f'{a}_{m}'] = bool(k[a][m] == t[a]['realised_vs_sampled'][m])
    return dict(n_checks=len(chk), failed=[x for x, v in chk.items() if not v], PASS=bool(all(chk.values())))


def gate_main(a):
    t0 = time.time(); res = dict(kind='G-REG', time=time.strftime('%Y-%m-%dT%H:%M:%S'), code_md5=fmd5(__file__), inputs=check_inputs(), criterion=crit_info(), runs={})
    res['selftest'] = selftest(); assert res['selftest']['PASS'], res['selftest']
    for name, spec in (('G4', G4), ('G4s', G4S)):
        if a.only and name not in a.only: continue
        ns = argparse.Namespace(true=str(spec['true']), mis=str(spec['mis']), semneu=str(spec['semneu']), dec='own0', tag=f'gate_{name}', kin_mis=(name == 'G4'), no_score=False)
        out, ctx = score_main(ns); g = gate_one(name, spec, out, ctx); res['runs'][name] = dict(tag=ns.tag, gates=g, PASS=bool(all(v['PASS'] for v in g.values())),
                                                                                                  evalreg_json=str(OUTD / ns.tag / f'evalreg_{ns.tag}.json'))
        log(name, {k: v['PASS'] for k, v in g.items()})
    res['PASS'] = bool(res['lib']['PASS'] and res['inputs']['PASS'] and all(r['PASS'] for r in res['runs'].values()))
    res['secs'] = round(time.time() - t0, 1); p = GATES / ('G-REG.json' if not a.only else f"G-REG_{'_'.join(a.only)}.json"); dump(res, p); log('G-REG', res['PASS'], res['secs'], 's'); return res


def pair_main(a):
    """paired differences a - b of every saved row reading (same real reference => same bootstrap rows)"""
    za = np.load(OUTD / a.a / 'rows.npz'); zb = np.load(OUTD / a.b / 'rows.npz'); out = {}
    for k in za.files:
        if k in zb.files: out[k.replace('__', '|')] = summ(za[k] - zb[k])
    p = OUTD / f'pair_{a.a}_minus_{a.b}.json'; dump(dict(a=a.a, b=a.b, diffs=out), p); log('wrote', p); return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); sp = ap.add_subparsers(dest='cmd', required=True)
    sp.add_parser('selftest'); sp.add_parser('build_ref')
    s = sp.add_parser('score'); s.add_argument('--true', required=True); s.add_argument('--mis'); s.add_argument('--semneu'); s.add_argument('--dec', default='own0')
    s.add_argument('--tag', required=True); s.add_argument('--kin_mis', action='store_true'); s.add_argument('--no_score', action='store_true')
    g = sp.add_parser('gate'); g.add_argument('--only', nargs='*')
    p = sp.add_parser('pair'); p.add_argument('--a', required=True); p.add_argument('--b', required=True)
    A = ap.parse_args()
    if A.cmd == 'selftest':
        r = selftest(); dump(r, GATES / 'G-SELFTEST.json'); print(json.dumps({k: v['PASS'] if isinstance(v, dict) else v for k, v in r.items()})); sys.exit(0 if r['PASS'] else 3)
    if A.cmd == 'build_ref': build_ref()
    if A.cmd == 'score': score_main(A)
    if A.cmd == 'gate':
        r = gate_main(A); sys.exit(0 if r['PASS'] else 3)
    if A.cmd == 'pair': pair_main(A)
