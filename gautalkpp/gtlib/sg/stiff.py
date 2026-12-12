#!/usr/bin/env python3
"""Stiffness metrics M1-M5 (+ M6 conversion helper) and the stiffness index SI of the design notes (md5 83655868),
implemented per sg/p3d/diag/(d7a5460e).  Pure numpy / scipy; no project imports (importable by later 3D steps).

Usage (later steps):
    import sys; sys.path.insert(0, '<J>/sg/p3d/diag'); import stiff as ST
    ref = ST.Ref.load('<J>/sg/p3d/diag/out/ref_fit.npz')                    # fitted on REAL splits 0-6
    acc = ST.Acc(units)                                                     # units = sorted split-7 unit names (28)
    for each stream (span x draw): acc.add(unit, ST.stream_stats(rot, tr, starts, durs, ref))
    U = acc.arrays()                                                        # per-unit sufficient statistics
    W = ST.boot_matrix(len(units), B=2000, seed=0)                         # row 0 = point estimate (all ones), rows 1.. = bootstrap
    T = ST.terms(U_real, U_gen, W)                                          # dict of [B+1] arrays: M1..M5, the 8 SI terms, SI, SI_alt
Signals: LP = 4th-order Butterworth 3.125 Hz zero-phase low-pass (== pat.lowpass), RAW = unfiltered; derivatives = numpy.gradient x 25."""
from gtlib import paths as _gtpaths
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

FPS = 25
SOS_LP = butter(4, 3.125, fs=FPS, output='sos')                     # == ob_base_r1 pat.SOS
SOS_BP = butter(4, [1.0, 8.0], btype='bandpass', fs=FPS, output='sos')
SOS_BP14 = butter(4, [1.0, 4.0], btype='bandpass', fs=FPS, output='sos')
LAGS = tuple(range(-4, 5))
BANDS = ((0.3, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 8.0))
NPERSEG, NOVERLAP = 256, 128
FREQS = np.fft.rfftfreq(NPERSEG, 1.0 / FPS)
BAND_BINS = [np.flatnonzero((FREQS >= lo) & (FREQS < hi)) for lo, hi in BANDS]
NOISE_BINS = np.flatnonzero((FREQS >= 8.0) & (FREQS <= 12.5))
MIN_SEG = 8
R2_FLOOR = 0.01; FRAC_FLOOR = 1e-4; M5_REL = 0.2; M5_ABS = 0.2; M5_RFLOOR = 0.05
TERM_NAMES = ('M1_R2', 'M2_micro', 'M3a_DLJ', 'M3b_peakpos', 'M3c_linear', 'M4_spectrum', 'M5a_yaw_roll', 'M5b_pitch_ty')
VERT = 1                                                             # vertical translation = tr column 1 (y), pre-declared


# ------------------------------------------------------------------ signals
def lowpass(x):
    """== pat.lowpass (streams shorter than 30 frames are returned unfiltered)"""
    x = np.asarray(x, np.float64)
    if len(x) < 30: return x.copy()
    return sosfiltfilt(SOS_LP, x, axis=0)


def d25(x):
    x = np.asarray(x, np.float64)
    if len(x) < 2: return np.zeros_like(x)
    return np.gradient(x, axis=0) * FPS


def bandpass(x, sos=SOS_BP):
    x = np.asarray(x, np.float64)
    if len(x) < 40: return np.zeros_like(x)
    return sosfiltfilt(sos, x, axis=0)


def lag_design(v):
    """[1, v(t+l) for l in LAGS] for t in [4, n-5] -> X [n-8, 1 + 3 * 9]"""
    n = len(v); L = max(LAGS)
    if n <= 2 * L: return np.zeros((0, 1 + 3 * len(LAGS)))
    cols = [np.ones((n - 2 * L, 1))] + [v[L + l:n - L + l] for l in LAGS]
    return np.concatenate(cols, 1)


def segs_clip(starts, durs, n):
    s = np.asarray(starts, np.int64); d = np.asarray(durs, np.int64)
    e = np.minimum(s + d, n); ok = (s >= 0) & (s < n) & (e > s)
    return s[ok], e[ok]


# ------------------------------------------------------------------ reference (REAL splits 0-6)
class Ref:
    """thresholds + M1 regressions fitted on REAL fit-split streams"""
    def __init__(self, d):
        self.d = {k: np.asarray(v) for k, v in d.items()}
        for k, v in self.d.items(): setattr(self, k, v if v.ndim else float(v))

    @staticmethod
    def fit(streams):
        """streams: iterable of (rot [n,3], tr [n,3]) real fit-split spans"""
        rates, accs, rrates, raccs = [], [], [], []
        XtX = np.zeros((28, 28)); Xty = np.zeros((28, 3)); XtXr = np.zeros((28, 28)); Xtyr = np.zeros((28, 3)); nstream = 0; nfr = 0
        p_tr = [np.zeros(6) for _ in range(3)]                                           # pitch vs tr axis sums (LP) for the vertical check
        for rot, tr in streams:
            rot = np.asarray(rot, np.float64); tr = np.asarray(tr, np.float64); nstream += 1; nfr += len(rot)
            lr, lt = lowpass(rot), lowpass(tr); v = d25(lr); a = d25(v); vt = d25(lt)
            rates.append(np.linalg.norm(v, axis=1)); accs.append(np.linalg.norm(a, axis=1))
            vr = d25(rot); ar = d25(vr); vtr = d25(tr)
            rrates.append(np.linalg.norm(vr, axis=1)); raccs.append(np.linalg.norm(ar, axis=1))
            X = lag_design(v); y = vt[4:len(vt) - 4]; XtX += X.T @ X; Xty += X.T @ y
            Xr = lag_design(vr); yr = vtr[4:len(vtr) - 4]; XtXr += Xr.T @ Xr; Xtyr += Xr.T @ yr
            for ax in range(3): p_tr[ax] += corr_sums(v[:, 0], vt[:, ax])
        rates = np.concatenate(rates); accs = np.concatenate(accs); rrates = np.concatenate(rrates); raccs = np.concatenate(raccs)
        d = dict(P20_rate=np.percentile(rates, 20), P50_rate=np.percentile(rates, 50), P90_rate=np.percentile(rates, 90), P10_acc=np.percentile(accs, 10),
                 P50_rate_raw=np.percentile(rrates, 50), P10_acc_raw=np.percentile(raccs, 10), P20_rate_raw=np.percentile(rrates, 20),
                 beta=np.linalg.solve(XtX, Xty), beta_raw=np.linalg.solve(XtXr, Xtyr), n_streams=nstream, n_frames=nfr,
                 r_pitch_tr_axes=np.array([r_from(s) for s in p_tr]))
        return Ref(d)

    def save(self, p):
        np.savez(p, **self.d)

    @staticmethod
    def load(p):
        z = np.load(p); return Ref({k: z[k] for k in z.files})


# ------------------------------------------------------------------ per-stream sufficient statistics
def corr_sums(x, y):
    x = np.asarray(x, np.float64); y = np.asarray(y, np.float64)
    return np.array([len(x), x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()])


def r_from(s):
    n, sx, sy, sxx, syy, sxy = [np.asarray(s)[..., i] for i in range(6)]
    return (n * sxy - sx * sy) / np.sqrt(np.maximum((n * sxx - sx ** 2) * (n * syy - sy ** 2), 1e-300))


def dlj_ppos(lr_rate, jn2, s, e, vmin):
    """per segment: dimensionless jerk (T^3 / vpeak^2) * sum ||j||^2 / FPS, relative time to peak, third-moment skew; valid = d >= MIN_SEG and vpeak >= vmin"""
    out_dlj, out_pp, out_sk = [], [], []
    for a, b in zip(s, e):
        d = b - a
        if d < MIN_SEG: continue
        r = lr_rate[a:b]; vp = r.max()
        if vp < vmin: continue
        T = d / FPS; out_dlj.append(T ** 3 / vp ** 2 * jn2[a:b].sum() / FPS)
        out_pp.append((np.argmax(r) + 0.5) / d)
        tau = (np.arange(d) + 0.5) / d; w = r / max(r.sum(), 1e-300); mu = (w * tau).sum(); sd = np.sqrt((w * (tau - mu) ** 2).sum())
        out_sk.append((w * (tau - mu) ** 3).sum() / max(sd ** 3, 1e-300))
    return np.asarray(out_dlj), np.asarray(out_pp), np.asarray(out_sk)


def stream_stats(rot, tr, starts, durs, ref, m1=True):
    """sufficient statistics of one stream (rot [n,3] deg, tr [n,3]; segment starts / durs in stream frames).  m1=False skips M1 (M6 spaces)."""
    rot = np.asarray(rot, np.float64); tr = np.asarray(tr, np.float64); n = len(rot)
    lr, lt = lowpass(rot), lowpass(tr); v = d25(lr); a = d25(v); j = d25(a); vt = d25(lt)
    rate = np.linalg.norm(v, axis=1); accn = np.linalg.norm(a, axis=1); jn2 = (j * j).sum(1)
    vr = d25(rot); ar = d25(vr); vtr = d25(tr); rrate = np.linalg.norm(vr, axis=1); raccn = np.linalg.norm(ar, axis=1)
    o = {}
    # M1
    if m1:
        for tag, vv, yy, beta in (('m1', v, vt, ref.beta), ('m1r', vr, vtr, ref.beta_raw)):
            X = lag_design(vv); y = yy[4:n - 4]; res = y - X @ beta
            o[tag] = np.r_[len(y), y.sum(0), (y * y).sum(0), (res * res).sum(0)]       # [1 + 3 + 3 + 3]
    # M2
    low = rate < ref.P20_rate
    wb = d25(bandpass(rot)); wb14 = d25(bandpass(rot, SOS_BP14))
    o['m2'] = np.r_[low.sum(), (wb[low] ** 2).sum(), (wb14[low] ** 2).sum()]
    # M3c (+ RAW sensitivity)
    lin = (rate > ref.P50_rate) & (accn < ref.P10_acc); linr = (rrate > ref.P50_rate_raw) & (raccn < ref.P10_acc_raw)
    o['m3c'] = np.r_[n, lin.sum(), linr.sum()]
    # M3a / M3b per segment
    s, e = segs_clip(starts, durs, n)
    o['seg'] = dlj_ppos(rate, jn2, s, e, ref.P20_rate)
    # M4
    if n >= NPERSEG:
        f, P = welch(rrate, fs=FPS, window='hann', nperseg=NPERSEG, noverlap=NOVERLAP, detrend='constant', scaling='density')
        _, Pv = welch(vr, fs=FPS, window='hann', nperseg=NPERSEG, noverlap=NOVERLAP, detrend='constant', scaling='density', axis=0)
        nw = (n - NPERSEG) // (NPERSEG - NOVERLAP) + 1
        o['m4'] = np.r_[nw, P * nw]; o['m4v'] = np.r_[nw, Pv.sum(1) * nw]
    else:
        o['m4'] = np.zeros(1 + len(FREQS)); o['m4v'] = np.zeros(1 + len(FREQS))
    # M5 (+ RAW, + pitch vs each tr axis)
    o['m5a'] = corr_sums(v[:, 1], v[:, 2]); o['m5b'] = corr_sums(v[:, 0], vt[:, VERT])
    o['m5a_raw'] = corr_sums(vr[:, 1], vr[:, 2]); o['m5b_raw'] = corr_sums(vr[:, 0], vtr[:, VERT])
    o['m5_ptr'] = np.concatenate([corr_sums(v[:, 0], vt[:, ax]) for ax in range(3)])
    # scale (H-scale) + noise floor
    o['rate'] = np.r_[n, rate.sum(), (rate < ref.P20_rate).sum()]
    return o


ADD_KEYS = ('m1', 'm1r', 'm2', 'm3c', 'm4', 'm4v', 'm5a', 'm5b', 'm5a_raw', 'm5b_raw', 'm5_ptr', 'rate')


class Acc:
    """per-unit accumulation of stream_stats dicts"""
    def __init__(self, units):
        self.units = list(units); self.ix = {u: i for i, u in enumerate(self.units)}; self.sums = {}; self.seg = [[], [], [], []]

    def add(self, unit, o):
        u = self.ix[unit]
        for k in ADD_KEYS:
            if k not in o: continue
            if k not in self.sums: self.sums[k] = np.zeros((len(self.units),) + np.shape(o[k]))
            self.sums[k][u] += o[k]
        dl, pp, sk = o['seg']; self.seg[0].append(dl); self.seg[1].append(pp); self.seg[2].append(sk); self.seg[3].append(np.full(len(dl), u, np.int64))

    def arrays(self):
        A = dict(self.sums); A['seg_dlj'] = np.concatenate(self.seg[0]); A['seg_ppos'] = np.concatenate(self.seg[1])
        A['seg_skew3'] = np.concatenate(self.seg[2]); A['seg_u'] = np.concatenate(self.seg[3]); A['units'] = np.asarray(self.units)
        return A


# ------------------------------------------------------------------ bootstrap
def boot_matrix(n_units, B=2000, seed=0):
    """row 0 = ones (point estimate); rows 1..B = obr_common.boot_weights rule (multinomial over units, default_rng(seed))"""
    rng = np.random.default_rng(seed); W = rng.multinomial(n_units, np.full(n_units, 1 / n_units), size=B).astype(float)
    return np.vstack([np.ones((1, n_units)), W])


def wmedian(vals, uidx, W, chunk=64):
    """weighted median of vals (segment weights = W[:, unit]) for every row of W -> [nrow]"""
    o = np.argsort(vals, kind='stable'); v = vals[o]; u = uidx[o]; out = np.empty(len(W))
    for a in range(0, len(W), chunk):
        w = W[a:a + chunk][:, u].astype(np.float64); cw = np.cumsum(w, 1); half = 0.5 * cw[:, -1:]
        k = (cw < half).sum(1); out[a:a + chunk] = v[np.minimum(k, len(v) - 1)]
    return out


def _r2(A, W, key):
    s = A[key]; n = W @ s[:, 0]; sy = W @ s[:, 1:4]; syy = W @ s[:, 4:7]; ssr = W @ s[:, 7:10]
    sst = syy - sy ** 2 / n[:, None]; r2ax = 1 - ssr / sst
    return r2ax.mean(1), r2ax


def raw_stats(A, W):
    """per-data-set quantities (no comparison) for every row of W"""
    q = {}
    q['R2'], q['R2_axes'] = _r2(A, W, 'm1') if 'm1' in A else (None, None)
    if 'm1r' in A: q['R2_raw'], q['R2_raw_axes'] = _r2(A, W, 'm1r')
    m2 = A['m2']; q['M2_rms'] = np.sqrt((W @ m2[:, 1]) / (W @ m2[:, 0])); q['M2_rms_1_4'] = np.sqrt((W @ m2[:, 2]) / (W @ m2[:, 0]))
    q['low_share'] = (W @ m2[:, 0]) / (W @ A['m3c'][:, 0])
    m3 = A['m3c']; q['lin_frac'] = (W @ m3[:, 1]) / (W @ m3[:, 0]); q['lin_frac_raw'] = (W @ m3[:, 2]) / (W @ m3[:, 0])
    q['DLJ_med'] = wmedian(A['seg_dlj'], A['seg_u'], W); q['ppos_med'] = wmedian(A['seg_ppos'], A['seg_u'], W)
    q['skew3_med'] = wmedian(A['seg_skew3'], A['seg_u'], W)
    for tag, key in (('P', 'm4'), ('Pv', 'm4v')):
        m4 = A[key]; nw = W @ m4[:, 0]; P = (W @ m4[:, 1:]) / nw[:, None]
        q[tag + '_bands'] = np.stack([P[:, b].mean(1) for b in BAND_BINS], 1); q[tag + '_noise'] = P[:, NOISE_BINS].mean(1)
    for k in ('m5a', 'm5b', 'm5a_raw', 'm5b_raw'): q['r_' + k] = r_from(W @ A[k])
    q['r_pitch_tr'] = np.stack([r_from(W @ A['m5_ptr'][:, 6 * ax:6 * ax + 6]) for ax in range(3)], 1)
    rt = A['rate']; q['rate_mean'] = (W @ rt[:, 1]) / (W @ rt[:, 0])
    return q


def terms(Ar, Ag, W, qr=None, qg=None, with_m1=True):
    """M1-M5 comparisons, the 8 SI terms, SI (primary: M5 / (0.2 |r_real|)) and SI_alt (M5 / 0.2); every value an array over the rows of W"""
    qr = raw_stats(Ar, W) if qr is None else qr; qg = raw_stats(Ag, W) if qg is None else qg; t = {}
    if with_m1:
        t['M1_ratio'] = np.maximum(qg['R2'], R2_FLOOR) / np.maximum(qr['R2'], R2_FLOOR); t['M1_R2_real'] = qr['R2']; t['M1_R2_gen'] = qg['R2']
        t['M1_floor_hit'] = (qg['R2'] <= R2_FLOOR) | (qr['R2'] <= R2_FLOOR)
    t['M2_ratio'] = qg['M2_rms'] / qr['M2_rms']
    t['M3a_ratio'] = qg['DLJ_med'] / qr['DLJ_med']; t['M3b_ratio'] = qg['ppos_med'] / qr['ppos_med']
    t['M3c_ratio'] = np.maximum(qg['lin_frac'], FRAC_FLOOR) / np.maximum(qr['lin_frac'], FRAC_FLOOR)
    t['M4_logratio'] = np.log(qg['P_bands'] / qr['P_bands']); t['M4_mean_abs'] = np.abs(t['M4_logratio']).mean(1)
    for k in ('m5a', 'm5b'):
        rr, rg = qr['r_' + k], qg['r_' + k]; t[k.upper() + '_absdiff'] = np.abs(rg - rr); t[k.upper() + '_r_real'] = rr; t[k.upper() + '_r_gen'] = rg
    T = {}
    if with_m1: T['M1_R2'] = np.abs(np.log(t['M1_ratio']))
    T['M2_micro'] = np.abs(np.log(t['M2_ratio'])); T['M3a_DLJ'] = np.abs(np.log(t['M3a_ratio'])); T['M3b_peakpos'] = np.abs(np.log(t['M3b_ratio']))
    T['M3c_linear'] = np.abs(np.log(t['M3c_ratio'])); T['M4_spectrum'] = t['M4_mean_abs']
    Talt = dict(T)
    for k, nm in (('M5A', 'M5a_yaw_roll'), ('M5B', 'M5b_pitch_ty')):
        T[nm] = t[k + '_absdiff'] / (M5_REL * np.maximum(np.abs(t[k + '_r_real']), M5_RFLOOR)); Talt[nm] = t[k + '_absdiff'] / M5_ABS
    names = [n for n in TERM_NAMES if n in T]
    t['terms'] = {n: T[n] for n in names}; t['terms_alt'] = {n: Talt[n] for n in names}
    t['SI'] = np.mean([T[n] for n in names], 0); t['SI_alt'] = np.mean([Talt[n] for n in names], 0)
    t['_qr'] = qr; t['_qg'] = qg
    return t


def summ(x):
    """row 0 = estimate, rows 1.. = bootstrap -> dict(est, ci [2.5, 97.5], se)"""
    x = np.asarray(x, np.float64)
    b = x[1:]; b = b[np.isfinite(b)]
    return dict(est=float(x[0]), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [None, None], se=float(b.std()) if len(b) else None)


def rank_probs(Tdict, names=None):
    """P(rank 1 / <= 2 / <= 3) of each term over the bootstrap rows (row 0 excluded); rank by descending value"""
    names = list(Tdict) if names is None else names; M = np.stack([Tdict[n][1:] for n in names], 1)
    rk = (-M).argsort(1).argsort(1) + 1
    return {n: dict(p_rank1=float((rk[:, i] == 1).mean()), p_rank_le2=float((rk[:, i] <= 2).mean()), p_rank_le3=float((rk[:, i] <= 3).mean())) for i, n in enumerate(names)}


# ------------------------------------------------------------------ M6: reference speaker -> Macron avatar conversion (verbatim render_sem rs_conv.knots_ydk / convert)
def knots_ydk(rot, L1ref, starts):
    N = len(rot); yd = rot[:, 1] - L1ref[:, 1]
    kn = np.unique(np.r_[np.asarray(starts, np.int64)[(np.asarray(starts) >= 0) & (np.asarray(starts) < N)], N - 1])
    return yd, np.interp(np.arange(N), kn, yd[kn])


def convert(rot, tr, L1ref, yd, ydk, k, s, b_rm, b_add, m):
    r = rot.copy(); r[:, 1] = L1ref[:, 1] + k * yd
    u = tr - ydk[:, None] * b_rm[None]; s = np.broadcast_to(np.asarray(s, float), (3,))
    return r, m + s * (u - m) + k * ydk[:, None] * b_add[None], u


def convert_avatar(rot, tr, L1ref6, starts, const, m=None):
    """render_sem conversion of one reference-speaker-space stream with the render_cmp constants (dict with k_yaw, s_tr_xyz, beta_remove_ref, beta_add_macron);
    flips are all +1 (asserted by the caller); m (centre) defaults to 0 - irrelevant for every derivative-based metric"""
    k = float(const['k_yaw']); s = np.asarray(const['s_tr_xyz'], float); b_rm = np.asarray(const['beta_remove_ref'], float); b_add = np.asarray(const['beta_add_macron'], float)
    yd, ydk = knots_ydk(np.asarray(rot, float), np.asarray(L1ref6, float), starts)
    r, t, _ = convert(np.asarray(rot, float), np.asarray(tr, float), np.asarray(L1ref6, float), yd, ydk, k, s, b_rm, b_add, np.zeros(3) if m is None else m)
    return r, t


# ------------------------------------------------------------------ convenience for later 3D steps (added after d2-d4; metric code above unchanged, gate G-REPRO)
DIAG_OUT = _gtpaths.src('J/sg/p3d/diag/out')
GROUPS = {'T1_translation_coupling': ('M1_R2', 'M5b_pitch_ty'), 'T2_detail_spectrum': ('M2_micro', 'M4_spectrum'),
          'T3_velocity_profile': ('M3a_DLJ', 'M3b_peakpos', 'M3c_linear'), 'none_yaw_roll': ('M5a_yaw_roll',)}


def load_unitstats(name, out_dir=DIAG_OUT):
    """per-unit sufficient statistics saved by d2 / d3 (name: REAL | GSE | SEM | ARE | ORACLE16 | ORACLE60) without the 'units' entry"""
    z = np.load(f'{out_dir}/unitstats_{name}.npz'); return {k: z[k] for k in z.files if k != 'units'}


def stats_from_traj(traj, starts, durs, seg_n, T, units, ref):
    """traj [M, sum(T), 6] (rot deg | tr), token starts / durs concatenated per (draw, span) in draw-major order with counts seg_n [M, nspan]
    (the d1 out/traj_<ARM>.npz layout) -> per-unit arrays (Acc over the sorted unit names)"""
    off = np.r_[0, np.cumsum(T)]; so = np.r_[0, np.cumsum(np.asarray(seg_n).ravel())]; acc = Acc(sorted(set(np.asarray(units).tolist()))); nsp = len(T)
    for k in range(traj.shape[0]):
        for i in range(nsp):
            q = k * nsp + i; P = traj[k, off[i]:off[i + 1]]
            acc.add(str(units[i]), stream_stats(P[:, :3], P[:, 3:], starts[so[q]:so[q + 1]], durs[so[q]:so[q + 1]], ref))
    return {k: v for k, v in acc.arrays().items() if k != 'units'}


def evaluate(A_gen, A_real=None, B=2000, seed=0):
    """SI and terms of a generated set against REAL split 7 with the d2 bootstrap (row 0 = estimate); returns (terms dict, W)"""
    A_real = load_unitstats('REAL') if A_real is None else A_real; W = boot_matrix(len(A_real['m2']), B, seed)
    return terms(A_real, A_gen, W), W


def group_shares(t):
    """share of SI per T-group (primary and alternative M5 reading), arrays over bootstrap rows"""
    out = {}
    for tag, key, si in (('primary', 'terms', 'SI'), ('alt', 'terms_alt', 'SI_alt')):
        nT = len(t[key]); out[tag] = {g: sum(t[key][n] for n in ns if n in t[key]) / nT / t[si] for g, ns in GROUPS.items()}
    return out
