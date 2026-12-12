#!/usr/bin/env python3
"""jitter.py -- head-jitter metrics J1-J4 and the jitter index JI of the design notes (md5 6c806116), implemented per
sg/p4b/diag/ Pure numpy / scipy + read-only stiff.py (signals, avatar conversion) + p4attr.seg_attrs (labeller-A ns).

Usage (this step and later 4B steps):
    sys.path.insert(0, '<J>/sg/p4/build/p4lib')            # (or another byte-identical p3 library copy; needed by p4attr for ns)
    sys.path.insert(0, '<J>/sg/p4b/diag'); import jitter as JT
    ref = JT.Ref.load('<J>/sg/p4b/diag/out/jref.npz')       # h_th per space, fitted on REAL splits 0-6
    const = JT.conv_const()                                 # render_cmp conv.json constants (bea1eba6)
    acc = {sp: JT.Acc(units) for sp in JT.SPACES}            # units = sorted split-7 unit names (28)
    for every stream (span x draw):  rot [n,3] deg, tr [n,3], starts / durs (span-local segment / token starts, durations), L1ref6 [n,6] of the span
        acc['pose'].add(unit, JT.stream_j(rot, tr, starts, durs, ref.h_th['pose']))
        rc, tc = JT.to_camera(rot, tr, L1ref6, starts, const); acc['camera'].add(unit, JT.stream_j(rc, tc, starts, durs, ref.h_th['camera']))
    W = JT.boot_matrix(28)                                  # row 0 = point estimate, rows 1..2000 = video-clustered bootstrap (stiff rule, seed 0)
    ev = JT.evaluate(A_real, A_gen, W)                     # per-item values / ratios / log ratios, JI, JI_grp (arrays over the rows of W)
    fl = JT.floor(A_real)                                   # JI_floor: 20 random 14/14 halves of the real videos (seed 20261009), median

Signals (identical code in both spaces):
  translation velocity v = np.gradient(tr[:, 0:2]) x 25 (col 0 horizontal, col 1 vertical; unfiltered); angular velocity w = np.gradient(rot) x 25
  2-8 Hz band: 4th-order Butterworth band-pass [2, 8] Hz, zero-phase sosfiltfilt on the velocities; energy = sum bp^2 / frames (streams n < 40 skipped)
  reversals: 6 Hz labeller-A low-pass (4th-order Butterworth, zero phase) -> derivative x 25 -> Schmitt hysteresis (|v| > h, sign changes);
             yaw h = 0.5 deg/s; horizontal translation h_th = 0.5 x sigma(v_th) / sigma(v_yaw) of REAL splits 0-6 in the same space (Ref)
  ns: p4attr.seg_attrs on the rotation of the space over the stream's segments / tokens with start < n - 1 (labeller-A rule, ns = min(tp + 1, 5))
  kin: pat low-pass (3.125 Hz) -> frame difference (prepend first) -> norm x 25 (== p3b_core.kin_speed); per-unit histogram, 0.01 deg/s bins
Items (ratio generated / real; JI = mean of the 12 |log ratio|; JI_grp = mean of the J1..J4 group means, descriptive):
  J1_vh_sd J1_vv_sd J1_vh_band J1_vv_band | J2_pitch_band J2_yaw_band J2_roll_band | J3_yaw_rev J3_th_rev J3_ns2_share | J4_kin_p50 J4_kin_p90"""
from gtlib import paths as _gtpaths
import sys, json, hashlib
from pathlib import Path
import numpy as np
from scipy.signal import butter, sosfiltfilt

J = Path ( _gtpaths.src('J') )
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
CRIT = J / 'SG_PHASE4B_JITTER_CRITERION.md'; CRIT_MD5 = '6c806116ce2b403d240aafcd5aed8270'
STIFF = J / 'sg/p3d/diag/stiff.py'; STIFF_MD5 = 'b2a3fc5926a9320a301e08a71368101a'
CONV_JSON = J / 'sg/render_cmp/conv/conv.json'; CONV_MD5 = 'bea1eba6d88ebd0246ab34f4847d48bb'
PA_FILE = J / 'sg/p4/attr/p4attr.py'; PA_MD5 = '35c0656d4faaeaf881bd66dc496f294a'
pass
pass
if str(STIFF.parent) not in sys.path: pass
from gtlib.sg import stiff as ST                                                                         # noqa: E402  (read-only)

FPS = 25
SOS_BAND = butter(4, [2.0, 8.0], btype='bandpass', fs=FPS, output='sos')
SOS6 = butter(4, 6.0, fs=FPS, output='sos')                                               # == p4attr.SOS6 (labeller A 6 Hz low-pass)
H_YAW = 0.5                                                                                # deg/s (criterion)
H_SCALE = 0.5                                                                              # h_th = H_SCALE * sigma(v_th) / sigma(v_yaw) (plan)
MIN_BAND = 40
KIN_BIN = 0.01; KIN_NB = 60000                                                             # bins [0, 600) deg/s + 1 overflow bin
SPACES = ('pose', 'camera')
ITEMS = ('J1_vh_sd', 'J1_vv_sd', 'J1_vh_band', 'J1_vv_band', 'J2_pitch_band', 'J2_yaw_band', 'J2_roll_band',
         'J3_yaw_rev', 'J3_th_rev', 'J3_ns2_share', 'J4_kin_p50', 'J4_kin_p90')
GROUPS = {'J1': ITEMS[0:4], 'J2': ITEMS[4:7], 'J3': ITEMS[7:10], 'J4': ITEMS[10:12]}
KEYS = ('mom', 'band', 'rev', 'ns', 'kin', 'nshort')
FLOOR_SEED = 20261009; FLOOR_REP = 20
B_DEFAULT = 2000


# ------------------------------------------------------------------ signals
def d25(x):
    return ST.d25(x)


def lowpass6(x):
    x = np.asarray(x, np.float64)
    return sosfiltfilt(SOS6, x, axis=0) if len(x) > 15 else x.copy()


def kin_speed(rot):
    """== p3b_core.kin_speed (pat.lowpass == stiff.lowpass; frame difference with the first frame prepended; norm x 25)"""
    lp = ST.lowpass(np.asarray(rot, np.float64)); v = np.diff(lp, axis=0, prepend=lp[:1]); return np.sqrt((v ** 2).sum(1)) * FPS


def reversals(v, h):
    """Schmitt-trigger direction reversals of a velocity series: frames with |v| > h in order, count of sign changes between consecutive ones"""
    v = np.asarray(v, np.float64); s = np.sign(v[np.abs(v) > h])
    return int((s[1:] != s[:-1]).sum()) if len(s) > 1 else 0


def hist_kin(k):
    b = np.minimum((np.asarray(k, np.float64) / KIN_BIN).astype(np.int64), KIN_NB)
    return np.bincount(b, minlength=KIN_NB + 1).astype(np.int64)


_PA = {}


def PA():
    """p4attr (35c0656d) for the labeller-A segment attributes; it resolves p2b_common / pat from the library copy first on sys.path"""
    if 'm' not in _PA:
        pass
        if str(PA_FILE.parent) not in sys.path: pass
        from gtlib.sg import p4attr                                                                      # noqa: E402
        assert np.allclose(p4attr.SOS6, SOS6, rtol=0, atol=0), 'labeller-A SOS differs'
        _PA['m'] = p4attr
    return _PA['m']


def seg_table(rot, starts, durs):
    """labeller-A attributes of the segments with start < n - 1 (others NaN / 0): dict YD, ns, pk, logpeak, logns1, keep (bool mask over the input)"""
    rot = np.asarray(rot, np.float64); n = len(rot); st = np.asarray(starts, np.int64); du = np.asarray(durs, np.int64)
    keep = (st >= 0) & (st < n - 1) & (du >= 1); S = len(st)
    out = dict(YD=np.full(S, np.nan), ns=np.zeros(S, np.int64), pk=np.full(S, np.nan), logpeak=np.full(S, np.nan), logns1=np.full(S, np.nan), keep=keep)
    if keep.any():
        a = PA().seg_attrs(rot, st[keep], du[keep])
        for k in ('YD', 'ns', 'pk', 'logpeak', 'logns1'): out[k][keep] = a[k]
    return out


# ------------------------------------------------------------------ avatar-camera space
def conv_const():
    pass
    cst = json.load(open(CONV_JSON))['constants']; assert np.all(np.asarray(cst['flips'], float) == 1.0)
    return dict(k_yaw=cst['k_yaw'], s_tr_xyz=cst['s_tr_xyz'], beta_remove_ref=cst['beta_remove_' + _gtpaths.fname('ref_name')], beta_add_macron=cst['beta_add_macron'])


def to_camera(rot, tr, L1ref6, starts, const):
    """render conversion (stiff.convert_avatar == rs_conv / rg_conv knots_ydk + convert), knots = the stream's own starts, centre m = 0"""
    return ST.convert_avatar(np.asarray(rot, np.float64), np.asarray(tr, np.float64), np.asarray(L1ref6, np.float64)[:, :6], starts, const)


# ------------------------------------------------------------------ per-stream sufficient statistics
def stream_j(rot, tr, starts, durs, h_th, want_seg=False):
    """sufficient statistics of one stream (rot [n,3] deg, tr [n,>=2]); starts / durs span-local"""
    rot = np.asarray(rot, np.float64); tr = np.asarray(tr, np.float64); n = len(rot); assert len(tr) == n and n >= 2
    vt = d25(tr[:, :2]); om = d25(rot); o = {}
    o['mom'] = np.r_[n, vt[:, 0].sum(), (vt[:, 0] ** 2).sum(), vt[:, 1].sum(), (vt[:, 1] ** 2).sum()]
    if n >= MIN_BAND:
        bt = sosfiltfilt(SOS_BAND, vt, axis=0); br = sosfiltfilt(SOS_BAND, om, axis=0)
        o['band'] = np.r_[n, (bt ** 2).sum(0), (br ** 2).sum(0)]; o['nshort'] = np.zeros(1)
    else:
        o['band'] = np.zeros(6); o['nshort'] = np.ones(1)
    vy = d25(lowpass6(rot[:, 1])); vx = d25(lowpass6(tr[:, 0]))
    o['rev'] = np.r_[n / FPS, reversals(vy, H_YAW), reversals(vx, h_th)]
    sg = seg_table(rot, starts, durs); ns = sg['ns'][sg['keep']]
    o['ns'] = np.r_[len(ns), (ns >= 2).sum()]
    o['kin'] = hist_kin(kin_speed(rot))
    if want_seg: o['seg'] = sg
    return o


class Acc:
    """per-unit accumulation of stream_j dicts"""
    def __init__(self, units):
        self.units = list(units); self.ix = {u: i for i, u in enumerate(self.units)}; self.S = {}

    def add(self, unit, o):
        u = self.ix[unit]
        for k in KEYS:
            v = np.asarray(o[k])
            if k not in self.S: self.S[k] = np.zeros((len(self.units),) + v.shape, np.int64 if k == 'kin' else np.float64)
            self.S[k][u] += v

    def arrays(self):
        A = dict(self.S); A['units'] = np.asarray(self.units); return A


def save_acc(p, accs):
    """accs {space: Acc} -> npz with keys <space>__<key>"""
    np.savez(p, **{f'{sp}__{k}': v for sp, a in accs.items() for k, v in a.arrays().items()})


def load_acc(p):
    z = np.load(p); out = {}
    for f in z.files:
        sp, k = f.split('__', 1); out.setdefault(sp, {})[k] = z[f]
    return out


# ------------------------------------------------------------------ fitted reference (thresholds)
class Ref:
    def __init__(self, d):
        self.d = {k: np.asarray(v) for k, v in d.items()}
        self.h_th = {sp: float(self.d[f'h_th_{sp}']) for sp in SPACES}

    @staticmethod
    def fit(streams):
        """streams: iterable of (space, rot, tr) REAL fit-split spans -> h_th per space = H_SCALE * sigma(v_th) / sigma(v_yaw) (6 Hz derivatives, pooled)"""
        acc = {sp: np.zeros(5) for sp in SPACES}; nst = {sp: 0 for sp in SPACES}
        for sp, rot, tr in streams:
            vy = d25(lowpass6(np.asarray(rot, np.float64)[:, 1])); vx = d25(lowpass6(np.asarray(tr, np.float64)[:, 0]))
            acc[sp] += np.r_[len(vy), vy.sum(), (vy ** 2).sum(), vx.sum(), (vx ** 2).sum()]; nst[sp] += 1
        d = {}
        for sp in SPACES:
            n, sy, syy, sx, sxx = acc[sp]; sdy = np.sqrt(syy / n - (sy / n) ** 2); sdx = np.sqrt(sxx / n - (sx / n) ** 2)
            d[f'h_th_{sp}'] = H_SCALE * sdx / sdy; d[f'sd_vyaw_{sp}'] = sdy; d[f'sd_vth_{sp}'] = sdx; d[f'n_frames_{sp}'] = n; d[f'n_streams_{sp}'] = nst[sp]
        return Ref(d)

    def save(self, p):
        np.savez(p, **self.d)

    @staticmethod
    def load(p):
        z = np.load(p); return Ref({k: z[k] for k in z.files})


# ------------------------------------------------------------------ evaluation
def boot_matrix(n_units, B=B_DEFAULT, seed=0):
    return ST.boot_matrix(n_units, B, seed)


def summ(x):
    return ST.summ(x)


def _pct_from_hist(H, qs, chunk=100):
    """H [nrow, nb] weighted counts -> percentiles qs (0-100) with linear interpolation inside the bin -> [nrow, len(qs)]"""
    out = np.empty((len(H), len(qs)))
    for a in range(0, len(H), chunk):
        h = H[a:a + chunk]; cw = np.cumsum(h, 1); tot = cw[:, -1:]
        for j, q in enumerate(qs):
            tgt = tot[:, 0] * q / 100.0; b = (cw < tgt[:, None]).sum(1); b = np.minimum(b, h.shape[1] - 1)
            prev = np.where(b > 0, cw[np.arange(len(h)), np.maximum(b - 1, 0)], 0.0); cnt = h[np.arange(len(h)), b]
            frac = np.where(cnt > 0, (tgt - prev) / np.where(cnt > 0, cnt, 1), 0.0)
            out[a:a + chunk, j] = (b + frac) * KIN_BIN
    return out


def item_values(A, W, chunk=100):
    """per-item values for every row of W (W [nrow, n_units] unit weights) -> dict item -> [nrow]"""
    W = np.atleast_2d(np.asarray(W, np.float64)); v = {}
    m = W @ A['mom']; N = m[:, 0]
    v['J1_vh_sd'] = np.sqrt(np.maximum(m[:, 2] / N - (m[:, 1] / N) ** 2, 0)); v['J1_vv_sd'] = np.sqrt(np.maximum(m[:, 4] / N - (m[:, 3] / N) ** 2, 0))
    b = W @ A['band']; nb = b[:, 0]
    v['J1_vh_band'] = b[:, 1] / nb; v['J1_vv_band'] = b[:, 2] / nb
    v['J2_pitch_band'] = b[:, 3] / nb; v['J2_yaw_band'] = b[:, 4] / nb; v['J2_roll_band'] = b[:, 5] / nb
    r = W @ A['rev']; v['J3_yaw_rev'] = r[:, 1] / r[:, 0]; v['J3_th_rev'] = r[:, 2] / r[:, 0]
    s = W @ A['ns']; v['J3_ns2_share'] = s[:, 1] / s[:, 0]
    K = A['kin'].astype(np.float64); P = np.empty((len(W), 2))
    for a in range(0, len(W), chunk): P[a:a + chunk] = _pct_from_hist(W[a:a + chunk] @ K, (50, 90))
    v['J4_kin_p50'] = P[:, 0]; v['J4_kin_p90'] = P[:, 1]
    return v


def ji_from_logratios(lr):
    """lr dict item -> [nrow] -> (JI, JI_grp) arrays"""
    ji = np.mean([np.abs(lr[i]) for i in ITEMS], 0)
    jg = np.mean([np.mean([np.abs(lr[i]) for i in its], 0) for its in GROUPS.values()], 0)
    return ji, jg


def evaluate(Ar, Ag, W, vr=None, vg=None):
    """ratios generated / real per item (same rows of W for both), log ratios, JI, JI_grp; every value an array over the rows of W"""
    vr = item_values(Ar, W) if vr is None else vr; vg = item_values(Ag, W) if vg is None else vg
    ratio = {i: vg[i] / vr[i] for i in ITEMS}; lr = {i: np.log(ratio[i]) for i in ITEMS}; ji, jg = ji_from_logratios(lr)
    return dict(real=vr, gen=vg, ratio=ratio, logratio=lr, JI=ji, JI_grp=jg)


def floor(Ar, rep=FLOOR_REP, seed=FLOOR_SEED):
    """JI_floor: rep random halves of the real units (n // 2 vs the rest), ratio = half A / half B; returns dict(JI_floor = median, values, halves)"""
    U = len(Ar['mom']); rng = np.random.default_rng(seed); vals, valsg, halves, per_item = [], [], [], []
    for _ in range(rep):
        p = rng.permutation(U); a = np.sort(p[:U // 2]); wA = np.zeros(U); wA[a] = 1.0; wB = 1.0 - wA
        vA = item_values(Ar, wA[None]); vB = item_values(Ar, wB[None]); lr = {i: np.log(vA[i] / vB[i]) for i in ITEMS}; ji, jg = ji_from_logratios(lr)
        vals.append(float(ji[0])); valsg.append(float(jg[0])); halves.append(a.tolist()); per_item.append({i: float(lr[i][0]) for i in ITEMS})
    return dict(JI_floor=float(np.median(vals)), JI_grp_floor=float(np.median(valsg)), values=vals, values_grp=valsg, halves=halves,
                per_item_logratio=per_item, rule=f'{rep} x default_rng({seed}).permutation(n_units): first n//2 = A, rest = B; ratio A / B; median')


def report(ev, items=ITEMS):
    """compact summary dict of evaluate() output (point + CI)"""
    S = summ
    return dict(JI=S(ev['JI']), JI_grp=S(ev['JI_grp']), ratio={i: S(ev['ratio'][i]) for i in items}, logratio={i: S(ev['logratio'][i]) for i in items},
                real={i: float(ev['real'][i][0]) for i in items}, gen={i: float(ev['gen'][i][0]) for i in items})


# ------------------------------------------------------------------ self-test (gate G-JCODE, synthetic parts)
def selftest():
    out = {}
    t = np.arange(10 * FPS) / FPS
    v = 3.0 * np.cos(2 * np.pi * 1.0 * t)                           # 10 s at 1 Hz starting and ending near a peak: zero crossings at 0.25, 0.75, ..., 9.75 s
    out['reversal_sine'] = dict(count=reversals(v, H_YAW), expected=20, PASS=bool(reversals(v, H_YAW) == 20))
    v2 = np.r_[np.full(10, 1.0), np.full(10, 0.2), np.full(10, -0.2), np.full(10, 1.0), np.full(5, -0.6)]   # hysteresis: only +1 -> -0.6 counts
    out['reversal_hyst'] = dict(count=reversals(v2, H_YAW), expected=1, PASS=bool(reversals(v2, H_YAW) == 1))
    tt = np.arange(60 * FPS) / FPS
    e_in = np.mean(sosfiltfilt(SOS_BAND, np.sin(2 * np.pi * 4.0 * tt)) ** 2); e_lo = np.mean(sosfiltfilt(SOS_BAND, np.sin(2 * np.pi * 0.5 * tt)) ** 2)
    e_hi = np.mean(sosfiltfilt(SOS_BAND, np.sin(2 * np.pi * 11.0 * tt)) ** 2)
    out['band'] = dict(e_4Hz=float(e_in), e_0p5Hz=float(e_lo), e_11Hz=float(e_hi), PASS=bool(abs(e_in - 0.5) < 0.01 and e_lo < 0.005 and e_hi < 0.01))
    rng = np.random.default_rng(1); x = rng.exponential(15.0, 200000); H = hist_kin(x)[None].astype(float)
    p = _pct_from_hist(H, (50, 90))[0]; q = np.percentile(x, [50, 90])
    out['pct_hist'] = dict(hist=p.tolist(), numpy=q.tolist(), maxdiff=float(np.abs(p - q).max()), PASS=bool(np.abs(p - q).max() <= 0.01))
    out['PASS'] = bool(all(v_['PASS'] for v_ in out.values()))
    return out
