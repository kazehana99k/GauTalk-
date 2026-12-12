#!/usr/bin/env python3
"""r50 shared layer: paths, persons, pieces, window features of the three groups, arm loaders, classifier helpers.
CPU only (CUDA_VISIBLE_DEVICES=-1, RT_CPU=1); any job wrapper can be used.

Existing code imported read-only and unchanged (never copied):
  pat.lowpass, pat.turning_points ......... ob_base_r1/scripts/pat.py: the paper's low-pass (4th-order Butterworth 3.125 Hz, zero-phase over the
                                             whole stream) and hysteresis turning points (the shake / nod detector of the paper's readouts)
  m2p_common.event_rows ................... M2_PRIOR/scripts/m2p_common.py: E1 velocity-peak tiling of an arbitrary rotation trajectory
                                             (thr=None: self-normalising; the segmentation behind the generator's segment units)
  r41_common.canon_rotvec_deg ............. per-piece canonicalisation of raw baseline outputs (as r49)
Groups (internal name -> name used in the documents):
  AMP    -> 风格的幅度成分            6 features
  NONAMP -> 风格中幅度以外的成分      21 features
  ALL    -> 整体风格                   AMP + NONAMP (27)
  TOT    -> 运动总量（对照）           1 feature (log RMS angular speed of the window)
  EXT    -> 语音配合（次要扩展）       3 features; group NONAMPX = NONAMP + EXT"""
from gtlib import paths as _gtpaths                                                        # 根目录来自命令行（--data_root 等）；收进 gtlib 时由 r50_style/scripts/r50_lib.py 改写
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = os.environ.get('R50_THREADS', '1')
import sys, json, hashlib, pickle, time
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True

J = Path(_gtpaths.src('J')); C50 = J / 'r50_style'; C40 = J / 'r40_multiid'
RT = Path(_gtpaths.src('RT')); D40 = RT / 'r40_multiid'; D48 = RT / 'r48_supp'; D41 = RT / 'r41_cmp'; D42 = RT / 'r42_more'; D30 = RT / 'r30_hdtf'
OUT = C50 / 'out'
from gtlib.ob import pat                                                                                # noqa: E402
from gtlib.metrics import m2p_common as M2                                                                   # noqa: E402
FPS = 25
H_REF = np.load(J / 'ob_base_r1/build' / _gtpaths.fname('ref_hyst')).astype(np.float64)
def fmd5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()

log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)

NAMES = dict(
    AMP=['A_lrms_p', 'A_lrms_y', 'A_lrms_r', 'A_lrng_p', 'A_lrng_y', 'A_lrng_r'],
    NONAMP=['N_esh_p', 'N_esh_y', 'N_rate', 'N_dur25', 'N_dur50', 'N_dur75', 'N_still', 'N_medsp', 'N_rev_p', 'N_rev_y', 'N_ns1', 'N_ns3',
            'N_cang_py', 'N_cang_pr', 'N_cang_yr', 'N_cvel_py', 'N_cvel_pr', 'N_cvel_yr', 'N_pkpos', 'N_pkrat', 'N_fcen'],
    EXT=['X_hit', 'X_lag', 'X_voiced'],
    TOT=['T_lrms'])
ALLF = NAMES['AMP'] + NAMES['NONAMP'] + NAMES['EXT'] + NAMES['TOT']                    # column order of every feature matrix
COLS = {n: i for i, n in enumerate(ALLF)}
GROUPS = dict(AMP=NAMES['AMP'], NONAMP=NAMES['NONAMP'], ALL=NAMES['AMP'] + NAMES['NONAMP'], TOT=NAMES['TOT'], NONAMPX=NAMES['NONAMP'] + NAMES['EXT'])
GROUP_ZH = dict(AMP='风格的幅度成分', NONAMP='风格中幅度以外的成分', ALL='整体风格', TOT='运动总量（对照）', NONAMPX='幅度以外的成分＋语音配合（次要扩展）')
STILL_THR = 0.3          # still frame: angular speed < 0.3 x window RMS angular speed
NS_CAP = 5               # back-and-forth count per tile capped at 5 (== p4attr NS_CAP)
STRESS_Q = 2.0 / 3.0     # stressed word: prominence >= the 2/3 quantile of the window's word prominences (>= 3 words)
HIT_LO, HIT_HI = -5, 10  # salient stroke peak within [onset - 5, onset + 10] frames
LAG_R = 15               # nearest salient stroke peak within +-15 frames
FCEN_HI = 5.0            # spectral centroid over (0, 5] Hz


def persons():
    return sorted(json.load(open(_gtpaths.split_file()))['persons'])


def shard(p):
    d = pickle.load(open(D40 / 'b4' / f'{p}.pkl', 'rb')); assert d['person'] == p
    return d


def pieces(d, role):
    """r40 rule: role pieces with nseg >= 17, shard order (== r40_pose / r40_gen.targets / r41_common.b4)"""
    return [s for s in d['spans'] if s['role'] == role and int(s['nseg']) >= 17]


def words_piece(s):
    """words of the piece's unit (D30/asr_snapped, == r37_sem.words_hdtf source), piece-relative frames; prob >= 0.5 kept.
    -> array [m, 2] (on, off) with on in [0, n)"""
    W = json.load(open(D30 / 'asr_snapped' / f"{s['unit']}.json"))['words']; a = int(s['a']); n = int(s['n']); out = []
    for w in W:
        if float(w.get('prob', 1.0)) < 0.5: continue
        on = int(round(float(w['start']) * FPS)) - a; off = int(round(float(w['end']) * FPS)) - a
        if 0 <= on < n: out.append((on, off))
    return np.asarray(out, np.int64).reshape(-1, 2)


def window_starts(n, W):
    H = W // 2
    return list(range(0, n - W + 1, H)) if n >= W else []


def _fz(r):
    return float(np.arctanh(np.clip(r, -0.999, 0.999))) if np.isfinite(r) else np.nan


def window_feats(x, pa, wd, S0):
    """one window.  x [W, 3] low-passed rotation (deg; pitch, yaw, roll), pa [W, 3] (vad, envelope, onset) of the same frames,
    wd [m, 2] window-relative word (on, off) with on in [0, W).  S0: the fixed reference RMS angular speed (deg/s).
    -> (feature vector in ALLF order, s_w)"""
    W = len(x); sec = W / FPS; f = np.full(len(ALLF), np.nan)
    v = np.diff(x, axis=0) * FPS                                                           # deg/s [W-1, 3]
    e = (v ** 2).sum(0); n1 = len(v); sw = float(np.sqrt(e.sum() / n1))
    # ---- AMP: log RMS angular velocity per axis, log robust range (p95 - p5) per axis
    rng_ = np.percentile(x, 95, axis=0) - np.percentile(x, 5, axis=0)
    f[0:3] = 0.5 * np.log(e / n1 + 1e-12); f[3:6] = np.log(rng_ + 1e-6)
    f[COLS['T_lrms']] = np.log(sw + 1e-12)
    if not sw > 1e-9:
        return f, sw
    # ---- NONAMP
    o = COLS['N_esh_p']; f[o:o + 2] = (e / e.sum())[:2]
    sp = np.sqrt((v ** 2).sum(1)) / sw
    y = (x - x.mean(0)) * (S0 / sw)                                                        # amplitude-normalised angles (RMS speed = S0)
    ev = M2.event_rows(y)                                                                  # E1 tiling, thr=None (window-relative floor and salience)
    rows = sorted(ev['rows'], key=lambda r: r['start']); spd = ev['speed']
    dur = np.array([r['duration'] for r in rows], float) / FPS
    f[COLS['N_rate']] = len(rows) / sec
    f[COLS['N_dur25']], f[COLS['N_dur50']], f[COLS['N_dur75']] = np.percentile(dur, [25, 50, 75])
    f[COLS['N_still']] = float((sp < STILL_THR).mean()); f[COLS['N_medsp']] = float(np.median(sp))
    tp = [pat.turning_points(y[:, k], H_REF[k]) for k in range(3)]
    f[COLS['N_rev_p']] = len(tp[0]) / sec; f[COLS['N_rev_y']] = len(tp[1]) / sec
    ns, pos, rat = [], [], []
    for r in rows:
        a, b = int(r['start']), int(r['end_exclusive'])
        ax = int(np.argmax(np.ptp(y[a:b], axis=0))); t = tp[ax]
        ns.append(min(int(((t > a) & (t < b - 1)).sum()) + 1, NS_CAP))
        pos.append((int(r['stroke_frame']) - a) / max(b - a - 1, 1))
        m = float(spd[a + 1:b].mean()) if b - a > 1 else 0.0
        rat.append(float(r['speed_peak']) / m if m > 1e-12 else np.nan)
    ns = np.asarray(ns)
    f[COLS['N_ns1']] = float((ns == 1).mean()); f[COLS['N_ns3']] = float((ns >= 3).mean())
    with np.errstate(invalid='ignore', divide='ignore'):
        ca = np.corrcoef(x.T); cv = np.corrcoef(v.T)
    for i, (j, k) in enumerate(((0, 1), (0, 2), (1, 2))):
        f[COLS['N_cang_py'] + i] = _fz(ca[j, k]); f[COLS['N_cvel_py'] + i] = _fz(cv[j, k])
    f[COLS['N_pkpos']] = float(np.mean(pos)); f[COLS['N_pkrat']] = float(np.nanmean(rat)) if np.isfinite(rat).any() else np.nan
    hw = np.hanning(n1)[:, None]; P = (np.abs(np.fft.rfft((v - v.mean(0)) * hw, axis=0)) ** 2).sum(1); fr = np.fft.rfftfreq(n1, 1.0 / FPS)
    mk = (fr > 0) & (fr <= FCEN_HI); f[COLS['N_fcen']] = float((fr[mk] * P[mk]).sum() / P[mk].sum()) if P[mk].sum() > 0 else np.nan
    # ---- EXT (speech coordination; timing only)
    st = np.array([int(r['stroke_frame']) for r in rows if r['salient']], np.int64)
    if len(st):
        f[COLS['X_voiced']] = float((pa[st, 0] > 0.5).mean())
    if len(wd) >= 3:
        prom = np.array([pa[on:min(max(off, on + 1), W), 1].max() for on, off in wd])
        sel = wd[prom >= np.quantile(prom, STRESS_Q), 0]
        if len(sel):
            hit, lag = [], []
            for on in sel:
                dd = st - on
                hit.append(bool(((dd >= HIT_LO) & (dd <= HIT_HI)).any()))
                c = dd[np.abs(dd) <= LAG_R]
                if len(c): lag.append(float(c[np.argmin(np.abs(c))]) / FPS)
            f[COLS['X_hit']] = float(np.mean(hit)); f[COLS['X_lag']] = float(np.median(lag)) if lag else np.nan
    return f, sw


def stream_feats(rot, pa, wd, W, S0):
    """one piece of one stream: low-pass over the whole piece (paper statement), windows of W frames, hop W/2, inside the piece.
    -> (F [nw, len(ALLF)], sw [nw], starts [nw])"""
    lp = pat.lowpass(np.asarray(rot, np.float64)); st = window_starts(len(lp), W)
    F = np.full((len(st), len(ALLF)), np.nan); SW = np.zeros(len(st))
    for i, s in enumerate(st):
        w = wd[(wd[:, 0] >= s) & (wd[:, 0] < s + W)] - s if len(wd) else wd
        F[i], SW[i] = window_feats(lp[s:s + W], np.asarray(pa[s:s + W], np.float64), w, S0)
    return F, SW, np.asarray(st, np.int64)


def stream_sw(rot, W):
    """s_w only (for the reference speed S0): same low-pass and windows"""
    lp = pat.lowpass(np.asarray(rot, np.float64)); out = []
    for s in window_starts(len(lp), W):
        v = np.diff(lp[s:s + W], axis=0) * FPS; out.append(float(np.sqrt((v ** 2).sum(1).mean())))
    return out


# ------------------------------------------------------------------ generated arms (all on the person's TEST pieces, r40 order)
R40_ARMS = ('FTSF', 'PT', 'SC')                     # r40 GPU streams (D40/gen/<P>/<arm>.npz)
R48_ARMS = ('C_OL', 'C_PT', 'C_CLF')                 # r48 analysis C CPU streams (D48/gen/<P>/<arm>.npz)
R41_METHODS = ('audio2head', 'sadtalker', 'dpt', 'diffsheg', 'dawn', 'aniportrait', 'kdtalker', 'ditto', 'unils')


def r42_methods():
    return [m for m, v in json.load(open(J / 'r42_more/out/METHODS_R42.json')).items() if v['tier'] == 'P']


def genfail40():
    return json.load(open(C40 / 'out/GENFAIL_R40.json'))['fail']


def arm_file(p, arm):
    if arm in R40_ARMS: return D40 / 'gen' / p / f'{arm}.npz'
    if arm in R48_ARMS: return D48 / 'gen' / p / f'{arm}.npz'
    if arm.startswith('r41:'): return D41 / 'base' / p / f"{arm[4:]}.npz"
    if arm.startswith('r42:'): return D42 / 'base' / p / f"{arm[4:]}.npz"
    raise KeyError(arm)


def arm_list(p):
    """every arm with a stream for person p (GEN-FAIL arms absent)"""
    gf = genfail40().get(p, []); out = []
    for a in R40_ARMS + R48_ARMS:
        if a in gf: continue
        out.append(a)
    for m in R41_METHODS:
        if (D41 / 'base' / p / f'{m}.npz').exists() and not (D41 / 'base' / p / f'{m}.fail.json').exists(): out.append(f'r41:{m}')
    for m in r42_methods():
        if (D42 / 'base' / p / f'{m}.npz').exists(): out.append(f'r42:{m}')
    return out


_K41 = None


def _k41():
    global _K41
    if _K41 is None:
        from gtlib.metrics import r41_common as K; _K41 = K
    return _K41


def load_arm(p, arm, te_n):
    """-> rot [S, sum T, 3] float64 aligned to the TEST pieces (lengths te_n), stream seed ids [S], files read.
    r40 / r48: rot as stored (== r40_pose.gen_arm).  r41: per-piece canonical cache D41/canon (src_md5 must equal the raw file, == r49 base41).
    r42: raw rot_raw canonicalised per piece with r41_common.canon_rotvec_deg."""
    f = arm_file(p, arm); z = np.load(f)
    if arm in R40_ARMS + R48_ARMS:
        assert [int(t) for t in z['T']] == list(te_n), (p, arm, list(z['T']), te_n)
        rot = z['rot'].astype(np.float64); nd = int(z['nd']); return rot, np.arange(len(rot)) // nd, [str(f)]
    pn = [int(t) for t in z['piece_n']]; assert pn == list(te_n), (p, arm, pn, te_n)
    if arm.startswith('r41:'):
        cf = D41 / 'canon' / p / f"{arm[4:]}.npz"; c = np.load(cf); assert str(c['src_md5']) == fmd5(f), ('r41 canon cache stale', p, arm)
        return c['rot'].astype(np.float64), np.asarray(z['seeds'], int), [str(f), str(cf)]
    K = _k41(); R = z['rot_raw'].astype(np.float64); o = np.r_[0, np.cumsum(pn)]; out = np.zeros_like(R)
    for s in range(len(R)):
        for i in range(len(pn)): out[s, o[i]:o[i + 1]] = K.canon_rotvec_deg(R[s, o[i]:o[i + 1]])
    return out, np.asarray(z['seeds'], int), [str(f)]


# ------------------------------------------------------------------ classifier and scores
def fit_lr(X, y, C):
    from sklearn.linear_model import LogisticRegression
    clf = LogisticRegression(C=C, class_weight='balanced', max_iter=20000, tol=1e-7)
    clf.fit(X, y); assert list(clf.classes_) == list(range(int(y.max()) + 1)), clf.classes_
    return clf


def ranks_of(P, y):
    """rank of the true class (1 = most probable; ties counted pessimistically: rank = 1 + #classes with p >= p_true other than itself)"""
    pt = P[np.arange(len(y)), y]; return (P >= pt[:, None]).sum(1)


def impute_std(Xtr_all, cols):
    """NaN -> pooled training mean (all ft_tr windows), then z with the pooled training mean / SD; returns a function"""
    X = Xtr_all[:, cols]; mu = np.nanmean(X, 0); Xi = np.where(np.isfinite(X), X, mu); sd = Xi.std(0); sd = np.where(sd > 1e-12, sd, 1.0)
    def tf(Z):
        Z = Z[:, cols]; Z = np.where(np.isfinite(Z), Z, mu); return (Z - mu) / sd
    return tf, mu, sd


def harmonic(n):
    return float(sum(1.0 / k for k in range(1, n + 1)))
