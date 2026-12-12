#!/usr/bin/env python3
"""OB_BASE_R2 STEP SCORE shared scoring helpers.  Imported by the step-score scripts (not by the evaluator, which is a
separate re-implementation).  No data access at import time beyond evr2_common.
Contents:
  ruler(rot)          labeller A on one stream (criterion 9): incr (copied, F7) -> hgr_rules.label_video(incr, zeros(n)) (one shot per span),
                      Up/Down split by sign of rot_pitch(b-1) - rot_pitch(a) of the INPUT trajectory (>0 = down 6, else up 5), half-cycle count =
                      len(hgr_rules.strokes(th, v, primary axis, a, b)) on the labeller's own th = integrate(incr, shot), v = velocity(th, shot)
                      over the EVENT frames [a, b) (events = constant runs of the split frame labels); bins {<=1 -> 1, 2 -> 2, >=3 -> 3}
  cell codes          0 none; 1 + 3 * (class - 1) + (bin - 1) for classes 1 nod, 2 shake, 3 tilt, 4 turn, 5 up, 6 down -> 19 cells
  contexts(...)       C0-C5 frame masks of one val span (criterion 9; pinned details in protocol_score.json)
  feat / es_terms     P1 features [YD, nod, shake, log(1 + path)] and energy-score terms (fair = U statistic, RF2; V version descriptive)
  permv               RF3(a) marginal pairing (copy of the permv rule)
  boot helpers        video-clustered weights OC.boot_weights(vid, 2000, seed 0) with row 0 = point estimate (all weights 1)"""
import sys, itertools
from pathlib import Path
import numpy as np
pass
from gtlib.ob import evr2_common as E                                                                    # noqa: E402  (read-only import)
from gtlib.ob.evr2_common import OC, RL, HC, pat                                                    # noqa: E402

NCELL = 19
CTX_NAMES = ['C0_global', 'C1_pause', 'C2_phrase_initial', 'C3_phrase_final', 'C4_stress', 'C5_NEG']
GEST = (1, 2, 3, 4, 5, 6)
GEST_NAMES = {1: 'nod', 2: 'shake', 3: 'tilt', 4: 'turn', 5: 'up', 6: 'down'}
PRIM = dict(E.PRIM)                                                       # nod/up/down 0 (pitch), shake/turn 1 (yaw), tilt 2 (roll)


# ------------------------------------------------------------------ ruler (labeller A)
def split_ud(lab, rot):
    """labeller frame codes (0..5, -1 -> 0) -> 0..6: Up/Down runs split by sign of rot[b-1, 0] - rot[a, 0] (> 0 = pitch increases = down 6)"""
    lab = np.where(np.asarray(lab) < 0, 0, np.asarray(lab)).astype(np.int64); out = lab.copy()
    for a, b, c in HC.runs(lab):
        if c == 5:
            out[a:b] = 6 if (rot[b - 1, 0] - rot[a, 0]) > 0 else 5
    return out


def hc_bin(k):
    return 1 if k <= 1 else (2 if k == 2 else 3)


def ruler(rot):
    """rot [n,3] float64 rotvec deg (pitch +down, yaw, roll) of ONE span -> dict(lab int8 [n] 0..6, hc int8 [n] 0..3, lab0 int8 [n] raw labeller
    codes, ev list of (a, b, cls, n_strokes))"""
    rot = np.asarray(rot, np.float64); n = len(rot); shot = np.zeros(n, np.int64); w = E.incr(rot)
    lab0, _ = RL.label_video(w, shot); assert (lab0 >= 0).all(), 'one shot per span: no invalid frame expected'
    lab = split_ud(lab0, rot)
    th = RL.integrate(w, shot); v = RL.velocity(th, shot)
    hc = np.zeros(n, np.int8); ev = []
    for a, b, c in HC.runs(lab):
        if c > 0:
            k = len(RL.strokes(th, v, PRIM[c], a, b)); hc[a:b] = hc_bin(k); ev.append((a, b, c, k))
    return dict(lab=lab.astype(np.int8), hc=hc, lab0=np.asarray(lab0, np.int8), ev=ev)


def cells(lab, hc):
    lab = np.asarray(lab, np.int64); hc = np.asarray(hc, np.int64)
    return np.where(lab == 0, 0, 1 + 3 * (lab - 1) + (np.maximum(hc, 1) - 1)).astype(np.int64)


def events(lab):
    """{class: [(a, b), ...]} for gesture classes 1..6 = constant runs of the frame labels"""
    out = {c: [] for c in GEST}
    for a, b, c in HC.runs(np.asarray(lab, np.int64)):
        if c > 0: out[int(c)].append((a, b))
    return out


def match_micro(lab_real, lab_gen):
    """criterion P2a: per class hgr_common.match_counts(real events, generated events, F > 0.1), summed over the 6 classes -> int[4]
    (#gen matched, #gen, #real matched, #real)"""
    er, eg = events(lab_real), events(lab_gen); c = np.zeros(4, np.int64)
    for k in GEST: c += np.asarray(HC.match_counts(er[k], eg[k]), np.int64)
    return c


def match_micro_1to1(lab_real, lab_gen, thr=0.1):
    """audit A I4 sensitivity (descriptive): one-to-one greedy matching by F descending (F > thr), micro over 6 classes"""
    er, eg = events(lab_real), events(lab_gen); c = np.zeros(4, np.int64)
    for k in GEST:
        G, Dd = er[k], eg[k]; c[1] += len(Dd); c[3] += len(G)
        if not G or not Dd: continue
        Ga = np.array(G); Da = np.array(Dd)
        inter = np.clip(np.minimum(Ga[:, None, 1], Da[None, :, 1]) - np.maximum(Ga[:, None, 0], Da[None, :, 0]), 0, None)
        P = inter / (Ga[:, 1] - Ga[:, 0])[:, None]; R = inter / (Da[:, 1] - Da[:, 0])[None, :]
        F = np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-12), 0)
        used_g = set(); used_d = set(); m = 0
        for idx in np.argsort(-F, axis=None, kind='stable'):
            i, j = np.unravel_index(idx, F.shape)
            if F[i, j] <= thr: break
            if i in used_g or j in used_d: continue
            used_g.add(i); used_d.add(j); m += 1
        c[0] += m; c[2] += m
    return c


def f1_vec(C):
    """C [..., 4] (md, nd, mg, ng) -> F1 (precision md/nd, recall mg/ng); 0 if p + r == 0"""
    C = np.asarray(C, float); p = C[..., 0] / np.maximum(C[..., 1], 1e-300); r = C[..., 2] / np.maximum(C[..., 3], 1e-300)
    return np.where(p + r > 0, 2 * p * r / np.maximum(p + r, 1e-300), 0.0)


# ------------------------------------------------------------------ contexts
def stress_frames(sp):
    """R1 G7 stress / onset events (obr_score_ana PIECE): work/events_ob/<unit>.npz sp_prom@1_t[sp_prom@1_g], span-local, 0 <= t < n"""
    n = sp['n']; e = np.load(OC.J / 'work/events_ob' / f"{sp['unit']}.npz"); t = e['sp_prom@1_t'][e['sp_prom@1_g']]
    Sx = np.sort(np.round(t * 25).astype(int) - sp['a']); return Sx[(Sx >= 0) & (Sx < n)]


def contexts(D, j, rows):
    """[6, n] bool masks of span j (C0..C5), rows = OC.rows_for row dicts of this span (l4c.word_table)"""
    sp = D.spans[j]; n = sp['n']; M = np.zeros((6, n), bool); M[0] = True
    W = [w for w in OC.span_words(sp) if w[4] >= 0.5]                     # l4c.word_table words (prob >= 0.5), list (time) order
    for k in range(len(W) - 1):
        off, on = int(W[k][2]), int(W[k + 1][1])
        if on - off >= 7.5: M[1, max(off, 0):min(on, n)] = True
    for r in rows:
        if r['strat'][2] == 0: M[2, r['w0']:r['w1']] = True
        if r['strat'][2] == 2: M[3, r['w0']:r['w1']] = True
        if r['label'] == 'NEG': M[5, r['w0']:r['w1']] = True
    for t in stress_frames(sp): M[4, max(t - 12, 0):min(t + 13, n)] = True
    return M


def cell_counts(cellv, M):
    """cellv [n] cell codes, M [6, n] masks -> [6, 19] frame counts"""
    out = np.zeros((6, NCELL), np.int64)
    for c in range(6): out[c] = np.bincount(cellv[M[c]], minlength=NCELL)
    return out


def js_rows(P, Q):
    """JS divergence (natural log) between rows of P and Q ([..., K] non-negative counts or weights; normalised here); 0 log 0 = 0"""
    P = np.asarray(P, float); Q = np.asarray(Q, float)
    P = P / P.sum(-1, keepdims=True); Q = Q / Q.sum(-1, keepdims=True); Mx = 0.5 * (P + Q)
    kl = lambda A: np.where(A > 0, A * np.log(np.where(A > 0, A, 1.0) / np.where(Mx > 0, Mx, 1.0)), 0.0).sum(-1)
    return 0.5 * kl(P) + 0.5 * kl(Q)


# ------------------------------------------------------------------ energy score (P1, RF2, RF3, G6b)
def feat(X):
    """X [..., 4] = (shake, nod, yd, path) (OC.stats_of order) -> [YD, nod, shake, log(1 + path)]"""
    X = np.asarray(X, np.float64); return np.stack([X[..., 2], X[..., 1], X[..., 0], np.log1p(X[..., 3])], -1)


def es_terms(G, z):
    """G [M, N, d], z [N, d] -> t1 [N] = mean_m |g_m - z|, Dbar [N] = mean over unordered pairs m < m' of |g_m - g_m'|"""
    G = np.asarray(G, np.float64); M = len(G); t1 = np.linalg.norm(G - z[None], axis=-1).mean(0)
    pd = np.zeros(len(z)); k = 0
    for a, b in itertools.combinations(range(M), 2): pd += np.linalg.norm(G[a] - G[b], axis=-1); k += 1
    return t1, pd / k


def es_fair(G, z):
    t1, Db = es_terms(G, z); return t1 - 0.5 * Db


def es_V(G, z):
    M = len(G); t1, Db = es_terms(G, z); return t1 - ((M - 1) / (2 * M)) * Db


def permv(vid, wl):
    """RF3(a): within (same video, identical window length w1 - w0) groups, circular shift by len(group)//2; groups < 2 rows unchanged"""
    vid = np.asarray(vid); wl = np.asarray(wl); perm = np.arange(len(vid))
    for v_ in np.unique(vid):
        for L_ in np.unique(wl):
            g = np.flatnonzero((vid == v_) & (wl == L_))
            if len(g) >= 2: perm[g] = np.roll(g, len(g) // 2)
    return perm


# ------------------------------------------------------------------ bootstrap
class Boot:
    """video-clustered bootstrap shared by all metrics: OC.boot_weights(vid_rows, 2000, seed 0); W1 row 0 = point estimate"""
    def __init__(self, vid_rows, B=2000):
        self.U, BW = OC.boot_weights(vid_rows, B=B, seed=0); self.B = B
        self.W1 = np.vstack([np.ones((1, len(self.U))), BW]); self.vix_rows = np.searchsorted(self.U, vid_rows)
        self.nv_rows = np.bincount(self.vix_rows, minlength=len(self.U)).astype(float)

    def vix(self, vids):
        v = np.searchsorted(self.U, vids); assert np.array_equal(self.U[v], np.asarray(vids)); return v

    def row_mean(self, x):
        """per-row values x [N] -> [1 + B] weighted row means (point = plain row mean)"""
        s = np.bincount(self.vix_rows, weights=np.asarray(x, float), minlength=len(self.U)); return (self.W1 @ s) / (self.W1 @ self.nv_rows)

    @staticmethod
    def summ(bs, pt=None):
        bs = np.asarray(bs, float); pt = bs[0] if pt is None else pt; b = bs[1:]; b = b[np.isfinite(b)]
        return dict(est=float(pt), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [None, None],
                    se=float(np.std(b, ddof=1)) if len(b) > 1 else None)

    @staticmethod
    def p_one_sided(bs, success_sign):
        """success_sign +1: success = stat > 0 (unfavourable resample: <= 0); -1: success = stat < 0 (unfavourable: >= 0)"""
        b = np.asarray(bs, float)[1:]
        bad = (b <= 0).sum() if success_sign > 0 else (b >= 0).sum()
        return float((1 + bad) / (len(b) + 1))


def holm(pvals, alpha=0.05):
    """Holm step-down; pvals dict name -> p -> dict name -> (rejected, threshold used)"""
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); out = {}; stop = False
    for i, (k, p) in enumerate(items):
        thr = alpha / (m - i)
        if stop or p > thr: stop = True; out[k] = dict(p=p, holm_threshold=thr, reject=False)
        else: out[k] = dict(p=p, holm_threshold=thr, reject=True)
    return out
