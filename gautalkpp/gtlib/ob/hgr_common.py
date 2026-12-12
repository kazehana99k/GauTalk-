#!/usr/bin/env python3
"""OB_HGR shared code.
"""
from gtlib import paths as _gtpaths
import os, sys, re, json, hashlib, subprocess
from pathlib import Path
import numpy as np

J = Path ( _gtpaths.src('J') )
HG = J / 'ob_hgr'; BUILD = HG / 'build'; CACHE = BUILD / 'cache'
M13 = Path(_gtpaths.src('HDD/.scratch_r91/m13'))
R93C = J / 'ob_base_r1/cache'
CRIT = J / 'OB_HGR_CRITERION.md'
FPS = 25
CLASSES = ['None', 'Nod', 'Shake', 'Tilt', 'Turn', 'Up/Down']          # frame code = index; -1 = invalid / masked
GEST = CLASSES[1:]
FAMILY = {0: 0, 1: 1, 5: 1, 2: 2, 4: 2, 3: 3}                         # none / pitch / yaw / roll


def split_of(u):
    return int(u.split('_')[1]) % 10











def units_0_8():
    us = sorted(p.stem for p in (M13 / 'npz').glob('ob_*.npz') if split_of(p.stem) != 9)
    assert all(split_of(u) <= 8 for u in us)
    return us


# ------------------------------------------------------------------ SO(3)
from scipy.spatial.transform import Rotation as Rot, Slerp                # noqa: E402


def rotvec_deg(R):
    return np.degrees(Rot.from_matrix(R).as_rotvec())


def body_increments(R):
    """w_t = log(R_{t-1}^T R_t) in deg (head-local axes); w_0 = 0."""
    w = np.zeros((len(R), 3))
    if len(R) > 1:
        w[1:] = np.degrees((Rot.from_matrix(R[:-1]).inv() * Rot.from_matrix(R[1:])).as_rotvec())
    return w


def chordal_mean(R):
    U, _, Vt = np.linalg.svd(R.mean(0)); M = U @ Vt
    if np.linalg.det(M) < 0:
        U[:, -1] *= -1; M = U @ Vt
    return M


def karcher_mean(R, iters=50):
    M = chordal_mean(R)
    for _ in range(iters):
        d = Rot.from_matrix(np.einsum('ji,tjk->tik', M, R)).as_rotvec().mean(0)
        M = M @ Rot.from_rotvec(d).as_matrix()
        if np.linalg.norm(d) < 1e-10:
            break
    return M


def kabsch(S, X):
    """S (P,3) reference (centred), X (T,P,3) -> R (T,3,3) with X_c ~ R S, rms residual (T,)."""
    Xc = X - X.mean(1, keepdims=True)
    H = np.einsum('pi,tpj->tij', S, Xc)                         # sum_p s_p x_p^T
    U, _, Vt = np.linalg.svd(H)
    V = np.transpose(Vt, (0, 2, 1)); Ut = np.transpose(U, (0, 2, 1))
    d = np.sign(np.linalg.det(V @ Ut))
    D = np.zeros((len(X), 3, 3)); D[:, 0, 0] = 1; D[:, 1, 1] = 1; D[:, 2, 2] = d
    R = V @ D @ Ut
    res = np.sqrt(((np.einsum('tij,pj->tpi', R, S) - Xc) ** 2).sum(-1).mean(-1))
    return R, res


def fill_rotations(R, ok):
    """slerp over invalid frames between valid neighbours; leading/trailing invalid held."""
    R = R.copy(); idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return R
    if len(idx) >= 2:
        sl = Slerp(idx, Rot.from_matrix(R[idx]))
        inner = np.arange(idx[0], idx[-1] + 1); miss = inner[~ok[inner]]
        if len(miss):
            R[miss] = sl(miss).as_matrix()
    R[:idx[0]] = R[idx[0]]; R[idx[-1] + 1:] = R[idx[-1]]
    return R


def fill_linear(x, ok):
    x = x.copy(); idx = np.flatnonzero(ok)
    if len(idx) == 0:
        return x
    for k in range(x.shape[1]):
        x[:, k] = np.interp(np.arange(len(x)), idx, x[idx, k])
    return x


def shots(ok, w, trans_jump, max_hole=2, rot_cut=8.0, min_len=31):
    """ok (T,) valid; w (T,3) increments over filled rotations; trans_jump (T,) bool.
    returns shot id per frame (-1 = not in a shot). Holes of <= max_hole frames are bridged."""
    T = len(ok); bad = ~ok.copy()
    i = 0
    while i < T:                                                  # holes >= max_hole+1, leading and trailing invalid -> break
        if not ok[i]:
            j = i
            while j < T and not ok[j]:
                j += 1
            if j - i <= max_hole and i > 0 and j < T:
                bad[i:j] = False                                  # bridged
            i = j
        else:
            i += 1
    cut = (np.linalg.norm(w, axis=1) > rot_cut) | trans_jump
    sid = -np.ones(T, np.int64); cur = -1; k = -1; prev_good = False
    for t in range(T):
        if bad[t]:
            prev_good = False; continue
        if not prev_good or cut[t]:
            k += 1
        sid[t] = k; prev_good = True
    for s in np.unique(sid[sid >= 0]):
        m = sid == s
        if m.sum() < min_len:
            sid[m] = -1
    return sid


# ------------------------------------------------------------------ events
def runs(lab):
    """lab (T,) int -> list of (start, end_exclusive, value) for every constant run"""
    if len(lab) == 0:
        return []
    ch = np.flatnonzero(np.diff(lab)) + 1; st = np.r_[0, ch]; en = np.r_[ch, len(lab)]
    return [(int(a), int(b), int(lab[a])) for a, b in zip(st, en)]


def events_from_frames(lab):
    return [(a, b, c) for a, b, c in runs(lab) if c > 0]


def match_counts(gt, det, thr=0.1):
    """paper's event matching (supp. p12) for one video and one class.
    gt, det: lists of (a, b). returns (#det matched, #det, #gt matched, #gt)"""
    if not gt or not det:
        return 0, len(det), 0, len(gt)
    G = np.array(gt); D = np.array(det)
    inter = np.clip(np.minimum(G[:, None, 1], D[None, :, 1]) - np.maximum(G[:, None, 0], D[None, :, 0]), 0, None)
    P = inter / (G[:, 1] - G[:, 0])[:, None]; R = inter / (D[:, 1] - D[:, 0])[None, :]
    F = np.where(P + R > 0, 2 * P * R / np.maximum(P + R, 1e-12), 0)
    ok = F > thr
    return int(ok.any(0).sum()), len(det), int(ok.any(1).sum()), len(gt)


def f1_from(c):
    md, nd, mg, ng = c
    p = md / nd if nd else np.nan; r = mg / ng if ng else np.nan
    if not nd and not ng:
        return np.nan
    if (not nd) or (not ng) or (p + r) == 0:
        return 0.0
    return 2 * p * r / (p + r)


def md5_file(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()
