#!/usr/bin/env python3
"""STEP 3C-BUILD core.  Pure functions, byte-identical in
p3clib (main, split 7) and cvclib (4-fold CV); they import whichever p3_common / p2c_lib / p3b_core copy is first on sys.path.
  ContLib(lib, lib_dur, meta, cal)   per (library, decode calibration): alpha_d-scaled detail knots g = q' - tau F of every library path [n, NP, 3],
                                     per-cell caches (K0 keys, key norms, e_m float64, g), library entry sd (sd_v, sd_a per axis; own F, own duration, x s_ax)
  paths_cont(...)                    (S1) sequential retrieval over token steps: score = base (KYDK.query_xr arithmetic) + w_c * cont, argmin in the (class, bk) cell;
                                     cont = ||(v_in - v_out) / sd_v|| + ||(a_in - a_out) / sd_a|| with v_out / a_out from the ALREADY REALISED trajectory R
                                     (alpha_d + s_ax, before S2) and v_in / a_in from the candidate's own realised entry frames.  Returns co, ix, R, diag.
  seg_realise(...)                   one token of p2c_lib.rot_from_alpha (OC.rot_from when alpha 1) + p3b_core.apply_sax, frame by frame (exact mirror)
  hermite_blend(r, starts, k)        (S2) cubic Hermite pieces [J-kA, J] and [J, J+kB] at every junction J; segment starts / net displacements unchanged
  check_blend(r, out, starts, k)     invariants of S2 (bit-exact starts, net displacement, first / last frame, frames outside the windows; no frame written twice)"""
import numpy as np
from gtlib.core import p3_common as P3
C = P3.C; OC = C.OC
from gtlib.core import p3b_core as B3                                                                      # noqa: E402  (asserts SG_PHASE3B_ADDENDUM d75232fd)
CRIT = C.J / 'SG_PHASE3C_CRITERION.md'; CRIT_MD5 = 'c8604aa9b52390e088233986ffdc031d'
pass
PARENTS = {'SG_PHASE3B_ADDENDUM.md': 'd75232fdc0af017da9905e8dcdfff49f', 'SG_PHASE3_SEM_ADDENDUM.md': '5544f46298113c4eae820a8ddb3fdd1b',
           'SG_PHASE3_CRITERION.md': 'c3e729593a856112b9d52d1c04393137', 'SG_PHASE2C_ERRATUM1.md': '207ad01a19bff17880af054aa8c26a3b',
           'SG_PHASE2B_CRITERION.md': '7dbd5d484c510d172d81bbb81e963174', 'SG_PHASE2_CLAR1.md': '0b7b4f1a1dc2701aaf313768c7326e7d',
           'SG_PHASE2_CRITERION.md': '3cd7f981b50a7aaedb9b1847fbe46dec'}
for _f, _m in PARENTS.items():
    pass
NJ = 3                                                                                     # candidate entry frames 0, 1, 2


def lib_durations(linfo):
    """integer duration of every library row (same order as KYDK.LF: obr_common.library concatenates D.segs(j) over the library span ids)"""
    D = C.data(); return np.asarray(D.S['dur'])[np.asarray(linfo['rows'])].astype(np.int64)


def interp_w(d, NP):
    """np.interp weights of tau_j = min(j / d, 1), j = 0..NJ-1, on NP equally spaced knots: (tau, i, f) each [..., NJ]"""
    d = np.asarray(d, np.float64)[..., None]; tau = np.minimum(np.arange(NJ) / d, 1.0)
    pos = tau * (NP - 1); i = np.minimum(np.floor(pos).astype(np.int64), NP - 2); f = pos - i
    return tau, i, f


class ContLib:
    def __init__(self, lib, lib_dur, meta, cal):
        self.lib = lib; self.cal = cal; self.alpha = float(cal.alpha_d); self.s = np.asarray(cal.s_ax, np.float64); assert self.s.shape == (3,)
        self.pm = np.asarray(meta['pm'], float); self.pv = np.asarray(meta['pv'], float); self.NP = int(meta['npath']); self.tk = np.linspace(0, 1, self.NP)
        res = (self.pm[None] + np.asarray(lib.LF[:, 6:22], np.float64) @ self.pv).reshape(len(lib.LF), self.NP, 3)
        if self.alpha == 1.0: g = res                                                      # q' = q = tau F + res
        else:
            lin = res[:, :1] + self.tk[None, :, None] * (res[:, -1:] - res[:, :1])         # q - lin is independent of F
            g = lin + self.alpha * (res - lin)
        self.g = g
        d = np.asarray(lib_dur, np.float64); assert d.shape == (len(lib.LF),) and d.min() >= 1
        x = self.entry_lib(np.asarray(lib.LF[:, :3], np.float64), d, np.arange(len(lib.LF)))
        v = self.s * (x[:, 1] - x[:, 0]); a = self.s * (x[:, 2] - 2 * x[:, 1] + x[:, 0])
        self.sd_v = v.std(0); self.sd_a = a.std(0)
        assert np.all(np.isfinite(self.sd_v)) and np.all(self.sd_v > 0) and np.all(np.isfinite(self.sd_a)) and np.all(self.sd_a > 0)
        self.lib_stats = dict(n=int(len(d)), sd_v=self.sd_v.tolist(), sd_a=self.sd_a.tolist(), mean_v=v.mean(0).tolist(), mean_a=a.mean(0).tolist(),
                              alpha_d=self.alpha, s_ax=self.s.tolist(), lib_dur_pct=np.percentile(d, [0, 50, 100]).tolist())
        self._cell = {}

    def entry_lib(self, F, d, rows):
        """entry frames x_j - P0 (j = 0..2) of library rows realised with displacement F [n, 3] and duration d [n] (before s_ax): [n, NJ, 3]"""
        tau, i, f = interp_w(d, self.NP); g = self.g[rows]; r_ = np.arange(len(rows))[:, None]
        G = (1 - f)[..., None] * g[r_, i] + f[..., None] * g[r_, i + 1]
        return tau[..., None] * F[:, None, :] + G

    def cell(self, c):
        if c not in self._cell:
            lib = self.lib; m = lib.members[c]; km = lib.K0(np.asarray(lib.LF[m], np.float64))
            self._cell[c] = dict(m=m, km=km, kmsq=(km * km).sum(1), EMm=None if lib.EM is None else lib.EM[m].astype(np.float64), g=self.g[m])
        return self._cell[c]


def seg_realise(traj, k, T, Dd, P0, Fi, co, cl, B):
    """write token k of one stream into traj (float64 [n, 3], NaN = not realised): the loop body of p2c_lib.rot_from_alpha (OC.rot_from for alpha 1) and the
    per-axis formula of p3b_core.apply_sax on the written frames (axes with s_ax == 1 untouched).  E(c 1) is a no-op.  Returns (s, e) written frames."""
    n = len(traj); t00 = T[0]; s = int(T[k] - t00); d = int(Dd[k])
    if s >= n: return s, s
    Fk = np.asarray(Fi[k, :3], float)[None]                                                 # == Fi[k, None, :3] of the float64 copy in rot_from_alpha
    res = (cl.pm + co[k] @ cl.pv).reshape(cl.NP, 3); q = cl.tk[:, None] * Fk + res
    if cl.alpha != 1.0:
        lin = q[:1] + cl.tk[:, None] * (q[-1:] - q[:1]); q = lin + cl.alpha * (q - lin)
    tau = np.linspace(0, 1, d + 1)[:-1]; e = min(s + d, n)
    x = np.asarray(P0[k, :3], float) + np.stack([np.interp(tau, cl.tk, q[:, j]) for j in range(3)], 1)[:e - s]
    for a in range(3):
        if cl.s[a] != 1.0: x[:, a] = B[s:e, a] + cl.s[a] * (x[:, a] - B[s:e, a])
    traj[s:e] = x
    return s, e


def paths_cont(cl, Fi, dr, bk, valid, w, Q, tt, du, P0, nfr, bases, wc):
    """(S1) Fi [B, S, 26] raw fine, dr / bk [B, S], valid [B, S] (prefix per stream), w = XR / own weight, Q [B, S, 192] query (e_s or e_hat; None if w == 0),
    tt / du [B, S] token start / duration (frames, t_0 = 0), P0 [B, S, >=3], nfr [B] span length of the stream, bases [B] slow layer B [n_b, 3] (float64),
    wc continuity weight.  Returns co [B, S, 16] (Fi dtype), ix [B, S] (-1 = not queried), R [B] realised trajectories (alpha_d + s_ax, before S2), diag."""
    lib = cl.lib; Bn, S = dr.shape; NP = cl.NP; s_ax = cl.s; oms = 1.0 - s_ax; wc = float(wc); w = float(w)
    assert w == 0 or Q is not None
    ix = np.full((Bn, S), -1, np.int64); co = np.zeros(Fi.shape[:2] + (16,), Fi.dtype); nfr = np.asarray(nfr, np.int64)
    R = [np.full((int(nfr[b]), 3), np.nan) for b in range(Bn)]
    cost_pick = np.full((Bn, S), np.nan); cost_base = np.full((Bn, S), np.nan); gap = np.full((Bn, S), np.nan); changed = np.zeros((Bn, S), bool)
    for k in range(S):
        act = np.flatnonzero(valid[:, k])
        if not len(act): continue
        assert k == 0 or valid[act, k - 1].all(), 'valid must be a prefix per stream'
        s_ = tt[act, k].astype(np.int64); d_ = du[act, k].astype(np.int64); n_ = nfr[act]; assert (s_ < n_).all() and (d_ >= 1).all()
        jj = np.minimum(np.arange(NJ)[None], (d_ - 1)[:, None]); bi = np.minimum(s_[:, None] + jj, (n_ - 1)[:, None])   # own segment frames only
        Bj = np.stack([bases[b][bi[r]] for r, b in enumerate(act)])
        dB1 = Bj[:, 1] - Bj[:, 0]; dB2 = Bj[:, 2] - 2 * Bj[:, 1] + Bj[:, 0]
        vout = np.zeros((len(act), 3)); aout = np.zeros((len(act), 3))
        if k > 0 and wc != 0:
            for r, b in enumerate(act):
                s = int(s_[r]); Rb = R[b]; ip = ix[b, k - 1]
                xe = np.asarray(P0[b, k - 1, :3], np.float64) + np.asarray(Fi[b, k - 1, :3], np.float64) + cl.g[ip, -1]   # previous segment end (tau 1)
                Bs = bases[b][min(s, int(n_[r]) - 1)]; xe = Bs + s_ax * (xe - Bs)
                r1 = Rb[s - 1]; r2 = Rb[max(s - 2, 0)]; assert np.isfinite(r1).all() and np.isfinite(r2).all(), 'continuity needs the realised past'
                vout[r] = xe - r1; aout[r] = xe - 2 * r1 + r2
        ck = dr[act, k].astype(np.int64) * 5 + bk[act, k].astype(np.int64)
        for key in np.unique(ck):
            rr = np.flatnonzero(ck == key); sel = act[rr]; d0, b0 = divmod(int(key), 5)
            c, fb = lib.cell_of(d0, b0); lib.n_query += len(sel); lib.n_fallback += len(sel) * int(fb)
            cc = cl.cell(c); m = cc['m']; km = cc['km']
            kq = lib.K0(np.asarray(Fi[sel, k, :26], np.float64)); base = np.empty((len(sel), len(m)))
            for a0 in range(0, len(sel), 512):                                            # == KYDK.query_xr arithmetic (512-row blocks)
                q = kq[a0:a0 + 512]; d2 = (q * q).sum(1)[:, None] + cc['kmsq'][None] - 2 * q @ km.T
                dk = np.sqrt(np.maximum(d2, 0))
                if w != 0:
                    cs = (np.asarray(Q[sel[a0:a0 + 512], k], np.float64) @ cc['EMm'].T) / 3.0; base[a0:a0 + 512] = dk + w * (1.0 - cs)
                else:
                    base[a0:a0 + 512] = dk
            if wc != 0 and k > 0:
                cost = np.empty_like(base); dq = d_[rr]; Fq = np.asarray(Fi[sel, k, :3], np.float64); tau, ii, ff = interp_w(dq, NP); gm = cc['g']
                for dv in np.unique(dq):
                    qq = np.flatnonzero(dq == dv); t_, i_, f_ = tau[qq[0]], ii[qq[0]], ff[qq[0]]
                    G = (1 - f_)[None, :, None] * gm[:, i_] + f_[None, :, None] * gm[:, i_ + 1]                       # [nm, NJ, 3]
                    dG1 = G[:, 1] - G[:, 0]; dG2 = G[:, 2] - 2 * G[:, 1] + G[:, 0]
                    lin1 = (t_[1] - t_[0]) * Fq[qq]; lin2 = (t_[2] - 2 * t_[1] + t_[0]) * Fq[qq]
                    vin = oms * dB1[rr[qq]][:, None] + s_ax * (dG1[None] + lin1[:, None])                              # [nq, nm, 3]
                    ain = oms * dB2[rr[qq]][:, None] + s_ax * (dG2[None] + lin2[:, None])
                    ev = (vin - vout[rr[qq]][:, None]) / cl.sd_v; ea = (ain - aout[rr[qq]][:, None]) / cl.sd_a
                    cost[qq] = np.sqrt((ev ** 2).sum(2)) + np.sqrt((ea ** 2).sum(2))
                sc = base + wc * cost
            else:
                cost = None; sc = base
            pick = np.argmin(sc, 1); ix[sel, k] = m[pick]
            if cost is not None:
                p0 = np.argmin(base, 1); ar = np.arange(len(sel)); changed[sel, k] = pick != p0
                cost_pick[sel, k] = cost[ar, pick]; cost_base[sel, k] = cost[ar, p0]; gap[sel, k] = base[ar, pick] - base[ar, p0]
        co[act, k] = lib.LF[ix[act, k], 6:22]
        for b in act: seg_realise(R[b], k, tt[b], du[b], P0[b], Fi[b], co[b], cl, bases[b])
    q = valid & np.isfinite(cost_pick)
    pct = lambda x: np.percentile(x, [50, 90, 95, 99]).tolist() if len(x) else None
    diag = dict(wc=wc, n_tokens=int(valid.sum()), n_with_cost=int(q.sum()), share_changed=float(changed[q].mean()) if q.any() else 0.0,
                cost_pick_p50_90_95_99=pct(cost_pick[q]), cost_baseopt_p50_90_95_99=pct(cost_base[q]), base_gap_p50_90_95_99=pct(gap[q]),
                cost_pick_mean=float(cost_pick[q].mean()) if q.any() else None, cost_baseopt_mean=float(cost_base[q].mean()) if q.any() else None)
    return co, ix, R, diag


# ------------------------------------------------------------------ (S2) cubic Hermite junction blend
def _h(t):
    t2 = t * t; t3 = t2 * t
    return 2 * t3 - 3 * t2 + 1, t3 - 2 * t2 + t, -2 * t3 + 3 * t2, t3 - t2                 # h00, h10, h01, h11


def blend_windows(n, starts, k):
    """junctions J, kA, kB and the right / left masks actually blended (same rule as hermite_blend)"""
    st = np.asarray(starts, np.int64); st = st[st < n]; J = st[1:]
    dA = J - st[:-1]; dB = np.r_[st[2:], n] - J
    kA = np.minimum(k, dA // 2); kB = np.minimum(k, dB // 2); ok = (J >= 1) & (J <= n - 2)
    mR = ok & (kB >= 2) & (J + kB <= n - 1); mL = ok & (kA >= 2) & (J - kA >= 0)
    return st, J, kA, kB, mR, mL


def hermite_blend(r, starts, k):
    """(S2) r [n, 3] realised trajectory, starts = token start frames of the stream (sorted), k window.  k < 2 -> r itself (same object)."""
    k = int(k)
    if k < 2: return r
    r = np.asarray(r, np.float64); n = len(r)
    st, J, kA, kB, mR, mL = blend_windows(n, starts, k)
    if len(J) == 0: return r
    out = r.copy(); vs = np.zeros((len(J), 3)); okv = (J >= 1) & (J <= n - 2); vs[okv] = (r[J[okv] + 1] - r[J[okv] - 1]) / 2.0   # shared slope at the junction

    def slope(i):
        lo = np.maximum(i - 1, 0); hi = np.minimum(i + 1, n - 1); return (r[hi] - r[lo]) / (hi - lo)[:, None]
    if mR.any():                                                                           # right piece [J, J + kB]: H(0) = r[J], H'(0) = v*, H(kB) = r[J+kB], H'(kB) = slope
        Jr = J[mR]; kr = kB[mR]; p0 = r[Jr]; p1 = r[Jr + kr]; m0 = vs[mR]; m1 = slope(Jr + kr)
        for j in range(1, k):
            sl = kr > j
            if not sl.any(): continue
            h00, h10, h01, h11 = _h((j / kr[sl])[:, None]); L_ = kr[sl][:, None]
            out[Jr[sl] + j] = h00 * p0[sl] + h10 * L_ * m0[sl] + h01 * p1[sl] + h11 * L_ * m1[sl]
    if mL.any():                                                                           # left piece [J - kA, J]: H(0) = r[J-kA], H'(0) = slope, H(kA) = r[J], H'(kA) = v*
        Jl = J[mL]; kl = kA[mL]; p0 = r[Jl - kl]; p1 = r[Jl]; m0 = slope(Jl - kl); m1 = vs[mL]
        for j in range(1, k):
            sl = kl > j
            if not sl.any(): continue
            h00, h10, h01, h11 = _h((j / kl[sl])[:, None]); L_ = kl[sl][:, None]
            out[Jl[sl] - kl[sl] + j] = h00 * p0[sl] + h10 * L_ * m0[sl] + h01 * p1[sl] + h11 * L_ * m1[sl]
    return out


def check_blend(r, out, starts, k):
    """S2 invariants: starts / net displacement / first + last frame / frames outside the window interiors bit-identical; windows disjoint"""
    r = np.asarray(r, np.float64); out = np.asarray(out, np.float64); n = len(r)
    if int(k) < 2:
        return dict(identity=bool(out is r or np.array_equal(out, r, equal_nan=True)), n_junctions=0, n_right=0, n_left=0, n_frames_modified=0, PASS=True)
    st, J, kA, kB, mR, mL = blend_windows(n, starts, int(k))
    allow = np.zeros(n, np.int64)
    for Jr, kr in zip(J[mR], kB[mR]): allow[Jr + 1:Jr + kr] += 1
    for Jl, kl in zip(J[mL], kA[mL]): allow[Jl - kl + 1:Jl] += 1
    mod = ~((out == r) | (np.isnan(out) & np.isnan(r))).all(1)
    res = dict(n_junctions=int(len(J)), n_right=int(mR.sum()), n_left=int(mL.sum()), n_frames_modified=int(mod.sum()), max_window_overlap=int(allow.max()) if n else 0,
               starts_equal=bool(np.array_equal(out[st], r[st], equal_nan=True)),
               net_disp_equal=bool(np.array_equal(np.diff(out[st], axis=0), np.diff(r[st], axis=0), equal_nan=True)),
               first_last_equal=bool(np.array_equal(out[[0, n - 1]], r[[0, n - 1]], equal_nan=True)),
               outside_equal=bool(not (mod & (allow == 0)).any()), finite=bool(np.isfinite(out[np.isfinite(r).all(1)]).all()))
    res['PASS'] = bool(res['max_window_overlap'] <= 1 and res['starts_equal'] and res['net_disp_equal'] and res['first_last_equal'] and res['outside_equal'] and res['finite'])
    return res
