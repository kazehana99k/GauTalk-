#!/usr/bin/env python3
"""STEP P2C decode-level pieces.  Pure functions + small classes:
  legal_mask(lib)              (a) bool [K, 5]: (class, bk) cell count > 0 in the split 0-6 retrieval library (KYDK instance)
  install_mask(model, legal)   (a) wraps model.sample so the bk logits of illegal (class, bk) cells get -inf (renormalised over legal bk) via the
                               existing kbias hook of p2b_model.GenModel.sample; p2b_model.rollout itself is untouched
  index_topn(lib, ...)         (b) XR restricted to the N nearest cell members by K-YD key distance; N = 'all' -> KYDK.index (PHASE2B code path)
  rot_from_alpha(...)          (c) OC.rot_from with the exemplar detail (path minus endpoint linear interpolation) scaled by alpha_d; alpha 1 -> OC.rot_from
  realise(...)                 (c) + (d): alpha_d then E (p2b_fixlib.apply_fix, c = 1 -> untouched)
  Realiser2                    re-realisation of a saved p2b-format generation (tokens + per-w library index) with (alpha_d, c)"""
import json
import numpy as np
import torch
from gtlib.core import p2b_common as C
from gtlib.core import p2b_fixlib as FL
OC = C.OC


# ------------------------------------------------------------------ (a) legality mask
def legal_mask(lib):
    K = lib.K; cnt = np.zeros((K, 5), np.int64)
    for d in range(K):
        for b in range(5): cnt[d, b] = int(((lib.LD == d) & (lib.LB == b) & lib.flag).sum())
    return cnt > 0, cnt


def install_mask(model, legal, device):
    """bk logits + bias[class]; bias = 0 (legal) / -inf (illegal).  Returns the bias tensor."""
    bias = torch.where(torch.as_tensor(np.asarray(legal, bool), device=device), torch.zeros((), device=device), torch.full((), float('-inf'), device=device)).float()
    orig = model.sample

    def sample_masked(hh, o_dir, fmu, fsd, bm, temp=1.0, reparam=False, dbias=None, kbias=None):
        assert kbias is None, 'P2C: the legality mask is not combined with RB3'
        return orig(hh, o_dir, fmu, fsd, bm, temp=temp, reparam=reparam, dbias=dbias, kbias=lambda d_: bias[d_])
    model.sample = sample_masked
    return bias


# ------------------------------------------------------------------ (b) XR restricted to top-N by key distance
def query_xr_topn(lib, F, d, b, ESq, w, N):
    """argmin over the N members of cell (d, b) nearest to the query by K0 key distance of d_key + w (1 - mean_g cos(e_s, e_m)); counters as KYDK"""
    c, fb = lib.cell_of(d, b); m = lib.members[c]
    lib.n_query += len(F); lib.n_fallback += len(F) * int(fb)
    kq = lib.K0(np.asarray(F, np.float64)); km = lib.K0(np.asarray(lib.LF[m], np.float64)); EMm = lib.EM[m].astype(np.float64)
    out = np.empty(len(F), np.int64)
    for a in range(0, len(F), 512):
        q = kq[a:a + 512]; d2 = (q * q).sum(1)[:, None] + (km * km).sum(1)[None] - 2 * q @ km.T
        dk = np.sqrt(np.maximum(d2, 0)); cs = (np.asarray(ESq[a:a + 512], np.float64) @ EMm.T) / 3.0; sc = dk + w * (1.0 - cs)
        if N < len(m):
            top = np.argpartition(dk, N - 1, axis=1)[:, :N]; j = np.take_along_axis(sc, top, 1).argmin(1); pick = top[np.arange(len(top)), j]
        else:
            pick = np.argmin(sc, 1)
        out[a:a + 512] = m[pick]
    return out


def index_topn(lib, Fi, dr, bk, mask, w, ESq, N):
    """library row per token [B, S] (-1 where not queried).  N == 'all' -> KYDK.index (PHASE2B path, bit-exact); else top-N XR (w > 0)"""
    if N == 'all': return lib.index(Fi, dr, bk, mask, w, ESq)
    assert w > 0
    ix = np.full(dr.shape, -1, np.int64); sel = np.ones(dr.shape, bool) if mask is None else mask
    for d in range(lib.K):
        for b in range(5):
            m = sel & (dr == d) & (bk == b)
            if not m.any(): continue
            ix[m] = query_xr_topn(lib, Fi[m][:, :26], d, b, ESq[m], w, int(N))
    return ix


def paths_topn(lib, Fi, dr, bk, mask, w, ESq, N):
    """== KYDK.paths (co filled with the library path coefficients of the picked rows)"""
    co = np.zeros(Fi.shape[:2] + (16,), Fi.dtype); ix = index_topn(lib, Fi, dr, bk, mask, w, ESq, N); m = ix >= 0; co[m] = lib.LF[ix[m], 6:22]
    return co, ix


# ------------------------------------------------------------------ (c) detail gain
def rot_from_alpha(T, Dd, P0, Fi, co, meta, n, alpha):
    """OC.rot_from with q' = lin + alpha (q - lin), lin = endpoint linear interpolation of the exemplar path q on the NP knots"""
    if alpha == 1.0: return OC.rot_from(T, Dd, P0, Fi, co, meta, n)
    pm, pv, NP = np.asarray(meta['pm'], float), np.asarray(meta['pv'], float), int(meta['npath']); tk = np.linspace(0, 1, NP)
    traj = np.full((n, 3), np.nan); t00 = T[0]; P0 = np.asarray(P0, float); Fi = np.asarray(Fi, float)
    for k in range(len(T)):
        s = int(T[k] - t00); d = int(Dd[k])
        if s >= n: break
        res = (pm + co[k] @ pv).reshape(NP, 3); q = tk[:, None] * Fi[k, None, :3] + res
        lin = q[:1] + tk[:, None] * (q[-1:] - q[:1]); q = lin + alpha * (q - lin)
        tau = np.linspace(0, 1, d + 1)[:-1]; e = min(s + d, n)
        traj[s:e] = P0[k, :3] + np.stack([np.interp(tau, tk, q[:, j]) for j in range(3)], 1)[:e - s]
    bad = np.isnan(traj).any(1)
    if bad.any() and (~bad).any(): last = np.flatnonzero(~bad)[-1]; traj[last + 1:] = traj[last]
    return traj


def path_knots(Fi, co, meta, alpha):
    """per-token knot paths q (alpha 1) and q' (alpha) [S, NP, 3] + lin, for gate G-ALPHA"""
    pm, pv, NP = np.asarray(meta['pm'], float), np.asarray(meta['pv'], float), int(meta['npath']); tk = np.linspace(0, 1, NP)
    Fi = np.asarray(Fi, float); res = (pm[None] + np.asarray(co) @ pv).reshape(len(Fi), NP, 3); q = tk[None, :, None] * Fi[:, None, :3] + res
    lin = q[:, :1] + tk[None, :, None] * (q[:, -1:] - q[:, :1]); qa = lin + alpha * (q - lin)
    return q, qa, lin


def realise(T, Dd, P0, Fi, co, meta, n, alpha, c):
    r = rot_from_alpha(T, Dd, P0, Fi, co, meta, n, alpha)
    return r if c == 1.0 else FL.apply_fix(r, T, dict(kind='E', c=float(c)))


# ------------------------------------------------------------------ re-realisation of saved generations with (alpha_d, c)
class Realiser2(FL.Realiser):
    def draws_ac(self, z, wi, alpha, c):
        assert np.array_equal(z['ids'], self.ids)
        M_ = int(len(z['seeds']) * int(z['nd'])); kk = z['tok_k'].astype(np.int64); spn = z['tok_span'].astype(np.int64)
        key = kk * self.nsp + spn; order = np.argsort(key, kind='stable'); bounds = np.searchsorted(key[order], np.arange(M_ * self.nsp + 1))
        ix = z['ix'][wi]; res = []
        for k in range(M_):
            rots, st, dd = [], [], []
            for i in range(self.nsp):
                m = order[bounds[k * self.nsp + i]:bounds[k * self.nsp + i + 1]]
                t = z['tok_t'][m]; du = z['tok_dur'][m]; co = self.LF[ix[m], 6:22].astype(np.float32)
                rots.append(realise(t, du, z['tok_pose'][m], z['tok_fine'][m], co, self.meta, int(self.T[i]), alpha, c)); st.append(t.astype(np.int64)); dd.append(du.astype(np.int64))
            res.append(C.analyse_draw(rots, st, dd, self.ROWS, self.h))
        return res


def pack_variant(res_by_w, ws, ix_by_w, base):
    """p2b_gen npz arrays for one decode variant: res_by_w[wi] = list over draws of analyse_draw dicts"""
    arr = dict(X64=np.stack([np.stack([a['X'] for a in res]) for res in res_by_w]).astype(np.float64),
               seams=np.concatenate([np.concatenate([a['seams'] for a in res]) for res in res_by_w]),
               seam_n=np.asarray([[len(a['seams']) for a in res] for res in res_by_w]),
               apex=np.concatenate([np.concatenate([np.concatenate(a['apex']) for a in res]) for res in res_by_w]).astype(np.int64),
               apex_n=np.asarray([[[len(x) for x in a['apex']] for a in res] for res in res_by_w], np.int64),
               pk=np.concatenate([np.concatenate([a['pk'] for a in res]) for res in res_by_w]), pk_n=np.asarray([[len(a['pk']) for a in res] for res in res_by_w]),
               Eax=np.asarray([[a['Eax'] for a in res] for res in res_by_w]), mon=json.dumps([[a['mon'] for a in res] for res in res_by_w]),
               ws=np.asarray(ws, np.float64), ix=np.stack([np.asarray(x) for x in ix_by_w]))
    arr.update(base)
    return arr
