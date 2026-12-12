#!/usr/bin/env python3
"""SG STEP HARNESS.
Self-check metrics for a per-segment class scheme C (int array aligned to the 61,353 segments of ob_base_r1/cache, file order):
  S1 speech-determinability  D = [NLL(C|state) - NLL(C|state, speech+sem)] / NLL(C|state), two probes (multinomial LR, MLP), fit on split 0-6,
     evaluated on split 7 (split 8 only with --final); plus I(C;state)/H(C), speech-only share, semantic increment, same-K permutation floor.
  S2 reconstruction: retrieval oracle (library split 0-6, queries split 7) in (C, bk) cells with the K-YD key (true continuous attributes),
     M = 16 nearest neighbours -> fair energy score of the 20 x 3 rotation paths, 1-NN RMS, energy ratio, no-class control.
  S3 seed stability: pairwise ARI over seed arrays (split 7 segments).
  S4 speech <-> motion retrieval accuracy for embedding-based schemes (interface + self-test; class-only schemes -> n/a).
Video-clustered bootstrap = OC.boot_weights(eval-row videos, 2000, seed 0); row 0 of every bootstrap vector = point estimate.
CLI: sg_harness.py --scheme NAME --K K --classes a.npy [b.npy ...] [--final] [--floor 3] [--sets ST,FULL,SP,STA] [--no-s2] [--no-s1] [--probe v1|v2]
     writes sg/harness/results/<scheme>_e<split>[_v2].npz (per-row arrays) and .json (summary).
Probe versions: v1 = plan recipe (hb_probe copy); v2 = plan addendum A2 (LR C grid down to 3e-4, MLP dropout/weight-decay config chosen on the
fit hold-out) -- all regularisation choices are made inside split 0-6 only."""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/sg/scripts/sg_harness.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import os, sys, re, json, time, hashlib, argparse, itertools
from pathlib import Path
import numpy as np
from gtlib import heldout as _HO                                                        # held-out (split 8, 9) rows of per-segment tables are filled, never read

J = Path ( _gtpaths.src('J') )
SG = J / 'sg'; HAR = SG / 'harness'; FEAT = HAR / 'feats'; CLS = HAR / 'classes'; RES = HAR / 'results'
CRIT = J / 'SG_CRITERION.md'; CRIT_MD5 = '5e2ba24b66cddebd78b4a0924eafacf7'
FIT = tuple(range(7)); EVAL = 7; FINAL = 8
HOFF = np.arange(-13, 37); POFF = (-12, 0, 12, 25)                     # s3r4_model.HUB_OFF / PROS_OFF
M_ENS = 16
NB = 2000


# ------------------------------------------------------------------ guard






fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
amd5 = lambda a : hashlib . md5 ( np . ascontiguousarray ( a ) . tobytes ( ) ) . hexdigest ( )
pass
pass
from gtlib.ob import obr_common as OC                                                    # noqa: E402  (read-only import)




# ------------------------------------------------------------------ segment index
class Segs:
    """index arrays over the 61,353 cache segments (file order)"""
    def __init__(self):
        D = OC.Data(); self.D = D; self.meta = D.meta
        assert not (D.split == 9).any()
        nseg = np.array([s['nseg'] for s in D.spans]); self.N = int(nseg.sum())
        self.span = np.repeat(np.arange(len(D.spans)), nseg)
        self.k = np.concatenate([np.arange(n) for n in nseg])
        self.split = np.array([D.spans[j]['split'] for j in self.span])
        self.unit = np.array([D.spans[j]['unit'] for j in self.span])
        self.vid = np.array([int(u.split('_')[1]) for u in self.unit])
        assert ((self.vid % 10) == self.split).all() and (self.split <= 8).all()
        self.fs = np.array([s['fs'] for s in D.spans]); self.n_span = np.array([s['n'] for s in D.spans])
        S = D.S; self.t = np.asarray(S['s']).astype(np.int64); self.dur = np.asarray(S['dur']).astype(np.int64)
        self.dir = np.asarray(S['dir']).astype(np.int64); self.bk = np.asarray(S['bk']).astype(np.int64)
        self.fine = np.asarray(S['fine']).astype(np.float64)
        assert len(self.t) == self.N

    def rows(self, splits):
        return np.flatnonzero(np.isin(self.split, list(splits)))


# ------------------------------------------------------------------ bootstrap
class Boot:
    """video-clustered weights over rows: W [B+1, n_rows], row 0 = all ones (point estimate)"""
    def __init__(self, vid_rows, B=NB, seed=0):
        u, W = OC.boot_weights(np.asarray(vid_rows), B, seed); idx = np.searchsorted(u, vid_rows)
        self.u = u; self.W = np.vstack([np.ones(len(u)), W])[:, idx].astype(np.float64)

    def wsum(self, x):
        return self.W @ np.asarray(x, np.float64)

    def wmean(self, x):
        return self.W @ np.asarray(x, np.float64) / self.W.sum(1)


def summ(v):
    v = np.asarray(v, float); b = v[1:][np.isfinite(v[1:])]
    return dict(point=float(v[0]), ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [None, None],
                se=float(b.std()) if len(b) else None)


# ------------------------------------------------------------------ features
def load_feats():
    info = json.load(open(FEAT / 'feats.json'))
    F = {k: np.load(FEAT / f'{k}.npy') for k in ('state_base', 'speech', 'sem')}
    return F, info


def prev_class_onehot(seg, c, K):
    """[N, K+1]: one-hot of the previous segment's class in the same span; column K = BOS (first segment of a span)"""
    pc = np.full(seg.N, K, np.int64); m = seg.k >= 1; pc[m] = c[np.flatnonzero(m) - 1]
    return np.eye(K + 1, dtype=np.float32)[pc]


def standardise(X, rows_fit):
    X = np.asarray(X, np.float32); mu = X[rows_fit].mean(0); sd = X[rows_fit].std(0); keep = sd > 1e-8
    Z = np.zeros_like(X); Z[:, keep] = (X[:, keep] - mu[keep]) / sd[keep]; return Z


def feature_sets(seg, F, c, K, rows_fit, sets):
    st = np.concatenate([F['state_base'], prev_class_onehot(seg, c, K)], 1)
    blocks = dict(ST=[st], FULL=[st, F['speech'], F['sem']], SP=[F['speech'], F['sem']], STA=[st, F['speech']])
    return {s: standardise(np.concatenate(blocks[s], 1), rows_fit) for s in sets}


# ------------------------------------------------------------------ probes
def _torch():
    import torch, torch.nn as nn, torch.nn.functional as Fn
    return torch, nn, Fn


def lr_fit(X, y, K, C, dev):
    torch, nn, Fn = _torch()
    Xt = torch.as_tensor(X, device=dev); yt = torch.as_tensor(y, device=dev); n, d = X.shape
    Wt = torch.zeros(d, K, device=dev, requires_grad=True); bt = torch.zeros(K, device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([Wt, bt], lr=1, max_iter=500, tolerance_grad=1e-6, tolerance_change=1e-9, history_size=20, line_search_fn='strong_wolfe')

    def closure():
        opt.zero_grad(); l = Fn.cross_entropy(Xt @ Wt + bt, yt) + (Wt ** 2).sum() / (2 * C * n); l.backward(); return l
    opt.step(closure); st = opt.state[opt._params[0]]
    return Wt.detach(), bt.detach(), int(st.get('n_iter', -1))


def lr_nll(Wt, bt, X, y, dev):
    torch, nn, Fn = _torch()
    with torch.no_grad():
        return Fn.cross_entropy(torch.as_tensor(X, device=dev) @ Wt + bt, torch.as_tensor(y, device=dev), reduction='none').cpu().numpy()


def video_folds(vids_fit):
    vf = np.unique(vids_fit); perm = np.random.default_rng(0).permutation(len(vf)); fold_of = {v: k % 3 for k, v in zip(range(len(vf)), vf[perm])}
    fold = np.array([fold_of[v] for v in vids_fit])
    hold_v = set(np.random.default_rng(1).choice(vf, int(np.ceil(0.1 * len(vf))), replace=False).tolist())
    hold = np.array([v in hold_v for v in vids_fit])
    return fold, hold


C_GRID = {'v1': (0.01, 0.1, 1.0), 'v2': (0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 1.0)}          # v2 = plan addendum A2
MLP_REG = {'v1': [(0.0, 0.0, 0.0)], 'v2': [(0.0, 0.0, 0.0), (0.2, 0.3, 0.01), (0.5, 0.5, 0.05)]}   # (p_in, p_h, wd); v1 = plain Adam


def lr_probe(X, y, K, rows_fit, rows_ev, fold, dev, ver='v1'):
    Xf, yf = X[rows_fit], y[rows_fit]; cv = {}
    for C in C_GRID[ver]:
        tot = 0.0
        for k in range(3):
            W_, b_, _ = lr_fit(Xf[fold != k], yf[fold != k], K, C, dev); tot += lr_nll(W_, b_, Xf[fold == k], yf[fold == k], dev).sum()
        cv[C] = tot / len(yf)
    Cb = min(cv, key=cv.get); W_, b_, it = lr_fit(Xf, yf, K, Cb, dev)
    return lr_nll(W_, b_, X[rows_ev], y[rows_ev], dev), dict(cv_nll={str(c): float(v) for c, v in cv.items()}, C=Cb, n_iter=it, C_at_lower_edge=bool(Cb == min(C_GRID[ver])))


def mlp_probe(X, y, K, rows_fit, rows_ev, hold, dev, ver='v1'):
    best = None
    for reg in MLP_REG[ver]:
        r = _mlp_one(X, y, K, rows_fit, rows_ev, hold, dev, reg, plain=(ver == 'v1'))
        if best is None or r[1]['hold_nll'] < best[1]['hold_nll']: best = r
    best[1]['n_configs'] = len(MLP_REG[ver]); return best


def _mlp_one(X, y, K, rows_fit, rows_ev, hold, dev, reg, plain):
    torch, nn, Fn = _torch()
    torch.manual_seed(0); Xf, yf = X[rows_fit], y[rows_fit]; tr = ~hold; p_in, p_h, wd = reg
    Xt = torch.as_tensor(Xf[tr], device=dev); yt = torch.as_tensor(yf[tr], device=dev); Xh = torch.as_tensor(Xf[hold], device=dev); yh = torch.as_tensor(yf[hold], device=dev)
    if plain:                                                                  # v1: exactly the hb_probe recipe
        net = nn.Sequential(nn.Linear(X.shape[1], 256), nn.GELU(), nn.Linear(256, K)).to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    else:                                                                      # v2: addendum A2
        net = nn.Sequential(nn.Dropout(p_in), nn.Linear(X.shape[1], 256), nn.GELU(), nn.Dropout(p_h), nn.Linear(256, K)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=wd)
    best, bad, best_sd, ep_best, n_ep = 1e9, 0, None, 0, 0; g = torch.Generator(device='cpu').manual_seed(0)
    for ep in range(100):
        net.train(); pm = torch.randperm(len(yt), generator=g).to(dev)
        for a in range(0, len(yt), 512):
            ix = pm[a:a + 512]; l = Fn.cross_entropy(net(Xt[ix]), yt[ix]); opt.zero_grad(); l.backward(); opt.step()
        net.eval(); n_ep += 1
        with torch.no_grad():
            v = float(Fn.cross_entropy(net(Xh), yh))
        if v < best - 1e-5:
            best, bad, ep_best = v, 0, ep; best_sd = {k: x.clone() for k, x in net.state_dict().items()}
        else:
            bad += 1
        if bad >= 5:
            break
    net.load_state_dict(best_sd); net.eval()
    with torch.no_grad():
        nl = Fn.cross_entropy(net(torch.as_tensor(X[rows_ev], device=dev)), torch.as_tensor(y[rows_ev], device=dev), reduction='none').cpu().numpy()
    return nl, dict(best_epoch=ep_best, epochs=n_ep, hold_nll=best, reg=list(reg))


def s1_rows(seg, F, c, K, rows_fit, rows_ev, sets=('ST', 'FULL', 'SP', 'STA'), dev='cuda', log=print, tag='', ver='v1'):
    """per-eval-row NLLs (nats) for the prior and each probe x feature set"""
    c = np.asarray(c).astype(np.int64); assert c.min() >= 0 and c.max() < K and len(c) == seg.N
    fold, hold = video_folds(seg.vid[rows_fit]); X = feature_sets(seg, F, c, K, rows_fit, sets)
    pri = np.bincount(c[rows_fit], minlength=K) + 0.5; pri = pri / pri.sum()
    out = dict(prior=-np.log(pri[c[rows_ev]])); info = dict(dims={s: int(X[s].shape[1]) for s in sets})
    for s in sets:
        t1 = time.time(); out[f'lr_{s}'], info[f'lr_{s}'] = lr_probe(X[s], c, K, rows_fit, rows_ev, fold, dev, ver)
        t2 = time.time(); out[f'mlp_{s}'], info[f'mlp_{s}'] = mlp_probe(X[s], c, K, rows_fit, rows_ev, hold, dev, ver)
        info[f'lr_{s}']['secs'] = t2 - t1; info[f'mlp_{s}']['secs'] = time.time() - t2
        log(f'  S1[{ver}] {tag} {s}: LR {out[f"lr_{s}"].mean():.4f} (C {info[f"lr_{s}"]["C"]})  MLP {out[f"mlp_{s}"].mean():.4f} (reg {info[f"mlp_{s}"]["reg"]} ep {info[f"mlp_{s}"]["best_epoch"]})  prior {out["prior"].mean():.4f}  {time.time() - t1:.0f}s')
    return out, info


def s1_metrics(rows_list, bt):
    """rows_list: list over seeds of s1_rows outputs (same eval rows).  Ratios of weighted sums per seed, averaged over seeds in every replicate."""
    res = {}
    for p in ('lr', 'mlp'):
        def ratio(fn):
            return np.mean([fn(r) for r in rows_list], 0)
        S = lambda r, k: bt.wsum(r[k])
        have = rows_list[0].keys()
        m = {}
        if f'{p}_ST' in have and f'{p}_FULL' in have:
            m['D'] = ratio(lambda r: (S(r, f'{p}_ST') - S(r, f'{p}_FULL')) / S(r, f'{p}_ST'))
            m['I_state_over_H'] = ratio(lambda r: (S(r, 'prior') - S(r, f'{p}_ST')) / S(r, 'prior'))
            m['nll_ST'] = ratio(lambda r: bt.wmean(r[f'{p}_ST'])); m['nll_FULL'] = ratio(lambda r: bt.wmean(r[f'{p}_FULL']))
        if f'{p}_SP' in have:
            m['I_speech_only_over_H'] = ratio(lambda r: (S(r, 'prior') - S(r, f'{p}_SP')) / S(r, 'prior'))
        if f'{p}_STA' in have:
            m['sem_increment_over_NLL_ST'] = ratio(lambda r: (S(r, f'{p}_STA') - S(r, f'{p}_FULL')) / S(r, f'{p}_ST'))
        res[p] = m
    res['H'] = np.mean([bt.wmean(r['prior']) for r in rows_list], 0)
    return res


# ------------------------------------------------------------------ S2 retrieval oracle
class PathSpace:
    def __init__(self, meta):
        self.pm = np.asarray(meta['pm'], float); self.pv = np.asarray(meta['pv'], float); self.NP = int(meta['npath']); self.tk = np.linspace(0, 1, self.NP)
        self.fsd = np.asarray(meta['fsd'], float); self.segyd = OC.SegYD(meta)

    def q(self, F):
        """[n, 20*3] rotation path (deg) relative to the segment start"""
        F = np.asarray(F, float)
        return (self.tk[None, :, None] * F[:, None, :3] + (self.pm[None] + F[:, 6:22] @ self.pv).reshape(len(F), self.NP, 3)).reshape(len(F), -1)

    def res(self, F):
        F = np.asarray(F, float); return self.pm[None] + F[:, 6:22] @ self.pv

    def key(self, F, y, ymu, ysd, w=1.0):
        sd = self.fsd
        K0 = np.c_[F[:, :3] / sd[:3], 0.5 * F[:, 3:6] / sd[3:6], F[:, 25:26] / sd[25], F[:, 24:25] / sd[24]]
        return K0 if w == 0 else np.c_[K0, w * (np.asarray(y, float)[:, None] - ymu) / ysd]


def s2_rows(seg, c, rows_lib, rows_q, M=M_ENS, w=1.0, nocls=False):
    """per-query fair ES (deg), 1-NN RMS (deg), ensemble path energy and true energy; fallback flags.  Cells (c, bk) (or (bk) if nocls)."""
    from scipy.spatial import cKDTree
    P = PathSpace(seg.meta); F = seg.fine; y = P.segyd(F); ymu, ysd = float(y[rows_lib].mean()), float(y[rows_lib].std())
    KEY = P.key(F, y, ymu, ysd, w); RES_ = P.res(F); Q = P.q(F); sq20 = np.sqrt(P.NP)
    cc = np.zeros(seg.N, np.int64) if nocls else np.asarray(c).astype(np.int64); bk = seg.bk
    Kc = int(cc.max()) + 1
    lib_cells = {}
    for a in range(Kc):
        for b in range(5):
            m = rows_lib[(cc[rows_lib] == a) & (bk[rows_lib] == b)]
            if len(m) >= 2: lib_cells[(a, b)] = m
    nq = len(rows_q); ES = np.zeros(nq); RMS1 = np.zeros(nq); EG = np.zeros(nq); ET = np.zeros(nq); FB = np.zeros(nq, np.int8); MM = np.zeros(nq, np.int16)
    en = lambda qq: (np.diff(qq.reshape(*qq.shape[:-1], P.NP, 3), axis=-2) ** 2).sum((-1, -2))
    qa, qb = cc[rows_q], bk[rows_q]
    trees = {}
    for (a, b) in set(zip(qa.tolist(), qb.tolist())):
        sel = np.flatnonzero((qa == a) & (qb == b)); cell = (a, b); fb = 0
        if cell not in lib_cells:
            cand = sorted((abs(bb - b), bb) for bb in range(5) if (a, bb) in lib_cells)
            if cand: cell = (a, cand[0][1]); fb = 1
            else: cell = 'any'; fb = 2
        m = rows_lib if cell == 'any' else lib_cells[cell]
        if cell not in trees: trees[cell] = cKDTree(KEY[m])
        k = min(M, len(m)); _, ix = trees[cell].query(KEY[rows_q[sel]], k=k); ix = np.asarray(ix).reshape(len(sel), k)
        nb = m[ix]                                                             # [n, k] library rows, sorted by key distance
        qt = Q[rows_q[sel]]                                                    # [n, 60]
        qh = (Q[rows_q[sel]] - RES_[rows_q[sel]])[:, None, :] + RES_[nb]      # tk*drot_query + neighbour residual
        d1 = np.linalg.norm(qh - qt[:, None], axis=-1) / sq20                  # [n, k]
        pd = np.zeros(len(sel)); npair = 0
        for i1, i2 in itertools.combinations(range(k), 2):
            pd += np.linalg.norm(qh[:, i1] - qh[:, i2], axis=-1) / sq20; npair += 1
        ES[sel] = d1.mean(1) - 0.5 * pd / max(npair, 1); RMS1[sel] = d1[:, 0]
        EG[sel] = en(qh).mean(1); ET[sel] = en(qt); FB[sel] = fb; MM[sel] = k
    return dict(ES=ES, RMS1=RMS1, EG=EG, ET=ET, FB=FB, M=MM), dict(ymu=ymu, ysd=ysd, n_lib_cells=len(lib_cells), min_lib_cell=int(min(len(v) for v in lib_cells.values())),
                                                                   n_cells_lt16=int(sum(len(v) < M for v in lib_cells.values())))


def s2_metrics(r_list, bt, ref_list=None):
    """r_list: list over seeds of s2_rows outputs; ref_list (dir7) for the paired ratio r = ES(C)/ES(ref) - 1"""
    mean = lambda key: np.mean([bt.wmean(r[key]) for r in r_list], 0)
    out = dict(ES=mean('ES'), RMS1=mean('RMS1'),
               energy_ratio=np.mean([np.sqrt(bt.wsum(r['EG']) / bt.wsum(r['ET'])) for r in r_list], 0),
               fallback_share=np.array([float(np.mean([(r['FB'] > 0).mean() for r in r_list]))]),
               share_M_lt16=np.array([float(np.mean([(r['M'] < M_ENS).mean() for r in r_list]))]))
    if ref_list is not None:
        ref = np.mean([bt.wmean(r['ES']) for r in ref_list], 0); out['r_vs_ref'] = out['ES'] / ref - 1
    return out


# ------------------------------------------------------------------ S3 / S4
def s3_ari(arrays, rows):
    from sklearn.metrics import adjusted_rand_score as ari
    if len(arrays) < 2:
        return None
    v = [float(ari(np.asarray(a)[rows], np.asarray(b)[rows])) for a, b in itertools.combinations(arrays, 2)]
    return dict(pairs=v, mean=float(np.mean(v)), min=float(np.min(v)), n_seeds=len(arrays))


def s4_retrieval(sp_emb, mo_emb, vid, B=32, n_rep=20, seed=0, nb=NB):
    """speech -> motion top-1 retrieval inside random groups of B rows (cosine); returns accuracy, chance 1/B, ratio, video-clustered CI"""
    sp = np.asarray(sp_emb, float); mo = np.asarray(mo_emb, float); n = len(sp)
    sp = sp / (np.linalg.norm(sp, axis=1, keepdims=True) + 1e-12); mo = mo / (np.linalg.norm(mo, axis=1, keepdims=True) + 1e-12)
    rng = np.random.default_rng(seed); hit = np.zeros(n); cnt = np.zeros(n)
    for _ in range(n_rep):
        perm = rng.permutation(n)
        for a in range(0, n - B + 1, B):
            g = perm[a:a + B]; S = sp[g] @ mo[g].T; hit[g] += (S.argmax(1) == np.arange(B)); cnt[g] += 1
    ok = cnt > 0; acc_row = np.where(ok, hit / np.maximum(cnt, 1), np.nan)
    bt = Boot(np.asarray(vid)[ok], nb, 0); acc = bt.wmean(acc_row[ok])
    return dict(acc=summ(acc), chance=1.0 / B, ratio=summ(acc * B), B=B, n_rep=n_rep)


def s4_selftest():
    rng = np.random.default_rng(0); x = rng.normal(size=(2000, 16)); vid = np.repeat(np.arange(20), 100)
    same = s4_retrieval(x, x, vid, nb=200)['acc']['point']; ind = s4_retrieval(x, rng.normal(size=(2000, 16)), vid, nb=200)['acc']['point']
    return dict(identical=same, independent=ind, chance=1 / 32, pass_=bool(same > 0.99 and abs(ind - 1 / 32) < 0.02))


# ------------------------------------------------------------------ health
def health(c, K, rows):
    p = np.bincount(np.asarray(c)[rows], minlength=K) / len(rows); nz = p[p > 0]
    H = float(-(nz * np.log(nz)).sum())
    return dict(K=K, shares=p.round(4).tolist(), H_nats=H, perplexity=float(np.exp(H)), min_share=float(p.min()))


def jsonable(x):
    if isinstance(x, dict): return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray): return summ(x) if x.ndim == 1 and len(x) == NB + 1 else x.tolist()
    if isinstance(x, (np.floating, np.integer)): return x.item()
    return x
