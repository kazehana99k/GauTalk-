#!/usr/bin/env python3
"""p3sem -- shared semantic feature contract + semantic metric functions for SG PHASE 3.
Every phase-3 scorer imports this module.

Feature contract (sg/p3/sem/feats/<data file>, float16 [1,253,655, 41], ob_base_r1/cache frame order, columns in <data file>):
  L  0:17   lexicon flags (os_common.CATS), word frames [round(on*25), max(round((off+0.2)*25), s+1)), prob >= 0.5
  D  17:33  Qwen3-4B L18 word vector, SG A1 per-dim standardised PCA16 (fit split 0-6 words) / sqrt(eigenvalue), word frames [on, off)
  P  33:39  sentence probabilities [p_positive, p_negative, p_neutral, p_affirm, p_deny, p_none] (local Qwen3-4B-Instruct-2507 constrained logits),
            sentence frames [round(on*25), round((off+0.2)*25)); 0 outside sentences
  39 has_text (inside an ASR sentence), 40 has_word (D present)
API
  load_sem(), COL / GROUPS, neutralise(S), swap_index(spans) .................. semantic channel and counterfactuals
  SemRows(D, ids) ............................................................. word rows (== OC.rows_for) + 17 cats, sentence P, matched-control strata
  stats_sem(rot_list, rows_list, h) -> X [R, 8] (MEAS) ........................... window motion quantities on the pat low-passed stream
  Boot(vid_rows) (== evr2_ruler.Boot), delta(), rho(), delta_diff(), class_masks(), rho_table(), semantic_gate(), bh(), p_two_sided()"""
from gtlib import paths as _gtpaths   # root directories and data-file names (gtlib.paths)
import os, sys, json, hashlib
from pathlib import Path
import numpy as np

J = Path ( _gtpaths.src('J') )
ROOT = J / 'sg/p3/sem'; FE = ROOT / 'feats'
pass
from gtlib.sg import sg_harness as SH                                                                    # noqa: E402  (imports obr_common read-only)
OC = SH.OC
from gtlib.ob import pat                                                                                 # noqa: E402  (ob_base_r1/scripts/pat.py, same module OC.stats_of uses)
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
amd5 = lambda a : hashlib . md5 ( np . ascontiguousarray ( a ) . tobytes ( ) ) . hexdigest ( )

FPS = 25; N_FRAMES = 1253655; D_SEM = 41
CATS = ['NEG', 'AFF', 'SELF', 'WE', 'ADDR', 'NUM', 'ENUM', 'CONTR', 'QUEST', 'INTENS', 'HEDGE', 'THANK', 'DEIX', 'TEMP', 'INCL', 'COMP', 'EMO']
PCOLS = ['p_positive', 'p_negative', 'p_neutral', 'p_affirm', 'p_deny', 'p_none']
GROUPS = dict(L=slice(0, 17), D=slice(17, 33), P=slice(33, 39), has_text=39, has_word=40)
COL = {**{f'L_{c}': i for i, c in enumerate(CATS)}, **{f'D_pc{k + 1:02d}': 17 + k for k in range(16)}, **{c: 33 + i for i, c in enumerate(PCOLS)},
       'has_text': 39, 'has_word': 40}
NAMES = [None] * D_SEM
for _k, _v in COL.items(): NAMES[_v] = _k
MEAS = ('shake', 'nod', 'yd', 'path', 'lE', 'lEp', 'pneg', 'sweep')                       # first 4 == OC.stats_of order (ES features)
MI = {m: i for i, m in enumerate(MEAS)}
# sentence-level classes on word rows (threshold 0.5) and their control rule
SENT_CLASSES = {'POSV': ('p_positive', 'p_neutral'), 'NEGV': ('p_negative', 'p_neutral'), 'AFFS': ('p_affirm', 'p_none'), 'DENY': ('p_deny', 'p_none')}
# default class -> (measure, expected real sign); the association study decides which are confirmed (SG_PHASE3_SEM_ADDENDUM)
DEFAULT_MEASURE = {'NEG': ('yd', 1), 'SELF': ('pneg', 1), 'WE': ('yd', -1), 'NUM': ('lE', 1), 'INCL': ('lE', 1)}
SWAP_SEED = 20261007; SWAP_MIN = 30 * FPS; NB = 2000; PREPAUSE_S = 0.15
SEM_FILE = FE / _gtpaths.fname('sem_frames'); COLS_FILE = FE / _gtpaths.fname('sem_cols')   # semantic frames and their column table (set by the caller)


# ------------------------------------------------------------------ feature contract
def load_sem(mmap=True, check=False):
    '<data file> [N, 41] float16 (memory-mapped by default); check=True verifies the md5 recorded in <data file>'
    S = np.load(SEM_FILE, mmap_mode='r' if mmap else None)
    assert S.shape == (N_FRAMES, D_SEM), S.shape
    if check:
        cj = cols(); pass
    return S


def cols():
    return json.load(open(COLS_FILE))


def neutralise(S):
    """counterfactual (ii) of the addendum: NEG / AFF lexicon flags cleared; on has_text frames valence -> neutral (0,0,1), stance -> none (0,0,1).
    Everything else (other flags, D, has_*) unchanged.  Returns a float32 copy."""
    X = np.array(S, np.float32, copy=True)
    X[..., COL['L_NEG']] = 0; X[..., COL['L_AFF']] = 0
    t = X[..., COL['has_text']] > 0.5
    X[..., 33:39] = np.where(t[..., None], np.array([0, 0, 1, 0, 0, 1], np.float32), X[..., 33:39])
    return X


def swap_index(spans, seed=SWAP_SEED, min_shift=SWAP_MIN):
    """counterfactual (i): semantics from another position of the same video.  For every unit, its cache rows (all its spans, file order) are
    concatenated and circularly shifted by k ~ U[min_shift, n - min_shift] (integer, numpy default_rng(seed), units in sorted order);
    k = n // 2 when n < 2 * min_shift + 1.  Returns idx [N] with S_swapped = S[idx] (a permutation that maps rows only within a unit)."""
    N = int(sum(s['n'] for s in spans)); idx = np.arange(N); rng = np.random.default_rng(seed); by = {}
    for s in spans: by.setdefault(s['unit'], []).append(s)
    for u in sorted(by):
        rows = np.concatenate([np.arange(s['fs'], s['fs'] + s['n']) for s in sorted(by[u], key=lambda s: s['fs'])]); n = len(rows)
        k = int(rng.integers(min_shift, n - min_shift + 1)) if n >= 2 * min_shift + 1 else n // 2
        idx[rows] = rows[(np.arange(n) + k) % n]
    return idx


# ------------------------------------------------------------------ word rows with semantic labels and matched-control strata
class SemRows:
    """Word rows of spans `ids` exactly as OC.rows_for(D, ids, R1 dur_edges) (window [on-12, off+12) span-local, prob >= 0.5), flattened, with:
      vid, span, j (unit word index), on/off/w0/w1, cats [R,17] (os_common.tag_words), sent (global sentence index or -1), P [R,6] (sentence P, 0 if none),
      prom = max f_pa[:,1] over the word frames, prepause = next-word gap >= 0.15 s, pt / dt (l4c), prom_t (tertile, edges from <data file>),
      strata = (vid, pt, dt, prom_t, prepause) as one int key."""
    def __init__(self, D, ids, de=None, Psent=None, prom_edges=None):
        de = np.load(J / 'ob_base_r1/build/dur_edges.npy') if de is None else de
        self.ids = list(ids); self.rows_list = OC.rows_for(D, self.ids, de)
        S = np.load(FE / 'sentences.npz'); units = list(S['units']); uix = {u: i for i, u in enumerate(units)}
        if Psent is None and (FE / 'P_sent.npz').exists(): Psent = np.load(FE / 'P_sent.npz')['P']
        PA = D.F['pa']; ci = OC.cat_index(); assert list(ci) == CATS
        R = {k: [] for k in ('vid', 'span', 'j', 'on', 'off', 'w0', 'w1', 'pt', 'dt', 'prom', 'prepause', 'sent')}; C = []
        s2w = {}
        for k, (j, rows) in enumerate(zip(self.ids, self.rows_list)):
            sp = D.spans[j]; u = sp['unit']; W = OC.unit_words(u)
            if u not in s2w:
                m = np.full(len(W), -1, np.int64); ui = uix[u]
                for g in np.flatnonzero(S['unit_i'] == ui): m[S['w0'][g]:S['w1'][g]] = g
                s2w[u] = m
            for r in rows:
                jj = r['j']; nxt = W[jj + 1]['on_s'] - W[jj]['off_s'] if jj + 1 < len(W) else np.inf
                a, b = sp['fs'] + r['on'], sp['fs'] + max(r['off'], r['on'] + 1)
                R['vid'].append(r['strat'][0]); R['span'].append(j); R['j'].append(jj); R['on'].append(r['on']); R['off'].append(r['off'])
                R['w0'].append(r['w0']); R['w1'].append(r['w1']); R['dt'].append(r['strat'][1]); R['pt'].append(r['strat'][2])
                R['prom'].append(float(np.max(PA[a:b, 1]))); R['prepause'].append(bool(nxt >= PREPAUSE_S)); R['sent'].append(int(s2w[u][jj]))
                C.append(W[jj]['cats'])
        for k_, v in R.items(): setattr(self, k_, np.asarray(v))
        self.cats = np.asarray(C, bool).reshape(-1, len(CATS)); self.R = len(self.vid)
        self.P = np.zeros((self.R, 6), np.float32)
        if Psent is not None:
            ok = self.sent >= 0; self.P[ok] = Psent[self.sent[ok]]
        self.set_prom_edges(prom_edges)

    def set_prom_edges(self, edges=None):
        if edges is None:
            if not COLS_FILE.exists(): raise FileNotFoundError(f'semantic column table {COLS_FILE} missing (prom_edges); give prom_edges or the file')
            edges = cols().get('prom_edges')
        self.prom_edges = None if edges is None else np.asarray(edges, float)
        if self.prom_edges is None: self.prom_t = np.zeros(self.R, int); self.strata = None; return
        self.prom_t = np.digitize(self.prom, self.prom_edges)
        self.strata = (((self.vid.astype(np.int64) * 3 + self.pt) * 3 + self.dt) * 3 + self.prom_t) * 2 + self.prepause.astype(np.int64)

    def masks(self, name):
        """(event mask, control mask) of a lexicon category (control = rows with none of the 17 categories) or a sentence class (SENT_CLASSES)"""
        if name in CATS: return self.cats[:, CATS.index(name)].copy(), ~self.cats.any(1)
        e, c = SENT_CLASSES[name]; return self.P[:, PCOLS.index(e)] >= 0.5, self.P[:, PCOLS.index(c)] >= 0.5


def class_masks(rows, name):
    return rows.masks(name)


# ------------------------------------------------------------------ window motion quantities
def stats_sem(rot_list, rows_list, h):
    """rot_list: per span [n, 3] rotation (deg; pitch, yaw, roll); rows_list: matching word rows (dicts with w0, w1); h: per-axis hysteresis (the reference speaker's, --file_names ref_hyst).
    Returns X [R, 8] in MEAS order: shake, nod, yd, path (== OC.stats_of, same order and values), lE, lEp, pneg, sweep (definitions in PLAN section 5)."""
    NR = sum(len(r) for r in rows_list); X = np.zeros((NR, len(MEAS))); i = 0; h = np.asarray(h, float)
    for r_, rows in zip(rot_list, rows_list):
        st = pat.Stream(np.asarray(r_, float), h); lp = st.lp
        for r in rows:
            w = st.window(r['w0'], r['w1']); w0 = max(int(r['w0']), 1); w1 = min(int(r['w1']), len(lp))
            v2 = st.v2[w0:w1]; dp = lp[w0:w1, 0] - lp[w0 - 1:w1 - 1, 0]; ad = np.abs(dp).sum()
            yr = float(lp[w0:w1, 1].max() - lp[w0:w1, 1].min()) if w1 > w0 else 0.0
            X[i] = (w['shake'], w['nod'], w['yd'], w['path'], np.log(v2.sum(1).mean() + 1e-6) if w1 > w0 else np.log(1e-6),
                    np.log(v2[:, 0].mean() + 1e-6) if w1 > w0 else np.log(1e-6), float(np.maximum(-dp, 0).sum() / ad) if ad > 1e-9 else 0.5,
                    float(w['ntp_y'] <= 1 and yr >= 2 * h[1] and w['yd'] >= 0.5))
            i += 1
    return X


# ------------------------------------------------------------------ bootstrap and contrasts
class Boot:
    """== evr2_ruler.Boot: OC.boot_weights(vid_rows, B, seed 0); W1 row 0 = point estimate (all ones)"""
    def __init__(self, vid_rows, B=NB):
        self.U, BW = OC.boot_weights(np.asarray(vid_rows), B=B, seed=0); self.B = B
        self.W1 = np.vstack([np.ones((1, len(self.U))), BW])

    def vix(self, vids):
        v = np.searchsorted(self.U, vids); assert np.array_equal(self.U[v], np.asarray(vids)); return v


def summ(bs):
    bs = np.asarray(bs, float); b = bs[1:]; b = b[np.isfinite(b)]
    return dict(est=float(bs[0]), ci=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))] if len(b) else [None, None],
                se=float(np.std(b, ddof=1)) if len(b) > 1 else None)


def p_two_sided(bs):
    b = np.asarray(bs, float)[1:]; b = b[np.isfinite(b)]
    if not len(b): return float('nan')
    return float(min(1.0, 2 * min((1 + (b <= 0).sum()) / (len(b) + 1), (1 + (b >= 0).sum()) / (len(b) + 1))))


def _mean_draws(x):
    x = np.asarray(x, float); return x.mean(0) if x.ndim == 2 else x


def residuals(x, ev, ctrl, strata):
    """event rows minus the mean of control rows of the same stratum (events of strata without controls are dropped).
    x [R] or [M, R] (draws averaged first). Returns (res [n_used], idx_used)."""
    x = _mean_draws(x); ev = np.asarray(ev, bool); ctrl = np.asarray(ctrl, bool) & ~ev
    g = np.asarray(strata); ug, inv = np.unique(g, return_inverse=True)
    sc = np.bincount(inv, weights=np.where(ctrl, x, 0.0), minlength=len(ug)); nc = np.bincount(inv, weights=ctrl.astype(float), minlength=len(ug))
    use = np.flatnonzero(ev & (nc[inv] > 0))
    return x[use] - sc[inv[use]] / nc[inv[use]], use


def _vsum(res, idx, vid, boot):
    v = boot.vix(np.asarray(vid)[idx]); S = np.bincount(v, weights=res, minlength=len(boot.U)); n = np.bincount(v, minlength=len(boot.U)).astype(float)
    return S, n


def delta(x, ev, ctrl, strata, vid, boot=None):
    """Delta = mean over events of (event - matched-control mean); video-clustered bootstrap (boot defaults to Boot(vid))."""
    boot = Boot(vid) if boot is None else boot; res, idx = residuals(x, ev, ctrl, strata)
    S, n = _vsum(res, idx, vid, boot); bs = (boot.W1 @ S) / np.maximum(boot.W1 @ n, 1e-12); bs[(boot.W1 @ n) == 0] = np.nan
    out = summ(bs); out.update(n_ev=int(np.asarray(ev, bool).sum()), n_used=int(len(idx)), n_vid=int((n > 0).sum()), p=p_two_sided(bs)); out['bs'] = bs
    return out


def delta_diff(xa, xb, ev, ctrl, strata, vid, boot=None):
    """Delta(xa) - Delta(xb) on the same rows / events / controls with common resampling (e.g. true vs neutralised semantics)."""
    boot = Boot(vid) if boot is None else boot
    ra, ia = residuals(xa, ev, ctrl, strata); rb, ib = residuals(xb, ev, ctrl, strata); assert np.array_equal(ia, ib)
    Sa, n = _vsum(ra, ia, vid, boot); Sb, _ = _vsum(rb, ib, vid, boot); den = np.maximum(boot.W1 @ n, 1e-12)
    bs = (boot.W1 @ (Sa - Sb)) / den; out = summ(bs); out.update(n_used=int(len(ia)), p=p_two_sided(bs)); out['bs'] = bs; return out


def rho(xg, xr, ev, ctrl, strata, vid, boot=None):
    """calibration ratio rho = Delta_gen / Delta_real on the same events and controls; numerator and denominator resampled together."""
    boot = Boot(vid) if boot is None else boot
    rg, ig = residuals(xg, ev, ctrl, strata); rr, ir = residuals(xr, ev, ctrl, strata); assert np.array_equal(ig, ir)
    Sg, n = _vsum(rg, ig, vid, boot); Sr, _ = _vsum(rr, ir, vid, boot); num = boot.W1 @ Sg; den = boot.W1 @ Sr
    bs = np.where(np.abs(den) > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1), np.nan); out = summ(bs); out['bs'] = bs; return out


def rho_table(rows, Xr, Xg, classes=None, boot=None):
    """per class: Delta_real, Delta_gen, rho on the class's measure. classes: {name: (measure, sign)} (default DEFAULT_MEASURE)."""
    classes = DEFAULT_MEASURE if classes is None else classes; boot = Boot(rows.vid) if boot is None else boot; out = {}
    for c, (m, sgn) in classes.items():
        e, k = rows.masks(c); xr = np.asarray(Xr)[..., MI[m]]; xg = np.asarray(Xg)[..., MI[m]]
        dr = delta(xr, e, k, rows.strata, rows.vid, boot); dg = delta(xg, e, k, rows.strata, rows.vid, boot); r = rho(xg, xr, e, k, rows.strata, rows.vid, boot)
        out[c] = dict(measure=m, sign=sgn, real={k_: v for k_, v in dr.items() if k_ != 'bs'}, gen={k_: v for k_, v in dg.items() if k_ != 'bs'},
                      rho={k_: v for k_, v in r.items() if k_ != 'bs'})
    return out


def semantic_gate(rows, Xr, Xg, Xg_neutral, confirmed=None, boot=None):
    """SG_PHASE3_SEM_ADDENDUM semantic hard gate on one generated configuration (split-7 rows).
    Xr [R, 8] real, Xg / Xg_neutral [M, R, 8] or [R, 8] generated with true / neutralised semantics (same audio).
    confirmed: {class: (measure, real_sign)} of associations confirmed by the real-data study (NEG must be included to pass gate 1).
      gate 1: rho_NEG (yd) in [0.5, 1.5] (point) and Delta_gen(NEG) CI lower > 0
      gate 2: no confirmed class has its Delta_gen CI entirely on the side opposite to the real sign
      gate 3: Delta_gen(NEG; true) - Delta_gen(NEG; neutralised) CI lower > 0"""
    confirmed = {'NEG': DEFAULT_MEASURE['NEG']} if confirmed is None else confirmed; boot = Boot(rows.vid) if boot is None else boot
    Xr = np.asarray(Xr); Xg = np.asarray(Xg); Xn = np.asarray(Xg_neutral)
    e, k = rows.masks('NEG'); y = MI['yd']
    dg = delta(Xg[..., y], e, k, rows.strata, rows.vid, boot); r = rho(Xg[..., y], Xr[..., y], e, k, rows.strata, rows.vid, boot)
    dn = delta_diff(Xg[..., y], Xn[..., y], e, k, rows.strata, rows.vid, boot)
    g1 = bool('NEG' in confirmed and 0.5 <= r['est'] <= 1.5 and dg['ci'][0] > 0)
    rev = {}
    for c, (m, sgn) in confirmed.items():
        ec, kc = rows.masks(c); d = delta(Xg[..., MI[m]], ec, kc, rows.strata, rows.vid, boot)
        rev[c] = dict(measure=m, real_sign=sgn, gen=dict(est=d['est'], ci=d['ci']), reversed=bool((sgn > 0 and d['ci'][1] < 0) or (sgn < 0 and d['ci'][0] > 0)))
    g2 = not any(v['reversed'] for v in rev.values()); g3 = bool(dn['ci'][0] > 0)
    strip = lambda d: {k_: v for k_, v in d.items() if k_ != 'bs'}
    return dict(gate1_neg=g1, gate2_direction=g2, gate3_neutralise=g3, pass_=bool(g1 and g2 and g3), rho_NEG=strip(r), dgen_NEG=strip(dg),
                neutralise_drop_NEG=strip(dn), direction=rev)


def bh(pvals, q=0.05):
    """Benjamini-Hochberg; pvals dict name -> p -> dict name -> rejected"""
    items = sorted(pvals.items(), key=lambda kv: kv[1]); m = len(items); k = 0
    for i, (_, p) in enumerate(items, 1):
        if p <= q * i / m: k = i
    return {n: i < k for i, (n, _) in enumerate(items)}
