"""Lens 4 shared: reference-speaker spans, detector thresholds, word windows / strata, event effects with video-clustered bootstrap."""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/ob_base_r1/scripts/l4c.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import sys, pickle, re
from pathlib import Path
import numpy as np
HERE = Path(_SRC).resolve().parent; ROOT = HERE.parent; DATA = ROOT / 'data'; OUT = ROOT / 'out'
pass
from gtlib.ob import pat  # noqa: E402
J = Path ( _gtpaths.src('J') )
PY_SITE = _gtpaths.src('HDD/.scratch_r91/pysite')
LABELS = ('NEG', 'SELF', 'WE', 'NUM', 'THANK', 'ADDR')
_S = {}


def spans():
    if 'S' not in _S: _S['S'] = pickle.load(open(DATA / 'ob_spans.pkl', 'rb'))
    return _S['S']


def meta():
    if 'M' not in _S: _S['M'] = pickle.load(open(DATA / 'ob_meta.pkl', 'rb'))
    return _S['M']


def h_from(rots):
    """per-axis median swing amplitude at 0.3 deg hysteresis (PLAN)"""
    sw = [[], [], []]
    for r in rots:
        lp = pat.lowpass(r)
        for a in range(3): sw[a].append(pat.swings(lp[:, a], 0.3))
    return np.array([np.median(np.concatenate(s)) for s in sw])


def h_ref():
    if 'h' not in _S:
        f = DATA / _gtpaths.fname('ref_hyst')
        if f.exists(): _S['h'] = np.load(f)
        else: _S['h'] = h_from([s['rot'] for s in spans() if s['split'] <= 7]); np.save(f, _S['h'])
    return _S['h']


def dur_edges():
    if 'de' not in _S:
        d = [b - a for s in spans() if s['split'] <= 7 for j, a, b, w, p, l in s['words'] if p >= 0.5]
        _S['de'] = np.percentile(d, [100 / 3, 200 / 3])
    return _S['de']


def word_table(words, n, de, minp=0.5, vid=0):
    """words: list (j, on, off, word, prob, label) span-local -> structured rows with window, stratum pieces.
    Only words whose window [on-12, off+12) lies inside [1, n)."""
    W = [w for w in words if w[4] >= minp]
    rows = []
    # phrases: gap < 0.3 s (7.5 frames)
    ph = []; cur = []
    for w in W:
        if cur and w[1] - cur[-1][2] >= 7.5: ph.append(cur); cur = []
        cur.append(w)
    if cur: ph.append(cur)
    for p in ph:
        L = len(p)
        for i, w in enumerate(p):
            j, on, off, wd, pr, lb = w; w0, w1 = on - 12, off + 12
            if w0 < 1 or w1 > n: continue
            pos = 0.5 if L == 1 else i / (L - 1); pt = 0 if pos < 1 / 3 else (1 if pos < 2 / 3 else 2)
            dt = int(np.searchsorted(de, off - on, 'right'))
            rows.append(dict(j=j, on=on, off=off, w0=w0, w1=w1, word=wd, label=lb, strat=(vid, dt, pt)))
    return rows


def event_delta(x, labels, strata, vids, target, ctrl_mask=None):
    """x [N] window values; labels [N] (str or None); strata list of tuples; vids [N].  Returns per-event deltas and their video ids.
    control = label None (or ctrl_mask)."""
    x = np.asarray(x, float); lab = np.array([l if l is not None else '' for l in labels]); vids = np.asarray(vids)
    ctrl = (lab == '') if ctrl_mask is None else np.asarray(ctrl_mask)
    st = np.array([hash(s) for s in strata])
    cm = {}
    for s in np.unique(st[ctrl]): m = ctrl & (st == s); cm[s] = x[m].mean()
    ev = np.flatnonzero(lab == target) if isinstance(target, str) else np.flatnonzero(np.asarray(target))
    ev = ev[[st[i] in cm for i in ev]] if len(ev) else ev
    d = np.array([x[i] - cm[st[i]] for i in ev]); return d, vids[ev], ev


def boot_mean(d, vids, nb=2000, seed=0):
    """video-clustered bootstrap of the mean of d"""
    d = np.asarray(d, float); vids = np.asarray(vids); u = np.unique(vids)
    if len(d) == 0: return np.nan, (np.nan, np.nan)
    idx = {v: np.flatnonzero(vids == v) for v in u}; rng = np.random.default_rng(seed); bs = []
    for _ in range(nb):
        pick = rng.choice(u, len(u)); ii = np.concatenate([idx[v] for v in pick]); bs.append(d[ii].mean())
    return float(d.mean()), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def boot_ratio(dn, vn, dd, vd, nb=2000, seed=0):
    """ratio of means (numerator events / denominator events) with common video resampling"""
    u = np.unique(np.r_[vn, vd]); rng = np.random.default_rng(seed); bs = []
    In = {v: np.flatnonzero(vn == v) for v in u}; Id = {v: np.flatnonzero(vd == v) for v in u}
    for _ in range(nb):
        pick = rng.choice(u, len(u)); a = np.concatenate([In[v] for v in pick]); b = np.concatenate([Id[v] for v in pick])
        if len(a) and len(b) and abs(dd[b].mean()) > 1e-9: bs.append(dn[a].mean() / dd[b].mean())
    return float(dn.mean() / dd.mean()), (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def window_stats(stream, rows):
    return [stream.window(r['w0'], r['w1']) for r in rows]


FR_NEG = {'pas', 'jamais', 'rien', 'non', 'aucun', 'aucune', 'nul', 'nulle', 'ni'}
FR_NEG_AFTER_NE = {'plus', 'personne'}


def norm_fr(w):
    return re.sub(r"[^a-zà-ÿ0-9'%]", '', w.lower().replace('’', "'"))


def fr_labels(words):
    """French lexicon labels (PLAN): NEG; WE (nous, notre, nos); SELF (je, j', moi, me, m', mon, ma, mes); NUM digits/number words"""
    nw = [norm_fr(w['word']) for w in words]; out = []
    numw = {'un', 'deux', 'trois', 'quatre', 'cinq', 'six', 'sept', 'huit', 'neuf', 'dix', 'cent', 'cents', 'mille', 'million', 'millions', 'milliard', 'milliards'}
    for i, w in enumerate(nw):
        lb = None
        prev = nw[max(0, i - 4):i]
        if (w in FR_NEG and not (w in ('nul', 'nulle') and i > 0 and nw[i - 1] == 'sans')) or (w in FR_NEG_AFTER_NE and any(p in ('ne', "n'") or p.startswith("n'") for p in prev)): lb = 'NEG'   # PLAN rev 1
        elif w in ('nous', 'notre', 'nos', '-nous'): lb = 'WE'
        elif w in ('je', "j'", 'moi', 'mon', 'ma', 'mes'): lb = 'SELF'
        elif re.match(r'^\d', w): lb = 'NUM'
        out.append(lb)
    return out
