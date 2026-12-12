#!/usr/bin/env python3
"""r37 semantic readout on HDTF spans.  CPU (any job wrapper), project environment, python -I -B.
Port of p3sem.SemRows to explicit inputs (word list, span start a, length n, span-local pa, recording id): the statements of OC.span_words, l4c.word_table
and SemRows.__init__ are copied with D.F / OC.unit_words replaced by the explicit arguments; stats_sem / residuals / delta / rho / delta_diff / Boot are
p3sem's own functions (imported).  Fixed instruments: reference-speaker dur_edges, prom_edges (<data file>), H_REF hysteresis.
  gate      G-SEMPORT: port on reference-speaker split-7 real streams == p3sem.SemRows (rows / strata / X / Delta_real(NEG|yd)) bitwise
  readout   --arms NAME=GENFILE ... (pool: ZSX PT / PT-SEMNULL on the 14 va persons + Jeff test; jeff: FTJ arms on the Jeff test span)
            -> out/SEM_<tag>.json (+ DH/sem/BOOT_SEM_<tag>.npz)"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r37_hdtfid/scripts/r37_sem.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import os, sys, json, time, argparse, hashlib, pickle, re
from pathlib import Path
import numpy as np
J = Path(_gtpaths.src('J')); C37 = J / 'r37_hdtfid'; DH = Path(_gtpaths.src('RT/r37_hdtfid'))
D30 = Path(_gtpaths.src('RT/r30_hdtf'))
pass; pass
from gtlib.sg import p3sem as PS                                                                          # noqa: E402  (semantic metric functions)
OC = PS.OC
from gtlib.ob import l4c                                                                                  # noqa: E402
from gtlib.ob import os_common as O                                                                       # noqa: E402
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
FPS = 25; DE = np.load(J / 'ob_base_r1/build/dur_edges.npy'); H = np.load(J / 'ob_base_r1/build' / _gtpaths.fname('ref_hyst'))   # == p2b_common.H_REF
INDEX_AB = D30 / 'b4' / _gtpaths.fname('ab_index')   # HDTF AB shard index (set by the caller)


def words_hdtf(unit):
    """snapped ASR -> dicts with tok / cats via os_common.tag_words"""
    W = json.load(open(D30 / 'asr_snapped' / f'{unit}.json'))['words']; raw = [w['word'] for w in W]
    if not raw: return []
    toks, Cc, sid, pos, isq = O.tag_words(raw)
    return [dict(on_s=float(w['start']), off_s=float(w['end']), word=w['word'], prob=float(w.get('prob', 1.0)), tok=t, cats=Cc[i]) for i, (w, t) in enumerate(zip(W, toks))]


def span_words(W, a, n):
    """== OC.span_words statements (W given)"""
    ci = OC.cat_index(); out = []
    for j, w in enumerate(W):
        s, e = int(round(w['on_s'] * FPS)), int(round(w['off_s'] * FPS))
        if not w['tok'] or s - a < 0 or e - a >= n: continue
        lab = next((c for c in OC.PRI if w['cats'][ci[c]]), None)
        out.append((j, s - a, e - a, w['word'], w['prob'], lab))
    return out


class Rows:
    """== p3sem.SemRows statements on explicit spans: list of dict(W, a, n, pa [n,>=2] span-local, vid int).  P (sentence) not used (NEG is a lexicon class)."""
    def __init__(self, spans, prom_edges=None):
        self.rows_list = [l4c.word_table(span_words(sp['W'], sp['a'], sp['n']), sp['n'], DE, vid=int(sp['vid'])) for sp in spans]
        R = {k: [] for k in ('vid', 'span', 'j', 'on', 'off', 'w0', 'w1', 'pt', 'dt', 'prom', 'prepause')}; Cc = []
        for k, (sp, rows) in enumerate(zip(spans, self.rows_list)):
            W = sp['W']; PA = np.asarray(sp['pa'])
            for r in rows:
                jj = r['j']; nxt = W[jj + 1]['on_s'] - W[jj]['off_s'] if jj + 1 < len(W) else np.inf
                a_, b_ = r['on'], max(r['off'], r['on'] + 1)
                R['vid'].append(r['strat'][0]); R['span'].append(k); R['j'].append(jj); R['on'].append(r['on']); R['off'].append(r['off'])
                R['w0'].append(r['w0']); R['w1'].append(r['w1']); R['dt'].append(r['strat'][1]); R['pt'].append(r['strat'][2])
                R['prom'].append(float(np.max(PA[a_:b_, 1]))); R['prepause'].append(bool(nxt >= PS.PREPAUSE_S)); Cc.append(W[jj]['cats'])
        for k_, v in R.items(): setattr(self, k_, np.asarray(v))
        self.cats = np.asarray(Cc, bool).reshape(-1, len(PS.CATS)); self.R = len(self.vid)
        edges = PS.cols().get('prom_edges') if prom_edges is None else prom_edges
        self.prom_edges = np.asarray(edges, float); self.prom_t = np.digitize(self.prom, self.prom_edges)
        self.strata = (((self.vid.astype(np.int64) * 3 + self.pt) * 3 + self.dt) * 3 + self.prom_t) * 2 + self.prepause.astype(np.int64)

    def masks(self, name):
        return self.cats[:, PS.CATS.index(name)].copy(), ~self.cats.any(1)


def cmd_gate2(A):
    pass
    from gtlib.core import p3_common as P3
    C = P3.C; D = C.data(); ids, T, vid = C.split_info(7); de = np.load(C.DUR_EDGES); h = np.load(C.H_REF)
    ref = PS.SemRows(D, ids)
    spans = []
    for j in ids:
        sp = D.spans[int(j)]; u = sp['unit']
        spans.append(dict(W=OC.unit_words(u), a=sp['a'], n=sp['n'], pa=np.asarray(D.F['pa'][sp['fs']:sp['fs'] + sp['n']]), vid=int(u[3:])))
    ours = Rows(spans)
    chk = {}
    for k in ('vid', 'j', 'on', 'off', 'w0', 'w1', 'pt', 'dt', 'prom', 'prepause', 'cats', 'strata', 'prom_t'):
        chk[k] = bool(np.array_equal(getattr(ours, k), getattr(ref, k)))
    chk['span'] = bool(np.array_equal(np.asarray(ids)[ours.span], ref.span))
    rr = [np.asarray(D.F['pose'][D.spans[int(j)]['fs']:D.spans[int(j)]['fs'] + D.spans[int(j)]['n'], :3], np.float32) for j in ids]
    Xa = PS.stats_sem(rr, ours.rows_list, h); Xb = PS.stats_sem(rr, ref.rows_list, h); chk['X'] = bool(np.array_equal(Xa, Xb))
    bt = PS.Boot(ours.vid); e, kk = ours.masks('NEG'); e2, k2 = ref.masks('NEG')
    da = PS.delta(Xa[:, PS.MI['yd']], e, kk, ours.strata, ours.vid, bt); db = PS.delta(Xb[:, PS.MI['yd']], e2, k2, ref.strata, ref.vid, PS.Boot(ref.vid))
    chk['delta_real_NEG_yd'] = [da['est'], db['est'], da['ci'], db['ci']]; chk['delta_equal'] = bool(abs(da['est'] - db['est']) <= 1e-9 and np.allclose(da['ci'], db['ci'], atol=1e-9, rtol=0))
    ok = all(v for k, v in chk.items() if isinstance(v, bool))
    res = dict(gate='G-SEMPORT', n_rows=[int(ours.R), int(ref.R)], n_neg=int(e.sum()), checks=chk, h_md5=PS.amd5(h), PASS=bool(ok), code=fmd5(__file__))
    (C37 / 'gates').mkdir(exist_ok=True); json.dump(res, open(C37 / 'gates/G-SEMPORT.json', 'w'), indent=1, default=str); log('G-SEMPORT', ok, chk)
    sys.exit(0 if ok else 3)


# ------------------------------------------------------------------ readout
def load_spans(target):
    """pool: Jeff test span + every va span (load_hdtf order, nseg >= 17); jeff: Jeff test only.  Order = r37_gen.targets order."""
    jd = pickle.load(open(DH / 'b4/JeffFlake.pkl', 'rb')); js = [s for s in jd['spans'] if s['role'] == 'test'][0]
    out = [('JeffTest', js)]
    if target == 'pool':
        ix = json.load(open(INDEX_AB))
        for p in sorted(ix['persons']):
            e = ix['persons'][p]
            if e['role'] != 'va': continue
            f = Path(e['file']); pass; d = pickle.load(open(f, 'rb'))
            for s in d['spans']:
                if int(s['nseg']) >= 17 and s['role'] == 'va': out.append((p, s))
    recs = sorted({s['video'] if 'video' in s else s['unit'].rsplit('_', 1)[0] for _, s in out[1:]})
    vid_of = {r: 1 + i for i, r in enumerate(recs)}
    sp = []
    for nm, s in out:
        rec = 'JeffFlake' if nm == 'JeffTest' else s['video']; v = 0 if nm == 'JeffTest' else vid_of[rec]
        sp.append(dict(W=words_hdtf(s['unit']), a=int(s['a']), n=int(s['n']), pa=np.asarray(s['frames']['pa']), vid=v, rot=np.asarray(s['frames']['pose'][:, :3], np.float32),
                       name=nm, unit=s['unit'], rec=rec))
    return sp


def cmd_readout(A):
    sp = load_spans(A.target); rows = Rows(sp); T = [s['n'] for s in sp]
    Xr = PS.stats_sem([s['rot'] for s in sp], rows.rows_list, H)
    XG = {}; meta = {}
    for spec in A.arms:
        nm, p = spec.split('=', 1); z = np.load(p); rot = z['rot']; off = z['off']; assert list(np.diff(off)) == T, (nm, list(np.diff(off))[:5], T[:5])
        XG[nm] = np.stack([PS.stats_sem([rot[d, off[i]:off[i + 1]] for i in range(len(T))], rows.rows_list, H) for d in range(rot.shape[0])])
        meta[nm] = dict(file=p, md5=fmd5(p), draws=int(rot.shape[0]))
    out = dict(kind='R37_SEM', target=A.target, plan='e2ccc8adc362968917b88ddce8b852c7', code=fmd5(__file__), n_rows=int(rows.R), spans=[(s['name'], s['unit'], s['a'], s['n'], s['vid']) for s in sp],
               arms=meta, readings={})
    if A.target == 'pool':
        boot = PS.Boot(rows.vid); out['boot'] = dict(kind='recording-cluster (OC.boot_weights seed 0, B 2000)', n_clusters=int(len(boot.U)))
    else:
        rng = np.random.default_rng(37019); boot = PS.Boot(rows.vid)                     # one recording: replace weights by a row-level bootstrap over event rows
        out['boot'] = dict(kind='single recording: cluster CI undefined; row-level bootstrap (default_rng 37019, B 2000) over NEG event rows', n_clusters=1)
    BS = {}
    for c, m in (('NEG', 'yd'), ('NEG', 'shake')):
        e, k = rows.masks(c); xr = Xr[:, PS.MI[m]]; rec = dict(n_events=int(e.sum()))
        if A.target == 'jeff':
            res_r, idx = PS.residuals(xr, e, k, rows.strata); n = len(idx); rec['n_used'] = n
            W = np.vstack([np.ones((1, n)), rng.multinomial(n, np.full(n, 1 / n), size=2000).astype(float)]) if n else np.zeros((1, 0))
            def dl(x):
                r_, i_ = PS.residuals(x, e, k, rows.strata); assert np.array_equal(i_, idx); return (W @ r_) / max(n, 1)
            rec['real'] = PS.summ(dl(xr)) if n else None
            for nm, X in XG.items():
                g = dl(X[..., PS.MI[m]]) if n else None; rr_ = dl(xr) if n else None
                rec[nm] = dict(delta=PS.summ(g) if n else None, rho=PS.summ(np.where(np.abs(rr_) > 1e-12, g / np.where(np.abs(rr_) > 1e-12, rr_, 1), np.nan)) if n else None)
            out['readings'][f'{c}|{m}'] = rec; continue
        dr = PS.delta(xr, e, k, rows.strata, rows.vid, boot); rec['real'] = {a: b for a, b in dr.items() if a != 'bs'}; BS[f'real__{c}|{m}'] = dr['bs']
        for nm, X in XG.items():
            xg = X[..., PS.MI[m]]; dg = PS.delta(xg, e, k, rows.strata, rows.vid, boot); r = PS.rho(xg, xr, e, k, rows.strata, rows.vid, boot)
            rec[nm] = dict(delta={a: b for a, b in dg.items() if a != 'bs'}, rho={a: b for a, b in r.items() if a != 'bs'}); BS[f'{nm}__{c}|{m}__delta'] = dg['bs']; BS[f'{nm}__{c}|{m}__rho'] = r['bs']
        for pair in A.pairs:
            a_, b_ = pair.split('-', 1)
            dd = PS.delta_diff(XG[a_][..., PS.MI[m]], XG[b_][..., PS.MI[m]], e, k, rows.strata, rows.vid, boot)
            drho = BS[f'{a_}__{c}|{m}__rho'] - BS[f'{b_}__{c}|{m}__rho']
            rec[f'{a_}-{b_}'] = dict(delta_diff={x: y for x, y in dd.items() if x != 'bs'}, rho_diff=PS.summ(drho), rho_diff_p=PS.p_two_sided(drho))
        out['readings'][f'{c}|{m}'] = rec
    (C37 / 'out').mkdir(exist_ok=True); (DH / 'sem').mkdir(exist_ok=True)
    if BS: np.savez_compressed(DH / 'sem' / f'BOOT_SEM_{A.tag}.npz', **BS)
    json.dump(out, open(C37 / 'out' / f'SEM_{A.tag}.json', 'w'), indent=1, default=float); log('wrote', A.tag, json.dumps(out['readings'].get('NEG|yd', {}), default=float)[:600])


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('cmd', choices=['gate', 'readout']); ap.add_argument('--target', default='pool', choices=['pool', 'jeff'])
    ap.add_argument('--arms', nargs='*', default=[]); ap.add_argument('--pairs', nargs='*', default=[]); ap.add_argument('--tag', default='POOL'); A = ap.parse_args()
    {'gate': cmd_gate2, 'readout': cmd_readout}[A.cmd](A)
