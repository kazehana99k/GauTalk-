#!/usr/bin/env python3
"""r40 semantic readout.  CPU (any job wrapper), project environment, python -I -B.
r37_sem.Rows / words_hdtf (imported READ-ONLY; port gated by r37 G-SEMPORT) and p3sem stats_sem / residuals / delta / delta_diff / rho / Boot unchanged.
NEG events (os_common lexicon + n't, prob >= 0.5), measure yd (and shake); strata (recording, pt, dt, prom_t, prepause); reference-speaker dur_edges / prom_edges / H_REF fixed.
  per person : controls fixed, row-level bootstrap over the person's used NEG event rows (PS.Boot over row ids = OC.boot_weights seed 0, B 2000)
  pooled     : all persons' rows together (strata by global recording id), person-cluster bootstrap (PS.Boot over person ids, seed 0, B 2000)
  targets    : test (r40 test pieces; arms FTSF FTSFNULL PT PTNULL SC) and all (original AB spans; arms PTALL PTALLNULL)
  gate       G-SEMPORT40: per-person path on the r37 Jeff test span with r37 OURS / OURSNULL; replicate 0 (point estimates) == r37 out/SEM_JEFF.json
-> out/SEM_R40.json (+ DH/sem/BOOT_SEM_R40.npz)"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r40_multiid/scripts/r40_sem.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import os, sys, json, time, hashlib, pickle
from pathlib import Path
import numpy as np
J = Path(_gtpaths.src('J')); C40 = J / 'r40_multiid'; DH = Path(_gtpaths.src('RT/r40_multiid'))
R37 = Path(_gtpaths.src('RT/r37_hdtfid'))
pass
from gtlib.gen import r37_sem as S37                                                                       # noqa: E402  (read-only import)
PS = S37.PS
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
PLAN_MD5 = '8a01e50e425802aa8357c2e9e496fdc3'; H = S37.H
TEST_ARMS = ('FTSF', 'FTSFNULL', 'PT', 'PTNULL', 'SC'); ALL_ARMS = ('PTALL', 'PTALLNULL')
TEST_PAIRS = (('FTSF', 'FTSFNULL'), ('PT', 'PTNULL'), ('FTSF', 'PT'), ('SC', 'FTSF')); ALL_PAIRS = (('PTALL', 'PTALLNULL'),)
MEAS = (('NEG', 'yd'), ('NEG', 'shake'))


def span_rec(s, vid):
    return dict(W=S37.words_hdtf(s['unit']), a=int(s['a']), n=int(s['n']), pa=np.asarray(s['frames']['pa']), vid=int(vid), rot=np.asarray(s['frames']['pose'][:, :3], np.float32),
                unit=s['unit'], rec=s['video'])


TEST_SHARDS = DH / 'b4'                   # per-person shards <P>.pkl (target 'test'); read_s11 --real_shards sets it


def person_spans(p, target, recid):
    if target == 'test':
        d = pickle.load(open(Path(TEST_SHARDS) / f'{p}.pkl', 'rb')); ss = [s for s in d['spans'] if s['role'] == 'test' and int(s['nseg']) >= 17]
    else:
        sp = json.load(open(_gtpaths.split_file()))['persons'][p]   # person split file (target 'all' reads the person's original shard from it)
        d = pickle.load(open(sp['shard'], 'rb')); ss = [s for s in d['spans'] if int(s['nseg']) >= 17]
    assert d['person'] == p
    return [span_rec(s, recid.setdefault(s['video'], len(recid))) for s in ss]


def arm_X(rot, off, spans, rows):
    T = [s['n'] for s in spans]; assert list(np.diff(off)) == T, (list(np.diff(off))[:5], T[:5])
    return np.stack([PS.stats_sem([rot[d, off[i]:off[i + 1]] for i in range(len(T))], rows.rows_list, H) for d in range(rot.shape[0])])


def readout(rows, Xr, XG, pairs, clus):
    """clus: per-row cluster id (None -> row-level bootstrap over used event rows)"""
    out = {}; BS = {}
    for c, m in MEAS:
        e, k = rows.masks(c); xr = Xr[:, PS.MI[m]]; rec = dict(n_events=int(e.sum()))
        res, idx = PS.residuals(xr, e, k, rows.strata); rec['n_used'] = int(len(idx))
        if len(idx) == 0: out[f'{c}|{m}'] = rec; continue
        vid = np.arange(rows.R) if clus is None else np.asarray(clus)
        boot = PS.Boot(vid[idx]) if clus is None else PS.Boot(vid)
        dr = PS.delta(xr, e, k, rows.strata, vid, boot); rec['real'] = {a: b for a, b in dr.items() if a != 'bs'}; BS[f'real__{c}|{m}'] = dr['bs']
        for nm, X in XG.items():
            xg = X[..., PS.MI[m]]; dg = PS.delta(xg, e, k, rows.strata, vid, boot); r = PS.rho(xg, xr, e, k, rows.strata, vid, boot)
            rec[nm] = dict(delta={a: b for a, b in dg.items() if a != 'bs'}, rho={a: b for a, b in r.items() if a != 'bs'}); BS[f'{nm}__{c}|{m}__delta'] = dg['bs']; BS[f'{nm}__{c}|{m}__rho'] = r['bs']
        for a_, b_ in pairs:
            dd = PS.delta_diff(XG[a_][..., PS.MI[m]], XG[b_][..., PS.MI[m]], e, k, rows.strata, vid, boot); BS[f'{a_}-{b_}__{c}|{m}__ddiff'] = dd['bs']
            rec[f'{a_}-{b_}'] = dict(delta_diff={x: y for x, y in dd.items() if x != 'bs'}, rho_diff=PS.summ(BS[f'{a_}__{c}|{m}__rho'] - BS[f'{b_}__{c}|{m}__rho']))
        if clus is not None: rec['n_clusters'] = int(len(boot.U))
        out[f'{c}|{m}'] = rec
    return out, BS


def cmd_gate():
    jd = pickle.load(open(R37 / 'b4/JeffFlake.pkl', 'rb')); s = [x for x in jd['spans'] if x['role'] == 'test'][0]; s = dict(s, video='JeffFlake')
    sp = [span_rec(s, 0)]; rows = S37.Rows(sp); Xr = PS.stats_sem([x['rot'] for x in sp], rows.rows_list, H); XG = {}
    for nm in ('OURS', 'OURSNULL'):
        z = np.load(R37 / 'gen' / f'{nm}.npz'); XG[nm] = arm_X(z['rot'], z['off'], sp, rows)
    ours, _ = readout(rows, Xr, XG, (('OURS', 'OURSNULL'),), None); ref = json.load(open(J / 'r37_hdtfid/out/SEM_JEFF.json'))['readings']
    chk = {}
    for key in ('NEG|yd', 'NEG|shake'):
        o, r = ours[key], ref[key]; chk[key] = dict(n_events=[o['n_events'], r['n_events']], n_used=[o['n_used'], r['n_used']], real=[o['real']['est'], r['real']['est']])
        for nm in ('OURS', 'OURSNULL'):
            chk[key][nm] = dict(delta=[o[nm]['delta']['est'], r[nm]['delta']['est']], rho=[o[nm]['rho']['est'], r[nm]['rho']['est']])
    flat = []
    for v in chk.values():
        flat += [abs(v['real'][0] - v['real'][1])] + [abs(v[n][q][0] - v[n][q][1]) for n in ('OURS', 'OURSNULL') for q in ('delta', 'rho')]
        flat += [0.0 if v['n_events'][0] == v['n_events'][1] and v['n_used'][0] == v['n_used'][1] else np.inf]
    ok = bool(max(flat) <= 1e-9)
    json.dump(dict(gate='G-SEMPORT40', checks=chk, worst=float(max(flat)), PASS=ok, code=fmd5(__file__)), open(C40 / 'gates/G-SEMPORT40.json', 'w'), indent=1, default=float)
    log('G-SEMPORT40', ok, max(flat)); sys.exit(0 if ok else 3)


def cmd_persons():
    t0 = time.time(); P = sorted(json.load(open(_gtpaths.split_file()))['persons'])
    out = dict(kind='R40_SEM', plan=PLAN_MD5, code=fmd5(__file__), persons={}, pooled={}); BSALL = {}
    GF = json.load(open(C40 / 'out/GENFAIL_R40.json'))['fail']                             # GEN-FAIL arms are absent per person and dropped from the pooled readout
    for target, arms, pairs in (('test', TEST_ARMS, TEST_PAIRS), ('all', ALL_ARMS, ALL_PAIRS)):
        parms = tuple(a for a in arms if not any(a in GF.get(p, []) for p in P)); ppairs = tuple((x, y) for x, y in pairs if x in parms and y in parms)
        recid = {}; SP, XR, XGs, PER = [], [], {a: [] for a in parms}, []
        for p in P:
            sp = person_spans(p, target, recid); rows = S37.Rows(sp); Xr = PS.stats_sem([x['rot'] for x in sp], rows.rows_list, H); XG = {}
            arms_p = tuple(a for a in arms if a not in GF.get(p, [])); pairs_p = tuple((x, y) for x, y in pairs if x in arms_p and y in arms_p)
            assert all((DH / 'gen' / p / f'{a}.npz').exists() == (a in arms_p) for a in arms), p
            for a in arms_p:
                f = DH / 'gen' / p / f'{a}.npz'; z = np.load(f); XG[a] = arm_X(z['rot'], z['off'], sp, rows)
            rd, bs = readout(rows, Xr, XG, pairs_p, None)
            out['persons'].setdefault(p, {})[target] = dict(n_rows=int(rows.R), n_spans=len(sp), recordings=sorted({x['rec'] for x in sp}), readings=rd, gen_fail=[a for a in arms if a not in arms_p],
                                                            arms={a: dict(file=str(DH / 'gen' / p / f'{a}.npz'), md5=fmd5(DH / 'gen' / p / f'{a}.npz')) for a in arms_p})
            for k, v in bs.items(): BSALL[f'{target}__{p}__{k}'] = v
            SP += sp; XR.append(Xr); PER += [P.index(p)] * int(rows.R)
            for a in parms: XGs[a].append(XG[a])
            log(target, p, rd['NEG|yd'].get('n_used'), {pr: round(rd['NEG|yd'][pr]['delta_diff']['est'], 3) for pr in [f'{x}-{y}' for x, y in pairs_p] if pr in rd['NEG|yd']})
        rows = S37.Rows(SP); Xr = np.concatenate(XR); XG = {a: np.concatenate(v, axis=1) for a, v in XGs.items()}; per = np.asarray(PER)
        assert len(per) == rows.R and Xr.shape[0] == rows.R
        rd, bs = readout(rows, Xr, XG, ppairs, per); out['pooled'][target] = dict(n_rows=int(rows.R), n_persons=len(P), n_recordings=len(recid), arms=list(parms), readings=rd)
        for k, v in bs.items(): BSALL[f'{target}__POOLED__{k}'] = v
    (DH / 'sem').mkdir(exist_ok=True); np.savez_compressed(DH / 'sem/BOOT_SEM_R40.npz', **BSALL)
    out['boot_file'] = str(DH / 'sem/BOOT_SEM_R40.npz'); out['boot_md5'] = fmd5(DH / 'sem/BOOT_SEM_R40.npz'); out['secs'] = round(time.time() - t0, 1)
    json.dump(out, open(C40 / 'out/SEM_R40.json', 'w'), indent=1, default=float); log('wrote SEM_R40', out['secs'])


if __name__ == '__main__':
    pass
    {'gate': cmd_gate, 'persons': cmd_persons}[sys.argv[1]]()
