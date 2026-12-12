#!/usr/bin/env python3
"""r80 step 7 (per-person shards of the 22 speakers of the person split file).  GPU, project environment, python -I -B.
Copy of the original r40 build --mode split (units_s / build / gate_split statements verbatim; the original script is not imported because it
redirects P3_OUT into the r40 tree); the person() call goes to r80_b4g (r80 encoders / centroids, ctx142, sem 17:39 = 0, no Qwen / text / llm file).
-> D80/r40/b4/<P>.pkl, gates/G-SPLIT80_<P>.json.   usage: r80_r40.py --persons A,B,...  (or --all)
Options (give the root options to see the full help with defaults): --persons --all --out --split --gate_dir, the input options of r80_b4g.py
(--ref_cache --hub_pca --ob_ref --rf_sd --attr_stats --ref142 --runs --centroids ...), --device (default cuda), --check_repro."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repo root (gtlib)
from gtlib import paths as _gtpaths
import os, sys, json, time, pickle, hashlib, argparse
from pathlib import Path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gtlib import paths as _gtpaths                                         # noqa: E402,F401
import argparse as _ap                                                       # noqa: E402
if not _gtpaths.given('J') and _gtpaths.HELP_ONLY:   # no roots: the modules below read data at import; show the description only
    _ap.ArgumentParser(description=__doc__, formatter_class=_ap.RawDescriptionHelpFormatter).parse_args(['-h'])
from gtlib.r80 import r80_common as R80
import r80_b4g as B4                                                                         # noqa: E402  (sets P3_OUT to D80/tmp)
import numpy as np                                                                           # noqa: E402
R = B4.RC
C40 = Path(_gtpaths.src('J/r40_multiid'))
from gtlib.hdtf import r30_av as AV                                                                       # noqa: E402
from gtlib.hdtf import r30_rules as RU                                                                    # noqa: E402
from gtlib.hdtf import r30_unit_build as UB                                                               # noqa: E402  (functions only; main() not called)
PLAN_MD5 = '8a01e50e425802aa8357c2e9e496fdc3'; SPLIT = C40 / 'out/SPLIT_R40.json'; SPLIT_MD5 = 'c3af4740cb9f81be2d7664d33f9c9146'
OUT = R80.D80 / 'r40/b4'; GD = R80.G80
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)


def units_s(u, mode, pieces):
    from gtlib.metrics import m13_build as B; from gtlib.s3 import s1_data as S1D; from gtlib.s3 import s2_data as SD2
    B.DEV = 'cpu'; vq, _, V, NB, edges = B.C.load_ckpt('cpu')
    nv = R.done(u, 'av25')['n_v']; npz = R.D / 'npz' / f'{u}.npz'; d = np.load(npz, allow_pickle=True)
    eul, au, good, rows, ok08 = AV.load_of_au(R.D / 'of' / f'{u}.csv', nv)
    e = AV.envelope(R.D / 'wav' / f'{u}.wav'); jaw = AV.emica_jaw(npz, nv)
    R_, t_, hs, ok, sp = B.spans_from_raw(npz)
    cuts = json.load(open(R.D / 'scdet' / f'{u}.json'))['cuts_s']
    sp2, extra = UB.split_at_cuts([(int(a), int(b)) for a, b in sp], cuts, nv)
    brk = sorted({int(round(25 * c)) for c in cuts} | {int(x) for a_, b_ in sp for x in (a_, b_)})
    g = RU.broll_guard(d, brk)
    if g['available'] and g['ranges']: sp2 = RU.remove_ranges(sp2, g['ranges'], UB.MIN_TAKE)
    info = dict(unit=u, raw_spans=[(int(a), int(b)) for a, b in sp], spans_after_cuts=[(int(a), int(b)) for a, b in sp2], broll_ranges=g.get('ranges'))
    if mode == 'split':
        new = []
        for a, b in sp2:
            for x, y in pieces:
                lo, hi = max(a, x), min(b, y)
                if hi - lo > 0: new.append((lo, hi))
        sp2 = new; info['pieces'] = pieces; info['spans_forced'] = sp2
    ev, vd, on = S1D.audio_inputs(R.D / 'wav' / f'{u}.wav', R.D / 'asr_snapped' / f'{u}.json')
    S = []
    for a, b in sp2:
        b = min(b, len(ev))
        if b - a < S1D.MIN_SPAN: continue
        rot, tr = B.canon_span(R_[a:b], t_[a:b], hs)
        S.append(dict(unit=u, a=a, b=b, rot=rot.astype(np.float32), tr=tr.astype(np.float32), env=ev[a:b], vad=vd[a:b], onset=on[a:b]))
    hub = np.load(R.D / 'hub_full' / f'{u}.npy', mmap_mode='r'); Th = len(hub); takes = []
    for a, b in sp2:
        b = min(b, Th)
        if b - a < UB.MIN_TAKE: continue
        rot, tr = B.canon_span(R_[a:b], t_[a:b], hs); tk = B.tokenise(rot, tr, vq, edges)
        tk.update(unit=u, ident=B.identity(u), off=a, Tunit=Th); takes.append(tk)
    sa = None
    if len(S) >= 2 or (g['available'] and g['ranges']):
        sa = RU.span_av(AV, au, jaw, e, [(s_['a'], s_['b']) for s_ in S])
        if mode == 'repro':
            drop = {(x['a'], x['b']) for x in sa if x['decision'] != 'PASS'}; S = [s_ for s_ in S if (s_['a'], s_['b']) not in drop]
    info['span_av'] = sa; info['s1'] = [(s['a'], s['b']) for s in S]
    F = SD2.face_for(S, R.D / 'npz', R.D / 'of') if S else []
    return S, takes, F, info


def build(P, base):
    sp = json.load(open(SPLIT)); pass; E = sp['persons'][P]
    S1, TK, S2, infos = [], [], [], []
    for u in sorted(E['units']):
        pcs = [(q['a'], q['b']) for q in E['pieces'] if q['unit'] == u]
        s1, tk, s2, info = units_s(u, 'split', pcs); S1 += s1; TK += tk; S2 += s2; infos.append(info); log(P, u, 'S1', info['s1'], 'takes', len(tk))
    rp = E['role']
    spans, stats = B4.person(S1, S2, TK, R.D / 'hub_full', R.D / 'events', lambda u: R.D / 'asr_snapped' / f'{u}.json', None, 'none', (lambda u: rp), base, R.video_of)
    for s in spans:
        s['person'] = P; s['video'] = R.video_of(s['unit'])
        s['role'] = next(q['role'] for q in E['pieces'] if q['unit'] == s['unit'] and q['a'] <= s['a'] < q['b'])
    out = OUT / f'{P}.pkl'; out.parent.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(person=P, role='r40', units=sorted(E['units']), spans=spans, stats=stats, norm='none', build_info=infos, code=fmd5(__file__),
                     b4g_code=fmd5(B4.__file__), plan=PLAN_MD5, split=SPLIT_MD5, r80=True), open(str(out) + '.tmp', 'wb')); os.replace(str(out) + '.tmp', out)
    log('wrote', out, fmd5(out)); return out, spans, infos, E


def gate_split(P, out, infos, E):
    """written to r80 gates"""
    a = pickle.load(open(out, 'rb')); got = [(s['role'], s['unit'], s['a'], s['n'], s['nseg']) for s in a['spans']]
    exp = [(q['role'], q['unit'], q['a'], q['b'] - q['a']) for q in E['pieces']]
    built = {(r, u, aa, n) for r, u, aa, n, _ in got}
    dropped = [x for x in exp if x not in built]
    ivs = sorted((u, aa, aa + n) for _, u, aa, n, _ in got)
    nonover = all(not (u1 == u2 and b1 > a2) for (u1, a1, b1), (u2, a2, b2) in zip(ivs, ivs[1:]))
    subset = built <= set(exp)
    roles_ok = all(any(r == role and ns >= 17 for r, _, _, _, ns in got) for role in ('ft_tr', 'ft_va', 'test'))
    test_min = sum(n for r, _, _, n, _ in got if r == 'test') / 1500
    ok = bool(subset and nonover and roles_ok and test_min >= 2.5)
    res = dict(gate='G-SPLIT80', person=P, spans=got, expected=exp, dropped_pieces=dropped, minutes={r: round(sum(n for rr, _, _, n, _ in got if rr == r) / 1500, 3) for r in ('ft_tr', 'ft_va', 'test')},
               file=str(out), md5=fmd5(out), PASS=ok)
    GD.mkdir(parents=True, exist_ok=True); json.dump(res, open(GD / f'G-SPLIT80_{P}.json', 'w'), indent=1, default=str); log('G-SPLIT80', P, ok, res['minutes'], 'dropped', dropped)
    return ok


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--persons', help='persons, comma separated'); ap.add_argument('--all', action='store_true', help='every person of the split file')
    ap.add_argument('--out', default=None, help='output directory <out>/<P>.pkl, build_info.json (default <runtime_root>/r80_noqwen/r40/b4)')
    ap.add_argument('--split', default=str(SPLIT), help='person split file: per person its units, pieces (unit, a, b, role ft_tr / ft_va / test), role and group; '
                    'external input, not produced by this repository (default <data_root>/r40_multiid/out/SPLIT_R40.json)')
    ap.add_argument('--gate_dir', default=None, help='directory of the per-person split check records G-SPLIT80_<P>.json (default <data_root>/r80_noqwen/gates)')
    B4.add_input_args(ap)
    A = ap.parse_args(); B4.load_inputs(A)
    if A.out: OUT = Path(A.out)
    if A.gate_dir: GD = Path(A.gate_dir)
    SPLIT = Path(A.split); SPLIT_MD5 = fmd5(SPLIT); _gtpaths.set_split_file(SPLIT)          # library functions read the same split file
    if A.check_repro:                                                                         # same rule as r80_b4g --check_repro
        ok, why = B4.esrepro_ok(); log('G-ESREPRO basis:', why)
        if not ok: log('STOP: G-ESREPRO has not passed and is not released'); sys.exit(3)
    B4.setup('new'); base = B4.Base(B4.ref_scalars())
    persons = sorted(json.load(open(SPLIT))['persons']) if A.all else A.persons.split(',')
    allok = True; t0 = time.time()
    for P in persons:
        out, spans, infos, E = build(P, base); allok &= gate_split(P, out, infos, E)
    json.dump(dict(persons=persons, all_split_gates_pass=allok, secs=round(time.time() - t0, 1), gpu_peak=R80.gpu_peak(), code=fmd5(__file__)),
              open(OUT / 'build_info.json', 'w'), indent=1)
    sys.exit(0 if allok else 3)
