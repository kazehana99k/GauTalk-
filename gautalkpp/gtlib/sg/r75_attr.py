#!/usr/bin/env python3
"""r75 attributes: the three attribute slots (file names YD / logns1 / logpeak) re-filled with per-axis motion amounts
A = log(RMS low-passed angular speed of the axis over the segment frames (deg/s) + 1) for pitch / yaw / roll; standardised with the reference-speaker split 0-6 MU / SD.
  ref      -> C75/attr/out/attr_seg.npz, <data file> (splits 0-7 only, split-8 rows NaN; gate: the OLD YD recomputed here == the
              registered table, valid rows equal)                                  [needs the p4attr import chain]
  hdtf     -> D75/attr/hdtf_attr.npz  (every span of the AB shards; gate: OLD YD recomputed == stored attA[:, 0])
  persons  -> D75/b4/<P>.pkl          (copies of the r40 person shards with attZ / attA replaced; same gate)"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r75_axisattr/scripts/r75_attr.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import os, sys, json, time, pickle, hashlib
from pathlib import Path
import numpy as np
from gtlib import heldout as _HO                                                        # held-out (split 8, 9) rows of per-segment tables are filled, never read
sys.dont_write_bytecode = True
J = Path(_gtpaths.src('J')); C75 = J / 'r75_axisattr'; D75 = Path(_gtpaths.src('RT/r75_axisattr'))
AT_NEW = C75 / 'attr'; AT_OLD = J / 'sg/p4/attr'; D30 = Path(_gtpaths.src('RT/r30_hdtf')); D40 = Path(_gtpaths.src('RT/r40_multiid')); FPS = 25
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
STATS_FILE = AT_NEW / 'out' / _gtpaths.fname('attr_stats'); INDEX_AB = D30 / 'b4' / _gtpaths.fname('ab_index')   # set by the caller


def axis_attrs(rot, starts, durs, lowpass):
    """-> (A_new [S, 3] = log(rms speed + 1) pitch / yaw / roll, YD_old [S]) on the frames s+1 .. min(s+d, n-1) of every segment (p4attr.seg_attrs frame range)"""
    rot = np.asarray(rot, np.float64); n = len(rot); lp = lowpass(rot); v2 = np.diff(lp, axis=0, prepend=lp[:1]) ** 2; S = len(starts); A = np.full((S, 3), np.nan); yd = np.full(S, np.nan)
    for k in range(S):
        s = int(starts[k]); e = s + int(durs[k]); ee = min(e, n - 1); assert 0 <= s < ee, (s, e, n)
        w = v2[s + 1:ee + 1]; A[k] = np.log(np.sqrt(w.mean(0)) * FPS + 1.0); En = w.sum(0); yd[k] = En[1] / max(En[0] + En[1], 1e-12)
    return A, yd


def stats():
    js = json.load(open(STATS_FILE)); return np.asarray(js['MU'], np.float64), np.asarray(js['SD'], np.float64)


def cmd_ref():
    os.environ['P3_OUT'] = str(AT_NEW)
    for k in ('P3CV_FOLD_DIR', 'P3_RUNS', 'P3_FIT', 'P3_SEL'): os.environ.pop(k, None)
    pass; pass
    from gtlib.sg import p4attr as PA                                                                    # noqa: E402
    C = PA.C; pat = PA.pat; P3 = PA.P3; t0 = time.time(); D = C.data(); N = C.NSEG_ALL; old = _HO.load_npz_per_segment(_HO.register(AT_OLD / 'out/attr_seg.npz'))
    ids = D.ids([0, 1, 2, 3, 4, 5, 6, 7]); assert not any(D.spans[j]['split'] in (8, 9) for j in ids)
    A = np.full((N, 3), np.nan); valid = np.zeros(N, bool); SP = np.full(N, -1, np.int64); SPL = np.full(N, -1, np.int64); ydmax = 0.0
    for q, j in enumerate(ids):
        s = D.spans[j]; n = s['n']; a, b = s['ss'], s['ss'] + s['nseg']; rot = np.asarray(D.F['pose'][s['fs']:s['fs'] + n, :3], np.float64); g = D.segs(j, ('s', 'dur'))
        st = np.asarray(g['s'], np.int64); du = np.asarray(g['dur'], np.int64); assert st[0] == 0 and np.array_equal(st[1:], st[:-1] + du[:-1]) and st[-1] + du[-1] <= n, j
        An, yd = axis_attrs(rot, st, du, pat.lowpass); A[a:b] = An; valid[a:b] = True; SP[a:b] = j; SPL[a:b] = s['split']; ydmax = max(ydmax, float(np.abs(yd - old['YD'][a:b]).max()))
    seg_split = np.full(N, -1, np.int64)
    for s in D.spans: seg_split[s['ss']:s['ss'] + s['nseg']] = s['split']
    gate = dict(old_yd_maxdiff=ydmax, valid_equal_old=bool(np.array_equal(valid, np.asarray(old['valid'], bool))), valid_equals_split0_7=bool(np.array_equal(valid, (seg_split >= 0) & (seg_split <= 7))),
                split8_rows_untouched=bool(np.isnan(A[seg_split == 8]).all()), n_split9_rows=int((seg_split == 9).sum()), n_valid=int(valid.sum()), finite=bool(np.isfinite(A[valid]).all()))
    gate['PASS'] = bool(ydmax <= 1e-12 and gate['valid_equal_old'] and gate['valid_equals_split0_7'] and gate['split8_rows_untouched'] and gate['n_split9_rows'] == 0 and gate['finite'])
    assert gate['PASS'], gate
    lib_ids = [s['j'] for s in D.spans if s['split'] in P3.FIT]; assert P3.FIT == (0, 1, 2, 3, 4, 5, 6)
    rows_fit = np.concatenate([np.arange(D.spans[j]['ss'], D.spans[j]['ss'] + D.spans[j]['nseg']) for j in lib_ids]); MU = A[rows_fit].mean(0); SD = A[rows_fit].std(0)
    (AT_NEW / 'out').mkdir(parents=True, exist_ok=True); (C75 / 'gates').mkdir(exist_ok=True)
    np.savez(AT_NEW / 'out/attr_seg.npz', YD=A[:, 0], logns1=A[:, 1], logpeak=A[:, 2], span=SP, split=SPL, valid=valid, rows=np.flatnonzero(valid), rows_fit=rows_fit,
             anames=np.asarray(['YD', 'logns1', 'logpeak']), r75_meaning=np.asarray(['log(rms pitch speed + 1)', 'log(rms yaw speed + 1)', 'log(rms roll speed + 1)']))
    q = lambda x: np.percentile(x, [0, 5, 25, 50, 75, 95, 100]).tolist()
    st = dict(kind='r75_attr_stats', anames=['YD', 'logns1', 'logpeak'], r75_meaning=['log(rms pitch speed deg/s + 1)', 'log(rms yaw speed deg/s + 1)', 'log(rms roll speed deg/s + 1)'], MU=MU.tolist(), SD=SD.tolist(),
              n_fit=int(len(rows_fit)), fit_splits=list(P3.FIT), ddof=0, attr_seg_md5=fmd5(AT_NEW / 'out/attr_seg.npz'), provisional=True, describe=dict(fit_0_6={n_: q(A[rows_fit, i]) for i, n_ in enumerate(('pitch', 'yaw', 'roll'))},
              corr=np.corrcoef(A[rows_fit].T).tolist()), code=dict(r75_attr=fmd5(__file__), p4attr=fmd5(PA.__file__), pat=fmd5(pat.__file__)))
    json.dump(st, open(STATS_FILE, 'w'), indent=1); json.dump(gate, open(C75 / 'gates' / ('G-ATTR75-' + _gtpaths.fname('ref_name').upper() + '.json'), 'w'), indent=1); log('ref', gate, 'MU', np.round(MU, 4), 'SD', np.round(SD, 4), '%.0fs' % (time.time() - t0))


def _pat():
    pass; from gtlib.ob import pat; return pat             # noqa: E402  (pure numpy / scipy)


def new_span(s, MU, SD, lowpass):
    sg = s['segs']; A, yd = axis_attrs(np.asarray(s['frames']['pose'])[:, :3], np.asarray(sg['s'], np.int64), np.asarray(sg['dur'], np.int64), lowpass)
    A0 = np.asarray(s['attA'], np.float64); ok0 = np.asarray(s['att_ok'], bool); d = float(np.abs(yd[ok0] - A0[ok0, 0]).max()) if ok0.any() else 0.0
    ok = ok0 & np.isfinite(A).all(1); Z = np.where(ok[:, None], (np.nan_to_num(A) - MU) / SD, 0.0); return A, Z, ok, d, int((ok != ok0).sum())


def cmd_hdtf():
    pat = _pat(); MU, SD = stats(); ix = json.load(open(INDEX_AB)); keys = []; AA = []; ZZ = []; OK = []; off = [0]; g = dict(old_yd_maxdiff=0.0, ok_changed=0, n_spans=0, n_segs=0)
    for p in sorted(ix['persons']):
        d = pickle.load(open(ix['persons'][p]['file'], 'rb')); assert d['person'] == p
        for s in d['spans']:
            A, Z, ok, dd, ch = new_span(s, MU, SD, pat.lowpass); keys.append(f"{p}|{s['unit']}|{int(s['a'])}"); AA.append(A); ZZ.append(Z); OK.append(ok); off.append(off[-1] + len(A))
            g['old_yd_maxdiff'] = max(g['old_yd_maxdiff'], dd); g['ok_changed'] += ch; g['n_spans'] += 1; g['n_segs'] += len(A)
    assert len(set(keys)) == len(keys); g['PASS'] = bool(g['old_yd_maxdiff'] <= 1e-9 and g['ok_changed'] == 0); assert g['PASS'], g
    (D75 / 'attr').mkdir(parents=True, exist_ok=True); np.savez(D75 / 'attr/hdtf_attr.npz', keys=np.asarray(keys), off=np.asarray(off), A=np.concatenate(AA), Z=np.concatenate(ZZ), ok=np.concatenate(OK), MU=MU, SD=SD)
    Zc = np.concatenate(ZZ)[np.concatenate(OK)]; g['z_mean'] = Zc.mean(0).tolist(); g['z_sd'] = Zc.std(0).tolist(); json.dump(g, open(C75 / 'gates/G-ATTR75-HDTF.json', 'w'), indent=1); log('hdtf', g)


def cmd_persons():
    pat = _pat(); MU, SD = stats(); P = sorted(json.load(open(_gtpaths.split_file()))['persons']); (D75 / 'b4').mkdir(parents=True, exist_ok=True); g = dict(old_yd_maxdiff=0.0, ok_changed=0, n_spans=0, persons=len(P))
    for p in P:
        d = pickle.load(open(D40 / 'b4' / f'{p}.pkl', 'rb')); assert d['person'] == p
        for s in d['spans']:
            A, Z, ok, dd, ch = new_span(s, MU, SD, pat.lowpass); s['attA'] = A; s['attZ'] = Z.astype(np.float64); s['att_ok'] = ok; g['old_yd_maxdiff'] = max(g['old_yd_maxdiff'], dd); g['ok_changed'] += ch; g['n_spans'] += 1
        d['r75'] = dict(attr='per-axis motion amounts', MU=MU.tolist(), SD=SD.tolist(), src_md5=fmd5(D40 / 'b4' / f'{p}.pkl')); pickle.dump(d, open(D75 / 'b4' / f'{p}.pkl', 'wb'), protocol=4)
    g['PASS'] = bool(g['old_yd_maxdiff'] <= 1e-9 and g['ok_changed'] == 0); assert g['PASS'], g; json.dump(g, open(C75 / 'gates/G-ATTR75-PERSONS.json', 'w'), indent=1); log('persons', g)


if __name__ == '__main__':
    {'ref': cmd_ref, 'hdtf': cmd_hdtf, 'persons': cmd_persons}[sys.argv[1]]()
