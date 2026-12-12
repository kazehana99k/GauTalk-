#!/usr/bin/env python3
"""r45: what happens at negation words on the other motion dimensions.  POST HOC, CPU, read-only on existing streams.
18 window measures at NEG words vs matched controls, 22 HDTF persons, arms REAL / FTSF / FTSFNULL / PT / PTNULL (r40) / RULE (r45 X1).
  samples -> out/X3_SAMPLES.md5      read -> out/X3_DIMS.json
"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r45_semcmp/scripts/r45_dims.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import sys, json, hashlib, time
from pathlib import Path
import numpy as np
sys.dont_write_bytecode = True
J = Path(_gtpaths.src('J')); C = J / 'r45_semcmp'; DH = Path(_gtpaths.src('RT/r45_semcmp'))
C40 = J / 'r40_multiid'; D40 = Path(_gtpaths.src('RT/r40_multiid'))
_GT = Path(__file__).resolve().parents[1]                                                    # gtlib/
pass
from gtlib.gen import r40_sem as S40                                                                       # noqa: E402  (read-only import)
S37 = S40.S37; PS = S40.PS; H = S40.H; pat = PS.pat
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
log = lambda *a: print(time.strftime('%H:%M:%S'), *a, flush=True)
FPS = 25
ARMS = ('FTSF', 'FTSFNULL', 'PT', 'PTNULL', 'RULE'); PAIRS = (('FTSF', 'FTSFNULL'), ('PT', 'PTNULL'), ('FTSF', 'PT'), ('RULE', 'FTSFNULL'), ('RULE', 'FTSF'))
EXT = ('yd3', 'rd3', 'vy', 'vp', 'vr', 'vt', 'ry', 'rp', 'rr', 'tilt'); MEAS = tuple(PS.MEAS) + EXT


def ext_stats(rot_list, rows_list, h):
    """per word row, on the low-passed stream (deg; axes pitch, yaw, roll), window [w0, w1):
    yd3 = E_yaw / (E_pitch + E_yaw + E_roll), rd3 = E_roll / total; v* = RMS angular speed (deg/s) of yaw / pitch / roll / all three;
    r* = range (max - min, deg) of yaw / pitch / roll; tilt = 1 if roll has >= 2 turning points (same hysteresis rule as shake / nod)."""
    NR = sum(len(r) for r in rows_list); X = np.zeros((NR, len(EXT))); i = 0; h = np.asarray(h, float)
    for r_, rows in zip(rot_list, rows_list):
        st = pat.Stream(np.asarray(r_, float), h); lp = st.lp
        for r in rows:
            w0 = max(int(r['w0']), 1); w1 = min(int(r['w1']), len(lp)); n = max(w1 - w0, 1)
            e = st.c2[w1 - 1] - st.c2[w0 - 1]; tot = max(float(e.sum()), 1e-12); seg = lp[w0:w1]
            rg = (seg.max(0) - seg.min(0)) if w1 > w0 else np.zeros(3)
            X[i] = (e[1] / tot, e[2] / tot, np.sqrt(e[1] / n) * FPS, np.sqrt(e[0] / n) * FPS, np.sqrt(e[2] / n) * FPS, np.sqrt(e.sum() / n) * FPS,
                    rg[1], rg[0], rg[2], float(st.ntp(w0, w1)[2] >= 2))
            i += 1
    return X


def both(rot_list, rows_list):
    return np.concatenate([PS.stats_sem(rot_list, rows_list, H), ext_stats(rot_list, rows_list, H)], axis=1)


def arm_file(p, a):
    return (DH if a == 'RULE' else D40) / 'gen' / p / f'{a}.npz'


def persons():
    return sorted(json.load(open(_gtpaths.split_file()))['persons'])


def cmd_samples():
    P = persons(); fs = [arm_file(p, a) for p in P for a in ARMS] + [Path(__file__), _GT / 'gen/r40_sem.py', _GT / 'sg/p3sem.py', _GT / 'ob/pat.py', _gtpaths.split_file()]   # code md5 of the repository modules
    with open(C / 'out/X3_SAMPLES.md5', 'w') as f:
        for x in fs: f.write(f'{fmd5(x)}  {x}\n')
    log('SAMPLES', len(fs), fmd5(C / 'out/X3_SAMPLES.md5'))


def cmd_read():
    for l in open(C / 'out/X3_SAMPLES.md5'):
        m, p = l.split(); pass
    t0 = time.time(); P = persons(); recid = {}; SP = []; XR = []; PER = []; XGs = {a: [] for a in ARMS}
    for p in P:
        sp = S40.person_spans(p, 'test', recid); rows = S37.Rows(sp); XR.append(both([x['rot'] for x in sp], rows.rows_list))
        for a in ARMS:
            z = np.load(arm_file(p, a)); rot = z['rot']; off = z['off']; T = [s['n'] for s in sp]; assert list(np.diff(off)) == T
            XGs[a].append(np.stack([both([rot[d, off[i]:off[i + 1]] for i in range(len(T))], rows.rows_list) for d in range(rot.shape[0])]))
        SP += sp; PER += [P.index(p)] * int(rows.R); log(p, int(rows.R), round(time.time() - t0, 1))
    rows = S37.Rows(SP); Xr = np.concatenate(XR); XG = {a: np.concatenate(v, axis=1) for a, v in XGs.items()}; per = np.asarray(PER); assert rows.R == len(per) == len(Xr)
    e, k = rows.masks('NEG'); boot = PS.Boot(per); clean = lambda d: {a: b for a, b in d.items() if a != 'bs'}
    out = dict(kind='R45_X3_DIMS', measures=list(MEAS), arms=list(ARMS), n_rows=int(rows.R), n_events=int(e.sum()), n_persons=len(P), paths={a: int(XG[a].shape[0]) for a in ARMS}, code=fmd5(__file__), readings={})
    for j, m in enumerate(MEAS):
        xr = Xr[:, j]; res, idx = PS.residuals(xr, e, k, rows.strata); dr = PS.delta(xr, e, k, rows.strata, per, boot)
        ctrl_mean = float(xr[np.asarray(k, bool) & ~np.asarray(e, bool)].mean()); ev_mean = float(xr[idx].mean())
        rec = dict(real=clean(dr), real_sd_res=float(res.std()), real_d=float(res.mean() / max(res.std(), 1e-12)), real_event_mean=ev_mean, real_control_mean=ctrl_mean)
        for a in ARMS:
            xg = XG[a][..., j]; dg = PS.delta(xg, e, k, rows.strata, per, boot); r = PS.rho(xg, xr, e, k, rows.strata, per, boot)
            rec[a] = dict(delta=clean(dg), rho=clean(r), event_mean=float(xg.mean(0)[idx].mean()))
        for a_, b_ in PAIRS:
            rec[f'{a_}-{b_}'] = clean(PS.delta_diff(XG[a_][..., j], XG[b_][..., j], e, k, rows.strata, per, boot))
        out['readings'][m] = rec
        f = lambda d: f"{d['est']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
        log(m, 'real', f(rec['real']), 'd', round(rec['real_d'], 2), 'p', round(rec['real']['p'], 4), '|', ' '.join(f"{a} {rec[a]['delta']['est']:+.3f} rho {rec[a]['rho']['est']:+.2f}" for a in ARMS))
    ps = sorted((out['readings'][m]['real']['p'], m) for m in MEAS); n = len(ps); holm = {}; worst = 0.0
    for i, (p_, m) in enumerate(ps):
        worst = max(worst, min(1.0, p_ * (n - i))); holm[m] = worst
    out['holm_p_real'] = holm; out['secs'] = round(time.time() - t0, 1)
    json.dump(out, open(C / 'out/X3_DIMS.json', 'w'), indent=1, default=float); log('holm', {m: round(v, 4) for m, v in holm.items()}); log('wrote X3_DIMS', out['secs'])


if __name__ == '__main__':
    {'samples': cmd_samples, 'read': cmd_read}[sys.argv[1]]()
