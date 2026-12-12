#!/usr/bin/env python3
"""S2: head + upper-face slow state, blink-head coupling.

  python s2_fit.py checks     C1 (OpenFace brow vs EMICA pose-free brow) and C2 (pitch-AU01 coupling by band) on val
  python s2_fit.py p3         joint vs separate reduced-rank models, VAR(2) residuals, per-span corr(pitch, AU01/AU02) on dev
  python s2_fit.py p4         Poisson GLM blink onsets ~ head apex + prosody kernels, circular-shift permutation, on dev
"""
from gtlib import paths as _gtpaths
import sys, json, pickle
from pathlib import Path
import numpy as np
from scipy.signal import coherence, correlate

J = Path(_gtpaths.src('J')); pass
from gtlib.s3 import s1_fit as F1                                                          # noqa: E402
W13 = Path(_gtpaths.src('HDD/.scratch_r91/m13')); FS = 25
FACE = ['AU01', 'AU02', 'AU04', 'AU05', 'AU07', 'blink']
idx = F1.idx; bp = F1.bp


def load(split_fn):
    S1 = pickle.load(open(J / 'work/s1_ob17.pkl', 'rb')); S2 = pickle.load(open(J / 'work/s2_ob17.pkl', 'rb'))
    return [(a, b) for a, b in zip(S1, S2) if b is not None and split_fn(idx(a['unit']))]


def face_target(f):
    br = np.convolve(f['blink_on'].astype(float), np.exp(-0.5 * (np.arange(-50, 51) / 25) ** 2) / (25 * np.sqrt(2 * np.pi)), 'same') * FS
    return bp(np.concatenate([f['au'].astype(float), br[:, None]], 1))


# ------------------------------------------------------------------ C1 / C2
def checks():
    P = load(lambda k: k % 10 == 8); c1 = []; coh_s, coh_f, lag_s, lag_f = [], [], [], []
    for s, f in P:
        ofb = bp(f['au'][:, 0].astype(float) + f['au'][:, 1]); em = bp(f['brow'].astype(float))
        c1.append(np.corrcoef(ofb, em)[0, 1])
        p = s['rot'][:, 0].astype(float); a = f['au'][:, 0].astype(float)
        fr, C = coherence(p - p.mean(), a - a.mean(), fs=FS, nperseg=256)
        coh_s.append(C[(fr >= 0.1) & (fr <= 1)].mean()); coh_f.append(C[(fr >= 2) & (fr <= 4)].mean())
        for lo, hi, L in [(0.05, 1.0, lag_s), (2.0, 4.0, lag_f)]:
            from scipy.signal import butter, sosfiltfilt
            so = butter(2, [lo, hi], 'band', fs=FS, output='sos'); x = sosfiltfilt(so, p); y = sosfiltfilt(so, a)
            cc = correlate(y - y.mean(), x - x.mean(), 'full'); lags = np.arange(-len(x) + 1, len(x)); w = np.abs(lags) <= 25
            L.append(int(lags[w][np.argmax(np.abs(cc[w]))]))
    out = dict(n_spans=len(P), C1_median_corr=float(np.median(c1)), C1_iqr=[float(np.percentile(c1, 25)), float(np.percentile(c1, 75))],
               C1_pass=bool(np.median(c1) >= 0.5),
               C2_coh_slow=float(np.mean(coh_s)), C2_coh_2_4Hz=float(np.mean(coh_f)),
               C2_ratio=float(np.mean(coh_f) / np.mean(coh_s)), C2_peaklag_slow_median=float(np.median(lag_s)),
               C2_peaklag_fast_median=float(np.median(lag_f)), C2_suspect_artifact=bool(np.mean(coh_f) >= 0.8 * np.mean(coh_s)))
    json.dump(out, open(J / 'csv/s2_checks.json', 'w'), indent=1); print(json.dumps(out, indent=1))


# ------------------------------------------------------------------ P3
def gram(P, m, sc):
    XX = XY = YY = 0; N = 0
    for s, f in P:
        X = F1.design(s, sc[s['unit']])[:, m]; Y = np.concatenate([F1.target(s), face_target(f)], 1)
        XX = XX + X.T @ X; XY = XY + X.T @ Y; YY = YY + (Y ** 2).sum(0); N += len(Y)
    return [XX, XY, YY, N]


def rrr(g, cols, lam, r):
    XX, XY, YY, N = g; ysd = np.sqrt(YY[cols] / N)
    B, W, C = F1.fit(XX, XY[:, cols], lam, ysd, r, N); return B


def var_fit(E, p=2, step=5):
    """VAR(p) on residuals sampled every `step` frames; returns (A list, innovation cov)"""
    Z = [e[::step] for e in E if len(e) // step > p + 5]
    Xl, Yl = [], []
    for z in Z:
        Xl.append(np.concatenate([z[p - k - 1:len(z) - k - 1] for k in range(p)], 1)); Yl.append(z[p:])
    X = np.concatenate(Xl); Y = np.concatenate(Yl); A = np.linalg.lstsq(X, Y, rcond=None)[0]
    R = Y - X @ A; return A, np.cov(R.T)


def var_sample(A, Sig, n, rng, p=2, step=5):
    d = Sig.shape[0]; m = n // step + p + 50; z = np.zeros((m, d)); L = np.linalg.cholesky(Sig + 1e-9 * np.eye(d))
    for t in range(p, m):
        z[t] = np.concatenate([z[t - k - 1] for k in range(p)]) @ A + L @ rng.standard_normal(d)
    z = z[50:]; tt = np.arange(len(z)) * step
    return np.stack([np.interp(np.arange(n), tt, z[:, j]) for j in range(d)], 1)


def p3():
    B1, W1, C1, m, sel = F1.load_model(); lam = sel['lam']
    Ptr = load(lambda k: k % 10 < 8); Pva = load(lambda k: k % 10 == 8); Pdv = load(lambda k: k % 10 == 9)
    S1all = pickle.load(open(J / 'work/s1_ob17.pkl', 'rb')); sc = F1.unit_scale(S1all)
    gt, gv = gram(Ptr, m, sc), gram(Pva, m, sc)
    allc = list(range(12)); face = list(range(6, 12)); res = dict(n_spans=dict(train=len(Ptr), val=len(Pva), dev=len(Pdv)))
    def pick(cols, ranks):
        sc_ = {r: float(F1.r2_gram([gv[0], gv[1][:, cols], gv[2][cols], gv[3]], rrr(gt, cols, lam, r))[0].mean()) for r in ranks}
        top = max(sc_.values()); return min(r for r in ranks if sc_[r] >= top - 0.005), sc_
    rj, sj = pick(allc, [2, 3, 4, 6]); rf, sf = pick(face, [1, 2, 3, 4, 6])
    res.update(r_joint=rj, val_mean_joint=sj, r_face=rf, val_mean_face=sf)
    gall = [a + b for a, b in zip(gt, gv)]
    Bj = rrr(gall, allc, lam, rj); Bf = rrr(gall, face, lam, rf); Bh = B1
    Bsep = np.concatenate([Bh, Bf], 1)
    # residuals on train
    Ej, Es = [], []
    for s, f in Ptr:
        X = F1.design(s, sc[s['unit']])[:, m]; Y = np.concatenate([F1.target(s), face_target(f)], 1)
        Ej.append(Y - X @ Bj); Es.append(Y - X @ Bsep)
    Aj, Sj = var_fit(Ej); Ah, Sh = var_fit([e[:, :6] for e in Es]); Af, Sf = var_fit([e[:, 6:] for e in Es])
    Ec = np.concatenate(Ej); res['rho_res_pitch_AU01'] = float(np.corrcoef(Ec[:, 0], Ec[:, 6])[0, 1])
    res['rho_res_pitch_AU02'] = float(np.corrcoef(Ec[:, 0], Ec[:, 7])[0, 1])
    res['rho_res_pitch_AU01_sepmodel'] = float(np.corrcoef(np.concatenate(Es)[:, 0], np.concatenate(Es)[:, 6])[0, 1])
    rng = np.random.default_rng(7); real = {1: [], 2: []}; gj = {1: [], 2: []}; gs = {1: [], 2: []}; r2 = []
    for s, f in Pdv:
        X = F1.design(s, sc[s['unit']])[:, m]; Y = np.concatenate([F1.target(s), face_target(f)], 1); n = len(Y)
        r2.append((((Y - X @ Bj) ** 2).sum(0), (Y ** 2).sum(0)))
        for k in (1, 2): real[k].append(np.corrcoef(Y[:, 0], Y[:, 5 + k])[0, 1])
        for _ in range(5):
            Gj = X @ Bj + var_sample(Aj, Sj, n, rng)
            Gs = X @ Bsep + np.concatenate([var_sample(Ah, Sh, n, rng), var_sample(Af, Sf, n, rng)], 1)
            for k in (1, 2):
                gj[k].append(np.corrcoef(Gj[:, 0], Gj[:, 5 + k])[0, 1]); gs[k].append(np.corrcoef(Gs[:, 0], Gs[:, 5 + k])[0, 1])
    sse = sum(a for a, _ in r2); ss = sum(b for _, b in r2)
    res['dev_r2_joint'] = dict(zip(F1.DIMS + FACE, np.round(1 - sse / ss, 4).tolist()))
    verdict = {}
    for k, nm in [(1, 'AU01'), (2, 'AU02')]:
        q25, q50, q75 = np.percentile(real[k], [25, 50, 75]); mj, ms = float(np.median(gj[k])), float(np.median(gs[k]))
        verdict[nm] = dict(real_median=float(q50), real_iqr=[float(q25), float(q75)], joint_median=mj, sep_median=ms,
                           joint_in=bool(q25 <= mj <= q75), sep_in=bool(q25 <= ms <= q75), diff=abs(mj - ms))
    res['P3'] = verdict
    held = any(v['joint_in'] and not v['sep_in'] for v in verdict.values()); fals = all(v['diff'] < 0.05 for v in verdict.values())
    res['P3_verdict'] = 'holds' if held else ('falsified' if fals else 'inconclusive')
    np.savez(J / 'csv/s2_joint_model.npz', Bj=Bj, Bf=Bf, Aj=Aj, Sj=Sj, Ah=Ah, Sh=Sh, Af=Af, Sf=Sf, rj=rj, rf=rf)
    json.dump(res, open(J / 'csv/s2_p3_dev.json', 'w'), indent=1); print(json.dumps(res, indent=1))


# ------------------------------------------------------------------ P4
LAGB = [(-15 + 3 * j, -15 + 3 * j + 3) for j in range(10)]                    # 0.12 s bins over -0.6 .. +0.6 s


def kern(ev, n):
    """columns: for each lag bin [l0,l1), count of events e with t - e in [l0, l1)  (l>0: event before the blink)"""
    x = np.zeros(n); x[ev[(ev >= 0) & (ev < n)]] += 1
    cs = np.r_[0, np.cumsum(x)]
    out = []
    for l0, l1 in LAGB:
        hi = np.clip(np.arange(n) - l0 + 1, 0, n); lo = np.clip(np.arange(n) - l1 + 1, 0, n)
        out.append(cs[hi] - cs[lo])
    return np.stack(out, 1)


def prosody(s):
    v = s['vad'].astype(int); n = len(v); ps, pe = [], []; i = 0
    while i < n:
        if v[i] == 0:
            j = i
            while j < n and v[j] == 0: j += 1
            if j - i >= 8: ps.append(i); pe.append(j)
            i = j
        else: i += 1
    words = [int(round(w['start'] * FS)) - s['a'] for w in json.load(open(Path(s.get('asr_dir', W13 / 'asr_snapped')) / f"{s['unit']}.json"))['words']]
    return np.array(ps, int), np.array(pe, int), np.array(words, int)


def head_ev(s):
    try: import eval_panel as EP
    except ImportError as _e: raise ImportError("head_ev needs the module 'eval_panel', which is not part of this repository (train.sh and the entry programs do not use head_ev)") from _e
    return np.asarray(EP.head_apex(s['rot'].astype(float)), int)


def poisson_fit(X, y, off=None, it=30):
    b = np.zeros(X.shape[1]); b[0] = np.log(y.mean() + 1e-9)
    for _ in range(it):
        eta = X @ b; mu = np.exp(np.clip(eta, -30, 30)); g = X.T @ (y - mu); H = (X * mu[:, None]).T @ X + 1e-6 * np.eye(len(b))
        d = np.linalg.solve(H, g); b += d
        if np.abs(d).max() < 1e-7: break
    mu = np.exp(np.clip(X @ b, -30, 30)); dev = 2 * np.sum(np.where(y > 0, y * np.log(np.maximum(y, 1e-12) / mu), 0) - (y - mu))
    return b, dev


def p4(split=lambda k: k % 10 == 9, tag='dev', nperm=200, pairs=None):
    P = load(split) if pairs is None else pairs; rng = np.random.default_rng(11)
    rows = []
    for si, (s, f) in enumerate(P):
        n = len(s['vad']); ps, pe, wd = prosody(s); hv = head_ev(s)
        rows.append(dict(y=f['blink_on'].astype(float), H=kern(hv, n), PR=np.concatenate([kern(ps, n), kern(pe, n), kern(wd, n)], 1), hv=hv, n=n))
    ns = len(rows)
    def stack(use_h, use_p, Hs=None):
        Xs, ys = [], []
        for i, r in enumerate(rows):
            D = [np.eye(ns)[i][None].repeat(r['n'], 0)]
            if use_p: D.append(r['PR'])
            if use_h: D.append(Hs[i] if Hs is not None else r['H'])
            Xs.append(np.concatenate(D, 1)); ys.append(r['y'])
        return np.concatenate(Xs), np.concatenate(ys)
    X0, y = stack(False, True); X1, _ = stack(True, True)
    _, d0 = poisson_fit(X0, y); b1, d1 = poisson_fit(X1, y); dD = d0 - d1
    Xn0, _ = stack(False, False); Xn1, _ = stack(True, False); _, dn0 = poisson_fit(Xn0, y); _, dn1 = poisson_fit(Xn1, y)
    perm = []
    for _ in range(nperm):
        Hs = []
        for r in rows:
            sh = int(rng.integers(125, max(126, r['n'] - 125))); Hs.append(kern((r['hv'] + sh) % r['n'], r['n']))
        Xp, _ = stack(True, True, Hs); _, dp = poisson_fit(Xp, y); perm.append(d0 - dp)
    hb = b1[-len(LAGB):]; rr = np.exp(hb)
    res = dict(tag=tag, n_spans=ns, n_blinks=int(y.sum()), n_head_apex=int(sum(len(r['hv']) for r in rows)),
               dD_with_prosody=float(dD), perm95=float(np.percentile(perm, 95)), perm_p=float((np.sum(np.array(perm) >= dD) + 1) / (nperm + 1)),
               rate_ratio_by_lag=dict(zip([f'{l0 / FS:+.2f}..{l1 / FS:+.2f}s' for l0, l1 in LAGB], np.round(rr, 3).tolist())),
               peak_rate_ratio=float(rr.max()), dD_without_prosody=float(dn0 - dn1))
    res['P4_verdict'] = 'holds' if (dD > res['perm95'] and rr.max() >= 1.2) else ('falsified' if dD <= res['perm95'] else 'inconclusive')
    json.dump(res, open(J / f'csv/s2_p4_{tag}.json', 'w'), indent=1); print(json.dumps(res, indent=1))


def p3_eval(P, tag, sc=None):
    """frozen S2 models (csv/s2_joint_model.npz) + frozen S1 head model on new spans; same statistic as p3()"""
    B1, W1, C1, m, sel = F1.load_model(); z = np.load(J / 'csv/s2_joint_model.npz')
    Bj, Bsep = z['Bj'], np.concatenate([B1, z['Bf']], 1)
    sc = sc or F1.unit_scale([s for s, _ in P]); rng = np.random.default_rng(7)
    real = {1: [], 2: []}; gj = {1: [], 2: []}; gs = {1: [], 2: []}; sse = ss = 0
    for s, f in P:
        X = F1.design(s, sc[s['unit']])[:, m]; Y = np.concatenate([F1.target(s), face_target(f)], 1); n = len(Y)
        sse = sse + ((Y - X @ Bj) ** 2).sum(0); ss = ss + (Y ** 2).sum(0)
        for k in (1, 2): real[k].append(np.corrcoef(Y[:, 0], Y[:, 5 + k])[0, 1])
        for _ in range(5):
            Gj = X @ Bj + var_sample(z['Aj'], z['Sj'], n, rng)
            Gs = X @ Bsep + np.concatenate([var_sample(z['Ah'], z['Sh'], n, rng), var_sample(z['Af'], z['Sf'], n, rng)], 1)
            for k in (1, 2):
                gj[k].append(np.corrcoef(Gj[:, 0], Gj[:, 5 + k])[0, 1]); gs[k].append(np.corrcoef(Gs[:, 0], Gs[:, 5 + k])[0, 1])
    res = dict(tag=tag, n_spans=len(P), r2_joint=dict(zip(F1.DIMS + FACE, np.round(1 - sse / ss, 4).tolist())), P3={})
    for k, nm in [(1, 'AU01'), (2, 'AU02')]:
        q25, q50, q75 = np.nanpercentile(real[k], [25, 50, 75]); mj, ms = float(np.nanmedian(gj[k])), float(np.nanmedian(gs[k]))   # 事后 NaN fix (constant-AU spans)
        res['P3'][nm] = dict(real_median=float(q50), real_iqr=[float(q25), float(q75)], joint_median=mj, sep_median=ms,
                             joint_in=bool(q25 <= mj <= q75), sep_in=bool(q25 <= ms <= q75), diff=abs(mj - ms))
    v = res['P3']; held = any(x['joint_in'] and not x['sep_in'] for x in v.values()); fals = all(x['diff'] < 0.05 for x in v.values())
    res['P3_verdict'] = 'holds' if held else ('falsified' if fals else 'inconclusive')
    return res


if __name__ == '__main__':
    {'checks': checks, 'p3': p3, 'p4': p4}[sys.argv[1]]()
