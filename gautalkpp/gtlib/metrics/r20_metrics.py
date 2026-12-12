#!/usr/bin/env python3
# r20 copy: only the stream / rt_coll lookup (r20 dirs first) and output dir (J/r20_repro/out) changed.
"""r15 copy: + D4-D7 context keys (lr_silsp50, lr_spesp50, d_silstill, d_spestill; silence = VAD false run >= 10 frames) and the per-replicate
bootstrap readings saved to out/BOOT_METRICS_<tag>.npz for paired deltas (ABLATION_PROTOCOL 3.2); every r14 key / statement unchanged.
r14 copy of r13 (arms read from the r14 streams when present, else r13 streams; output out/METRICS_r14.json). r13 density audit -- original metric set + density statistics, calibrated by a real-vs-real null (CPU only; any job wrapper).
Metric code reused read-only:
  r54_common (TG/experiments/r54_submission_metrics/metric_impl): body_velocity / speed_acceleration / kinematic_features (FGD-kin features, r54 definition)
  plan_s.community_metrics: bailando_beat_alignment (BA, sigma 3), bailando_motion_beats (sigma-5 smoothed geodesic speed minima),
                            diffposetalk_same_input_diversity (Div), vasa_delta_p (Delta-P)
  evalreg v1 (r1/registry/scripts/evalreg.py, frozen 416e6797, via rm_lib): euler_to_R (declared R = Rz(roll) Ry(yaw) Rx(pitch)), frechet, ErRef neutral_R
  rm_lib (r10/measure, frozen 75f1abeb): frame_feats (3.125 Hz LP, still < P20, Schmitt reversals, speed peaks, hold runs) + thresholds_fit.json
For bulk speed the per-frame Python loops of community_metrics (geodesic per frame, Div pair loop) are vectorised here; the vectorised BA / Div / Delta-P are
asserted equal (|diff| <= 1e-9) to the original functions on a verification subset at start-up (gate G-VEC).  Jerk W1 is new (same pattern as accel W1).
Audio beats for BA (the reference-speaker cache has no prosody_p0 column 20): rising edges of the cache onset strength pa[:,2] >= REAL 0-6 p85, mirroring the original
definition (rising edges of spectral flux >= ~train p85; Macron schema onset_threshold_flux_train_p85).  W1 by 4000-point quantile grid (checked vs scipy).
Null: R = 300 random 28-video sets out of the 202 REAL fit videos, each read against the reference rebuilt from the other 174 (== rt_null design); arms: each
single-draw group (95 spans, 28 videos) read against all 202 -> median of 20 draws; REAL split 7 read once.  Gap unit = null sd.  CI: 28-video cluster bootstrap
(paired arm vs REAL s7, one draw per replicate).  Half-split: 200 random 14/14 halves of REAL split 7, sd of (A - B).
usage: --arms G4 G4a10 ...   -> out/METRICS_d13.json (+ out/fig_d13.npz)"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r20_repro/scripts/r20_metrics.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import sys, json, time, argparse, hashlib, itertools
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import argrelextrema
from scipy.stats import wasserstein_distance
J = Path(_gtpaths.src('J')); A = J / 'r20_repro'; RT20 = Path(_gtpaths.src('RT/r20_repro/streams')); RTS = Path(_gtpaths.src('RT/r13_density/streams')); RTS14 = Path(_gtpaths.src('RT/r15_ablation/streams'))
pass
from gtlib.metrics import rm_lib as RM                                                                        # noqa: E402
ST, ER = RM.ST, RM.ER
TG = Path(_gtpaths.src('TG')); pass; pass
from gtlib.metrics import r54_common as R54                                                                   # noqa: E402
from gtlib.metrics.plan_s import community_metrics as CM                                                  # noqa: E402
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
FPS = 25.0; UQ = (np.arange(4000) + 0.5) / 4000; NNULL = 300; NBOOT = 300; NHALF = 200; SEED = 20261016
THR = json.load(open(RM.THR_FILE)); NEUTRAL = ER.ErRef.load(ER.OUTD / 'er_ref_fit.npz').neutral
W1K = ('s_raw', 'a_raw', 'j_raw', 's_lp', 'a_lp', 'j_lp')


def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def geo_speed_deg(R):
    rel = np.einsum('tji,tjk->tik', R[:-1], R[1:]); c = np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0); return np.rad2deg(np.arccos(c))


def motion_beats(sp_deg):
    return np.asarray(argrelextrema(gaussian_filter1d(sp_deg, sigma=5.0), np.less)[0] + 1, np.int64)


def ba_terms(ab, mb):
    if len(ab) == 0 or len(mb) == 0: return 0.0, 0
    d2 = np.min((mb[None, :] - ab[:, None]).astype(np.float64) ** 2, axis=1); return float(np.exp(-d2 / 18.0).sum()), len(ab)


def kin_sums(F):
    return np.r_[len(F), F.sum(0), (F.T @ F).ravel()]


def sil_mask(vad, smin=10):
    x = np.r_[0, (~np.asarray(vad, bool)).astype(np.int8), 0]; d = np.diff(x); s = np.flatnonzero(d == 1); e = np.flatnonzero(d == -1); m = np.zeros(len(vad), bool)
    for a, b in zip(s, e):
        if b - a >= smin: m[a:b] = True
    return m


def span_items(rot_deg, onset, thr_on, vad=None):
    rot_deg = np.asarray(rot_deg, np.float64); n = len(rot_deg); it = dict(n=n)
    lr = ST.lowpass(rot_deg)
    for tag, M in (('raw', ER.euler_to_R(rot_deg)), ('lp', ER.euler_to_R(lr))):
        v = R54.body_velocity(M); a = np.diff(v, axis=0) * FPS; j = np.diff(a, axis=0) * FPS
        it[f's_{tag}'] = np.linalg.norm(v, axis=1).astype(np.float32); it[f'a_{tag}'] = np.linalg.norm(a, axis=1).astype(np.float32); it[f'j_{tag}'] = np.linalg.norm(j, axis=1).astype(np.float32)
        it[f'fgd_{tag}'] = kin_sums(R54.kinematic_features(M, NEUTRAL))
        if tag == 'raw': Rraw = M
    g = geo_speed_deg(Rraw); it['dP'] = np.r_[g.sum(), len(g)]
    mb = motion_beats(g); on = np.asarray(onset, np.float64) >= thr_on; ab = np.flatnonzero(on & np.r_[True, ~on[:-1]]).astype(np.int64)
    s, k = ba_terms(ab, mb); s2, _ = ba_terms(ab, (mb + n // 2) % n)
    it['ba'] = np.r_[s, k, s2, len(mb)]
    ff = RM.frame_feats(rot_deg, np.zeros((n, 3)), THR)
    it['sp'] = ff['sp'].astype(np.float32); it['ac'] = ff['ac'].astype(np.float32)
    hl = ff['hl'][ff['hl'] >= RM.HOLD_MIN]
    it['cnt'] = np.r_[n, ff['still'].sum(), len(hl), hl.sum(), (hl >= 13).sum(), len(np.unique(np.r_[ff['ev']['y'], ff['ev']['p']])), len(ff['ev2']['y']), len(ff['pk'])]
    it['hl'] = hl.astype(np.int32); it['ipi'] = np.diff(ff['pk']).astype(np.int32)
    sil = sil_mask(np.asarray(vad) > 0.5); stl = ff['still']
    it['sp_sil'] = ff['sp'][sil].astype(np.float32); it['sp_spe'] = ff['sp'][~sil].astype(np.float32)
    it['cnt2'] = np.r_[sil.sum(), stl[sil].sum(), (~sil).sum(), stl[~sil].sum()].astype(np.float64)
    return it


# ------------------------------------------------------------------ set reading
class Ref:
    def __init__(self, items, scale):
        self.Q = {k: np.quantile(np.concatenate([i[k] for i in items]), UQ) for k in W1K}
        self.fgd = {t: mom(sum(i[f'fgd_{t}'] for i in items), scale[t]) for t in ('raw', 'lp')}
        sp = np.concatenate([i['sp'] for i in items]); ac = np.concatenate([i['ac'] for i in items])
        self.qsp = np.percentile(sp, [10, 50, 90, 99]); self.qac = np.percentile(ac, [10, 50, 90, 99])
        self.base = base_stats(items)
        self.qsil = np.percentile(np.concatenate([i['sp_sil'] for i in items]), 50); self.qspe = np.percentile(np.concatenate([i['sp_spe'] for i in items]), 50)


def mom(S, sc):
    n = S[0]; mu = S[1:10] / n; C = (S[10:].reshape(9, 9) - n * np.outer(mu, mu)) / (n - 1); D = 1.0 / sc
    return mu * D, C * np.outer(D, D)


def base_stats(items):
    c = sum(i['cnt'] for i in items); secs = c[0] / FPS; ba = sum(i['ba'] for i in items); dp = sum(i['dP'] for i in items)
    ipi = np.concatenate([i['ipi'] for i in items]); hl = np.concatenate([i['hl'] for i in items])
    return dict(still=c[1] / c[0], hold_mean_s=(c[3] / max(c[2], 1)) / FPS, hold05_pm=c[4] / secs * 60, rev_any=c[5] / secs, rev_y2=c[6] / secs, pk=c[7] / secs,
                ipi_mean=float(np.mean(ipi)) / FPS if len(ipi) else np.nan, BA=ba[0] / ba[1], BA_shift=ba[2] / ba[1], mbeat=ba[3] / secs, dP=dp[0] / dp[1],
                hold_p90_s=float(np.percentile(hl, 90)) / FPS if len(hl) else np.nan, silstill=sum(i['cnt2'] for i in items)[1] / max(sum(i['cnt2'] for i in items)[0], 1),
                spestill=sum(i['cnt2'] for i in items)[3] / max(sum(i['cnt2'] for i in items)[2], 1))


def read_set(items, ref, scale):
    o = {}
    for k in W1K: o[f'W1_{k}'] = float(np.mean(np.abs(np.quantile(np.concatenate([i[k] for i in items]), UQ) - ref.Q[k])))
    for t in ('raw', 'lp'):
        mu, C = mom(sum(i[f'fgd_{t}'] for i in items), scale[t]); o[f'FGDkin_{t}'] = ER.frechet(mu, C, *ref.fgd[t])
    sp = np.concatenate([i['sp'] for i in items]); ac = np.concatenate([i['ac'] for i in items])
    for q, a_, b_ in zip((10, 50, 90, 99), np.percentile(sp, [10, 50, 90, 99]), ref.qsp): o[f'lr_sp{q}'] = float(np.log(a_ / b_))
    for q, a_, b_ in zip((10, 50, 90, 99), np.percentile(ac, [10, 50, 90, 99]), ref.qac): o[f'lr_ac{q}'] = float(np.log(a_ / b_))
    b = base_stats(items); rb = ref.base
    o['BA'] = b['BA']; o['BA_shift'] = b['BA_shift']; o['BA_excess'] = b['BA'] - b['BA_shift']
    o['d_still'] = b['still'] - rb['still']
    for k in ('hold_mean_s', 'hold05_pm', 'rev_any', 'rev_y2', 'pk', 'ipi_mean', 'mbeat', 'dP', 'hold_p90_s'): o[f'lr_{k}'] = float(np.log(b[k] / rb[k]))
    sps = np.concatenate([i['sp_sil'] for i in items]); spp = np.concatenate([i['sp_spe'] for i in items])
    o['lr_silsp50'] = float(np.log(np.percentile(sps, 50) / ref.qsil)) if len(sps) else np.nan; o['lr_spesp50'] = float(np.log(np.percentile(spp, 50) / ref.qspe))
    o['d_silstill'] = b['silstill'] - rb['silstill']; o['d_spestill'] = b['spestill'] - rb['spestill']
    o['raw'] = b
    return o


def scalars(o): return {k: v for k, v in o.items() if k != 'raw'}


# ------------------------------------------------------------------ G-VEC: vectorised == original community functions
def gate_vec(real, arm_rot, off):
    res = {}
    for s in range(3):
        a, b = real['s7_off'][s], real['s7_off'][s + 1]; rot = real['s7_rot'][a:b].astype(np.float64); R = ER.euler_to_R(rot); n = len(R)
        on = real['s7_ctx'][a:b, 2] >= THR_ON; ab = np.flatnonzero(on & np.r_[True, ~on[:-1]])
        if len(ab) == 0: continue
        orig = CM.bailando_beat_alignment(ab.tolist(), R)['value']; s_, k_ = ba_terms(ab.astype(np.int64), motion_beats(geo_speed_deg(R)))
        dp_o = CM.vasa_delta_p(R)['value_deg_per_frame']; g = geo_speed_deg(R)
        res[f'BA_span{s}'] = dict(orig=orig, vec=s_ / k_, ok=bool(abs(orig - s_ / k_) <= 1e-9)); res[f'dP_span{s}'] = dict(orig=dp_o, vec=float(g.mean()), ok=bool(abs(dp_o - g.mean()) <= 1e-9))
    a, b = off[0], off[1]; Rs = [ER.euler_to_R(arm_rot[d, a:b].astype(np.float64)) for d in range(3)]
    dv_o = CM.diffposetalk_same_input_diversity(Rs)['value_deg']; dv_v = div_span(Rs)
    res['Div_span0'] = dict(orig=dv_o, vec=dv_v, ok=bool(abs(dv_o - dv_v) <= 1e-9))
    res['PASS'] = bool(all(v['ok'] for k, v in res.items() if isinstance(v, dict))); return res


def div_span(Rs):
    pm = []
    for x, y in itertools.combinations(Rs, 2):
        rel = np.einsum('tji,tjk->tik', x, y); c = np.clip((np.trace(rel, axis1=1, axis2=2) - 1.0) * 0.5, -1.0, 1.0); pm.append(float(np.mean(np.rad2deg(np.arccos(c)))))
    return float(np.mean(pm))


# ------------------------------------------------------------------ main
def main():
    global THR_ON
    ap = argparse.ArgumentParser(); ap.add_argument('--arms', nargs='+', required=True); ap.add_argument('--nnull', type=int, default=NNULL); ap.add_argument('--nboot', type=int, default=NBOOT); ap.add_argument('--nhalf', type=int, default=NHALF); ap.add_argument('--tag', required=True); a = ap.parse_args(); t0 = time.time(); BOOTSAVE = {}
    real = dict(np.load(RTS / 'real.npz')); THR_ON = float(np.percentile(real['fit_ctx'][:, 2], 85))
    fo, fu = real['fit_off'], real['fit_unit']; FIT = [span_items(real['fit_rot'][fo[s]:fo[s + 1]], real['fit_ctx'][fo[s]:fo[s + 1], 2], THR_ON, real['fit_ctx'][fo[s]:fo[s + 1], 0]) for s in range(len(fu))]
    so, su = real['s7_off'], real['s7_unit']; R7 = [span_items(real['s7_rot'][so[s]:so[s + 1]], real['s7_ctx'][so[s]:so[s + 1], 2], THR_ON, real['s7_ctx'][so[s]:so[s + 1], 0]) for s in range(len(su))]
    log('real items', len(FIT), len(R7), round(time.time() - t0, 1))
    # global FGD scale (r54: std of fit kinematic features), from all REAL fit frames, per variant
    scale = {}
    for t in ('raw', 'lp'):
        S = sum(i[f'fgd_{t}'] for i in FIT); n = S[0]; mu = S[1:10] / n; var = np.diag(S[10:].reshape(9, 9)) / n - mu ** 2; sd = np.sqrt(np.maximum(var, 0)); scale[t] = np.where(sd > 1e-8, sd, 1.0)
    FITU = np.unique(fu); U7 = np.unique(su); ufit = {u: [s for s in range(len(fu)) if fu[s] == u] for u in FITU}; u7 = {u: [s for s in range(len(su)) if su[s] == u] for u in U7}
    REF = Ref(FIT, scale)
    # null
    rng = np.random.default_rng(SEED); NULL = []
    for r in range(a.nnull):
        S = rng.choice(FITU, 28, replace=False); Cm = np.setdiff1d(FITU, S)
        ref = Ref([FIT[s] for u in Cm for s in ufit[u]], scale); NULL.append(scalars(read_set([FIT[s] for u in S for s in ufit[u]], ref, scale)))
        if r % 50 == 49: log('null', r + 1, round(time.time() - t0, 1))
    keys = list(NULL[0]); NV = {k: np.asarray([d[k] for d in NULL]) for k in keys}
    nmu = {k: float(np.nanmean(NV[k])) for k in keys}; nsd = {k: float(np.nanstd(NV[k], ddof=1)) for k in keys}; nsd = {k: (v if v > 0 else float('nan')) for k, v in nsd.items()}
    r7 = read_set(R7, REF, scale)
    # W1 quantile-grid check vs scipy (REAL s7)
    w1chk = {k: dict(grid=r7[f'W1_{k}'], scipy=float(wasserstein_distance(np.concatenate([i[k] for i in R7]), np.concatenate([i[k] for i in FIT])))) for k in W1K}
    # half split of REAL s7
    rh = np.random.default_rng(SEED + 1); HALF = []
    for h in range(a.nhalf):
        p = rh.permutation(U7); Aa = [R7[s] for u in p[:14] for s in u7[u]]; Bb = [R7[s] for u in p[14:] for s in u7[u]]
        ra, rb = scalars(read_set(Aa, REF, scale)), scalars(read_set(Bb, REF, scale)); HALF.append({k: ra[k] - rb[k] for k in keys})
    hsd = {k: float(np.nanstd([d[k] for d in HALF], ddof=1)) for k in keys}
    out = dict(kind='R13_DENSITY_METRICS', time=time.strftime('%F %T'), code=fmd5(__file__), thr_onset_p85=THR_ON, thresholds=str(RM.THR_FILE), thr_md5=fmd5(RM.THR_FILE),
               n_null=a.nnull, n_boot=a.nboot, n_half=a.nhalf, null_mean=nmu, null_sd=nsd, half_sd=hsd, REAL7=dict(read=scalars(r7), raw=r7['raw'], z={k: (r7[k] - nmu[k]) / nsd[k] for k in keys}),
               REF_raw=REF.base, W1_grid_check=w1chk, arms={})
    figd = dict(real7_sp=np.concatenate([i['sp'] for i in R7]), real7_ac=np.concatenate([i['ac'] for i in R7]), real7_hl=np.concatenate([i['hl'] for i in R7]),
                fit_sp=np.concatenate([i['sp'] for i in FIT]), fit_ac=np.concatenate([i['ac'] for i in FIT]), fit_hl=np.concatenate([i['hl'] for i in FIT]),
                real7_ipi=np.concatenate([i['ipi'] for i in R7]))
    for k in keys: figd[f'null__{k}'] = NV[k]
    gate_done = False
    for name in a.arms:
        zp = (RT20 / f'{name}.npz') if (RT20 / f'{name}.npz').exists() else ((RTS14 / f'{name}.npz') if (RTS14 / f'{name}.npz').exists() else (RTS / f'{name}.npz')); z = np.load(zp); rot = z['rot']; off = z['off']; units = z['units7']; nd = rot.shape[0]; assert np.array_equal(units, su) and np.array_equal(off, so)   # r20: baseline streams first
        if not gate_done: out['G_VEC'] = gate_vec(real, rot, off); gate_done = True; log('G-VEC', out['G_VEC']['PASS'])
        IT = [[span_items(rot[d, off[s]:off[s + 1]], real['s7_ctx'][off[s]:off[s + 1], 2], THR_ON, real['s7_ctx'][off[s]:off[s + 1], 0]) for s in range(len(su))] for d in range(nd)]
        per = [read_set(IT[d], REF, scale) for d in range(nd)]
        med = {k: float(np.median([p[k] for p in per])) for k in keys}
        # diversity (all draws, frame-weighted over spans)
        dv_n = 0.0; dv_s = 0.0
        for s in range(len(su)):
            Rs = [ER.euler_to_R(rot[d, off[s]:off[s + 1]].astype(np.float64)) for d in range(nd)]; L = off[s + 1] - off[s]; dv_s += div_span(Rs) * L; dv_n += L
        # bootstrap (paired, one draw per replicate)
        rb = np.random.default_rng(SEED + 2); BO = []
        for b in range(a.nboot):
            pick = rb.choice(U7, 28, replace=True); d = b % nd
            ga = scalars(read_set([IT[d][s] for u in pick for s in u7[u]], REF, scale)); ra = scalars(read_set([R7[s] for u in pick for s in u7[u]], REF, scale))
            BO.append({k: ((ga[k] - ra[k]) / nsd[k]) for k in keys} | {f'arm__{k}': ga[k] for k in keys})
        for k in keys: BOOTSAVE[f'{name}__arm__{k}'] = np.asarray([x[f'arm__{k}'] for x in BO]); BOOTSAVE[f'{name}__gap__{k}'] = np.asarray([x[k] for x in BO])
        ci = {k: [float(np.nanpercentile([x[k] for x in BO], 2.5)), float(np.nanpercentile([x[k] for x in BO], 97.5))] for k in keys}
        cia = {k: [float(np.nanpercentile([x[f'arm__{k}'] for x in BO], 2.5)), float(np.nanpercentile([x[f'arm__{k}'] for x in BO], 97.5))] for k in keys}
        rawm = {k: float(np.median([p['raw'][k] for p in per])) for k in per[0]['raw']}
        out['arms'][name] = dict(read=med, raw=rawm, z_null={k: (med[k] - nmu[k]) / nsd[k] for k in keys}, gap_vs_real7={k: (med[k] - r7[k]) / nsd[k] for k in keys},
                                 gap_ci=ci, read_ci=cia, Div_deg=dv_s / dv_n, per_draw={k: [float(p[k]) for p in per] for k in keys}, streams_md5=fmd5(zp))
        figd[f'{name}_sp'] = np.concatenate([i['sp'] for i in IT[0]]); figd[f'{name}_ac'] = np.concatenate([i['ac'] for i in IT[0]]); figd[f'{name}_hl'] = np.concatenate([i['hl'] for i in IT[0]])
        figd[f'{name}_ipi'] = np.concatenate([i['ipi'] for i in IT[0]])
        log(name, 'done', round(time.time() - t0, 1), 'BA', round(med['BA'], 4), 'gap sW1raw', round(out['arms'][name]['gap_vs_real7']['W1_s_raw'], 2), 'Div', round(dv_s / dv_n, 3))
        del IT, rot
    out['secs'] = round(time.time() - t0, 1)
    p = A / f'out/METRICS_{a.tag}.json'; json.dump(out, open(p, 'w'), indent=1, default=float); np.savez_compressed(A / f'out/BOOT_METRICS_{a.tag}.npz', **BOOTSAVE); log('wrote', p, fmd5(p))


if __name__ == '__main__':
    main()
