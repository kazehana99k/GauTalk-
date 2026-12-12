#!/usr/bin/env python3
"""P2B-BUILD component (5): scoring.  Reuses ob_base_r2 code: evr2_ruler.feat / es_fair (fair U-statistic
energy score), evr2_ruler.Boot (28-video clustered bootstrap, B 2000, seed 0, row 0 = point), and a copy of the timing machinery
(lock_sums / excess, R1 obr_score_ana item 3) and monitor definitions.  CPU only.
  real reference of a split: real rotation (float32 cache pose, as R1 run_set) -> OC.stats_of on the word rows (OC.rows_for, R1 dur_edges) -> X_real;
      SD of the real features standardises every arm (split 8: == R2 real_ref real_feature_sd); real G2 references; real unit peak speed p90
  per gen config (arm, slot, cond, cfg) and XR weight w: per-row fair ES (M = 20), monitors, seams, apex -> timing excess, segment peak speed
  contrasts: dES_audio rows = ES(mis) - ES(true); H1 rows = dES(G) - dES(ARE); H2 rows = ES(G) - ES(ARE); speech-lock difference
  guards (SG_PHASE2): G2 (rot_std per axis <= max(5 %, ARE distance); peak-speed p90 ratio in [0.95, 1.05]: primary kin_p90, alternative segment
      peak p90; R2-style G2 vs ARE descriptive), G5 seam p95 <= 2.16, G7 vad_80ms >= ARE - 0.02, coverage 1.0 and 0 retrieval fallbacks
usage: p2b_score.py --split 7|8 --stems <gen stems ...> --ref <ARE stem (true, cfg1)> [--tag NAME]   -> score/s<split>/score_<tag>.json + rows_<tag>.npz
       p2b_score.py --gate_sc   (G-SC: real X split 7 / 8 vs R1 real_s7 / real_val8; ES / timing / monitors of R2 archived A.npz; real G2 refs)"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r1/registry/erlib/p2b_score.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import sys, json, time, argparse
from pathlib import Path
import numpy as np
pass
from gtlib.core import p2b_common as C                                                                     # noqa: E402
OC, RU, pat = C.OC, C.RU, C.pat
NB = 2000; WINS = np.array([1, 2, 4]); WN = ['40ms', '80ms', '160ms']
MKEYS = ['rot_std_pitch', 'rot_std_yaw', 'rot_std_roll', 'kin_p50', 'kin_p90', 'events_per_min', 'apex_per_min']


# ------------------------------------------------------------------ real reference
class Real:
    def __init__(self, split):
        D = C.data(); self.split = split; self.h = np.load(C.H_REF); de = np.load(C.DUR_EDGES)
        self.ids, self.T, self.span_vid = C.split_info(split); self.nsp = len(self.ids)
        self.ROWS = OC.rows_for(D, self.ids, de); self.NR = sum(len(r) for r in self.ROWS)
        self.vid = np.array([r['strat'][0] for rows in self.ROWS for r in rows])
        rr = [np.asarray(D.F['pose'][D.spans[j]['fs']:D.spans[j]['fs'] + D.spans[j]['n'], :3], np.float32) for j in self.ids]
        self.XR, self.monr = OC.stats_of(rr, self.ROWS, self.h); self.XR = self.XR.astype(np.float64)
        self.zr0 = RU.feat(self.XR); self.SDz = self.zr0.std(0); self.zr = self.zr0 / self.SDz
        self.apex = [C.head_apex(r_.astype(float)) for r_ in rr]
        self.BT = RU.Boot(self.vid, NB); self.W1 = self.BT.W1; self.NV = len(self.BT.U); self.SVI = self.BT.vix(self.span_vid)
        pk = []
        for i, j in enumerate(self.ids):
            n = self.T[i]; lp = pat.lowpass(np.asarray(rr[i], np.float64)); spd = np.r_[0, np.linalg.norm(np.diff(lp, axis=0), axis=1)] * 25
            g = D.segs(j, ('s', 'dur'))
            for s, d in zip(g['s'], g['dur']):
                if s < n: pk.append(spd[s:min(s + d, n - 1) + 1].max())
        apr = float(sum(len(a) for a in self.apex) / self.T.sum() * 1500)
        self.G2 = dict(rot_std_pitch=self.monr['rot_std'][0], rot_std_yaw=self.monr['rot_std'][1], rot_std_roll=self.monr['rot_std'][2],
                       kin_p50=self.monr['kin_p50'], kin_p90=self.monr['kin_p90'], events_per_min=self.monr['speed_peaks_per_min'], apex_per_min=apr,
                       seg_peak_p90=float(np.percentile(pk, 90)))
        self.seams = np.asarray(sum([C.seams(np.asarray(r_, float), D.segs(j, ('s',))['s']) for r_, j in zip(rr, self.ids)], []))
        # timing pieces (G7 block)
        self.PIECE = []
        for i, j in enumerate(self.ids):
            sp = D.spans[j]; n = sp['n']; vad = (np.asarray(D.F['pa'][sp['fs']:sp['fs'] + n, 0]) > 0.5).astype(int); Sx = RU.stress_frames(sp)
            if len(Sx) == 0: self.PIECE.append(None); continue
            hitf = (near_dist(np.arange(n), Sx)[:, None] <= WINS[None]).astype(float); eb = np.digitize(edge_dist(vad), [3, 6, 11])
            rv = {v: hitf[vad == v].mean(0) if (vad == v).any() else np.zeros(3) for v in (0, 1)}
            rvr = {(v, b): hitf[(vad == v) & (eb == b)].mean(0) if ((vad == v) & (eb == b)).any() else rv[v] for v in (0, 1) for b in range(4)}
            self.PIECE.append(dict(vad=vad, hitf=hitf, eb=eb, rv=rv, rvr=rvr, vix=self.SVI[i], n=n))
        self.EXR = excess(self.W1 @ lock_sums(self, self.apex))

    def es_rows(self, X64):
        """X64 [M, rows, 4] (OC.stats_of order) -> fair ES per row"""
        return RU.es_fair(RU.feat(X64) / self.SDz, self.zr)


def near_dist(x, Sx):
    x = np.asarray(x)
    if len(Sx) == 1: return np.abs(x - Sx[0])
    i = np.clip(np.searchsorted(Sx, x), 1, len(Sx) - 1); return np.minimum(np.abs(x - Sx[i - 1]), np.abs(Sx[i] - x))


def edge_dist(vad):
    T_ = len(vad); ch = np.flatnonzero(np.diff(vad) != 0) + 0.5; ch = np.r_[-0.5, ch, T_ - 0.5]
    return np.floor(near_dist(np.arange(T_), ch)).astype(int)


def lock_sums(R, apex_list):
    acc = np.zeros((R.NV, 10))
    for i, x in enumerate(apex_list):
        p = R.PIECE[i]
        if p is None or len(x) == 0: continue
        x = np.asarray(x, int); x = x[(x >= 0) & (x < p['n'])]
        if len(x) == 0: continue
        obs = p['hitf'][x]; vn = np.stack([p['rv'][v] for v in p['vad'][x]]); vr = np.stack([p['rvr'][(v, b)] for v, b in zip(p['vad'][x], p['eb'][x])])
        acc[p['vix']] += np.r_[len(x), obs.sum(0), vn.sum(0), vr.sum(0)]
    return acc


def excess(A_):
    n = A_[:, :1]; return np.stack([(A_[:, 1:4] - A_[:, 4:7]) / n, (A_[:, 1:4] - A_[:, 7:10]) / n], 1)


def split_apex(flat, counts):
    o = np.r_[0, np.cumsum(counts)]; return [flat[o[k]:o[k + 1]] for k in range(len(counts))]


def timing(R, apex_flat, apex_n):
    """apex_n [M, nsp] -> excess [1+B, 2 (vad, vadrun), 3 windows] averaged over draws"""
    o = np.r_[0, np.cumsum(apex_n.ravel())]; nsp = apex_n.shape[1]; Eg = []
    for k in range(apex_n.shape[0]): Eg.append(excess(R.W1 @ lock_sums(R, split_apex(apex_flat[o[k * nsp]:o[(k + 1) * nsp]], apex_n[k]))))
    return np.mean(Eg, 0)


def monitors(R, mon, apex_n):
    per = [dict(rot_std_pitch=m['rot_std'][0], rot_std_yaw=m['rot_std'][1], rot_std_roll=m['rot_std'][2], kin_p50=m['kin_p50'], kin_p90=m['kin_p90'],
                events_per_min=m['speed_peaks_per_min'], apex_per_min=float(apex_n[k].sum() / R.T.sum() * 1500)) for k, m in enumerate(mon)]
    return {k: float(np.mean([p[k] for p in per])) for k in MKEYS}


S = RU.Boot.summ


# ------------------------------------------------------------------ one generated configuration
class Gen:
    def __init__(self, R, split, stem):
        f = C.GEN / f's{split}' / f'{stem}.npz'; js = json.load(open(f.with_suffix('.json'))); pass
        z = np.load(f); self.stem = stem; self.info = js; self.ws = [float(w) for w in z['ws']]; nw = len(self.ws)
        assert np.array_equal(z['ids'], R.ids) and z['X64'].shape[2] == R.NR
        self.X64 = z['X64']; mon = json.loads(str(z['mon'])); self.M = self.X64.shape[1]
        sn = z['seam_n']; so = np.r_[0, np.cumsum(sn.ravel())].reshape(-1)
        an = z['apex_n']; ao = np.r_[0, np.cumsum(an.reshape(nw, -1).sum(1))]
        pn = z['pk_n']; po = np.r_[0, np.cumsum(pn.reshape(nw, -1).sum(1))]
        so_w = np.r_[0, np.cumsum(sn.reshape(nw, -1).sum(1))]
        self.per_w = []
        for wi in range(nw):
            d = dict(w=self.ws[wi], X64=self.X64[wi], mon=mon[wi], seams=z['seams'][so_w[wi]:so_w[wi + 1]], apex=z['apex'][ao[wi]:ao[wi + 1]], apex_n=an[wi],
                     pk=z['pk'][po[wi]:po[wi + 1]], Eax=z['Eax'][wi])
            self.per_w.append(d)
        self.cover = js['cover']; self.fallbacks = js['fallbacks']; self.queries = js['queries']


def score_one(R, g, wi):
    d = g.per_w[wi]; es = R.es_rows(d['X64']); EG = timing(R, d['apex'], d['apex_n']); mon = monitors(R, d['mon'], d['apex_n'])
    return dict(es_rows=es, ESb=R.BT.row_mean(es), EG=EG, mon=mon, seam_p95=float(np.percentile(d['seams'], 95)) if len(d['seams']) else None,
                seg_peak_p90=float(np.percentile(d['pk'], 90)), cover_min=float(min(g.cover)), fallbacks=int(g.fallbacks[wi]), queries=int(g.queries[wi]),
                axis_share=(d['Eax'] / d['Eax'].sum(1, keepdims=True)).mean(0).tolist())


def guards(R, s, sA):
    """SG_PHASE2 guards of config s relative to the ARE reference sA (both score_one dicts)"""
    g = {}; it = {}
    for ax in ('pitch', 'yaw', 'roll'):
        k = f'rot_std_{ax}'; dist = abs(s['mon'][k] / R.G2[k] - 1); distA = abs(sA['mon'][k] / R.G2[k] - 1)
        it[k] = dict(arm=s['mon'][k], ARE=sA['mon'][k], real=R.G2[k], dist=dist, dist_ARE=distA, limit=max(0.05, distA), pass_=bool(dist <= max(0.05, distA)))
    kr = s['mon']['kin_p90'] / R.G2['kin_p90']; pr = s['seg_peak_p90'] / R.G2['seg_peak_p90']
    g['G2'] = dict(items=it, kin_p90_ratio=kr, kin_p90_ratio_ARE=sA['mon']['kin_p90'] / R.G2['kin_p90'], seg_peak_p90_ratio=pr,
                   seg_peak_p90_ratio_ARE=sA['seg_peak_p90'] / R.G2['seg_peak_p90'])
    rot_ok = all(v['pass_'] for v in it.values())
    g['G2']['pass_primary_kin_p90'] = bool(rot_ok and 0.95 <= kr <= 1.05); g['G2']['pass_alt_seg_peak'] = bool(rot_ok and 0.95 <= pr <= 1.05)
    g['G2']['readings_agree'] = g['G2']['pass_primary_kin_p90'] == g['G2']['pass_alt_seg_peak']; g['G2']['pass_'] = g['G2']['pass_primary_kin_p90']
    r2 = {}
    for k in MKEYS:                                                                   # R2-style G2 relative to ARE (descriptive)
        rel = s['mon'][k] / sA['mon'][k] - 1; closer = abs(s['mon'][k] - R.G2[k]) < abs(sA['mon'][k] - R.G2[k])
        dist = abs(s['mon'][k] - R.G2[k]) / R.G2[k] - (abs(sA['mon'][k] - R.G2[k]) / R.G2[k] + 0.02)
        r2[k] = dict(rel_to_ARE=rel, closer=bool(closer), dist_excess=dist, pass_=bool((abs(rel) <= 0.05 or closer) and dist <= 0))
    g['G2_R2style_descriptive'] = dict(items=r2, pass_=bool(all(v['pass_'] for v in r2.values())))
    g['G5'] = dict(seam_p95=s['seam_p95'], seam_p95_ARE=sA['seam_p95'], seam_p95_real=float(np.percentile(R.seams, 95)), pass_=bool(s['seam_p95'] is not None and s['seam_p95'] <= 2.16))
    g['G7'] = dict(vad_80ms=S(s['EG'][:, 0, 1]), vad_80ms_ARE=S(sA['EG'][:, 0, 1]), minus_ARE=S(s['EG'][:, 0, 1] - sA['EG'][:, 0, 1]),
                   pass_=bool(s['EG'][0, 0, 1] >= sA['EG'][0, 0, 1] - 0.02))
    g['coverage'] = dict(cover_min=s['cover_min'], fallbacks=s['fallbacks'], queries=s['queries'], pass_=bool(s['cover_min'] == 1.0 and s['fallbacks'] == 0))
    g['all_pass'] = bool(g['G2']['pass_'] and g['G5']['pass_'] and g['G7']['pass_'] and g['coverage']['pass_'])
    return g


def score_split(split, stems, ref, tag):
    t0 = time.time(); R = Real(split); out = dict(split=split, tag=tag, ref=ref, script_md5=C.fmd5(__file__), common_md5=C.fmd5(C.__file__),
                                                   n_rows=R.NR, n_videos=R.NV, real_G2=R.G2, real_timing_vad_80ms=S(R.EXR[:, 0, 1]), configs={})
    rows = {}; boots = {}; SC = {}
    stems = list(dict.fromkeys(list(stems) + [ref]))
    for st in stems:
        g = Gen(R, split, st)
        for wi, w in enumerate(g.ws):
            key = f'{st}|w{w:g}'; SC[key] = score_one(R, g, wi); rows[f'ES|{key}'] = SC[key]['es_rows']; boots[f'ES|{key}'] = SC[key]['ESb']
        C.log('scored', st, '%.0fs' % (time.time() - t0))
    refkey = f'{ref}|w0'; sA = SC[refkey]; refmis = refkey.replace('_true_', '_mis_')
    for key, s in SC.items():
        c = dict(ES=S(s['ESb']), mon=s['mon'], seg_peak_p90=s['seg_peak_p90'], speech_lock_vad_80ms=S(s['EG'][:, 0, 1]), speech_lock_vadrun_80ms=S(s['EG'][:, 1, 1]),
                 axis_share=s['axis_share'], guards=guards(R, s, sA))
        if '_true_' in key and key.replace('_true_', '_mis_') in SC:
            mk = key.replace('_true_', '_mis_'); d = SC[mk]['es_rows'] - s['es_rows']; rows[f'dES|{key}'] = d; boots[f'dES|{key}'] = R.BT.row_mean(d)
            c['ES_mis'] = S(SC[mk]['ESb']); c['dES_audio'] = S(boots[f'dES|{key}'])
            if refmis in SC and key != refkey:
                dA = SC[refmis]['es_rows'] - sA['es_rows']
                c['H1_dES_minus_ARE'] = S(R.BT.row_mean(d - dA)); c['H1_pass'] = bool(c['H1_dES_minus_ARE']['ci'][0] > 0)
        if key != refkey and '_true_' in key:
            h2 = R.BT.row_mean(s['es_rows'] - sA['es_rows']); c['H2_ES_minus_ARE'] = S(h2); c['H2_pass'] = bool(c['H2_ES_minus_ARE']['ci'][1] < 0.010)
            dl = s['EG'][:, 0, 1] - sA['EG'][:, 0, 1]; c['sec_b_lock_minus_ARE'] = dict(S(dl), p_one_sided=RU.Boot.p_one_sided(dl, +1))
        out['configs'][key] = c
    if refmis in SC: out['ARE_dES_audio'] = out['configs'][refkey].get('dES_audio')
    if split == 8:                                                                       # criterion: A-re sanity vs archived A (R1, 1.2321), |diff| < 0.03
        es_are = out['configs'][refkey]['ES']['est']; out['ARE_sanity_vs_archived_A'] = dict(ES_ARE=es_are, ES_archived_A=1.2321028298325134,
                                                                                              abs_diff=abs(es_are - 1.2321028298325134), pass_=bool(abs(es_are - 1.2321028298325134) < 0.03))
    out['secs'] = time.time() - t0
    d = C.SCO / f's{split}'; d.mkdir(parents=True, exist_ok=True)
    C.dump(out, d / f'score_{tag}.json'); np.savez_compressed(d / f'rows_{tag}.npz', vid=R.vid, W1=R.W1, **rows, **{f'boot|{k}': v for k, v in boots.items()})
    C.log('wrote', d / f'score_{tag}.json', '%.0fs' % out['secs'])
    return out


def gate_sc():
    t0 = time.time(); res = dict(gate='G-SC', script_md5=C.fmd5(__file__), common_md5=C.fmd5(C.__file__))
    R8 = Real(8); R7 = Real(7)
    r8 = np.load(C.R1 / 'build/s0/real_val8.npz'); r7 = np.load(C.R1 / 'build/s0/real_s7.npz')
    res['realX8_equal_R1'] = bool(np.array_equal(R8.XR, r8['X'].astype(np.float64))); res['realX7_equal_R1'] = bool(np.array_equal(R7.XR, r7['X'].astype(np.float64)))
    res['real_lab8_equal'] = bool(np.array_equal(np.array([r['label'] if r['label'] else '' for rows in R8.ROWS for r in rows]), r8['lab']))
    rj = json.load(open(C.R2 / 'score/real_ref.json')); rr = np.load(C.R2 / 'score/real_ref.npz')
    res['SDz8_equal_R2'] = float(np.abs(R8.SDz - rr['real_feature_sd']).max())
    res['real_G2_8_vs_R2'] = {k: abs(R8.G2[k] - rj['real_G2'][k]) for k in MKEYS}
    res['seg_peak_p90_8_vs_R2'] = abs(R8.G2['seg_peak_p90'] - rj['real_unit_peak_speed_p90']['V5_segments'])
    # R2 archived A.npz (R1 checkpoints replay) through this scorer
    z = np.load(C.R2 / 'score/gen/A.npz'); pass
    es = R8.es_rows(z['X64']); ref_rows = np.load(C.R2 / 'score/arrays_rows.npz')['ES_A']; sr = json.load(open(C.R2 / 'score/score_results.json'))
    res['ES_A_rows_maxabs_vs_R2'] = float(np.abs(es - ref_rows).max()); res['ES_A'] = float(R8.BT.row_mean(es)[0]); res['ES_A_R2'] = sr['P1']['ES_fair']['A']['est']
    EG = timing(R8, z['apex'], z['apex_n']); res['G7_A'] = float(EG[0, 0, 1]); res['G7_A_R2'] = sr['timing']['A']['vad_80ms']['est']
    mon = monitors(R8, json.loads(str(z['mon'])), z['apex_n']); r1 = json.load(open(C.R1 / 'score/score_results.json'))['guards']['AYD']['G2']['A']
    res['A_monitors_rel_vs_R1'] = {k: abs(mon[k] / r1[k] - 1) for k in MKEYS}
    res['real_timing_vad80_8'] = float(R8.EXR[0, 0, 1]); res['real_timing_vad80_8_R2'] = sr['timing']['real']['vad_80ms']['est']
    res['pass_'] = bool(res['realX8_equal_R1'] and res['realX7_equal_R1'] and res['real_lab8_equal'] and res['SDz8_equal_R2'] <= 1e-12
                        and max(res['real_G2_8_vs_R2'].values()) <= 1e-9 and res['seg_peak_p90_8_vs_R2'] <= 1e-9 and res['ES_A_rows_maxabs_vs_R2'] <= 1e-9
                        and abs(res['ES_A'] - res['ES_A_R2']) <= 1e-9 and abs(res['G7_A'] - res['G7_A_R2']) <= 1e-9 and max(res['A_monitors_rel_vs_R1'].values()) <= 1e-6
                        and abs(res['real_timing_vad80_8'] - res['real_timing_vad80_8_R2']) <= 1e-9)
    res['split7_reference'] = dict(n_rows=R7.NR, n_videos=R7.NV, real_G2=R7.G2, real_timing_vad_80ms=float(R7.EXR[0, 0, 1]), seam_p95_real=float(np.percentile(R7.seams, 95)))
    res['secs'] = time.time() - t0
    C.dump(res, C.GATES / 'G-SC.json'); C.log('G-SC', 'PASS' if res['pass_'] else 'FAIL', json.dumps(res, default=float)[:2500])
    return res


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--split', type=int, choices=[7, 8]); ap.add_argument('--stems', nargs='*', default=[])
    ap.add_argument('--ref', default=None); ap.add_argument('--tag', default='main'); ap.add_argument('--gate_sc', action='store_true')
    A = ap.parse_args()
    if A.gate_sc:
        r = gate_sc(); sys.exit(0 if r['pass_'] else 3)
    score_split(A.split, A.stems, A.ref, A.tag)
