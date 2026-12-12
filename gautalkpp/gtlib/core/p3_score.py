#!/usr/bin/env python3
"""STEP P3-BASE (5): scoring wrapper for phase-3 generations on the selection split.
Reuses p2b_score (copy): Real (split reference, fair-ES standardisation, 28-video clustered bootstrap B 2000 seed 0, timing pieces, real G2 refs),
score_one (per decode variant: fair ES rows, timing excess, monitors, seams, segment peak speed, coverage), guards (SG_PHASE2 original thresholds).
Per item (= one generation family <ARM>_<cond>_cfg<c>_g<g>, conditions true [required] / mis / semswap / semneu) and decode variant (own<w_e> | es<w>):
  ES, ES_mis, dES_audio = ES(mis) - ES(true), ES_semswap, dES_sem = ES(semswap) - ES(true), contrasts vs A-re (H1-type dES - dES_ARE, H2-type ES - ES_ARE)
  and vs an optional baseline (--base <true npz>@<dec>), all as per-word-row paired differences with the same bootstrap weights;
  guards with the PHASE2C-erratum margins (SG_PHASE3 qualification): kin_p90 / real in [0.96, 1.04], rot_std distance <= max(0.045, A-re distance)
  per axis, seam p95 <= 2.10, 0 fallbacks + cover 1 + 0 illegal-cell tokens, G7 vad_80ms >= A-re - 0.02; ES cap ES <= 1.1882 + 0.005;
  A-re reference = sg/p2b/run/gen/s7/ARE_dir7_{true,mis}_cfg1 (w 0) read only.
Semantic block (p3sem; only when the item has the semantic channel and a semneu generation): per confirmed class (measure, sign) Delta_gen, rho_c,
  Delta_gen(true) - Delta_gen(neutralised), and the semantic hard gate (p3sem.semantic_gate).  --confirmed <json {class: [measure, sign]} or the
  SEM-ASSOC confirmed.json (its PRIMARY map; entries flagged exploratory only with --include_exploratory)> from the association study; without it {'NEG': ['yd', 1]} is used and flagged provisional.  --sem_ref real | proxy:<npz>@<dec> (proxy = a generated
  stream used in place of real motion, for mechanics tests only; BASE never computes a real-data semantic statistic).
usage: p3_score.py --items <ARM>_cfg<c>_g<g> ... [--gen_dir DIR] [--base path@dec] [--confirmed json] [--sem_ref real|proxy:path@dec] [--tag NAME]
       -> $P3_OUT/score/s<split>/score_<tag>.json + rows_<tag>.npz"""
import sys, json, time, argparse, re
from pathlib import Path
import numpy as np
pass
from gtlib.core import p3_common as P3                                                                     # noqa: E402
C = P3.C; OC = C.OC; RU = C.RU
from gtlib.core import p2b_score as SC                                                                     # noqa: E402  (copy)
S = RU.Boot.summ
CONDS = ('true', 'mis', 'semswap', 'semneu')
MARGIN = dict(kin=(0.96, 1.04), rot_floor=0.045, seam=2.10)


class GenFile:
    """== p2b_score.Gen for an explicit npz path (P2B / P2C / P3 formats); decode labels own<w>|es<w> (P2B / P2C files: w<w>)"""
    def __init__(self, R, path):
        f = Path(path); js = json.load(open(f.with_suffix('.json'))); pass
        z = np.load(f); self.path = f; self.info = js; self.ws = [float(w) for w in z['ws']]; nw = len(self.ws)
        assert np.array_equal(z['ids'], R.ids) and z['X64'].shape[2] == R.NR
        kinds = [str(k) for k in z['dec_kind']] if 'dec_kind' in z.files else ['w'] * nw
        self.labels = [f'{k}{w:g}' for k, w in zip(kinds, self.ws)]
        self.X64 = z['X64']; self.X8x = z['X8x'] if 'X8x' in z.files else None; mon = json.loads(str(z['mon']))
        sn = z['seam_n']; an = z['apex_n']; pn = z['pk_n']
        ao = np.r_[0, np.cumsum(an.reshape(nw, -1).sum(1))]; po = np.r_[0, np.cumsum(pn.reshape(nw, -1).sum(1))]; so_w = np.r_[0, np.cumsum(sn.reshape(nw, -1).sum(1))]
        self.per_w = [dict(w=self.ws[wi], X64=self.X64[wi], mon=mon[wi], seams=z['seams'][so_w[wi]:so_w[wi + 1]], apex=z['apex'][ao[wi]:ao[wi + 1]], apex_n=an[wi],
                           pk=z['pk'][po[wi]:po[wi + 1]], Eax=z['Eax'][wi]) for wi in range(nw)]
        self.cover = js['cover']; self.fallbacks = js['fallbacks']; self.queries = js['queries']; self.n_illegal = int(js.get('n_tokens_illegal_cell', 0))
        self.meta = {k: (z[k].item() if z[k].ndim == 0 else None) for k in ('alpha_d', 'fix_c', 'mask_on', 'cfg', 'gsem') if k in z.files}

    def wi(self, label):
        return self.labels.index(label)

    def X8(self, wi):
        assert self.X8x is not None, 'no semantic measures in this file'
        return np.concatenate([self.X64[wi], self.X8x[wi]], -1)


def margin_guards(R, s, sA, n_illegal):
    g = SC.guards(R, s, sA); it = {}
    for ax in ('pitch', 'yaw', 'roll'):
        v = g['G2']['items'][f'rot_std_{ax}']; lim = max(MARGIN['rot_floor'], v['dist_ARE']); it[ax] = dict(dist=v['dist'], limit=lim, pass_=bool(v['dist'] <= lim))
    kr = g['G2']['kin_p90_ratio']
    m = dict(rot=it, kin_p90_ratio=kr, kin_pass=bool(MARGIN['kin'][0] <= kr <= MARGIN['kin'][1]), seam_p95=s['seam_p95'],
             seam_pass=bool(s['seam_p95'] is not None and s['seam_p95'] <= MARGIN['seam']), fallbacks=s['fallbacks'], cover_min=s['cover_min'], n_tokens_illegal=n_illegal,
             coverage_pass=bool(s['fallbacks'] == 0 and s['cover_min'] == 1.0 and n_illegal == 0), G7_pass=g['G7']['pass_'])
    m['qualified'] = bool(all(v['pass_'] for v in it.values()) and m['kin_pass'] and m['seam_pass'] and m['coverage_pass'] and m['G7_pass'])
    return m, g


def parse_ref(spec):
    p, lab = spec.rsplit('@', 1); return Path(p), lab


def semantic_block(R, rows, Xg, Xn, Xr, confirmed, boot, provisional, ref_kind):
    PS = P3.PS(); out = dict(confirmed=confirmed, provisional_confirmed_map=provisional, reference=ref_kind)
    out['gate'] = PS.semantic_gate(rows, Xr, Xg, Xn, confirmed={k: tuple(v) for k, v in confirmed.items()}, boot=boot)
    out['rho_table'] = PS.rho_table(rows, Xr, Xg, classes={k: tuple(v) for k, v in confirmed.items()}, boot=boot)
    nd = {}
    for c, (m, sgn) in confirmed.items():
        e, k = rows.masks(c); dd = PS.delta_diff(np.asarray(Xg)[..., PS.MI[m]], np.asarray(Xn)[..., PS.MI[m]], e, k, rows.strata, rows.vid, boot)
        dn = PS.delta(np.asarray(Xn)[..., PS.MI[m]], e, k, rows.strata, rows.vid, boot)
        nd[c] = dict(measure=m, true_minus_neutral={k_: v for k_, v in dd.items() if k_ != 'bs'}, dgen_neutral={k_: v for k_, v in dn.items() if k_ != 'bs'})
    out['neutralise_change'] = nd
    return out


def score(split, items, gen_dir, base, confirmed_path, sem_ref, tag, include_exploratory=False):
    t0 = time.time(); split = int(split); R = SC.Real(split); PS = P3.PS(); D = C.data()
    out = dict(split=split, tag=tag, items=items, gen_dir=str(gen_dir), base=base, sem_ref=sem_ref, confirmed_file=confirmed_path, n_rows=R.NR, n_videos=R.NV,
               real_G2=R.G2, margins=MARGIN, ES_cap=P3.ES_GSTAR_E_S7 + 0.005, p3sem_md5=P3.ps_md5(), criteria=C.CRIT, configs={})
    rows_out = {}
    gA = GenFile(R, P3.ARE_S7 / 'ARE_dir7_true_cfg1.npz'); gAm = GenFile(R, P3.ARE_S7 / 'ARE_dir7_mis_cfg1.npz')
    sA = SC.score_one(R, gA, gA.wi('w0')); sAm = SC.score_one(R, gAm, gAm.wi('w0')); dA = sAm['es_rows'] - sA['es_rows']
    out['ARE'] = dict(ES=S(sA['ESb']), dES_audio=S(R.BT.row_mean(dA)), mon=sA['mon'], seam_p95=sA['seam_p95'], file_md5=gA.info['out_md5'])
    bse = None
    if base:
        bp, bl = parse_ref(base); gb = GenFile(R, bp); sb = SC.score_one(R, gb, gb.wi(bl)); bm_ = Path(str(bp).replace('_true_', '_mis_'))
        db = (SC.score_one(R, GenFile(R, bm_), GenFile(R, bm_).wi(bl))['es_rows'] - sb['es_rows']) if bm_.exists() else None
        bse = dict(es_rows=sb['es_rows'], des_rows=db); out['base_ES'] = S(sb['ESb']); out['base_dES_audio'] = S(R.BT.row_mean(db)) if db is not None else None
    # semantic reference
    confirmed = {'NEG': ['yd', 1]}; provisional = True
    if confirmed_path:                                                                    # {class: [measure, sign]} or the SEM-ASSOC confirmed.json (PRIMARY map)
        cj = json.load(open(confirmed_path)); provisional = False; out['confirmed_md5'] = C.fmd5(confirmed_path)
        if 'PRIMARY' in cj: confirmed = {k: [v['measure'], int(v['sign'])] for k, v in cj['PRIMARY'].items() if include_exploratory or not v.get('exploratory', False)}
        else: confirmed = {k: [v[0], int(v[1])] for k, v in cj.items()}
        out['confirmed_used'] = confirmed; out['include_exploratory'] = include_exploratory
    srows = None; Xr = None; ref_kind = None
    if sem_ref:
        srows = PS.SemRows(D, R.ids); assert srows.R == R.NR and np.array_equal(srows.vid, R.vid); boot = PS.Boot(srows.vid)
        assert np.array_equal(boot.W1, R.BT.W1), 'semantic bootstrap weights differ from the ES bootstrap'
        if sem_ref == 'real':
            rr = [np.asarray(D.F['pose'][D.spans[j]['fs']:D.spans[j]['fs'] + D.spans[j]['n'], :3], np.float32) for j in R.ids]
            Xr = PS.stats_sem(rr, R.ROWS, R.h); assert np.array_equal(Xr[:, :4], R.XR); ref_kind = 'real'
        else:
            assert sem_ref.startswith('proxy:'); pp, pl = parse_ref(sem_ref[6:]); gp = GenFile(R, pp); Xr = gp.X8(gp.wi(pl)).mean(0); ref_kind = f'proxy {pp.name}@{pl} (draw mean; NOT real motion)'
    for it in items:
        m = re.fullmatch(r'(.+)_cfg([0-9.]+)_g([0-9.]+)', it); assert m, it
        arm, cfg, g = m.group(1), m.group(2), m.group(3)
        files = {cd: Path(gen_dir) / f'{arm}_{cd}_cfg{cfg}_g{g}.npz' for cd in CONDS}; files = {k: v for k, v in files.items() if v.exists()}
        assert 'true' in files, f'no true-condition generation for {it}'
        G = {cd: GenFile(R, f) for cd, f in files.items()}; gt = G['true']
        for lab in gt.labels:
            key = f'{it}|{lab}'; wi = gt.wi(lab); s = SC.score_one(R, gt, wi); c = dict(arm=arm, cfg=float(cfg), gsem=float(g), dec=lab, files={k: v.name for k, v in files.items()},
                                                                                      file_md5={k: v.info['out_md5'] for k, v in G.items()}, meta=gt.meta)
            c['ES'] = S(s['ESb']); c['mon'] = s['mon']; c['seg_peak_p90'] = s['seg_peak_p90']; c['speech_lock_vad_80ms'] = S(s['EG'][:, 0, 1])
            c['axis_share'] = s['axis_share']; rows_out[f'ES|{key}'] = s['es_rows']
            mg, go = margin_guards(R, s, sA, gt.n_illegal); c['guards_margin'] = mg; c['guards_original'] = go
            c['ES_cap_ok'] = bool(c['ES']['est'] <= P3.ES_GSTAR_E_S7 + 0.005)
            c['H2type_ES_minus_ARE'] = S(R.BT.row_mean(s['es_rows'] - sA['es_rows']))
            if 'mis' in G:
                sm = SC.score_one(R, G['mis'], G['mis'].wi(lab)); d = sm['es_rows'] - s['es_rows']; rows_out[f'dES|{key}'] = d
                c['ES_mis'] = S(sm['ESb']); c['dES_audio'] = S(R.BT.row_mean(d)); c['H1type_dES_minus_ARE'] = S(R.BT.row_mean(d - dA))
                if bse is not None and bse['des_rows'] is not None: c['dES_audio_minus_base'] = S(R.BT.row_mean(d - bse['des_rows']))
            if bse is not None: c['ES_minus_base'] = S(R.BT.row_mean(s['es_rows'] - bse['es_rows']))
            if 'semswap' in G:
                ss = SC.score_one(R, G['semswap'], G['semswap'].wi(lab)); d2 = ss['es_rows'] - s['es_rows']; rows_out[f'dESsem|{key}'] = d2
                c['ES_semswap'] = S(ss['ESb']); c['dES_sem'] = S(R.BT.row_mean(d2))
            if 'semneu' in G: c['ES_semneu'] = S(SC.score_one(R, G['semneu'], G['semneu'].wi(lab))['ESb'])
            if srows is not None:
                if 'semneu' in G and gt.X8x is not None:
                    c['semantic'] = semantic_block(R, srows, gt.X8(wi), G['semneu'].X8(G['semneu'].wi(lab)), Xr, confirmed, boot, provisional, ref_kind)
                else:
                    c['semantic'] = dict(applicable=False, reason='no semantic channel / no semneu generation (neutralising cannot change the inputs)')
            out['configs'][key] = c; C.log('scored', key, round(c['ES']['est'], 4), c.get('dES_audio', {}).get('est'), 'qualified', mg['qualified'], '%.0fs' % (time.time() - t0))
    out['secs'] = time.time() - t0; d = C.SCO / f's{split}'; d.mkdir(parents=True, exist_ok=True)
    C.dump(out, d / f'score_{tag}.json'); np.savez_compressed(d / f'rows_{tag}.npz', vid=R.vid, W1=R.BT.W1, **rows_out)
    C.log('wrote', d / f'score_{tag}.json', '%.0fs' % out['secs'])
    return out


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--split', type=int, default=P3.SEL); ap.add_argument('--items', nargs='+', required=True)
    ap.add_argument('--gen_dir', default=None); ap.add_argument('--base', default=None); ap.add_argument('--confirmed', default=None)
    ap.add_argument('--sem_ref', default=None); ap.add_argument('--tag', default='main'); ap.add_argument('--include_exploratory', action='store_true')
    A = ap.parse_args()
    score(A.split, A.items, Path(A.gen_dir) if A.gen_dir else C.GEN / f's{A.split}', A.base, A.confirmed, A.sem_ref, A.tag, A.include_exploratory)
