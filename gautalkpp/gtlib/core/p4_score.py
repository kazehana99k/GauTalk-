#!/usr/bin/env python3
"""STEP P4-BUILD: split-7 scoring of phase-4 generations.
1. The unchanged p3_score.score (copy; 28-video clustered bootstrap B 2000 seed 0, per-word-row pairing): ES, ES_mis, dES_audio, ES_semswap, dES_sem, ES_semneu,
   guards_original (SG_PHASE2 thresholds: rot <= max(5%, A-re), kin [0.95, 1.05], seam p95 <= 2.16, 0 fallbacks / cover 1 / 0 illegal, G7) and
   guards_margin, semantic block (rho table, hard gate 1 / 2 / 3 with the confirmed map 1a33d5f7), ES / dES_audio minus the --base file (= SEM full decode).
   (p3_score's ES_cap field refers to phase 3 and is not used here.)
2. Phase-4 semantic block 'sem4' per (item, decode), for every confirmed class (its measure) - NEG (yd) is the primary:
   Delta_gen under true / mis / semneu / semswap (p3sem.delta), R_sem = Delta_gen(mis) / Delta_gen(true), neutralise share = 1 - Delta_gen(semneu) / Delta_gen(true),
   swap share = 1 - Delta_gen(semswap) / Delta_gen(true); ratios from per-video residual sums with numerator and denominator resampled together (p3sem.Boot ==
   the ES bootstrap); rho on the mis condition (descriptive).
3. 'vs_sem_full' (with --sem_full npz@dec, its mis file found by name): R_sem(item) - R_sem(SEM full) (paired bootstrap), ES(SEM full) (selection cap source).
4. 'stiff' (descriptive, when the generation json lists T1 unitstats): SI of the SQ (tr_from) and T1 translations vs REAL split 7 (stiff.evaluate, 28-unit
   bootstrap, B 2000, seed 0).
5. 'selection_fields': original guards all pass, ES, ES(SEM full) + 0.010, rho_NEG (point, rho CI, Delta_gen CI), gate 2, gate 3, R_sem (point, CI).  No selection here.
usage: p4_score.py --items <OUTARM>_k<k>_cfg<c>_g<g> ... --gen_dir DIR --confirmed sg/p3/sem/assoc/out/confirmed.json --sem_full <npz>@<dec> --tag NAME
       -> $P3_OUT/score/s7/score4_<tag>.json (+ the p3_score files score_<tag>.json / rows_<tag>.npz)"""
import sys, json, re, argparse, time
from pathlib import Path
import numpy as np
pass
from gtlib.core import p3_common as P3                                                                     # noqa: E402
C = P3.C; OC = C.OC
from gtlib.core import p3_score as PSC                                                                     # noqa: E402  (unchanged copy)
from gtlib.core import p2b_score as SC                                                                     # noqa: E402
from gtlib.core import p4_common as P4C                                                                    # noqa: E402
from gtlib.core import p3d_fix as FX                                                                       # noqa: E402
ST = FX.ST
CONDS = ('true', 'mis', 'semneu', 'semswap')


def strip(d):
    return {k: v for k, v in d.items() if k != 'bs'}


def res_sums(PS, x, ev, ctrl, strata, vid, boot):
    r, idx = PS.residuals(x, ev, ctrl, strata); S, n = PS._vsum(r, idx, vid, boot); return S, n, idx


def ratio(PS, boot, Sn, Sd):
    num = boot.W1 @ Sn; den = boot.W1 @ Sd
    bs = np.where(np.abs(den) > 1e-12, num / np.where(np.abs(den) > 1e-12, den, 1), np.nan); return PS.summ(bs), bs


def sem4_block(PS, rows, boot, X, confirmed):
    """X {cond: [M, R, 8]}; per class: Delta per condition, R_sem, shares (point = full sample, CI = paired bootstrap)"""
    out = {}
    for c, (m, sgn) in confirmed.items():
        e, k = rows.masks(c); mi = PS.MI[m]; S = {}; r = dict(measure=m, sign=sgn, delta={})
        for cd, x in X.items():
            S[cd], n, idx = res_sums(PS, x[..., mi], e, k, rows.strata, rows.vid, boot)
            d = PS.delta(x[..., mi], e, k, rows.strata, rows.vid, boot); r['delta'][cd] = strip(d)
        if 'mis' in S: r['R_sem'], bsR = ratio(PS, boot, S['mis'], S['true']); r['_bsR'] = bsR
        if 'semneu' in S: r['neutralise_share'], _ = ratio(PS, boot, S['true'] - S['semneu'], S['true'])
        if 'semswap' in S: r['swap_share'], _ = ratio(PS, boot, S['true'] - S['semswap'], S['true'])
        out[c] = r
    return out


def stiff_block(js_true, gen_dir, dec_lab):
    t1 = (js_true.get('t1') or {}).get(dec_lab)
    if not t1: return None
    z = np.load(Path(gen_dir) / t1['unitstats']); pass
    out = dict(inv=t1['inv'], file=t1['unitstats'])
    for tag in ('SQ', 'T1'):
        A = {k[len(tag) + 1:]: z[k] for k in z.files if k.startswith(tag + '_') and k != f'{tag}_units'}
        t, _ = ST.evaluate(A); out[tag] = dict(SI=ST.summ(t['SI']), SI_alt=ST.summ(t['SI_alt']))
    return out


def main(A):
    t0 = time.time(); pass
    out = PSC.score(A.split, A.items, Path(A.gen_dir), A.sem_full, A.confirmed, 'real', A.tag, False)
    R = SC.Real(int(A.split)); PS = P3.PS(); D = C.data()
    rows = PS.SemRows(D, R.ids); boot = PS.Boot(rows.vid); assert np.array_equal(boot.W1, R.BT.W1)
    confirmed = {k: tuple(v) for k, v in out['confirmed_used'].items()}
    ref = None
    if A.sem_full:
        bp, bl = PSC.parse_ref(A.sem_full); X = {}
        for cd in ('true', 'mis'):
            f = Path(str(bp).replace('_true_', f'_{cd}_'))
            if f.exists(): g = PSC.GenFile(R, f); X[cd] = g.X8(g.wi(bl))
        ref = dict(file=str(bp), dec=bl, sem4=sem4_block(PS, rows, boot, X, {'NEG': confirmed['NEG']}), ES=out.get('base_ES'), dES_audio=out.get('base_dES_audio'))
    out4 = dict(step='P4-BUILD p4_score', tag=A.tag, criterion_md5=P4C.CRIT_MD5, plan_md5=P4C.PLAN_MD5, p3_score_file=f'score_{A.tag}.json', items=A.items,
                sem_full=A.sem_full, sem_full_ES=(ref or {}).get('ES'), confirmed_used=out['confirmed_used'], configs={})
    if ref is not None:
        rr = ref['sem4']['NEG']; out4['sem_full_sem4_NEG'] = {k: v for k, v in rr.items() if not k.startswith('_')}
    for key, c in out['configs'].items():
        it, lab = key.split('|'); files = {cd: Path(A.gen_dir) / f for cd, f in c['files'].items()}
        G = {cd: PSC.GenFile(R, f) for cd, f in files.items()}; X = {cd: g.X8(g.wi(lab)) for cd, g in G.items() if g.X8x is not None}
        c4 = dict(item=it, dec=lab, files=c['files'])
        if X and 'semneu' in X:
            s4 = sem4_block(PS, rows, boot, X, confirmed); c4['sem4'] = {k: {kk: vv for kk, vv in v.items() if not kk.startswith('_')} for k, v in s4.items()}
            if 'mis' in X: c4['rho_mis'] = PS.rho_table(rows, PS.stats_sem([np.asarray(D.F['pose'][D.spans[j]['fs']:D.spans[j]['fs'] + D.spans[j]['n'], :3], np.float32) for j in R.ids], R.ROWS, R.h), X['mis'],
                                                        classes=confirmed, boot=boot) if A.rho_mis else None
            if ref is not None and '_bsR' in s4['NEG'] and '_bsR' in ref['sem4']['NEG']:
                d = s4['NEG']['_bsR'] - ref['sem4']['NEG']['_bsR']; c4['R_sem_minus_sem_full'] = PS.summ(d)
        else:
            c4['sem4'] = dict(applicable=False, reason='no semantic channel or no semneu generation')
        js_true = json.load(open(files['true'].with_suffix('.json')))
        c4['stiff'] = stiff_block(js_true, A.gen_dir, lab)
        sem = c.get('semantic', {}); gate = sem.get('gate', {}) if isinstance(sem, dict) else {}
        neg = (c4.get('sem4') or {}).get('NEG', {}) if isinstance(c4.get('sem4'), dict) else {}
        c4['selection_fields'] = dict(guards_original_all_pass=bool(c['guards_original']['all_pass']), n_tokens_illegal=c['guards_margin']['n_tokens_illegal'],
                                      guards_original=c['guards_original'], ES=c['ES'], ES_cap=(None if out4['sem_full_ES'] is None else out4['sem_full_ES']['est'] + 0.010),
                                      ES_minus_sem_full=c.get('ES_minus_base'), rho_NEG=gate.get('rho_NEG'), dgen_NEG=gate.get('dgen_NEG'), gate1=gate.get('gate1_neg'),
                                      gate2_direction=gate.get('gate2_direction'), gate3_neutralise=gate.get('gate3_neutralise'), neutralise_drop_NEG=gate.get('neutralise_drop_NEG'),
                                      R_sem=neg.get('R_sem'), neutralise_share=neg.get('neutralise_share'), dES_audio=c.get('dES_audio'), seam_p95=c['guards_margin']['seam_p95'])
        out4['configs'][key] = c4; C.log('sem4', key, json.dumps({k: (v['est'] if isinstance(v, dict) and 'est' in v else v) for k, v in neg.items() if k in ('R_sem', 'neutralise_share', 'swap_share')}))
    out4['secs'] = time.time() - t0; d = C.SCO / f's{A.split}'; d.mkdir(parents=True, exist_ok=True)
    C.dump(out4, d / f'score4_{A.tag}.json'); C.log('wrote', d / f'score4_{A.tag}.json', '%.0fs' % out4['secs'])
    return out, out4


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--split', type=int, default=P3.SEL); ap.add_argument('--items', nargs='+', required=True)
    ap.add_argument('--gen_dir', required=True); ap.add_argument('--confirmed', required=True); ap.add_argument('--sem_full', default=None)
    ap.add_argument('--tag', default='p4'); ap.add_argument('--rho_mis', action='store_true')
    main(ap.parse_args())
