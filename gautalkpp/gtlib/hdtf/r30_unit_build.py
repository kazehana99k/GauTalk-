#!/usr/bin/env python3
"""r30 per-unit QC + S1 / takes / S2 (CPU, project environment, python -I; any job wrapper).
For each unit with EMICA npz, OpenFace csv, final wav, snapped ASR and HuBERT:
  F4  EMICA n_frames_video == n_frames_seen == n_v                                   (else X2)
  X3  EMICA failure fraction > 0.30 ; flag track_fail_hi > 0.05
  V2  EMICA vs OpenFace angular-speed peak |lag| > 2 -> X4 ; flag v2_weak r < 0.15
  AV  A1 (EMICA jaw col 3) and A3 (AU25+26) on the FINAL wav: PASS / FAIL (X5) / UNVERIFIED (X6); flag av_disagree
  S1  m13_build.spans_from_raw spans (unchanged) with scdet cut ranges [round(25c)-6, round(25c)+6] removed, then the s1_data.spans_raw
      statements (>= 500 frames, canon_span, audio_inputs) ; takes = allp_build.build_takes statements (>= 250, M2 deltaseg tokeniser) on
      the same span list ; S2 = s2_data.face_for unchanged.   No S1 span -> X7.
Output D/units/<u>.pkl {s1, takes, s2, meta}, D/qc/<u>.json, markers <u>.build[.fail].   Usage: r30_unit_build.py --batch A
Addendum A1 (R30_DATA_ADDENDUM_A1.md, frozen before any batch-B number):
  sec. 4  unit AV decision = r30_rules.unit_av_a1 (X5 precedence with margin 0.05); the plan sec. 7 decision is recorded next to it (av_unit_plan);
  sec. 5  B-roll guard (r30_rules.broll_guard on the npz shape_win windows) cuts off-identity runs / face-change boundaries out of the spans
          (after the scdet cuts, before S1 / takes); span AV (r30_rules.span_av) drops spans that fail on their own frames (code XS) in units
          with >= 2 S1 spans or any guard cut.
Hardening 2026-10-18 (QC_robustness S3/S4): qc json and unit pkl written tmp+rename before the marker.
Addendum A2 (R30_DATA_ADDENDUM_A2.md) + fix round 2 (ops note R30_OPS_2):
  sec. 1  unit AV decision = r30_rules.unit_av_a2 (one margin logic; A1 and plan decisions recorded next to it: av_unit_a1, av_unit_plan);
  sec. 2  speech-band A1 / A3 on the final wav recorded as a REPORT-ONLY QC measure (qc 'speechband'; never used in a decision);
  sec. 4  B-roll guard cuts at detected change points (per-frame shapes, snapped to scdet cuts / S1 jump breaks); spans dropped by span AV
          carry code XS (qc S1.dropped_spans, build marker span_codes); a unit whose S1 spans are ALL dropped by span AV is excluded as XS
          (X7 stays 'no S1 span at all');
  N6      every unit runs under R.unit_step (attempt counter before the work, 2 attempts, then XE for that unit only; 3 consecutive failing
          units -> exit 4 without touching further units; a QC exclusion is a finished attempt)."""
import os, sys, json, time, pickle, argparse
pass
import numpy as np
from gtlib.hdtf import r30_common as R
pass
from gtlib.hdtf import r30_av as AV
from gtlib.hdtf import r30_rules as RU
pass; pass
CUT_PAD = 6; MIN_TAKE = 250


def split_at_cuts(sp, cuts_s, n):
    rng = [(int(round(25 * c)) - CUT_PAD, int(round(25 * c)) + CUT_PAD) for c in cuts_s]
    out = []; extra = 0
    for a, b in sp:
        pieces = [(a, b)]
        for c0, c1 in rng:
            if c0 > a + 3 and c1 < b - 3: extra += 1
            nxt = []
            for x, y in pieces:
                if c1 < x or c0 >= y: nxt.append((x, y)); continue
                if c0 > x: nxt.append((x, c0))
                if c1 + 1 < y: nxt.append((c1 + 1, y))
            pieces = nxt
        out += [(x, y) for x, y in pieces if y - x >= MIN_TAKE]
    return out, extra


def build(u, B, S1D, SD2, vq, edges):
    t0 = time.time(); q = dict(unit=u, video=R.video_of(u), plan_md5=R.PLAN_MD5)
    for st in ('dl', 'av25', 'scdet', 'of', 'a3', 'wav', 'emica', 'asr', 'snap', 'hub', 'events', 'qwen', 'text', 'llm'):
        q[st] = R.done(u, st)
    q['avv'] = R.done(R.video_of(u), 'avv')
    nv = q['av25']['n_v']; npz = R.D / 'npz' / f'{u}.npz'; d = np.load(npz, allow_pickle=True)
    nfv, nfs = int(d['n_frames_video']), int(d['n_frames_seen']); nfail = int(len(d['fail_ids']))
    q['F4'] = dict(n_frames_video=nfv, n_frames_seen=nfs, n_v=nv, ok=bool(nfv == nfs == nv))
    q['track_fail_frac'] = round(nfail / max(nv, 1), 4)
    hub = np.load(R.D / 'hub_full' / f'{u}.npy', mmap_mode='r'); q['F6'] = dict(T_hub=int(len(hub)), ok=bool(len(hub) == nv))
    excl = []; flags = []
    if not q['F4']['ok'] or not q['F6']['ok']: excl.append('X2')
    if q['track_fail_frac'] > 0.30: excl.append('X3')
    elif q['track_fail_frac'] > 0.05: flags.append('track_fail_hi')
    eul, au, good, rows, ok08 = AV.load_of_au(R.D / 'of' / f'{u}.csv', nv)
    if ok08 < 0.90: flags.append('of_low')
    v2 = AV.v2_check(npz, eul, nv); q['V2'] = v2
    if v2['lag'] is None or abs(v2['lag']) > 2: excl.append('X4')
    elif v2['r'] < 0.15: flags.append('v2_weak')
    e = AV.envelope(R.D / 'wav' / f'{u}.wav'); jaw = AV.emica_jaw(npz, nv)
    a3 = AV.summarize(*AV.curves(au, e)); a1 = AV.summarize(*AV.curves(jaw, e)); q['A1_final'] = a1; q['A3_final'] = a3
    av, fl_av, why = RU.unit_av_a2(a1, a3); flags += fl_av; q['av_rule'] = 'addendum A2 sec. 1'; q['av_reason'] = why; q['av_unit_plan'] = RU.unit_av_plan(a1, a3)
    q['av_unit_a1'] = RU.unit_av_a1(a1, a3)[0]
    es = AV.envelope_speech(R.D / 'wav' / f'{u}.wav')                               # A2 sec. 2: report only
    q['speechband'] = dict(A1=AV.summarize(*AV.curves(jaw, es)), A3=AV.summarize(*AV.curves(au, es)), report_only=True)
    if av == 'UNVERIFIED': excl.append('X6')
    elif av == 'FAIL': excl.append('X5')
    if a1['lag'] is not None and a3['lag'] is not None and abs(a1['lag'] - a3['lag']) > 1: flags.append('av_disagree')
    q['av_unit'] = av
    if q['avv'] and q['avv'].get('weak'): flags.append('av_weak_video')
    if q['wav'] and q['wav'].get('mode') == 'per_unit':
        flags.append('av_per_unit')
        if q['wav'].get('weak'): flags.append('av_weak_unit')
    if q['wav'] and q['wav'].get('deferred'): flags.append('av_drop_deferred')                    # A2 sec. 1
    # ---- S1 / takes / S2
    R_, t_, hs, ok, sp = B.spans_from_raw(npz)
    cuts = json.load(open(R.D / 'scdet' / f'{u}.json'))['cuts_s']
    sp2, extra = split_at_cuts([(int(a), int(b)) for a, b in sp], cuts, nv)
    sp_scdet = list(sp2)
    brk = sorted({int(round(25 * c)) for c in cuts} | {int(x) for a_, b_ in sp for x in (a_, b_)})       # known discontinuities (A2 sec. 4)
    g = RU.broll_guard(d, brk); q['broll'] = {k: v for k, v in g.items() if k != 'cos'}; q['broll_cos'] = g.get('cos')
    if not g['available']: flags.append('broll_na')
    elif g['ranges']:
        sp2 = RU.remove_ranges(sp2, g['ranges'], MIN_TAKE); flags.append('broll_cut')
    if g.get('isolated_off'): flags.append('id_window_outlier')
    if (g.get('subwindow_report') or {}).get('runs'): flags.append('subwindow_offid_report')                 # A2 sec. 4: report only
    ev, vd, on = S1D.audio_inputs(R.D / 'wav' / f'{u}.wav', R.D / 'asr_snapped' / f'{u}.json')
    S = []
    for a, b in sp2:                                                               # s1_data.spans_raw statements
        b = min(b, len(ev))
        if b - a < S1D.MIN_SPAN: continue
        rot, tr = B.canon_span(R_[a:b], t_[a:b], hs)
        S.append(dict(unit=u, a=a, b=b, rot=rot.astype(np.float32), tr=tr.astype(np.float32), env=ev[a:b], vad=vd[a:b], onset=on[a:b]))
    Th = len(hub); takes = []
    for a, b in sp2:                                                               # allp_build.build_takes statements
        b = min(b, Th)
        if b - a < MIN_TAKE: continue
        rot, tr = B.canon_span(R_[a:b], t_[a:b], hs); tk = B.tokenise(rot, tr, vq, edges)
        tk.update(unit=u, ident=B.identity(u), off=a, Tunit=Th); takes.append(tk)
    q['span_av'] = None; dropped = []; n_s1_pre = len(S)
    if len(S) >= 2 or (g['available'] and g['ranges']):
        sa = RU.span_av(AV, au, jaw, e, [(s_['a'], s_['b']) for s_ in S]); q['span_av'] = sa
        drop = {(x['a'], x['b']) for x in sa if x['decision'] != 'PASS'}
        dropped = [dict(a=x['a'], b=x['b'], code='XS', decision=x['decision'], reason=x['reason']) for x in sa if x['decision'] != 'PASS']
        if drop:
            flags.append('span_av_drop'); S = [s_ for s_ in S if (s_['a'], s_['b']) not in drop]
    F = SD2.face_for(S, R.D / 'npz', R.D / 'of') if S else []
    q['scdet'] = dict(n_cuts=len(cuts), extra_cuts_inside_jump_spans=extra)
    q['S1'] = dict(raw_spans=[(int(a), int(b)) for a, b in sp], spans_after_scdet=[(int(a), int(b)) for a, b in sp_scdet],
                   broll_removed_frames=int(sum(b - a for a, b in sp_scdet) - sum(b - a for a, b in sp2)), spans_after_cuts=[(int(a), int(b)) for a, b in sp2], s1_spans=[(s['a'], s['b']) for s in S],
                   s1_frames=int(sum(s['b'] - s['a'] for s in S)), cover=round(sum(s['b'] - s['a'] for s in S) / max(nv, 1), 4),
                   takes=len(takes), take_lengths=[int(x['T']) for x in takes] if takes and 'T' in takes[0] else None,
                   s2_usable=int(sum(f is not None for f in F)), dropped_spans=dropped)
    if not S: excl.append('XS' if n_s1_pre > 0 and dropped else 'X7')
    q['exclude'] = sorted(set(excl)); q['flags'] = sorted(set(flags)); q['secs_build'] = round(time.time() - t0, 2)
    R.atomic_json(R.D / 'qc' / f'{u}.json', q)
    R.atomic_pickle(R.D / 'units' / f'{u}.pkl', dict(s1=S, takes=takes, s2=F, meta=dict(unit=u, exclude=q['exclude'], flags=q['flags'])))
    R.timing(u, 'unit_build', time.time() - t0, f's1={len(S)} excl={q["exclude"]}')
    sc = [dict(a=x['a'], b=x['b'], code='XS') for x in dropped]
    if q['exclude']: R.mark(u, 'build', dict(exclude=q['exclude'], flags=q['flags'], av=av, span_codes=sc), fail=True)
    else: R.mark(u, 'build', dict(flags=q['flags'], av=av, s1_frames=q['S1']['s1_frames'], cover=q['S1']['cover'], span_codes=sc))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--batch', required=True); a = ap.parse_args()
    from gtlib.metrics import m13_build as B; from gtlib.s3 import s1_data as S1D; from gtlib.s3 import s2_data as SD2
    B.DEV = 'cpu'; vq, _, V, NB, edges = B.C.load_ckpt('cpu')
    need = ('emica', 'of', 'wav', 'snap', 'hub', 'events', 'qwen', 'text', 'llm')
    for u in R.units_of(a.batch):
        if R.done(u, 'build') or R.failed(u, 'build'): continue
        if not all(R.done(u, s) for s in need): continue
        R.unit_step(u, 'build', lambda u=u: build(u, B, S1D, SD2, vq, edges), code='XE', accept_fail=True, fail_extra=dict(exclude=['XE']),
                    log=lambda *x: R.log_line('build', *x))                                    # N6
    print('UNIT_BUILD DONE maxrss MB', R.maxrss_mb(), flush=True)


if __name__ == '__main__':
    main()
