"""r30 data rules added by R30_DATA_ADDENDUM_A1 (numpy only; imported by r30_unit_build).
  sec. 4  X5 precedence (unit_av_a1): a clear A3 within tolerance is overruled by an out-of-tolerance A1 only when A1's excess over its own
          null p95 is at least MARGIN = 0.05 AND at least A3's excess; otherwise PASS with flag av_a1_overruled.  Everything else as plan sec. 7.
  sec. 5  B-roll guard (broll_guard): EMICA per-window shape (125-frame windows, npz key shape_win); a window with >= 100 tracked frames is
          off-identity when cos(window, unit reference) < COS_ID = 0.90 (reference = element-wise median of the unit's valid windows); runs of
          >= 2 consecutive off-identity windows are cut out; an on-screen face change (cos between consecutive valid windows < 0.90) cuts
          +-6 frames at the window boundary.  Units tracked without shape_win (batch A) -> guard not computable (flag broll_na).
  sec. 5  span AV (span_av): units with >= 2 S1 spans, or with any guard cut, must pass unit_av_a1 on every S1 span's own frames; a span that
          does not (FAIL or UNVERIFIED) is dropped (code XS).
Addendum A2 (R30_DATA_ADDENDUM_A2.md, frozen before any batch-B number):
  sec. 1  one margin logic for the pre-tracking decision and the unit / span check: a measure's lag is DECISIVE only when it is
          clear AND its excess over its own null p95 is >= MARGIN (0.05).  unit_av_a2: FAIL (X5) only when some decisive measure is out of
          tolerance (|k| > 3) and its excess is >= the excess of every clear in-tolerance measure; otherwise PASS when at least one measure
          is clear within tolerance (flag av_out_overruled when an out-of-tolerance clear measure was overruled); else UNVERIFIED (X6).
          Relative to A1 sec. 4 it can only turn a FAIL into PASS or UNVERIFIED (never a PASS into anything else).
  sec. 4  B-roll guard: cuts are placed at the DETECTED change point, not at the window boundary: per-frame EMICA shapecodes (npz keys
          shape_frame / shape_frame_ids, A2) inside the two windows around each flagged boundary -> split point maximising the
          between-segment separation (accepted when the two segment means have cosine < 0.90), snapped to a scdet cut or S1 jump break within
          12 frames; without per-frame shapes or without an accepted split the cut is conservative (the whole ambiguous window(s));
          change points are reported.  span_av uses unit_av_a2; dropped spans carry code XS.
          REPORT ONLY (no cut): runs of >= 50 frames whose 25-frame moving median of cos(frame shape, unit reference) is < 0.85 outside the
          cut ranges (sub-window B-roll that the window rule cannot see; key subwindow_report)."""
import numpy as np

MARGIN = 0.05
TOL = 3
COS_ID = 0.90
WIN_MIN_FRAC = 0.8
CUT_PAD = 6


def excess(x):
    return float(x['r']) - float(x['null_p95'])


def unit_av_a1(a1, a3, tol=TOL):
    """-> (decision in PASS / FAIL / UNVERIFIED, flags list, reason)"""
    c1, c3 = bool(a1.get('clear')), bool(a3.get('clear'))
    if c3:
        if abs(a3['lag']) > tol: return 'FAIL', [], 'A3 clear with |k| > 3'
        if c1 and abs(a1['lag']) > tol:
            e1, e3 = excess(a1), excess(a3)
            if e1 >= max(MARGIN, e3): return 'FAIL', [], f'A1 out of tolerance with excess {e1:.4f} >= max({MARGIN}, A3 excess {e3:.4f})'
            return 'PASS', ['av_a1_overruled'], f'A1 out of tolerance but marginal (excess {e1:.4f} < max({MARGIN}, A3 excess {e3:.4f}))'
        return 'PASS', [], 'A3 clear within tolerance' + ('' if not c1 else '; A1 clear within tolerance')
    if c1: return ('PASS' if abs(a1['lag']) <= tol else 'FAIL'), [], 'A3 not clear; A1 decides'
    return 'UNVERIFIED', [], 'neither measure clear'


def decisive(x):
    """A2 sec. 1: clear and excess over the null p95 >= MARGIN"""
    return bool(x.get('clear')) and x.get('r') is not None and x.get('null_p95') is not None and excess(x) >= MARGIN


def unit_av_a2(a1, a3, tol=TOL):
    """A2 sec. 1 (same margin logic as the prep decision) -> (PASS / FAIL / UNVERIFIED, flags, reason)"""
    ms = {'A3': a3, 'A1': a1}
    inn = {k: excess(x) for k, x in ms.items() if x.get('clear') and abs(x['lag']) <= tol}
    out = {k: excess(x) for k, x in ms.items() if x.get('clear') and abs(x['lag']) > tol}
    best_in = max(inn.values()) if inn else 0.0
    fail = {k: e for k, e in out.items() if decisive(ms[k]) and e >= best_in}
    if fail:
        k = max(fail, key=fail.get)
        return 'FAIL', [], f'{k} decisive out of tolerance (lag {ms[k]["lag"]}, excess {fail[k]:.4f} >= max(margin {MARGIN}, in-tolerance excess {best_in:.4f}))'
    if inn:
        fl = ['av_out_overruled'] if out else []
        return 'PASS', fl, ('clear within tolerance: ' + ', '.join(f'{k} lag {ms[k]["lag"]} excess {e:.4f}' for k, e in inn.items())
                            + ('' if not out else '; out-of-tolerance ' + ', '.join(f'{k} excess {e:.4f}' for k, e in out.items()) + ' not decisive or weaker'))
    return 'UNVERIFIED', [], 'no clear in-tolerance measure' + ('' if not out else ' (out-of-tolerance ' + ', '.join(out) + ' not decisive)')


def unit_av_plan(a1, a3, tol=TOL):
    """frozen plan sec. 7 rule (for the record next to the addendum rule)"""
    clear = [x for x in (a1, a3) if x.get('clear')]
    if not clear: return 'UNVERIFIED'
    return 'FAIL' if any(abs(x['lag']) > tol for x in clear) else 'PASS'


def _cos(A, b):
    return (A @ b) / (np.linalg.norm(A, axis=-1) * np.linalg.norm(b) + 1e-12)


SNAP = 12
MINSEG = 12
SUB_COS = 0.85        # report only
SUB_MIN = 50          # report only


def _changepoint(F, ids, s, e, breaks):
    """split point in frames [s, e) from per-frame unit-normalised shapes F (rows) at frame ids; -> (t, cos_between, method) or None"""
    m = (ids >= s) & (ids < e)
    if m.sum() < 2 * MINSEG: return None
    X = F[m]; fid = ids[m]; n = len(X)
    cs = np.cumsum(X, 0); tot = cs[-1]
    best, bi = -1.0, None
    for i in range(MINSEG, n - MINSEG + 1):
        mL = cs[i - 1] / i; mR = (tot - cs[i - 1]) / (n - i)
        sc = i * (n - i) / n * float(((mL - mR) ** 2).sum())
        if sc > best: best, bi = sc, i
    mL = cs[bi - 1] / bi; mR = (tot - cs[bi - 1]) / (n - bi)
    c = float(mL @ mR / (np.linalg.norm(mL) * np.linalg.norm(mR) + 1e-12))
    if c >= COS_ID: return None
    t = int(fid[bi]); near = [b for b in breaks if abs(b - t) <= SNAP]
    if near: return int(min(near, key=lambda b: abs(b - t))), round(c, 4), 'snapped'
    return t, round(c, 4), 'per-frame'


def broll_guard(npz, breaks=()):
    """npz: an np.load'ed EMICA file; breaks: known discontinuity frames (scdet cut centres, S1 jump-rule span ends).
    -> dict(available, ranges=[(a, b) frames to remove], change_points=[...], ...)"""
    if 'shape_win' not in npz.files: return dict(available=False, ranges=[], reason='npz has no shape_win (tracked before addendum A1)')
    sw = np.asarray(npz['shape_win'], np.float64); sn = np.asarray(npz['shape_win_n']); W = int(npz['shape_win_len'])
    valid = sn >= WIN_MIN_FRAC * W
    if valid.sum() < 2: return dict(available=False, ranges=[], reason=f'{int(valid.sum())} valid windows')
    ref = np.median(sw[valid], 0)
    cos = np.full(len(sw), np.nan); cos[valid] = _cos(sw[valid], ref)
    off = valid & (cos < COS_ID)
    nf = int(npz['n_frames_video']) if 'n_frames_video' in npz.files else len(sw) * W
    if 'shape_frame' in npz.files and len(npz['shape_frame']):
        F = np.asarray(npz['shape_frame'], np.float64); F = F / (np.linalg.norm(F, axis=1, keepdims=True) + 1e-12); ids = np.asarray(npz['shape_frame_ids'], np.int64)
    else: F = ids = None
    breaks = sorted(int(b) for b in breaks)
    cps = []

    def locate(s, e, side):
        """change point inside [s, e); side 'L' (cut starts there) / 'R' (cut ends there) / 'C' (face change)"""
        s, e = max(0, s), min(nf, e)
        r = _changepoint(F, ids, s, e, breaks) if F is not None else None
        if r is None:
            t = s if side == 'L' else e if side == 'R' else None
            cps.append(dict(search=[s, e], side=side, method='conservative', t=t)); return None if side == 'C' else t
        cps.append(dict(search=[s, e], side=side, method=r[2], t=r[0], cos_between=r[1])); return r[0]
    ranges, isolated, runs = [], [], []
    w = 0
    while w < len(sw):
        if off[w]:
            w1 = w
            while w1 + 1 < len(sw) and off[w1 + 1]: w1 += 1
            (runs if w1 > w else isolated).append((w, w1))
            if w1 > w:
                tL = 0 if w == 0 else locate((w - 1) * W, (w + 1) * W, 'L')
                tR = nf if w1 == len(sw) - 1 else locate(w1 * W, (w1 + 2) * W, 'R')
                ranges.append((max(0, tL - CUT_PAD) if w > 0 else 0, min(nf, tR + CUT_PAD + 1) if w1 < len(sw) - 1 else nf))
            w = w1 + 1
        else: w += 1
    changes = []
    for w in range(len(sw) - 1):
        if valid[w] and valid[w + 1]:
            c = float(_cos(sw[w][None], sw[w + 1])[0])
            if c < COS_ID:
                if any(a_ <= w <= b_ or a_ <= w + 1 <= b_ for a_, b_ in runs): continue      # already inside an off-run cut
                t = locate(w * W, (w + 2) * W, 'C')
                if t is None: ranges.append((w * W, min(nf, (w + 2) * W))); changes.append(dict(boundary=(w + 1) * W, cos=round(c, 4), cut='conservative'))
                else: ranges.append((max(0, t - CUT_PAD), min(nf, t + CUT_PAD + 1))); changes.append(dict(boundary=(w + 1) * W, cos=round(c, 4), cut=t))
    sub = None
    if F is not None and len(F) >= 25:                                   # report only: sub-window off-identity runs (A2 sec. 4)
        rn = ref / (np.linalg.norm(ref) + 1e-12); c = F @ rn
        mm = np.median(np.lib.stride_tricks.sliding_window_view(np.pad(c, 12, mode='edge'), 25), axis=1)
        low = mm < SUB_COS; runs_s = []; i = 0
        while i < len(low):
            if low[i]:
                j = i
                while j + 1 < len(low) and low[j + 1]: j += 1
                a_, b_ = int(ids[i]), int(ids[j]) + 1
                if b_ - a_ >= SUB_MIN and not any(r0 <= a_ and b_ <= r1 for r0, r1 in ranges): runs_s.append((a_, b_))
                i = j + 1
            else: i += 1
        sub = dict(runs=runs_s, frames=int(sum(b_ - a_ for a_, b_ in runs_s)), thr=SUB_COS, min_len=SUB_MIN, report_only=True)
    return dict(available=True, ranges=sorted(ranges), n_windows=int(len(sw)), n_valid=int(valid.sum()), n_off=int(off.sum()),
                off_runs=runs, isolated_off=isolated, face_changes=changes, change_points=cps, per_frame=F is not None, subwindow_report=sub,
                cos_min=float(np.nanmin(cos)), cos_p05=float(np.nanpercentile(cos, 5)),
                cos=[None if not np.isfinite(x) else round(float(x), 4) for x in cos])


def remove_ranges(spans, ranges, min_len):
    """cut frame ranges [c0, c1) out of spans [(a, b)], keep pieces >= min_len (same piece logic as r30_unit_build.split_at_cuts)"""
    out = []
    for a, b in spans:
        pieces = [(a, b)]
        for c0, c1 in ranges:
            nxt = []
            for x, y in pieces:
                if c1 <= x or c0 >= y: nxt.append((x, y)); continue
                if c0 > x: nxt.append((x, c0))
                if c1 < y: nxt.append((c1, y))
            pieces = nxt
        out += [(x, y) for x, y in pieces if y - x >= min_len]
    return out


def span_av(AV, au, jaw, env, spans):
    """-> list of dict(a, b, A1, A3, decision, flags) ; AV = r30_av module"""
    res = []
    for a, b in spans:
        a3 = AV.summarize(*AV.curves(au[a:b], env[a:b])); a1 = AV.summarize(*AV.curves(jaw[a:b], env[a:b]))
        dec, fl, why = unit_av_a2(a1, a3)
        res.append(dict(a=int(a), b=int(b), A1=a1, A3=a3, decision=dec, flags=fl, reason=why, code=(None if dec == 'PASS' else 'XS'),
                        decision_a1=unit_av_a1(a1, a3)[0]))
    return res
