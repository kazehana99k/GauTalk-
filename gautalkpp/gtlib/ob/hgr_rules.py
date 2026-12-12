#!/usr/bin/env python3
"""OB_HGR rule labellers (rules_spec.json md5 9be8d80c + rules_spec_amend1.json). Pure functions, no data access.
label_video(w, shot, eye=None, eye_ok=None, gate=None) -> (frame labels int8, raw events list)
  w     (T,3) body-frame increments deg [pitch +down, yaw +subject-left, roll]
  shot  (T,) shot id, -1 = invalid
  eye   (T,2) eye-in-head [pitch, yaw] deg (B only; None = no gaze veto -> A / B0)
  gate  dict axis -> threshold or None (veto disabled on that axis)"""
import numpy as np
from scipy.signal import butter, sosfiltfilt, medfilt

FPS = 25
P = dict(lp_hz=6.0, v_lo=5.0, join_gap=2, v_hi=(15.0, 15.0, 10.0), A_min=(2.0, 2.5, 3.0), same_sign_merge=4, G_link=8, ret_ratio=0.5,
         D_osc=20, A_max=(20.0, 25.0, None), A_shift=(5.0, 5.0, None), min_ev=7, merge_gap=7,
         veto_valid=0.8, veto_gaze_range=4.0)
NOD, SHAKE, TILT, TURN, UPDOWN = 1, 2, 3, 4, 5
OSC_CLS = {0: NOD, 1: SHAKE}; SHIFT_CLS = {0: UPDOWN, 1: TURN}
PAINT_ORDER = [UPDOWN, TURN, TILT, SHAKE, NOD]                      # later overwrites: priority Nod > Shake > Tilt > Turn > Up/Down
SOS = butter(4, P['lp_hz'], fs=FPS, output='sos')


def shot_bounds(shot):
    out = []
    ids = np.flatnonzero(shot >= 0)
    if len(ids) == 0:
        return out
    br = np.flatnonzero((np.diff(ids) > 1) | (np.diff(shot[ids]) != 0)) + 1
    for seg in np.split(ids, br):
        out.append((int(seg[0]), int(seg[-1]) + 1))
    return out


def integrate(w, shot, filt=True):
    """theta per shot = cumsum of increments (first increment of a shot zeroed), low-passed; NaN outside shots"""
    th = np.full(w.shape, np.nan)
    for a, b in shot_bounds(shot):
        x = np.cumsum(np.r_[np.zeros((1, w.shape[1])), w[a + 1:b]], 0)
        th[a:b] = sosfiltfilt(SOS, x, axis=0) if (filt and b - a > 15) else x
    return th


def velocity(th, shot):
    v = np.zeros(th.shape)
    for a, b in shot_bounds(shot):
        if b - a >= 2:
            v[a:b] = np.gradient(th[a:b], axis=0) * FPS
    return v


def _runs_sign(sg):
    out = []; T = len(sg); i = 0
    while i < T:
        if sg[i] == 0:
            i += 1; continue
        j = i
        while j < T and sg[j] == sg[i]:
            j += 1
        out.append([i, j, int(sg[i])]); i = j
    joined = []
    for r in out:                                                  # join same-sign runs separated by <= join_gap zero frames
        if joined and joined[-1][2] == r[2] and r[0] - joined[-1][1] <= P['join_gap']:
            joined[-1][1] = r[1]
        else:
            joined.append(r)
    return joined


def _stroke(th, v, k, s, e, a):
    """stroke on axis k over frames [s, e) of a shot starting at a; amplitude from the frame before the run"""
    s0 = max(s - 1, a)
    disp = th[e - 1] - th[s0]; amp = float(disp[k]); peak = float(np.abs(v[s:e, k]).max())
    dom = bool(np.abs(disp[k]) >= np.abs(np.delete(disp, k)).max())
    cand = dom and peak >= 0.5 * P['v_hi'][k] and abs(amp) >= 0.5 * P['A_min'][k]
    prim = cand and peak >= P['v_hi'][k] and abs(amp) >= P['A_min'][k]
    return dict(s=s, e=e, k=k, amp=amp, peak=peak, dur=e - s, sign=int(np.sign(amp)) if amp else 0, cand=cand, prim=prim, dom=dom,
                p0=float(th[s0, k]), p1=float(th[e - 1, k]))


def strokes(th, v, k, a, b):
    sg = np.where(np.abs(v[a:b, k]) >= P['v_lo'], np.sign(v[a:b, k]), 0).astype(int)
    st = [_stroke(th, v, k, r[0] + a, r[1] + a, a) for r in _runs_sign(sg)]
    st = [x for x in st if x['cand'] and x['sign'] != 0]
    merged = []
    for x in st:                                                   # same-sign candidates with gap <= 4 frames -> one stroke
        if merged and merged[-1]['sign'] == x['sign'] and x['s'] - merged[-1]['e'] <= P['same_sign_merge']:
            y = _stroke(th, v, k, merged[-1]['s'], x['e'], a)
            y['cand'] = True; y['prim'] = y['prim'] or (y['peak'] >= P['v_hi'][k] and abs(y['amp']) >= P['A_min'][k])
            merged[-1] = y
        else:
            merged.append(x)
    return merged


def chains(st):
    out = []
    for x in st:
        if out:
            last = out[-1][-1]
            disp = last['p1'] - out[-1][0]['p0']                   # amend2: return measured against the excursion from the chain start
            if (x['sign'] != last['sign'] and x['s'] - last['e'] <= P['G_link']
                    and abs(x['amp']) >= P['ret_ratio'] * abs(disp)):
                out[-1].append(x); continue
        out.append([x])
    return [c for c in out if any(y['prim'] for y in c)]


def raw_events(th, v, shot):
    ev = []
    for a, b in shot_bounds(shot):
        if b - a < 31:
            continue
        for k in range(3):
            for c in chains(strokes(th, v, k, a, b)):
                base = dict(axis=k, shot_a=a, shot_b=b, n_str=len(c), amp=max(abs(y['amp']) for y in c), peak=max(y['peak'] for y in c))
                if k == 2:
                    ev.append(dict(base, a=c[0]['s'], b=c[-1]['e'], cls=TILT)); continue
                osc = len(c) >= 2 and all(y['dur'] <= P['D_osc'] for y in c) and all(abs(y['amp']) <= P['A_max'][k] for y in c)
                if osc:
                    ev.append(dict(base, a=c[0]['s'], b=c[-1]['e'], cls=OSC_CLS[k]))
                else:
                    for y in c:
                        if y['prim'] and abs(y['amp']) >= P['A_shift'][k]:
                            ev.append(dict(base, a=y['s'], b=y['e'], cls=SHIFT_CLS[k], n_str=1, amp=abs(y['amp']), peak=y['peak']))
    return ev


def eye_filter(eye):
    e = np.stack([medfilt(eye[:, j], 5) for j in range(eye.shape[1])], 1)
    return sosfiltfilt(SOS, e, axis=0) if len(e) > 15 else e


def gaze_veto(ev, th, eye_f, eye_ok, gate):
    for x in ev:
        x['G'] = np.nan; x['g_range'] = np.nan; x['vetoed'] = False
        if x['cls'] not in (NOD, SHAKE):
            continue
        k = x['axis']; a, b = x['a'], x['b']
        if gate is None or gate.get(k) is None or eye_f is None:
            continue
        if eye_ok[a:b].mean() < P['veto_valid']:
            continue
        h = th[a:b, k]; g = h + eye_f[a:b, k]
        hr = np.ptp(h); gr = np.ptp(g); G = gr / max(hr, 1e-6)
        x['G'] = float(G); x['g_range'] = float(gr)
        if gr >= P['veto_gaze_range'] and G >= gate[k]:
            x['vetoed'] = True; x['cls'] = UPDOWN if x['cls'] == NOD else TURN
    return ev


def finalize(ev, shot):
    T = len(shot); valid = shot >= 0
    E = []
    for x in ev:                                                   # pad short events to 7 frames inside their shot
        a, b = x['a'], x['b']
        if b - a < P['min_ev']:
            extra = P['min_ev'] - (b - a); a = a - extra // 2; b = b + (extra - extra // 2)
            if a < x['shot_a']:
                b += x['shot_a'] - a; a = x['shot_a']
            if b > x['shot_b']:
                a -= b - x['shot_b']; b = x['shot_b']
            a = max(a, x['shot_a'])
        E.append((a, b, x['cls']))
    lab = np.zeros(T, np.int8)
    for c in PAINT_ORDER:
        iv = sorted((a, b) for a, b, cc in E if cc == c)
        merged = []
        for a, b in iv:                                            # same-class gap < 7 frames -> one event (gap rule)
            if merged and a - merged[-1][1] < P['merge_gap']:
                merged[-1][1] = max(merged[-1][1], b)
            else:
                merged.append([a, b])
        for a, b in merged:
            lab[a:b] = c
    lab[~valid] = 0
    out = lab.copy()
    i = 0
    while i < T:                                                   # runs < 7 frames after painting -> None
        j = i
        while j < T and lab[j] == lab[i]:
            j += 1
        if lab[i] > 0 and j - i < P['min_ev']:
            out[i:j] = 0
        i = j
    out[~valid] = -1
    return out


def label_video(w, shot, eye=None, eye_ok=None, gate=None):
    th = integrate(w, shot)
    v = velocity(th, shot)
    ev = raw_events(th, v, shot)
    eye_f = eye_filter(eye) if eye is not None else None
    ev = gaze_veto(ev, th, eye_f, eye_ok if eye_ok is not None else np.ones(len(w), bool), gate)
    return finalize(ev, shot), ev


def bandpass_vor(w, shot, eye, eye_ok):
    """eye-proxy gate statistics for one video: per axis (pitch, yaw) sums of e*theta and theta^2 on moving frames (|v| >= 15 deg/s)"""
    sos_bp = butter(2, [0.5, 4.0], btype='band', fs=FPS, output='sos')
    th = integrate(w, shot, filt=False); v = velocity(integrate(w, shot), shot)
    ef = np.stack([medfilt(eye[:, j], 5) for j in range(2)], 1)
    num = np.zeros(2); den = np.zeros(2); nfr = np.zeros(2)
    for a, b in shot_bounds(shot):
        if b - a < 60:
            continue
        tb = sosfiltfilt(sos_bp, th[a:b, :2], axis=0); eb = sosfiltfilt(sos_bp, ef[a:b], axis=0)
        for k in range(2):
            m = (np.abs(v[a:b, k]) >= 15.0) & eye_ok[a:b]
            num[k] += (eb[m, k] * tb[m, k]).sum(); den[k] += (tb[m, k] ** 2).sum(); nfr[k] += m.sum()
    return num, den, nfr
