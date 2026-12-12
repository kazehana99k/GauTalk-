"""Lens 4 functional pattern detector (shared by real and generated trajectories; frozen in the design notes).
rot [T,3] deg (pitch, yaw, roll) -> low-pass 4th-order Butterworth 3.125 Hz zero-phase over the whole stream ->
per axis turning points with hysteresis h (a reversal is confirmed once the signal retreats >= h from the running extreme).
Window statistics for [w0, w1):
  n_tp[ax]  turning points of axis ax inside the window
  SHAKE     n_tp[yaw]  >= 2   (yaw went one way, back, and again: left-right-left)
  NOD       n_tp[pitch] >= 2  (pitch oscillation)
  YD        Ey / (Ep + Ey) of low-passed angular speed (M13F definition, on the low-passed signal)
  PATH      total angular path length (deg) in the window (geodesic approx: sum of |d rot|)
  STILL     PATH < still_thr (person-specific, PLAN)"""
import numpy as np
from scipy.signal import butter, sosfiltfilt
SOS = butter(4, 3.125, fs=25, output='sos')


def lowpass(rot):
    rot = np.asarray(rot, float)
    if len(rot) < 30: return rot.copy()
    return sosfiltfilt(SOS, rot, axis=0)


def turning_points(x, h):
    """indices of confirmed extrema of 1-D x with hysteresis h (zig-zag); the stream's first/last sample are never tps"""
    n = len(x)
    if n < 3: return np.zeros(0, int)
    tps = []; mode = 0; hi = lo = x[0]; hi_i = lo_i = 0; ev, ei = x[0], 0
    for i in range(1, n):
        v = x[i]
        if mode == 0:
            if v > hi: hi, hi_i = v, i
            if v < lo: lo, lo_i = v, i
            if hi - v >= h: tps.append(hi_i); mode = -1; ev, ei = v, i
            elif v - lo >= h: tps.append(lo_i); mode = 1; ev, ei = v, i
        elif mode == 1:
            if v > ev: ev, ei = v, i
            elif ev - v >= h: tps.append(ei); mode = -1; ev, ei = v, i
        else:
            if v < ev: ev, ei = v, i
            elif v - ev >= h: tps.append(ei); mode = 1; ev, ei = v, i
    t = np.asarray(tps, int)
    return t[(t > 0) & (t < n - 1)]


class Stream:
    """precomputed low-passed trajectory + turning points of one stream"""
    def __init__(self, rot, h):
        self.lp = lowpass(rot); self.h = h
        self.tp = [turning_points(self.lp[:, a], h[a]) for a in range(3)]
        v = np.diff(self.lp, axis=0, prepend=self.lp[:1]); self.v2 = v ** 2; self.sp = np.sqrt(self.v2.sum(1))
        self.c2 = np.cumsum(self.v2, 0); self.csp = np.cumsum(self.sp)

    def ntp(self, w0, w1):
        return np.array([np.searchsorted(t, w1, 'left') - np.searchsorted(t, w0, 'left') for t in self.tp])

    def window(self, w0, w1):
        w0 = max(int(w0), 1); w1 = min(int(w1), len(self.lp))
        e = self.c2[w1 - 1] - self.c2[w0 - 1]; path = self.csp[w1 - 1] - self.csp[w0 - 1]; n = self.ntp(w0, w1)
        return dict(shake=int(n[1] >= 2), nod=int(n[0] >= 2), yd=float(e[1] / max(e[0] + e[1], 1e-12)), path=float(path),
                    ntp_p=int(n[0]), ntp_y=int(n[1]), ntp_r=int(n[2]))


def swings(x, h):
    t = turning_points(x, h)
    return np.abs(np.diff(x[t])) if len(t) > 1 else np.zeros(0)
