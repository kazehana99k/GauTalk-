"""r30 AV-sync measures (A1 EMICA jaw col 3, A3 OpenFace AU25_r+AU26_r,
both vs s1_data.envelope log-RMS, 1-8 Hz 2nd-order Butterworth band-pass, lags -15..+15, k>0 = audio later, null = |r| at lags
+-40..+-250 step 5, p95; clear = r* > null p95 and r* > 0), plus the frame-weighted pooling across the units of a video, and the V2
EMICA-vs-OpenFace angular-speed frame-alignment check.  numpy / scipy / pandas only.
Addendum A2 sec. 2 (REPORT-ONLY QC measure, never used in any decision): envelope_speech() = the same 25 fps log-RMS after a 4th-order
Butterworth 300-3400 Hz band-pass of the 16 kHz waveform (speech band; FIX_datarule found the batch-A wide-band spurious peaks absent
in this band)."""
import wave
import numpy as np
from scipy.signal import butter, sosfiltfilt

SOS = butter(2, (1.0, 8.0), btype='band', fs=25, output='sos')
K = 15
NULL_LAGS = [s * k for k in range(40, 251, 5) for s in (1, -1)]


def envelope(path, FS=25):                       # verbatim s1_data.envelope
    w = wave.open(str(path)); sr = w.getframerate(); ch = w.getnchannels()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float32).reshape(-1, ch).mean(1)
    hop = sr // FS; m = len(x) // hop
    return np.log(np.sqrt((x[:m * hop].reshape(m, hop) ** 2).mean(1)) + 1.0)


def envelope_speech(path, FS=25, lo=300.0, hi=3400.0):
    """A2 sec. 2, report only: speech-band (300-3400 Hz) log-RMS envelope on the s1_data.envelope frame grid"""
    w = wave.open(str(path)); sr = w.getframerate(); ch = w.getnchannels()
    x = np.frombuffer(w.readframes(w.getnframes()), np.int16).astype(np.float64).reshape(-1, ch).mean(1)
    x = sosfiltfilt(butter(4, (lo, hi), btype='band', fs=sr, output='sos'), x) if len(x) > 64 else x
    hop = sr // FS; m = len(x) // hop
    return np.log(np.sqrt((x[:m * hop].reshape(m, hop) ** 2).mean(1)) + 1.0)


def corr_at(a, b, k):                            # verbatim allp av_check2.corr_at
    L = min(len(a), len(b))
    if k >= 0: x, y = a[:L - k], b[k:L]
    else: x, y = a[-k:L], b[:L + k]
    m = min(len(x), len(y)); x, y = x[:m], y[:m]
    if len(x) < 3 or x.std() == 0 or y.std() == 0: return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def curves(vis, env):
    """band-pass both, return signed r at lags -K..K and at the null lags"""
    a = sosfiltfilt(SOS, np.asarray(vis, np.float64)); b = sosfiltfilt(SOS, np.asarray(env, np.float64))
    r = np.array([corr_at(a, b, k) for k in range(-K, K + 1)]); rn = np.array([corr_at(a, b, k) for k in NULL_LAGS])
    return r, rn


def summarize(r, rn):
    if not np.isfinite(r).any(): return dict(lag=None, r=None, r0=None, null_p95=None, clear=False)
    i = int(np.nanargmax(r)); p95 = float(np.nanpercentile(np.abs(rn), 95)) if np.isfinite(rn).any() else float('nan')
    return dict(lag=int(i - K), r=round(float(r[i]), 4), r0=round(float(r[K]), 4), null_p95=round(p95, 4),
                clear=bool(np.isfinite(p95) and r[i] > p95 and r[i] > 0))


def pool(items):
    """items: list of (n_frames, r[2K+1], rn[len(NULL_LAGS)]) -> frame-weighted mean curves -> summarize"""
    w = np.array([n for n, _, _ in items], float)
    R_ = np.array([r for _, r, _ in items]); N_ = np.array([rn for _, _, rn in items])
    def wm(M):
        out = np.full(M.shape[1], np.nan)
        for j in range(M.shape[1]):
            g = np.isfinite(M[:, j])
            if g.any(): out[j] = float((M[g, j] * w[g]).sum() / w[g].sum())
        return out
    r, rn = wm(R_), wm(N_)
    return summarize(r, rn), r, rn


def load_of_au(path, n):
    """allp av_check2.load_of (success & confidence >= 0.75, interpolated) -> AU25_r + AU26_r, euler pose, good mask, rows"""
    import pandas as pd
    d = pd.read_csv(path, skipinitialspace=True)
    fr = d['frame'].values.astype(int) - 1
    ok = (d['success'].values == 1) & (d['confidence'].values >= 0.75)
    eul = np.full((n, 3), np.nan); au = np.full(n, np.nan); keep = (fr >= 0) & (fr < n)
    eul[fr[keep]] = d[['pose_Rx', 'pose_Ry', 'pose_Rz']].values[keep]; au[fr[keep]] = (d['AU25_r'].values + d['AU26_r'].values)[keep]
    good = np.zeros(n, bool); good[fr[keep]] = ok[keep]
    idx = np.arange(n)
    if good.sum() >= 2:
        for j in range(3): eul[:, j] = np.interp(idx, idx[good], eul[good, j])
        au = np.interp(idx, idx[good], au[good])
    ok08 = (d['success'].values == 1) & (d['confidence'].values >= 0.8)
    return eul, au, good, int(len(d)), float(ok08.mean()) if len(d) else 0.0


def emica_jaw(npz_path, n):
    d = np.load(npz_path, allow_pickle=True); ids = d['frame_ids'].astype(int); jaw = np.full(n, np.nan)
    m = (ids >= 0) & (ids < n); jaw[ids[m]] = d['jaw'][m, 3].astype(np.float64)
    g = np.isfinite(jaw); idx = np.arange(n)
    if g.sum() >= 2: jaw = np.interp(idx, idx[g], jaw[g])
    return jaw


def angspeed(R):
    rel = np.einsum('nji,njk->nik', R[:-1], R[1:])
    return np.r_[0.0, np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))]


def v2_check(npz_path, eul, n):
    """allp V2: EMICA R_t angular speed vs OpenFace angular speed, raw (no band-pass), lag -15..15 (EMICA frames placed on the grid by frame_ids)"""
    from scipy.spatial.transform import Rotation as Rot
    d = np.load(npz_path, allow_pickle=True); ids = d['frame_ids'].astype(int)
    Re = np.transpose(d['R_t'], (0, 2, 1)); se_ = angspeed(Re); se = np.full(n, np.nan); m = (ids >= 0) & (ids < n); se[ids[m]] = se_[m]
    g = np.isfinite(se); idx = np.arange(n)
    if g.sum() >= 2: se = np.interp(idx, idx[g], se[g])
    so = angspeed(Rot.from_euler('xyz', eul).as_matrix())
    r = np.array([corr_at(se, so, k) for k in range(-K, K + 1)])
    if not np.isfinite(r).any(): return dict(lag=None, r=None)
    i = int(np.nanargmax(r)); return dict(lag=int(i - K), r=round(float(r[i]), 4), r0=round(float(r[K]), 4))
