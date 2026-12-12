#!/usr/bin/env python3
"""Per-avatar calibration: GauTalk++ head pose (EMICA convention) -> TalkingGaussian camera.

Both trackers must have been run on the SAME video the avatar was trained on, frame for frame (25 fps):
  * TalkingGaussian's own preprocessing (data_utils/process.py) -> <tg_data>/transforms_{train,val}.json, au.csv, ori_imgs/*.lms
  * the EMICA tracker used to prepare GauTalk++ inputs -> one npz with frame_ids, R_t, t_t, head_scale

The script fits, on the avatar's training frames,
  rotation:    r_tg = (rot - mean) @ L + r_mean      (3x3 least squares; r_tg = rotation vector of R0^T R_head, degrees,
                                                      R0 = mean TalkingGaussian head rotation)
  translation: t_head = t_med (median, used by default) and, for --translation generated in stream_to_tg.py,
               a 6x3 least-squares map from [tr, rot] to t_head on high-passed signals (slow drift removed on both sides)
and checks the rotation map on the held-out tail of the training frames (per-axis correlation / RMSE / best lag).
It also picks the torso base frame (eyes open, AU45_r < 0.5, head rotation and head position closest to the training
medians) and stores the training medians of the six AU inputs.

Output: <out>.npz (read by stream_to_tg.py) and <out>.json (check results).

Example:
  python fit_pose_map.py --tg_data <TalkingGaussian>/data/<avatar> --emica <emica>/<video>.npz --out <work>/pose_map.npz
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tg_data', required=True, help='TalkingGaussian data directory of the avatar (transforms_*.json, au.csv)')
    ap.add_argument('--emica', required=True, help='EMICA tracker npz of the same training video (frame_ids, R_t, t_t, head_scale)')
    ap.add_argument('--out', required=True, help='output pose map (.npz); a .json with the check results is written next to it')
    ap.add_argument('--fit_range', default='', help='frames a:b used for fitting (default: the frames of transforms_train.json)')
    ap.add_argument('--check_frac', type=float, default=0.2, help='held-out tail of the fit frames used for the check (default 0.2)')
    ap.add_argument('--highpass', type=int, default=1501, help='window (frames) of the moving average removed before fitting the translation map (default 1501 = 60 s)')
    ap.add_argument('--base_frame', type=int, default=-1, help='torso base frame (img_id); default: chosen automatically')
    ap.add_argument('--blink_max', type=float, default=0.5, help='AU45_r threshold for the automatic base frame (default 0.5)')
    ap.add_argument('--min_corr', type=float, default=0.8, help='check: correlation on every axis (default 0.8)')
    ap.add_argument('--min_corr_main', type=float, default=0.9, help='check: correlation on the axis with the largest motion (default 0.9)')
    ap.add_argument('--max_rmse', type=float, default=2.5, help='check: RMSE in degrees on every axis (default 2.5)')
    return ap.parse_args()


def lowpass(x, w):
    import pandas as pd
    return pd.DataFrame(np.asarray(x, np.float64)).rolling(w, center=True, min_periods=1).mean().values


def main():
    A = parse()
    import common as C
    t0 = time.time()
    data = Path(A.tg_data)
    frames, meta, train_ids = C.tg_frames(data)
    ids = np.array([int(f['img_id']) for f in frames])
    if not np.array_equal(ids, np.arange(len(ids))):
        sys.exit('transforms_train/val.json must together cover img_id 0..N-1 exactly once')
    Rh, th = C.c2w_to_head(np.array([f['transform_matrix'] for f in frames], np.float64))
    n = len(frames)
    rot_e, tr_e, ok = C.emica_canonical(A.emica, n_frames=n)
    if len(rot_e) < n:
        sys.exit(f'the EMICA track has {len(rot_e)} frames, the avatar {n}: they must come from the same video')

    if A.fit_range:
        a, b = (int(x) for x in A.fit_range.split(':')); fit = np.arange(a, b)
    else:
        fit = train_ids
    fit = fit[ok[fit]]
    nchk = int(round(len(fit) * A.check_frac))
    f_fit, f_chk = (fit[:-nchk], fit[-nchk:]) if nchk > 0 else (fit, fit[:0])

    # rotation
    R0 = C.karcher_mean(Rh[fit])
    r_tg = C.rotvec_deg(np.einsum('ji,tjk->tik', R0, Rh))
    mx, my = rot_e[f_fit].mean(0), r_tg[f_fit].mean(0)
    L = np.linalg.lstsq(rot_e[f_fit] - mx, r_tg[f_fit] - my, rcond=None)[0]
    chk = {}
    if len(f_chk) > 10:
        P = (rot_e[f_chk] - mx) @ L + my; Y = r_tg[f_chk]
        corr = [float(np.corrcoef(P[:, k], Y[:, k])[0, 1]) for k in range(3)]
        rmse = np.sqrt(((P - Y) ** 2).mean(0))
        kmax = int(np.argmax(r_tg[f_fit].std(0)))
        # lag between the two trackers on the largest axis (contiguous run of check frames)
        P_all = (rot_e - mx) @ L + my; a0, a1 = int(f_chk[0]), int(f_chk[-1]) + 1
        lags = {}
        for lag in range(-10, 11):
            s, e = max(a0, a0 + lag), min(a1, a1 + lag)
            if e - s > 50:
                lags[lag] = float(np.corrcoef(P_all[s - lag:e - lag, kmax], r_tg[s:e, kmax])[0, 1])
        best = max(lags, key=lags.get) if lags else 0
        passed = bool(min(corr) >= A.min_corr and corr[kmax] >= A.min_corr_main and rmse.max() <= A.max_rmse and best == 0)
        chk = dict(n_check=int(len(f_chk)), corr=corr, rmse_deg=rmse.tolist(), main_axis=kmax, best_lag=int(best),
                   rule=f'corr >= {A.min_corr} on every axis, >= {A.min_corr_main} on the main axis, RMSE <= {A.max_rmse} deg, best lag 0',
                   PASS=passed)

    # translation
    t_med = np.median(th[fit], 0)
    focal = float(meta.get('focal_len', 1.0))
    uv = focal * th[:, :2] / th[:, 2:3]                      # projected head origin (px, up to the principal point)
    uv_med = focal * t_med[:2] / t_med[2]
    hp = lambda x: x - lowpass(x, A.highpass)
    Xh = np.c_[hp(tr_e), hp(rot_e)]; Th = hp(th)
    Wt = np.linalg.lstsq(Xh[f_fit] - Xh[f_fit].mean(0), Th[f_fit] - Th[f_fit].mean(0), rcond=None)[0]
    tchk = {}
    if len(f_chk) > 10:
        Pt = (Xh[f_chk] - Xh[f_fit].mean(0)) @ Wt + Th[f_fit].mean(0); Yt = Th[f_chk]
        r2 = 1 - ((Yt - Pt) ** 2).sum(0) / ((Yt - Yt.mean(0)) ** 2).sum(0)
        tchk = dict(r2_highpassed=r2.tolist(), note='only used with --translation generated')

    # torso base frame and AU medians
    au = C.read_au_columns(data / 'au.csv')
    if A.base_frame >= 0:
        base = int(A.base_frame)
    else:
        # eyes open, head rotation AND head position close to the training medians, so that the static torso of this frame
        # matches a head rendered at the median translation (the neck fix only corrects small residuals)
        cand = fit[au[fit, 5] < A.blink_max]
        if len(cand) == 0:
            cand = fit
        dr = np.linalg.norm(r_tg[cand] - np.median(r_tg[fit], 0), axis=1)
        du = np.linalg.norm(uv[cand] - uv_med, axis=1)
        cost = dr / max(dr.std(), 1e-9) + du / max(du.std(), 1e-9)
        base = int(cand[np.argmin(cost)])
    au_med = np.median(au[fit], 0)
    base_off_px = float(np.linalg.norm(uv[base] - uv_med))

    out = Path(A.out); out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, L=L, r_mean=my, R0=R0, t_med=t_med, t_base=th[base], Wt=Wt, base_frame=np.int64(base), au_median=au_med,
             au_names=np.array(C.AU6), rot_unit=np.array('deg'), fit_frames=np.array([int(fit[0]), int(fit[-1]) + 1]))
    rep = dict(tg_data=str(data), emica=str(A.emica), n_frames=n, n_fit=int(len(f_fit)), n_emica_dropped=int((~ok[:n]).sum()),
               rotation_check=chk, translation_check=tchk, base_frame=base, base_head_offset_px=base_off_px,
               au_median=dict(zip(C.AU6, au_med.tolist())),
               camera=meta, secs=round(time.time() - t0, 1))
    json.dump(rep, open(out.with_suffix('.json'), 'w'), indent=1)
    if chk:
        print('rotation check:', 'PASS' if chk['PASS'] else 'FAIL', '| corr', np.round(chk['corr'], 3).tolist(), '| RMSE deg',
              np.round(chk['rmse_deg'], 2).tolist(), '| best lag', chk['best_lag'])
    print('torso base frame', base, '| its head position is %.1f px from the median head position' % base_off_px, '| written', out)
    if chk and not chk['PASS']:
        print('WARNING: the calibration check failed; check that both tracks come from the same video and frame rate', file=sys.stderr)
        sys.exit(3)


if __name__ == '__main__':
    main()
