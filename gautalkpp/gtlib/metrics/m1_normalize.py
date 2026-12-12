#!/usr/bin/env python3
"""R91/M1 steps 3-4: canonical head coordinates + the cross-person amplitude ruler.

Input : M1_NORMALIZATION/npz/<person>.npz   (raw EMICA/FLAME tracking, camera frame)
Output: M1_NORMALIZATION/canon/<person>.npz (canonical representation)
        M1_NORMALIZATION/csv/m1_person_stats.json
        M1_NORMALIZATION/csv/m1_amplitude_table.csv

Canonical representation, exactly as specified in the R91 design (§二 M1):
  R_rest  chordal/Karcher mean rotation of the whole take   (294A compute_mean_pose, via E1b)
  R_rel_t = R_rest^T R_t                                    (rotation away from own rest pose)
  rotvec_t = so3_log(R_rel_t)                               (axis-angle on the head's OWN axes)
  trans_t  = (t_t - mean_t t_t) / head_size                 (head-size units, mean removed)
  exp_t    FLAME expression code (100)                      (carried through unchanged)
  25 fps   (all sources are already 25 fps; asserted, not resampled)

Event amplitude / segmentation is E1's frozen definition imported through e1b_common:
segment_rotation_only (8-75 frame velocity-peak options, smooth 7, floor p45, salient p65)
and amp = max_t ||rad2deg(so3_log(R_b^T R_t))||.
"""
from gtlib import paths as _gtpaths
import sys, json, glob
from pathlib import Path
import numpy as np

E1B = Path(_gtpaths.src('R90/E1b_NORMALIZATION/scripts'))
pass
from gtlib.metrics import e1b_common as E                                   # noqa: E402

OUT = Path(_gtpaths.src('R91/M1_NORMALIZATION'))
SUBJECTS = ['macron', _gtpaths.fname('ref_name'), 'hdtf_CathyMcMorrisRodgers1', 'hdtf_JeffFlake']


def load_and_fill(npz_path):
    """Raw npz -> (R[T,3,3] conventional camera frame, t[T,3], exp, ok mask, meta).

    Dropped frames are held from the previous good frame so the time axis stays uniform
    (the velocity-peak segmentation needs contiguous frames); `ok` marks them.
    """
    d = np.load(npz_path, allow_pickle=True)
    ids = d['frame_ids'].astype(int)
    n = int(ids.max()) + 1
    R_all = np.transpose(d['R_t'], (0, 2, 1))            # p3d row-vector -> conventional
    t_all, e_all = d['t_t'], d['exp']
    R = np.zeros((n, 3, 3)); R[:] = np.eye(3)
    t = np.zeros((n, 3)); ex = np.zeros((n, e_all.shape[1]), np.float32)
    ok = np.zeros(n, bool)
    ok[ids] = True
    R[ids] = R_all; t[ids] = t_all; ex[ids] = e_all
    last = None
    for i in range(n):
        if ok[i]:
            last = i
        elif last is not None:
            R[i] = R[last]; t[i] = t[last]; ex[i] = ex[last]
    if not ok[0]:
        first = int(np.argmax(ok))
        R[:first] = R[first]; t[:first] = t[first]; ex[:first] = ex[first]
    return R, t, ex, ok, d


def canonicalise(name, npz_path):
    R, t, ex, ok, d = load_and_fill(npz_path)
    fps = float(d['fps'])
    assert abs(fps - 25.0) < 1e-6, f'{name}: fps={fps}, expected 25 (no resampling applied)'
    hs = json.loads(str(d['head_scale']))
    head_size = hs['interocular']

    R_rest, _ = E.karcher_mean(R)
    R_rel = E.rest_relative(R, R_rest)
    rotvec = np.stack([E.r294a.so3_log(m) for m in R_rel])          # rad, head's own axes
    t_mean = t.mean(axis=0)
    trans = (t - t_mean) / head_size

    seg = E.segment_rotation_only(R)
    amp, amp_rest, dirc, prop, bfr = E.event_amp_dir(R, seg['rows'], R_rest, salient_only=True)
    amp_all = E.event_amp_dir(R, seg['rows'], R_rest, salient_only=False)[0]

    canon = dict(
        R_rest=R_rest, R_rel=R_rel.astype(np.float32), rotvec=rotvec.astype(np.float32),
        R_t=R.astype(np.float32), t_t=t.astype(np.float32),
        trans_norm=trans.astype(np.float32), exp=ex, ok=ok, fps=np.float64(25.0),
        frame_ids=np.arange(len(R), dtype=np.int64),
        head_size_interocular=np.float64(head_size),
        head_bbox_diag=np.float64(hs['bbox_diag']), t_mean=t_mean,
        event_start=bfr, event_amp_deg=amp, event_amp_rest_deg=amp_rest, event_dir=dirc,
        spec=np.str_('R_rel = R_rest^T R_t (head axes); trans = (t - mean t)/interocular; 25fps'),
    )
    (OUT / 'canon').mkdir(exist_ok=True)
    np.savez_compressed(OUT / 'canon' / (name + '.npz'), **canon)

    rot_deg = np.rad2deg(np.linalg.norm(rotvec, axis=1))
    per_axis = np.rad2deg(rotvec)
    stats = {
        'n_frames': int(len(R)), 'n_tracked': int(ok.sum()),
        'fail_rate': float(1.0 - ok.mean()),
        'fail_ids_n': int(len(d['fail_ids'])),
        'fps': 25.0,
        'R_rest_rotvec_deg': list(np.rad2deg(E.r294a.so3_log(R_rest))),
        'R_rest_angle_deg': float(np.rad2deg(np.linalg.norm(E.r294a.so3_log(R_rest)))),
        'rot_from_rest_deg': {'mean': float(rot_deg.mean()), 'median': float(np.median(rot_deg)),
                              'p95': float(np.percentile(rot_deg, 95)),
                              'max': float(rot_deg.max()),
                              'range_p1_p99': [float(np.percentile(rot_deg, 1)),
                                               float(np.percentile(rot_deg, 99))]},
        'per_axis_deg_p5_p95': {ax: [float(np.percentile(per_axis[:, j], 5)),
                                     float(np.percentile(per_axis[:, j], 95))]
                                for j, ax in enumerate('xyz')},
        'trans_norm_sd': list(trans.std(axis=0)),
        'trans_norm_p95_abs': list(np.percentile(np.abs(trans), 95, axis=0)),
        'head_size_interocular': head_size, 'head_bbox_diag': hs['bbox_diag'],
        'n_options': seg['n_opt'], 'n_salient': seg['n_salient'],
        'mean_salient_amp_deg': float(amp.mean()),
        'median_salient_amp_deg': float(np.median(amp)),
        'p90_salient_amp_deg': float(np.percentile(amp, 90)),
        'mean_option_amp_deg': float(amp_all.mean()),
        'mean_amp_rest_deg': float(np.nanmean(amp_rest)),
        'median_angular_speed_deg_per_frame': float(np.median(seg['speed'])),
        'timing': json.loads(str(d['timing'])),
    }
    return stats, amp


def main():
    people, stats, amps = [], {}, {}
    paths = sorted(glob.glob(str(OUT / 'npz/*.npz')))
    for p in paths:
        name = Path(p).stem
        if name.endswith('_probe'):
            continue
        try:
            s, a = canonicalise(name, p)
        except Exception as exc:
            print(f'FAILED {name}: {exc}'); continue
        people.append(name); stats[name] = s; amps[name] = a
        print('%-30s frames %6d  fail %.4f  R_rest %6.2f deg  mean salient amp %6.3f deg  '
              'n_sal %4d' % (name, s['n_frames'], s['fail_rate'], s['R_rest_angle_deg'],
                             s['mean_salient_amp_deg'], s['n_salient']))

    hd = [p for p in people if p not in SUBJECTS]
    means = {p: stats[p]['mean_salient_amp_deg'] for p in people}
    def spread(keys):
        v = np.array([means[k] for k in keys])
        if len(v) < 2:
            return None
        return {'n': len(v), 'min': float(v.min()), 'max': float(v.max()),
                'ratio_max_min': float(v.max() / v.min()), 'cv': float(v.std(ddof=1) / v.mean()),
                'mean': float(v.mean()), 'median': float(np.median(v)),
                'argmin': keys[int(v.argmin())], 'argmax': keys[int(v.argmax())]}

    summary = {'spec': 'EMICA/FLAME single ruler, canonical head coords, 25 fps',
               'per_person': stats,
               'spread_hdtf30': spread(hd),
               'spread_all': spread(people),
               'spread_4subjects': spread([p for p in SUBJECTS if p in people])}
    if hd:
        v = np.array([means[k] for k in hd])
        for p in SUBJECTS:
            if p in means:
                summary.setdefault('subject_percentile_in_hdtf', {})[p] = \
                    float((v < means[p]).mean() * 100)
        rng = np.random.default_rng(20260913)
        boot = [np.max(x) / np.min(x) for x in
                (v[rng.integers(0, len(v), len(v))] for _ in range(4000))]
        summary['spread_hdtf30']['bootstrap_ratio'] = {
            'median': float(np.median(boot)),
            'ci95': [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}

    json.dump(summary, open(OUT / 'csv/m1_person_stats.json', 'w'), indent=2)
    with open(OUT / 'csv/m1_amplitude_table.csv', 'w') as f:
        f.write('person,group,n_frames,fail_rate,R_rest_angle_deg,n_options,n_salient,'
                'mean_salient_amp_deg,median_salient_amp_deg,p90_salient_amp_deg,'
                'mean_amp_rest_deg,rot_from_rest_p95_deg,head_interocular,'
                'trans_sd_x,trans_sd_y,trans_sd_z\n')
        for p in people:
            s = stats[p]
            f.write('%s,%s,%d,%.5f,%.4f,%d,%d,%.4f,%.4f,%.4f,%.4f,%.4f,%.5f,%.5f,%.5f,%.5f\n' % (
                p, 'subject4' if p in SUBJECTS else 'hdtf30', s['n_frames'], s['fail_rate'],
                s['R_rest_angle_deg'], s['n_options'], s['n_salient'],
                s['mean_salient_amp_deg'], s['median_salient_amp_deg'], s['p90_salient_amp_deg'],
                s['mean_amp_rest_deg'], s['rot_from_rest_deg']['p95'],
                s['head_size_interocular'], *s['trans_norm_sd']))
    print('\nHDTF30 spread :', json.dumps(summary.get('spread_hdtf30'), indent=1))
    print('ALL spread    :', json.dumps(summary.get('spread_all'), indent=1))
    print('wrote csv/m1_person_stats.json and csv/m1_amplitude_table.csv')


if __name__ == '__main__':
    main()
