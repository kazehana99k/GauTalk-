#!/usr/bin/env python3
"""r80 steps 3, 4 (table part) and 6 with gates E1, E2, E3 (report only), E4, G-K4REPRO.  CPU.
Recipe frozen (no selection): K = 4, source M-C, groups r0/r1/r2 = seeds {0,1,2}/{3,4,5}/{6,7,8}; KMeans(4, n_init 50, random_state 0, max_iter 300)
fit on split 0-6 rows of the concatenated L2-normalised emb_m (192-d), predict split 0-7 rows, canonical relabel by median FULL causal residual
excursion on split 0-6 (vq_common.canon), int8, split-8 rows = -1 (never computed).  Centroids in canonical order (c_codes.group_code).
  G-K4REPRO : the same function on the ORIGINAL C_s0-2 emb_m (split 0-7 rows) == original sg/p2b/coarse/codes/k4_classes.npy on split 0-7 rows (all equal),
              centroids allclose to k4_centroids.npz r0
  E1        : split-7 S4 (vq_common.s4_rows: groups of 32, n_rep 20, seed 0; per-seed point mean; 9-seed mean; CI of the seed-averaged row hit rate,
              video-clustered B 2000) for C and VQ c1 K8 separately; PASS iff mean >= 0.324 each; red flag if mean - old < -0.05
  E2        : group ARI (3 pairs) mean >= 0.80 on split 0-6 AND on split 7; every group exp(H)_fit >= 2 and min share_fit >= 0.05
  E3        : ARI(new r0, old r0) on split 0-6, Hungarian-matched confusion table, interpretation tables new / old (report only)
  e_m       : motion_emb.npy [61,353, 192] float32 = concat of the 3 VQ_c1_K8 s0-2 emb_m (L2-normalised), split-8 rows 0; e_m_target(.npy, _rows.npy)
              = em_seg rows of splits 0-7 (p3_feats definition); recompute check on GPU in r80_es.py
  step 6/E4 : legal_mask [4, 5] = (class r0, cache bk) count > 0 over the split 0-6 library rows; red flag if any class has < 2 legal cells"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repo root (gtlib)
import sys, json, itertools, time
from gtlib import paths as _gtpaths                                         # noqa: E402,F401  (takes the root options off argv)
import argparse as _ap                                                       # noqa: E402
_AP = _ap.ArgumentParser(description=__doc__, formatter_class=_ap.RawDescriptionHelpFormatter)
_AP.add_argument('stage', choices=['repro', 'build'], help='repro = reproduce the stored K4 classes; build = new classes, embeddings and mask')
_AP.add_argument('--out', default=None, help='directory for the classes, centroids and legal mask (default <runtime_root>/r80_noqwen/coarse)')
_AP.add_argument('--feats_out', default=None, help='directory for motion_emb / motion_target (default <runtime_root>/r80_noqwen/feats)')
_AP.add_argument('--gate_dir', default=None, help='directory of the G-K4REPRO / K4_E1_E4 records (default <data_root>/r80_noqwen/gates)')
_AP.add_argument('--runs', default=None, help='encoder runs written by r80_sgk.py (C_s0-8, VQ_c1_K8_s0-8) (default <runtime_root>/r80_noqwen/sgk2/runs)')
_AP.add_argument('--old_runs', default=None, help='repro only: encoder runs of the earlier pipeline (C_s0-2/emb_m.npy); not produced by this repository '
                 '(default <data_root>/sg/sgk2/vq/runs)')
_AP.add_argument('--old_classes', default=None, help='K4 classes of the earlier pipeline: repro compares with them; build uses them only for the report-only E3 '
                 'and E4 comparisons (none or missing file = those comparisons are skipped, printed); not produced by this repository '
                 '(default <data_root>/sg/p2b/coarse/codes/<k4_classes>)')
_AP.add_argument('--old_centroids', default=None, help='repro only: K4 centroids of the earlier pipeline; not produced by this repository '
                 '(default <data_root>/sg/p2b/coarse/codes/<k4_centroids>)')
_AP.add_argument('--old_legal_mask', default=None, help='build: legal mask of the earlier pipeline, compared in E4 (report only; none or missing file = skipped, '
                 'printed); not produced by this repository (default <data_root>/sg/p2c_e/gates/<legal_mask>)')
_AP.add_argument('--device', default='cpu', help='accepted for a uniform command line; this step runs on the CPU only')
from gtlib.r80 import r80_common as R
R.add_input_args(_AP)
A = _AP.parse_args(); R.set_inputs(A)
from pathlib import Path
from gtlib.paths import fname as _fn
import numpy as np
from gtlib.sg import sg_harness as SH                                                                      # noqa: E402  (Boot / summ / health)
from sklearn.cluster import KMeans                                                           # noqa: E402
from sklearn.metrics import adjusted_rand_score as ARI                                       # noqa: E402
from scipy.optimize import linear_sum_assignment                                             # noqa: E402
stage = A.stage; t0 = time.time()
ix = R.ref_index(); rows = ix['rows07']; fit = ix['fit']; sel = ix['sel']; N = R.NSEG_ALL
K = 4; GROUPS = {'r0': [0, 1, 2], 'r1': [3, 4, 5], 'r2': [6, 7, 8]}
RUNS = Path(A.runs) if A.runs else R.D80 / 'sgk2/runs'; OUTC = Path(A.out) if A.out else R.D80 / 'coarse'; OUTC.mkdir(parents=True, exist_ok=True)
FE = Path(A.feats_out) if A.feats_out else R.D80 / 'feats'; FE.mkdir(parents=True, exist_ok=True); GD = Path(A.gate_dir) if A.gate_dir else R.G80
OLD_K4 = Path(A.old_classes) if A.old_classes else R.J / 'sg/p2b/coarse/codes' / _fn('k4_classes')
OLD_CEN = Path(A.old_centroids) if A.old_centroids else R.J / 'sg/p2b/coarse/codes' / _fn('k4_centroids')
OLD_LG = Path(A.old_legal_mask) if A.old_legal_mask else R.J / 'sg/p2c_e/gates' / _fn('legal_mask'); VQR_OLD = Path(A.old_runs) if A.old_runs else R.VQR_OLD
HAVE_OLD = A.old_classes != 'none' and OLD_K4.exists(); HAVE_OLD_LG = A.old_legal_mask != 'none' and OLD_LG.exists()
# ---- residual paths of split 0-7 segments (sgk_desc.paths on rf.npy) and FULL excursion (vq_common.EXC)
RF = R.load_rows_mmap(R.TAB_OLD / 'rf.npy', ix, np.float32)
KMAX = 76; kk = np.arange(KMAX)
t_, n_, fs_, du_ = ix['t'][rows], ix['sn'][rows], ix['fs'][rows], ix['dur'][rows]
gi = fs_[:, None] + np.minimum(t_[:, None] + kk[None], n_[:, None] - 1)
P = RF[gi] - RF[fs_ + t_][:, None]; valid = kk[None] <= du_[:, None]; P = (P * valid[..., None]).astype(np.float32); del gi
EXC = np.zeros(N); EXC[rows] = np.where(valid, np.linalg.norm(P, axis=-1), 0).max(1)


def canon(c):
    med = np.array([np.median(EXC[fit][c[fit] == k]) if (c[fit] == k).any() else np.inf for k in range(K)])
    remap = np.empty(K, np.int64); remap[np.argsort(med)] = np.arange(K); return remap[c]


def group_code(X):
    """X [N, 192] (rows outside split 0-7 unused) -> code int8 (split 8 = -1), centroids in canonical order, info"""
    km = KMeans(K, n_init=50, random_state=0, max_iter=300).fit(X[fit]); raw = np.full(N, -1, np.int64); raw[rows] = km.predict(X[rows])
    c = np.full(N, -1, np.int64); c[rows] = canon(np.where(raw >= 0, raw, 0))[rows]
    remap = np.full(K, -1, np.int64)
    for k in range(K):
        u = np.unique(c[rows][raw[rows] == k]); assert len(u) == 1; remap[k] = u[0]
    C = np.zeros_like(km.cluster_centers_); C[remap] = km.cluster_centers_
    X64 = X[rows].astype(np.float64); C64 = C.astype(np.float64)
    d = (X64 ** 2).sum(1)[:, None] - 2 * X64 @ C64.T + (C64 ** 2).sum(1)[None]
    return c.astype(np.int8), dict(centroids=C.astype(np.float32), remap_raw_to_canon=remap, inertia_fit=float(km.inertia_), n_iter=int(km.n_iter_),
                                   G1_ndiff=int((d.argmin(1) != c[rows]).sum()))


def load_m(path):
    a = np.load(path, mmap_mode='r'); assert a.shape == (N, 64) and a.dtype == np.float16
    m = np.zeros((N, 64), np.float32); m[rows] = np.asarray(a[rows], np.float32); m[rows] /= np.linalg.norm(m[rows], axis=1, keepdims=True); return m


if stage == 'repro':
    X = np.concatenate([load_m(VQR_OLD / f'C_s{s}' / 'emb_m.npy') for s in (0, 1, 2)], 1)
    c, inf = group_code(X); old = np.asarray(np.load(OLD_K4, mmap_mode='r')[rows]).astype(np.int64)
    oc = np.load(OLD_CEN)['r0_centroids']
    res = dict(gate='G-K4REPRO', n_rows_split0_7=int(len(rows)), n_diff=int((c[rows].astype(np.int64) != old).sum()), ARI=float(ARI(old, c[rows])),
               centroid_maxabs=float(np.abs(inf['centroids'] - oc).max()), G1_ndiff=inf['G1_ndiff'], old_codes_md5=R.fmd5(OLD_K4), old_centroids_md5=R.fmd5(OLD_CEN))
    res['PASS'] = bool(res['n_diff'] == 0 and res['centroid_maxabs'] < 1e-4 and inf['G1_ndiff'] == 0); res['script_md5'] = R.fmd5(__file__); res['secs'] = round(time.time() - t0, 1)
    R.dump(res, GD / 'G-K4REPRO.json'); R.log('G-K4REPRO', 'PASS' if res['PASS'] else 'FAIL', res); sys.exit(0 if res['PASS'] else 3)

assert stage == 'build'
res = dict(step='r80 steps 3/4/6 + E1-E4', script_md5=R.fmd5(__file__), common_md5=R.fmd5(R.__file__), runs=str(RUNS), recipe='frozen: K 4, M-C, r0 = s0-2')
# ---------------------------------------------------------------- runs
RUNI = {}
for tag in [f'C_s{s}' for s in range(9)] + [f'VQ_c1_K8_s{s}' for s in range(9)]:
    lg = json.load(open(RUNS / tag / 'log.json')); a16 = np.load(RUNS / tag / 'emb_m.npy'); s16 = np.load(RUNS / tag / 'emb_s.npy')
    assert R.amd5(a16) == lg['emb_md5']['m'] and R.amd5(s16) == lg['emb_md5']['s'], tag
    assert not a16[ix['seg_split'] == 8].any() and not s16[ix['seg_split'] == 8].any()
    RUNI[tag] = dict(best_pt_md5=R.fmd5(RUNS / tag / 'best.pt'), log_md5=R.fmd5(RUNS / tag / 'log.json'), best_epoch=lg['best_epoch'], best_sel_acc=lg['best_sel_acc'],
                     epochs_run=lg['epochs_run'], secs=round(lg['secs'], 1), gpu_peak=lg.get('gpu_peak'), din=lg['din'], ctx_md5=lg['ctx_md5'])
res['runs_info'] = RUNI


def norm(x):
    x = x.astype(np.float32); return x / np.linalg.norm(x, axis=1, keepdims=True)


def s4_rows(sp, mo, B=32, n_rep=20, seed=0):                                                  # == vq_common.s4_rows
    n = len(sp); rng = np.random.default_rng(seed); hit = np.zeros(n); cnt = np.zeros(n)
    for _ in range(n_rep):
        perm = rng.permutation(n)
        for b in range(0, n - B + 1, B):
            g = perm[b:b + B]; S = sp[g] @ mo[g].T; hit[g] += (S.argmax(1) == np.arange(B)); cnt[g] += 1
    return np.where(cnt > 0, hit / np.maximum(cnt, 1), np.nan)


BT = SH.Boot(ix['vid'][sel])


def wmean_nan(x):
    ok = np.isfinite(x); W = BT.W[:, ok]; return W @ x[ok] / W.sum(1)


E1 = {}
for meth, pre, old in (('C', 'C_s', (0.409, [0.392, 0.424])), ('VQ_c1_K8', 'VQ_c1_K8_s', (0.398, [0.380, 0.413]))):
    rr = []
    for s in range(9):
        r = RUNS / f'{pre}{s}'; rr.append(s4_rows(norm(np.load(r / 'emb_s.npy')[sel]), norm(np.load(r / 'emb_m.npy')[sel])))
    pts = [float(np.nanmean(x)) for x in rr]; mean = float(np.mean(pts))
    E1[meth] = dict(per_seed=pts, mean=mean, seedavg_rows=SH.summ(wmean_nan(np.mean(rr, 0))), threshold=0.324, PASS=bool(mean >= 0.324),
                    old=dict(mean=old[0], ci95=old[1]), diff_vs_old=mean - old[0], red_flag=bool(mean - old[0] < -0.05))
    R.log('E1', meth, 'mean %.4f' % mean, 'old %.3f' % old[0], 'PASS' if E1[meth]['PASS'] else 'FAIL')
res['E1'] = E1
# ---------------------------------------------------------------- K4 group codes
M = {s: load_m(RUNS / f'C_s{s}' / 'emb_m.npy') for s in range(9)}
codes = {}; cent = {}; ginfo = {}
for g, seeds in GROUPS.items():
    X = np.concatenate([M[s] for s in seeds], 1); c, inf = group_code(X); codes[g] = c
    cent[f'{g}_centroids'] = inf.pop('centroids'); cent[f'{g}_remap_raw_to_canon'] = inf['remap_raw_to_canon']; cent[f'{g}_seeds'] = np.array(seeds)
    inf['remap_raw_to_canon'] = inf['remap_raw_to_canon'].tolist()
    p = OUTC / f'MC_K4_{g}.npy'; np.save(p, c)
    inf.update(path=str(p), file_md5=R.fmd5(p), array_md5=R.amd5(c), usage_fit=SH.health(c[fit].astype(np.int64), K, np.arange(len(fit))),
               usage_sel=SH.health(c[sel].astype(np.int64), K, np.arange(len(sel))), split8_all_minus1=bool((c[ix['seg_split'] == 8] == -1).all()))
    ginfo[g] = inf; R.log('K4', g, 'G1', inf['G1_ndiff'], 'expH fit %.3f min %.4f' % (inf['usage_fit']['perplexity'], inf['usage_fit']['min_share']))
cp = OUTC / _fn('k4_centroids'); np.savez(cp, **cent)
res['K4'] = dict(groups=ginfo, centroids_file=str(cp), centroids_file_md5=R.fmd5(cp))


def pair_ari(arrs, rr):
    v = [float(ARI(x[rr], y[rr])) for x, y in itertools.combinations(arrs, 2)]; return dict(pairs=v, mean=float(np.mean(v)), min=float(np.min(v)))


ca = [codes[g].astype(np.int64) for g in GROUPS]
e2 = dict(ARI_fit=pair_ari(ca, fit), ARI_sel=pair_ari(ca, sel),
          expH_fit={g: ginfo[g]['usage_fit']['perplexity'] for g in GROUPS}, min_share_fit={g: ginfo[g]['usage_fit']['min_share'] for g in GROUPS},
          single_seed_ARI_fit_descriptive=pair_ari([np.r_[KMeans(K, n_init=50, random_state=0, max_iter=300).fit(M[s][fit]).predict(M[s][rows])] for s in range(9)],
                                                   np.searchsorted(rows, fit)), old=dict(ARI_fit=0.879, ARI_sel=0.869, min_share=0.096))
e2['PASS'] = bool(e2['ARI_fit']['mean'] >= 0.80 and e2['ARI_sel']['mean'] >= 0.80 and min(e2['expH_fit'].values()) >= 2.0 and min(e2['min_share_fit'].values()) >= 0.05)
res['E2'] = e2; R.log('E2', 'ARI fit %.4f sel %.4f' % (e2['ARI_fit']['mean'], e2['ARI_sel']['mean']), 'PASS' if e2['PASS'] else 'FAIL')
# ---------------------------------------------------------------- E3 (report only; needs the earlier classes)
new0 = codes['r0'].astype(np.int64)
if HAVE_OLD:
    old0 = np.zeros(N, np.int64) - 1; old0[rows] = np.asarray(np.load(OLD_K4, mmap_mode='r')[rows]).astype(np.int64)
    CM = np.zeros((K, K), np.int64)
    for i in range(K):
        for j in range(K): CM[i, j] = int(((old0[fit] == i) & (new0[fit] == j)).sum())
    ri, cj = linear_sum_assignment(-CM)
    F = R.load_rows_mmap(R.CA / 'f_pa.npy', ix, np.float32)[:, 0]; vad0 = np.zeros(N, bool); vad0[rows] = F[fs_ + t_] > 0.5; del F
    V = np.diff(P, axis=1) * valid[:, 1:, None]; Eax = (V ** 2).sum(1); del V
    net = P[np.arange(len(rows)), du_]; pos = np.searchsorted(rows, fit)


    def interp(c):
        out = []
        for k in range(K):
            m = c[fit] == k; mm = pos[m]; Ea = Eax[mm].sum(0); Ea = Ea / Ea.sum()
            out.append(dict(code=k, share_fit=float(m.mean()), share_sel=float((c[sel] == k).mean()), vad_start=float(vad0[fit][m].mean()),
                            dur_med=float(np.median(ix['dur'][fit][m])), exc_res_med=float(np.median(EXC[fit][m])),
                            axis_share_pitch=float(Ea[0]), axis_share_yaw=float(Ea[1]), axis_share_roll=float(Ea[2]),
                            net_res_mean_pitch=float(net[mm, 0].mean()), net_res_mean_yaw=float(net[mm, 1].mean()), net_res_mean_roll=float(net[mm, 2].mean())))
        return out


    e3 = dict(ARI_new_r0_vs_old_r0_fit=float(ARI(old0[fit], new0[fit])), ARI_new_r0_vs_old_r0_sel=float(ARI(old0[sel], new0[sel])),
              confusion_fit_rows_old_cols_new=CM.tolist(), hungarian_old_to_new={int(i): int(j) for i, j in zip(ri, cj)},
              matched_agreement_fit=float(CM[ri, cj].sum() / CM.sum()), interp_new_r0=interp(new0), interp_old_r0=interp(old0),
              rule='report only (DECISIONS 2.2); >= 0.80 -> old class description may be kept, else rewrite from the new table')
    res['E3'] = e3; R.log('E3 ARI new vs old (fit) %.4f matched agreement %.4f' % (e3['ARI_new_r0_vs_old_r0_fit'], e3['matched_agreement_fit']))
else:
    old0 = None; res['E3'] = dict(skipped=f'earlier K4 classes not given or missing ({OLD_K4})'); R.log('E3 skipped: earlier K4 classes not given or missing', OLD_K4)
# ---------------------------------------------------------------- e_m tables (step 4)
EM = np.zeros((N, 192), np.float32)
for g in range(3): EM[rows, 64 * g:64 * (g + 1)] = load_m(RUNS / f'VQ_c1_K8_s{g}' / 'emb_m.npy')[rows]
np.save(FE / _fn('motion_emb'), EM); RW = np.zeros(N, bool); RW[rows] = True
np.save(FE / _fn('motion_target'), EM); np.save(FE / _fn('motion_target_rows'), RW)
res['e_m'] = dict(em_seg=str(FE / _fn('motion_emb')), em_seg_md5=R.fmd5(FE / _fn('motion_emb')), e_m_target_md5=R.fmd5(FE / _fn('motion_target')), e_m_target_rows_md5=R.fmd5(FE / _fn('motion_target_rows')),
                  n_rows=int(RW.sum()), split8_rows_zero=bool(not EM[ix['seg_split'] == 8].any()),
                  note='e_m_target == em_seg (split 8 rows already 0); p3_feats recompute check in r80_es.py (G-EMT80)')
# ---------------------------------------------------------------- legal mask (step 6) + E4
cnt = np.zeros((K, 5), np.int64)
bk = ix['bk'][fit]; assert (bk >= 0).all() and bk.max() < 5
for d in range(K):
    for b in range(5): cnt[d, b] = int(((new0[fit] == d) & (bk == b)).sum())
lg = cnt > 0; np.save(OUTC / _fn('legal_mask'), lg)
e4 = dict(legal_mask=lg.astype(int).tolist(), counts=cnt.tolist(), n_legal=int(lg.sum()), per_class_legal=lg.sum(1).tolist(),
          red_flag=bool((lg.sum(1) < 2).any()), file=str(OUTC / _fn('legal_mask')), md5=R.fmd5(OUTC / _fn('legal_mask')),
          note='G4LIB fallback / illegal-cell counts belong to step 11 (not in this run)')
if HAVE_OLD_LG and old0 is not None:
    old_lg = np.load(OLD_LG)
    cnt_old = np.zeros((K, 5), np.int64)
    for d in range(K):
        for b in range(5): cnt_old[d, b] = int(((old0[fit] == d) & (bk == b)).sum())
    e4.update(old_n_legal=int(old_lg.sum()), old_legal_mask=old_lg.astype(int).tolist(), recompute_old_mask_from_old_codes_equal=bool(np.array_equal(cnt_old > 0, old_lg)))
else:
    e4['old_skipped'] = 'earlier classes or legal mask not given or missing'; R.log('E4: comparison with the earlier legal mask skipped (not given or missing)')
res['E4'] = e4; R.log('E4 legal', e4['n_legal'], '/ 20 (old', e4.get('old_n_legal'), ') per class', e4['per_class_legal'])
res['secs'] = round(time.time() - t0, 1)
res['STOP'] = not (E1['C']['PASS'] and E1['VQ_c1_K8']['PASS'] and e2['PASS'])
R.dump(SH.jsonable(res), GD / 'K4_E1_E4.json'); R.log('written', 'STOP' if res['STOP'] else 'ok')
sys.exit(3 if res['STOP'] else 0)
