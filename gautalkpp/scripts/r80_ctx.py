#!/usr/bin/env python3
"""r80 step 1: reference-speaker speech-context table without Qwen.  CPU.
Statements of the original context-table build, restricted to split 0-7 frames (split filter before any data column; split-8 rows stay 0):
  hub128 | pa3 | ev_z6 | lex4 (OC.span_flags rule) | [qwenPCA16 only with --qwen on] | presence1 (word prob >= 0.5 and lexicon token)
standardised on split 0-6 frames (mean / std, keep = std > 1e-6), float16.
  --qwen off  (the pipeline): 142 columns -> D80/tables/ctx142.npy, ref142.npz (ctx_cm / ctx_cs / ctx_keep), ctx142.json
  --qwen on   (gate G-CTX80 only): 158 columns exactly as sgk_build -> D80/gate/ctx158_qon.npy (compared with the old table by the gate)"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repo root (gtlib)
from gtlib import paths as _gtpaths
import sys, argparse, time
from pathlib import Path
from gtlib.r80 import r80_common as R
import numpy as np
from gtlib.ob import obr_common as OC                                                                      # noqa: E402
import pickle                                                                                # noqa: E402
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--qwen', required=True, choices=['on', 'off'], help='off = without the sentence-model columns (142-column tables); on = with them')
ap.add_argument('--out', default=None, help='output directory (default <runtime_root>/r80_noqwen/tables for --qwen off, .../gate for --qwen on)')
R.add_input_args(ap, resid=False)
ap.add_argument('--text_pca', default=str(R.J / 'sg/harness/feats' / _gtpaths.fname('text_pca')),
                help='--qwen on only: PCA of the sentence-model word features (mu / pc); external input from the earlier pipeline (default <data_root>/sg/harness/feats/<text_pca>)')
ap.add_argument('--qwen_dir', default=None,
                help='--qwen on only: per-unit sentence-model word features <unit>.npz; external input (default <work_root>/.scratch_r91/m13/qwen)')
ap.add_argument('--device', default='cpu', help='accepted for a uniform command line; this step runs on the CPU only')
A = ap.parse_args(); R.set_inputs(A)
t0 = time.time(); ix = R.ref_index(); Nf = R.NF_ALL
meta = pickle.load(open(R.CA / 'meta.pkl', 'rb'))
spans = [j for j in ix['ok_spans']]                                                          # split 0-7 spans (file order)
rows = np.concatenate([np.arange(ix['fstart'][j], ix['fstart'][j] + ix['n'][j]) for j in spans]); assert (np.diff(rows) > 0).all()
fsplit = ix['frame_split'][rows]; ffit = fsplit <= 6
R.log('split 0-7 spans', len(spans), 'frames', len(rows), 'fit frames', int(ffit.sum()))
F = {k: np.load(R.CA / f'f_{k}.npy', mmap_mode='r') for k in ('hub', 'pa', 'ev')}


def take(k):
    return np.concatenate([np.asarray(F[k][ix['fstart'][j]:ix['fstart'][j] + ix['n'][j]], np.float32) for j in spans])


hub = take('hub'); pa = take('pa')
evz = (take('ev') - np.asarray(meta['ev_mu'], np.float32)) / np.asarray(meta['ev_sd'], np.float32)
# unit lengths (OC.unit_lengths over the split 0-7 spans; a unit lies in exactly one split)
L = {}
for j in spans: u = ix['unit'][j]; L[u] = max(L.get(u, 0), int(ix['a'][j] + ix['n'][j]))
for u in list(L): L[u] = max(L[u], max([int(round(w['off_s'] * OC.FPS)) + 1 for w in OC.unit_words(u)] or [0]))
FT = {u: OC.unit_flag_track(u, L[u]) for u in L}                                                    # == OC.span_flags(placebo=False) per unit
lex = np.concatenate([FT[ix['unit'][j]][ix['a'][j]:ix['a'][j] + ix['n'][j]].astype(np.float32) for j in spans]); assert lex.shape == (len(rows), 4)
R.log('hub/pa/ev/lex')
if A.qwen == 'on':
    Q = np.load(A.text_pca); qmu, qpc = Q['mu'].astype(np.float64), Q['pc'].astype(np.float64)
    QW = Path(A.qwen_dir or _gtpaths.src('HDD/.scratch_r91/m13/qwen'))
qtrack = {}
for u in sorted(L):                                                                          # presence column 16 = word rule
    W = OC.unit_words(u); T = np.zeros((L[u], 17), np.float32)
    if A.qwen == 'on':
        z = np.load(QW / f'{u}.npz'); qw = [str(w) for w in z['word']]; sw = [w['word'] for w in W]
        assert len(qw) == len(sw) and all(a.strip() == b.strip() for a, b in zip(qw, sw)), u
        proj = ((z['feat'].astype(np.float64) - qmu) @ qpc).astype(np.float32)
    for i, w in enumerate(W):
        if w['prob'] < 0.5 or not w['tok']: continue
        s = int(round(w['on_s'] * OC.FPS)); e = max(int(round(w['off_s'] * OC.FPS)), s + 1)
        if A.qwen == 'on': T[max(s, 0):min(e, L[u]), :16] = proj[i]
        T[max(s, 0):min(e, L[u]), 16] = 1.0
    qtrack[u] = T
qwf = np.concatenate([qtrack[ix['unit'][j]][ix['a'][j]:ix['a'][j] + ix['n'][j]] for j in spans], 0); del qtrack
if A.qwen == 'on':
    CTX = np.concatenate([hub, pa, evz, lex, qwf], 1); W_ = 158
else:
    CTX = np.concatenate([hub, pa, evz, lex, qwf[:, 16:17]], 1); W_ = 142
del hub, qwf
assert CTX.shape == (len(rows), W_) and np.isfinite(CTX).all()
cm = CTX[ffit].mean(0); cs = CTX[ffit].std(0); keep = cs > 1e-6
Z = np.zeros_like(CTX); Z[:, keep] = (CTX[:, keep] - cm[keep]) / cs[keep]; del CTX
Z = Z.astype(np.float16)
out_dir = Path(A.out) if A.out else R.D80 / ('tables' if A.qwen == 'off' else 'gate'); out_dir.mkdir(parents=True, exist_ok=True)
name = 'ctx142.npy' if A.qwen == 'off' else 'ctx158_qon.npy'
full = np.lib.format.open_memmap(out_dir / (name + '.tmp.npy'), 'w+', np.float16, (Nf, W_)); full[:] = 0; full[rows] = Z; full.flush(); del full
import os                                                                                    # noqa: E402
os.replace(out_dir / (name + '.tmp.npy'), out_dir / name)
fmask = np.zeros(Nf, bool); fmask[rows] = True
info = dict(step='r80 step 1 ctx', qwen=A.qwen, width=W_, cols=(dict(hub=[0, 128], pa=[128, 131], ev=[131, 137], lex=[137, 141], presence=[141, 142]) if W_ == 142 else
                                                    dict(hub=[0, 128], pa=[128, 131], ev=[131, 137], lex=[137, 141], qwen=[141, 157], presence=[157, 158])),
            n_rows_split0_7=int(len(rows)), n_fit_frames=int(ffit.sum()), split8_rows='zero, never read', const_cols=int((~keep).sum()),
            max_abs_z=float(np.abs(Z.astype(np.float32)).max()), file=str(out_dir / name), md5=R.fmd5(out_dir / name), array_md5_rows=R.amd5(Z),
            script_md5=R.fmd5(__file__), common_md5=R.fmd5(R.__file__), secs=round(time.time() - t0, 1))
if A.qwen == 'off':
    np.save(out_dir / 'ctx_rows.npy', fmask); info['rows_file_md5'] = R.fmd5(out_dir / 'ctx_rows.npy')
    np.savez(out_dir / 'ref142.npz', ctx_cm=cm, ctx_cs=cs, ctx_keep=keep, n_frames=int(ffit.sum())); info['ref142_md5'] = R.fmd5(out_dir / 'ref142.npz')
R.dump(info, out_dir / name.replace('.npy', '.json')); R.log('done', info)
