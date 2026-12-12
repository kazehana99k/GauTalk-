#!/usr/bin/env python3
"""r80 step 5: reference-speaker e_s frames from the new VQ_c1_K8 s0-2 speech branches on ctx142 + recompute gates.  GPU.
Statements of the original build (frame version of Tables.speech + SGK2.es, bf16 autocast, float normalise, float16), restricted
to split 0-7 frames (split-8 rows of speech_frames.npy stay 0, never computed); width 158 -> 142.
  G-FEAT80 (a) e_s at every split 0-7 segment start vs the run's emb_s: min cos >= --feat_cos_min (0.999) per encoder;
  G-EMT80  (p3_feats rule) e_m recomputed with the 3 new motion encoders on every split 0-7 segment vs motion_emb.npy: cos >= --emt_cos_min (0.9999)
           per 64-d block.  Both check that the tables and the checkpoints come from the same training run.  Encoders trained on another kind of
           device than this check runs on (GPU bf16 vs CPU fp32) give a cosine of about 0.9998: use --emt_cos_min 0.999 then.
-> D80/feats/speech_frames.npy [1,253,655, 192] float16, gates/G-FEAT80.json, gates/G-EMT80.json"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repo root (gtlib)
import sys, time
from gtlib import paths as _gtpaths                                         # noqa: E402,F401  (takes the root options off argv)
import argparse as _ap                                                       # noqa: E402
_AP = _ap.ArgumentParser(description=__doc__, formatter_class=_ap.RawDescriptionHelpFormatter)
_AP.add_argument('--out', default=None, help='directory for speech_frames (default <runtime_root>/r80_noqwen/feats)')
_AP.add_argument('--feats', default=None, help='feature directory holding motion_emb, written by r80_k4.py build --feats_out (default <runtime_root>/r80_noqwen/feats)')
_AP.add_argument('--gate_dir', default=None, help='directory of the G-FEAT80 / G-EMT80 records (default <data_root>/r80_noqwen/gates)')
_AP.add_argument('--device', default='cuda', help='torch device (default cuda)')
_AP.add_argument('--runs', default=None, help='encoder runs written by r80_sgk.py (VQ_c1_K8_s0-2/best.pt, emb_m.npy, emb_s.npy) (default <runtime_root>/r80_noqwen/sgk2/runs)')
_AP.add_argument('--ctx', default=None, help='context table written by r80_ctx.py --qwen off (default <runtime_root>/r80_noqwen/tables/ctx142.npy)')
from gtlib.r80 import r80_common as R
_AP.add_argument('--feat_cos_min', type=float, default=0.999, help='G-FEAT80 threshold: minimum cosine per encoder (default 0.999)')
_AP.add_argument('--emt_cos_min', type=float, default=0.9999, help='G-EMT80 threshold: minimum cosine per 64-d block (default 0.9999); encoders trained on '
                 'another kind of device (GPU bf16 vs CPU fp32) give about 0.9998: use 0.999 then')
R.add_input_args(_AP)
A = _AP.parse_args(); R.set_inputs(A)
from pathlib import Path
import numpy as np
from gtlib import heldout as _HO
from gtlib.paths import fname as _fn
from gtlib.r80 import r80_model as K                                                                         # noqa: E402
import torch                                                                                  # noqa: E402
VM = K.VM; SM = K.SM; DEV = A.device; t0 = time.time()
ix = R.ref_index(); rows07 = ix['rows07']; RUNS = Path(A.runs) if A.runs else R.D80 / 'sgk2/runs'; FE = Path(A.feats) if A.feats else R.D80 / 'feats'
OUT = Path(A.out) if A.out else FE; GD = Path(A.gate_dir) if A.gate_dir else R.G80; _gtpaths.mkdir(OUT)
CTX = Path(A.ctx) if A.ctx else R.D80 / 'tables/ctx142.npy'
TAGS = ('VQ_c1_K8_s0', 'VQ_c1_K8_s1', 'VQ_c1_K8_s2')
if DEV.startswith('cuda'): torch.cuda.reset_peak_memory_stats()
ctx_np = R.load_rows_mmap(CTX, ix); assert ctx_np.shape == (R.NF_ALL, 142)
ctx = torch.as_tensor(ctx_np, device=DEV); del ctx_np
fs = ix['fstart']; nn_ = ix['n']; span_of = np.repeat(np.arange(len(nn_)), nn_); t_of = np.arange(R.NF_ALL) - fs[span_of]
frows = np.concatenate([np.arange(a, b) for a, b in R.frame_ranges(ix)])
soff = torch.as_tensor(SM.SOFF, device=DEV)
fs_t = torch.as_tensor(fs[span_of], device=DEV); n_t = torch.as_tensor(nn_[span_of], device=DEV); tt = torch.as_tensor(t_of, device=DEV)
res = dict(script_md5=R.fmd5(__file__), common_md5=R.fmd5(R.__file__), ctx_md5=R.fmd5(CTX), encoders={}, n_frames_split0_7=int(len(frows)))


def load_enc(tag):
    p = RUNS / tag / 'best.pt'; m = K.SGK2N(K=8, din=142).to(DEV); m.load_state_dict(torch.load(p, map_location=DEV)); m.eval()
    res['encoders'][tag] = dict(ckpt_md5=R.fmd5(p), emb_m_md5=R.fmd5(RUNS / tag / 'emb_m.npy'), emb_s_md5=R.fmd5(RUNS / tag / 'emb_s.npy')); return m


@torch.no_grad()
def es_frames(model, r):
    t = tt[r, None]; n = n_t[r, None]; f0 = fs_t[r, None]
    pos = t + soff[None]; valid = (pos >= 0) & (pos < n)
    x = ctx[f0 + pos.clamp(min=0).minimum(n - 1)].float().clamp(-SM.CLAMP, SM.CLAMP) * valid[..., None]
    with torch.autocast(DEV.split(':')[0], dtype=torch.bfloat16, enabled=VM.AMP): s = model.sp(x, ~valid)
    return torch.nn.functional.normalize(s.float(), dim=-1)


tmp = OUT / 'es_frames.tmp.npy'
out = np.lib.format.open_memmap(tmp, 'w+', np.float16, (R.NF_ALL, 192)); out[:] = 0
BS = 4096
for g, tag in enumerate(TAGS):
    m = load_enc(tag); t1 = time.time()
    for a in range(0, len(frows), BS):
        rr = frows[a:a + BS]; out[rr, 64 * g:64 * (g + 1)] = es_frames(m, torch.as_tensor(rr, device=DEV)).cpu().numpy().astype(np.float16)
    R.log(tag, 'e_s frames %.0fs' % (time.time() - t1)); del m
    if DEV.startswith('cuda'): torch.cuda.empty_cache()
out.flush(); del out
import os                                                                                     # noqa: E402
os.replace(tmp, OUT / _fn('speech_frames')); ES = np.load(OUT / _fn('speech_frames'), mmap_mode='r')
# ---- G-FEAT80 (a)
gi = ix['fs'][rows07] + ix['t'][rows07]; ga = {}
for g, tag in enumerate(TAGS):
    ref = np.load(RUNS / tag / 'emb_s.npy')[rows07].astype(np.float32); ref /= np.linalg.norm(ref, axis=1, keepdims=True)
    mine = np.asarray(ES[gi, 64 * g:64 * (g + 1)], np.float32); mine /= np.linalg.norm(mine, axis=1, keepdims=True); cs = (mine * ref).sum(1)
    ga[tag] = dict(n=int(len(rows07)), cos_min=float(cs.min()), cos_mean=float(cs.mean()), maxabs=float(np.abs(mine - ref).max()))
s8 = np.concatenate([np.arange(a, b) for a, b in R.frame_ranges(ix, (8,))])
zero8 = bool(not np.asarray(ES[s8]).any())
gf = dict(gate='G-FEAT80', cos_min_threshold=A.feat_cos_min, es_vs_emb_s=ga, split8_rows_zero=zero8, es_frames_md5=R.fmd5(OUT / _fn('speech_frames')), PASS=bool(all(v['cos_min'] >= A.feat_cos_min for v in ga.values()) and zero8))
R.log('G-FEAT80', gf)
# ---- G-EMT80 (p3_feats recompute rule)
T = K.R80Tables(DEV, str(CTX), 142); EM = _HO.load_per_segment(_HO.register(FE / _fn('motion_emb'))); REC = np.zeros((len(rows07), 192), np.float32)
for g, tag in enumerate(TAGS):
    m = load_enc(tag)
    with torch.no_grad():
        for a in range(0, len(rows07), 2048):
            REC[a:a + 2048, 64 * g:64 * (g + 1)] = m.em(T, torch.as_tensor(rows07[a:a + 2048], device=DEV)).cpu().numpy()
    del m
blk = {}
for g in range(3):
    a_ = REC[:, 64 * g:64 * (g + 1)].astype(np.float64); b_ = EM[rows07, 64 * g:64 * (g + 1)].astype(np.float64)
    cs = (a_ * b_).sum(1) / (np.linalg.norm(a_, axis=1) * np.linalg.norm(b_, axis=1)); blk[f'block{g}'] = dict(cos_min=float(cs.min()), cos_mean=float(cs.mean()))
ge = dict(gate='G-EMT80', recompute_vs_em_seg=blk, rule=f'cos >= {A.emt_cos_min} on every 64-d block of every split 0-7 segment (p3_feats)', cos_min_threshold=A.emt_cos_min,
          PASS=bool(all(v['cos_min'] >= A.emt_cos_min for v in blk.values())))
res['gpu_peak'] = R.gpu_peak(); res['secs'] = round(time.time() - t0, 1)
gf.update(res); ge.update(dict(script_md5=res['script_md5'], gpu_peak=res['gpu_peak']))
R.dump(gf, GD / 'G-FEAT80.json'); R.dump(ge, GD / 'G-EMT80.json'); R.log('G-EMT80', ge)
if not ge['PASS']: R.log(f'G-EMT80 not passed (--emt_cos_min {A.emt_cos_min}). If the encoders were trained on another kind of device than this check '
                         'runs on (e.g. trained on the GPU in bf16, checked on the CPU in fp32), the cosine is about 0.9998: rerun with --emt_cos_min 0.999')
if not gf['PASS']: R.log(f'G-FEAT80 not passed (--feat_cos_min {A.feat_cos_min})')
sys.exit(0 if (gf['PASS'] and ge['PASS']) else 3)
