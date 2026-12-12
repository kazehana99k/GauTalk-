#!/usr/bin/env python3
"""r80 step 2: SG-K2 contrastive encoders retrained on the Qwen-free context.
Copy of the original encoder-training script; the training statements (seeds, optimiser, warm-up, VQ init / EMA, early stopping on split-7 retrieval,
patience 8, max 60 epochs, bf16 autocast) are verbatim.  Changes:
  * tables: R80Tables (subclass of SM.Tables without its __init__): ctx from --ctx (width --din), rf = sg/sgk2/resid/tables/rf.npy, both full-length
    with split-8 rows zero and never read; segment index from ob_base_r1/cache via r80_common.ref_index (global row numbers unchanged, so fit /
    sel / permutations are the original ones); sd_p / sd_v from rf_sd.npz, log-dur stats over split 0-6 segments (sgk_build definition);
  * model: SGK2N = vq_model.SGK2 with the speech-branch input width as a parameter (same parameter creation order);
  * embeddings (emb_m / emb_s / code) are computed for split 0-7 rows only; stored full length (61,353) with split-8 rows = 0 (rows mask rows07.npy);
  * outputs under --runs (default D80/sgk2/runs/<tag>); log.json also records GPU peak memory and the ctx file md5.
usage: r80_sgk.py --method C --seeds 0-8 | --method VQ --cfg c1 --K 8 --seeds 0-8   [--ctx PATH --din 142|158 --runs DIR --max-ep N]"""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repo root (gtlib)
import sys, json, time, argparse, math, copy
from pathlib import Path
from gtlib.r80 import r80_common as R
import numpy as np
import torch                                                                                 # noqa: E402
from gtlib.r80 import r80_model as M80                                                                      # noqa: E402
VM = M80.VM; SM = M80.SM; R80Tables = M80.R80Tables; SGK2N = M80.SGK2N
CFG = {'c1': dict(beta=0.25, decay=0.99), 'c2': dict(beta=1.0, decay=0.99), 'c3': dict(beta=4.0, decay=0.99), 'c4': dict(beta=1.0, decay=0.999)}
WQ, VQ_START, N_INIT, BEST_MIN_EP = 1.0, 200, 4096, 3
ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument('--method', required=True, choices=['C', 'VQ'], help='C = continuous encoder pair; VQ = vector-quantised motion branch')
ap.add_argument('--cfg', default=None, choices=list(CFG), help='VQ configuration')
ap.add_argument('--K', type=int, default=0, help='VQ codebook size'); ap.add_argument('--seeds', default='0-8', help='seed range a-b')
ap.add_argument('--max-ep', type=int, default=60, help='maximum epochs'); ap.add_argument('--patience', type=int, default=8, help='early-stopping patience (epochs)')
ap.add_argument('--ctx', default=str(R.D80 / 'tables/ctx142.npy'), help='context table'); ap.add_argument('--din', type=int, default=142, help='context width')
ap.add_argument('--runs', '--out', dest='runs', default=str(R.D80 / 'sgk2/runs'), help='output directory, one sub-directory per encoder')
ap.add_argument('--device', default='cuda', help='torch device (default cuda; cpu works but is slow)')
R.add_input_args(ap)
a = ap.parse_args(); R.set_inputs(a); DEV = a.device
if a.method == 'VQ': assert a.cfg in CFG and a.K in (8, 12, 16)
lo, hi = map(int, a.seeds.split('-')) if '-' in a.seeds else (int(a.seeds), int(a.seeds)); SEEDS = list(range(lo, hi + 1))
t00 = time.time()


def full(arr, rows, n=R.NSEG_ALL):
    out = np.zeros((n,) + arr.shape[1:], arr.dtype); out[rows] = arr; return out


if __name__ == '__main__':
    T = R80Tables(DEV, a.ctx, a.din); split = T.split
    fit = np.flatnonzero(split <= 6); sel = np.flatnonzero(split == 7); rows07 = np.flatnonzero(split <= 7)
    RUNS = Path(a.runs); RUNS.mkdir(parents=True, exist_ok=True); np.save(RUNS / 'rows07.npy', rows07)
    ctx_md5 = R.fmd5(a.ctx)


def run(seed):
    tag = f'C_s{seed}' if a.method == 'C' else f'VQ_{a.cfg}_K{a.K}_s{seed}'
    OUT = RUNS / tag
    if (OUT / 'log.json').exists(): print('skip (done)', tag, flush=True); return
    OUT.mkdir(parents=True, exist_ok=True)
    if DEV.startswith('cuda'): torch.cuda.reset_peak_memory_stats()
    t0 = time.time(); log = lambda *x: print('%6.0fs' % (time.time() - t0), tag, *x, flush=True)
    torch.manual_seed(seed); np.random.seed(seed); rng = np.random.default_rng(seed); gen = torch.Generator().manual_seed(1000 + seed)
    hp = CFG[a.cfg] if a.method == 'VQ' else {}
    model = SGK2N(a.K if a.method == 'VQ' else 0, decay=hp.get('decay', 0.99), din=a.din).to(DEV)
    enc = [p for n, p in model.named_parameters() if not n.startswith('logit_scale')]
    tau_p = [p for n, p in model.named_parameters() if n.startswith('logit_scale')]
    opt = torch.optim.AdamW([dict(params=enc, lr=3e-4, weight_decay=0.01), dict(params=tau_p, lr=3e-4, weight_decay=0.0)], betas=(0.9, 0.98))
    base_lr = [g['lr'] for g in opt.param_groups]
    steps_ep = len(fit) // VM.BS; WARM = 200
    hist = []; best = (-1.0, 0, None); step = 0
    max_ep = a.max_ep
    for ep in range(max_ep):
        model.train(); perm = rng.permutation(fit); tl = np.zeros(5)
        for b in range(steps_ep):
            if a.method == 'VQ' and step == VQ_START:
                ii = torch.as_tensor(rng.choice(fit, N_INIT, replace=False), device=DEV)
                model.eval()
                with torch.no_grad(): m0 = model.em(T, ii)
                model.vq.init_codebook(m0, gen); model.train(); log('VQ init at step', step, 'shares', (model.vq.N / VM.BS).cpu().numpy().round(3).tolist())
            idx = torch.as_tensor(perm[b * VM.BS:(b + 1) * VM.BS], device=DEV)
            for g, lr in zip(opt.param_groups, base_lr): g['lr'] = lr * min(1.0, (step + 1) / WARM)
            m = model.em(T, idx); s = model.es(T, idx); mask = SM.neg_mask(T, idx, 'X')
            nce = SM.infonce(s, m, model.scale(), mask); loss = nce; nq = torch.zeros(()); cm = torch.zeros(())
            if a.method == 'VQ' and bool(model.vq.on):
                z, k, cm = model.vq.quantize(m); nq = SM.infonce(s, z, model.scale(True), mask)
                loss = nce + WQ * nq + hp['beta'] * cm
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
            if a.method == 'VQ' and bool(model.vq.on): model.vq.ema_update(m, k, gen)
            tl += [nce.item(), float(nq), float(cm), loss.item(), 1]
        Ms, Ss, Cs = VM.embed_all(model, T, sel); acc = SM.retrieval_acc(Ss, Ms)
        h = dict(ep=ep + 1, nce=tl[0] / tl[4], nce_q=tl[1] / tl[4], commit=tl[2] / tl[4], loss=tl[3] / tl[4], tau=model.tau(), sel_acc=acc, secs=time.time() - t0)
        if a.method == 'VQ':
            h['tau_q'] = model.tau(True); h['restarts'] = int(model.vq.n_restart)
            if bool(model.vq.on):
                p = np.bincount(Cs, minlength=a.K) / len(Cs); nz = p[p > 0]; h['sel_code_perplexity'] = float(np.exp(-(nz * np.log(nz)).sum()))
                h['sel_cos_to_code'] = float((Ms * model.vq.E.cpu().numpy()[Cs]).sum(1).mean())
        hist.append(h); log(json.dumps({k_: (round(v, 4) if isinstance(v, float) else v) for k_, v in h.items()}))
        eligible = a.method == 'C' or (ep + 1 >= BEST_MIN_EP and bool(model.vq.on))
        if eligible and acc > best[0]: best = (acc, ep + 1, copy.deepcopy(model.state_dict()))
        elif eligible and ep + 1 - best[1] >= a.patience: break
    if best[2] is None: best = (float('nan'), len(hist), copy.deepcopy(model.state_dict()))     # only possible with --max-ep < BEST_MIN_EP (gate runs)
    model.load_state_dict(best[2]); torch.save(best[2], OUT / 'best.pt')
    M, S, C = VM.embed_all(model, T, rows07)
    Mf, Sf = full(M.astype(np.float16), rows07), full(S.astype(np.float16), rows07)
    np.save(OUT / 'emb_m.npy', Mf); np.save(OUT / 'emb_s.npy', Sf)
    res = dict(plan='r80_noqwen/PLAN_C3_zh.md', script_md5=R.fmd5(__file__), common_md5=R.fmd5(R.__file__), vq_model_md5=R.fmd5(VM.__file__),
               sgk_model_md5=R.fmd5(SM.__file__), ctx=a.ctx, ctx_md5=ctx_md5, din=a.din, rf=str(R.TAB_OLD / 'rf.npy'), scalars=T.scalars, amp_bf16=VM.AMP,
               method=a.method, cfg=a.cfg, hp=hp, w_q=WQ if a.method == 'VQ' else None, K=a.K, seed=seed, tag=tag,
               best_epoch=best[1], best_sel_acc=best[0], recheck_sel_acc=SM.retrieval_acc(S[np.searchsorted(rows07, sel)], M[np.searchsorted(rows07, sel)]),
               epochs_run=len(hist), hist=hist, tau=model.tau(), secs=time.time() - t0, gpu_peak=R.gpu_peak(),
               rows='split 0-7 (rows07.npy); split-8 rows of emb_* are 0 and were never computed',
               emb_md5=dict(m=R.amd5(Mf), s=R.amd5(Sf)))
    if a.method == 'VQ':
        Cf = np.full(R.NSEG_ALL, -1, np.int8); Cf[rows07] = C.astype(np.int8); np.save(OUT / 'code.npy', Cf)
        np.save(OUT / 'codebook.npy', model.vq.E.cpu().numpy().astype(np.float32))
        Cfit = Cf[fit].astype(np.int64); pf = np.bincount(Cfit, minlength=a.K) / len(fit); nz = pf[pf > 0]
        res.update(tau_q=model.tau(True), restarts_total=int(model.vq.n_restart), code_md5=R.amd5(Cf), fit_code_perplexity=float(np.exp(-(nz * np.log(nz)).sum())),
                   fit_code_shares=pf.round(4).tolist(), fit_cos_to_code=float((Mf[fit].astype(np.float32) * model.vq.E.cpu().numpy()[Cfit]).sum(1).mean()))
    json.dump(res, open(OUT / 'log.json', 'w'), indent=1)
    log('DONE best ep', best[1], 'sel acc %.4f' % best[0], 'recheck %.4f' % res['recheck_sel_acc'], 'gpu', res['gpu_peak'])


if __name__ == '__main__':
    for sd in SEEDS:
        run(sd)
    print('ALL DONE %.0fs' % (time.time() - t00), flush=True)
