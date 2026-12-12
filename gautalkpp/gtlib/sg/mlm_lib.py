#!/usr/bin/env python3
"""STEP P3-BUILD-B: masked segment modelling (BERT-style) building blocks for arm 4 G-EMB-MLM.
Model = p3lib GenModel3 with the G-EMB configuration (backbone 'tf' = V5 TfBackbone, used non-causally here) + pretraining-only MLMAux ([MASK] vector,
e_hat auxiliary head).  Token layout = the autoregressive layout of GenModel3: position i input = motion part (class / bk / bl / fine embeddings of
segment i-1) + context part (e_state(state at the start of segment i) + e_hub(HuBERT window)); the output at position i predicts segment i.
  masking segment i  -> the motion part of position i+1 is replaced by the [MASK] vector (i = 15: segment 15 is not in the window anyway)
  absolute head state -> the dev columns (8) of the state are 0 at EVERY position (dev at j accumulates the displacements of all earlier segments,
                         so it would reveal masked segments)
  speech context     -> hub, pa, ev, x3 kept at every position (= full speech context); e_s via E_s on every head input (as autoregressive)
  semantics          -> z = sem_enc(window) per position -> Sf -> head input hh (the same entry as autoregressive); semantic null per window
  nulls              -> speech null (hub -> null_sp, pa / ev / x3 -> 0, e_s -> 0) per window on the global RNG; semantic null per window on model.aux()
  targets (masked positions only): class = h_dir(hh) (base GenModel module, unused by the bottleneck class head); bk, bl, fine (MDN), brow, dur, blink
                         = GenModel3.heads_nll (in-segment teacher forcing as autoregressive); e_hat = blocknorm(aux.eh(hh)) InfoNCE vs e_m_target
Init file for fine-tuning = every GenModel3 key except the modules the pretraining does not train: EXCLUDE prefixes."""
import numpy as np
import torch, torch.nn as nn
from gtlib.core import p3_common as P3                                                                     # noqa: E402  (p3lib on sys.path, set by the caller)
from gtlib.core import p3_model as PM                                                                      # noqa: E402
C = P3.C; CTX = C.M.CTX; DEV = PM.DEV
EXCLUDE = ('cb_', 'eh_', 'Sc.', 'Se.', 'h_dir.')                                           # not trained by the pretraining -> not in the init file
NMASK = (3, 4, 5, 6)                                                                       # 16 tokens: 18.75 % .. 37.5 % (inside 15-40 %)
VAL_MASK_SEED = 20261007; TRAIN_MASK_OFFSET = 1301


def gemb_cfg(K, tau=0.1, p_null=0.15, p_sem=0.20):
    """non-compat cfg (G-EMB)"""
    return dict(ncls=K, emb=True, sem=True, poe=False, null_x3=True, backbone='tf', emb_tau=tau, p_null=p_null, p_sem=p_sem, d_proj=4, st_hidden=32)


class MLMAux(nn.Module):
    def __init__(self, d=192):
        super().__init__(); self.mask = nn.Parameter(torch.randn(d) * 0.02); self.eh = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, PM.NES))


def make_aux(d=192):
    """created under a saved / restored CPU RNG state (the GenModel3 init is not disturbed)"""
    st = torch.get_rng_state(); a = MLMAux(d); torch.set_rng_state(st); return a


def draw_masks(n, gen, nmask=NMASK):
    """bool [n, 16]: per window k ~ uniform(nmask) positions, uniform without replacement (CPU generator)"""
    rk = torch.rand(n, CTX, generator=gen).argsort(1).argsort(1)
    k = torch.as_tensor(nmask)[torch.randint(0, len(nmask), (n,), generator=gen)]
    return rk < k[:, None]


def val_masks(n):
    return draw_masks(n, torch.Generator(device='cpu').manual_seed(VAL_MASK_SEED))


def forward(model, aux, bank, T, starts, masks, BM_t, nw=None, sw=None, hide_next_ctx=False):
    """masks bool [B, 16] (device); nw / sw per-window speech / semantic null bool [B] or None; hide_next_ctx (diagnostic): the context part of
    every position whose motion part is masked is replaced by the speech-null context"""
    ix = torch.as_tensor(starts, device=DEV)[:, None] + torch.arange(CTX, device=DEV)[None]; Bn, L = ix.shape; f = ix.reshape(-1)
    st, hub, _ = bank.state(T['sid'][f], T['t'][f], T['pose'][f])
    st = st.clone(); st[:, C.DEV_COLS] = 0
    mot, ctx = model.input_parts(T['pdir'][f], T['pbk'][f], T['pbl'][f], T['pfine'][f], st, hub)
    stn = st.clone(); stn[:, C.PA_COLS] = 0; stn[:, C.EV_COLS] = 0
    if model.null_x3: stn[:, C.X_COLS] = 0
    ctx_null = model.e_state(stn) + model.null_sp
    null = None if nw is None else nw[:, None].expand(Bn, L).reshape(-1)
    if null is not None: ctx = torch.where(null[:, None], ctx_null, ctx)
    inm = torch.zeros_like(masks); inm[:, 1:] = masks[:, :-1]; inm = inm.reshape(-1)[:, None]
    mot = torch.where(inm, aux.mask.expand_as(mot), mot)
    if hide_next_ctx: ctx = torch.where(inm, ctx_null, ctx)
    h = model.bb((mot + ctx).reshape(Bn, L, -1), causal=False)
    es = bank.es(T['sid'][f], T['t'][f]).reshape(Bn, L, -1)
    hh = model.head_h(h, es, None if null is None else null.reshape(Bn, L))
    snull = None if sw is None else sw[:, None].expand(Bn, L).reshape(-1)
    z = model.sem_z(bank.sem(T['sid'][f], T['t'][f]), snull); hh = hh + model.Sf(z.reshape(Bn, L, -1))
    o_dir = model.h_dir(hh)
    ex = {k: T[k][ix] for k in ('dur', 'brel', 'browraw', 'apexraw')}
    out = model.heads_nll(hh, o_dir, T['dir'][ix], T['bk'][ix], T['bl'][ix], T['fine'][ix], ex, BM_t)
    ehat = PM.blocknorm(aux.eh(hh))
    return dict(out=out, o_dir=o_dir, ehat=ehat, em=T['em'][ix], f=f.reshape(Bn, L), hh=hh, dir=T['dir'][ix])


def loss(R, masks, emb_w, tau):
    """sum over heads of the mean NLL over masked positions + emb_w x InfoNCE over masked positions (negatives = other masked rows of the batch)"""
    nll = {k: v[masks] for k, v in R['out'].items()}
    nce = PM.infonce(R['ehat'][masks], R['em'][masks], R['f'][masks], tau)
    obj = sum(v.mean() for v in nll.values()) + emb_w * nce.mean()
    return obj, nll, nce


def init_keys(sd):
    return sorted(k for k in sd if not k.startswith(EXCLUDE))


def nonoverlap(W, L=CTX):
    """window starts with disjoint segment ranges (sorted, greedy)"""
    out = []; last = -10 ** 9
    for s in sorted(int(x) for x in W):
        if s >= last + L: out.append(s); last = s
    return np.asarray(out)
