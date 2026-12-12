#!/usr/bin/env python3
"""r10/train generator pieces.  Import AFTER rt_common.
  HHeads        H / HD: pause-marker head (BCE on h3, == att_params mounting: x = h3 [+ nothing]), activity-state head (3 classes on h3 + Pe(e) + Sa(z)),
                zero-initialised state feedback W_s (Linear(3, d), added to the next step input).  Created under a forked torch RNG (global stream untouched).
  head_labels   REAL labels per cache segment row (fit splits only, -1 elsewhere): pause = share of the segment frames with low-passed speed < P20 >= 0.5;
                state (5 s window centred at the segment start): calm (soft still share >= 0.3) / active (window speed p90 >= p75 of the fit windows) / neutral
  sample_st     == p2b_model.GenModel.sample (same statements, same RNG draws) + the bk / duration probabilities for straight-through (H / HD)
  rollout_rt    == kl_lib.rollout4_kl (== p4_model.rollout4 when att_grad False, no heads, no ST; gates G-ROLL / G-ROLL-ST / G-HEAD-OFF) + optional H heads
                (pause probability from the conditional trunk, never sampled; state sampled from its own generator, seed offset 5005; fed back through W_s)
                + optional straight-through bk one-hot / duration (forward value == the multinomial sample)
  tf_loss_h     == p4_model.tf_loss4 / forward_tf4 (copied statements) + W_s(previous state) on the input + head NLLs (BCE pause, CE state; weight 1 each)."""
import math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from gtlib.core import p3_common as P3
C = P3.C
from gtlib.core import p3_model as PM                                                                      # noqa: E402
from gtlib.core import p4_model as P4M                                                                     # noqa: E402
from gtlib.core import p2b_model as P2                                                                     # noqa: E402
V = C.V; NF = PM.NF; NBK = PM.NBK; CTX = PM.CTX; NA = P4M.NA
STATE_SEED_OFFSET = 5005; NSTATE = 3


class HHeads(nn.Module):
    def __init__(self, d=192):
        super().__init__()
        st = torch.get_rng_state(); torch.manual_seed(P4M._fork_seed('r10H'))
        self.pause = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, 1)); self.state = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, NSTATE))
        self.W_s = nn.Linear(NSTATE, d); torch.set_rng_state(st)
        with torch.no_grad(): self.W_s.weight.zero_(); self.W_s.bias.zero_()

    def feed(self, prev_state):
        """prev_state long [N] in {-1 (none), 0, 1, 2} -> W_s(one-hot) [N, d]"""
        oh = F.one_hot(prev_state.clamp(min=0), NSTATE).to(self.W_s.weight.dtype) * (prev_state >= 0)[:, None].to(self.W_s.weight.dtype)
        return self.W_s(oh)


def head_labels(fit_splits=None):
    """pause / state labels per cache segment row (int8; -1 outside the fit splits).  Uses REAL pose only."""
    import sys
    D = C.data(); fit = tuple(P3.FIT if fit_splits is None else fit_splits)
    pass; from gtlib.sg import stiff as STF                     # noqa: E402
    P20 = 5.371775932700897; tau = 0.1 * P20; pause = np.full(C.NSEG_ALL, -1, np.int8); state = np.full(C.NSEG_ALL, -1, np.int8); wp90 = {}; wsoft = {}
    for j, sp in enumerate(D.spans):
        if sp['split'] not in fit: continue
        P = np.asarray(D.F['pose'][sp['fs']:sp['fs'] + sp['n'], :3], np.float64); n = sp['n']
        spd = np.linalg.norm(STF.d25(STF.lowpass(P)), axis=1); soft = 1.0 / (1.0 + np.exp(-(P20 - spd) / tau))
        s = np.asarray(D.S['s'][sp['ss']:sp['ss'] + sp['nseg']], np.int64); du = np.asarray(D.S['dur'][sp['ss']:sp['ss'] + sp['nseg']], np.int64)
        for k in range(sp['nseg']):
            r = sp['ss'] + k; a = s[k]; b = min(a + du[k], n)
            if a < n: pause[r] = int((spd[a:b] < P20).mean() >= 0.5)
            lo = max(0, a - 62); hi = min(n, a + 63)
            if hi > lo: wp90[r] = float(np.percentile(spd[lo:hi], 90)); wsoft[r] = float(soft[lo:hi].mean())
    p75 = float(np.percentile(np.asarray(list(wp90.values())), 75))
    for r in wp90: state[r] = 0 if wsoft[r] >= 0.3 else (2 if wp90[r] >= p75 else 1)
    return pause, state, dict(p75_window_p90=p75, n_rows=len(wp90), calm_share=float((state == 0).sum() / max(len(wp90), 1)), active_share=float((state == 2).sum() / max(len(wp90), 1)),
                              pause_share=float((pause == 1).sum() / max((pause >= 0).sum(), 1)), fit=list(fit))


def sample_st(model, hh, o_dir, fmu, fsd, bm, temp=1.0, reparam=False, kbias=None):
    """== p2b_model.GenModel.sample (statement order, RNG draws) + ex['p_bk'], ex['p_dur'] (the softmax fed to the multinomials)"""
    self = model
    dir_ = torch.multinomial(F.softmax(o_dir / temp, -1), 1)[:, 0]
    h1 = hh + self.c_dir(dir_); o_bk = self.h_bk(h1)
    if kbias is not None: o_bk = o_bk + kbias(dir_)
    p_bk = F.softmax(o_bk / temp, -1); bk = torch.multinomial(p_bk, 1)[:, 0]
    h2 = h1 + self.c_bk(bk); bl = torch.multinomial(F.softmax(self.h_bl(h2) / temp, -1), 1)[:, 0]; h3 = h2 + self.c_bl(bl)
    pi, mu, ls = self._mdn(h3); n = len(hh); ar = torch.arange(n, device=hh.device)
    comp = torch.multinomial(F.softmax(pi.detach(), -1), 1)[:, 0]
    fm = mu[ar, comp] + ls[ar, comp].exp() * torch.randn(n, self.nmd, device=hh.device)
    if not reparam: fm = fm.detach()
    fine = torch.zeros(n, NF, device=hh.device); fine[:, self.imd] = fm; ex = {}
    o = self.h_brow(h3).reshape(n, 2, 3); z = torch.bernoulli(torch.sigmoid(o[..., 0])).detach()
    y = o[..., 1] + o[..., 2].clamp(-5, 3).exp() * torch.randn(n, 2, device=hh.device)
    lv = (y * bm[1] + bm[0]).clamp(max=math.log(5.0))
    x_ = torch.where(z > 0, torch.exp(lv), torch.zeros_like(lv)); x_ = x_ if reparam else x_.detach(); ex['brow'] = x_
    fine = fine.clone(); fine[:, 22:24] = (x_ - fmu[22:24]) / fsd[22:24]
    lg = self.h_dur(h3).masked_fill(~V.dur_mask(bk), -1e9); p_dur = F.softmax(lg, -1); dur = torch.multinomial(p_dur, 1)[:, 0] + V.DMIN
    ex['dur'] = dur; fine = fine.clone(); fine[:, 25] = (torch.log(dur.float()) - fmu[25]) / fsd[25]
    a = self.h_blk(torch.cat([h3, fine[:, 24:25]], -1)); dlt = a[:, 0] + a[:, 1].clamp(-5, 3).exp() * torch.randn(n, device=hh.device)
    apex = fine[:, 24] * fsd[24] + fmu[24]; ex['brel'] = (apex + dlt).clamp(0, 0.999).detach()
    ex['p_bk'] = p_bk; ex['p_dur'] = p_dur
    return dir_, bk, bl, fine, ex


def rollout_rt(model, bank, sid, t0, pose0, nseg, fmu, fsd, bm, reparam=False, prev=None, temp=1.0, cfg=1.0, gsem=1.0, lbias=None, want_ehat=False, want_att=True,
               att_seed=None, att_grad=False, H=None, st=False, state_seed=None, prev_state=None):
    """kl_lib.rollout4_kl copied line by line + (H) pause / state heads and (st) straight-through bk / duration.  Extra outputs: 'pause_p' [B,S], 'state' [B,S],
    'bk_st' [B,S,5], 'dur_st' [B,S] (float, forward value == dur), 'state_end'."""
    assert not P4M.flags_off(model)
    NES = P4M.NES; K = model.ncls
    Bn = len(sid); dv = sid.device; fmu_t = torch.as_tensor(fmu, device=dv).float(); fsd_t = torch.as_tensor(fsd, device=dv).float()
    bm_t = (torch.as_tensor(bm[0], device=dv).float(), torch.as_tensor(bm[1], device=dv).float())
    assert len(fmu_t) == NF
    t = t0.clone(); pose = pose0.clone(); hist = []; use_u = float(cfg) != 1.0; use_g = float(gsem) != 1.0; g = float(gsem)
    do_att = bool(model.extra_attrs and want_att)
    if do_att:
        ag = torch.Generator(device=dv); ag.manual_seed(int(torch.initial_seed() + P4M.ATT_SEED_OFFSET) if att_seed is None else int(att_seed))
    if H is not None:
        sgn = torch.Generator(device=dv); sgn.manual_seed(int(torch.initial_seed() + STATE_SEED_OFFSET) if state_seed is None else int(state_seed))
        pstate = torch.full((Bn,), -1, dtype=torch.long, device=dv) if prev_state is None else prev_state
    if prev is None:
        pdir = torch.full((Bn,), K, device=dv, dtype=torch.long); pbk = torch.full((Bn,), NBK, device=dv, dtype=torch.long)
        pbl = torch.full((Bn,), 2, device=dv, dtype=torch.long); pfine = torch.zeros(Bn, NF, device=dv)
    else:
        pdir, pbk, pbl, pfine = prev
    out = dict(dev=[], fine=[], dir=[], bk=[], bl=[], t=[], dur=[], pose=[], brel=[]); EH = []; AT = []; ones = torch.ones(Bn, dtype=torch.bool, device=dv)
    PP = []; SS = []; BST = []; DST = []
    kb = None if lbias is None else (lambda d_: lbias[d_])
    dvals = torch.arange(V.DMIN, V.DMAX + 1, device=dv).float()
    for k in range(nseg):
        st_, hub, devn = bank.state(sid, t, pose)
        x = model.inputs(pdir, pbk, pbl, pfine, st_, hub)
        if H is not None: x = x + H.feed(pstate)
        hist.append(x); hist = hist[-CTX:]
        h = model.bb(torch.stack(hist, 1))[:, -1]
        es = bank.es(sid, t); semwin = bank.sem(sid, t); z = model.sem_z(semwin)
        ec, axc = model.intent(st_, hub, es, pfine, pdir, None, z)
        if use_g:
            zn = model.sem_null.expand_as(z); en, axn = model.intent(st_, hub, es, pfine, pdir, None, zn); e = PM.blocknorm(en + g * (ec - en))
        else:
            e = ec
        o_dir = model.class_logits4(st_, hub, es, pfine, pdir, z, e)
        if use_u:
            ecu, _ = model.intent(st_, hub, es, pfine, pdir, ones, z)
            if use_g: enu, _ = model.intent(st_, hub, es, pfine, pdir, ones, zn); eu = PM.blocknorm(enu + g * (ecu - enu))
            else: eu = ecu
            o_u = model.class_logits4(st_, hub, es, pfine, pdir, z, eu, null=ones)
            o_dir = o_u + cfg * (o_dir - o_u)
        h0 = model.head_h(h, es)
        hh = h0 + model.Sf(z) + model.Fe(e)
        if st: dir_, bk, bl, fine, ex = sample_st(model, hh, o_dir, fmu_t, fsd_t, bm_t, temp=temp, reparam=reparam, kbias=kb)
        else: dir_, bk, bl, fine, ex = model.sample(hh, o_dir, fmu_t, fsd_t, bm_t, temp=temp, reparam=reparam, kbias=kb)
        hc = None
        if do_att:
            fin8 = fine[:, P4M.ATT_IN]
            hc = hh if not use_g else h0 + model.Sf(z) + model.Fe(ec)
            pi, mu, ls = model.att_params(model.trunk3(hc, dir_, bk, bl), fin8, ec, z, axc)
            if use_g:
                pin, mun, _ = model.att_params(model.trunk3(h0 + model.Sf(zn) + model.Fe(en), dir_, bk, bl), fin8, en, zn, axn)
                pi = pin + g * (pi - pin); mu = mun + g * (mu - mun)
            comp = torch.multinomial(F.softmax(pi.detach(), -1), 1, generator=ag)[:, 0]; ar = torch.arange(Bn, device=dv)
            a_ = mu[ar, comp] + ls[ar, comp].exp() * torch.randn(Bn, NA, device=dv, generator=ag)
            AT.append(a_ if att_grad else a_.detach())
        if H is not None:                                                                  # conditional trunk (no CFG / g_sem extrapolation on the new heads)
            hc2 = (hh if not use_g else h0 + model.Sf(z) + model.Fe(ec)) if hc is None else hc
            h3c = model.trunk3(hc2, dir_, bk, bl)
            PP.append(torch.sigmoid(H.pause(h3c)[:, 0])); sl = H.state(h3c + model.Pe(ec) + model.Sa(z))
            s_ = torch.multinomial(F.softmax(sl.detach(), -1), 1, generator=sgn)[:, 0]; SS.append(s_); pstate = s_
        if st:
            BST.append(F.one_hot(bk, 5).to(ex['p_bk'].dtype) + (ex['p_bk'] - ex['p_bk'].detach()))          # forward value == one-hot exactly
            yd = F.one_hot(ex['dur'] - V.DMIN, len(dvals)).to(ex['p_dur'].dtype) + (ex['p_dur'] - ex['p_dur'].detach()); DST.append((yd * dvals).sum(-1))
        if want_ehat: EH.append(e)
        raw = fine * fsd_t + fmu_t; dur = ex['dur']
        out['dev'].append(devn); out['fine'].append(raw); out['dir'].append(dir_); out['bk'].append(bk); out['bl'].append(bl)
        out['t'].append(t.clone()); out['dur'].append(dur); out['pose'].append(pose); out['brel'].append(ex['brel'])
        pose = torch.cat([pose[:, :6] + raw[:, :6], raw[:, 22:24].clamp(min=0)], 1); t = t + dur
        pdir, pbk, pbl, pfine = dir_, bk, bl, fine
    out = {k: torch.stack(v, 1) for k, v in out.items()}
    if EH: out['ehat'] = torch.stack(EH, 1)
    if AT: out['att'] = torch.stack(AT, 1)
    if PP: out['pause_p'] = torch.stack(PP, 1); out['state'] = torch.stack(SS, 1); out['state_end'] = pstate
    if BST: out['bk_st'] = torch.stack(BST, 1); out['dur_st'] = torch.stack(DST, 1)
    out['prev'] = (pdir, pbk, pbl, pfine); out['pose_end'] = pose; out['t_end'] = t
    return out


def forward_tf_h(model, H, Bd, bm, p_ss=1.0):
    """== p4_model.GenModel4.forward_tf4 (flags-on branch, copied) + head logits (pause on h3; state on h3 + Pe(e_in) + Sa(z))"""
    self = model; Bn, L = Bd['Bn'], Bd['L']
    z = self.sem_z(Bd['semwin'], Bd['snull_flat'])
    e_pred, ax = self.intent(Bd['st'], Bd['hub'], Bd['es_flat'], Bd['pfine'], Bd['pdir'], Bd['null_flat'], z)
    e_src = e_pred.detach() if self.ehat_detach else e_pred; extra = {}
    assert p_ss >= 1.0; e_in = e_src; extra['use_pred'] = None; extra['e_in'] = e_in
    cls_x = self.cls_input(Bd['st'], Bd['hub'], Bd['es_flat'], Bd['pfine'], Bd['pdir'], Bd['null_flat'], self.Sc(z) + self.Ce(e_in)).reshape(Bn, L, -1)
    h = self.bb(Bd['x']); hh = self.head_h(h, Bd['es'], Bd['null']) + self.Sf(z.reshape(Bn, L, -1)) + self.Fe(e_in.reshape(Bn, L, -1))
    o_dir = self.cb_out(cls_x)
    out = self.heads_nll(hh, o_dir, Bd['dir'], Bd['bk'], Bd['bl'], Bd['fine'], Bd['ex'], bm)
    h3 = self.trunk3(hh, Bd['dir'], Bd['bk'], Bd['bl'])
    if self.extra_attrs:
        fin8 = Bd['fine'][..., P4M.ATT_IN]
        axr = None if ax is None else tuple(t_.reshape(Bn, L, -1) for t_ in ax)
        pi, mu, ls = self.att_params(h3, fin8, e_in.reshape(Bn, L, -1), z.reshape(Bn, L, -1), axr)
        y = Bd['att'].reshape(Bn, L, NA); ok = Bd['att_ok'].reshape(Bn, L)
        joint, dims = P4M.att_nll(pi, mu, ls, y)
        out['att'] = torch.where(ok, joint, torch.zeros_like(joint)); extra['att_dims'] = torch.where(ok[..., None], dims, torch.zeros_like(dims)); extra['att_ok'] = ok
        if self.dual_path:
            ym, yl = axr[1], axr[2]; yt = y[..., :2]
            gg = (0.5 * ((yt - ym) / yl.exp()) ** 2 + yl + 0.5 * math.log(2 * math.pi)).sum(-1)
            extra['aux_att'] = torch.where(ok, gg, torch.zeros_like(gg)); extra['aux_e'] = PM.blocknorm(ax[0])
    extra['pause_logit'] = H.pause(h3)[..., 0]; extra['state_logit'] = H.state(h3 + self.Pe(e_in.reshape(Bn, L, -1)) + self.Sa(z.reshape(Bn, L, -1)))
    return out, o_dir, e_pred, extra


def tf_loss_h(model, H, bank, T, starts, BM_t, prev_state_rows, null_p=0.0, sem_p=0.0, emb_w=0.0, labels=None):
    """== p4_model.tf_loss4 (flags-on branch; speech null on the global RNG, semantic null on the aux generator) with x += W_s(previous state of the row)
    and the two head NLLs added to the objective (weight 1; rows without a label masked)."""
    nw = None
    if null_p > 0: nw = torch.rand(len(starts), device=P4M.DEV) < null_p
    sw = None
    if sem_p > 0: sw = torch.rand(len(starts), device=P4M.DEV, generator=model.aux()) < sem_p
    Bd = P4M.batch4(model, bank, T, starts, nw, sw)
    if H is not None: Bd['x'] = Bd['x'] + H.feed(prev_state_rows(Bd['f'])).reshape(Bd['Bn'], Bd['L'], -1)
    o, o_dir, ehat, extra = forward_tf_h(model, H, Bd, BM_t)
    obj = sum(v.mean() for v in o.values())
    nce = PM.infonce(ehat, Bd['em'], Bd['f'], model.emb_tau)
    obj = obj + emb_w * nce.mean()
    if model.dual_path:
        extra['nce_aux'] = PM.infonce(extra['aux_e'], Bd['em'], Bd['f'], model.emb_tau)
        obj = obj + model.aux_emb_w * extra['nce_aux'].mean() + model.aux_att_w * extra['aux_att'].mean()
    hl = {}
    if labels is not None:
        pl, sl = labels; f = Bd['f'].reshape(Bd['Bn'], Bd['L']); yp = pl[f]; ys = sl[f]; mp = yp >= 0; ms = ys >= 0
        bce = F.binary_cross_entropy_with_logits(extra['pause_logit'], yp.clamp(min=0).float(), reduction='none')
        ce = F.cross_entropy(extra['state_logit'].reshape(-1, NSTATE), ys.clamp(min=0).reshape(-1), reduction='none').reshape(ys.shape)
        hl['pause'] = (bce * mp).sum() / mp.sum().clamp(min=1); hl['state'] = (ce * ms).sum() / ms.sum().clamp(min=1)
        obj = obj + hl['pause'] + hl['state']
    return o, obj, o_dir, Bd, ehat, extra, hl
