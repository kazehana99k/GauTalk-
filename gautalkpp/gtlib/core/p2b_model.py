#!/usr/bin/env python3
"""P2B-BUILD components (2)-(3): generator model and rollout.
GenModel = line-by-line copy of s3v2_model.L2V2 at level 5 with the number of classes K as a parameter (K = 7: identical module names, shapes and
construction order -> R1 / V5 checkpoints load directly).  G-SE options (es=True):
  h_head = h + E_s(e_s)   E_s = Linear(192, d, no bias, zero init); every head (class, bk, bl, MDN, brow, dur, blink) reads h_head
  null (CFG)              per-window joint speech null: hub channel -> learned null_sp, state pa (11:23) / ev (23:29) -> 0, e_s -> 0
  cls_head='bottleneck'   class logits from a per-segment MLP on [hub, pa, ev, x3, e_s] + 4-d kinematic bottleneck (whole-channel dropout 0.5)
                          + previous class (dropout 0.5 -> 'no previous' index K); fine heads keep the full-state backbone path
Extra modules are created after all base modules under a saved / restored CPU RNG state (same base init as A-re for a given seed).
rollout(): copy of obr_model.rollout (V5 loop, RB3 hooks) + e_s at generated times + class-head CFG (cfg == 1 -> no unconditional pass).
Teacher-forced helpers (build / batch / tf_loss / val_nll): copies of the base-model statements, with the class slot and G-SE inputs added."""
import math
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from gtlib.core import p2b_common as C
M, V = C.M, C.V
from gtlib.s3.s3r4_model import NBK, STATE, CTX, TfBackbone                                           # noqa: E402
DEV = M.DEV; K4 = M.K; NF = M.NF; NES = 192


class GenModel(nn.Module):
    def __init__(self, ncls=7, es=False, cls_head='full', d=192):
        super().__init__(); self.level = 5; self.ncls = int(ncls); self.es_on = bool(es); self.cls_head = cls_head
        assert cls_head in ('full', 'bottleneck') and (self.es_on or cls_head == 'full')
        self.iin, self.imd = V.in_idx(5), V.mdn_idx(5); nin, self.nmd = len(self.iin), len(self.imd)
        self.e_dir, self.e_bk, self.e_bl = nn.Embedding(self.ncls + 1, d), nn.Embedding(NBK + 1, d), nn.Embedding(3, d)
        self.e_fine = nn.Linear(nin, d); self.e_state = nn.Linear(STATE, d); self.e_hub = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, d))
        self.bb = TfBackbone(d)
        self.h_dir = nn.Linear(d, self.ncls)
        mlp = lambda o: nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, o))
        self.c_dir, self.c_bk, self.c_bl = nn.Embedding(self.ncls, d), nn.Embedding(NBK, d), nn.Embedding(2, d)
        self.h_bk, self.h_bl, self.h_mdn = mlp(NBK), mlp(2), mlp(K4 * (1 + 2 * self.nmd))
        self.h_brow = mlp(6)
        self.h_dur = mlp(V.ND)
        self.h_blk = nn.Sequential(nn.Linear(d + 1, d), nn.GELU(), nn.Linear(d, 2))
        self.nobrow = False
        self.p_null, self.p_kin, self.p_pc = 0.15, 0.5, 0.5
        if self.es_on:
            st = torch.get_rng_state()
            self.E_s = nn.Linear(NES, d, bias=False); self.null_sp = nn.Parameter(torch.zeros(d))
            if cls_head == 'bottleneck':
                self.cb_hub = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, d)); self.cb_sp = nn.Linear(21, d); self.cb_es = nn.Linear(NES, d, bias=False)
                self.cb_k4 = nn.Linear(18, 4); self.cb_kup = nn.Linear(4, d); self.cb_pc = nn.Embedding(self.ncls + 1, d)
                self.cb_null = nn.Parameter(torch.zeros(d)); self.cb_out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, self.ncls))
            torch.set_rng_state(st)
            with torch.no_grad(): self.E_s.weight.zero_()

    # -------------------------------------------------------------- inputs
    def inputs(self, pdir, pbk, pbl, pfine26, state, hub, null=None):
        x = self.e_dir(pdir) + self.e_bk(pbk) + self.e_bl(pbl) + self.e_fine(pfine26[..., self.iin]) + self.e_state(state) + self.e_hub(hub)
        if null is None or not self.es_on: return x
        return torch.where(null[..., None], self.inputs_null(pdir, pbk, pbl, pfine26, state), x)

    def inputs_null(self, pdir, pbk, pbl, pfine26, state):
        stn = state.clone(); stn[..., C.PA_COLS] = 0; stn[..., C.EV_COLS] = 0
        return self.e_dir(pdir) + self.e_bk(pbk) + self.e_bl(pbl) + self.e_fine(pfine26[..., self.iin]) + self.e_state(stn) + self.null_sp

    def head_h(self, h, es, null=None):
        if not self.es_on: return h
        e = es if null is None else es * (~null)[..., None].to(es.dtype)
        return h + self.E_s(e)

    def cls_input(self, state, hub, es, pfine26, pdir, null=None):
        """bottleneck class-head input (per segment)"""
        sp = torch.cat([state[..., C.PA_COLS], state[..., C.EV_COLS], state[..., C.X_COLS]], -1)
        kin = torch.cat([state[..., C.DEV_COLS], pfine26[..., self.iin]], -1)
        kc = self.cb_kup(self.cb_k4(kin)); pc = pdir
        if self.training:
            keep = (torch.rand(kc.shape[:-1], device=kc.device) >= self.p_kin).to(kc.dtype)[..., None]; kc = kc * keep / (1 - self.p_kin)
            pc = torch.where(torch.rand(pdir.shape, device=pdir.device) < self.p_pc, torch.full_like(pdir, self.ncls), pdir)
        hubc = self.cb_hub(hub); esc = self.cb_es(es)
        if null is not None:
            nm = null[..., None]
            hubc = torch.where(nm, self.cb_null.expand_as(hubc), hubc); esc = torch.where(nm, torch.zeros_like(esc), esc)
            sp = torch.cat([torch.where(nm, torch.zeros_like(sp[..., :18]), sp[..., :18]), sp[..., 18:]], -1)
        return hubc + self.cb_sp(sp) + esc + kc + self.cb_pc(pc)

    def class_logits(self, hh, cls_x=None):
        return self.h_dir(hh) if self.cls_head == 'full' else self.cb_out(cls_x)

    def _mdn(self, h3):
        m = self.h_mdn(h3).reshape(*h3.shape[:-1], K4, 1 + 2 * self.nmd)
        return m[..., 0], m[..., 1:1 + self.nmd], m[..., 1 + self.nmd:].clamp(-5, 3)

    # -------------------------------------------------------------- teacher-forced loss (copy of L2V2.loss level 5)
    def loss(self, x, dir_, bk, bl, fine, ex, bm, es=None, null=None, cls_x=None):
        h = self.bb(x); hh = self.head_h(h, es, null)
        o_dir = self.class_logits(hh, cls_x); h1 = hh + self.c_dir(dir_); o_bk = self.h_bk(h1); h2 = h1 + self.c_bk(bk); o_bl = self.h_bl(h2); h3 = h2 + self.c_bl(bl)
        ce = lambda o, y: F.cross_entropy(o.reshape(-1, o.shape[-1]), y.reshape(-1), reduction='none').reshape(y.shape)
        pi, mu, ls = self._mdn(h3); f = fine[..., self.imd]
        lp = (-0.5 * (((f[..., None, :] - mu) / ls.exp()) ** 2 + 2 * ls + math.log(2 * math.pi))).sum(-1)
        out = dict(dir=ce(o_dir, dir_), bk=ce(o_bk, bk), bl=ce(o_bl, bl), fine=-torch.logsumexp(F.log_softmax(pi, -1) + lp, -1))
        o = self.h_brow(h3).reshape(*h3.shape[:-1], 2, 3); x_ = ex['browraw']; z = (x_ > V.ZTH).float()
        y = (torch.log(x_.clamp(min=1e-3)) - bm[0]) / bm[1]; s = o[..., 2].clamp(-5, 3)
        nll_pos = 0.5 * ((y - o[..., 1]) / s.exp()) ** 2 + s + 0.5 * math.log(2 * math.pi)
        out['brow'] = (F.binary_cross_entropy_with_logits(o[..., 0], z, reduction='none') + z * nll_pos).sum(-1)
        lg = self.h_dur(h3).masked_fill(~V.dur_mask(bk), -1e9); tgt = (ex['dur'].clamp(V.DMIN, V.DMAX) - V.DMIN)
        out['dur'] = ce(lg, tgt)
        a = self.h_blk(torch.cat([h3, fine[..., 24:25]], -1)); dlt = ex['brel'] - ex['apexraw']; ok = torch.isfinite(dlt) & (bl == 1)
        s = a[..., 1].clamp(-5, 3); nll = 0.5 * ((torch.nan_to_num(dlt) - a[..., 0]) / s.exp()) ** 2 + s + 0.5 * math.log(2 * math.pi)
        out['blk'] = torch.where(ok, nll, torch.zeros_like(nll))
        return out, o_dir

    # -------------------------------------------------------------- sampling (copy of L2V2.sample / obr_model.sample_bias, same draw order)
    def sample(self, hh, o_dir, fmu, fsd, bm, temp=1.0, reparam=False, dbias=None, kbias=None):
        if dbias is not None: o_dir = o_dir + dbias
        dir_ = torch.multinomial(F.softmax(o_dir / temp, -1), 1)[:, 0]
        h1 = hh + self.c_dir(dir_); o_bk = self.h_bk(h1)
        if kbias is not None: o_bk = o_bk + kbias(dir_)
        bk = torch.multinomial(F.softmax(o_bk / temp, -1), 1)[:, 0]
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
        lg = self.h_dur(h3).masked_fill(~V.dur_mask(bk), -1e9); dur = torch.multinomial(F.softmax(lg, -1), 1)[:, 0] + V.DMIN
        ex['dur'] = dur; fine = fine.clone(); fine[:, 25] = (torch.log(dur.float()) - fmu[25]) / fsd[25]
        a = self.h_blk(torch.cat([h3, fine[:, 24:25]], -1)); dlt = a[:, 0] + a[:, 1].clamp(-5, 3).exp() * torch.randn(n, device=hh.device)
        apex = fine[:, 24] * fsd[24] + fmu[24]; ex['brel'] = (apex + dlt).clamp(0, 0.999).detach()
        return dir_, bk, bl, fine, ex


def make(arm, ncls):
    return {'ARE': lambda: GenModel(ncls, es=False), 'GSE': lambda: GenModel(ncls, es=True, cls_head='full'),
            'GSEB': lambda: GenModel(ncls, es=True, cls_head='bottleneck')}[arm]()


# ------------------------------------------------------------------ bank with the e_s frame table
class BankES(M.Bank):
    def __init__(self, frames_list, meta, dev_sd=None, es=True):
        super().__init__(frames_list, meta, dev_sd)
        self.ES = torch.from_numpy(np.concatenate([np.asarray(f['es'], np.float16) for f in frames_list])).to(DEV) if es else None

    def es(self, sid, t):
        L = self.len[sid]; gi = self.start[sid] + torch.clamp(t, max=L - 1)
        return self.ES[gi].float()


# ------------------------------------------------------------------ rollout
def rollout(model, bank, sid, t0, pose0, nseg, fmu, fsd, bm, reparam=False, prev=None, temp=1.0, cfg=1.0, bias=None):
    """obr_model.rollout (V5 level-5 loop + RB3 bias hooks) with e_s and class-head CFG.  bias = dict(evc [B,Tmax], TD [2,K+1,K], TB [2,K,5], w)."""
    Bn = len(sid); dv = sid.device; fmu_t = torch.as_tensor(fmu, device=dv).float(); fsd_t = torch.as_tensor(fsd, device=dv).float()
    bm_t = (torch.as_tensor(bm[0], device=dv).float(), torch.as_tensor(bm[1], device=dv).float()); K = model.ncls
    assert len(fmu_t) == NF
    t = t0.clone(); pose = pose0.clone(); hist = []; hist_u = []; use_u = float(cfg) != 1.0
    if prev is None:
        pdir = torch.full((Bn,), K, device=dv, dtype=torch.long); pbk = torch.full((Bn,), NBK, device=dv, dtype=torch.long)
        pbl = torch.full((Bn,), 2, device=dv, dtype=torch.long); pfine = torch.zeros(Bn, NF, device=dv)
    else:
        pdir, pbk, pbl, pfine = prev
    out = dict(dev=[], fine=[], dir=[], bk=[], bl=[], t=[], dur=[], pose=[], brel=[])
    for k in range(nseg):
        st, hub, devn = bank.state(sid, t, pose)
        x = model.inputs(pdir, pbk, pbl, pfine, st, hub)
        hist.append(x); hist = hist[-CTX:]
        h = model.bb(torch.stack(hist, 1))[:, -1]
        es = bank.es(sid, t) if model.es_on else None
        hh = model.head_h(h, es)
        o_dir = model.h_dir(hh) if model.cls_head == 'full' else model.cb_out(model.cls_input(st, hub, es, pfine, pdir))
        if use_u:
            if model.cls_head == 'full':
                hist_u.append(model.inputs_null(pdir, pbk, pbl, pfine, st)); hist_u = hist_u[-CTX:]
                o_u = model.h_dir(model.bb(torch.stack(hist_u, 1))[:, -1])
            else:
                o_u = model.cb_out(model.cls_input(st, hub, es, pfine, pdir, null=torch.ones(Bn, dtype=torch.bool, device=dv)))
            o_dir = o_u + cfg * (o_dir - o_u)
        dbias = kbias = None
        if bias is not None:
            ci = bias['evc'][torch.arange(Bn, device=dv), torch.clamp(t, max=bias['evc'].shape[1] - 1)]
            dbias = bias['w'] * bias['TD'][ci, pdir]; kbias = (lambda d_, ci=ci: bias['w'] * bias['TB'][ci, d_])
        dir_, bk, bl, fine, ex = model.sample(hh, o_dir, fmu_t, fsd_t, bm_t, temp=temp, reparam=reparam, dbias=dbias, kbias=kbias)
        raw = fine * fsd_t + fmu_t; dur = ex['dur']
        out['dev'].append(devn); out['fine'].append(raw); out['dir'].append(dir_); out['bk'].append(bk); out['bl'].append(bl)
        out['t'].append(t.clone()); out['dur'].append(dur); out['pose'].append(pose); out['brel'].append(ex['brel'])
        pose = torch.cat([pose[:, :6] + raw[:, :6], raw[:, 22:24].clamp(min=0)], 1); t = t + dur
        pdir, pbk, pbl, pfine = dir_, bk, bl, fine
    out = {k: torch.stack(v, 1) for k, v in out.items()}
    out['prev'] = (pdir, pbk, pbl, pfine); out['pose_end'] = pose; out['t_end'] = t
    return out


# ------------------------------------------------------------------ teacher-forced data (copy of obr_train.build / batch with the class slot)
def build(ids, sg, fr, c_slot, K, meta, md5=C.amd5):
    """sg[i] = D.segs(i), fr[i] = frames dict; classes = c_slot of the span (BOS index K)"""
    T = {k: [] for k in ['sid', 't', 'dir', 'bk', 'bl', 'fine', 'pdir', 'pbk', 'pbl', 'pfine', 'pose', 'dur', 'brel', 'browraw', 'apexraw']}
    for j, i in enumerate(ids):
        g = sg[i]; n = len(g['s']); fn = (g['fine'] - meta['fmu']) / meta['fsd']; cl = C.span_slot(c_slot, i)
        T['sid'].append(np.full(n, j)); T['t'].append(g['s']); T['dir'].append(cl); T['bk'].append(g['bk']); T['bl'].append(g['blink'])
        T['fine'].append(fn); T['pdir'].append(np.r_[K, cl[:-1]]); T['pbk'].append(np.r_[M.NBK, g['bk'][:-1]])
        T['pbl'].append(np.r_[2, g['blink'][:-1]]); T['pfine'].append(np.r_[np.zeros((1, M.NF)), fn[:-1]]); T['pose'].append(fr[i]['pose'][g['s']])
        T['dur'].append(g['dur']); T['brel'].append(g['brel']); T['browraw'].append(g['fine'][:, 22:24]); T['apexraw'].append(g['fine'][:, 24])
    Tn = {k: np.concatenate(v) for k, v in T.items()}
    T = {k: torch.as_tensor(v, device=DEV) for k, v in Tn.items()}
    for k in ['fine', 'pfine', 'pose', 'brel', 'browraw', 'apexraw']: T[k] = T[k].float()
    for k in ['sid', 't', 'dir', 'bk', 'bl', 'pdir', 'pbk', 'pbl', 'dur']: T[k] = T[k].long()
    first = np.r_[0, np.cumsum([len(sg[i]['s']) for i in ids])[:-1]]; nseg = [len(sg[i]['s']) for i in ids]
    W = np.concatenate([f + np.arange(n - CTX + 1) for f, n in zip(first, nseg)])
    return T, W, {k: md5(v) for k, v in Tn.items()}


def batch(model, bank, T, starts, null_win=None, zero_speech=False):
    """obr_train.batch + e_s at segment starts + per-window null mask (bool [B]) + bottleneck class input.
    zero_speech (descriptive, for arms without a trained null): hub, state pa / ev columns and e_s set to 0 in every position"""
    ix = torch.as_tensor(starts, device=DEV)[:, None] + torch.arange(CTX, device=DEV)[None]; Bn, L = ix.shape; f = ix.reshape(-1)
    st, hub, _ = bank.state(T['sid'][f], T['t'][f], T['pose'][f])
    if zero_speech:
        st = st.clone(); st[:, C.PA_COLS] = 0; st[:, C.EV_COLS] = 0; hub = torch.zeros_like(hub)
    null = None if null_win is None else null_win[:, None].expand(Bn, L).reshape(-1)
    x = model.inputs(T['pdir'][f], T['pbk'][f], T['pbl'][f], T['pfine'][f], st, hub, null).reshape(Bn, L, -1)
    es = bank.es(T['sid'][f], T['t'][f]).reshape(Bn, L, -1) if model.es_on else None
    if es is not None and zero_speech: es = torch.zeros_like(es)
    cls_x = model.cls_input(st, hub, es.reshape(Bn * L, -1), T['pfine'][f], T['pdir'][f], null).reshape(Bn, L, -1) if model.cls_head == 'bottleneck' else None
    ex = {k: T[k][ix] for k in ('dur', 'brel', 'browraw', 'apexraw')}
    nl = None if null is None else null.reshape(Bn, L)
    return x, T['dir'][ix], T['bk'][ix], T['bl'][ix], T['fine'][ix], ex, es, nl, cls_x


def tf_loss(model, bank, T, starts, BM_t, null_p=0.0, null_all=False, zero_speech=False):
    """per-head losses [B, L] and the training objective; null_p > 0 -> per-window Bernoulli(null_p) speech null (G-SE only)"""
    nw = None
    if model.es_on and (null_p > 0 or null_all):
        nw = torch.ones(len(starts), dtype=torch.bool, device=DEV) if null_all else (torch.rand(len(starts), device=DEV) < null_p)
    x, d, b, l, f, ex, es, nl, cls_x = batch(model, bank, T, starts, nw, zero_speech)
    o, o_dir = model.loss(x, d, b, l, f, ex, BM_t, es, nl, cls_x)
    return o, sum(v.mean() for v in o.values()), o_dir, d


@torch.no_grad()
def val_nll(model, bank, T, W, BM_t, null_all=False, zero_speech=False):
    """obr_train.val_nll (last position of every window) + class top-1; null_all -> speech context nulled (generator-version D)"""
    was = model.training; model.eval(); tot = {}; n = 0; top1 = 0.0; rows = []
    for i in range(0, len(W), 512):
        o, _, o_dir, d = tf_loss(model, bank, T, W[i:i + 512], BM_t, null_all=null_all, zero_speech=zero_speech)
        for k, v in o.items(): tot[k] = tot.get(k, 0.0) + float(v[:, -1].sum())
        top1 += float((o_dir[:, -1].argmax(-1) == d[:, -1]).sum()); n += len(W[i:i + 512])
        rows.append(np.c_[o['dir'][:, -1].cpu().numpy(), (o_dir[:, -1].argmax(-1) == d[:, -1]).cpu().numpy()])
    model.train(was); r = {k: v / n for k, v in tot.items()}; r['total'] = sum(r.values()); r['top1_dir'] = top1 / n
    return r, np.concatenate(rows)
