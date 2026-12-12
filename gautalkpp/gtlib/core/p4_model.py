#!/usr/bin/env python3
"""STEP P4-BUILD: GenModel4.
GenModel4 = p3_model.GenModel3 (unchanged; K4 slot, bottleneck class head, e_s, semantic channel z, Sc / Sf / Se, embedding head eh_*) + three flags:
  intent_first (E1)  the embedding head is the INTENT head and runs first: e_hat (3 x 64, block L2) from speech context + Se(z) + its own 4-d state
                     bottleneck + previous class (dropout 0.5); the class head reads Ce(e_hat) (cb_out(cls_input + Sc(z) + Ce(e))) and the fine heads read
                     Fe(e_hat) (hh = head_h + Sf(z) + Fe(e)); Ce / Fe zero-initialised.  Training: the downstream heads get e_m (teacher) or the predicted e_hat
                     (detached by default) per position with probability p_ss (scheduled sampling, aux RNG); inference (rollout4) never sees e_m.
  extra_attrs (E2)   + attribute head h_att: 3-d diagonal Gaussian mixture (K att_k) over z(A), A = [YD, log(ns+1), logpeak], conditional on h3 (trunk after
                     class / bk / bl embeddings) + Linear(standardised fine [0:6, 24, 25]) + Pe(e) + Sa(z) (Pe / Sa zero-initialised); sampled after the token
                     (its own torch.Generator, so the token stream of the other heads is unchanged); the sample enters the extended retrieval key (KYDK4)
  dual_path (E3)     + semantic-only aux head (module saux) on z -> [a_e (192), z(YD) / z(log(ns+1)) mean + log sd]; e_hat = blocknorm(m + sigmoid(Wg [m; a_e]) * Wa a_e)
                     (Wa zero-init); attribute input x += sigmoid(Wg2 [x; Pa(y)]) * Pa(y) (Pa zero-init); aux losses InfoNCE (aux_emb_w) + Gaussian NLL (aux_att_w)
New modules are created only for enabled flags, from a CPU generator seeded from the md5 of the CPU RNG state (global RNG restored): all GenModel3 tensors
keep the GenModel3 / GSEB initialisation of the same seed, and with every flag off GenModel4 IS GenModel3 (same state_dict keys; forward_tf / rollout dispatch
to the GenModel3 / 3B functions).
Decoding (rollout4): audio CFG on the class head only (o_u with e_hat recomputed under the speech null, same g_sem combination); semantic CFG g_sem on the
intent head (e = blocknorm(e_n + g (e_c - e_n))) and on the attribute head (mixture logits and means: out_n + g (out_c - out_n); log sd conditional; the
semantic-null branch uses z_null, e_n, aux(z_null) and the trunk head_h + Sf(z_null) + Fe(e_n)); class / old fine heads semantic-conditional, fed the
extrapolated e_hat.  Flags off: rollout4 == p3b_core.rollout3b with g_emb = g_sem."""
import math, json, hashlib
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from gtlib.core import p3_common as P3
C = P3.C
from gtlib.core import p3_model as PM                                                                      # noqa: E402  (copy, unchanged)
from gtlib.core import p3b_core as B3                                                                      # noqa: E402  (copy, unchanged: rollout3b)
from gtlib.core import p4_common as P4C                                                                    # noqa: E402
M, V = C.M, C.V
DEV = PM.DEV; NES = PM.NES; NF = PM.NF; NBK = PM.NBK; CTX = PM.CTX; NA = P4C.NA
ATT_IN = [0, 1, 2, 3, 4, 5, 24, 25]                                                        # standardised fine dims read by the attribute head
FLAG_KEYS = ('intent_first', 'extra_attrs', 'dual_path', 'ehat_detach', 'ss_ramp', 'att_k', 'aux_emb_w', 'aux_att_w')
CFG4_KEYS = PM.CFG3_KEYS + FLAG_KEYS
NEW_PREFIX = ('Ce.', 'Fe.', 'a_in.', 'Pe.', 'Sa.', 'h_att.', 'saux.', 'Wa.', 'Wg.', 'Pa.', 'Wg2.')
ATT_SEED_OFFSET = 4004


def _fork_seed(tag):
    st = torch.get_rng_state(); return int(hashlib.md5(st.numpy().tobytes() + tag.encode()).hexdigest()[:8], 16)


class GenModel4(PM.GenModel3):
    def __init__(self, ncls=4, emb=True, sem=True, poe=False, null_x3=True, backbone='tf', d=192, emb_tau=0.1, p_null=0.15, p_sem=0.20, d_proj=4, st_hidden=32,
                 intent_first=False, extra_attrs=False, dual_path=False, ehat_detach=True, ss_ramp=250, att_k=4, aux_emb_w=0.25, aux_att_w=0.5):
        super().__init__(ncls, emb, sem, poe, null_x3, backbone, d, emb_tau, p_null, p_sem, d_proj, st_hidden)
        dual_path = bool(dual_path); extra_attrs = bool(extra_attrs) or dual_path; intent_first = bool(intent_first) or extra_attrs
        self.intent_first, self.extra_attrs, self.dual_path = intent_first, extra_attrs, dual_path
        self.any4 = intent_first
        if self.any4: assert self.emb_on and self.sem_on and not self.poe_on, 'phase-4 flags need the embedding head and the semantic channel (no PoE)'
        self.ehat_detach = bool(ehat_detach); self.ss_ramp = int(ss_ramp); self.att_k = int(att_k); self.aux_emb_w = float(aux_emb_w); self.aux_att_w = float(aux_att_w)
        self.cfg4 = dict(self.cfg3, intent_first=intent_first, extra_attrs=extra_attrs, dual_path=dual_path, ehat_detach=self.ehat_detach, ss_ramp=self.ss_ramp,
                         att_k=self.att_k, aux_emb_w=self.aux_emb_w, aux_att_w=self.aux_att_w)
        if self.any4:
            st = torch.get_rng_state(); torch.manual_seed(_fork_seed('p4'))
            self.Ce = nn.Linear(NES, d); self.Fe = nn.Linear(NES, d)
            if extra_attrs:
                self.a_in = nn.Linear(len(ATT_IN), d); self.Pe = nn.Linear(NES, d); self.Sa = nn.Linear(d, d)
                self.h_att = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, self.att_k * (1 + 2 * NA)))
            if dual_path:
                self.saux = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, NES + 4)); self.Wa = nn.Linear(NES, NES); self.Wg = nn.Linear(2 * NES, NES)
                self.Pa = nn.Linear(2, d); self.Wg2 = nn.Linear(2 * d, d)
            torch.set_rng_state(st)
            with torch.no_grad():
                for nm in ('Ce', 'Fe', 'Pe', 'Sa', 'Wa', 'Pa'):
                    if hasattr(self, nm): getattr(self, nm).weight.zero_(); getattr(self, nm).bias.zero_()

    # -------------------------------------------------------------- intent head (= GenModel3.emb_head with the pre-normalisation output exposed)
    def _eh_x(self, state, hub, es, pfine26, pdir, null=None, ze=None, kin_zero=False, pc_none=False):
        """== GenModel3.emb_head up to the eh_out input (same ops, same aux-RNG draws)"""
        sp = self.sp21(state); kc = self.eh_kup(self.eh_k4(self.kin18(state, pfine26))); pc = pdir
        if self.training:
            g = self.aux()
            keep = (torch.rand(kc.shape[:-1], device=kc.device, generator=g) >= self.p_kin).to(kc.dtype)[..., None]; kc = kc * keep / (1 - self.p_kin)
            pc = torch.where(torch.rand(pdir.shape, device=pdir.device, generator=g) < self.p_pc, torch.full_like(pdir, self.ncls), pdir)
        if kin_zero: kc = torch.zeros_like(kc)
        if pc_none: pc = torch.full_like(pdir, self.ncls)
        hubc = self.eh_hub(hub); esc = self.eh_es(es)
        if null is not None:
            nm = null[..., None]; hubc = torch.where(nm, self.eh_null.expand_as(hubc), hubc); esc = torch.where(nm, torch.zeros_like(esc), esc); sp = PM.null_sp21(sp, nm, self.null_x3)
        x = hubc + self.eh_sp(sp) + esc + kc + self.eh_pc(pc)
        if ze is not None: x = x + ze
        return x

    def aux_out(self, z):
        """E3 semantic-only head: (a_e [.., 192], y_mu [.., 2], y_ls [.., 2]) for z(YD), z(log(ns+1))"""
        a = self.saux(z); return a[..., :NES], a[..., NES:NES + 2], a[..., NES + 2:NES + 4].clamp(-5, 3)

    def intent(self, state, hub, es, pfine26, pdir, null, z, kin_zero=False, pc_none=False):
        """e_hat (block L2) and the aux output (E3) for the semantic input z (already semantic-nulled by the caller where required)"""
        m = self.eh_out(self._eh_x(state, hub, es, pfine26, pdir, null, self.Se(z), kin_zero, pc_none)); ax = None
        if self.dual_path:
            ax = self.aux_out(z); ae = ax[0]; m = m + torch.sigmoid(self.Wg(torch.cat([m, ae], -1))) * self.Wa(ae)
        return PM.blocknorm(m), ax

    def class_logits4(self, state, hub, es, pfine26, pdir, z, e, null=None, kin_zero=False, pc_none=False):
        return self.cb_out(self.cls_input(state, hub, es, pfine26, pdir, null, self.Sc(z) + self.Ce(e), kin_zero, pc_none))

    def att_params(self, h3, fin8, e, z, ax=None):
        """attribute mixture (logits [.., K], means [.., K, 3], log sd [.., K, 3]) in z(A) space"""
        x = h3 + self.a_in(fin8) + self.Pe(e) + self.Sa(z)
        if self.dual_path and ax is not None:
            pa = self.Pa(ax[1]); x = x + torch.sigmoid(self.Wg2(torch.cat([x, pa], -1))) * pa
        o = self.h_att(x).reshape(*x.shape[:-1], self.att_k, 1 + 2 * NA)
        return o[..., 0], o[..., 1:1 + NA], o[..., 1 + NA:].clamp(-5, 3)

    def trunk3(self, hh, dir_, bk, bl):
        """== GenModel.sample / heads_nll h3 composition"""
        h1 = hh + self.c_dir(dir_); h2 = h1 + self.c_bk(bk); return h2 + self.c_bl(bl)

    # -------------------------------------------------------------- teacher-forced forward
    def forward_tf4(self, Bd, bm, p_ss=1.0, kin_zero=False, pc_none=False):
        """flags off -> GenModel3.forward_tf.  Returns (out {head: NLL [B, L]}, o_dir, e_pred, extra)"""
        if not self.any4:
            out, o_dir, ehat = self.forward_tf(Bd, bm, kin_zero, pc_none); return out, o_dir, ehat, {}
        Bn, L = Bd['Bn'], Bd['L']
        z = self.sem_z(Bd['semwin'], Bd['snull_flat'])
        e_pred, ax = self.intent(Bd['st'], Bd['hub'], Bd['es_flat'], Bd['pfine'], Bd['pdir'], Bd['null_flat'], z, kin_zero, pc_none)
        e_src = e_pred.detach() if self.ehat_detach else e_pred; extra = {}
        if p_ss >= 1.0: e_in = e_src; use = None
        else:
            em = Bd['em']; assert em is not None, 'scheduled sampling with p < 1 needs the e_m targets'
            if p_ss <= 0.0: e_in = em; use = torch.zeros(len(em), dtype=torch.bool, device=em.device)
            else:
                use = torch.rand(len(em), device=em.device, generator=self.aux()) < p_ss; e_in = torch.where(use[:, None], e_src, em)
        extra['use_pred'] = use; extra['e_in'] = e_in
        cls_x = self.cls_input(Bd['st'], Bd['hub'], Bd['es_flat'], Bd['pfine'], Bd['pdir'], Bd['null_flat'], self.Sc(z) + self.Ce(e_in), kin_zero, pc_none).reshape(Bn, L, -1)
        h = self.bb(Bd['x']); hh = self.head_h(h, Bd['es'], Bd['null']) + self.Sf(z.reshape(Bn, L, -1)) + self.Fe(e_in.reshape(Bn, L, -1))
        o_dir = self.cb_out(cls_x)
        out = self.heads_nll(hh, o_dir, Bd['dir'], Bd['bk'], Bd['bl'], Bd['fine'], Bd['ex'], bm)
        if self.extra_attrs:
            h3 = self.trunk3(hh, Bd['dir'], Bd['bk'], Bd['bl']); fin8 = Bd['fine'][..., ATT_IN]
            axr = None if ax is None else tuple(t.reshape(Bn, L, -1) for t in ax)
            pi, mu, ls = self.att_params(h3, fin8, e_in.reshape(Bn, L, -1), z.reshape(Bn, L, -1), axr)
            y = Bd['att'].reshape(Bn, L, NA); ok = Bd['att_ok'].reshape(Bn, L)
            joint, dims = att_nll(pi, mu, ls, y)
            out['att'] = torch.where(ok, joint, torch.zeros_like(joint)); extra['att_dims'] = torch.where(ok[..., None], dims, torch.zeros_like(dims)); extra['att_ok'] = ok
            if self.dual_path:
                ym, yl = axr[1], axr[2]; yt = y[..., :2]
                g = (0.5 * ((yt - ym) / yl.exp()) ** 2 + yl + 0.5 * math.log(2 * math.pi)).sum(-1)
                extra['aux_att'] = torch.where(ok, g, torch.zeros_like(g)); extra['aux_e'] = PM.blocknorm(ax[0])
        return out, o_dir, e_pred, extra


def att_nll(pi, mu, ls, y):
    """diagonal GMM: joint NLL [..] and per-dimension marginal NLL [.., 3] of y [.., 3]"""
    lw = F.log_softmax(pi, -1); lp = -0.5 * (((y[..., None, :] - mu) / ls.exp()) ** 2 + 2 * ls + math.log(2 * math.pi))
    joint = -torch.logsumexp(lw + lp.sum(-1), -1); dims = -torch.logsumexp(lw[..., None] + lp, -2)
    return joint, dims


def make4(cfg):
    return GenModel4(**{k: cfg[k] for k in CFG4_KEYS if k in cfg})


def flags_off(m):
    return not getattr(m, 'any4', False)


def compat_cfg4(emb=False, sem=False):
    return dict(PM.compat_cfg(emb, sem))


def load_gseb4(pt, js, emb=False, sem=False):
    """GSEB checkpoint -> GenModel4 (flags off) through the GenModel3 compat configuration (== p3_model.load_gseb_compat with GenModel4)"""
    jj = json.load(open(js)); pass
    m = make4(compat_cfg4(emb, sem)).to(DEV); sd = torch.load(pt, map_location=DEV); r = m.load_state_dict(sd, strict=False)
    new = {k for k in m.state_dict() if k not in sd}; assert set(r.missing_keys) == new and not r.unexpected_keys, (r.missing_keys, r.unexpected_keys)
    assert all(k.split('.')[0] in ('sem_enc', 'sem_null', 'Sc', 'Sf', 'Se') or k.startswith('eh_') for k in new), new
    m.eval(); fmu, fsd = np.asarray(jj['fmu'], np.float32), np.asarray(jj['fsd'], np.float32)
    return m, np.array(jj['dev_sd']), (np.array(jj['brow_logmu'], np.float32), np.array(jj['brow_logsd'], np.float32)), fmu, fsd, C.fmd5(pt), jj


def load4(pt, js):
    """GenModel4 checkpoint (json cfg4) or GenModel3 checkpoint (json cfg3 -> GenModel4 with every flag off); strict state_dict load"""
    jj = json.load(open(js)); pass
    m = make4(jj.get('cfg4') or jj['cfg3']).to(DEV); m.load_state_dict(torch.load(pt, map_location=DEV)); m.eval()
    fmu, fsd = np.asarray(jj['fmu'], np.float32), np.asarray(jj['fsd'], np.float32)
    meta = C.data().meta; assert np.allclose(fmu, meta['fmu'], atol=1e-6) and np.allclose(fsd, meta['fsd'], atol=1e-6)
    return m, np.array(jj['dev_sd']), (np.array(jj['brow_logmu'], np.float32), np.array(jj['brow_logsd'], np.float32)), fmu, fsd, C.fmd5(pt), jj


def load_partial4(model, ckpt):
    """== p3_model.load_partial for GenModel4"""
    return PM.load_partial(model, ckpt)


# ------------------------------------------------------------------ teacher-forced data
def build4(ids, sg, fr, c_slot, K, meta, EMT=None, at=None):
    """p3_model.build3 + per-segment attribute targets T['att'] (z space, 0 where missing) and T['att_ok']"""
    T, W, H = PM.build3(ids, sg, fr, c_slot, K, meta, EMT)
    if at is not None:
        D = C.data(); rows = np.concatenate([np.arange(D.spans[i]['ss'], D.spans[i]['ss'] + D.spans[i]['nseg']) for i in ids]); assert len(rows) == len(T['sid'])
        T['att'] = torch.as_tensor(at['Z'][rows], device=DEV).float(); T['att_ok'] = torch.as_tensor(at['ok'][rows], device=DEV)
        H['att'] = C.amd5(at['Z'][rows]); H['att_ok'] = C.amd5(at['ok'][rows])
    return T, W, H


def batch4(model, bank, T, starts, null_win=None, sem_win=None, zero_speech=False):
    Bd = PM.batch3(model, bank, T, starts, null_win, sem_win, zero_speech)
    if 'att' in T: Bd['att'] = T['att'][Bd['f']]; Bd['att_ok'] = T['att_ok'][Bd['f']]
    return Bd


def tf_loss4(model, bank, T, starts, BM_t, null_p=0.0, sem_p=0.0, emb_w=0.0, p_ss=1.0, null_all=False, sem_all=False, zero_speech=False, kin_zero=False, pc_none=False):
    """flags off -> p3_model.tf_loss3 (+ empty extra).  Otherwise: per-head NLLs [B, L] (incl. 'att'), objective (heads + emb_w InfoNCE(e_pred) + E3 aux terms),
    class logits, targets, InfoNCE rows, batch dict, e_pred, extra.  Speech null drawn on the global RNG first, semantic null on the aux generator (== tf_loss3)."""
    if flags_off(model):
        o, obj, o_dir, d, nce, Bd, ehat = PM.tf_loss3(model, bank, T, starts, BM_t, null_p, sem_p, emb_w, null_all, sem_all, zero_speech, kin_zero, pc_none)
        return o, obj, o_dir, d, nce, Bd, ehat, {}
    nw = None
    if null_p > 0 or null_all:
        nw = torch.ones(len(starts), dtype=torch.bool, device=DEV) if null_all else (torch.rand(len(starts), device=DEV) < null_p)
    sw = None
    if sem_p > 0 or sem_all:
        sw = torch.ones(len(starts), dtype=torch.bool, device=DEV) if sem_all else (torch.rand(len(starts), device=DEV, generator=model.aux()) < sem_p)
    Bd = batch4(model, bank, T, starts, nw, sw, zero_speech)
    o, o_dir, ehat, extra = model.forward_tf4(Bd, BM_t, p_ss, kin_zero, pc_none)
    obj = sum(v.mean() for v in o.values())
    nce = PM.infonce(ehat, Bd['em'], Bd['f'], model.emb_tau)
    obj = obj + emb_w * nce.mean()
    if model.dual_path:
        extra['nce_aux'] = PM.infonce(extra['aux_e'], Bd['em'], Bd['f'], model.emb_tau)
        obj = obj + model.aux_emb_w * extra['nce_aux'].mean() + model.aux_att_w * extra['aux_att'].mean()
    return o, obj, o_dir, Bd['dir'], nce, Bd, ehat, extra


@torch.no_grad()
def val_nll4(model, bank, T, W, BM_t, emb_w=0.0, p_ss=1.0, null_all=False, sem_all=False, zero_speech=False, kin_zero=False, pc_none=False, want_logp=False, chunk=512):
    """flags off -> p3_model.val_nll3.  Otherwise the same rows / sums (last position of every window) + attribute NLL (joint and per dim, valid rows),
    E3 aux terms; 'total' = sum of head NLLs incl. 'att'; 'objective' = total + emb_w emb (+ aux_emb_w emb_aux + aux_att_w aux_att)."""
    if flags_off(model):
        r, rows, ex = PM.val_nll3(model, bank, T, W, BM_t, emb_w, null_all, sem_all, zero_speech, kin_zero, pc_none, want_logp, chunk); return r, rows, ex
    was = model.training; model.eval(); tot = {}; n = 0; top1 = 0.0; rows = []; nce = []; etop = []; LP = []; AD = []; AOK = []; NA_ = []; AA = []; AJ = []
    for i in range(0, len(W), chunk):
        o, _, o_dir, d, _, Bd, ehat, extra = tf_loss4(model, bank, T, W[i:i + chunk], BM_t, p_ss=p_ss, null_all=null_all, sem_all=sem_all, zero_speech=zero_speech,
                                                      kin_zero=kin_zero, pc_none=pc_none)
        for k, v in o.items(): tot[k] = tot.get(k, 0.0) + float(v[:, -1].sum())
        top1 += float((o_dir[:, -1].argmax(-1) == d[:, -1]).sum()); n += len(W[i:i + chunk])
        rows.append(np.c_[o['dir'][:, -1].cpu().numpy(), (o_dir[:, -1].argmax(-1) == d[:, -1]).cpu().numpy()])
        if want_logp: LP.append(F.log_softmax(o_dir[:, -1].float(), -1).cpu().numpy())
        Bn, L = Bd['Bn'], Bd['L']; e_last = ehat.reshape(Bn, L, -1)[:, -1]; t_last = Bd['em'].reshape(Bn, L, -1)[:, -1]; f_last = Bd['f'].reshape(Bn, L)[:, -1]
        nce.append(PM.infonce(e_last, t_last, f_last, model.emb_tau).cpu().numpy())
        etop.append(((e_last @ t_last.T).argmax(1) == torch.arange(Bn, device=DEV)).float().cpu().numpy())
        if 'att_dims' in extra:
            AD.append(extra['att_dims'][:, -1].cpu().numpy()); AOK.append(extra['att_ok'][:, -1].cpu().numpy()); AJ.append(o['att'][:, -1].cpu().numpy())
        if model.dual_path:
            a_last = extra['aux_e'].reshape(Bn, L, -1)[:, -1]; NA_.append(PM.infonce(a_last, t_last, f_last, model.emb_tau).cpu().numpy())
            AA.append(extra['aux_att'][:, -1].cpu().numpy())
    model.train(was); r = {k: v / n for k, v in tot.items()}; r['total'] = sum(r.values()); r['top1_dir'] = top1 / n
    r['emb'] = float(np.concatenate(nce).mean()); r['emb_top1_chunk'] = float(np.concatenate(etop).mean())
    r['objective'] = r['total'] + emb_w * r['emb']
    if AD:
        ad = np.concatenate(AD); aok = np.concatenate(AOK)
        r['att_joint_valid'] = float(tot['att'] / max(int(aok.sum()), 1)); r['att_dims_valid'] = (ad[aok].mean(0)).tolist(); r['att_valid_share'] = float(aok.mean())
    if NA_:
        r['emb_aux'] = float(np.concatenate(NA_).mean()); r['aux_att'] = float(np.concatenate(AA).mean())
        r['objective'] = r['objective'] + model.aux_emb_w * r['emb_aux'] + model.aux_att_w * r['aux_att']
    ex = dict(nce=np.concatenate(nce), etop=np.concatenate(etop), logp=np.concatenate(LP) if LP else None,
              att_dims=np.concatenate(AD) if AD else None, att_ok=np.concatenate(AOK) if AOK else None, att_joint=np.concatenate(AJ) if AJ else None)
    return r, np.concatenate(rows), ex


# ------------------------------------------------------------------ rollout
def rollout4(model, bank, sid, t0, pose0, nseg, fmu, fsd, bm, reparam=False, prev=None, temp=1.0, cfg=1.0, gsem=1.0, lbias=None, want_ehat=False, want_att=True,
             att_seed=None, step_hook=None):
    """flags off -> p3b_core.rollout3b(..., gemb=gsem).  Intent-first loop: semantic window / z -> intent e (CFG g_sem) -> class head (audio CFG with the
    speech-null e) -> fine heads (+ Fe(e)) -> GenModel.sample (unchanged, legality bias) -> [E2] attributes from their own generator (seed att_seed, default
    torch.initial_seed() + 4004).  No e_m anywhere.  Returns the rollout3 dict + 'ehat' (the e fed downstream) + 'att' [B, S, 3] (z space, E2/E3)."""
    if flags_off(model):
        return B3.rollout3b(model, bank, sid, t0, pose0, nseg, fmu, fsd, bm, reparam=reparam, prev=prev, temp=temp, cfg=cfg, gemb=gsem, lbias=lbias, want_ehat=want_ehat)
    Bn = len(sid); dv = sid.device; fmu_t = torch.as_tensor(fmu, device=dv).float(); fsd_t = torch.as_tensor(fsd, device=dv).float()
    bm_t = (torch.as_tensor(bm[0], device=dv).float(), torch.as_tensor(bm[1], device=dv).float()); K = model.ncls
    assert len(fmu_t) == NF
    t = t0.clone(); pose = pose0.clone(); hist = []; use_u = float(cfg) != 1.0; use_g = float(gsem) != 1.0; g = float(gsem)
    do_att = bool(model.extra_attrs and want_att)
    if do_att:
        ag = torch.Generator(device=dv); ag.manual_seed(int(torch.initial_seed() + ATT_SEED_OFFSET) if att_seed is None else int(att_seed))
    if prev is None:
        pdir = torch.full((Bn,), K, device=dv, dtype=torch.long); pbk = torch.full((Bn,), NBK, device=dv, dtype=torch.long)
        pbl = torch.full((Bn,), 2, device=dv, dtype=torch.long); pfine = torch.zeros(Bn, NF, device=dv)
    else:
        pdir, pbk, pbl, pfine = prev
    out = dict(dev=[], fine=[], dir=[], bk=[], bl=[], t=[], dur=[], pose=[], brel=[]); EH = []; AT = []; ones = torch.ones(Bn, dtype=torch.bool, device=dv)
    kb = None if lbias is None else (lambda d_: lbias[d_])
    for k in range(nseg):
        st, hub, devn = bank.state(sid, t, pose)
        x = model.inputs(pdir, pbk, pbl, pfine, st, hub)
        hist.append(x); hist = hist[-CTX:]
        h = model.bb(torch.stack(hist, 1))[:, -1]
        es = bank.es(sid, t); semwin = bank.sem(sid, t); z = model.sem_z(semwin)
        ec, axc = model.intent(st, hub, es, pfine, pdir, None, z)
        if use_g:
            zn = model.sem_null.expand_as(z); en, axn = model.intent(st, hub, es, pfine, pdir, None, zn); e = PM.blocknorm(en + g * (ec - en))
        else:
            e = ec
        o_dir = model.class_logits4(st, hub, es, pfine, pdir, z, e)
        if use_u:
            ecu, _ = model.intent(st, hub, es, pfine, pdir, ones, z)
            if use_g: enu, _ = model.intent(st, hub, es, pfine, pdir, ones, zn); eu = PM.blocknorm(enu + g * (ecu - enu))
            else: eu = ecu
            o_u = model.class_logits4(st, hub, es, pfine, pdir, z, eu, null=ones)
            o_dir = o_u + cfg * (o_dir - o_u)
        h0 = model.head_h(h, es)
        hh = h0 + model.Sf(z) + model.Fe(e)
        if step_hook is not None: step_hook(k, dict(z=z, ec=ec, en=en if use_g else None, e=e, o_dir=o_dir, hh=hh, h0=h0, st=st, hub=hub, es=es, pfine=pfine, pdir=pdir, axc=axc,
                                                    axn=axn if use_g else None))
        dir_, bk, bl, fine, ex = model.sample(hh, o_dir, fmu_t, fsd_t, bm_t, temp=temp, reparam=reparam, kbias=kb)
        if do_att:
            fin8 = fine[:, ATT_IN]
            hc = hh if not use_g else h0 + model.Sf(z) + model.Fe(ec)
            pi, mu, ls = model.att_params(model.trunk3(hc, dir_, bk, bl), fin8, ec, z, axc)
            if use_g:
                pin, mun, _ = model.att_params(model.trunk3(h0 + model.Sf(zn) + model.Fe(en), dir_, bk, bl), fin8, en, zn, axn)
                pi = pin + g * (pi - pin); mu = mun + g * (mu - mun)
            if step_hook is not None: step_hook(k, dict(att_pi=pi, att_mu=mu, att_ls=ls, dir_=dir_, bk=bk, bl=bl, fine=fine))
            comp = torch.multinomial(F.softmax(pi.detach(), -1), 1, generator=ag)[:, 0]; ar = torch.arange(Bn, device=dv)
            AT.append((mu[ar, comp] + ls[ar, comp].exp() * torch.randn(Bn, NA, device=dv, generator=ag)).detach())
        if want_ehat: EH.append(e)
        raw = fine * fsd_t + fmu_t; dur = ex['dur']
        out['dev'].append(devn); out['fine'].append(raw); out['dir'].append(dir_); out['bk'].append(bk); out['bl'].append(bl)
        out['t'].append(t.clone()); out['dur'].append(dur); out['pose'].append(pose); out['brel'].append(ex['brel'])
        pose = torch.cat([pose[:, :6] + raw[:, :6], raw[:, 22:24].clamp(min=0)], 1); t = t + dur
        pdir, pbk, pbl, pfine = dir_, bk, bl, fine
    out = {k: torch.stack(v, 1) for k, v in out.items()}
    if EH: out['ehat'] = torch.stack(EH, 1)
    if AT: out['att'] = torch.stack(AT, 1)
    out['prev'] = (pdir, pbk, pbl, pfine); out['pose_end'] = pose; out['t_end'] = t
    return out
