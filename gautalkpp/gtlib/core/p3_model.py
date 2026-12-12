#!/usr/bin/env python3
"""STEP P3-BASE (2)-(4): GenModel3, its data bank, teacher-forced helpers and the closed-loop rollout.
GenModel3 = p2b_model.GenModel (GSEB: K4 slot, bottleneck class head, e_s, joint speech null) unchanged + (new modules created under a saved /
restored CPU RNG state, so the base initialisation equals GSEB for the same seed):
  semantic channel (MANDATORY for new arms)  SemEncoder over the sem_frames window t-13..t+36 (5 x 10-frame means x 41 cols; D: input dropout 0.5 ->
      Linear(16, 4)) -> z; learned null sem_null; entries Sc (class-head input), Sf (fine-head state hh), Se (embedding head), each Linear(d, d) zero-init
  embedding head (G-EMB)  per-segment MLP on hub / pa, ev, x3 / e_s + own 4-d kinematic bottleneck (whole-channel dropout 0.5) + previous class
      (dropout 0.5) + Se(z) -> e_hat (3 x 64, each L2-normalised); InfoNCE vs e_m_target with in-batch negatives (tau 0.1)
  PoE class head (optional)  log_softmax(speech+semantic expert) + log_softmax(low-capacity state expert)
  backbone plugin  'tf' (V5 TfBackbone, class swapped to TfBB which only adds causal=...) or '/path/file.py:factory' (factory(d) -> module with
      forward(x [B, L, d], causal=True) -> [B, L, d])
  nulls  speech context (hub, pa, ev, x3 [null_x3], e_s) per window p_null (global RNG, as GSEB); semantic per window p_sem (aux generator);
         every new random draw (semantic null, D dropout, emb-head / PoE dropouts) uses the aux generator (seed + 7919)
rollout3(): copy of p2b_model.rollout + semantic window at generated times + e_hat + class CFG with separate audio / semantic weights
  o = o_ss + (cfg - 1)(o_ss - o_0s) + (g_sem - 1)(o_ss - o_s0)   (g_sem == 1: GSEB formula o_0s + cfg (o_ss - o_0s); cfg == g_sem == 1: no extra pass)
  fine heads: hh = hh_s0 + g_sem (hh - hh_s0); e_hat: per block normalize(e + (g_sem - 1)(e - e_s0)); legality mask = bk-logit bias (== p2c_lib.install_mask)."""
import math, json, importlib.util
from pathlib import Path
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as F
from gtlib.core import p3_common as P3
C = P3.C
from gtlib.core import p2b_model as P                                                                      # noqa: E402  (copy, unchanged)
M, V = C.M, C.V
from gtlib.s3.s3r4_model import NBK, STATE, CTX, TfBackbone, HUB_OFF                                # noqa: E402
DEV = P.DEV; K4 = M.K; NF = M.NF; NES = 192; NSEM = P3.D_SEM
PA, EV, XC, DEVC = C.PA_COLS, C.EV_COLS, C.X_COLS, C.DEV_COLS
AUX_OFFSET = 7919
CFG3_KEYS = ('ncls', 'emb', 'sem', 'poe', 'null_x3', 'backbone', 'd', 'emb_tau', 'p_null', 'p_sem', 'd_proj', 'st_hidden')


# ------------------------------------------------------------------ backbone plugins
class TfBB(TfBackbone):
    """V5 / L2V2 TfBackbone (same parameters, same module names); causal=True calls the original forward (bit-exact)"""
    def forward(self, x, causal=True):
        if causal: return TfBackbone.forward(self, x)
        return self.enc(x + self.pos[:, :x.shape[1]])


def tf_factory(d):
    return TfBB(d)


def backbone_factory(spec):
    """'tf' -> tf_factory; '/abs/path/file.py:fn' -> fn loaded from that file"""
    if spec in (None, 'tf'): return tf_factory
    path, fn = str(spec).rsplit(':', 1); p = Path(path).resolve(); assert p.exists(), p
    sp = importlib.util.spec_from_file_location(f'p3_bb_{p.stem}', str(p)); mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
    return getattr(mod, fn)


def n_params(m):
    return int(sum(p.numel() for p in m.parameters()))


def v5_backbone_params(d=192):
    st = torch.get_rng_state(); n = n_params(TfBackbone(d)); torch.set_rng_state(st); return n


@torch.no_grad()
def check_backbone(bb, d=192, L=CTX, B=3, tol=1e-5, dev=DEV, seed=0):
    """shape, causality (perturbing positions > i leaves outputs <= i unchanged), causal=False runs, parameter count vs the V5 backbone"""
    g = torch.Generator(device='cpu').manual_seed(seed); bb = bb.to(dev); was = bb.training; bb.eval()
    x = torch.randn(B, L, d, generator=g).to(dev); y = bb(x); res = dict(shape_ok=bool(tuple(y.shape) == (B, L, d)))
    worst = 0.0
    for i in range(L - 1):
        x2 = x.clone(); x2[:, i + 1:] = torch.randn(B, L - i - 1, d, generator=g).to(dev); y2 = bb(x2)
        worst = max(worst, float((y2[:, :i + 1] - y[:, :i + 1]).abs().max()))
    res['causal_maxabs'] = worst; res['causal_ok'] = bool(worst <= tol)
    try:
        yn = bb(x, causal=False); res['noncausal_ok'] = bool(tuple(yn.shape) == (B, L, d)); res['noncausal_differs'] = bool((yn - y).abs().max() > tol)
    except TypeError as e:
        res['noncausal_ok'] = False; res['noncausal_error'] = str(e)
    res['n_params'] = n_params(bb); res['n_params_v5'] = v5_backbone_params(d); res['ratio_to_v5'] = res['n_params'] / res['n_params_v5']
    res['within_20pct'] = bool(0.8 <= res['ratio_to_v5'] <= 1.2); bb.train(was)
    res['pass_'] = bool(res['shape_ok'] and res['causal_ok'] and res['noncausal_ok'])
    return res


# ------------------------------------------------------------------ semantic encoder / experts
class SemEncoder(nn.Module):
    """[.., 5, 41] sub-window means -> z [.., d].  L (17), P (6), has_text / has_word (2) as is; D (16): input dropout p_drop -> Linear(16, d_proj)"""
    def __init__(self, d=192, d_proj=4, p_drop=0.5):
        super().__init__(); self.p_drop = float(p_drop); self.dproj = nn.Linear(16, d_proj)
        self.mlp = nn.Sequential(nn.Linear(P3.SEM_POOL[0] * (17 + d_proj + 6 + 2), d), nn.GELU(), nn.Linear(d, d))

    def forward(self, w, gen=None):
        Lx, Dx, Px, Hx = w[..., 0:17], w[..., 17:33], w[..., 33:39], w[..., 39:41]
        if self.training and self.p_drop > 0:
            keep = (torch.rand(Dx.shape, device=Dx.device, generator=gen) >= self.p_drop).to(Dx.dtype); Dx = Dx * keep / (1 - self.p_drop)
        return self.mlp(torch.cat([Lx, self.dproj(Dx), Px, Hx], -1).flatten(-2))


def null_sp21(sp, nm, null_x3):
    nz = 21 if null_x3 else 18
    return torch.cat([torch.where(nm, torch.zeros_like(sp[..., :nz]), sp[..., :nz]), sp[..., nz:]], -1)


class SpeechSemExpert(nn.Module):
    """PoE speech+semantic expert: hub (LN+Linear) + Linear(pa, ev, x3) + Linear_nobias(e_s) + Linear(own SemEncoder z) -> Linear-GELU-Linear -> K logits"""
    def __init__(self, ncls, d=192, d_proj=4, sem=True, null_x3=True):
        super().__init__(); self.ncls = int(ncls); self.sem = bool(sem); self.null_x3 = bool(null_x3)
        self.hub = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, d)); self.sp = nn.Linear(21, d); self.es = nn.Linear(NES, d, bias=False); self.null = nn.Parameter(torch.zeros(d))
        if self.sem: self.sem_enc = SemEncoder(d, d_proj); self.sem_null = nn.Parameter(torch.zeros(d)); self.sproj = nn.Linear(d, d)
        self.out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, self.ncls))

    def forward(self, hub, sp21, es, semwin=None, null=None, snull=None, gen=None):
        h = self.hub(hub); e = self.es(es)
        if null is not None:
            nm = null[..., None]; h = torch.where(nm, self.null.expand_as(h), h); e = torch.where(nm, torch.zeros_like(e), e); sp21 = null_sp21(sp21, nm, self.null_x3)
        x = h + self.sp(sp21) + e
        if self.sem:
            z = self.sem_enc(semwin, gen)
            if snull is not None: z = torch.where(snull[..., None], self.sem_null.expand_as(z), z)
            x = x + self.sproj(z)
        return self.out(x)


class StateExpert(nn.Module):
    """PoE low-capacity state expert: Linear(18, 4) bottleneck (whole-channel dropout 0.5) -> Linear(4, h) + prev-class embedding h (dropout 0.5) -> h GELU K"""
    def __init__(self, ncls, h=32, p_kin=0.5, p_pc=0.5):
        super().__init__(); self.ncls = int(ncls); self.p_kin, self.p_pc = p_kin, p_pc
        self.k4 = nn.Linear(18, 4); self.kup = nn.Linear(4, h); self.pc = nn.Embedding(self.ncls + 1, h); self.out = nn.Sequential(nn.Linear(h, h), nn.GELU(), nn.Linear(h, self.ncls))

    def forward(self, kin18, pdir, gen=None, kin_zero=False, pc_none=False):
        kc = self.kup(self.k4(kin18)); pc = pdir
        if self.training:
            keep = (torch.rand(kc.shape[:-1], device=kc.device, generator=gen) >= self.p_kin).to(kc.dtype)[..., None]; kc = kc * keep / (1 - self.p_kin)
            pc = torch.where(torch.rand(pdir.shape, device=pdir.device, generator=gen) < self.p_pc, torch.full_like(pdir, self.ncls), pdir)
        if kin_zero: kc = torch.zeros_like(kc)
        if pc_none: pc = torch.full_like(pdir, self.ncls)
        return self.out(kc + self.pc(pc))


# ------------------------------------------------------------------ GenModel3
class GenModel3(P.GenModel):
    def __init__(self, ncls=4, emb=True, sem=True, poe=False, null_x3=True, backbone='tf', d=192, emb_tau=0.1, p_null=0.15, p_sem=0.20, d_proj=4, st_hidden=32):
        super().__init__(ncls, es=True, cls_head='bottleneck', d=d)
        self.cfg3 = dict(ncls=int(ncls), emb=bool(emb), sem=bool(sem), poe=bool(poe), null_x3=bool(null_x3), backbone=backbone or 'tf', d=int(d), emb_tau=float(emb_tau),
                         p_null=float(p_null), p_sem=float(p_sem), d_proj=int(d_proj), st_hidden=int(st_hidden))
        self.emb_on, self.sem_on, self.poe_on, self.null_x3 = bool(emb), bool(sem), bool(poe), bool(null_x3)
        self.p_null, self.p_sem, self.emb_tau = float(p_null), float(p_sem), float(emb_tau)
        st = torch.get_rng_state()
        if backbone in (None, 'tf'): self.bb.__class__ = TfBB                               # same object, same parameters; adds the causal flag
        else: self.bb = backbone_factory(backbone)(d)
        if self.sem_on:
            self.sem_enc = SemEncoder(d, d_proj); self.sem_null = nn.Parameter(torch.zeros(d)); self.Sc = nn.Linear(d, d); self.Sf = nn.Linear(d, d)
            if self.emb_on: self.Se = nn.Linear(d, d)
        if self.emb_on:
            self.eh_hub = nn.Sequential(nn.LayerNorm(640), nn.Linear(640, d)); self.eh_sp = nn.Linear(21, d); self.eh_es = nn.Linear(NES, d, bias=False)
            self.eh_k4 = nn.Linear(18, 4); self.eh_kup = nn.Linear(4, d); self.eh_pc = nn.Embedding(self.ncls + 1, d); self.eh_null = nn.Parameter(torch.zeros(d))
            self.eh_out = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, NES))
        if self.poe_on:
            self.expert = SpeechSemExpert(self.ncls, d, d_proj, sem=self.sem_on, null_x3=self.null_x3); self.st_expert = StateExpert(self.ncls, st_hidden)
        torch.set_rng_state(st)
        with torch.no_grad():
            for nm in ('Sc', 'Sf', 'Se'):
                if hasattr(self, nm): getattr(self, nm).weight.zero_(); getattr(self, nm).bias.zero_()
        self._gen = None; self._aux_seed = AUX_OFFSET

    # -------------------------------------------------------------- aux RNG (all new random draws)
    def set_aux_seed(self, seed):
        self._aux_seed = int(seed) + AUX_OFFSET; self._gen = None

    def aux(self):
        if self._gen is None:
            dev = next(self.parameters()).device; self._gen = torch.Generator(device=dev); self._gen.manual_seed(self._aux_seed)
        return self._gen

    # -------------------------------------------------------------- speech null incl. x3 (null_x3)
    def inputs_null(self, pdir, pbk, pbl, pfine26, state):
        stn = state.clone(); stn[..., C.PA_COLS] = 0; stn[..., C.EV_COLS] = 0
        if self.null_x3: stn[..., C.X_COLS] = 0
        return self.e_dir(pdir) + self.e_bk(pbk) + self.e_bl(pbl) + self.e_fine(pfine26[..., self.iin]) + self.e_state(stn) + self.null_sp

    def input_parts(self, pdir, pbk, pbl, pfine26, state, hub):
        """(motion part, context part) with motion + context == inputs() up to float rounding (for masked pre-training)"""
        return (self.e_dir(pdir) + self.e_bk(pbk) + self.e_bl(pbl) + self.e_fine(pfine26[..., self.iin]), self.e_state(state) + self.e_hub(hub))

    def sp21(self, state):
        return torch.cat([state[..., PA], state[..., EV], state[..., XC]], -1)

    def kin18(self, state, pfine26):
        return torch.cat([state[..., DEVC], pfine26[..., self.iin]], -1)

    # -------------------------------------------------------------- class head (GSEB bottleneck + Sc(z) | PoE)
    def cls_input(self, state, hub, es, pfine26, pdir, null=None, zc=None, kin_zero=False, pc_none=False):
        """== p2b_model.GenModel.cls_input (same ops, same global-RNG draws) + x3 null option + Sc(z) + state-shortcut probes"""
        sp = torch.cat([state[..., C.PA_COLS], state[..., C.EV_COLS], state[..., C.X_COLS]], -1)
        kin = torch.cat([state[..., C.DEV_COLS], pfine26[..., self.iin]], -1)
        kc = self.cb_kup(self.cb_k4(kin)); pc = pdir
        if self.training:
            keep = (torch.rand(kc.shape[:-1], device=kc.device) >= self.p_kin).to(kc.dtype)[..., None]; kc = kc * keep / (1 - self.p_kin)
            pc = torch.where(torch.rand(pdir.shape, device=pdir.device) < self.p_pc, torch.full_like(pdir, self.ncls), pdir)
        if kin_zero: kc = torch.zeros_like(kc)
        if pc_none: pc = torch.full_like(pdir, self.ncls)
        hubc = self.cb_hub(hub); esc = self.cb_es(es)
        if null is not None:
            nm = null[..., None]
            hubc = torch.where(nm, self.cb_null.expand_as(hubc), hubc); esc = torch.where(nm, torch.zeros_like(esc), esc)
            sp = null_sp21(sp, nm, self.null_x3)
        x = hubc + self.cb_sp(sp) + esc + kc + self.cb_pc(pc)
        return x if zc is None else x + zc

    def class_logits3(self, state, hub, es, pfine26, pdir, z=None, semwin=None, null=None, snull=None, kin_zero=False, pc_none=False):
        """non-PoE: cb_out(cls_input + Sc(z)) with z already semantic-nulled by the caller; PoE: expert (own semantic encoder, snull) + state expert"""
        if not self.poe_on:
            zc = self.Sc(z) if (self.sem_on and z is not None) else None
            return self.cb_out(self.cls_input(state, hub, es, pfine26, pdir, null, zc, kin_zero, pc_none))
        g = self.aux() if self.training else None
        ls = F.log_softmax(self.expert(hub, self.sp21(state), es, semwin, null, snull, g), -1)
        lt = F.log_softmax(self.st_expert(self.kin18(state, pfine26), pdir, g, kin_zero, pc_none), -1)
        return ls + lt

    # -------------------------------------------------------------- semantic channel / embedding head
    def sem_z(self, semwin, snull=None):
        z = self.sem_enc(semwin, self.aux() if self.training else None)
        return z if snull is None else torch.where(snull[..., None], self.sem_null.expand_as(z), z)

    def emb_head(self, state, hub, es, pfine26, pdir, null=None, ze=None, kin_zero=False, pc_none=False):
        sp = self.sp21(state); kc = self.eh_kup(self.eh_k4(self.kin18(state, pfine26))); pc = pdir
        if self.training:
            g = self.aux()
            keep = (torch.rand(kc.shape[:-1], device=kc.device, generator=g) >= self.p_kin).to(kc.dtype)[..., None]; kc = kc * keep / (1 - self.p_kin)
            pc = torch.where(torch.rand(pdir.shape, device=pdir.device, generator=g) < self.p_pc, torch.full_like(pdir, self.ncls), pdir)
        if kin_zero: kc = torch.zeros_like(kc)
        if pc_none: pc = torch.full_like(pdir, self.ncls)
        hubc = self.eh_hub(hub); esc = self.eh_es(es)
        if null is not None:
            nm = null[..., None]; hubc = torch.where(nm, self.eh_null.expand_as(hubc), hubc); esc = torch.where(nm, torch.zeros_like(esc), esc); sp = null_sp21(sp, nm, self.null_x3)
        x = hubc + self.eh_sp(sp) + esc + kc + self.eh_pc(pc)
        if ze is not None: x = x + ze
        return blocknorm(self.eh_out(x))

    # -------------------------------------------------------------- teacher-forced forward (copy of GenModel.loss from o_dir on)
    def forward_tf(self, Bd, bm, kin_zero=False, pc_none=False):
        """Bd from batch3.  Global-RNG order == p2b_model batch()+loss(): class-head input (bottleneck dropouts) before the backbone (dropout)."""
        Bn, L = Bd['Bn'], Bd['L']
        z = self.sem_z(Bd['semwin'], Bd['snull_flat']) if self.sem_on else None
        if self.poe_on:
            o_dir = self.class_logits3(Bd['st'], Bd['hub'], Bd['es_flat'], Bd['pfine'], Bd['pdir'], z, Bd['semwin'], Bd['null_flat'], Bd['snull_flat'], kin_zero, pc_none).reshape(Bn, L, -1)
        else:
            zc = self.Sc(z) if z is not None else None
            cls_x = self.cls_input(Bd['st'], Bd['hub'], Bd['es_flat'], Bd['pfine'], Bd['pdir'], Bd['null_flat'], zc, kin_zero, pc_none).reshape(Bn, L, -1)
        h = self.bb(Bd['x']); hh = self.head_h(h, Bd['es'], Bd['null'])
        if z is not None: hh = hh + self.Sf(z.reshape(Bn, L, -1))
        if not self.poe_on: o_dir = self.cb_out(cls_x)
        out = self.heads_nll(hh, o_dir, Bd['dir'], Bd['bk'], Bd['bl'], Bd['fine'], Bd['ex'], bm)
        ehat = None
        if self.emb_on:
            ehat = self.emb_head(Bd['st'], Bd['hub'], Bd['es_flat'], Bd['pfine'], Bd['pdir'], Bd['null_flat'], self.Se(z) if z is not None else None, kin_zero, pc_none)
        return out, o_dir, ehat

    def heads_nll(self, hh, o_dir, dir_, bk, bl, fine, ex, bm):
        """== p2b_model.GenModel.loss after o_dir (same ops and order)"""
        h1 = hh + self.c_dir(dir_); o_bk = self.h_bk(h1); h2 = h1 + self.c_bk(bk); o_bl = self.h_bl(h2); h3 = h2 + self.c_bl(bl)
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
        return out


def blocknorm(e):
    return F.normalize(e.reshape(*e.shape[:-1], 3, 64), dim=-1).reshape(*e.shape[:-1], NES)


def make3(cfg):
    return GenModel3(**{k: cfg[k] for k in CFG3_KEYS if k in cfg})


def compat_cfg(emb=True, sem=True):
    """GSEB-compatible configuration (gate G-ROLL: emb head present / weight 0, semantic projections zero, PoE off, x3 not nulled)"""
    return dict(ncls=4, emb=emb, sem=sem, poe=False, null_x3=False, backbone='tf')


def load_gseb_compat(pt, js, emb=True, sem=True):
    """GenModel3 compat + a GSEB checkpoint (strict=False: only the new modules may be missing; nothing unexpected)"""
    jj = json.load(open(js)); pass
    m = make3(compat_cfg(emb, sem)).to(DEV); sd = torch.load(pt, map_location=DEV); r = m.load_state_dict(sd, strict=False)
    new = {k for k in m.state_dict() if k not in sd}; assert set(r.missing_keys) == new and not r.unexpected_keys, (r.missing_keys, r.unexpected_keys)
    assert all(k.split('.')[0] in ('sem_enc', 'sem_null', 'Sc', 'Sf', 'Se') or k.startswith('eh_') for k in new), new
    m.eval(); fmu, fsd = np.asarray(jj['fmu'], np.float32), np.asarray(jj['fsd'], np.float32)
    return m, np.array(jj['dev_sd']), (np.array(jj['brow_logmu'], np.float32), np.array(jj['brow_logsd'], np.float32)), fmu, fsd, C.fmd5(pt), dict(missing=sorted(new))


def load3(pt, js):
    jj = json.load(open(js)); pass
    m = make3(jj['cfg3']).to(DEV); m.load_state_dict(torch.load(pt, map_location=DEV)); m.eval()
    fmu, fsd = np.asarray(jj['fmu'], np.float32), np.asarray(jj['fsd'], np.float32)
    meta = C.data().meta; assert np.allclose(fmu, meta['fmu'], atol=1e-6) and np.allclose(fsd, meta['fsd'], atol=1e-6)
    return m, np.array(jj['dev_sd']), (np.array(jj['brow_logmu'], np.float32), np.array(jj['brow_logsd'], np.float32)), fmu, fsd, C.fmd5(pt), jj


def load_partial(model, ckpt):
    """MLM / any init: load the keys with the same name and shape; returns dict(loaded, missing, unexpected, shape_mismatch, md5)"""
    sd = torch.load(ckpt, map_location=DEV); own = model.state_dict(); ok = {k: v for k, v in sd.items() if k in own and tuple(own[k].shape) == tuple(v.shape)}
    model.load_state_dict(ok, strict=False)
    return dict(ckpt=str(ckpt), md5=C.fmd5(ckpt), loaded=sorted(ok), missing=sorted(k for k in own if k not in ok),
                unexpected=sorted(k for k in sd if k not in own), shape_mismatch=sorted(k for k in sd if k in own and tuple(own[k].shape) != tuple(sd[k].shape)))


# ------------------------------------------------------------------ bank with e_s and the semantic frame table
class BankSem(P.BankES):
    def __init__(self, frames_list, meta, dev_sd=None, es=True, sem=True):
        super().__init__(frames_list, meta, dev_sd, es)
        self.SEM = torch.from_numpy(np.concatenate([np.asarray(f['sem'], np.float16) for f in frames_list])).to(DEV) if sem else None

    def sem(self, sid, t):
        """HuBERT-aligned semantic window (frames t-13..t+36 clamped to the stream) -> [B, 5, 41] 10-frame means (float32)"""
        L = self.len[sid]; g0 = self.start[sid]
        hi = g0[:, None] + torch.minimum(torch.clamp(t[:, None] + HUB_OFF.to(DEV)[None], min=0), (L - 1)[:, None])
        return self.SEM[hi].float().reshape(len(t), P3.SEM_POOL[0], P3.SEM_POOL[1], NSEM).mean(2)


def add_sem(frs, ids, kind='true'):
    """frame dicts + 'sem' (P3.sem_span of the span, kind true / swap / neu); returns new dicts"""
    out = []
    for f, j in zip(frs, ids):
        g = dict(f); g['sem'] = P3.sem_span(j, kind); assert len(g['sem']) == len(f['L1']); out.append(g)
    return out


# ------------------------------------------------------------------ teacher-forced data
def build3(ids, sg, fr, c_slot, K, meta, EMT=None):
    """p2b_model.build + per-segment e_m_target rows (T['em'])"""
    T, W, H = P.build(ids, sg, fr, c_slot, K, meta)
    if EMT is not None:
        E, R = EMT; D = C.data(); rows = np.concatenate([np.arange(D.spans[i]['ss'], D.spans[i]['ss'] + D.spans[i]['nseg']) for i in ids])
        assert R[rows].all() and len(rows) == len(T['sid']); T['em'] = torch.as_tensor(E[rows], device=DEV).float(); H['em'] = C.amd5(E[rows])
    return T, W, H


def batch3(model, bank, T, starts, null_win=None, sem_win=None, zero_speech=False):
    """p2b_model.batch (same gathers) + semantic windows / semantic null + e_m targets; returns a dict for GenModel3.forward_tf"""
    ix = torch.as_tensor(starts, device=DEV)[:, None] + torch.arange(CTX, device=DEV)[None]; Bn, L = ix.shape; f = ix.reshape(-1)
    st, hub, _ = bank.state(T['sid'][f], T['t'][f], T['pose'][f])
    if zero_speech:
        st = st.clone(); st[:, C.PA_COLS] = 0; st[:, C.EV_COLS] = 0; hub = torch.zeros_like(hub)
    null = None if null_win is None else null_win[:, None].expand(Bn, L).reshape(-1)
    x = model.inputs(T['pdir'][f], T['pbk'][f], T['pbl'][f], T['pfine'][f], st, hub, null).reshape(Bn, L, -1)
    es = bank.es(T['sid'][f], T['t'][f]).reshape(Bn, L, -1)
    if zero_speech: es = torch.zeros_like(es)
    snull = None if sem_win is None else sem_win[:, None].expand(Bn, L).reshape(-1)
    semwin = bank.sem(T['sid'][f], T['t'][f]) if model.sem_on else None
    ex = {k: T[k][ix] for k in ('dur', 'brel', 'browraw', 'apexraw')}
    return dict(x=x, dir=T['dir'][ix], bk=T['bk'][ix], bl=T['bl'][ix], fine=T['fine'][ix], ex=ex, es=es, es_flat=es.reshape(Bn * L, -1),
                null=None if null is None else null.reshape(Bn, L), null_flat=null, snull_flat=snull, st=st, hub=hub, pfine=T['pfine'][f], pdir=T['pdir'][f],
                semwin=semwin, em=T['em'][f] if 'em' in T else None, f=f, Bn=Bn, L=L)


def infonce(ehat, em, f, tau):
    """InfoNCE of e_hat rows vs their e_m targets; negatives = every other row of the batch; rows of the same segment (f equal) masked"""
    lg = (ehat @ em.T) / (3.0 * tau); dup = f[:, None] == f[None, :]; dup.fill_diagonal_(False)
    lg = lg.masked_fill(dup, float('-inf'))
    return F.cross_entropy(lg, torch.arange(len(f), device=lg.device), reduction='none')


def tf_loss3(model, bank, T, starts, BM_t, null_p=0.0, sem_p=0.0, emb_w=0.0, null_all=False, sem_all=False, zero_speech=False, kin_zero=False, pc_none=False):
    """per-head NLLs [B, L], objective, class logits, targets, InfoNCE rows (or None), batch dict.  Speech null draw on the global RNG first (== GSEB)."""
    nw = None
    if null_p > 0 or null_all:
        nw = torch.ones(len(starts), dtype=torch.bool, device=DEV) if null_all else (torch.rand(len(starts), device=DEV) < null_p)
    sw = None
    if model.sem_on and (sem_p > 0 or sem_all):
        sw = torch.ones(len(starts), dtype=torch.bool, device=DEV) if sem_all else (torch.rand(len(starts), device=DEV, generator=model.aux()) < sem_p)
    Bd = batch3(model, bank, T, starts, nw, sw, zero_speech)
    o, o_dir, ehat = model.forward_tf(Bd, BM_t, kin_zero, pc_none)
    obj = sum(v.mean() for v in o.values()); nce = None
    if model.emb_on:
        nce = infonce(ehat, Bd['em'], Bd['f'], model.emb_tau)
        if emb_w > 0: obj = obj + emb_w * nce.mean()
    return o, obj, o_dir, Bd['dir'], nce, Bd, ehat


@torch.no_grad()
def val_nll3(model, bank, T, W, BM_t, emb_w=0.0, null_all=False, sem_all=False, zero_speech=False, kin_zero=False, pc_none=False, want_logp=False, chunk=512):
    """p2b_model.val_nll (last position of every window; head NLLs, 'total' = their sum, class top-1) + InfoNCE / 512-way top-1 of e_hat on the last
    positions (negatives = the other windows of the chunk) and 'objective' = total + emb_w * emb.  rows [n, 2] = (class NLL, top-1); logp [n, K]"""
    was = model.training; model.eval(); tot = {}; n = 0; top1 = 0.0; rows = []; nce = []; etop = []; LP = []
    for i in range(0, len(W), chunk):
        o, _, o_dir, d, _, Bd, ehat = tf_loss3(model, bank, T, W[i:i + chunk], BM_t, null_all=null_all, sem_all=sem_all, zero_speech=zero_speech, kin_zero=kin_zero, pc_none=pc_none)
        for k, v in o.items(): tot[k] = tot.get(k, 0.0) + float(v[:, -1].sum())
        top1 += float((o_dir[:, -1].argmax(-1) == d[:, -1]).sum()); n += len(W[i:i + chunk])
        rows.append(np.c_[o['dir'][:, -1].cpu().numpy(), (o_dir[:, -1].argmax(-1) == d[:, -1]).cpu().numpy()])
        if want_logp: LP.append(F.log_softmax(o_dir[:, -1].float(), -1).cpu().numpy())
        if model.emb_on:
            Bn, L = Bd['Bn'], Bd['L']; e_last = ehat.reshape(Bn, L, -1)[:, -1]; t_last = Bd['em'].reshape(Bn, L, -1)[:, -1]; f_last = Bd['f'].reshape(Bn, L)[:, -1]
            nce.append(infonce(e_last, t_last, f_last, model.emb_tau).cpu().numpy())
            etop.append(((e_last @ t_last.T).argmax(1) == torch.arange(Bn, device=DEV)).float().cpu().numpy())
    model.train(was); r = {k: v / n for k, v in tot.items()}; r['total'] = sum(r.values()); r['top1_dir'] = top1 / n
    if model.emb_on: r['emb'] = float(np.concatenate(nce).mean()); r['emb_top1_chunk'] = float(np.concatenate(etop).mean())
    r['objective'] = r['total'] + (emb_w * r['emb'] if model.emb_on else 0.0)
    extra = dict(nce=np.concatenate(nce) if nce else None, etop=np.concatenate(etop) if etop else None, logp=np.concatenate(LP) if LP else None)
    return r, np.concatenate(rows), extra


# ------------------------------------------------------------------ rollout
def rollout3(model, bank, sid, t0, pose0, nseg, fmu, fsd, bm, reparam=False, prev=None, temp=1.0, cfg=1.0, gsem=1.0, lbias=None, want_ehat=False):
    """p2b_model.rollout (V5 level-5 loop) for GenModel3: semantic window at generated times, e_hat, separate audio / semantic CFG, legality bias.
    The class head is the bottleneck head (+ Sc(z)) or PoE.  No RB3 hooks (not used in phase 3)."""
    Bn = len(sid); dv = sid.device; fmu_t = torch.as_tensor(fmu, device=dv).float(); fsd_t = torch.as_tensor(fsd, device=dv).float()
    bm_t = (torch.as_tensor(bm[0], device=dv).float(), torch.as_tensor(bm[1], device=dv).float()); K = model.ncls
    assert len(fmu_t) == NF
    t = t0.clone(); pose = pose0.clone(); hist = []; use_u = float(cfg) != 1.0; use_g = float(gsem) != 1.0
    assert not (use_g and not model.sem_on), 'g_sem != 1 needs the semantic channel'
    if prev is None:
        pdir = torch.full((Bn,), K, device=dv, dtype=torch.long); pbk = torch.full((Bn,), NBK, device=dv, dtype=torch.long)
        pbl = torch.full((Bn,), 2, device=dv, dtype=torch.long); pfine = torch.zeros(Bn, NF, device=dv)
    else:
        pdir, pbk, pbl, pfine = prev
    out = dict(dev=[], fine=[], dir=[], bk=[], bl=[], t=[], dur=[], pose=[], brel=[]); EH = []; ones = torch.ones(Bn, dtype=torch.bool, device=dv)
    kb = None if lbias is None else (lambda d_: lbias[d_])
    for k in range(nseg):
        st, hub, devn = bank.state(sid, t, pose)
        x = model.inputs(pdir, pbk, pbl, pfine, st, hub)
        hist.append(x); hist = hist[-CTX:]
        h = model.bb(torch.stack(hist, 1))[:, -1]
        es = bank.es(sid, t)
        semwin = bank.sem(sid, t) if model.sem_on else None
        z = model.sem_z(semwin) if model.sem_on else None
        hh = model.head_h(h, es)
        if z is not None: hh = hh + model.Sf(z)
        o_dir = model.class_logits3(st, hub, es, pfine, pdir, z, semwin)
        if use_u: o_u = model.class_logits3(st, hub, es, pfine, pdir, z, semwin, null=ones)
        if use_g:
            zn = model.sem_null.expand_as(z)
            o_n = model.class_logits3(st, hub, es, pfine, pdir, zn, semwin, snull=ones)
            g = o_dir; o_dir = g + (gsem - 1) * (g - o_n)
            if use_u: o_dir = o_dir + (cfg - 1) * (g - o_u)
            hh_n = model.head_h(h, es) + model.Sf(zn); hh = hh_n + gsem * (hh - hh_n)
        elif use_u:
            o_dir = o_u + cfg * (o_dir - o_u)
        if want_ehat and model.emb_on:
            e = model.emb_head(st, hub, es, pfine, pdir, None, model.Se(z) if z is not None else None)
            if use_g: en = model.emb_head(st, hub, es, pfine, pdir, None, model.Se(zn)); e = blocknorm(e + (gsem - 1) * (e - en))
            EH.append(e)
        dir_, bk, bl, fine, ex = model.sample(hh, o_dir, fmu_t, fsd_t, bm_t, temp=temp, reparam=reparam, kbias=kb)
        raw = fine * fsd_t + fmu_t; dur = ex['dur']
        out['dev'].append(devn); out['fine'].append(raw); out['dir'].append(dir_); out['bk'].append(bk); out['bl'].append(bl)
        out['t'].append(t.clone()); out['dur'].append(dur); out['pose'].append(pose); out['brel'].append(ex['brel'])
        pose = torch.cat([pose[:, :6] + raw[:, :6], raw[:, 22:24].clamp(min=0)], 1); t = t + dur
        pdir, pbk, pbl, pfine = dir_, bk, bl, fine
    out = {k: torch.stack(v, 1) for k, v in out.items()}
    if EH: out['ehat'] = torch.stack(EH, 1)
    out['prev'] = (pdir, pbk, pbl, pfine); out['pose_end'] = pose; out['t_end'] = t
    return out
