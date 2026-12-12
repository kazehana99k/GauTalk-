#!/usr/bin/env python3
"""r30 Stage-0 shared library (statements unchanged where listed) with every path redirected to r30:
  A = C/s0 (gates / out / logs), RT = D/crit (runs / fold / gen / streams / style / work), P3_OUT = D/crit/work set BEFORE p3_common is imported.
  Style tables / chord constants are per subset tag: RT/style/STYLE_<tag>.npz, RT/style/CHORDSTATS_<tag>.json (r29 files only read for G-H2S-CODE).
  New: subset / half helpers (SUBSETS.json), crit md5 check against.
Copied unchanged: unit_folds, fit_spans, Style (file argument added), Holder, StyleAdd, FiLM, FiLMIn, wrap_model, new_params, StyleBank, load_base,
load_gen (json key 'base' as r29), act_proxy, real_act, VidSampler, vid_losses."""
from gtlib import paths as _gtpaths
import os, sys, json, time, hashlib, math
from pathlib import Path
import numpy as np
J = Path(_gtpaths.src('J')); C30 = J / 'r30_hdtf'; A = C30 / 's0'; RT = Path(_gtpaths.src('RT/r30_hdtf/crit'))
R29A = J / 'r29_vidstyle2'; R29RT = Path(_gtpaths.src('RT/r29_vidstyle2'))
pass
from gtlib.r3 import r3_common as RK                                                                      # noqa: E402
RK.setup('main')
from gtlib.rt import rt_common as K1                                                                     # noqa: E402
os.environ['P3_OUT'] = str(RT / 'work'); _gtpaths.mkdir(RT / 'work')
from gtlib.core import p3_common as P3                                                                     # noqa: E402
C = P3.C
assert str(C.P2B) == str(RT / 'work'), C.P2B
import torch, torch.nn as nn, torch.nn.functional as F                                     # noqa: E402
from gtlib.core import p3_model as PM                                                                      # noqa: E402
from gtlib.core import p4_model as P4M                                                                     # noqa: E402
from gtlib.core import p4_common as P4C                                                                    # noqa: E402
from gtlib.core import p3d_fix as FX                                                                       # noqa: E402
ST = FX.ST; DEV = PM.DEV; CTX = PM.CTX
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
FOLD_SEED = 20261017; NFOLD = 4; VAL_FOLD = 3; TRAIN_FOLDS = (0, 1, 2)
CRIT_FILE = C30 / 'R30_CRITERION.md'; CRIT_MD5 = 'b7f606a2b74731d707e8cbf10bf3cef9'
BASE_RUNS = J / 'sg/p4/train/runs'; MLM_RUNS = J / 'sg/p3/armsB/mlm/runs'
SUBSETS_FILE = A / 'out/SUBSETS.json'
JIT_SD = 0.15; EPS_A = 0.05; NSEG_VID = 44; V_VID = 8; R_SS = 2; R_IN = 4; WLEN = 500; WOFF_IN = 100; COVMIN = 400; KR = 60
for _d in ('runs', 'fold', 'gen', 'streams', 'rt_coll', 'style', 'work', 'mlm'): _gtpaths.mkdir(RT / _d)
for _d in ('gates', 'out', 'logs', 'eval/out'): _gtpaths.mkdir(A / _d)


def style_file(tag): return R29RT / 'style/STYLE.npz' if tag == 'R29' else RT / 'style' / f'STYLE_{tag}.npz'


def chord_file(tag): return R29RT / 'work/CHORDSTATS.json' if tag == 'R29' else RT / 'style' / f'CHORDSTATS_{tag}.json'


def subsets():
    return json.load(open(SUBSETS_FILE))


def subset_units(tag):
    """'ALL' = all 202 split 0-6 videos; '100' = folds 0-2 (152); else the frozen SUBSETS.json list"""
    if tag in ('ALL', 'FULL'): return None
    return set(subsets()['subsets'][tag]['units'])


def halves():
    s = subsets(); return set(s['halves']['A']), set(s['halves']['B'])


def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def check_crit():
    pass


# ------------------------------------------------------------------ folds (fit_spans)
def unit_folds(D=None):
    D = D or C.data(); units = []
    for s in range(7):
        ids, T, vid = C.split_info(s); units += [D.spans[int(j)]['unit'] for j in ids]
    fu = np.asarray(sorted(set(units))); perm = np.random.default_rng(FOLD_SEED).permutation(len(fu))
    return {str(fu[p]): i % NFOLD for i, p in enumerate(perm)}


def fit_spans(D=None):
    D = D or C.data(); uf = unit_folds(D); out = []
    for s in range(7):
        ids, T, vid = C.split_info(s)
        for j in ids: out.append((int(j), uf[D.spans[int(j)]['unit']]))
    return out


# ------------------------------------------------------------------ style table
class Style:
    """STYLE.npz: units / s (standardised) for split 0-6 videos, fold-3 predictor s_hat, split-7 tables"""
    def __init__(self, tag):
        f = style_file(tag); z = np.load(f, allow_pickle=False); self.z = {k: z[k] for k in z.files}; self.md5 = fmd5(f); self.tag = tag; self.file = str(f)
        self.u2s = {str(u): self.z['s_fit'][i] for i, u in enumerate(self.z['units_fit'])}
        self.u2hat_f3 = {str(u): self.z['shat_f3'][i] for i, u in enumerate(self.z['units_f3'])}
        self.units_f3 = [str(u) for u in self.z['units_f3']]; self.units_s7 = [str(u) for u in self.z['units_s7']]

    def span_s(self, D, ids, mode='real'):
        """[N, 2] float32: real s_u (training) | hat (fold-3 predictor mean) | zero"""
        out = np.zeros((len(ids), 2), np.float32)
        for i, j in enumerate(ids):
            u = D.spans[int(j)]['unit']
            if mode == 'real': out[i] = self.u2s[u]
            elif mode == 'hat': out[i] = self.u2hat_f3[u]
            elif mode == 'zero': pass
            else: raise ValueError(mode)
        return out


# ------------------------------------------------------------------ wrappers
class Holder:
    def __init__(self): self.cur = None


def _zero(lin):
    with torch.no_grad(): lin.weight.zero_(); lin.bias.zero_()
    return lin


class StyleAdd(nn.Module):
    """e_state(x) + Linear(2, d)(s)"""
    def __init__(self, base, holder):
        super().__init__(); self.base = base; self.lin = _zero(nn.Linear(2, base.out_features)); self.__dict__['holder'] = holder

    def forward(self, x):
        out = self.base(x); c = self.holder.cur
        if c is None: return out
        return out + self.lin(c.reshape(*out.shape[:-1], 2).to(out.dtype))


class FiLM(nn.Module):
    """x (1 + g(s)) + b(s)"""
    def __init__(self, d, holder):
        super().__init__(); self.g = _zero(nn.Linear(2, d)); self.b = _zero(nn.Linear(2, d)); self.__dict__['holder'] = holder

    def apply_(self, x):
        c = self.holder.cur
        if c is None: return x
        s = c.reshape(*x.shape[:-1], 2).to(x.dtype); return x * (1 + self.g(s)) + self.b(s)


class FiLMIn(nn.Module):
    """base(FiLM(x)) -- class head cb_out"""
    def __init__(self, base, holder):
        super().__init__(); self.base = base; self.film = FiLM(base[0].in_features, holder)

    def forward(self, x): return self.base(self.film.apply_(x))


def wrap_model(model):
    h = Holder(); d = model.e_state.out_features
    model.e_state = StyleAdd(model.e_state, h); model.sty_f = FiLM(d, h); model.cb_out = FiLMIn(model.cb_out, h)
    orig = model.head_h                                                                    # bound class method (GenModel.head_h)

    def head_h(h_, es, null=None): return model.sty_f.apply_(orig(h_, es, null))
    object.__setattr__(model, 'head_h', head_h); model.__dict__['r29_holder'] = h
    return model


def new_params(model):
    return [p for n, p in model.named_parameters() if n.startswith('e_state.lin.') or n.startswith('sty_f.') or n.startswith('cb_out.film.')]


class StyleBank:
    """delegating bank: state() sets holder.cur = S[sid] (+ jitter per CTX-window when gen is given) and returns the base bank state"""
    def __init__(self, bank, S, holder, jit=None, jit_sd=JIT_SD):
        self.__dict__['_b'] = bank; self.__dict__['_S'] = S; self.__dict__['_h'] = holder; self.__dict__['_jit'] = jit; self.__dict__['_jsd'] = jit_sd

    def state(self, sid, t, pose):
        s = self._S[sid]
        if self._jit is not None:
            n = len(sid); assert n % CTX == 0, n
            e = torch.randn(n // CTX, 2, device=s.device, generator=self._jit).repeat_interleave(CTX, 0) * self._jsd; s = s + e
        self._h.cur = s; return self._b.state(sid, t, pose)

    def __getattr__(self, k): return getattr(self.__dict__['_b'], k)


def load_base(seed):
    p = BASE_RUNS / f'E3_cl_s{int(seed)}.pt'; return P4M.load4(p, p.with_suffix('.json'))


def load_gen(ckpt, js=None):
    """trained r29 checkpoint -> (model (eval), dev_sd, bm, fmu, fsd, md5, json)"""
    js = js or Path(ckpt).with_suffix('.json'); jj = json.load(open(js)); base = jj['base']; m = P4M.make4(jj['cfg4'])
    if jj.get('style'): wrap_model(m)
    m.to(DEV); m.load_state_dict(torch.load(ckpt, map_location=DEV)); m.eval()
    fmu, fsd = np.asarray(base['fmu'], np.float32), np.asarray(base['fsd'], np.float32)
    return m, np.array(base['dev_sd']), (np.array(base['brow_logmu'], np.float32), np.array(base['brow_logsd'], np.float32)), fmu, fsd, fmd5(ckpt), jj


# ------------------------------------------------------------------ activity proxy (chord domain)
def act_proxy(yaw, t, dur, alive, w0, w1):
    """yaw [B, S] (differentiable), t / dur [B, S] long, alive [B, S] bool, w0 / w1 [B] long -> (a [B], coverage [B])"""
    a0 = torch.maximum(t, w0[:, None]); a1 = torch.minimum(t + dur, w1[:, None])
    w = ((a1 - a0).clamp(min=0).float() * alive.float()).detach(); cov = w.sum(1); wn = w / cov.clamp(min=1.0)[:, None]
    m = (wn * yaw).sum(1, keepdim=True); var = (wn * (yaw - m) ** 2).sum(1)
    return 0.5 * torch.log(var + EPS_A ** 2), cov


def real_act(T, first_idx, w0, w1, slen, fmu1, fsd1):
    """real tokens from index first_idx (same span) -> (a, coverage) over [w0, w1)"""
    N = len(T['sid']); idx = (first_idx[:, None] + torch.arange(KR, device=first_idx.device)[None]).clamp(max=N - 1)
    sid0 = T['sid'][first_idx]; valid = (T['sid'][idx] == sid0[:, None]) & ((first_idx[:, None] + torch.arange(KR, device=first_idx.device)[None]) < N)
    t = T['t'][idx]; du = T['dur'][idx]; alive = valid & (t < (slen[:, None] - 1))
    yaw = T['pose'][idx, 1] + 0.5 * (T['fine'][idx, 1] * fsd1 + fmu1)
    return act_proxy(yaw, t, du, alive, w0, w1)


class VidSampler:
    """video-level start sampler over the training spans (folds 0-2): per video span-start candidates (span length >= 500) and internal token
    candidates g (g >= 1 in the same span, t_g + 600 <= span length); videos without both kinds are not sampled"""
    def __init__(self, T, ids, D, nlen):
        sid = T['sid'].cpu().numpy(); t = T['t'].cpu().numpy(); N = len(sid)
        first = np.r_[0, np.flatnonzero(np.diff(sid)) + 1]; self.first = first; self.nlen = np.asarray(nlen, np.int64)
        unit = np.asarray([D.spans[int(j)]['unit'] for j in ids]); self.unit = unit
        self.ss, self.inn = {}, {}
        for k in range(len(ids)):
            u = unit[k]
            if self.nlen[k] >= WLEN: self.ss.setdefault(u, []).append(k)
        g = np.arange(1, N); ok = (sid[g] == sid[g - 1]) & (t[g] + WOFF_IN + WLEN <= self.nlen[sid[g]])
        for gg in g[ok]: self.inn.setdefault(unit[sid[gg]], []).append(int(gg))
        self.videos = sorted(u for u in self.ss if u in self.inn)
        self.ss = {u: np.asarray(v) for u, v in self.ss.items()}; self.inn = {u: np.asarray(v) for u, v in self.inn.items()}

    def draw(self, rs, V=V_VID, rss=R_SS, rin=R_IN):
        vids = rs.choice(len(self.videos), V, replace=False); S_ss, S_in, vss, vin = [], [], [], []
        for vi in vids:
            u = self.videos[vi]; S_ss += list(rs.choice(self.ss[u], rss, replace=True)); vss += [vi] * rss
            S_in += list(rs.choice(self.inn[u], rin, replace=True)); vin += [vi] * rin
        return np.asarray(S_ss, np.int64), np.asarray(S_in, np.int64), np.asarray(vss), np.asarray(vin)


def vid_losses(a_g, a_r, vv, ok, sb, sw):
    """L_b = mean_v (mean_r a_gen - mean_r a_real)^2 / sb ; L_w = (log(pooled within-video var of a_gen / sw))^2"""
    vv = torch.as_tensor(vv, device=a_g.device); us = torch.unique(vv[ok]); lb = []; num = a_g.new_zeros(()); den = 0
    for u in us:
        m = ok & (vv == u); n = int(m.sum())
        lb.append((a_g[m].mean() - a_r[m].mean()) ** 2)
        if n >= 2: num = num + ((a_g[m] - a_g[m].mean()) ** 2).sum(); den += n - 1
    Lb = torch.stack(lb).mean() / sb if lb else a_g.new_zeros(())
    Lw = (torch.log(num / den / sw)) ** 2 if den > 0 else a_g.new_zeros(())
    return Lb, Lw, dict(n_videos=int(len(us)), n_pairs=int(ok.sum()), pooled_within=float(num / den) if den > 0 else float('nan'))
