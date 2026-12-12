#!/usr/bin/env python3
"""r66 采样上界层与流核对函数的逐字副本。

用途：synthesize_motion.py 用这些函数做“加界”（--bounds own|pop）的逐段重抽 / 截断层、记录与核对；正文一字不改（由 s11/dev/make_r66_copy.py 按 AST
      从 r66_recipefix/scripts/gen/r66_gen.py（md5 14fa54b45e1fac6949ccd4ef77e2bf0a）取出；函数名、原行号与文本 md5 列在下面，可按 AST 与原文件逐字核对）。
原文件里这些函数用到的模块全局量（np、torch、F、PM、P4M、NAX、NRE、BSEED、SHRINKS、ND、fmd5）在这里由 bind() 设定，取值与 r66_gen.py:62-88 相同；
ND（每种子路径数）取调用者的 --nd（r66 固定 4）。import 时不读盘（只 import numpy / hashlib）；bind() 之前不能调用任何函数。
逐字取出的函数（名、原行号、文本 md5）：
  bound_spec     r66_gen.py:141-146  文本 md5 1eceb122de91ad4c3f0c7af7c7a44396
  RecBank        r66_gen.py:150-157  文本 md5 9e80ad63ae1c2ad33911c597c3d3010b
  Bounded        r66_gen.py:160-239  文本 md5 11d2b0adea66522a049ecf853c36fda8
  _LAYER         r66_gen.py:242-242  文本 md5 162372f9f9f7846109b99ed3c7c35fb4
  rollout_r66    r66_gen.py:245-252  文本 md5 50a41dcb69ece28b4e27d9ce0233401d
  layer_install  r66_gen.py:255-257  文本 md5 a54f6ce9bc9c55e8aedf620a3463a15c
  layer_remove   r66_gen.py:260-262  文本 md5 28ec5e6a1b625368dbe6fcfd469688f8
  same_stream    r66_gen.py:327-334  文本 md5 a9de84e746bb6b4bf06759cd4097ba46
  tok_stats      r66_gen.py:352-370  文本 md5 1e5d611a0c0d4ee98b97516b5700c819
  span_base      r66_gen.py:373-375  文本 md5 1a7c0f9296bf5b5c4065e253d43b637f
  tok_check      r66_gen.py:378-398  文本 md5 005cbd9ecbd7b84b80b6f693268a4e49
"""
import hashlib
import numpy as np

NRE = 8; BSEED = 6606; SHRINKS = (1e-4, 1e-3, 1e-2); NAX = 6                                # == r66_gen.py:86
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()                            # == r66_gen.py:87
torch = F = PM = P4M = None
ND = 4


def bind(torch_mod, PM_mod, P4M_mod, nd):
    """设定副本函数用到的模块全局量（== r66_gen.py:66-69 的 PM / P4M / torch / F；ND = --nd）"""
    global torch, F, PM, P4M, ND
    import torch.nn.functional as _F
    torch = torch_mod; F = _F; PM = PM_mod; P4M = P4M_mod; ND = int(nd)


# ------------------------------------------------------------------ 以下逐字取自 r66_gen.py（勿改；G-COPY11 核文本 md5）
def bound_spec(BD, kind, P, axes=3, test=None):
    """the bound of one arm: D / E [6] float32 with +inf on the axes that are not bounded.  kind 'own' | 'pop' | 'inf' (G-GINF66)"""
    assert kind in ('own', 'pop', 'inf') and axes in (3, 6)
    D, E = (np.full(NAX, np.inf, np.float32),) * 2 if kind == 'inf' else (BD['per'][P] if kind == 'own' else BD['pop'])
    D = np.array(D, np.float32, copy=True); E = np.array(E, np.float32, copy=True); D[axes:] = np.inf; E[axes:] = np.inf
    return dict(kind=kind, person=P, axes=int(axes), D=D, E=E, test=test, md5=BD['md5'])


class RecBank:
    """delegating bank (the r29 / r30 StyleBank pattern): state() records the step's (t, pose) and returns the base bank's state unchanged"""
    def __init__(self, bank): self.__dict__['_b'] = bank; self.__dict__['cur'] = None; self.__dict__['n_state'] = 0

    def state(self, sid, t, pose):
        self.__dict__['cur'] = (t, pose); self.__dict__['n_state'] += 1; return self._b.state(sid, t, pose)

    def __getattr__(self, k): return getattr(self.__dict__['_b'], k)


class Bounded:
    """one rollout: the bounded GenModel.sample (docstring items 1-4) and its per-step record"""
    def __init__(self, model, rb, sid, spec):
        assert 'sample' not in model.__dict__ and '_mdn' not in model.__dict__ and not P4M.flags_off(model)
        assert type(model).sample is PM.P.GenModel.sample and type(model)._mdn is PM.P.GenModel._mdn and list(model.imd) == [0, 1, 2, 3, 4, 5, 24]
        assert str(sid.device) == 'cpu' and rb.L1.dtype == torch.float32 and rb.OFF.dtype == torch.float32
        self.m = model; self.rb = rb; self.orig = model.sample; self.mdn = model._mdn; self.spec = spec; self.test = spec.get('test')
        self.D = torch.as_tensor(spec['D'], dtype=torch.float32); self.E = torch.as_tensor(spec['E'], dtype=torch.float32)
        self.g0 = rb.start[sid]; self.L = rb.len[sid]; self.seed = int(torch.initial_seed()) + BSEED
        self.g = torch.Generator(device='cpu'); self.g.manual_seed(self.seed)
        self.rec = {k: [] for k in ('t', 'nre', 'c1', 'c2', 'inf', 'f1', 'f2')}; self.n_replay = 0; self.shrink = 0.0

    def viol(self, f6, fmu, fsd, pose, L1n, OFFn):
        raw = f6 * fsd[:NAX] + fmu[:NAX]                                                   # rollout4 L318: raw = fine * fsd_t + fmu_t
        dv = (pose[:, :NAX] + raw - L1n) - OFFn                                            # rollout4 L321 + Bank.state L36: (pose - L1[gi]) - OFF[gi]
        return raw.abs() > self.D, dv.abs() > self.E

    def clamp(self, f6, fmu, fsd, pose, L1n, OFFn):
        """rows still outside after NRE redraws: per axis G1, then G2 -> fine6, G1 mask, G2 mask, infeasible mask"""
        fs = fsd[:NAX]; fu = fmu[:NAX]; raw = f6 * fs + fu
        for sh in SHRINKS:
            Ds = self.D * (1 - sh); Es = self.E * (1 - sh)
            a1 = raw.abs() > self.D; r1 = torch.where(a1, torch.sign(raw) * Ds, raw)
            dv = (pose[:, :NAX] + r1 - L1n) - OFFn
            a2 = dv.abs() > self.E; r2 = torch.where(a2, r1 + (torch.sign(dv) * Es - dv), r1)
            ai = a2 & (r2.abs() > self.D); r2 = torch.where(ai, torch.sign(r2) * Ds, r2)
            g6 = torch.where(a1 | a2, (r2 - fu) / fs, f6)
            w1, w2 = self.viol(g6, fmu, fsd, pose, L1n, OFFn)
            if not (w1 | (w2 & ~ai)).any(): self.shrink = max(self.shrink, sh); return g6, a1, a2, ai
        raise FloatingPointError('r66 clamp: a clamped displacement is still outside its bound')

    def sample(self, hh, o_dir, fmu, fsd, bm, temp=1.0, reparam=False, dbias=None, kbias=None):
        m = self.m; assert not reparam and self.rb.cur is not None, 'bank.state was not called before sample'
        t, pose = self.rb.cur; self.rb.__dict__['cur'] = None; n = len(hh); imd = m.imd; kw = dict(temp=temp, reparam=reparam, dbias=dbias, kbias=kbias)
        s0 = torch.get_rng_state()
        dir_, bk, bl, fine, ex = self.orig(hh, o_dir, fmu, fsd, bm, **kw)                  # item 1: the unchanged draw on the global RNG
        dur = ex['dur']; gi = self.g0 + torch.clamp(t + dur, max=self.L - 1); L1n = self.rb.L1[gi][:, :NAX]; OFFn = self.rb.OFF[gi][:, :NAX]
        f1, f2 = self.viol(fine[:, :NAX], fmu, fsd, pose, L1n, OFFn); bad = (f1 | f2).any(1)
        nre = torch.zeros(n, dtype=torch.long); c1 = torch.zeros(n, NAX, dtype=torch.bool); c2 = c1.clone(); inf = c1.clone()
        if bad.any() or self.test == 'replay':
            s1 = torch.get_rng_state()
            h3 = hh + m.c_dir(dir_); h3 = h3 + m.c_bk(bk); h3 = h3 + m.c_bl(bl)            # sample L108-111
            pi, mu, ls = self.mdn(h3); fm = fine[:, imd].clone()
            for _ in range(NRE):                                                           # item 2
                rows = torch.nonzero(bad)[:, 0]
                if len(rows) == 0: break
                comp = torch.multinomial(F.softmax(pi[rows].detach(), -1), 1, generator=self.g)[:, 0]
                new = (mu[rows, comp] + ls[rows, comp].exp() * torch.randn(len(rows), m.nmd, generator=self.g)).detach()
                fm[rows] = new; nre[rows] += 1
                w1, w2 = self.viol(new[:, :NAX], fmu, fsd, pose[rows], L1n[rows], OFFn[rows])
                bad = torch.zeros(n, dtype=torch.bool); bad[rows] = (w1 | w2).any(1)
            rows = torch.nonzero(bad)[:, 0]
            if len(rows):                                                                  # item 3
                g6, a1, a2, ai = self.clamp(fm[rows][:, :NAX], fmu, fsd, pose[rows], L1n[rows], OFFn[rows])
                fm[rows, :NAX] = g6; c1[rows] = a1; c2[rows] = a2; inf[rows] = ai
            chg = nre > 0
            if self.test == 'replay': assert not chg.any(); chg = (torch.arange(n) % 2 == 0)   # G-GINF66 (b): even rows forced to their own first draw
            mu_f = torch.where(chg[:, None, None], fm[:, None, :].expand_as(mu), mu); ls_f = torch.where(chg[:, None, None], torch.full_like(ls, float('-inf')), ls)
            torch.set_rng_state(s0); m._mdn = lambda h_, _r=(pi, mu_f, ls_f): _r           # item 4
            try: d2, b2, l2, fine2, ex2 = self.orig(hh, o_dir, fmu, fsd, bm, **kw)
            finally: del m.__dict__['_mdn']
            assert torch.equal(torch.get_rng_state(), s1), 'r66 replay: the global RNG was consumed differently'
            assert torch.equal(d2, dir_) and torch.equal(b2, bk) and torch.equal(l2, bl) and torch.equal(ex2['dur'], dur) and torch.equal(ex2['brow'], ex['brow']), 'r66 replay: another draw changed'
            assert torch.equal(fine2[~chg], fine[~chg]) and torch.equal(ex2['brel'][~chg], ex['brel'][~chg]), 'r66 replay: an unchanged row changed'
            assert torch.equal(fine2[chg][:, imd], fm[chg]), 'r66 replay: the forced value did not come through'
            dir_, bk, bl, fine, ex = d2, b2, l2, fine2, ex2; self.n_replay += 1
            w1, w2 = self.viol(fine[:, :NAX], fmu, fsd, pose, L1n, OFFn); assert not (w1 | (w2 & ~inf)).any(), 'r66: a segment left the bounds'
        for k, v in (('t', t), ('nre', nre), ('c1', c1), ('c2', c2), ('inf', inf), ('f1', f1), ('f2', f2)): self.rec[k].append(v.clone())
        return dir_, bk, bl, fine, ex

    def finish(self, o):
        """per-step record [B, S(, 6)] (numpy) after an in-torch check on the rollout output: steps seen once and in order, every step inside the bounds"""
        r = {k: torch.stack(v, 1) for k, v in self.rec.items()}; S = r['t'].shape[1]
        assert torch.equal(r['t'], o['t']) and self.rb.n_state == S, 'r66: the layer did not see every step exactly once'
        assert not (o['fine'][:, :, :NAX].abs() > self.D).any(), 'r66: G1 violated in the rollout output'
        gi = self.g0[:, None] + torch.minimum(o['t'][:, 1:], (self.L - 1)[:, None])
        dv = (o['pose'][:, 1:, :NAX] - self.rb.L1[gi][..., :NAX]) - self.rb.OFF[gi][..., :NAX]
        assert not ((dv.abs() > self.E) & ~r['inf'][:, :-1]).any(), 'r66: G2 violated in the rollout output'
        out = {k: v.cpu().numpy() for k, v in r.items()}; out.update(seed=self.seed, n_replay=int(self.n_replay), shrink=float(self.shrink), n_steps=int(S))
        return out


_LAYER = dict(spec=None, inner=None, stats=None)


def rollout_r66(model, bank, sid, t0, pose0, nseg, fmu, fsd, bm, **kw):
    """the r66 layer: P4M.rollout4 (the r29 layer, then p4_model.rollout4; both unchanged) with the model instance's sample bounded during the call"""
    spec = _LAYER['spec']; assert spec is not None and not kw.get('reparam', False) and kw.get('step_hook') is None
    rb = RecBank(bank); ctx = Bounded(model, rb, sid, spec); model.sample = ctx.sample
    try: o = _LAYER['inner'](model, rb, sid, t0, pose0, nseg, fmu, fsd, bm, **kw)
    finally:
        del model.__dict__['sample']; model.__dict__.pop('_mdn', None)
    _LAYER['stats'].append(ctx.finish(o)); return o


def layer_install(spec):
    assert _LAYER['spec'] is None and getattr(P4M.rollout4, '_r29', False) and not getattr(P4M.rollout4, '_r66', False)
    _LAYER.update(spec=spec, inner=P4M.rollout4, stats=[]); rollout_r66._r66 = True; rollout_r66._r29 = True; P4M.rollout4 = rollout_r66


def layer_remove():
    assert P4M.rollout4 is rollout_r66; P4M.rollout4 = _LAYER['inner']; st = _LAYER['stats']; _LAYER.update(spec=None, inner=None, stats=None)
    assert getattr(P4M.rollout4, '_r29', False) and not getattr(P4M.rollout4, '_r66', False); return st


def same_stream(g, f):
    """rot and every tok_* of the stored npz f bit-equal to the generated g (== r58_gen.same_stream)"""
    z = np.load(f); keys = sorted(k for k in z.files if k.startswith('tok_')); tok = g['R']['tok']
    eq = {k: bool(k in tok and np.asarray(tok[k]).shape == z[k].shape and np.array_equal(np.asarray(tok[k]), z[k], equal_nan=(z[k].dtype.kind == 'f'))) for k in keys}
    eq['rot'] = bool(g['rot'].shape == z['rot'].shape and np.array_equal(g['rot'], z['rot'], equal_nan=True))
    eq['off'] = bool(np.array_equal(np.r_[0, np.cumsum(g['T'])].astype(np.int64), z['off']))
    missing = sorted(k for k in tok if k.startswith('tok_') and k not in z.files)
    return dict(PASS=bool(all(eq.values()) and not missing), keys=eq, extra_keys_generated=missing, ref=str(f), ref_md5=fmd5(f))


def tok_stats(st, g, seeds, bound):
    """the layer's per-step record -> per saved token (the order of R['tok']: seed, row b = span * nd + draw, valid steps t < T) + counts per stream"""
    assert len(st) == len(seeds), (len(st), len(seeds)); T = np.asarray(g['T'], np.int64); Tb = np.repeat(T, ND); tok = g['R']['tok']; A = {k: [] for k in ('t', 'nre', 'c1', 'c2', 'inf', 'f1', 'f2')}
    for s in st:
        assert s['t'].shape[0] == len(Tb); v = s['t'] < Tb[:, None]
        for b in range(len(Tb)):
            for k in A: A[k].append(s[k][b][v[b]])
    A = {k: np.concatenate(v) for k, v in A.items()}
    assert np.array_equal(A['t'].astype(np.int32), tok['tok_t']), 'r66: the layer record is not aligned with the saved tokens'
    kk = np.asarray(tok['tok_k'], np.int64); nk = len(seeds) * ND; re_ = A['nre'] > 0; cl = (A['c1'] | A['c2']).any(1)
    cnt = lambda m: [int(m[kk == k].sum()) for k in range(nk)]
    summ = dict(kind=bound['kind'], person=bound['person'], axes=bound['axes'], D=[float(x) for x in bound['D'][:bound['axes']]], E=[float(x) for x in bound['E'][:bound['axes']]],
                n_tok=int(len(kk)), n_redrawn=int(re_.sum()), n_clamped=int(cl.sum()), n_redraws=int(A['nre'].sum()), n_infeasible=int(A['inf'].any(1).sum()),
                share_redrawn=float(re_.mean()), share_clamped=float(cl.mean()), n_first_G1=int(A['f1'].any(1).sum()), n_first_G2=int(A['f2'].any(1).sum()),
                first_G1_axis=[int(x) for x in A['f1'].sum(0)], first_G2_axis=[int(x) for x in A['f2'].sum(0)], clamp_G1_axis=[int(x) for x in A['c1'].sum(0)],
                clamp_G2_axis=[int(x) for x in A['c2'].sum(0)], stream=dict(n_tok=cnt(np.ones(len(kk), bool)), n_redrawn=cnt(re_), n_clamped=cnt(cl)),
                n_streams_touched=int(sum(x > 0 for x in cnt(re_))), n_streams=nk, seeds_private=[int(s['seed']) for s in st], n_replay=[int(s['n_replay']) for s in st],
                shrink=float(max(s['shrink'] for s in st)), n_steps_all=int(sum(s['t'].size for s in st)), n_redrawn_all_steps=int(sum((s['nre'] > 0).sum() for s in st)))
    return dict(tok={'b_' + k: v for k, v in A.items() if k != 't'}, summary=summ)


def span_base(tg):
    """per target span: L1 [n, 6] float32 and off [6] float32 exactly as the bank holds them (r40_gen.gen_hdtf: f['off'] = np.asarray(off, np.float32))"""
    return [(np.asarray(s['frames']['L1'], np.float32)[:, :NAX], np.asarray(off, np.float32)[:NAX]) for _, s, off, _ in tg]


def tok_check(tok, rot, tg, D, E, nk):
    """independent numpy check on saved tokens (bounded or not): |tok_fine[:, :6]| vs D, |(tok_pose - L1[t]) - off| vs E at every saved segment start; frame
    level: |rot - slow base| vs E (described).  D / E [6] with +inf on unbounded axes.  Streams k = 0 .. nk - 1."""
    sp = np.asarray(tok['tok_span'], np.int64); t = np.asarray(tok['tok_t'], np.int64); kk = np.asarray(tok['tok_k'], np.int64); sel = kk < nk
    fine = np.asarray(tok['tok_fine'], np.float32)[:, :NAX]; pose = np.asarray(tok['tok_pose'], np.float32)[:, :NAX]; B = span_base(tg); dv = np.zeros_like(pose)
    for i, (L1, off) in enumerate(B):
        m = sp == i; assert (t[m] < len(L1)).all(); dv[m] = (pose[m] - L1[t[m]]) - off[None]
    assert fine.dtype == np.float32 and dv.dtype == np.float32
    aD = (np.abs(fine) > D[None]) & sel[:, None]; aE = (np.abs(dv) > E[None]) & sel[:, None]
    base = np.concatenate([L1[:, :3].astype(np.float64) + off[:3].astype(np.float64)[None] for L1, off in B]); r = np.asarray(rot[:nk], np.float64); assert r.shape[1:] == base.shape
    fd = np.abs(r - base[None]); Ef = np.asarray(E[:3], np.float64)
    return dict(n_tok=int(sel.sum()), n_above_D=int(aD.any(1).sum()), n_above_E=int(aE.any(1).sum()), n_above_either=int((aD.any(1) | aE.any(1)).sum()),
                above_D_axis=[int(x) for x in aD.sum(0)], above_E_axis=[int(x) for x in aE.sum(0)],
                disp_max=[float(x) for x in np.abs(fine[sel]).max(0)], dev_start_max=[float(x) for x in np.abs(dv[sel]).max(0)],
                stream=dict(disp_max_rot=[[float(x) for x in np.abs(fine[kk == k][:, :3]).max(0)] for k in range(nk)],
                            dev_start_max_rot=[[float(x) for x in np.abs(dv[kk == k][:, :3]).max(0)] for k in range(nk)],
                            rot_abs_max=[float(np.abs(r[k]).max()) for k in range(nk)], frame_dev_max=[[float(x) for x in fd[k].max(0)] for k in range(nk)]),
                frame=dict(n_frames=int(fd.shape[0] * fd.shape[1]), rot_abs_max=float(np.abs(r).max()), dev_max=[float(x) for x in fd.max((0, 1))],
                           share_above_E=[float(x) for x in (fd > Ef[None, None]).mean((0, 1))], share_above_E_any=float((fd > Ef[None, None]).any(2).mean()),
                           excess_max=[float(x) for x in np.maximum(fd - Ef[None, None], 0).max((0, 1))] if np.isfinite(Ef).all() else None,
                           lds=[[float(x) for x in u] for u in np.unique(np.asarray(tok['tok_lds'])[sel], axis=0)]))
