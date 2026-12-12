#!/usr/bin/env python3
"""STEP 3B-BUILD core.  Pure functions, byte-identical in
p3blib (main, split 7) and cvblib (4-fold CV); they import whichever p3_common / p3_model / p2c_lib / p2b_fixlib copy is first on sys.path.
  rollout3b(...)        copy of p3_model.rollout3 with the semantic CFG on the embedding head ONLY (addendum (1)):
                        class head = semantic-conditional output o_ss (audio CFG unchanged: o_u + cfg (o_ss - o_u)), fine heads hh = head_h + Sf(z)
                        (no extrapolation), e_hat = blocknorm(en + g_emb (e - en)) with en = emb_head(..., Se(sem_null)); g_emb == 1 -> one pass, e_hat = e.
                        e_hat only enters the decode-level rerank, so g_emb never changes a token other than tok_ehat (gate G-B4).
  slow_base(fr)         B = L1[:, :3] + off[:3] of the frame dict that built the rollout bank (== the zero point of s3r4_model.Bank.state dev)
  apply_sax(rot, B, s)  rot' = B + s_ax (rot - B) per axis (M3-style: deviation from the S1 slow layer, on the realised head trajectory);
                        axes with s == 1 are returned bit-identical; all s == 1 -> the input object unchanged
  realise_cal(...)      p2c_lib.rot_from_alpha(alpha_d) -> apply_sax(s_ax) -> E(c) (c == 1 -> untouched): the calibrated realisation
  kin_speed / kin_p90 / rot_std_pooled   fast copies of the OC.stats_of monitor pieces (speed = |diff(lowpass(rot))| x 25; within-span pooled std)
  Cal                   calibration record (alpha_d, s_ax) from a CAL json (addendum (2)) or the identity (alpha 1.15, s 1 = the old P2C path)"""
import json
from pathlib import Path
import numpy as np
import torch
from gtlib.core import p3_common as P3
C = P3.C; OC = C.OC; pat = C.pat
from gtlib.core import p3_model as PM                                                                      # noqa: E402
from gtlib.core import p2c_lib as L                                                                        # noqa: E402
from gtlib.core import p2b_fixlib as FL                                                                    # noqa: E402
J = C.J
ADDENDUM = J / 'SG_PHASE3B_ADDENDUM.md'; ADDENDUM_MD5 = 'd75232fdc0af017da9905e8dcdfff49f'
pass
ALPHA_GRID = (1.00, 1.05, 1.10, 1.15, 1.20); S_CLIP = (0.85, 1.15)
N_SPANS = 40; SPAN_SEED = 20261008; CAL_SEEDS = (0, 1, 2); CAL_ND = 2
OLD_ALPHA = 1.15                                                                           # PHASE2C fixed detail gain (replaced by the calibration)
ES_GSTAR_E_S7_EXACT = 1.1882205119174127                                                  # SELECT_e.json G*e split-7 ES (addendum: cap 1.1932205)
AX = ('pitch', 'yaw', 'roll')


# ------------------------------------------------------------------ (1) embedding-head-only semantic CFG
def rollout3b(model, bank, sid, t0, pose0, nseg, fmu, fsd, bm, reparam=False, prev=None, temp=1.0, cfg=1.0, gemb=1.0, lbias=None, want_ehat=False, ehat_hook=None):
    """== p3_model.rollout3 with gsem = 1 everywhere except the embedding head, which gets e_hat = blocknorm(en + gemb (e - en)).
    ehat_hook(step, e, en, ehat) (gates only) receives the two embedding-head outputs and the combined e_hat."""
    Bn = len(sid); dv = sid.device; fmu_t = torch.as_tensor(fmu, device=dv).float(); fsd_t = torch.as_tensor(fsd, device=dv).float()
    bm_t = (torch.as_tensor(bm[0], device=dv).float(), torch.as_tensor(bm[1], device=dv).float()); K = model.ncls
    assert len(fmu_t) == PM.NF
    t = t0.clone(); pose = pose0.clone(); hist = []; use_u = float(cfg) != 1.0; use_e = float(gemb) != 1.0
    assert not use_e or (model.sem_on and model.emb_on and want_ehat), 'g_emb != 1 needs the semantic channel and the embedding head'
    if prev is None:
        pdir = torch.full((Bn,), K, device=dv, dtype=torch.long); pbk = torch.full((Bn,), PM.NBK, device=dv, dtype=torch.long)
        pbl = torch.full((Bn,), 2, device=dv, dtype=torch.long); pfine = torch.zeros(Bn, PM.NF, device=dv)
    else:
        pdir, pbk, pbl, pfine = prev
    out = dict(dev=[], fine=[], dir=[], bk=[], bl=[], t=[], dur=[], pose=[], brel=[]); EH = []; ones = torch.ones(Bn, dtype=torch.bool, device=dv)
    kb = None if lbias is None else (lambda d_: lbias[d_])
    for k in range(nseg):
        st, hub, devn = bank.state(sid, t, pose)
        x = model.inputs(pdir, pbk, pbl, pfine, st, hub)
        hist.append(x); hist = hist[-PM.CTX:]
        h = model.bb(torch.stack(hist, 1))[:, -1]
        es = bank.es(sid, t)
        semwin = bank.sem(sid, t) if model.sem_on else None
        z = model.sem_z(semwin) if model.sem_on else None
        hh = model.head_h(h, es)
        if z is not None: hh = hh + model.Sf(z)                                          # fine heads: semantic-conditional, no extrapolation
        o_dir = model.class_logits3(st, hub, es, pfine, pdir, z, semwin)                  # class head: semantic-conditional
        if use_u:
            o_u = model.class_logits3(st, hub, es, pfine, pdir, z, semwin, null=ones)
            o_dir = o_u + cfg * (o_dir - o_u)                                              # audio CFG (== rollout3 with g_sem 1)
        if want_ehat and model.emb_on:
            e = model.emb_head(st, hub, es, pfine, pdir, None, model.Se(z) if z is not None else None)
            if use_e:
                zn = model.sem_null.expand_as(z)
                en = model.emb_head(st, hub, es, pfine, pdir, None, model.Se(zn))
                eh = PM.blocknorm(en + float(gemb) * (e - en))                             # addendum: e_hat = e_hat(no sem) + g_emb (e_hat(sem) - e_hat(no sem))
                if ehat_hook is not None: ehat_hook(k, e, en, eh)
                e = eh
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


# ------------------------------------------------------------------ (2) slow layer, scaling, calibrated realisation
def slow_base(fr):
    """rotation slow-layer base of one span stream: L1[:, :3] + off[:3] (off per span (8,) or per frame [n, 8])"""
    L1 = np.asarray(fr['L1'], np.float64)[:, :3]; off = np.asarray(fr['off'], np.float64)
    return L1 + (off[:3][None] if off.ndim == 1 else off[:, :3])


def apply_sax(rot, B, s, force=False):
    s = [float(x) for x in s]; assert len(s) == 3
    if not force and all(x == 1.0 for x in s): return rot
    r = np.array(rot, np.float64, copy=True); B = np.asarray(B, np.float64); assert r.shape == B.shape, (r.shape, B.shape)
    for a in range(3):
        if force or s[a] != 1.0: r[:, a] = B[:, a] + s[a] * (r[:, a] - B[:, a])
    return r


def realise_cal(T, Dd, P0, Fi, co, meta, n, cal, B, c=1.0, force=False):
    r = L.rot_from_alpha(T, Dd, P0, Fi, co, meta, n, float(cal.alpha_d))
    r = apply_sax(r, B, cal.s_ax, force=force)
    if c != 1.0: r = FL.apply_fix(r, None, dict(kind='E', c=float(c)))
    return r


def kin_speed(r):
    """== pat.Stream(r, h).sp * 25 (stats_of speed): low-passed rotation, frame difference (prepend first), Euclidean norm, x 25"""
    lp = pat.lowpass(r); v = np.diff(lp, axis=0, prepend=lp[:1]); return np.sqrt((v ** 2).sum(1)) * 25


def kin_p90(rots):
    return float(np.percentile(np.concatenate([kin_speed(r) for r in rots]), 90))


def rot_std_pooled(rots, bases=None):
    """== stats_of rot_std (sqrt(sum n var / sum n), per-span centred); with bases: of the deviation rot - B"""
    var = np.zeros(3); nfr = 0
    for i, r_ in enumerate(rots):
        x = np.asarray(r_, float) if bases is None else np.asarray(r_, float) - np.asarray(bases[i], float)
        var += len(x) * x.var(0); nfr += len(x)
    return np.sqrt(var / nfr)


# ------------------------------------------------------------------ calibration records
class Cal:
    def __init__(self, alpha_d, s_ax, src='identity', md5=None, info=None):
        self.alpha_d = float(alpha_d); self.s_ax = [float(x) for x in s_ax]; self.src = str(src); self.md5 = md5; self.info = info or {}

    @staticmethod
    def identity(alpha=OLD_ALPHA):
        return Cal(alpha, (1.0, 1.0, 1.0), src=f'identity(alpha_d {alpha:g}, s_ax 1)')

    @staticmethod
    def load(path):
        p = Path(path); js = json.load(open(p)); assert js.get('kind') == 'p3b_calibration', p
        return Cal(js['alpha_d'], js['s_ax'], src=str(p), md5=C.fmd5(p), info=dict(fold=js.get('fold'), arm=js.get('arm'), cfg=js.get('cfg'), gemb=js.get('gemb'),
                                                                                  decode=js.get('decode'), identity=bool(js.get('identity', False))))

    def tag(self):
        return dict(alpha_d=self.alpha_d, s_ax=self.s_ax, src=self.src, md5=self.md5, **{k: v for k, v in self.info.items() if k in ('fold', 'identity')})


def dec_label(kind, w):
    return f'{kind}{float(w):g}'


def parse_dec(lab):
    kind = 'own' if lab.startswith('own') else 'es'; assert lab.startswith(kind), lab
    return kind, float(lab[len(kind):])


def cal_name(arm, cfg, gemb, kind, w):
    return f'CAL_{arm}_cfg{float(cfg):g}_ge{float(gemb):g}_{dec_label(kind, w)}.json'


def load_cals(calib_dir, arm, cfg, gemb, decs, identity=False):
    """{(kind, w): Cal}; identity -> Cal.identity() for every decode; otherwise every decode needs its CAL json (no silent default)"""
    if identity: return {dv: Cal.identity() for dv in decs}
    out = {}
    for dv in decs:
        p = Path(calib_dir) / cal_name(arm, cfg, gemb, *dv); assert p.exists(), f'missing calibration {p}'
        c = Cal.load(p); assert (c.info['arm'], float(c.info['cfg']), float(c.info['gemb']), tuple(c.info['decode'])) == (arm, float(cfg), float(gemb), (dv[0], float(dv[1]))), p
        out[dv] = c
    return out


def fold_name():
    return getattr(C, 'FOLD_NAME', 'main')


def forbidden_splits():
    """selection / early-stop split and held-out splits (CV)"""
    return sorted({int(P3.SEL)} | set(int(x) for x in getattr(P3, 'TEST', ())))


def calib_spans(n=N_SPANS, seed=SPAN_SEED, fit=None, forb=None):
    """addendum (2): n fixed-seed spans of the fold's FIT splits; asserted disjoint from the forbidden splits (fit / forb default to this library's fold;
    explicit values are used by gate G-B3 to list the spans of every fold from one process)"""
    D = C.data(); fit = tuple(int(x) for x in (P3.FIT if fit is None else fit)); forb = forbidden_splits() if forb is None else sorted(set(int(x) for x in forb))
    assert not set(fit) & set(forb), (fit, forb)
    ids = np.asarray(sorted(D.ids(list(fit))), np.int64); rng = np.random.default_rng(seed); pick = np.sort(rng.choice(ids, n, replace=False))
    sp = sorted({int(D.spans[j]['split']) for j in pick}); assert set(sp) <= set(fit) and not set(sp) & set(forb), (sp, fit, forb)
    return [int(j) for j in pick]
