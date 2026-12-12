#!/usr/bin/env python3
"""r30 Stage-H shared library (R30_STAGEH_IMPL.md 164d5d83; addenda S1 c9dfb9e4, S2 4daf4ca6).  Imports r30_lib READ-ONLY
(unit_folds, fit_spans, act_proxy, real_act, vid_losses, VidSampler.draw, StyleBank, wrap_model for the port gate) -> p4lib modules via r30_lib.
The Stage-0 output globals of r30_lib (A, RT) are redirected to CH / DH inside Stage-H processes.
New code here (no Stage-0 module is modified):
  wrap_c        r29 wrap_model generalised to a cdim-dimensional condition (cdim 2 + no id table == r29 wrap_model statement for statement, gate G-PORT);
                cdim 10 = [s(2), e_id(8)] with the e_id table (194 x 8) created LAST from a private CPU generator (30060 + seed): global RNG untouched
  CondBank      r29 StyleBank generalised: holder.cur = [S[sid] (+ jitter per CTX window, generator 29700 + seed), e_id(ID[sid]) (row -> null per CTX window
                with p 0.3, private CPU generator 30061 + seed)]; with ID None it IS StyleBank (same statements / draws)
  VidSamplerG   r29 VidSampler on explicit per-span recording keys (draw() == VidSampler.draw)
  tf_loss4m     p4_model.tf_loss4 + per-window mask weights (IMPL 5: masked heads = mean over unmasked windows' positions) + forced semantic null option
  rollout4_semx p4_model.rollout4 with the forced semantic null on chosen bank streams (HDTF rows when G-SEM2 did not pass / was not run; fix B-1 of
                review/STAGEH_SMOKE_check.md): z of those rows is replaced by model.sem_null after sem_enc (same RNG use as an un-nulled call)
  mmd_dev_dims  dev dimensions of the video-matched MMD per block (masked block 0:6, IMPL 5 / G-MASK (iv))
  code_md5s     md5 of every project module loaded in the process (G-COB-SAME, addendum S1 section 2)
  resume utils  atomic resume states (model / optimiser / scheduler / every RNG / sampler state) for 250-step checkpoints"""
from gtlib import paths as _gtpaths; _SRC = _gtpaths.src('J/r30_hdtf/scripts/stageH2/r30h_lib.py')   # 原件位置（原来由 __file__ 推出的目录照旧指向原处）
import os, sys, json, time, hashlib, math
from pathlib import Path
import numpy as np
SCRIPTS = Path(_SRC).resolve().parent
pass; pass
from gtlib.hdtf import r30_lib as L                                                                        # noqa: E402  (read-only import)
from gtlib.hdtf import r30h_data as HD                                                                     # noqa: E402
C, P3, PM, P4M, P4C, FX = L.C, L.P3, L.PM, L.P4M, L.P4C, L.FX
import torch, torch.nn as nn                                                               # noqa: E402
M, V = C.M, C.V; DEV = PM.DEV; CTX = PM.CTX
J = L.J; C30 = L.C30
def _out_root(tag):
    """Stage-H run / output root: --hdtf_run_root / --hdtf_out_root, else the environment variable R30H_DH / R30H_CH; no default"""
    v = str(_gtpaths.root(tag)) if _gtpaths.given(tag) else os.environ.get(tag)
    return Path(os.path.realpath(v)) if v else _gtpaths.unset(tag)


DH = _out_root('R30H_DH'); CH = _out_root('R30H_CH')
L.A = CH; L.RT = DH                                                                        # Stage-0 output globals redirected (r30_lib functions only build paths with them)


def make_dirs():
    """create the Stage-H sub-directories (called by the entry before it writes; never at import)"""
    assert not str(DH).startswith('/MISSING_PATH') and not str(CH).startswith('/MISSING_PATH'), 'give --hdtf_run_root and --hdtf_out_root (or R30H_DH / R30H_CH)'
    for _d in ('runs', 'stats', 'style', 'offsamp', 'h2set', 'sealed', 'work', 'resume'): (DH / _d).mkdir(parents=True, exist_ok=True)
    for _d in ('gates', 'out', 'logs'): (CH / _d).mkdir(parents=True, exist_ok=True)


fmd5 = HD.fmd5
CRIT_MD5 = 'b7f606a2b74731d707e8cbf10bf3cef9'; ADD_H_MD5 = '6f42f4c2d2546c74df81635c54c81ad1'; IMPL_MD5 = '164d5d83df8929f0698e914d989cacde'
S1_FILE = C30 / 'R30_ADDENDUM_H_S1.md'; S1_MD5 = HD.S1_MD5
STYLE100 = Path(_gtpaths.src('RT/r30_hdtf/crit/style/STYLE_100.npz')); STYLE100_MD5 = '605a684461f2d497ea8fefd3f1b4ace9'
STYLE_R29 = Path(_gtpaths.src('RT/r29_vidstyle2/style/STYLE.npz'))
CHORD100 = Path(_gtpaths.src('RT/r30_hdtf/crit/style/CHORDSTATS_100.json')); CHORD_R29 = Path(_gtpaths.src('RT/r29_vidstyle2/work/CHORDSTATS.json'))
SUBSETS = C30 / 's0/out/SUBSETS.json'
JIT_SEED = 29700; IDNULL_SEED = 30061; IDINIT_SEED = 30060; P_ID_NULL = 0.3


def log(*a): print(time.strftime('%H:%M:%S'), *a, flush=True)


def dump(obj, path, mode=0o644):
    """atomic json write (tmp + rename)"""
    path = Path(path); tmp = path.with_name(f'.{path.name}.tmp{os.getpid()}')
    with open(tmp, 'w') as f: json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path); os.chmod(path, mode); return path


# ------------------------------------------------------------------ style table with an explicit file (copy of r30_lib.Style statements)
class StyleF:
    def __init__(self, f):
        f = Path(f); z = np.load(f, allow_pickle=False); self.z = {k: z[k] for k in z.files}; self.md5 = fmd5(f); self.file = str(f)
        self.u2s = {str(u): self.z['s_fit'][i] for i, u in enumerate(self.z['units_fit'])}
        self.u2hat_f3 = {str(u): self.z['shat_f3'][i] for i, u in enumerate(self.z['units_f3'])}
        self.units_f3 = [str(u) for u in self.z['units_f3']]

    def span_s(self, D, ids, mode='real'):
        out = np.zeros((len(ids), 2), np.float32)
        for i, j in enumerate(ids):
            u = D.spans[int(j)]['unit']
            if mode == 'real': out[i] = self.u2s[u]
            elif mode == 'hat': out[i] = self.u2hat_f3[u]
            elif mode == 'zero': pass
            else: raise ValueError(mode)
        return out


def style_file(tag): return STYLE_R29 if tag == 'R29' else STYLE100


# ------------------------------------------------------------------ reference-speaker span lists (two orders, each = its original script)
def subset_units(tag='100'):
    return None if tag in ('ALL', 'FULL') else set(json.load(open(SUBSETS))['subsets'][tag]['units'])


def ref_ids_ol(DS, subset='100'):
    """--data ref, --val fold3: DS.spans order"""
    SUBU = subset_units(subset); UF = L.unit_folds(DS)
    keep = [s['j'] for s in DS.spans if s['nseg'] >= M.CTX + 1 and s['split'] in P3.FIT]
    tr = [i for i in keep if (UF[DS.spans[i]['unit']] in (0, 1, 2)) and (SUBU is None or DS.spans[i]['unit'] in SUBU)]
    va = [i for i in keep if UF[DS.spans[i]['unit']] == 3]
    assert all(DS.split[i] <= 6 for i in tr + va) and not (set(tr) & set(va))
    return tr, va


def ref_ids_clv(DS, subset='100'):
    """L.fit_spans order"""
    SUBU = subset_units(subset); spans = L.fit_spans(DS); fold = dict(spans)
    keep = [j for j, f in spans if DS.spans[j]['nseg'] >= M.CTX + 1]
    tr = [j for j in keep if fold[j] in L.TRAIN_FOLDS and (SUBU is None or DS.spans[j]['unit'] in SUBU)]; va = [j for j in keep if fold[j] == L.VAL_FOLD]
    assert all(DS.split[j] <= 6 for j in keep)
    return tr, va


def ref_item(DS, i, fr, sg, c_slot, EMT, AT):
    """generic item of a reference-speaker span (r16 item_of --data generic)"""
    s = DS.spans[i]; rows = np.arange(s['ss'], s['ss'] + s['nseg'])
    return dict(sg=sg, pose=fr['pose'], cls=C.span_slot(c_slot, i), em=EMT[0][rows], attZ=AT['Z'][rows], att_ok=AT['ok'][rows])


# ------------------------------------------------------------------ pinned statistics
def stats_from(path, dtype):
    """--stats_from: dev_sd (8) and brow BM from the frozen file; dtype = the original statement's dtype (float32 from the npz / float64 from the json)"""
    j = json.load(open(path)); dev_sd = np.asarray(j['dev_sd'], dtype)
    BM = (np.asarray(j['brow_logmu'], np.float32), np.asarray(j['brow_logsd'], np.float32))
    return dev_sd, BM, dict(file=str(path), md5=fmd5(path), dev_sd_md5=HD.amd5(np.asarray(j['dev_sd'], np.float32)),
                            bm_md5=HD.amd5(np.r_[BM[0], BM[1]]))


def stats_md5(dev_sd, BM):
    return dict(dev_sd_md5=HD.amd5(np.asarray(dev_sd, np.float32)), bm_md5=HD.amd5(np.r_[np.asarray(BM[0], np.float32), np.asarray(BM[1], np.float32)]))


# ------------------------------------------------------------------ condition wrapper (r29 wrap_model generalised)
def _zero(lin):
    with torch.no_grad(): lin.weight.zero_(); lin.bias.zero_()
    return lin


class StyleAddC(nn.Module):
    def __init__(self, base, holder, cdim):
        super().__init__(); self.base = base; self.lin = _zero(nn.Linear(cdim, base.out_features)); self.__dict__['holder'] = holder; self.__dict__['cdim'] = cdim

    def forward(self, x):
        out = self.base(x); c = self.holder.cur
        if c is None: return out
        return out + self.lin(c.reshape(*out.shape[:-1], self.cdim).to(out.dtype))


class FiLMC(nn.Module):
    def __init__(self, d, holder, cdim):
        super().__init__(); self.g = _zero(nn.Linear(cdim, d)); self.b = _zero(nn.Linear(cdim, d)); self.__dict__['holder'] = holder; self.__dict__['cdim'] = cdim

    def apply_(self, x):
        c = self.holder.cur
        if c is None: return x
        s = c.reshape(*x.shape[:-1], self.cdim).to(x.dtype); return x * (1 + self.g(s)) + self.b(s)


class FiLMInC(nn.Module):
    def __init__(self, base, holder, cdim):
        super().__init__(); self.base = base; self.film = FiLMC(base[0].in_features, holder, cdim)

    def forward(self, x): return self.base(self.film.apply_(x))


def wrap_c(model, cdim=10, n_id=HD.N_ID_ROWS, id_dim=HD.ID_DIM, seed=0):
    """cdim == 2 and n_id == 0: the base construction (same module names, same construction order, same global-RNG use).
    Otherwise + id_emb = Embedding(n_id, id_dim) created last, weights N(0, 1) from a private CPU generator (IDINIT_SEED + seed)."""
    h = L.Holder(); d = model.e_state.out_features
    model.e_state = StyleAddC(model.e_state, h, cdim); model.sty_f = FiLMC(d, h, cdim); model.cb_out = FiLMInC(model.cb_out, h, cdim)
    orig = model.head_h

    def head_h(h_, es, null=None): return model.sty_f.apply_(orig(h_, es, null))
    object.__setattr__(model, 'head_h', head_h); model.__dict__['r29_holder'] = h
    if n_id:
        st = torch.get_rng_state(); emb = nn.Embedding(n_id, id_dim); torch.set_rng_state(st)
        g = torch.Generator(device='cpu').manual_seed(IDINIT_SEED + int(seed))
        with torch.no_grad(): emb.weight.copy_(torch.randn(n_id, id_dim, generator=g))
        model.id_emb = emb
    model.__dict__['r30h_cond'] = dict(cdim=int(cdim), n_id=int(n_id), id_dim=int(id_dim) if n_id else 0)
    assert cdim == 2 + (id_dim if n_id else 0), (cdim, n_id, id_dim)
    return model


def new_params(model):
    return [p for n, p in model.named_parameters() if n.startswith('e_state.lin.') or n.startswith('sty_f.') or n.startswith('cb_out.film.') or n.startswith('id_emb.')]


class CondBank:
    """delegating bank: state() sets holder.cur = c and returns the base bank state.  ID None -> exactly r29 StyleBank (holder.cur = S[sid] + jitter)."""
    def __init__(self, bank, S, holder, jit=None, ID=None, model=None, idgen=None, p_id_null=P_ID_NULL, jit_sd=L.JIT_SD):
        d = self.__dict__; d['_b'] = bank; d['_S'] = S; d['_h'] = holder; d['_jit'] = jit; d['_jsd'] = jit_sd; d['_ID'] = ID; d['_m'] = model; d['_ig'] = idgen; d['_pn'] = p_id_null

    def state(self, sid, t, pose):
        s = self._S[sid]
        if self._jit is not None:
            n = len(sid); assert n % CTX == 0, n
            e = torch.randn(n // CTX, 2, device=s.device, generator=self._jit).repeat_interleave(CTX, 0) * self._jsd; s = s + e
        if self._ID is not None:
            rows = self._ID[sid]
            if self._ig is not None:
                n = len(sid); assert n % CTX == 0, n
                nul = (torch.rand(n // CTX, generator=self._ig) < self._pn).repeat_interleave(CTX, 0).to(rows.device)
                rows = torch.where(nul, torch.zeros_like(rows), rows)
            s = torch.cat([s, self._m.id_emb(rows)], -1)
        self._h.cur = s; return self._b.state(sid, t, pose)

    def __getattr__(self, k): return getattr(self.__dict__['_b'], k)


# ------------------------------------------------------------------ video sampler on explicit recording keys (statements of r29 VidSampler)
class VidSamplerG(L.VidSampler):
    def __init__(self, T, keys, nlen, span_subset=None):
        """keys: recording key per span (T sid order); span_subset: sids eligible for this sampler (slot); others never drawn"""
        sid = T['sid'].cpu().numpy(); t = T['t'].cpu().numpy(); N = len(sid)
        first = np.r_[0, np.flatnonzero(np.diff(sid)) + 1]; self.first = first; self.nlen = np.asarray(nlen, np.int64)
        unit = np.asarray(keys); self.unit = unit; ok_span = np.ones(len(keys), bool) if span_subset is None else np.isin(np.arange(len(keys)), span_subset)
        self.ss, self.inn = {}, {}
        for k in range(len(keys)):
            u = unit[k]
            if ok_span[k] and self.nlen[k] >= L.WLEN: self.ss.setdefault(u, []).append(k)
        g = np.arange(1, N); ok = (sid[g] == sid[g - 1]) & (t[g] + L.WOFF_IN + L.WLEN <= self.nlen[sid[g]]) & ok_span[sid[g]]
        for gg in g[ok]: self.inn.setdefault(unit[sid[gg]], []).append(int(gg))
        self.videos = sorted(u for u in self.ss if u in self.inn)
        self.ss = {u: np.asarray(v) for u, v in self.ss.items()}; self.inn = {u: np.asarray(v) for u, v in self.inn.items()}


# ------------------------------------------------------------------ masked TF loss (tf_loss4 + window weights)
def tf_loss4m(model, bank, T, starts, BM_t, xw=None, null_p=0.0, sem_p=0.0, emb_w=0.0, p_ss=1.0, sem_null_x=False, mask_heads=HD.MASK_HEADS):
    """== P4M.tf_loss4 (dual_path branch) with xw [B] bool = masked (treated) windows: the heads in mask_heads are averaged over the unmasked windows'
    positions only (sum(w nll) / max(1, sum(w) L)); sem_null_x forces the semantic null on the masked windows.  Speech null on the global RNG first,
    semantic null on model.aux() (== tf_loss4).  Returns (o, obj, extra, Bd)."""
    assert not P4M.flags_off(model)
    B = len(starts); nw = None
    if null_p > 0: nw = torch.rand(B, device=DEV) < null_p
    sw = None
    if sem_p > 0: sw = torch.rand(B, device=DEV, generator=model.aux()) < sem_p
    if sem_null_x and xw is not None: sw = (sw if sw is not None else torch.zeros(B, dtype=torch.bool, device=DEV)) | xw
    Bd = P4M.batch4(model, bank, T, starts, nw, sw)
    o, o_dir, ehat, extra = model.forward_tf4(Bd, BM_t, p_ss)
    if xw is None or not bool(xw.any()): terms = {k: v.mean() for k, v in o.items()}; obj = sum(terms.values())
    else:
        w = (~xw).to(torch.float32); Lp = Bd['L']; terms = {}
        for k, v in o.items(): terms[k] = (v * w[:, None]).sum() / torch.clamp(w.sum() * Lp, min=1.0) if k in mask_heads else v.mean()
        obj = sum(terms.values())
    extra['terms'] = terms
    nce = PM.infonce(ehat, Bd['em'], Bd['f'], model.emb_tau); obj = obj + emb_w * nce.mean()
    if model.dual_path:
        extra['nce_aux'] = PM.infonce(extra['aux_e'], Bd['em'], Bd['f'], model.emb_tau)
        obj = obj + model.aux_emb_w * extra['nce_aux'].mean() + model.aux_att_w * extra['aux_att'].mean()
    return o, obj, extra, Bd


# ------------------------------------------------------------------ forced semantic null in rollouts (fix B-1)
def rollout4_semx(model, bank, sid, *a, xmask=None, **kw):
    """== P4M.rollout4(model, bank, sid, ...) when xmask is None.  Otherwise xmask is a bool tensor over the bank streams: for every rollout row whose
    stream is flagged, the semantic code z = model.sem_z(window) is replaced by model.sem_null at every step (the TF path does the same through
    snull; sem_enc still runs on the whole batch, so the aux-RNG use is identical to an un-nulled call).  The per-instance override is removed after
    the call (also on error)."""
    if xmask is None: return P4M.rollout4(model, bank, sid, *a, **kw)
    rows = xmask.to(sid.device)[sid]; assert rows.dtype == torch.bool and rows.ndim == 1, rows.shape
    had = 'sem_z' in model.__dict__; prev = model.__dict__.get('sem_z'); orig = model.sem_z

    def sem_z(semwin, snull=None):
        z = orig(semwin, snull); assert z.shape[0] == rows.shape[0], (z.shape, rows.shape)
        return torch.where(rows[:, None], model.sem_null.expand_as(z), z)
    model.__dict__['sem_z'] = sem_z
    try: return P4M.rollout4(model, bank, sid, *a, **kw)
    finally:
        if had: model.__dict__['sem_z'] = prev
        else: model.__dict__.pop('sem_z', None)


MMD_DEV_DIMS = 8; MMD_DEV_DIMS_MASKED = 6


def mmd_dev_dims(masked):
    """dev dimensions entering the video-matched MMD of one block: masked (treated) block 0:6 (brow dims 6, 7 removed, IMPL 5), else all 8"""
    return MMD_DEV_DIMS_MASKED if masked else MMD_DEV_DIMS


code_md5s = HD.code_md5s


def write_code_sidecar(runs, tag, extra=None):
    """<tag>_code.json (0644, readable while the stage json is sealed): module md5s + docs + state md5 / finite only -- no validation value, no step count"""
    return HD.write_code_sidecar(runs, tag, dict(extra or {}, docs=dict(HD.DOCS_.MD5)))


# ------------------------------------------------------------------ RNG / resume utilities
def rng_state(model=None, gens=None):
    st = dict(torch_cpu=torch.get_rng_state(), torch_cuda=torch.cuda.get_rng_state(), np_global=np.random.get_state())
    if model is not None and getattr(model, '_gen', None) is not None: st['aux'] = model._gen.get_state()
    for k, g in (gens or {}).items():
        if g is not None: st['gen_' + k] = g.get_state()
    return st


def set_rng_state(st, model=None, gens=None):
    torch.set_rng_state(st['torch_cpu']); torch.cuda.set_rng_state(st['torch_cuda']); np.random.set_state(st['np_global'])
    if 'aux' in st and model is not None: model.aux().set_state(st['aux'])
    for k, g in (gens or {}).items():
        if g is not None and ('gen_' + k) in st: g.set_state(st['gen_' + k])


def save_resume(path, mode=None, **kw):
    """atomic torch.save of the resume state; mode (e.g. 0o600 for sealed C-OB runs: curve / best_step live in it) applied before the rename"""
    path = Path(path); tmp = path.with_name(f'.{path.name}.tmp{os.getpid()}'); torch.save(kw, tmp)
    if mode is not None: os.chmod(tmp, mode)
    os.replace(tmp, path); return path


def save_pt(obj, path, mode=None):
    """torch.save + optional chmod (sealed runs: 0600)"""
    torch.save(obj, path)
    if mode is not None: os.chmod(path, mode)
    return path


def load_resume(path): return torch.load(path, map_location='cpu', weights_only=False)                 # RNG states must stay CPU ByteTensors


def sd_md5(m): return hashlib.md5(b''.join(p.detach().cpu().numpy().tobytes() for p in m.state_dict().values())).hexdigest()


def sched_fp(rows):
    """schedule fingerprint: md5 of the per-step (step, lr..., slot sizes, val, ckpt) rows -- identical for matched arms"""
    return hashlib.md5(json.dumps(rows).encode()).hexdigest()
