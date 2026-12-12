#!/usr/bin/env python3
"""r80 step 7: HDTF shard rewrite with the r80 encoders and no LLM input.  GPU, project environment, python -I -B.
Copy of the original r80 build script (not imported: it opens the Qwen PCA at import).  Verbatim: tokens, chain, unit_words, es_of / k4_em
statements, ref_scalars, Base, RawTables, person, span_info, run_batch (index format).  Changes:
  * ctx: hub | pa | ev_z | lex4 | presence1 = 142 columns, standardised with D80/tables/ref142.npz (== OB_REF without columns 141:157, gate G-CTX80 c);
    presence = the word rule of unit_ctx_tracks (prob >= 0.5 and lexicon token), no Qwen file is read;
  * encoders: D80/sgk2/runs/{C_s0-2, VQ_c1_K8_s0-2} (SGK2N din 142); K4 centroids D80/coarse/k4_centroids.npz r0;
  * sem (41 columns, layout unchanged): 0:17 = TL, 39 = has-sentence (TS >= 0), 40 = TH, recomputed from the snapped ASR words with the statements of
    the original statements minus the Qwen lines (no D/text/*.npz, no D/llm/*.npz is opened); columns 17:39 = 0;
  * outputs: D80/b4/<tag>/<person>.pkl + D80/b4/index_<tag>.json; no timing rows are written into the r30 runtime tree.
Modes:  --batch AB --identity <identity_B.json> --tag AB   write the shards (the reproduction record is required only with --check_repro)
        --repro                                            gate G-ESREPRO / G-SEMREPRO: ORIGINAL path (Qwen tracks, OB_REF 158, original 6 encoders and
                                                           centroids) on every AB person vs the stored r30 AB shards (es block-cos median >= 0.9999, K4 and em
                                                           per segment identical / em block-cos min >= 0.9999); and the new sem columns 0:17/39/40 vs the shards
                                                           (bitwise).  Writes only gates/G-ESREPRO.json.
Options (give the root options to see the full help with defaults): --batch --identity --tag --out --repro --gate_out --dump_dir
  inputs --ref_cache --hub_pca --ob_ref --rf_sd --attr_stats --ref142 --runs --centroids (--repro only: --old_runs --old_centroids --text_pca
  --old_index); --device (default cuda); --check_repro."""
import os as _os, sys as _sys; _sys.path.insert(0, _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))))   # repo root (gtlib)
from gtlib import paths as _gtpaths
import argparse as _ap                                                       # noqa: E402
if not _gtpaths.given('J') and _gtpaths.HELP_ONLY:   # no roots: the modules below read data at import; show the description only
    _ap.ArgumentParser(description=__doc__, formatter_class=_ap.RawDescriptionHelpFormatter).parse_args(['-h'])
import os, sys, json, time, pickle, hashlib, copy, argparse
from pathlib import Path
from gtlib.r80 import r80_common as R80
os.environ['P3_OUT'] = str(R80.D80 / 'tmp/p3_out')   # output root of the p2b / p3 modules imported below; nothing is written there
import numpy as np
from gtlib.hdtf import r30_common as RC                                                                     # noqa: E402
J = RC.J; R16 = J / 'r16_pretrain'
from gtlib.r80 import r80_model as M80                                                       # noqa: E402
VM = M80.VM; SM = M80.SM
from gtlib.s3 import s1_data as S1D; from gtlib.s3 import s2_data as SD2; from gtlib.s3 import s3_prep as P3p; from gtlib.s3 import s3r_prep as P3R; from gtlib.s3 import s1_fit as F1  # noqa: E402,E401,F401
from gtlib.ob import obr_common as OC; from gtlib.ob import os_common as O                                                   # noqa: E402,E401,F401
from gtlib.sg import p4attr as PA                                                                        # noqa: E402
from gtlib.sg import sem_text as ST                                                                      # noqa: E402  (functions sentences / constants only)
import torch                                                                               # noqa: E402
from scipy.signal import butter, sosfiltfilt                                               # noqa: E402
CA = J / 'ob_base_r1/cache'; FPS = 25; DEV = 'cuda'
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
t0 = time.time(); log = lambda *a: print('%6.0fs' % (time.time() - t0), *a, flush=True)
SOS_APEX = butter(4, 3.125, fs=25, output='sos')
META = PCA = REF = REF142 = OLD = NEW = None; INP = {}                                        # set by load_inputs() from the command line
CFG = {}


def add_input_args(ap):
    """input files of this step (also used by r80_r40.py); every default is the location the original run used"""
    ap.add_argument('--ref_cache', default=str(CA), help='reference-speaker segment cache (meta.pkl, spans.json, s_dur.npy); external input, not produced by this '
                    'repository (default <data_root>/ob_base_r1/cache)')
    ap.add_argument('--hub_pca', default=str(J / 'csv/s3_hubpca.npz'), help='PCA of the HuBERT features (mu / sd / V); external input (default <data_root>/csv/s3_hubpca.npz)')
    ap.add_argument('--ob_ref', default=str(R16 / 'out' / _gtpaths.fname('ob_ref')), help='reference-speaker standardisation (au_mu / au_sd; ctx_* for the earlier '
                    '158-column context); external input from the earlier pipeline (default <data_root>/r16_pretrain/out/<ob_ref>)')
    ap.add_argument('--rf_sd', default=str(J / 'sg/sgk2/resid/tables/rf_sd.npz'), help='residual scales sd_p / sd_v; external input (default '
                    '<data_root>/sg/sgk2/resid/tables/rf_sd.npz)')
    ap.add_argument('--attr_stats', default=str(PA.STATS_FILE), help='mean / sd of the three segment attributes (YD, log ns1, log peak); external input from '
                    'the earlier pipeline (default: gtlib.sg.p4attr.STATS_FILE)')
    ap.add_argument('--ref142', default=str(R80.D80 / 'tables/ref142.npz'), help='standardisation of the 142-column context, written by r80_ctx.py --qwen off '
                    '(default <runtime_root>/r80_noqwen/tables/ref142.npz)')
    ap.add_argument('--runs', default=str(R80.D80 / 'sgk2/runs'), help='encoders C_s0-2 / VQ_c1_K8_s0-2, written by r80_sgk.py (default <runtime_root>/r80_noqwen/sgk2/runs)')
    ap.add_argument('--centroids', default=str(R80.D80 / 'coarse' / _gtpaths.fname('k4_centroids')), help='K4 centroids, written by r80_k4.py build '
                    '(default <runtime_root>/r80_noqwen/coarse/<k4_centroids>)')
    ap.add_argument('--old_runs', default=str(J / 'sg/sgk2/vq/runs'), help='--repro only: encoders of the earlier pipeline (158-column context); not produced '
                    'by this repository (default <data_root>/sg/sgk2/vq/runs)')
    ap.add_argument('--old_centroids', default=str(J / 'sg/p2b/coarse/codes' / _gtpaths.fname('k4_centroids')), help='--repro only: K4 centroids of the earlier '
                    'pipeline; not produced by this repository (default <data_root>/sg/p2b/coarse/codes/<k4_centroids>)')
    ap.add_argument('--text_pca', default=str(J / 'sg/harness/feats' / _gtpaths.fname('text_pca')), help='--repro only: PCA of the sentence-model word features; '
                    'not produced by this repository (default <data_root>/sg/harness/feats/<text_pca>)')
    ap.add_argument('--old_index', default=str(RC.D / 'b4' / _gtpaths.fname('ab_index')), help='--repro only: index of the stored earlier HDTF shards; not '
                    'produced by this repository (default <HDTF tree>/b4/<ab_index>)')
    ap.add_argument('--device', default='cuda', help='torch device (default cuda; cpu works but is slow)')
    ap.add_argument('--check_repro', action='store_true', help='require the reproduction record (gates/G-ESREPRO.json, written by --repro) to have passed before '
                    'writing shards; off by default')


def load_inputs(A):
    """read the inputs named by add_input_args"""
    global CA, META, PCA, REF, REF142, OLD, NEW, DEV
    CA = Path(A.ref_cache); DEV = A.device; INP.update(vars(A))
    META = pickle.load(open(CA / 'meta.pkl', 'rb')); z = np.load(A.hub_pca); PCA = (z['mu'], z['sd'], z['V'])
    REF = np.load(A.ob_ref); REF142 = np.load(A.ref142); PA.STATS_FILE = Path(A.attr_stats)
    OLD = dict(name='old', runs=Path(A.old_runs), din=158, cen=Path(A.old_centroids))
    NEW = dict(name='new', runs=Path(A.runs), din=142, cen=Path(A.centroids))


# ------------------------------------------------------------------ frames / segments (verbatim)
def tokens(sg):
    cen, thr, pm, pv, EDGES = META['cen'], META['thr'], META['pm'], META['pv'], META['edges']
    for g in sg:
        if g is None: continue
        dd = g['d'][:, :3]; aa = np.linalg.norm(dd, axis=1); u = dd / np.maximum(aa, 1e-9)[:, None]
        g['dir'] = np.where(aa < thr, 0, 1 + np.argmax(u @ cen.T, 1)); g['bk'] = np.searchsorted(EDGES, g['dur'], side='right')
        g['fine'] = np.concatenate([g['d'], (g['prof'] - pm) @ pv.T, np.log(g['dur'])[:, None]], 1).astype(np.float32)


def chain(S1, S2, takes, hubdir, evdir):
    fr = P3p.frames_for(S1, hubdir=hubdir, pca=PCA); sg = P3p.segs_for(S1, S2, fr, takes); tokens(sg)
    P3R.augment(fr, sg, S1, S2, evdir)
    for f, g in zip(fr, sg):                                                               # s3r2_prep statements
        if g is None: continue
        n = len(f['L1']); ee = np.minimum(g['s'] + g['dur'], n - 1); g['fine'][:, 22:24] = f['pose'][ee, 6:8]
    for f, g in zip(fr, sg):                                                               # s3r4_prep statements
        if g is None: continue
        sp = np.r_[0, np.linalg.norm(np.diff(sosfiltfilt(SOS_APEX, f['pose'][:, :3].astype(float), axis=0), axis=0), axis=1)]
        rel = np.array([np.argmax(sp[s:s + d]) / max(1, d - 1) if d > 1 else 0.5 for s, d in zip(g['s'], g['dur'])], np.float32)
        g['fine'] = np.concatenate([g['fine'][:, :24], rel[:, None], g['fine'][:, 24:]], 1).astype(np.float32)
    return fr, sg


CI = {c: i for i, c in enumerate(O.CATS)}; FLAGS = ('NEG', 'NUM', 'SELF', 'WE')


def unit_words(aj):
    W = json.load(open(aj))['words']; raw = [w['word'] for w in W]
    if not raw: return []
    toks, C, sid, pos, isq = O.tag_words(raw)
    return [dict(on_s=float(w['start']), off_s=float(w['end']), word=w['word'], prob=float(w.get('prob', 1.0)), tok=t, cats=C[i]) for i, (w, t) in enumerate(zip(W, toks))]


def unit_ctx_tracks_old(W, qz, L):                                                         # verbatim (gate only)
    QH = np.load(INP['text_pca']); QMU, QPC = QH['mu'].astype(np.float64), QH['pc'].astype(np.float64)
    FT = np.zeros((L, 4), np.uint8); QT = np.zeros((L, 17), np.float32)
    qw = [str(w) for w in qz['word']]; assert len(qw) == len(W) and all(a.strip() == b['word'].strip() for a, b in zip(qw, W))
    if not W: return FT, QT
    proj = ((qz['feat'].astype(np.float64) - QMU) @ QPC).astype(np.float32)
    for i, w in enumerate(W):
        if w['prob'] < 0.5 or not w['tok']: continue
        s = int(round(w['on_s'] * FPS)); e = max(int(round(w['off_s'] * FPS)), s + 1)
        for k, c in enumerate(FLAGS):
            if w['cats'][CI[c]]: FT[max(s, 0):min(e, L), k] = 1
        QT[max(s, 0):min(e, L), :16] = proj[i]; QT[max(s, 0):min(e, L), 16] = 1.0
    return FT, QT


def unit_ctx_tracks_new(W, L):
    """unit_ctx_tracks without the Qwen lines: FT [L, 4] uint8 and the presence column [L, 1] float32"""
    FT = np.zeros((L, 4), np.uint8); PT = np.zeros((L, 1), np.float32)
    if not W: return FT, PT
    for i, w in enumerate(W):
        if w['prob'] < 0.5 or not w['tok']: continue
        s = int(round(w['on_s'] * FPS)); e = max(int(round(w['off_s'] * FPS)), s + 1)
        for k, c in enumerate(FLAGS):
            if w['cats'][CI[c]]: FT[max(s, 0):min(e, L), k] = 1
        PT[max(s, 0):min(e, L), 0] = 1.0
    return FT, PT


def ctx_z(f, FT, QT):
    """verbatim, with the reference chosen by the mode (old: OB_REF 158; new: ref142 on [FT | presence])"""
    a, n = f['a'], len(f['L1'])
    X = np.concatenate([np.asarray(f['hub'], np.float32), f['pa'].astype(np.float32),
                        (f['ev'].astype(np.float32) - np.asarray(META['ev_mu'], np.float32)) / np.asarray(META['ev_sd'], np.float32),
                        FT[a:a + n].astype(np.float32), QT[a:a + n]], 1)
    RF_ = REF if CFG['enc']['din'] == 158 else REF142; assert X.shape[1] == CFG['enc']['din']
    Z = np.zeros_like(X); k = RF_['ctx_keep']; Z[:, k] = (X[:, k] - RF_['ctx_cm'][k]) / RF_['ctx_cs'][k]; return Z.astype(np.float16)


ENC = {}


def encoders():
    if not ENC:
        e = CFG['enc']
        for tag, K in [(f'C_s{s}', 0) for s in (0, 1, 2)] + [(f'VQ_c1_K8_s{s}', 8) for s in (0, 1, 2)]:
            m = M80.SGK2N(K=K, din=e['din']).to(DEV); m.load_state_dict(torch.load(e['runs'] / tag / 'best.pt', map_location=DEV)); m.eval(); ENC[tag] = m
    return ENC


@torch.no_grad()
def es_of(ctx_list):
    E = encoders(); ctx = torch.as_tensor(np.concatenate(ctx_list), device=DEV); nn_ = np.array([len(c) for c in ctx_list]); fs = np.r_[0, np.cumsum(nn_)[:-1]]
    span_of = np.repeat(np.arange(len(nn_)), nn_); tt = torch.as_tensor(np.arange(len(span_of)) - fs[span_of], device=DEV)
    n_t = torch.as_tensor(nn_[span_of], device=DEV); f0t = torch.as_tensor(fs[span_of], device=DEV); soff = torch.as_tensor(SM.SOFF, device=DEV)
    out = np.zeros((len(span_of), 192), np.float16)
    for g, tag in enumerate([f'VQ_c1_K8_s{s}' for s in (0, 1, 2)]):
        m = E[tag]
        for a in range(0, len(span_of), 4096):
            r = torch.arange(a, min(a + 4096, len(span_of)), device=DEV); t = tt[r, None]; n = n_t[r, None]; f0 = f0t[r, None]
            pos = t + soff[None]; valid = (pos >= 0) & (pos < n)
            x = ctx[f0 + pos.clamp(min=0).minimum(n - 1)].float().clamp(-SM.CLAMP, SM.CLAMP) * valid[..., None]
            with torch.autocast(DEV.split(':')[0], dtype=torch.bfloat16, enabled=VM.AMP): s = m.sp(x, ~valid)
            out[a:a + len(r), 64 * g:64 * (g + 1)] = torch.nn.functional.normalize(s.float(), dim=-1).cpu().numpy().astype(np.float16)
    return [out[fs[i]:fs[i] + nn_[i]] for i in range(len(nn_))]


def ref_scalars():
    z = np.load(INP['rf_sd']); sd_p, sd_v = z['sd_p'], z['sd_v']
    sp = json.load(open(CA / 'spans.json')); split = np.asarray(sp['split']); ss = np.asarray(sp['sstart']); ns = np.asarray(sp['nseg'])
    sel = np.flatnonzero(split <= 6)
    rows = np.concatenate([np.arange(ss[j], ss[j] + ns[j]) for j in sel])
    dur = np.asarray(np.load(CA / 's_dur.npy', mmap_mode='r')[rows]).astype(np.int64)
    ld = np.log(dur)
    info = dict(sd_p=sd_p.tolist(), sd_v=sd_v.tolist(), rf_sd_md5=fmd5(INP['rf_sd']), ld_mu=float(ld.mean()), ld_sd=float(ld.std()),
                n_split06_segments=int(len(rows)), n_split06_spans=int(len(sel)), split_labels_present=sorted(set(int(x) for x in split)),
                note='rows selected by spans.json split <= 6 before reading s_dur.npy (mmap slice); seg.npz / SM.Tables not opened')
    return info


class Base:
    def __init__(self, info):
        self.sd_p = torch.as_tensor(np.asarray(info['sd_p'], np.float32), device=DEV); self.sd_v = torch.as_tensor(np.asarray(info['sd_v'], np.float32), device=DEV)
        self.ld_mu, self.ld_sd = float(info['ld_mu']), float(info['ld_sd']); self.kk = torch.arange(SM.KMAX, device=DEV)


class RawTables(SM.Tables):
    def __init__(self, rf, t, dur, fs, n, base):
        self.dev = DEV; g = lambda x: torch.as_tensor(np.asarray(x, np.int64), device=DEV)
        self.rf = torch.as_tensor(np.asarray(rf, np.float32), device=DEV); self.t, self.dur, self.fs, self.n = g(t), g(dur), g(fs), g(n)
        self.sd_p, self.sd_v, self.ld_mu, self.ld_sd, self.kk = base.sd_p, base.sd_v, base.ld_mu, base.ld_sd, base.kk


@torch.no_grad()
def k4_em(T, N):
    E = encoders(); MC = np.zeros((N, 192), np.float32); EM = np.zeros((N, 192), np.float32); CEN = CFG['cen']
    for g in range(3):
        for a in range(0, N, 2048):
            idx = torch.arange(a, min(a + 2048, N), device=DEV)
            MC[a:a + len(idx), 64 * g:64 * (g + 1)] = E[f'C_s{g}'].em(T, idx).cpu().numpy()
            EM[a:a + len(idx), 64 * g:64 * (g + 1)] = E[f'VQ_c1_K8_s{g}'].em(T, idx).cpu().numpy()
    X = np.concatenate([MC[:, 64 * g:64 * (g + 1)] / np.linalg.norm(MC[:, 64 * g:64 * (g + 1)], axis=1, keepdims=True) for g in range(3)], 1).astype(np.float64)
    k4 = np.argmin(((X[:, None, :] - CEN[None]) ** 2).sum(-1), 1)
    if CFG.get('keep_x'): CFG['last_x'] = X                                                   # dump only (no effect on any output)
    EMn = np.concatenate([EM[:, 64 * g:64 * (g + 1)] / np.linalg.norm(EM[:, 64 * g:64 * (g + 1)], axis=1, keepdims=True) for g in range(3)], 1).astype(np.float32)
    return k4.astype(np.int64), EMn


def bcos(A, B):
    return [float(np.median((A[:, 64 * g:64 * (g + 1)] * B[:, 64 * g:64 * (g + 1)]).sum(1) / (np.linalg.norm(A[:, 64 * g:64 * (g + 1)], axis=1) * np.linalg.norm(B[:, 64 * g:64 * (g + 1)], axis=1) + 1e-12))) for g in range(3)]


# ------------------------------------------------------------------ text tracks without Qwen (the original statements minus the qwen lines)
_TT = {}


def text_tracks(u, aj, hubdir):
    if u in _TT: return _TT[u]
    T = len(np.load(hubdir / f'{u}.npy', mmap_mode='r'))
    W = json.load(open(aj))['words']; raw = [w['word'] for w in W]
    TL = np.zeros((T, 17), np.uint8); TH = np.zeros(T, np.uint8); TS = np.full(T, -1, np.int32)
    if raw:
        toks, C, sid, pos, isq = ST.O.tag_words(raw)
        on = np.array([w['start'] for w in W], float); off = np.array([w['end'] for w in W], float); pr = np.array([w.get('prob', 1.0) for w in W], float)
        sen = ST.sentences(raw, on, off, [bool(t) for t in toks])
        Lu = max([T] + [int(round((x + ST.LAG) * FPS)) + 2 for x in off])
        TL = np.zeros((Lu, 17), np.uint8); TH = np.zeros(Lu, np.uint8); TS = np.full(Lu, -1, np.int32)
        keep = (pr >= ST.MINPROB) & np.array([bool(t) for t in toks])
        for i in np.flatnonzero(keep):
            s = int(round(on[i] * FPS)); eL = max(int(round((off[i] + ST.LAG) * FPS)), s + 1); eD = max(int(round(off[i] * FPS)), s + 1)
            TL[s:eL] |= C[i].astype(np.uint8); TH[s:eD] = 1
        for k, (a_, b_, r) in enumerate(sen):
            f0 = int(round(on[a_] * FPS)); f1 = max(int(round((off[b_] + ST.LAG) * FPS)), f0 + 1); TS[f0:f1] = k
    _TT[u] = (TL, TH, TS); return _TT[u]


def sem_frames_new(u, f, aj, hubdir):
    TL, TH, TS = text_tracks(u, aj, hubdir); a, n = f['a'], len(f['L1']); si = TS[a:a + n]; has = si >= 0
    X = np.zeros((n, 41), np.float16); X[:, 0:17] = TL[a:a + n]
    X[:, 39] = has; X[:, 40] = TH[a:a + n]; return X                                       # columns 17:39 stay 0


# ------------------------------------------------------------------ one person
def person(S1, S2, takes, HUB, EV, words_of, qwen_of, norm, role, base, video_of):
    fr0, sg0 = chain(copy.deepcopy(S1), S2, takes, HUB, EV)
    units = sorted({s['unit'] for s in S1}); stats = dict(video={}, unit={})
    dd_all = [g['d'] for g in sg0 if g is not None]
    def sd6(lst): return np.concatenate(lst).std(0).tolist() if lst and sum(len(x) for x in lst) > 1 else None
    stats['person_sd6'] = sd6(dd_all); stats['n_segs_pass1'] = int(sum(len(x) for x in dd_all))
    for v in sorted({video_of(u) for u in units}):
        stats['video'][v] = dict(sd6=sd6([g['d'] for s, g in zip(S1, sg0) if g is not None and video_of(s['unit']) == v]),
                                 n_segs=int(sum(len(g['d']) for s, g in zip(S1, sg0) if g is not None and video_of(s['unit']) == v)))
    au_mu, au_sd = REF['au_mu'], REF['au_sd']
    Aau = [f['au'][:, :2] for f in S2 if f is not None]
    AUa = (np.concatenate(Aau).mean(0), np.concatenate(Aau).std(0)) if Aau else (au_mu, au_sd)
    stats['au_mean'] = np.asarray(AUa[0]).tolist(); stats['au_sd'] = np.asarray(AUa[1]).tolist()
    assert norm == 'none'
    fr, sg = fr0, sg0
    keep = [i for i, g in enumerate(sg) if g is not None]
    if not keep: return [], stats
    ctxs = []; sems = []; cache_u = None
    for i in keep:
        f = fr[i]; u = f['unit']
        if cache_u != u:
            W = unit_words(words_of(u)); Lh = len(np.load(HUB / f'{u}.npy', mmap_mode='r'))
            L = max([Lh] + [int(round(w['off_s'] * FPS)) + 1 for w in W])
            if CFG['mode'] == 'old': FT, QT = unit_ctx_tracks_old(W, np.load(qwen_of(u)), L)
            else: FT, QT = unit_ctx_tracks_new(W, L)
            cache_u = u
        ctxs.append(ctx_z(f, FT, QT)); sems.append(sem_frames_new(u, f, words_of(u), HUB))
    ess = es_of(ctxs)
    nn_ = np.array([len(fr[i]['L1']) for i in keep]); fs = np.r_[0, np.cumsum(nn_)[:-1]]
    rf = np.concatenate([fr[i]['pose'][:, :3] for i in keep]); T_ = np.concatenate([sg[i]['s'] for i in keep]); Du = np.concatenate([sg[i]['dur'] for i in keep])
    FS = np.concatenate([np.full(len(sg[i]['s']), fs[j]) for j, i in enumerate(keep)]); NN = np.concatenate([np.full(len(sg[i]['s']), nn_[j]) for j, i in enumerate(keep)])
    tab = RawTables(rf, T_, Du, FS, NN, base); k4, em = k4_em(tab, len(T_)); del tab
    if DEV.startswith('cuda'): torch.cuda.empty_cache()
    st = PA.load_stats(); MU, SD = np.asarray(st['MU']), np.asarray(st['SD'])
    spans = []; o = 0
    for j, i in enumerate(keep):
        f, g = fr[i], sg[i]; ns = len(g['s'])
        at = PA.seg_attrs(f['pose'][:, :3], g['s'], g['dur']); A = np.stack([at['YD'], at['logns1'], at['logpeak']], 1)
        ok = np.isfinite(A).all(1); Z = np.where(ok[:, None], (np.nan_to_num(A) - MU) / SD, 0.0)
        frames = dict(pose=f['pose'].astype(np.float32), L1=f['L1'].astype(np.float32), x=f['x'].astype(np.float32), pa=f['pa'].astype(np.float32),
                      hub=np.asarray(f['hub'], np.float16), ev=f['ev'].astype(np.float32), es=ess[j], sem=sems[j])
        segs = {k: np.asarray(g[k]) for k in ('s', 'dur', 'dir', 'bk', 'blink', 'brel', 'fine', 'prof', 'd')}
        spans.append(dict(unit=f['unit'], a=int(f['a']), n=int(len(f['L1'])), nseg=int(ns), role=role(f['unit']), off=f['off'].astype(np.float32),
                          has_au=bool(f['has_au']), frames=frames, segs=segs, k4=k4[o:o + ns], em=em[o:o + ns], attZ=Z.astype(np.float64), att_ok=ok, attA=A))
        o += ns
    assert o == len(k4)
    return spans, stats


def span_info(spans):                                                                      # verbatim
    k4 = np.concatenate([s['k4'] for s in spans]) if spans else np.zeros(0, int)
    return dict(n_spans=len(spans), n_frames=int(sum(s['n'] for s in spans)), n_segs=int(sum(s['nseg'] for s in spans)),
                windows16=int(sum(max(0, s['nseg'] - 16 + 1) for s in spans if s['nseg'] >= 17)), k4_counts=np.bincount(k4, minlength=4).tolist(),
                dir7_counts=(np.bincount(np.concatenate([s['segs']['dir'] for s in spans]), minlength=7).tolist() if spans else [0] * 7),
                es_finite=bool(all(np.isfinite(s['frames']['es'].astype(np.float32)).all() for s in spans)),
                sem_has_text=float(np.mean(np.concatenate([s['frames']['sem'][:, 39] for s in spans]).astype(np.float32))) if spans else None)


def persons_of(batch, identity):                                                           # selection statements (verbatim)
    vids = [v for b in batch for v in RC.load_videos(b)] if batch == 'AB' else RC.load_videos(batch)
    val = {v['person']: v['val'] for v in RC.load_videos()}
    idm = json.load(open(identity))['units'] if identity else None
    by_p, role_p, drop = {}, {}, {}
    for v in vids:
        for uu in v['units']:
            u = uu['unit']
            if idm is not None:
                e = idm.get(u)
                if not e or not e.get('include'): continue
                p = e['person']; r = e['role']; drop[u] = {int(a) for a, b in e.get('drop_spans', [])}
            else:
                if not RC.done(u, 'build'): continue
                p = v['person']; r = 'va' if val[p] else 'tr'
            by_p.setdefault(p, []).append(u)
            if role_p.setdefault(p, r) != r: raise SystemExit(f'identity map gives person {p} two roles')
    return by_p, role_p, drop


def person_inputs(p, by_p, drop):
    S1, S2, TK = [], [], []
    for u in sorted(by_p[p]):
        d = pickle.load(open(RC.D / 'units' / f'{u}.pkl', 'rb'))
        keep = [i for i, s_ in enumerate(d['s1']) if int(s_['a']) not in drop.get(u, set())]
        S1 += [d['s1'][i] for i in keep]; S2 += [d['s2'][i] for i in keep]; TK += d['takes']
    return S1, S2, TK


def run_batch(batch, base, binfo, identity=None, tag=None, out_root=None):
    tag = tag or batch; out_root = Path(out_root) if out_root else R80.D80 / 'b4'
    out = out_root / tag; out.mkdir(parents=True, exist_ok=True)
    by_p, role_p, drop = persons_of(batch, identity)
    index = dict(batch=batch, tag=tag, plan_md5=RC.PLAN_MD5, r80_plan='r80_noqwen/PLAN_C3_zh.md', code=fmd5(__file__), common_md5=fmd5(R80.__file__),
                 model_md5=fmd5(M80.__file__), norm='none', scalars=binfo, persons={}, identity=(dict(file=str(identity), md5=fmd5(identity)) if identity else None),
                 encoders={t: fmd5(NEW['runs'] / t / 'best.pt') for t in [f'C_s{s}' for s in (0, 1, 2)] + [f'VQ_c1_K8_s{s}' for s in (0, 1, 2)]},
                 centroids=dict(file=str(NEW['cen']), md5=fmd5(NEW['cen'])), ref142_md5=fmd5(INP['ref142']), sem='0:17 TL, 39 has, 40 TH; 17:39 = 0')
    for p in sorted(by_p):
        tp = time.time(); S1, S2, TK = person_inputs(p, by_p, drop)
        rp = role_p[p]; role = (lambda u: rp)
        spans, stats = person(S1, S2, TK, RC.D / 'hub_full', RC.D / 'events', lambda u: RC.D / 'asr_snapped' / f'{u}.json', None, 'none', role, base, RC.video_of)
        for s in spans: s['person'] = p; s['video'] = RC.video_of(s['unit'])
        f = out / f'{p}.pkl'
        RC.atomic_pickle(f, dict(person=p, role=rp, units=sorted(by_p[p]), spans=spans, stats=stats, norm='none', plan_md5=RC.PLAN_MD5, code=fmd5(__file__), r80=True))
        inf = span_info(spans); inf.update(role=rp, units=sorted(by_p[p]), file=str(f), md5=fmd5(f), stats=stats, secs=round(time.time() - tp, 2))
        index['persons'][p] = inf; log(p, json.dumps({k: v for k, v in inf.items() if k not in ('stats',)}))
    tot = dict(n_persons=len(index['persons']), n_spans=sum(v['n_spans'] for v in index['persons'].values()), n_frames=sum(v['n_frames'] for v in index['persons'].values()),
               n_segs=sum(v['n_segs'] for v in index['persons'].values()), windows16=sum(v['windows16'] for v in index['persons'].values()),
               k4_counts=np.sum([v['k4_counts'] for v in index['persons'].values()], 0).tolist() if index['persons'] else [0] * 4,
               es_finite=all(v['es_finite'] for v in index['persons'].values()),
               roles={r: dict(persons=sum(v['role'] == r for v in index['persons'].values()), frames=sum(v['n_frames'] for v in index['persons'].values() if v['role'] == r),
                              windows16=sum(v['windows16'] for v in index['persons'].values() if v['role'] == r)) for r in ('tr', 'va')},
               secs=round(time.time() - t0, 1), maxrss_mb=RC.maxrss_mb(), gpu_peak=R80.gpu_peak())
    index['total'] = tot
    RC.atomic_json(out_root / f'index_{tag}.json', index); log('TOTAL', json.dumps(tot))


def run_repro(base, binfo, identity, gate_out=None, dump_dir=None):
    """G-ESREPRO / G-SEMREPRO over every AB person: original path vs stored r30 AB shards.
    gate_out: json path (default gates/G-ESREPRO.json); dump_dir: if set, per-person pickles of the computed (unit, a) keys, per-span es, per-segment k4 / em
    and the float64 K4 input X"""
    if dump_dir: Path(dump_dir).mkdir(parents=True, exist_ok=True); CFG['keep_x'] = True
    by_p, role_p, drop = persons_of('AB', identity); worst = dict(es_bcos_med_min=1.0, k4_agree_min=1.0, em_bcos_min=1.0, em_bitequal_frac_min=1.0)
    sem_bad = 0; sem_n = 0; nsp = 0; per = {}; k4_all = []; same_sets = True
    ix_old = json.load(open(INP['old_index']))
    for p in sorted(by_p):
        S1, S2, TK = person_inputs(p, by_p, drop); rp = role_p[p]
        spans, _ = person(S1, S2, TK, RC.D / 'hub_full', RC.D / 'events', lambda u: RC.D / 'asr_snapped' / f'{u}.json', lambda u: RC.D / 'qwen' / f'{u}.npz',
                          'none', (lambda u: rp), base, RC.video_of)
        if dump_dir:
            with open(Path(dump_dir) / f'{p}.pkl', 'wb') as fh:
                pickle.dump(dict(person=p, keys=[(s['unit'], int(s['a'])) for s in spans], nseg=[int(s['nseg']) for s in spans], es=[s['frames']['es'] for s in spans],
                                 k4=[s['k4'] for s in spans], em=[s['em'] for s in spans], X=CFG.pop('last_x', None)), fh, protocol=4)
        ref = pickle.load(open(ix_old['persons'][p]['file'], 'rb'))['spans']
        Rk = {(s['unit'], s['a']): s for s in ref}; Mk = {(s['unit'], s['a']): s for s in spans}
        same_sets &= set(Rk) == set(Mk); d = {}
        for key in sorted(set(Rk) & set(Mk)):
            r, m = Rk[key], Mk[key]; nsp += 1
            eb = bcos(m['frames']['es'].astype(np.float32), r['frames']['es'].astype(np.float32)); worst['es_bcos_med_min'] = min(worst['es_bcos_med_min'], min(eb))
            ka = float((m['k4'] == r['k4']).mean()); worst['k4_agree_min'] = min(worst['k4_agree_min'], ka); k4_all.append(m['k4'] == r['k4'])
            ea, eb2 = m['em'].astype(np.float64), r['em'].astype(np.float64)
            emc = min(float(((ea[:, 64 * g:64 * (g + 1)] * eb2[:, 64 * g:64 * (g + 1)]).sum(1) / (np.linalg.norm(ea[:, 64 * g:64 * (g + 1)], axis=1) * np.linalg.norm(eb2[:, 64 * g:64 * (g + 1)], axis=1))).min()) for g in range(3))
            worst['em_bcos_min'] = min(worst['em_bcos_min'], emc); worst['em_bitequal_frac_min'] = min(worst['em_bitequal_frac_min'], float(np.all(m['em'] == r['em'], 1).mean()))
            cols = np.r_[0:17, 39, 40]; sm, sr = m['frames']['sem'][:, cols], r['frames']['sem'][:, cols]
            sem_n += sm.size; sem_bad += int((sm.view(np.uint16) != sr.view(np.uint16)).sum())
        per[p] = dict(n=len(set(Rk) & set(Mk)))
        log('repro', p, 'spans', len(spans), json.dumps(worst), 'sem_bad', sem_bad)
    k4f = float(np.mean(np.concatenate(k4_all)))
    g = dict(gate='G-ESREPRO', n_persons=len(by_p), n_spans_compared=nsp, same_span_sets=same_sets, worst=worst, k4_agree_all=k4f,
             PASS=bool(same_sets and worst['es_bcos_med_min'] >= 0.9999 and worst['k4_agree_min'] == 1.0 and worst['em_bcos_min'] >= 0.9999),
             rule='original path (Qwen tracks, OB_REF, original encoders / centroids) vs stored r30 AB shards: es per-span block-cos median >= 0.9999, '
                  'K4 identical per segment, em block cos min >= 0.9999 (PLAN_C3 sec. 3; PLAN_zh G-ESREPRO)',
             G_SEMREPRO=dict(rule='new no-text-npz sem columns 0:17, 39, 40 == stored shard columns (bitwise)', n_values=sem_n, n_diff=sem_bad, PASS=sem_bad == 0),
             code=fmd5(__file__), index_old_md5=fmd5(INP['old_index']), gpu_peak=R80.gpu_peak(), secs=round(time.time() - t0, 1))
    g['PASS_ALL'] = bool(g['PASS'] and g['G_SEMREPRO']['PASS'])
    g['dump_dir'] = str(dump_dir) if dump_dir else None
    R80.dump(g, Path(gate_out) if gate_out else R80.G80 / 'G-ESREPRO.json'); log('G-ESREPRO', 'PASS' if g['PASS_ALL'] else 'FAIL', json.dumps({k: v for k, v in g.items() if k != 'per'}))
    return g['PASS_ALL']


def esrepro_ok():
    """production may start iff G-ESREPRO passed, or it failed only on the archive comparison and
    the release conditions hold: G-SEMREPRO passed, the same-machine check G-ESREPRO-TES passed, and markers/g_esrepro.done exists"""
    rg = R80.G80 / 'G-ESREPRO.json'
    if not rg.exists(): return False, 'G-ESREPRO.json missing'
    g = json.load(open(rg))
    if g.get('PASS_ALL'): return True, 'G-ESREPRO PASS'
    t = R80.G80 / 'G-ESREPRO-TES.json'; mk = R80.D80 / 'markers/g_esrepro.done'
    ok = bool(g.get('G_SEMREPRO', {}).get('PASS') and t.exists() and json.load(open(t)).get('PASS') and mk.exists())
    return ok, ('G-ESREPRO FAIL (archive comparison); released: G-SEMREPRO PASS, G-ESREPRO-TES PASS, marker g_esrepro.done' if ok
                else 'G-ESREPRO FAIL and not released')


def setup(mode):
    CFG['mode'] = mode; CFG['enc'] = OLD if mode == 'old' else NEW
    CFG['cen'] = np.load(CFG['enc']['cen'])['r0_centroids'].astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--batch', help='HDTF batch to rewrite (AB)'); ap.add_argument('--repro', action='store_true', help='reproduction check of the stored shards (writes only the gate record)')
    ap.add_argument('--identity', help='identity table of the batch (identity_B.json)'); ap.add_argument('--tag', help='output tag (default = --batch)')
    ap.add_argument('--out', default=None, help='output root: <out>/<tag>/<person>.pkl and <out>/index_<tag>.json (default <runtime_root>/r80_noqwen/b4)')
    ap.add_argument('--gate_out', default=None, help='--repro only: gate json path (default gates/G-ESREPRO.json); reruns write elsewhere')
    ap.add_argument('--dump_dir', default=None, help='--repro only: write per-person computed es / k4 / em / K4 input X pickles here')
    add_input_args(ap)
    a = ap.parse_args(); load_inputs(a)
    binfo = ref_scalars(); log('scalars', json.dumps(binfo)); base = Base(binfo)
    if a.repro:
        setup('old'); sys.exit(0 if run_repro(base, binfo, a.identity, a.gate_out, a.dump_dir) else 3)
    if a.check_repro:
        ok, why = esrepro_ok(); log('G-ESREPRO basis:', why)
        if not ok: log('STOP: G-ESREPRO has not passed and is not released'); sys.exit(3)
    setup('new'); run_batch(a.batch, base, binfo, identity=a.identity, tag=a.tag, out_root=a.out)


if __name__ == '__main__':
    main()
