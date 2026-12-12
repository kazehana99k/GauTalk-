#!/usr/bin/env python3
"""r30 Stage-H data helpers (R30_STAGEH_IMPL.md 164d5d83 sections 3-5).  Pure numpy / pickle / json; no project module is imported here, so the module is
usable from the p4lib processes and from the p3lib process.
  HDTF table      load_hdtf(tag): D/b4/index_<tag>.json + person shards; S1 spans with nseg >= CTX + 1; recording-unit key = (video, identity label)
  s table         r29 definition (500-frame non-overlapping windows from every span start, 3.125 Hz low-pass of rot, log std; yaw = col 1,
                  pitch = col 0; mean over the recording unit's windows), standardised with the reference-speaker folds 0-2 constants; P-SHUFS permutation
  e_id table      194 rows x 8: row 0 null, row 1 reference speaker, rows 2.. confirmed HDTF train identities with >= 2 videos (sorted labels)
  OFF-SAMP        donor table (one draw per treated span, donor j != i from the pool), apply_offsamp (off[6:8] <- o', pose[:, 6:8] += delta, fine[:, 22:24] += delta)
  G-OFF-ID / G-OFF-PT helpers, cluster bootstrap Spearman CI
  build_generic   the generic build statements (p2b build + e_m rows + attribute rows) on explicit per-span items
Addendum S2 (4daf4ca6, r30.H.S2): donor_excl 'cluster_iv' (HDTF: other identity AND other video; reference speaker: other video) and the provenance identity / video /
recording-unit checks (S2 1.1); policy-addendum designation (444 + exactly one R30H-POLICY line == the selection; S2 2, fix F-2);
code sidecars without any time / step / validation key (S2 4, fix F-3); identity-edge fallback from the npz shape (S2 6); OpenFace yaw helpers for
G-S-XTRACK (S2 7)."""
from gtlib import paths as _gtpaths
import os, sys, re, json, pickle, hashlib
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr

J = Path(_gtpaths.src('J')); D = Path(_gtpaths.src('RT/r30_hdtf'))
pass
from gtlib.sg import stiff as ST                                                                          # noqa: E402  (pure numpy / scipy; 3.125 Hz 4th-order zero-phase low-pass)
fmd5 = lambda p: hashlib.md5(open(p, 'rb').read()).hexdigest()
amd5 = lambda a: hashlib.md5(np.ascontiguousarray(np.asarray(a)).tobytes()).hexdigest()
CTX = 16; W500 = 500; N_ID_ROWS = 194; ID_DIM = 8; ID_NULL = 0; ID_REF = 1
OFFSAMP_SEED = dict(HDTF=30070, OB=30071, HDTF_SN=30072); SHUF_SEED = 30090; GOFFPT_SEED = 30075
MASK_HEADS = ('brow', 'bl', 'blk')                                                          # IMPL section 5
pass; from gtlib.hdtf import r30h_docs as DOCS_   # noqa: E402  (stdlib; the single md5 table of the frozen documents)
S1_MD5 = DOCS_.MD5['addendum_s1']                                                          # R30_ADDENDUM_H_S1.md (frozen)
S2_FILE = DOCS_.FILE['addendum_s2']; S2_MD5 = DOCS_.MD5['addendum_s2']                                          # R30_ADDENDUM_H_S2.md (frozen)
POLICY_RE = re.compile(r'^R30H-POLICY: offsamp_mode=(\S+) offpt_rule=(\S+) donor_excl=(\S+)\s*$')
NOT_POLICY_MD5 = {'b7f606a2b74731d707e8cbf10bf3cef9': 'R30_CRITERION.md', '6f42f4c2d2546c74df81635c54c81ad1': 'R30_ADDENDUM_H_USER.md',
                  '164d5d83df8929f0698e914d989cacde': 'R30_STAGEH_IMPL.md', 'c9dfb9e4e43ba69d83a44f6770a89164': 'R30_ADDENDUM_H_S1.md'}
# OFF-SAMP / G-OFF-PT variants.  Defaults = the IMPL 4.2 / 4.3 rule (+ addendum S1 section 4: donors from another cluster).  Other values are ordinary
# options; when a --policy file is also given, its R30H-POLICY line must equal the selection.
OFFSAMP_MODES = ('donor', 'median'); OFFPT_RULES = ('rho', 'provenance'); DONOR_EXCL = ('cluster', 'self', 'cluster_iv')    # cluster_iv: S2 1.1 (HDTF: other identity AND other video)
DEFAULT_POLICY = dict(offsamp_mode='donor', offpt_rule='rho', donor_excl='cluster')


def policy_from_file(path):
    """the single machine-readable selection line of a policy addendum (S2 2, fix F-2) -> dict(offsamp_mode, offpt_rule, donor_excl); asserts exactly one"""
    lines = [ln.rstrip('\n') for ln in open(path, encoding='utf-8') if ln.startswith('R30H-POLICY:')]
    assert len(lines) == 1, (str(path), f'{len(lines)} R30H-POLICY lines (exactly one required)')
    m = POLICY_RE.match(lines[0]); assert m, (str(path), lines[0], 'malformed R30H-POLICY line')
    sel = dict(offsamp_mode=m.group(1), offpt_rule=m.group(2), donor_excl=m.group(3))
    assert sel['offsamp_mode'] in OFFSAMP_MODES and sel['offpt_rule'] in OFFPT_RULES and sel['donor_excl'] in DONOR_EXCL, sel
    return sel, lines[0]


def check_policy_file(policy):
    """S2 2 (fix F-2): a policy addendum is accepted when it carries exactly one R30H-POLICY line.  -> dict(file, md5, step, selection, line)"""
    p = Path(policy); m = fmd5(p)
    sel, line = policy_from_file(p)
    return dict(file=str(p), md5=m, selection=sel, line=line)


def resolve_policy(offsamp_mode, offpt_rule, donor_excl, policy=None):
    """-> dict(offsamp_mode, offpt_rule, donor_excl, policy (file / md5 / step / line) or None, default).  The policy file is optional; when it is
    given (check_policy_file), its R30H-POLICY line must equal the command-line selection."""
    assert offsamp_mode in OFFSAMP_MODES and offpt_rule in OFFPT_RULES and donor_excl in DONOR_EXCL, (offsamp_mode, offpt_rule, donor_excl)
    sel = dict(offsamp_mode=offsamp_mode, offpt_rule=offpt_rule, donor_excl=donor_excl); pol = None
    if policy:
        pol = check_policy_file(policy)
        assert pol['selection'] == sel, (pol['selection'], sel, 'command-line selection differs from the policy addendum R30H-POLICY line')
    return dict(sel, policy=pol, default=bool(sel == DEFAULT_POLICY))


def policy_key(p):
    """the part of a resolved policy that must match across C-OB (OFFSAMP_OB), P (H2SET) and the S2 addendum (fix F-2)"""
    return dict(offsamp_mode=p['offsamp_mode'], offpt_rule=p['offpt_rule'], donor_excl=p['donor_excl'], policy_md5=(p.get('policy') or {}).get('md5'))


# ------------------------------------------------------------------ HDTF table
def index_file(tag): return D / 'b4' / f'index_{tag}.json'


def load_hdtf(tag, ctx=CTX + 1):
    """-> (spans, info).  spans: list of dicts (frames, segs, k4, em, attZ, att_ok, off, unit, a, n, nseg, role, person, video, has_au, rec, shard);
    order = sorted person label, then shard order.  Only S1 spans with nseg >= ctx (17) are kept (IMPL 3.2)."""
    ixf = index_file(tag); ix = json.load(open(ixf)); spans = []; man = []; dropped = 0
    for p in sorted(ix['persons']):
        e = ix['persons'][p]; f = Path(e['file']); m = fmd5(f); assert m == e['md5'], (f, m, e['md5'])
        d = pickle.load(open(f, 'rb')); assert d['person'] == p
        for s in d['spans']:
            if int(s['nseg']) < ctx: dropped += 1; continue
            s = dict(s); s['rec'] = rec_key(s); s['shard'] = str(f); spans.append(s)
            man.append(dict(person=p, role=s['role'], unit=s['unit'], video=s['video'], a=int(s['a']), n=int(s['n']), nseg=int(s['nseg']),
                            has_au=bool(s.get('has_au', True)), shard=f.name, shard_md5=m))
    info = dict(tag=tag, index=str(ixf), index_md5=fmd5(ixf), identity=ix.get('identity'), norm=ix.get('norm'), n_spans=len(spans), n_dropped_short=dropped,
                manifest_md5=hashlib.md5(json.dumps(man, sort_keys=True).encode()).hexdigest())
    return spans, info, man


def check_units_table(h2, man):
    """The HDTF training-unit table (h2set) belongs to the loaded shards: its per-span manifest (person, role, unit, video, a, n, nseg, has_au,
    shard file name) equals the one of the index just loaded.  The shard md5 is left out of the comparison: it changes whenever the shards
    are rebuilt, while the spans (and so the table) stay the same.  Raises AssertionError with the counts of the spans that differ."""
    key = lambda m: json.dumps({k: v for k, v in m.items() if k != 'shard_md5'}, sort_keys=True)
    got, want = sorted(map(key, man)), sorted(map(key, h2['manifest']))
    assert got == want, (f'h2set does not match the HDTF shard index: {len(set(want) - set(got))} h2set spans not in the index, '
                         f'{len(set(got) - set(want))} index spans not in the h2set')


def rec_key(s): return f"{s['video']}|{s['person']}"


def summary(spans):
    out = {}
    for r in ('tr', 'va'):
        S = [s for s in spans if s['role'] == r]
        out[r] = dict(identities=len({s['person'] for s in S}), recordings=len({s['rec'] for s in S}), spans=len(S),
                      hours=round(sum(int(s['n']) for s in S) / 25 / 3600, 4), no_au_spans=int(sum(1 for s in S if not s.get('has_au', True))))
    return out


# ------------------------------------------------------------------ s table (r29 definition)
def win_y(rot):
    """one span's rot [n, 3] -> rows (y_yaw, y_pitch) of the 500-frame non-overlapping windows from the span start (per span)"""
    lp = ST.lowpass(np.asarray(rot, np.float64)); out = []
    for w0 in range(0, len(lp) - W500 + 1, W500): out.append((np.log(lp[w0:w0 + W500, 1].std()), np.log(lp[w0:w0 + W500, 0].std())))
    return out


def s_raw_groups(rot_by_span, group_of_span):
    """rot_by_span: list of [n, 3]; group_of_span: list of keys -> {key: (raw [2] = (yaw, pitch) window means, n_windows)}"""
    acc = {}
    for rot, g in zip(rot_by_span, group_of_span): acc.setdefault(g, []).extend(win_y(rot))
    return {g: (np.asarray(v).mean(0), len(v)) for g, v in acc.items() if len(v)}


def hdtf_s_table(spans, s_mu, s_sd):
    """per recording unit (tr and va): s_raw, s (standardised with the reference-speaker folds 0-2 constants, not truncated), n windows; recordings without any
    500-frame window are listed in 'no_window' (they keep no s and are excluded from the training table by the caller)"""
    raw = s_raw_groups([s['frames']['pose'][:, :3] for s in spans], [s['rec'] for s in spans])
    recs = sorted({s['rec'] for s in spans}); role = {s['rec']: s['role'] for s in spans}
    tab = {}
    for r in recs:
        if r not in raw: continue
        v, n = raw[r]; tab[r] = dict(s_raw=v.tolist(), s=((v - np.asarray(s_mu)) / np.asarray(s_sd)).tolist(), n_windows=int(n), role=role[r])
    return dict(table=tab, no_window=[r for r in recs if r not in raw], s_mu=list(map(float, s_mu)), s_sd=list(map(float, s_sd)))


def shuffled_s(stab, seed=SHUF_SEED):
    """P-SHUFS: the s rows of the HDTF TRAIN recording units permuted as whole rows (default_rng(30090)); va rows untouched"""
    tr = sorted(r for r, e in stab['table'].items() if e['role'] == 'tr'); perm = np.random.default_rng(seed).permutation(len(tr))
    out = {r: list(e['s']) for r, e in stab['table'].items()}
    for i, r in enumerate(tr): out[r] = list(stab['table'][tr[perm[i]]]['s'])
    return out, dict(seed=seed, order=tr, perm=perm.tolist())


# ------------------------------------------------------------------ G-S-XTRACK helpers (IMPL 3.3; addendum S2 7)
def of_yaw(csv_path):
    """OpenFace FeatureExtraction csv -> dict(frame0 [N] (0-based frame index), success [N], conf [N], ry [N] (pose_Ry, rad)); only the first 11 columns
    are parsed (frame, face_id, timestamp, confidence, success, pose_T*, pose_R*).  Missing file -> None."""
    import csv as _csv
    p = Path(csv_path)
    if not p.exists(): return None
    with open(p, newline='') as f:
        rd = _csv.reader(f, skipinitialspace=True); head = [h.strip() for h in next(rd)]
        ix = {k: head.index(k) for k in ('frame', 'confidence', 'success', 'pose_Ry')}; rows = []
        for r in rd:
            if len(r) <= max(ix.values()): continue
            rows.append((int(float(r[ix['frame']])) - 1, float(r[ix['success']]), float(r[ix['confidence']]), float(r[ix['pose_Ry']])))
    a = np.asarray(rows, np.float64) if rows else np.zeros((0, 4))
    return dict(frame0=a[:, 0].astype(np.int64), success=a[:, 1], conf=a[:, 2], ry=a[:, 3], file=str(p))


def xtrack_span_windows(of, a, n, conf_min=0.8):
    """s_raw,yaw windows of one S1 span from OpenFace: frames [a, a + n) of the unit (OpenFace frame f -> index f - 1), good = success == 1 and
    confidence >= conf_min, the other span frames linearly interpolated from the good frames inside the span (np.interp, edges held), then the
    win_y rule on yaw (3.125 Hz low-pass, 500-frame windows from the span start, log std).  -> list of window values, or None (< 2 good frames)"""
    if of is None: return None
    m = (of['frame0'] >= a) & (of['frame0'] < a + n); fr = of['frame0'][m] - a
    good = (of['success'][m] == 1) & (of['conf'][m] >= conf_min); fr_g = fr[good]; y_g = of['ry'][m][good]
    if len(fr_g) < 2: return None
    o = np.argsort(fr_g, kind='stable'); y = np.interp(np.arange(n), fr_g[o], y_g[o])
    lp = ST.lowpass(y[:, None]); return [float(np.log(lp[w0:w0 + W500, 0].std())) for w0 in range(0, n - W500 + 1, W500)]


# ------------------------------------------------------------------ e_id table
IDF_KEYS = ('units', 'edges', 'rules', 'review')
IDF_UNIT_KEYS = ('person', 'role', 'include', 'video', 'name', 'subset')                    # subset 'RD' = unnamed unit (its 'name' is the video stem)
IDF_A2_KEYS = ('checks', 'review_named', 'basis')


def check_identity_format(idf, require_a2=False, allow_missing_edges=False):
    """format asserts for the identity file (fix m4): A1 keys always; A2 keys (identity_A_a2 / identity_B written by the A2 code) when required or
    present.  Missing keys -> AssertionError (the caller turns it into a failing gate: no silent pass on a format change).
    allow_missing_edges (addendum S2 6, the IMPL 3.2 fallback): a file WITHOUT an edges list is accepted; the caller recomputes the edges from the npz
    shape (edges_from_shape).  Every other key is still required."""
    keys = [k for k in IDF_KEYS if not (allow_missing_edges and k == 'edges')]
    miss = [k for k in keys if k not in idf]; assert not miss, f'identity file lacks {miss}'
    assert isinstance(idf['units'], dict) and idf['units'], 'identity units must be a non-empty dict'
    if not (allow_missing_edges and not isinstance(idf.get('edges'), list)): assert isinstance(idf['edges'], list), 'identity edges must be a list'
    assert isinstance(idf['review'], list), 'identity review must be a list'
    assert isinstance(idf['rules'], dict) and 'threshold' in idf['rules'], 'identity rules.threshold missing'
    for u, e in idf['units'].items():
        mu = [k for k in IDF_UNIT_KEYS if k not in e]; assert not mu, (u, mu)
    for e in (idf['edges'] if isinstance(idf.get('edges'), list) else []) + idf['review']:
        assert isinstance(e.get('pair'), (list, tuple)) and len(e['pair']) == 2 and 'cos' in e, e
    a2 = require_a2 or any(k in idf for k in IDF_A2_KEYS)
    if a2:
        ma = [k for k in IDF_A2_KEYS if k not in idf]; assert not ma, f'A2-format identity file lacks {ma}'
        assert idf['checks'].get('passed') is True and not idf['checks'].get('stops'), ('identity checks not passed', idf['checks'])
        assert idf['rules'].get('names_authoritative') is True, 'A2 rule names_authoritative missing'
        assert isinstance(idf['review_named'], list), 'review_named must be a list'
        for e in idf['review_named']: assert isinstance(e.get('pair'), (list, tuple)) and len(e['pair']) == 2 and 'cos' in e, e
    return dict(format='A2' if a2 else 'A1', n_units=len(idf['units']), n_edges=(len(idf['edges']) if isinstance(idf.get('edges'), list) else None), n_review=len(idf['review']),
                n_review_named=len(idf.get('review_named', [])) if a2 else None)


ID_TH = 0.95                                                                                # identity step threshold (A1 sec. 1 / A2 sec. 3)
NPZ_DIR = D / 'npz'


def shape_units(idf):
    """the units the identity step compared (built units = include True, plus units excluded by the identity rule itself, code XI)"""
    return sorted(u for u, e in idf['units'].items() if e.get('include', True) or 'XI' in (e.get('codes') or []))


def edges_from_shape(idf, confirm_file=None, npz_dir=None, th=None):
    """addendum S2 6 (the IMPL 3.2 fallback): identity edges recomputed by the identity step's own rule when the identity file lists none --
    cosine of the L2-normalised EMICA npz 'shape' vectors (float64, norm + 1e-12) >= 0.95, or a confirmed 'same' pair, minus a
    confirmed 'different' pair, over every pair of shape_units(idf) (all pairs, also same-name and different-name named pairs: a superset of
    edges + review_named, i.e. the conservative closure).  Reads <npz_dir>/<unit>.npz 'shape' only.
     th None (default; ops record H3) = the identity file's rules.threshold.  -> (edges, info)"""
    npz_dir = Path(npz_dir or NPZ_DIR); units = shape_units(idf)
    if th is None: th = float(idf['rules']['threshold'])                                    # ops record H3 (review M7): the identity file's own rules.threshold (0.95 today)
    assert 0.0 < th <= 1.0, th
    conf = json.load(open(confirm_file)) if confirm_file and Path(confirm_file).exists() else {}
    same = {tuple(sorted(p)) for p in conf.get('same', [])}; diff = {tuple(sorted(p)) for p in conf.get('different', [])}
    have = [u for u in units if (npz_dir / f'{u}.npz').exists()]; miss = [u for u in units if u not in set(have)]
    S = np.stack([np.load(npz_dir / f'{u}.npz', allow_pickle=False)['shape'].astype(np.float64) for u in have]) if have else np.zeros((0, 1))
    Sn = S / (np.linalg.norm(S, axis=1, keepdims=True) + 1e-12); Cm = Sn @ Sn.T; U = idf['units']; edges = []
    rd = lambda u: U[u].get('subset') == 'RD'
    for i, u in enumerate(have):
        for j in range(i + 1, len(have)):
            w = have[j]; c = float(Cm[i, j]); pair = tuple(sorted((u, w)))
            if pair in diff: continue
            if c >= th or pair in same:
                kind = 'RD-RD' if (rd(u) and rd(w)) else ('named-named' if not (rd(u) or rd(w)) else 'RD-named')
                edges.append(dict(pair=list(pair), cos=round(c, 4), kind=kind, confirmed_same=bool(pair in same), source='npz_shape'))
    info = dict(edges_source='recomputed_from_npz_shape (addendum S2 6)', npz_dir=str(npz_dir), n_units_considered=len(units), n_units_with_shape=len(have),
                units_without_shape=miss, n_edges=len(edges), threshold=th, rule='r30_identity cosine on L2-normalised npz shape (float64, +1e-12)')
    return edges, info


def identity_edges(idf, confirm_file=None, npz_dir=None):
    """(edges, info): the identity file's own list, or the S2 6 recomputation when the file lists none"""
    if isinstance(idf.get('edges'), list): return idf['edges'], dict(edges_source='identity_file', n_edges=len(idf['edges']))
    return edges_from_shape(idf, confirm_file, npz_dir)


def train_spans(spans, train_recs):
    """the HDTF spans that actually enter the training table: role tr and recording with an s row (>= one 500-frame window)"""
    return [s for s in spans if s['role'] == 'tr' and s['rec'] in train_recs]


def id_table(spans, identity_file=None, confirm_file=None, train_recs=None, edges=None):
    """rows: 0 null, 1 reference speaker, 2.. HDTF identities (sorted labels) with role tr, >= 2 distinct videos among the spans that ENTER the training table
    (train_recs: recordings with an s row; fix m5), and confirmed: named = confirmed unless two different names share the identity without a confirmed
    'same' link (A2: names are authoritative); an RD cluster only if every CROSS-VIDEO edge among its units is a 'same' pair of identity_confirm.json
    (edges between units of the same video do not need confirmation; a unit of unknown video counts as cross-video).  194 rows reserved."""
    tr = [s for s in spans if s['role'] == 'tr'] if train_recs is None else train_spans(spans, train_recs); vids = {}
    for s in tr: vids.setdefault(s['person'], set()).add(s['video'])
    same = set(); units = {}; edges_in = edges; edges = list(edges_in) if edges_in is not None else []
    if identity_file:
        idf = json.load(open(identity_file)); units = idf.get('units', {})
        if edges_in is None: edges = idf.get('edges') if isinstance(idf.get('edges'), list) else []   # S2 6: the caller passes the recomputed edges
    unit_person = {u: e.get('person') for u, e in units.items()}
    unit_video = {u: e.get('video') for u, e in units.items()}
    for s in spans: unit_video.setdefault(s['unit'], s['video'])
    if confirm_file and Path(confirm_file).exists():
        same = {tuple(sorted(p)) for p in json.load(open(confirm_file)).get('same', [])}
    rows = {}; detail = {}
    for p in sorted(vids):
        nv = len(vids[p]); rd = p.startswith('RD:')
        if nv < 2: detail[p] = dict(videos=nv, row=ID_NULL, why='single video (training table)'); continue
        if rd:
            inner = [e for e in edges if unit_person.get(e['pair'][0]) == p and unit_person.get(e['pair'][1]) == p]
            cross = [e for e in inner if unit_video.get(e['pair'][0]) is None or unit_video.get(e['pair'][0]) != unit_video.get(e['pair'][1])]
            ok = bool(cross) and all(tuple(sorted(e['pair'])) in same for e in cross)
            if not ok: detail[p] = dict(videos=nv, row=ID_NULL, why='RD cluster not confirmed', cross_edges=cross); continue
        named_u = [u for u in units if unit_person.get(u) == p and units[u].get('include', True) and units[u].get('name') and units[u].get('subset') != 'RD']
        names = sorted({units[u]['name'] for u in named_u})                                 # RD units carry the video stem as 'name': not a person name
        if len(names) > 1:                                                                  # A2: two names in one identity only through confirmed 'same'
            nu = named_u; par = {u: u for u in nu}

            def find(x):
                while par[x] != x: par[x] = par[par[x]]; x = par[x]
                return x
            for a, b in same:
                if a in par and b in par: par[find(a)] = find(b)
            groups = {}
            for u in nu: groups.setdefault(find(u), set()).add(units[u]['name'])
            npar = {n: n for n in names}                                                    # names linked when they share a confirmed-same unit group

            def nfind(x):
                while npar[x] != x: npar[x] = npar[npar[x]]; x = npar[x]
                return x
            for g in groups.values():
                g = sorted(g)
                for n2 in g[1:]: npar[nfind(n2)] = nfind(g[0])
            linked = len({nfind(n) for n in names}) == 1
            if not linked: detail[p] = dict(videos=nv, row=ID_NULL, why='two different names without a confirmed same link', names=names); continue
        rows[p] = 2 + len(rows); detail[p] = dict(videos=nv, row=rows[p], why='named' if not rd else 'RD confirmed', names=names)
    assert 2 + len(rows) <= N_ID_ROWS, len(rows)
    return dict(n_rows=N_ID_ROWS, dim=ID_DIM, null=ID_NULL, ref=ID_REF, rows=rows, detail=detail, n_hdtf_rows=len(rows),
                counted_on='spans entering the training table' if train_recs is not None else 'all role-tr spans')


def span_id_row(s, idt):
    """the e_id row the trainer gives an HDTF span (slot_A / hva_rows): train identity row or null; va always null"""
    return int(idt['rows'].get(s['person'], ID_NULL)) if s['role'] == 'tr' else ID_NULL


def g_id(idt, spans, train_recs=None):
    """G-ID (IMPL 3.4; fix m5): rows <= 192; no validation identity holds a row; every identity's training spans get exactly one row (computed with the
    trainer's own rule span_id_row); every row id inside [2, 194).  'reference-speaker windows only row 1' is asserted by the trainer (id_rows in the stage json)."""
    va = {s['person'] for s in spans if s['role'] == 'va'}
    trs = train_spans(spans, train_recs) if train_recs is not None else [s for s in spans if s['role'] == 'tr']
    per = {}
    for s in trs: per.setdefault(s['person'], set()).add(span_id_row(s, idt))
    one = all(len(v) == 1 for v in per.values()); in_range = all(2 <= r < N_ID_ROWS for r in idt['rows'].values())
    va_rows = sorted({span_id_row(s, idt) for s in spans if s['role'] == 'va'})
    ok = bool(idt['n_hdtf_rows'] <= 192 and not (va & set(idt['rows'])) and one and in_range and va_rows in ([], [ID_NULL]))
    return dict(gate='G-ID', n_hdtf_rows=idt['n_hdtf_rows'], le_192=bool(idt['n_hdtf_rows'] <= 192), no_va_row=bool(not (va & set(idt['rows']))),
                one_row_per_identity=bool(one), rows_in_range=bool(in_range), va_span_rows=va_rows, PASS=ok)


def g_id_split(spans, identity_file, confirm_file=None, require_a2=False, npz_dir=None):
    """G-ID-SPLIT-H: (i) no identity in both roles; (ii) transitive closure of the identity edges (cos >= threshold plus confirm 'same', minus
    'different') over all listed units: no train identity connected to a validation identity.  A2 files: the named-pair review list (review_named,
    never auto-merged under A2) is ADDED to the closure for pairs >= threshold that are not confirmed different (conservative reading of IMPL 3.2).
    Format asserts first (fix m4).  Addendum S2 6 (supersedes S1 7 m4 'fallback not implemented'): an identity file WITHOUT an edges list is no longer
    a failing gate; the edges are recomputed from the npz shape by the identity step's rule (edges_from_shape; every unit pair, conservative) and the
    gate records edges_source.  A unit the identity step compared but whose npz is missing -> FAIL (cannot be verified).  Review-band pairs counted only."""
    idf = json.load(open(identity_file))
    try: fmt = check_identity_format(idf, require_a2, allow_missing_edges=True)
    except AssertionError as e:
        return dict(gate='G-ID-SPLIT-H', PASS=False, why=f'identity file format: {e}')
    try: edges, einfo = identity_edges(idf, confirm_file, npz_dir)
    except Exception as e:
        return dict(gate='G-ID-SPLIT-H', PASS=False, why=f'edge recomputation from npz shape failed: {e!r}'[:400])
    units = idf['units']; role_p = {}
    for u, e in units.items():
        if e.get('include', True) and e.get('person'): role_p.setdefault(e['person'], set()).add(e.get('role'))
    both = sorted(p for p, r in role_p.items() if len(r) > 1)
    conf = json.load(open(confirm_file)) if confirm_file and Path(confirm_file).exists() else {}
    same = {tuple(sorted(p)) for p in conf.get('same', [])}; diff = {tuple(sorted(p)) for p in conf.get('different', [])}
    par = {u: u for u in units}

    def find(x):
        while par[x] != x: par[x] = par[par[x]]; x = par[x]
        return x
    thr = idf['rules']['threshold']
    E = [tuple(sorted(e['pair'])) for e in edges if e['cos'] >= thr or e.get('confirmed_same')] + sorted(same)
    E += [tuple(sorted(e['pair'])) for e in idf.get('review_named', []) if e['cos'] >= thr]
    for a, b in E:
        if (a, b) in diff or a not in par or b not in par: continue
        par[find(a)] = find(b)
    comp = {}
    for u, e in units.items(): comp.setdefault(find(u), set()).add(e.get('role') if e.get('include', True) else 'excluded')
    mixed = sum(1 for r in comp.values() if 'tr' in r and 'va' in r)
    rb = [r for r in idf['review']]
    rb_trva = sum(1 for r in rb if {units.get(r['pair'][0], {}).get('role'), units.get(r['pair'][1], {}).get('role')} == {'tr', 'va'})
    miss_ok = not einfo.get('units_without_shape')
    return dict(gate='G-ID-SPLIT-H', format=fmt, identities_in_both_roles=both, components_tr_va=mixed, review_band_tr_va_pairs=rb_trva, edges=einfo,
                PASS=bool(not both and mixed == 0 and miss_ok))


# ------------------------------------------------------------------ OFF-SAMP
def offsamp_donors(treated_keys, pool_keys, pool_off, seed, cluster_of=None):
    """one draw per treated span (in the given order) from default_rng(seed).
    cluster_of None (IMPL 4.2 'j != i', donor_excl 'self'): donor index j uniform over the pool with j != i when the span is in the pool
      (rng.integers(len - 1), shifted past i), uniform over the whole pool otherwise.
    cluster_of = key -> cluster (addendum S1 section 4, donor_excl 'cluster'; HDTF: identity label, reference speaker: video unit): j uniform over the pool spans
      of OTHER clusters (one rng.integers(n_eligible) per treated span; eligible = pool order).
    cluster_of = key -> tuple of labels (addendum S2 1.1, donor_excl 'cluster_iv'; HDTF: (identity, video), reference speaker: (video,)): eligible = pool spans that
      differ from the receiver in EVERY component (other identity AND other video); same single draw per treated span.
    The only inputs are the keys, the pool OFF values, the clusters and the seed -- never any receiver motion quantity (G-OFF-PT provenance).
    -> {key: (donor key, o' [8])}"""
    rng = np.random.default_rng(seed); pos = {k: i for i, k in enumerate(pool_keys)}; n = len(pool_keys); out = {}
    if cluster_of is not None:
        pcl_list = [cluster_of(k) for k in pool_keys]; tup = bool(pcl_list) and isinstance(pcl_list[0], tuple)
        if tup: assert all(isinstance(c, tuple) and len(c) == len(pcl_list[0]) for c in pcl_list), 'cluster_iv: tuple clusters of one length'
        else: pcl = np.asarray(pcl_list, dtype=object)
    for k in treated_keys:
        if cluster_of is not None:
            c = cluster_of(k)
            if tup: elig = np.flatnonzero(np.asarray([all(a_ != b_ for a_, b_ in zip(pc, c)) for pc in pcl_list], bool))
            else: elig = np.flatnonzero(pcl != c)
            assert len(elig), k
            j = int(elig[int(rng.integers(len(elig)))])
        elif k in pos:
            j = int(rng.integers(n - 1)); j = j + 1 if j >= pos[k] else j
        else: j = int(rng.integers(n))
        out[k] = (pool_keys[j], np.asarray(pool_off[j], np.float32).copy())
    return out


def offsamp_median(treated_keys, pool_off):
    """'drop' variant (offsamp_mode 'median'; only by a frozen policy addendum): o'[6:8] = per-dim median of the pool OFF[6:8] for every treated span
    (constant -> carries no span-level brow information).  o'[0:6] = pool median too (unused: apply_offsamp only replaces 6:8).  -> {key: ('MEDIAN', o')}"""
    med = np.median(np.asarray(pool_off, np.float64), axis=0).astype(np.float32)
    return {k: ('MEDIAN', med.copy()) for k in treated_keys}


def donor_cluster_fn(policy, cluster_of, cluster_iv_of=None):
    """the cluster function the donor draw uses under the resolved policy"""
    if policy['donor_excl'] == 'cluster_iv': assert cluster_iv_of is not None, 'donor_excl cluster_iv needs the (identity, video) cluster function'; return cluster_iv_of
    return cluster_of if policy['donor_excl'] == 'cluster' else None


def build_donors(treated_keys, pool_keys, pool_off, seed, cluster_of, policy, cluster_iv_of=None):
    """donor table for one population under the resolved policy (resolve_policy)"""
    if policy['offsamp_mode'] == 'median': return offsamp_median(treated_keys, pool_off)
    return offsamp_donors(treated_keys, pool_keys, pool_off, seed, donor_cluster_fn(policy, cluster_of, cluster_iv_of))


def offpt_provenance(donors, treated_keys, pool_keys, pool_off, seed, cluster_of, policy, gid, cluster_iv_of=None, ident_of=None, video_of=None, rec_of=None):
    """G-OFF-PT provenance checks (offpt_rule 'provenance' gates on these -- addendum S2 1.1; under 'rho' they are reported only):
    (a) G-OFF-ID passed (model-visible brow inputs carry no level beyond o');
    (b) the donor table is reproduced bitwise from (treated keys, pool keys, pool OFF, clusters, seed) alone -- no receiver motion quantity is an input
        (donor independence);
    (c) build_donors / offsamp_donors take no motion argument (signature check);
    (d) donor_excl 'cluster': no donor from the receiver's own cluster;
    (e) donor_excl 'cluster_iv' (S2 1.1): every replacement value comes from a donor span of a DIFFERENT identity AND a DIFFERENT recording unit AND a
        different video than the receiver (ident_of / rec_of / video_of; ident_of None = single-identity population (reference speaker): identity not applicable,
        recorded as such, the video / recording-unit conditions still apply).
    The median variant has no donor span: (d) / (e) not applicable."""
    import inspect
    re_ = build_donors(treated_keys, pool_keys, pool_off, seed, cluster_of, policy, cluster_iv_of)
    same = all(re_[k][0] == donors[k]['donor'] and np.array_equal(np.asarray(re_[k][1], np.float32), np.asarray(donors[k]['o_new'], np.float32)) for k in treated_keys)
    sig = sorted(set(inspect.signature(offsamp_donors).parameters) | set(inspect.signature(build_donors).parameters))
    motion_args = [p for p in sig if any(w in p.lower() for w in ('pose', 'amp', 'yaw', 'frames', 'rot', 'motion'))]
    own = None; iv = None; pk = set(pool_keys)
    donor_mode = policy['offsamp_mode'] == 'donor'
    if donor_mode and policy['donor_excl'] == 'cluster':
        own = int(sum(1 for k in treated_keys if donors[k]['donor'] in pk and cluster_of(donors[k]['donor']) == cluster_of(k)))
    if donor_mode and (video_of is not None or rec_of is not None or ident_of is not None):
        cnt = lambda f: (None if f is None else int(sum(1 for k in treated_keys if donors[k]['donor'] in pk and f(donors[k]['donor']) == f(k))))
        iv = dict(same_identity=cnt(ident_of), same_recording_unit=cnt(rec_of), same_video=cnt(video_of), identity_applicable=ident_of is not None,
                  n_treated=len(treated_keys), donors_outside_pool=int(sum(1 for k in treated_keys if donors[k]['donor'] not in pk)))
    ok_iv = True
    if donor_mode and policy['donor_excl'] == 'cluster_iv':
        assert iv is not None and video_of is not None and rec_of is not None, 'cluster_iv provenance needs video_of / rec_of (and ident_of unless single identity)'
        ok_iv = bool(iv['same_video'] == 0 and iv['same_recording_unit'] == 0 and (iv['same_identity'] in (None, 0)) and iv['donors_outside_pool'] == 0)
    ok = bool(gid.get('PASS') and same and not motion_args and (own in (None, 0)) and ok_iv)
    return dict(g_off_id_pass=bool(gid.get('PASS')), donors_reproduced=bool(same), donor_fn_args=sig, motion_args=motion_args, own_cluster_donors=own,
                identity_video_unit=iv, identity_video_unit_ok=bool(ok_iv), donor_excl=policy['donor_excl'], offsamp_mode=policy['offsamp_mode'], PASS=ok)


def apply_offsamp(frames, segs, off_new):
    """copies: off[6:8] <- o'[6:8]; pose[:, 6:8] += delta; segs fine[:, 22:24] += delta (delta = o'[6:8] - o[6:8]); L1 and head OFF untouched; no clipping"""
    o = np.asarray(frames['off'], np.float32); d = (np.asarray(off_new, np.float32)[6:8] - o[6:8]).astype(np.float32)
    f2 = dict(frames); off2 = o.copy(); off2[6:8] = np.asarray(off_new, np.float32)[6:8]; f2['off'] = off2
    pose = np.array(frames['pose'], np.float32, copy=True); pose[:, 6:8] += d; f2['pose'] = pose
    g2 = dict(segs); fine = np.array(segs['fine'], np.float32, copy=True); fine[:, 22:24] += d; g2['fine'] = fine
    return f2, g2, d


def g_off_id_span(f0, g0, f1, g1, dev_sd):
    """G-OFF-ID for one treated span: dev unchanged (<= 1e-5), fine[:, 22:24] == pose[seg end, 6:8] still bitwise, pose - L1 - off unchanged (<= 1e-5)"""
    s = np.asarray(g0['s']); n = len(f0['L1']); ee = np.minimum(s + np.asarray(g0['dur']), n - 1)
    dv0 = (f0['pose'][s] - f0['L1'][s] - f0['off']) / dev_sd; dv1 = (f1['pose'][s] - f1['L1'][s] - f1['off']) / dev_sd
    r0 = f0['pose'][:, 6:8] - f0['L1'][:, 6:8] - f0['off'][6:8]; r1 = f1['pose'][:, 6:8] - f1['L1'][:, 6:8] - f1['off'][6:8]
    end_eq0 = bool(np.array_equal(g0['fine'][:, 22:24], f0['pose'][ee, 6:8])); end_eq1 = bool(np.array_equal(g1['fine'][:, 22:24], f1['pose'][ee, 6:8]))
    return dict(dev_maxabs=float(np.abs(dv1 - dv0).max()), resid_maxabs=float(np.abs(r1 - r0).max()), end_eq_before=end_eq0, end_eq_after=end_eq1,
                ok=bool(np.abs(dv1 - dv0).max() <= 1e-5 and np.abs(r1 - r0).max() <= 1e-5 and (end_eq1 or not end_eq0)))


# ------------------------------------------------------------------ G-OFF-PT helpers
def span_amp(pose, fine):
    """a_yaw / a_pitch = log std of the 3.125 Hz low-passed rot col 1 / col 0 over all frames of the span; a_seg = log mean |fine[:, :3]| (segment displacement)"""
    lp = ST.lowpass(np.asarray(pose[:, :3], np.float64))
    return dict(a_yaw=float(np.log(lp[:, 1].std())), a_pitch=float(np.log(lp[:, 0].std())), a_seg=float(np.log(np.linalg.norm(np.asarray(fine)[:, :3], axis=1).mean())))


def spearman_cluster_ci(x, y, cl, B=2000, seed=GOFFPT_SEED):
    """Spearman rho and the 2.5 / 97.5 percentiles of a cluster bootstrap (clusters resampled with replacement).
    NaN-safe: a constant x (the 'median' OFF-SAMP variant) carries no rank information -> rho := 0, CI [0, 0], constant_x True (the bootstrap is not
    run); otherwise replicates with a constant x or y are skipped (B_used reported)."""
    x = np.asarray(x, float); y = np.asarray(y, float); cl = np.asarray(cl)
    if np.ptp(x) == 0:
        return dict(rho=0.0, ci=[0.0, 0.0], n=int(len(x)), n_clusters=int(len(np.unique(cl))), B_used=0, constant_x=True,
                    note='governed input constant over the population: no rank association is possible; rho defined as 0')
    rho = float(spearmanr(x, y)[0])
    u = np.unique(cl); idx = [np.flatnonzero(cl == c) for c in u]; rng = np.random.default_rng(seed); bs = []
    for _ in range(B):
        pick = rng.integers(len(u), size=len(u)); ii = np.concatenate([idx[k] for k in pick])
        if np.ptp(x[ii]) == 0 or np.ptp(y[ii]) == 0: continue
        bs.append(spearmanr(x[ii], y[ii])[0])
    lo, hi = (np.nanpercentile(bs, [2.5, 97.5]) if bs else (np.nan, np.nan))
    return dict(rho=rho, ci=[float(lo), float(hi)], n=int(len(x)), n_clusters=int(len(u)), B_used=len(bs), constant_x=False)


def rho_pass(r):
    """frozen IMPL 4.3 condition (|rho| <= 0.10 and the 95% CI contains 0); NaN anywhere -> False"""
    vals = [r['rho']] + list(r['ci'])
    return bool(all(np.isfinite(v) for v in vals) and abs(r['rho']) <= 0.10 and r['ci'][0] <= 0 <= r['ci'][1])


def g_off_pt(rows, cluster_key, label, rule='rho', provenance=None):
    """rows: per treated span dict(o_new [8], o_true [8], amp {a_yaw, a_pitch, a_seg}, pfine_mean [2], pfine_minus_L1 [2], dev_mean [2], L1_mean [2], cluster).
    rule 'rho' (frozen IMPL 4.3, default): governed = o'[6], o'[7] vs a_yaw (|rho| <= 0.10 and 95% CI contains 0); everything else descriptive.
    rule 'provenance' (only by a frozen policy addendum): PASS = offpt_provenance(...)['PASS']; the o' rho rows are computed identically but descriptive."""
    assert rule in OFFPT_RULES, rule
    cl = [r[cluster_key] for r in rows]; ay = [r['amp']['a_yaw'] for r in rows]; res = dict(gate='G-OFF-PT', population=label, n_spans=len(rows), rule=rule,
                                                                                           n_clusters=len(set(cl)), governed={}, descriptive={}, provenance=provenance)
    ok = True
    for k in (6, 7):
        r = spearman_cluster_ci([x['o_new'][k] for x in rows], ay, cl); r['pass'] = rho_pass(r)
        (res['governed'] if rule == 'rho' else res['descriptive'])[f'o_new[{k}]~a_yaw'] = r; ok = ok and r['pass']
    if rule == 'provenance':
        assert provenance is not None, 'rule provenance needs the provenance checks'
        ok = bool(provenance['PASS']); res['governed']['provenance'] = provenance
    for nm, f in (('pfine_mean', 'pfine_mean'), ('pfine_minus_L1', 'pfine_minus_L1'), ('dev_mean', 'dev_mean'), ('L1_mean', 'L1_mean')):
        for k in (0, 1):
            res['descriptive'][f'{nm}[{k}]~a_yaw'] = spearman_cluster_ci([x[f][k] for x in rows], ay, cl)
    for k in (6, 7):
        for a in ('a_pitch', 'a_seg'):
            res['descriptive'][f'o_new[{k}]~{a}'] = spearman_cluster_ci([x['o_new'][k] for x in rows], [x['amp'][a] for x in rows], cl)
        res['descriptive'][f'o_new[{k}]~o_true[{k}]'] = spearman_cluster_ci([x['o_new'][k] for x in rows], [x['o_true'][k] for x in rows], cl)
        res['descriptive'][f'UNTREATED o_true[{k}]~a_yaw'] = spearman_cluster_ci([x['o_true'][k] for x in rows], ay, cl)
    res['PASS'] = bool(ok); return res


def offpt_row(f_new, g_new, f_true, dev_sd, cluster):
    s = np.asarray(g_new['s']); fine = np.asarray(g_new['fine'], np.float64); L1b = np.asarray(f_new['L1'][:, 6:8], np.float64)
    n = len(f_new['L1']); ee = np.minimum(s + np.asarray(g_new['dur']), n - 1)
    dev = (f_new['pose'][s, 6:8] - f_new['L1'][s, 6:8] - f_new['off'][6:8]) / np.asarray(dev_sd)[6:8]
    return dict(o_new=np.asarray(f_new['off'], float).tolist(), o_true=np.asarray(f_true['off'], float).tolist(), amp=span_amp(f_true['pose'], g_new['fine']),
                pfine_mean=fine[:, 22:24].mean(0).tolist(), pfine_minus_L1=(fine[:, 22:24] - L1b[ee]).mean(0).tolist(), dev_mean=dev.mean(0).tolist(),
                L1_mean=L1b.mean(0).tolist(), cluster=cluster)


# ------------------------------------------------------------------ generic teacher-forced builder
def build_generic(items, meta, K, M, md5fn, DEV, EMT_on=True, AT_on=True):
    """items: per-span dicts sg (s, dur, bk, blink, brel, fine), pose [n, 8], cls [nseg] (K4 slot), em [nseg, 192], attZ [nseg, 3], att_ok [nseg].
    Returns (T, W, H) (sid = position in items)."""
    import torch
    T = {k: [] for k in ['sid', 't', 'dir', 'bk', 'bl', 'fine', 'pdir', 'pbk', 'pbl', 'pfine', 'pose', 'dur', 'brel', 'browraw', 'apexraw']}
    for j, it in enumerate(items):
        g = it['sg']; n = len(g['s']); fn = (g['fine'] - meta['fmu']) / meta['fsd']; cl = it['cls']
        T['sid'].append(np.full(n, j)); T['t'].append(g['s']); T['dir'].append(cl); T['bk'].append(g['bk']); T['bl'].append(g['blink'])
        T['fine'].append(fn); T['pdir'].append(np.r_[K, cl[:-1]]); T['pbk'].append(np.r_[M.NBK, g['bk'][:-1]])
        T['pbl'].append(np.r_[2, g['blink'][:-1]]); T['pfine'].append(np.r_[np.zeros((1, M.NF)), fn[:-1]]); T['pose'].append(it['pose'][g['s']])
        T['dur'].append(g['dur']); T['brel'].append(g['brel']); T['browraw'].append(g['fine'][:, 22:24]); T['apexraw'].append(g['fine'][:, 24])
    Tn = {k: np.concatenate(v) for k, v in T.items()}
    T = {k: torch.as_tensor(v, device=DEV) for k, v in Tn.items()}
    for k in ['fine', 'pfine', 'pose', 'brel', 'browraw', 'apexraw']: T[k] = T[k].float()
    for k in ['sid', 't', 'dir', 'bk', 'bl', 'pdir', 'pbk', 'pbl', 'dur']: T[k] = T[k].long()
    first = np.r_[0, np.cumsum([len(it['sg']['s']) for it in items])[:-1]]; nseg = [len(it['sg']['s']) for it in items]
    W = np.concatenate([f + np.arange(n - M.CTX + 1) for f, n in zip(first, nseg)])
    H = {k: md5fn(v) for k, v in Tn.items()}
    if EMT_on:
        E = np.concatenate([it['em'] for it in items]); T['em'] = torch.as_tensor(E, device=DEV).float(); H['em'] = md5fn(E)
    if AT_on:
        Z = np.concatenate([it['attZ'] for it in items]); ok = np.concatenate([it['att_ok'] for it in items])
        T['att'] = torch.as_tensor(Z, device=DEV).float(); T['att_ok'] = torch.as_tensor(ok, device=DEV); H['att'] = md5fn(Z); H['att_ok'] = md5fn(ok)
    return T, W, H


def hdtf_item(s, frames=None, segs=None):
    """generic item of an HDTF span (r16 item_of): surrogate K4 / e_m arrays, attribute arrays"""
    g = segs if segs is not None else s['segs']; f = frames if frames is not None else s['frames']
    return dict(sg={k: g[k] for k in ('s', 'dur', 'dir', 'bk', 'blink', 'brel', 'fine')}, pose=f['pose'], cls=np.asarray(s['k4'], np.int64),
                em=np.asarray(s['em'], np.float32), attZ=np.asarray(s['attZ'], np.float64), att_ok=np.asarray(s['att_ok'], bool))


def hdtf_frames(s, f=None):
    """bank frame dict of an HDTF span (frames + off / unit / a)"""
    f = dict(f if f is not None else s['frames']); f.setdefault('off', s['off']); f['unit'] = s['unit']; f['a'] = s['a']; return f


def code_md5s():
    """md5 of every project python module loaded in this process (files under this repository or under the data / work roots that were given)
    plus the entry script -> {path: md5} sorted"""
    out = {}
    pfx = tuple(os.path.realpath(r) + os.sep for r in [str(Path(__file__).resolve().parents[2])] + [_gtpaths.src(t) for t in ('J', 'HDD') if _gtpaths.given(t)])
    for m in list(sys.modules.values()):
        f = getattr(m, '__file__', None)
        if not f: continue
        rp = os.path.realpath(f)
        if rp.startswith(pfx) and rp.endswith('.py') and os.path.exists(rp): out[rp] = fmd5(rp)
    main = os.path.realpath(sys.argv[0]) if sys.argv and sys.argv[0] else None
    if main and main.endswith('.py') and os.path.exists(main): out[main] = fmd5(main)
    return dict(sorted(out.items()))


SIDECAR_FORBIDDEN = re.compile(r'(^t$|^t[01]$|time|secs|elapsed|duration|step|curve|val|best_step|objective|date|wall|clock|started|ended|finished|stamp|'
                               r'when|hour|minute|^dur|mtime|ctime|^ts$|^at$|_at$|epoch|(^|_)iters?($|_)|progress|loss|nll|(^|_)eta($|_))', re.I)
SIDECAR_ALLOWED = {'best_state_md5', 'state_md5'}                                          # state digests (S1 2) -- not a step count / validation value
# ops record H3 (review STAGEH_COMPLETE_code M3): S2 4 lists what a 0644 code sidecar may contain ("only ...") -> top-level ALLOW-list; every nested dict is
# checked recursively against the deny pattern; code_md5s must be {module path: md5}; docs {name: md5}; no string value may look like a date / clock time.
SIDECAR_TOP = {'tag', 'code_md5s', 'argv_script', 'kind', 'mix', 'arm', 'stage', 'seed', 'state_md5', 'best_state_md5', 'ckpt_md5', 'finite', 'sealed', 'docs',
               'stats_md5', 'stats', 'semx', 'semx_null', 'lam_b', 'lam_w', 'lambda_md5', 'mmd_dims_masked_block'}
_HEX32 = re.compile(r'^[0-9a-f]{32}$'); _TIMEISH = re.compile(r'(\d{4}-\d{2}-\d{2}|\d{1,2}:\d{2}(:\d{2})?|\d{8}[T_]\d{4,6})')


def sidecar_problems(obj):
    """-> list of problems of a would-be 0644 code sidecar (empty = allowed).  Top level: allow-list SIDECAR_TOP; nested dicts / lists: every key against
    SIDECAR_FORBIDDEN (state digests excepted); code_md5s: {path: 32-hex md5}; docs: {name: 32-hex md5}; string values: no date / clock pattern."""
    bad = [f'top-level key not allowed: {k}' for k in obj if k not in SIDECAR_TOP]
    cm = obj.get('code_md5s')
    if cm is not None:
        if not isinstance(cm, dict): bad.append('code_md5s is not a dict')
        else: bad += [f'code_md5s value not an md5: {k}' for k, v in cm.items() if not (isinstance(v, str) and _HEX32.match(v))]
    dc = obj.get('docs')
    if dc is not None:
        if not isinstance(dc, dict): bad.append('docs is not a dict')
        else: bad += [f'docs value not an md5: {k}' for k, v in dc.items() if not (isinstance(v, str) and _HEX32.match(v))]

    def walk(x, path):
        if isinstance(x, dict):
            for k, v in x.items():
                if path == ('code_md5s',): continue                                         # module paths (checked above)
                if str(k) not in SIDECAR_ALLOWED and SIDECAR_FORBIDDEN.search(str(k)): bad.append(f'forbidden key {"/".join(path + (str(k),))}')
                walk(v, path + (str(k),))
        elif isinstance(x, (list, tuple)):
            for n, v in enumerate(x): walk(v, path + (str(n),))
        elif isinstance(x, str) and path[:1] != ('code_md5s',) and _TIMEISH.search(x): bad.append(f'time-like string at {"/".join(path)}: {x[:40]}')
    walk({k: v for k, v in obj.items() if k != 'code_md5s'}, ())
    return bad


def write_code_sidecar(runs, tag, extra=None):
    """<runs>/<tag>_code.json, 0644 -- readable while the stage json is sealed: module md5s, state md5, finite only (no validation value, no step count,
    no timestamp or duration: addendum S1 2 'only', fix F-3 of review/STAGEH_FIX_check.md; S2 4).  sidecar_problems() must be empty (allow-list + recursive
    deny check, ops record H3)."""
    obj = dict(tag=tag, code_md5s=code_md5s(), argv_script=os.path.basename(sys.argv[0]) if sys.argv else None)
    if extra: obj.update(extra)
    bad = sidecar_problems(obj)
    assert not bad, f'code sidecar must carry only S2 4 fields (no timing / step / validation): {bad[:6]}'
    p = Path(runs) / f'{tag}_code.json'; tmp = p.with_name(f'.{p.name}.tmp{os.getpid()}')
    with open(tmp, 'w') as f: json.dump(obj, f, indent=1, default=float)
    os.chmod(tmp, 0o644); os.replace(tmp, p); return p


def freeze(path):
    """chmod 444 + md5"""
    m = fmd5(path); os.chmod(path, 0o444)
    return m
