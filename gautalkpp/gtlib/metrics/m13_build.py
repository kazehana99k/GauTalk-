#!/usr/bin/env python3
"""M13 dataset: every take -> block sequence (VQ type code, duration bucket, start pose) + audio index.

Tokeniser = M3's stage-1 (M2 `deltaseg_main.pt`: SegVQ V=32 on CHANGE segments + duration
edges), unchanged.  Segmentation = E1's frozen velocity-peak tiling (segtok.segments).

Takes
  * 33 M1 canon units (the TalkingGaussian unit of the reference speaker dropped: it may duplicate one of its long-video units);
    30 HDTF truncated to the 2500 frames M3's HuBERT table covers; Cathy/Jeff (TG) full length.
  * reference-speaker ob_NNN units: raw EMICA npz -> contiguous valid spans (split at >=3 failed frames or a
    camera cut: >8 deg rotation or >0.25 interocular in-plane translation jump between frames; 1-2 frame
    holes held as in M1; spans < 250 frames dropped) -> each span canonicalised exactly like M1
    (Karcher-mean rest pose, R_rel, so3_log, (t - mean t)/interocular).
Per take: amplitude scalars and the event threshold on the WHOLE take (every take is used
entirely for one split).  Output: .scratch_r91/m13/takes.pkl
"""
from gtlib import paths as _gtpaths
import sys, json, pickle, re
from pathlib import Path
import numpy as np
import torch

pass
from gtlib.metrics import m3_common as C                                                   # noqa: E402
M = C.M
pass
from gtlib.metrics import m1_normalize as N                                                # noqa: E402
E = N.E

W = Path(_gtpaths.src('HDD/.scratch_r91/m13'))
HUB = W / 'hub'
DEV = 'cuda'
REF = _gtpaths.fname('ref_name')                                           # unit name of the reference speaker; label = REF.capitalize()


def identity(unit):
    if unit.startswith('ob_') or unit == REF:
        return REF.capitalize()
    return re.sub(r'^hdtf_', '', unit)


def spans_from_raw(npz):
    R, t, ex, ok, d = N.load_and_fill(npz)
    hs = json.loads(str(d['head_scale']))['interocular']
    n = len(R)
    brk = np.zeros(n, bool)                          # brk[i]: frame i cannot follow frame i-1
    bad = np.zeros(n, bool)                          # failed runs >= 3 (or leading) removed
    i = 0
    while i < n:
        if not ok[i]:
            j = i
            while j < n and not ok[j]:
                j += 1
            if j - i >= 3 or i == 0:
                bad[i:j] = True
            i = j
        else:
            i += 1
    rel = np.einsum('nji,njk->nik', R[:-1], R[1:])
    ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
    dxy = np.linalg.norm(t[1:, :2] - t[:-1, :2], axis=1) / hs     # in-plane only: depth is noisy
    brk[1:] = (ang > 8.0) | (dxy > 0.25)
    out, s = [], None
    for i in range(n + 1):
        good = i < n and not bad[i]
        if good and s is not None and brk[i]:
            out.append((s, i)); s = i; continue
        if good and s is None:
            s = i
        elif not good and s is not None:
            out.append((s, i)); s = None
    out = [(a, b) for a, b in out if b - a >= 250]
    return R, t, hs, ok, out


def canon_span(R, t, hs):
    R_rest, _ = E.karcher_mean(R)
    R_rel = E.rest_relative(R, R_rest)
    rotvec = np.stack([E.r294a.so3_log(m) for m in R_rel])
    return np.rad2deg(rotvec), (t - t.mean(0)) / hs


def tokenise(rot, tr, vq, edges):
    T = len(rot)
    p = {'rot': rot, 'tr': tr, 'T': T, 'f': T, 'c': T}
    s = M.scalars(p)
    thr = M.event_rows(rot)['thr']
    segs, _ = C.segments(p, thr)
    D = np.stack([C.seg_delta(rot, tr, a, b, s['s_a'], s['s_t'], C.NPT) for a, b in segs])
    with torch.no_grad():
        code = vq.encode(torch.from_numpy(D).to(DEV)).cpu().numpy()
    dur = np.array([b - a for a, b in segs])
    return {'code': code.astype(np.int64), 'bk': np.array([C.dur_bucket(x, edges) for x in dur], np.int64),
            'start': np.array([a for a, _ in segs], np.int64), 'dur': dur,
            'start_pose': np.stack([np.concatenate([rot[a] / s['s_a'], tr[a] / s['s_t']])
                                    for a, _ in segs]).astype(np.float32),
            's': s, 'T': T}


def main():
    vq, _, V, NB, edges = C.load_ckpt(DEV)
    takes = []
    for f in sorted((N.OUT / 'canon').glob('*.npz')):
        u = f.stem
        if u == REF:
            continue
        hp = HUB / f'{u}.npy'
        Th = len(np.load(hp, mmap_mode='r'))
        p = M.load_person(u)
        T = min(Th, p['T'])
        tk = tokenise(p['rot'][:T], p['tr'][:T], vq, edges)
        tk.update(unit=u, ident=identity(u), off=0, Tunit=Th)
        takes.append(tk)
        print(f'{u:30s} T={T:6d} blocks={len(tk["code"])}', flush=True)
    nsp = 0
    for f in sorted((W / 'npz').glob('ob_*.npz')):
        u = f.stem
        Th = len(np.load(HUB / f'{u}.npy', mmap_mode='r'))
        R, t, hs, ok, sp = spans_from_raw(f)
        for a, b in sp:
            b = min(b, Th)
            if b - a < 250:
                continue
            rot, tr = canon_span(R[a:b], t[a:b], hs)
            tk = tokenise(rot, tr, vq, edges)
            tk.update(unit=u, ident=REF.capitalize(), off=a, Tunit=Th)
            takes.append(tk); nsp += 1
    print('reference-speaker spans', nsp)
    meta = {'V': V, 'NB': NB, 'edges': np.asarray(edges).tolist(),
            'tokeniser': 'M2_PRIOR/ckpt/deltaseg_main.pt'}
    with open(W / 'takes.pkl', 'wb') as fh:
        pickle.dump({'meta': meta, 'takes': takes}, fh)
    nb = sum(len(t['code']) for t in takes)
    print(f'saved {len(takes)} takes, {nb} blocks')


if __name__ == '__main__':
    main()
