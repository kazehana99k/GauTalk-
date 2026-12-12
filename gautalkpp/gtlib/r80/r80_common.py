#!/usr/bin/env python3
"""Shared helpers of the r80 data-preparation steps 1-7.

Locations: J = --data_root; lane directory C80 = J/r80_noqwen (gate records in C80/gates); run products D80 = <runtime_root>/r80_noqwen.
Reference-speaker index: built from ob_base_r1/cache/spans.json.  Data columns are read for spans of splits 0-7 only (memory-mapped slices); the
arrays keep the full length (61,353 segments, 1,253,655 frames) so that global row numbers -- and the training permutations derived from
them -- equal the original lane's, with dummy values in the rows of split 8.
Rewritten from the lane's r80_common.py (same results); the open-file record and the code md5 table of the original are not part of it."""
import os
import json
import time
import hashlib
from pathlib import Path

import numpy as np

from gtlib import paths as _gtpaths

J = _gtpaths.root('J')
C80 = J / 'r80_noqwen'
G80 = C80 / 'gates'
D80 = _gtpaths.root('RT') / 'r80_noqwen'
CA = J / 'ob_base_r1' / 'cache'
TAB_OLD = J / 'sg' / 'sgk2' / 'resid' / 'tables'
VQR_OLD = J / 'sg' / 'sgk2' / 'vq' / 'runs'
NSEG_ALL = 61353
NF_ALL = 1253655
SPLITS_0_7 = (0, 1, 2, 3, 4, 5, 6, 7)
_START = time.time()


def fmd5(path):
    with open(path, 'rb') as fh:
        return hashlib.md5(fh.read()).hexdigest()


def amd5(arr):
    return hashlib.md5(np.ascontiguousarray(arr).tobytes()).hexdigest()


def log(*parts):
    stamp = time.strftime('%H:%M:%S')
    print(stamp, '%6.0fs' % (time.time() - _START), *parts, flush=True)


def _jsonable(o):
    if hasattr(o, 'tolist'):
        return o.tolist()
    return float(o) if np.isscalar(o) else str(o)


def dump(obj, path):
    """write json atomically (tmp file + rename)"""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'w') as fh:
        json.dump(obj, fh, indent=1, ensure_ascii=False, default=_jsonable)
    os.replace(tmp, path)


def gpu_peak():
    """peak CUDA memory of this process (MiB) and the device name; None without a visible GPU"""
    try:
        import torch
        if not torch.cuda.is_available():
            return None
        mib = 2 ** 20
        alloc = round(torch.cuda.max_memory_allocated() / mib, 1)
        resv = round(torch.cuda.max_memory_reserved() / mib, 1)
        return dict(max_allocated_mib=alloc, max_reserved_mib=resv, device=torch.cuda.get_device_name(0))
    except Exception as e:
        return dict(err=str(e))


def add_input_args(ap, resid=True):
    """command-line options for the reference-speaker inputs that every r80 preparation script reads (defaults = the locations above)"""
    ap.add_argument('--ref_cache', default=str(CA),
                    help='reference-speaker segment cache (spans.json, meta.pkl, s_*.npy, f_*.npy); external input, not produced by this repository '
                         '(default <data_root>/ob_base_r1/cache)')
    if resid:
        ap.add_argument('--resid_tables', default=str(TAB_OLD),
                        help='reference-speaker residual-path tables rf.npy / rf_sd.npz; external input, not produced by this repository '
                             '(default <data_root>/sg/sgk2/resid/tables)')


def set_inputs(args):
    """apply the options of add_input_args (before ref_index() is first called)"""
    global CA, TAB_OLD
    CA = Path(args.ref_cache)
    if getattr(args, 'resid_tables', None):
        TAB_OLD = Path(args.resid_tables)
    _INDEX.clear()


_INDEX = {}


def ref_index():
    """span-level lists plus full-length segment / frame index arrays; data columns filled for spans of split <= 7 only"""
    if 'ix' in _INDEX:
        return _INDEX['ix']
    with open(CA / 'spans.json') as fh:
        spans = json.load(fh)
    i64 = lambda key: np.asarray(spans[key], np.int64)
    unit = list(spans['unit'])
    a, n, nseg, split = i64('a'), i64('n'), i64('nseg'), i64('split')
    fst, sst = i64('fstart'), i64('sstart')
    assert not (split == 9).any()
    assert int(nseg.sum()) == NSEG_ALL and int(n.sum()) == NF_ALL
    assert fst[0] == 0 and (fst[1:] == fst[:-1] + n[:-1]).all()
    assert sst[0] == 0 and (sst[1:] == sst[:-1] + nseg[:-1]).all()
    ok = np.flatnonzero(split <= 7)
    col = {k: np.load(CA / f'{k}.npy', mmap_mode='r') for k in ('s_s', 's_dur', 's_bk')}
    t = np.zeros(NSEG_ALL, np.int64)
    dur = np.ones(NSEG_ALL, np.int64)
    bk = np.full(NSEG_ALL, -1, np.int64)
    for j in ok:
        lo, hi = sst[j], sst[j] + nseg[j]
        t[lo:hi] = np.asarray(col['s_s'][lo:hi])
        dur[lo:hi] = np.asarray(col['s_dur'][lo:hi])
        bk[lo:hi] = np.asarray(col['s_bk'][lo:hi])
    span = np.repeat(np.arange(len(unit)), nseg)
    seg_split = split[span]
    vid = np.asarray([int(unit[k].split('_')[1]) for k in span])
    assert ((vid % 10) == seg_split).all()
    ix = dict(unit=unit, a=a, n=n, nseg=nseg, split=split, fstart=fst, sstart=sst, span=span, seg_split=seg_split, vid=vid,
              t=t, dur=dur, bk=bk, fs=fst[span], sn=n[span], utime=a[span] + t, frame_split=np.repeat(split, n), ok_spans=ok,
              rows07=np.flatnonzero(seg_split <= 7), fit=np.flatnonzero(seg_split <= 6), sel=np.flatnonzero(seg_split == 7))
    _INDEX['ix'] = ix
    return ix


def frame_ranges(ix, splits=SPLITS_0_7):
    """[start, end) frame ranges of the spans whose split is in `splits`"""
    out = []
    for j in range(len(ix['unit'])):
        if int(ix['split'][j]) in splits:
            s0 = int(ix['fstart'][j])
            out.append((s0, s0 + int(ix['n'][j])))
    return out


def load_rows_mmap(path, ix, dtype=None, splits=SPLITS_0_7):
    """full-length copy of an [NF_ALL, ...] .npy in which only the frames of `splits` are read; all other rows stay zero"""
    src = np.load(path, mmap_mode='r')
    assert src.shape[0] == NF_ALL, (path, src.shape)
    out = np.zeros(src.shape, dtype or src.dtype)
    for lo, hi in frame_ranges(ix, splits):
        out[lo:hi] = src[lo:hi]
    return out


def ref_scalars(index):
    """sd_p / sd_v from rf_sd.npz and mean / std of log segment duration over split 0-6"""
    z = np.load(TAB_OLD / 'rf_sd.npz')
    logdur = np.log(index['dur'][index['fit']])
    return dict(sd_p=np.asarray(z['sd_p'], np.float32), sd_v=np.asarray(z['sd_v'], np.float32),
                ld_mu=float(logdur.mean()), ld_sd=float(logdur.std()))
