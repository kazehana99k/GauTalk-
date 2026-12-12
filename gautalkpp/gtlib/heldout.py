"""Held-out rows of the reference speaker's per-segment tables.

The reference-speaker cache is split by span into splits 0-9; splits 8 and 9 are the held-out test material and are never used for fitting,
selection or generation.  Per-segment tables (one row per cached segment) are therefore read with the rows of held-out spans
replaced by a fill value -- float NaN, bool False, anything else 0 -- so that no code path can use them by accident.
The split label of every span comes from the span index of the cache (spans.json: split, sstart, nseg); no data column is read.

Only registered files are filled (register(path) returns the path): the per-segment tables whose held-out rows hold placeholders --
the class table, e_m_target and its row mask, em_seg, the attribute table.  Any other file is loaded as it is.

  register(*paths)              mark files as held-out-filled tables (by real path); returns the first path
  ok_segments()                 bool [n_segments]: True for segments of spans with split <= 7
  fill_heldout(a)               a copy of a per-segment array with the held-out rows filled
  load_per_span(path)           np.load of a per-span table (one row per span) with the held-out spans filled
  load_per_segment(path)        np.load + fill_heldout (for tables whose held-out rows hold only placeholders)
  load_npz_per_segment(path)    {member: array}; members with one row per segment are copied row block by row block from the
                                stored npz, held-out rows are never read and are filled"""
import os
import json
import zipfile
import numpy as np
from gtlib import paths

N_SEGMENTS = 61353
_IDX = {}
_TABLES = set()


def register(*paths):
    _TABLES.update(os.path.realpath(str(p)) for p in paths)
    return paths[0] if paths else None


def registered(path):
    return os.path.realpath(str(path)) in _TABLES


def _index():
    if not _IDX:
        sp = json.load(open(paths.src('J/ob_base_r1/cache/spans.json')))
        split = np.asarray(sp['split'], np.int64); start = np.asarray(sp['sstart'], np.int64); nseg = np.asarray(sp['nseg'], np.int64)
        assert int(nseg.sum()) == N_SEGMENTS
        _IDX.update(keep=split <= 7, start=start, nseg=nseg)
    return _IDX


def fill_value(dtype):
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.floating): return np.nan
    if dtype == np.bool_: return False
    return 0


def ok_segments():
    ix = _index(); return np.repeat(ix['keep'], ix['nseg'])


def _copy_kept(src, shape, dtype):
    ix = _index(); out = np.full(shape, fill_value(dtype), dtype=dtype)
    for a, n, keep in zip(ix['start'], ix['nseg'], ix['keep']):
        if keep and n: out[a:a + n] = src[a:a + n]
    return out


def fill_heldout(a):
    a = np.asarray(a); assert a.shape[0] == N_SEGMENTS, a.shape
    return _copy_kept(a, a.shape, a.dtype)


def load_per_span(path):
    """per-span table (one row per span): rows of held-out spans are filled"""
    a = np.load(path); keep = _index()['keep']; assert a.shape[0] == len(keep), (str(path), a.shape)
    out = np.full(a.shape, fill_value(a.dtype), dtype=a.dtype); out[keep] = a[keep]
    return out


def load_per_segment(path):
    if not registered(path): return np.load(path)
    a = np.load(path, mmap_mode='r'); assert a.shape[0] == N_SEGMENTS, (str(path), a.shape)
    return _copy_kept(a, a.shape, a.dtype)


class _NpzDict(dict):
    """dict with the small part of the NpzFile interface the library uses (.files, context manager)"""
    def __init__(self, d): super().__init__(d); self.files = list(d)
    def close(self): pass
    def __enter__(self): return self
    def __exit__(self, *a): return False


def load_npz_per_segment(path):
    """members of an uncompressed npz; per-segment members get held-out rows filled without reading them"""
    if not registered(path): return np.load(path)
    out = {}
    with zipfile.ZipFile(path) as zf, open(path, 'rb') as fh:
        for info in zf.infolist():
            assert info.compress_type == zipfile.ZIP_STORED, (str(path), info.filename)
            fh.seek(info.header_offset); head = fh.read(30); assert head[:4] == b'PK\x03\x04'
            fh.seek(info.header_offset + 30 + int.from_bytes(head[26:28], 'little') + int.from_bytes(head[28:30], 'little'))
            version = np.lib.format.read_magic(fh)
            shape, fortran, dtype = np.lib.format._read_array_header(fh, version)
            key = info.filename[:-4] if info.filename.endswith('.npy') else info.filename
            mm = np.memmap(path, dtype=dtype, mode='r', offset=fh.tell(), shape=shape, order='F' if fortran else 'C')
            out[key] = _copy_kept(mm, shape, dtype) if shape and shape[0] == N_SEGMENTS else np.array(mm)
    return _NpzDict(out)
