"""r30 data lane: shared paths and step-marker helpers (stdlib only; imported by every r30 script under any interpreter).
Rules: (md5 53d78ca3ea29a8d097ef2bc3a57219fb) + dated addenda (R30_DATA_ADDENDUM_A1.md).  A step is done when
D/state/<video>/<unit>.<step>.json exists (terminal failure: <unit>.<step>.fail.json); markers are written atomically (tmp + fsync + rename)
by the process that did the work.  Per-unit attempt counters live next to them (<unit>.<step>.try.json).

Batch-B hardening (2026-10-18 12:xx, QC_robustness B1-B3 / S1-S8):
  * atomic writers for every output (atomic_out / atomic_json / atomic_pickle), fsync before rename;
  * unit_step(): per-unit attempt accounting for every per-unit step (attempt counter written BEFORE the work, so a unit that kills its
    process is identified on the next start; max 2 attempts, then a terminal fail marker for that unit only, operational code);
  * alerts: stop-and-alert files instead of mass terminal failures.
Test isolation: R30_D / R30_C / R30_SCRIPTS / R30_TAGP may point a COPY of the lane at a sandbox; if any is set,
R30_D, R30_C and R30_TAGP must all be set and differ from the production values (refuses otherwise).

Fix round 2 (2026-10-18 evening; review/FIX_robust.md N2/N4/N6, ops note R30_OPS_2):
  * attempt counters count FAILED attempts only: a finished attempt resets n to 0 (end_try_ok, history kept); unit_step(accept_fail=True)
    lets a step whose own outcome is a fail marker (unit build: QC exclusion) count as finished; the operational fail marker can carry extra
    fields (exclude=['XE']);
  * STEP_OUTPUTS / DOWN + invalidate_unit_steps(): move a step's markers (done / fail / try) and outputs and
    those of every downstream step aside, so every step cascades the same way;
  * batch-level products (identity map, its candidate, b4 shards + index, batch QC / done markers) and identity_basis(): a fingerprint of
    everything the identity map is computed from; the driver rebuilds identity -> b4 -> QC whenever an input changed (freshness cascade)."""
from gtlib import paths as _gtpaths   # root directories and data-file names (gtlib.paths)
import json, os, sys, re, time, hashlib, resource, subprocess, pickle
from contextlib import contextmanager
from pathlib import Path

_D_PROD = Path(_gtpaths.src('RT/r30_hdtf'))
_C_PROD = Path(_gtpaths.src('J/r30_hdtf'))
_OVR = [k for k in ('R30_D', 'R30_C', 'R30_SCRIPTS', 'R30_TAGP') if os.environ.get(k)]
D = Path(os.environ.get('R30_D', str(_D_PROD)))
C = Path(os.environ.get('R30_C', str(_C_PROD)))
J = _C_PROD.parent                       # frozen assets always come from the data root (--data_root)
R91 = J.parent
RT = _D_PROD.parent
SCRIPTS = Path(os.environ.get('R30_SCRIPTS', str(_C_PROD / 'scripts')))
TAGP = os.environ.get('R30_TAGP', 'r30')  # tag prefix of this lane's job names
TEST = bool(_OVR)
PLAN_MD5 = '53d78ca3ea29a8d097ef2bc3a57219fb'
PY = os.environ.get('GT_PYTHON') or sys.executable                                    # python for child processes (GT_PYTHON, default: this interpreter)
QPY = os.environ.get('GT_QWEN_PYTHON', '')                                              # python of the sentence-model environment (GT_QWEN_PYTHON; only the text-feature step)
CACHE = RT / ('r30_cache' if not TEST else 'r30_cache_test')   # torch inductor / triton caches + TMPDIR for model processes (outside D)
DIRS = ('raw', 'v25', 'wav_raw', 'wav', 'of', 'npz', 'scdet', 'asr', 'asr_snapped', 'hub_full', 'events', 'qwen', 'text', 'llm',
        'units', 'b4', 'qc', 'state', 'logs', 'tmp', 'queue', 'meta', '_aside')
for _d in DIRS: _gtpaths.mkdir(D / _d)
OPS_CODES = {'X1': 'download not obtained', 'XP': 'prep failed (operational)', 'XT': 'EMICA tracking failed (operational)',
             'XF': 'feature step failed (operational)', 'XE': 'unit build exception (operational)'}
CUDA_RX = re.compile(r'CUDA|cuda|cuDNN|cudnn|CUBLAS|cublas|NCCL|illegal memory access|device-side assert|out of memory|Xid|ECC error|AcceleratorError')
TMP_RX = re.compile(r'\.tmp\d*(\.|$)')


def video_of(unit):
    return unit.rsplit('_', 1)[0]


def load_videos(batch=None):
    V = json.load(open(D / 'meta/videos.json'))['videos']
    return [v for v in V if batch is None or v['batch'] == batch]


def units_of(batch):
    return [u['unit'] for v in load_videos(batch) for u in v['units']]


# ------------------------------------------------------------------ atomic writes
def _fsync_path(p, directory=False):
    try:
        fd = os.open(str(p), os.O_RDONLY | (os.O_DIRECTORY if directory else 0))
        try: os.fsync(fd)
        finally: os.close(fd)
    except OSError: pass


def tmp_name(path):
    """sibling temp name that keeps the extension (np.save / np.savez / ffmpeg infer the format from it)"""
    path = Path(path); suf = ''.join(path.suffixes[-1:]); stem = path.name[:len(path.name) - len(suf)] if suf else path.name
    return path.with_name(f'{stem}.tmp{os.getpid()}{suf}')


@contextmanager
def atomic_out(path, fsync=True):
    """with atomic_out(final) as tmp: <write tmp>  -> fsync(tmp), rename(tmp, final), fsync(dir).  On error the partial tmp is left in place
    (moved aside by the next reconciliation sweep; never deleted)."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True); tmp = tmp_name(path)
    yield tmp
    if fsync: _fsync_path(tmp)
    os.replace(tmp, path)
    if fsync: _fsync_path(path.parent, directory=True)


def _atomic_json(path, obj, fsync=False):
    with atomic_out(path, fsync=fsync) as tmp:
        with open(tmp, 'w') as f: json.dump(obj, f, indent=1, default=_default)


def atomic_json(path, obj):
    _atomic_json(path, obj, fsync=True)


def atomic_pickle(path, obj):
    with atomic_out(path) as tmp:
        with open(tmp, 'wb') as f: pickle.dump(obj, f, protocol=4)


def atomic_text(path, s):
    with atomic_out(path) as tmp:
        with open(tmp, 'w') as f: f.write(s)


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.integer): return int(o)
        if isinstance(o, np.floating): return float(o)
        if isinstance(o, np.bool_): return bool(o)
        if isinstance(o, np.ndarray): return o.tolist()
    except Exception: pass
    return str(o)


def read_json(p, default=None):
    """tolerant read (missing / partial / unreadable -> default)"""
    try:
        with open(p) as f: return json.load(f)
    except Exception: return default


def move_aside(p, why, root=None):
    """never delete: move a file into D/_aside/<date>/<relative path> (+ .why.json)"""
    p = Path(p)
    if not p.exists(): return None
    try: rel = p.resolve().relative_to(D.resolve())
    except ValueError: rel = Path(p.name)
    dst = (root or (D / '_aside' / time.strftime('%Y%m%d'))) / rel
    if dst.exists(): dst = dst.with_name(dst.name + f'.{time.strftime("%H%M%S")}.{os.getpid()}')
    dst.parent.mkdir(parents=True, exist_ok=True); os.replace(p, dst)
    _atomic_json(str(dst) + '.why.json', dict(src=str(p), why=why, t=time.strftime('%Y-%m-%dT%H:%M:%S'), pid=os.getpid()))
    return dst


# ------------------------------------------------------------------ markers
def mpath(key, step, fail=False, kind=None):
    """key = unit or video name"""
    sfx = '.fail' if fail else ('.' + kind if kind else '')
    return D / 'state' / video_of(key) if '_' in key and key.rsplit('_', 1)[1].isdigit() else D / 'state' / key, f'{key}.{step}{sfx}.json'


def marker(key, step, fail=False, kind=None):
    d, n = mpath(key, step, fail, kind); return d / n


def mark(key, step, data=None, fail=False):
    d = dict(data or {}); d.setdefault('t', time.strftime('%Y-%m-%dT%H:%M:%S')); d.setdefault('pid', os.getpid())
    _atomic_json(marker(key, step, fail), d, fsync=True)


def done(key, step):
    p = marker(key, step)
    if p.exists():
        try: return json.load(open(p))
        except Exception: return None
    return None


def failed(key, step):
    p = marker(key, step, fail=True)
    if p.exists():
        try: return json.load(open(p))
        except Exception: return {'reason': 'unreadable fail marker'}
    return None


def fail_code(key, step, default):
    f = failed(key, step)
    return None if f is None else (f.get('code') or default)


# ------------------------------------------------------------------ per-unit attempt accounting (S1 / B2)
def tries(key, step):
    return (read_json(marker(key, step, kind='try'), {}) or {}).get('n', 0)


def begin_try(key, step, note=''):
    p = marker(key, step, kind='try'); d = read_json(p, {}) or {}
    d['n'] = d.get('n', 0) + 1; d.setdefault('attempts', []).append(dict(t=time.strftime('%Y-%m-%dT%H:%M:%S'), pid=os.getpid(), note=note))
    _atomic_json(p, d, fsync=True); return d['n']


def end_try_ok(key, step, note='finished'):
    """N4: the attempt finished (done marker or recorded outcome written) -> the counter only ever counts unfinished / failed attempts"""
    p = marker(key, step, kind='try'); d = read_json(p, None)
    if not d or d.get('n', 0) == 0: return
    d['n'] = 0
    if d.get('attempts'): d['attempts'][-1]['ok'] = note
    _atomic_json(p, d, fsync=True)


def note_try(key, step, **kw):
    p = marker(key, step, kind='try'); d = read_json(p, {}) or {}
    if d.get('attempts'): d['attempts'][-1].update(kw)
    _atomic_json(p, d, fsync=True)


def undo_try(key, step, why):
    """an attempt that was interrupted from outside (SIGTERM from a planned stop) does not count against the unit"""
    p = marker(key, step, kind='try'); d = read_json(p, {}) or {}
    if d.get('n', 0) > 0:
        d['n'] -= 1
        if d.get('attempts'): d['attempts'][-1]['interrupted'] = why
        _atomic_json(p, d, fsync=True)


class FatalDevice(SystemExit):
    """raised to end the whole process (exit 4) after a CUDA-type error: the device context may be unusable"""
    def __init__(self): super().__init__(4)


_CONSEC = [0]
CONSEC_MAX = 3


def _count_result(r, log):
    """3 consecutive units ending 'failed' in one process (no success between) = systemic, not unit-specific: stop the process (exit 4)
    so that no further unit is marked; the driver counts the run as failed"""
    if r == 'done': _CONSEC[0] = 0
    elif r == 'failed':
        _CONSEC[0] += 1
        if _CONSEC[0] >= CONSEC_MAX:
            if log: log('SYSTEMIC', f'{CONSEC_MAX} consecutive units failed; exiting 4 without touching further units')
            raise SystemExit(4)
    return r


def unit_step(u, step, fn, max_tries=2, gpu=False, code='XF', log=None, accept_fail=False, fail_extra=None):
    return _count_result(_unit_step(u, step, fn, max_tries, gpu, code, log, accept_fail, fail_extra), log)


def is_operational_fail(m):
    """a fail marker that records an operational failure (not a QC / data outcome)"""
    if not m: return False
    if m.get('code') in OPS_CODES: return True
    if 'XE' in (m.get('exclude') or []): return True
    r = str(m.get('reason') or '')
    return ('throttle' in r) or ('exception' in r) or ('attempts' in r) or r.startswith('fail_download')


def _unit_step(u, step, fn, max_tries=2, gpu=False, code='XF', log=None, accept_fail=False, fail_extra=None):
    """Run fn() (which writes the unit's output atomically and then its done marker) with per-unit attempt accounting.
    - done / failed marker present -> 'skip';
    - attempts already started >= max_tries (e.g. the unit killed its process twice) -> terminal fail marker for THIS unit only -> 'failed';
    - Python exception: recorded, retried in-process until max_tries, then terminal fail marker -> 'failed';
    - CUDA-type exception in a GPU step: recorded, then FatalDevice (exit 4, no fail marker; the driver restarts the step);
    - finished (done marker, or with accept_fail a recorded outcome fail marker) -> counter reset to 0 (N4) -> 'done'."""
    if done(u, step) or failed(u, step): return 'skip'
    while True:
        n = tries(u, step)
        if n >= max_tries:
            d = read_json(marker(u, step, kind='try'), {}) or {}
            mark(u, step, dict(fail_extra or {}, code=code, reason=f'{n} attempts started without finishing (exception or process death)',
                               attempts=d.get('attempts', [])[-4:]), fail=True)
            if log: log(u, step, 'FAILED after', n, 'attempts')
            return 'failed'
        begin_try(u, step)
        try:
            fn()
            if done(u, step) is None and not (accept_fail and failed(u, step) is not None):
                raise RuntimeError(f'{step}: function returned without writing its done marker')
            end_try_ok(u, step)
            return 'done'
        except (KeyboardInterrupt, SystemExit): raise
        except BaseException as e:
            msg = repr(e)[:400]; note_try(u, step, error=msg)
            if log: log(u, step, 'EXCEPTION', msg)
            import traceback; traceback.print_exc()
            if gpu and CUDA_RX.search(msg): raise FatalDevice()


# ------------------------------------------------------------------ alerts / scopes
def alert_path(batch, lane):
    return D / 'state' / f'ALERT_{batch}_{lane}.json'


def alert(batch, lane, msg, **kw):
    p = alert_path(batch, lane)
    if not p.exists():
        _atomic_json(p, dict(batch=batch, lane=lane, msg=msg, t=time.strftime('%Y-%m-%dT%H:%M:%S'), pid=os.getpid(), **kw), fsync=True)
        log_line('alerts', 'ALERT', batch, lane, msg)
        log_line('driver', 'ALERT', batch, lane, msg)


def alerts(batch):
    return {p.name[len(f'ALERT_{batch}_'):-5]: read_json(p, {}) for p in sorted((D / 'state').glob(f'ALERT_{batch}_*.json'))}


def alert_clear(batch, lane, why, root=None):
    """move an alert aside (watchdog alerts clear themselves when the lane progresses or ends); never deleted"""
    p = alert_path(batch, lane)
    if p.exists():
        move_aside(p, why, root=root or (D / 'state' / '_alerts_cleared' / time.strftime('%Y%m%d')))
        log_line('alerts', 'CLEARED', batch, lane, why); log_line('driver', 'ALERT CLEARED', batch, lane, why)


# ------------------------------------------------------------------ step outputs, downstream cascade, batch-level products (N2 / N4)
STEPS = ('av25', 'scdet', 'of', 'a3', 'wav', 'emica', 'asr', 'hub', 'snap', 'events', 'qwen', 'text', 'llm', 'build')
_DOWN1 = {'av25': ('scdet', 'of', 'a3', 'wav', 'emica', 'asr', 'hub', 'snap', 'events', 'qwen', 'text', 'llm', 'build'),
          'scdet': ('build',), 'of': ('a3', 'build'), 'a3': ('build',), 'wav': ('asr', 'hub', 'snap', 'events', 'qwen', 'text', 'llm', 'build'),
          'emica': ('build',), 'asr': ('snap', 'qwen', 'text', 'llm', 'build'), 'hub': ('text', 'build'), 'snap': ('text', 'llm', 'build'),
          'events': ('build',), 'qwen': ('text', 'llm', 'build'), 'text': ('llm', 'build'), 'llm': ('build',), 'build': ()}


def _closure(d):
    out = {}
    for k in d:
        seen, todo = [], list(d[k])
        while todo:
            x = todo.pop(0)
            if x not in seen: seen.append(x); todo += list(d[x])
        out[k] = tuple(seen)
    return out


DOWN = _closure(_DOWN1)


def step_outputs(u, st):
    return {'av25': [D / 'v25' / f'{u}.mp4', D / 'wav_raw' / f'{u}.wav'], 'scdet': [D / 'scdet' / f'{u}.json'], 'of': [D / 'of' / f'{u}.csv'],
            'a3': [D / 'qc' / f'{u}.a3raw.npz'], 'wav': [D / 'wav' / f'{u}.wav'], 'emica': [D / 'npz' / f'{u}.npz'], 'asr': [D / 'asr' / f'{u}.json'],
            'hub': [D / 'hub_full' / f'{u}.npy'], 'snap': [D / 'asr_snapped' / f'{u}.json'], 'events': [D / 'events' / f'{u}.npz'],
            'qwen': [D / 'qwen' / f'{u}.npz'], 'text': [D / 'text' / f'{u}.npz', D / 'text' / f'{u}.sent.json'], 'llm': [D / 'llm' / f'{u}.npz'],
            'build': [D / 'units' / f'{u}.pkl', D / 'qc' / f'{u}.json']}[st]


def invalidate_unit_steps(u, st, why, root, include_self=True, dry=False):
    """move markers (done / fail / try) and outputs of step st (if include_self) and of every downstream step of unit u aside -> list of paths"""
    moved = []
    for s2 in ((st,) if include_self else ()) + DOWN[st]:
        for p in step_outputs(u, s2) + [marker(u, s2), marker(u, s2, fail=True), marker(u, s2, kind='try')]:
            if p.exists():
                moved.append(str(p))
                if not dry: move_aside(p, f'{why} [{s2}]', root=root)
    return moved


def b4_tag(batch):
    """addendum A2 sec. 6: after batch B the governed b4 product is the A+B merge built with identity_B.json (tag AB)"""
    return 'AB' if batch == 'B' else batch


def batch_outputs(batch):
    tag = b4_tag(batch)
    return [D / 'meta' / f'identity_{batch}.json', D / 'meta' / f'identity_{batch}.candidate.json', D / 'b4' / f'index_{tag}.json', D / 'b4' / tag,
            marker(f'_batch_{batch}', 'qc'), marker(f'_batch_{batch}', 'done')]


def invalidate_batch(batch, why, root=None, dry=False, start=0):
    """move batch-level products aside (identity -> b4 -> QC / done cascade); start = index into batch_outputs() (0 identity, 2 b4, 4 qc)"""
    if batch == 'A' and not TEST: raise SystemExit('r30_common: batch-A products are frozen (QC_A / b4/A / index_A); refusing to move them')
    moved = []
    for p in batch_outputs(batch)[start:]:
        if p.exists():
            moved.append(str(p))
            if not dry: move_aside(p, why, root=root)
    if moved and not dry: log_line('driver', 'batch products moved aside', batch, why, moved)
    return moved


def identity_basis(batch):
    """fingerprint of the identity map's inputs: build markers (existence, mtime, size) of every unit in scope, the batch-A inclusion files,
    identity_confirm.json and the identity code.  The driver compares it with the 'basis' recorded in identity_<B>.json."""
    order = ('A', 'B'); scope = order[:order.index(batch) + 1] if batch in order else (batch,)
    h = hashlib.md5()
    for name in ('a2_batchA_inclusion.json', 'a1_batchA_inclusion.json', 'identity_confirm.json'):
        p = D / 'meta' / name; h.update(f'{name}={fmd5(p) if p.exists() else "none"};'.encode())
    p = SCRIPTS / 'r30_identity.py'; h.update(f'code={fmd5(p) if p.exists() else "none"};'.encode())
    for v in load_videos():
        if v['batch'] not in scope: continue
        for uu in v['units']:
            for fl in (False, True):
                m = marker(uu['unit'], 'build', fail=fl)
                try: s = m.stat(); h.update(f'{m.name}:{s.st_mtime_ns}:{s.st_size};'.encode())
                except OSError: pass
    return h.hexdigest()


DATA_STEP_TAGS = ('dl', 'prep', 'emica', 'chain', 'featgpu', 'featcpu', 'qwen', 'text', 'llm', 'build', 'ident', 'b4g', 'qc', 'reconcile')


def proc_start(pid):
    try: return open(f'/proc/{pid}/stat').read().rsplit(')', 1)[1].split()[19]
    except Exception: return None


def maxrss_mb():
    s = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss; c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return round(s / 1024, 1), round(c / 1024, 1)


def fmd5(p):
    return hashlib.md5(open(p, 'rb').read()).hexdigest()


def log_line(name, *a):
    s = time.strftime('%Y-%m-%dT%H:%M:%S') + ' ' + ' '.join(str(x) for x in a)
    with open(D / 'logs' / f'{name}.log', 'a') as f: f.write(s + '\n')
    print(s, flush=True)


def timing(unit, step, secs, extra=''):
    with open(D / 'logs/timing.tsv', 'a') as f: f.write(f'{time.strftime("%Y-%m-%dT%H:%M:%S")}\t{unit}\t{step}\t{secs:.2f}\t{extra}\n')






