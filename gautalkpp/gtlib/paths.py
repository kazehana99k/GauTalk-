"""Root directories and data-file names used by gtlib and the entry programs (one place; there are no built-in locations).

Roots (command-line option -> tag):
  --data_root     J    the experiment tree (inputs, cached tables, frozen-library data files)
  --runtime_root  RT   the run-product tree (checkpoints, generated streams, libraries)
  --work_root     HDD  the work tree holding the scratch caches, third-party assets and the python environments
  --r91_root      R91  older experiment tree read by some metrics (parent of the data root in the lab layout)
  --r90_root      R90  older experiment tree read by some metrics
  --tg_root       TG   the TalkingGaussian checkout (metrics and scene files)
  --hdtf_run_root / --hdtf_out_root   run and output roots of the HDTF Stage-H code (gtlib/hdtf/r30h_lib; also the environment
                  variables R30H_DH / R30H_CH).  No default: they must be given before anything is written there.
Data-file names:
  --file_names k=name[,k=name...] | --file_names names.json   names of the intermediate files the pipeline writes and reads
                  (keys and neutral defaults in FILE_NAMES below).  Give it when a data tree was produced with other names.
Every entry program accepts these options (also as --data_root=X).  They are read here, when gtlib.paths is first imported,
and removed from sys.argv, so they can be given before or after the program's own options and the program's own parser
never sees them (they are listed at the end of every program's -h).  configure(...) sets roots from code.  A root that was
not given stops the program as soon as a module needs it (the message names the option); when -h / --help is given as an
option of its own (see HELP_ONLY) it resolves to a path under /MISSING_ROOT/ instead, so every program shows its help without roots.
Giving one of these options twice, an empty value, or a --file_names json that does not exist stops the program.  configure() must run before the
other gtlib modules are imported (they compute their paths at import).

src(rel): '<tag>/a/b' -> '<root>/a/b' (string, like the literal it replaces).  Library modules use it for every location that
used to be written out in full, and for the original location of files that used to be found next to the code.
fname(key): the file name for a data-file key (ref_name: the reference speaker's data name, see FILE_NAMES)."""
import os
import sys
import json
import argparse
from pathlib import Path

OPTIONS = {'--data_root': 'J', '--runtime_root': 'RT', '--work_root': 'HDD', '--r91_root': 'R91', '--r90_root': 'R90', '--tg_root': 'TG',
           '--hdtf_run_root': 'R30H_DH', '--hdtf_out_root': 'R30H_CH', '--file_names': 'NAMES'}
# data-file key -> neutral default name (prefix keys end before the seed number)
FILE_NAMES = dict(
    speech_frames='speech_frames.npy',            # per-frame speech-branch embeddings (feature directory)
    motion_emb='motion_emb.npy',                  # per-segment motion-branch embeddings (feature directory)
    motion_target='motion_target.npy',            # motion targets; its row mask is <stem>_rows.npy next to it
    motion_target_rows='motion_target_rows.npy',
    k4_classes='k4_classes.npy',                  # coarse motion classes (K4)
    k4_centroids='k4_centroids.npz',              # K4 centroids
    legal_mask='k4_legal.npy',                    # legal class-transition mask
    attr_stats='attr_norm.json',                  # MU / SD of the attribute table (attribute directory, out/)
    sem_frames='semantic_frames.npy',             # per-frame semantic features of the reference speaker
    sem_cols='semantic_columns.json',             # column table of sem_frames
    ab_index='shard_index.json',                  # index of the HDTF A/B shards (parent of the shard directory)
    h2set='train_units.json',                     # HDTF training-unit table
    ld_feat_stats='realiser_feat_stats.npz',      # feature mean / sd of the realiser
    ld_prefix='realiser_s',                       # realiser checkpoints <prefix><seed>.npz
    token_lib_prefix='token_lib_s',               # token libraries <prefix><seed>.npz
    ob_ref='context_ref158.npz',                  # 158-column context standardisation reference (legacy path)
    text_pca='text_pca.npz',                      # PCA of the sentence-model text features (legacy path)
    cal4='calib_e3.json',                         # E3 calibration
    ctx_table='context158.npy',                   # 158-column context table (legacy path)
    text_part_d='text_part_d.npy',                # sentence-model part of the text features (legacy path)
    ref_hyst='h_ref.npy',                         # per-axis turning-point hysteresis of the reference speaker (<data_root>/ob_base_r1/build/)
    ref_name='ref',                               # name under which the reference speaker's data are stored: run directory <runtime_root>/r80_noqwen/s8/<ref_name>/,
                                                  # and the unit / label names some library modules match (capitalised for labels)
)
_ROOTS = {}
_NAMES = {}


def _take(argv):
    """remove the root options from argv (in place) and return {tag: value}"""
    got, keep, i = {}, [], 0
    while i < len(argv):
        a = argv[i]; k, eq, v = a.partition('=')
        if k in OPTIONS and eq:
            if not v: raise SystemExit(f'{k}: empty value')
            if OPTIONS[k] in got: raise SystemExit(f'{k} given twice')
            got[OPTIONS[k]] = v; i += 1; continue
        if a in OPTIONS and i + 1 < len(argv):
            if not argv[i + 1] or argv[i + 1].startswith('--'): raise SystemExit(f'{a}: missing or empty value')
            if OPTIONS[a] in got: raise SystemExit(f'{a} given twice')
            got[OPTIONS[a]] = argv[i + 1]; i += 2; continue
        keep.append(a); i += 1
    argv[:] = keep
    return got


def set_names(spec):
    """'k=name,k=name' or a json file {k: name}"""
    if isinstance(spec, dict): d = dict(spec)
    elif spec.endswith('.json'):
        if not os.path.isfile(spec): raise SystemExit(f'--file_names: {spec} does not exist')
        d = json.load(open(spec))
    else:
        bad = [x for x in spec.split(',') if x and '=' not in x]
        if bad: raise SystemExit(f'--file_names: expected k=name[,k=name...] or a .json file, got {bad}')
        d = dict(x.split('=', 1) for x in spec.split(',') if x)
    bad = sorted(set(d) - set(FILE_NAMES))
    if bad: raise SystemExit(f'--file_names: unknown key(s) {bad}; known: {sorted(FILE_NAMES)}')
    _NAMES.update(d)


def fname(key):
    return _NAMES.get(key, FILE_NAMES[key])


if len(sys.argv) > 1:
    _rest = sys.argv[1:]; _got = _take(_rest); sys.argv[1:] = _rest
    if 'NAMES' in _got: set_names(_got.pop('NAMES'))
    _ROOTS.update({t: v.rstrip('/') or '/' for t, v in _got.items()})


def configure(data_root=None, runtime_root=None, work_root=None, r91_root=None, r90_root=None, tg_root=None):
    """Set roots from code (None = keep the current value)."""
    for t, v in (('J', data_root), ('RT', runtime_root), ('HDD', work_root), ('R91', r91_root), ('R90', r90_root), ('TG', tg_root)):
        if v: _ROOTS[t] = str(v).rstrip('/') or '/'


def _help_requested(argv):
    """-h / --help given as an option of its own: before any '--', and either the first argument or following a token that is not an
    option waiting for its value (a value, a sub-command, or --opt=value).  A '-h' that is the value of an option does not count."""
    for i, a in enumerate(argv):
        if a == '--': return False
        if a in ('-h', '--help') and (i == 0 or not argv[i - 1].startswith('-') or '=' in argv[i - 1]): return True
    return False


# Only a help request runs without roots; otherwise a root that is used but was not given stops the program at once, so nothing can
# silently skip a missing file or list an empty directory.
HELP_ONLY = _help_requested(sys.argv[1:])


def _get(tag):
    if tag in _ROOTS: return _ROOTS[tag]
    opt = [o for o, t in OPTIONS.items() if t == tag][0]
    if not HELP_ONLY: raise SystemExit(f'gtlib.paths: {opt} was not given but is needed (see -h)')
    return '/MISSING_ROOT/' + opt.lstrip('-')


def used():
    """roots and file names given on the command line (written into run records)"""
    return dict(roots={o: _ROOTS[t] for o, t in OPTIONS.items() if t in _ROOTS}, file_names=dict(_NAMES))


def given(tag):
    return tag in _ROOTS


_SPLIT = []


def split_file():
    """The person split file (persons, groups, ft_tr / ft_va / test pieces of the multi-person set).  Default
    <data_root>/r40_multiid/out/SPLIT_R40.json.  Entry programs with their own split-file option (read_s11 / synthesize_motion --split_file,
    prepare_attr --split_json, r80_r40 --split) call set_split_file(), so the library functions read the same file."""
    return Path(_SPLIT[0]) if _SPLIT else root('J') / 'r40_multiid/out/SPLIT_R40.json'


def set_split_file(p):
    _SPLIT[:] = [str(p)] if p else []


def root(tag):
    return Path(_get(tag))


def src(rel):
    """'J/a/b.py' -> <data_root>/a/b.py; 'J' -> <data_root> (string, like __file__)"""
    tag, sep, rest = rel.partition('/')
    return _get(tag) + sep + rest


def unset(what):
    """A default data path the frozen library used to hard-code.  Callers must set the module attribute (gauhead/redirect.py does,
    from the entry's --参数); until then the value is a path that does not exist and names the attribute."""
    return Path('/MISSING_PATH') / what



def mkdir(p):
    """mkdir -p, except under a root that was not given (so importing a module for -h creates nothing)"""
    if not str(p).startswith(('/MISSING_ROOT', '/MISSING_PATH')): Path(p).mkdir(parents=True, exist_ok=True)

ROOT_HELP = ('common options (read by gtlib.paths before this program parses its own):\n'
             '  --data_root DIR      experiment tree (inputs, cached tables)\n'
             '  --runtime_root DIR   run-product tree (checkpoints, generated streams)\n'
             '  --work_root DIR      work tree (scratch caches, third-party assets)\n'
             '  --r91_root DIR / --r90_root DIR / --tg_root DIR   older trees and the TalkingGaussian checkout (some metrics)\n'
             '  --hdtf_run_root DIR / --hdtf_out_root DIR          HDTF stage roots\n'
             '  --file_names k=name[,...] | names.json             data-file names (keys: ' + ', '.join(FILE_NAMES) + ')\n'
             'GPU: CUDA_VISIBLE_DEVICES or the program\'s --gpu (default 0); CPU only: CUDA_VISIBLE_DEVICES=-1 RT_CPU=1.\n')
_orig_format_help = argparse.ArgumentParser.format_help


def _format_help(self):
    return _orig_format_help(self).rstrip('\n') + '\n\n' + ROOT_HELP


argparse.ArgumentParser.format_help = _format_help
