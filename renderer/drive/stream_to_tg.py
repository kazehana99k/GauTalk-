#!/usr/bin/env python3
"""Render a GauTalk++ parameter stream with a trained TalkingGaussian avatar -> mp4.

Inputs
  --motion   GauTalk++ head-motion stream <D80>/s11/gen/<A|B>/<P>/NEW_G30.npz (D80 = output root of gautalkpp, see its README):
             rot [paths, frames, 3], tr [paths, frames, 3], off (span boundaries, spans + 1), T (frames per span)
  --expr     GauTalk++ expression stream for the renderer <D80>/s11/expr/<A|B>/<P>/EXPR_NEW_G30_au.npy: [paths, frames, 6] = AU01,
             AU04, AU05, AU06, AU07, AU45 (OpenFace intensity units); optional, without it the six inputs stay at the avatar's
             training medians
  --wav      the speech of the stream (any audio / video file ffmpeg can read); --wav_start = time of the span's first frame
  --pose_map written by fit_pose_map.py for this avatar
  --tg_root  TalkingGaussian checkout with this repository's patches applied (renderer/apply_overlay.sh)
  --tg_data / --tg_model  the avatar's data and output directories (read only; a sandbox with links is built under --work)
  --audio_extractor  hubert (default) | deepspeech | esperanto: must be the one the avatar was trained with (audio_extractor in
             <tg_model>/cfg_args; checked)

Steps
  1. head pose -> camera per frame (pose map; translation fixed at the training median unless --translation generated)
  2. sandbox data dir: transforms_val.json (img_id = torso base frame, aud_id = output frame), au.csv with the stream's AU rows
  3. TalkingGaussian audio features of --audio_extractor (hubert: tg_hubert.py; deepspeech: the upstream extractor
     data_utils/deepspeech_features/extract_ds_features.py run with --tg_python; esperanto: only precomputed, --audio_feat),
     shifted by --av_offset frames
  4. render (synthesize_fuse.py --frames_only --audio_extractor <same>, TG_PRELOAD=0)
  5. neck fix (--neck on, default): detect the jaw on the rendered frames, warp the neck band of the torso image so it follows
     the rendered jaw (per frame, torso_path), render again
  6. ffmpeg: frames + audio -> mp4 (H.264, CRF 18)

--gpu sets CUDA_VISIBLE_DEVICES for this process and the renderer, so the landmark detector of the neck fix (and HuBERT with
--hubert_device cuda) run on the same GPU.  --work holds only entries this script writes (marker file .stream_to_tg); without
--keep_work they are removed at the end, and the directory itself only if this run created it.

Example:
  python stream_to_tg.py --tg_root TalkingGaussian --tg_data TalkingGaussian/data/<avatar> --tg_model TalkingGaussian/output/<avatar> \\
      --pose_map calib/<avatar>_pose_map.npz --audio_extractor hubert \\
      --motion <D80>/s11/gen/A/<P>/NEW_G30.npz --expr <D80>/s11/expr/A/<P>/EXPR_NEW_G30_au.npy \\
      --wav <speech of the span>.wav --wav_start 0 --span 0 --frames 250 --out out/<P>_span0.mp4
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

SKIP = ('transforms_train.json', 'transforms_val.json', 'au.csv', 'points3d.ply')
# TalkingGaussian audio extractors (scene/motion_net.py, scene/dataset_readers.py): feature file postfix and per-frame shape
EXTRACTORS = {'hubert': ('hu', (2, 1024)), 'deepspeech': ('ds', (16, 29)), 'esperanto': ('eo', (16, 44))}
# everything this script writes under --work (removed at the end unless --keep_work); MARK identifies a work directory of ours
MARK = '.stream_to_tg'
OWN = ('data', 'model', 'pass1', 'audio.wav', 'audio_ctx.wav', 'audio_ctx_ds.npy', 'deepspeech.log', 'audio_hu.npy', 'audio_ds.npy',
       'audio_eo.npy', 'render_pass1.log', 'render_pass2.log', 'prepare.json', MARK)


def parse():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_argument_group('inputs')
    g.add_argument('--tg_root', required=True, help='patched TalkingGaussian checkout')
    g.add_argument('--tg_data', required=True, help='avatar data directory (TalkingGaussian preprocessing output)')
    g.add_argument('--tg_model', required=True, help='avatar model directory (contains cfg_args and chkpnt_fuse_latest.pth)')
    g.add_argument('--pose_map', required=True, help='pose map of this avatar (fit_pose_map.py)')
    g.add_argument('--motion', required=True, help='GauTalk++ motion stream npz (rot, tr, off, T)')
    g.add_argument('--expr', default='', help='GauTalk++ expression stream EXPR_NEW_G30_au.npy [paths, frames, 6]; empty = training medians')
    g.add_argument('--wav', required=True, help='speech of the stream (audio or video file)')
    g.add_argument('--wav_start', type=float, default=0.0, help='time (s) in --wav of the first frame of the selected span (default 0)')
    g.add_argument('--out', required=True, help='output mp4')
    s = ap.add_argument_group('selection')
    s.add_argument('--path', type=int, default=0, help='generated path (sample) index (default 0)')
    s.add_argument('--span', type=int, default=0, help='span (test segment) index inside the stream file (default 0)')
    s.add_argument('--start', type=int, default=0, help='first frame inside the span (default 0)')
    s.add_argument('--frames', type=int, default=0, help='number of frames (default 0 = to the end of the span)')
    r = ap.add_argument_group('rendering')
    r.add_argument('--translation', choices=('median', 'base', 'generated'), default='median',
                   help="head translation: 'median' = avatar's training median (default); 'base' = that of the torso base frame (head anchored "
                        "to the torso image); 'generated' = the stream's tr through the pose map")
    r.add_argument('--neck', choices=('on', 'off'), default='on', help='neck fix: torso neck band follows the rendered jaw (default on)')
    r.add_argument('--av_offset', type=int, default=0,
                   help='audio-visual offset K in frames: the renderer gets the audio features of K frames earlier (use K > 0 when the '
                        "avatar's mouth leads its audio; default 0)")
    r.add_argument('--base_frame', type=int, default=-1, help='torso base frame (img_id); default from the pose map')
    r.add_argument('--audio_extractor', choices=tuple(EXTRACTORS), default='hubert',
                   help="TalkingGaussian audio features; must be the extractor the avatar was trained with (audio_extractor in "
                        "<tg_model>/cfg_args, checked). hubert (default): computed here; deepspeech: computed with the upstream "
                        "extractor via --tg_python; esperanto: pass precomputed features with --audio_feat")
    r.add_argument('--audio_feat', '--hubert', dest='audio_feat', default='',
                   help='precomputed TalkingGaussian audio features of exactly this segment, first row = first selected frame '
                        '(hubert [frames, 2, 1024], deepspeech [frames, 16, 29], esperanto [frames, 16, 44]); skips step 3')
    r.add_argument('--hubert_model', default='facebook/hubert-large-ls960-ft', help='HuBERT model name or local directory')
    r.add_argument('--hubert_device', default='cpu', help='device for HuBERT (default cpu; cuda = the GPU of --gpu)')
    r.add_argument('--context', type=float, default=5.0, help='audio context (s) on both sides for the audio features (default 5)')
    r.add_argument('--gpu', default='0',
                   help='CUDA_VISIBLE_DEVICES for this process and the renderer (default 0); the landmark detector and HuBERT on cuda '
                        'use this GPU too; -1 = no GPU, only with --prepare_only (rendering needs a GPU)')
    r.add_argument('--tg_python', default=sys.executable, help='python of the TalkingGaussian environment (default: this python)')
    r.add_argument('--preload', action='store_true', help='TG_PRELOAD=1 (load all images up front; default: load per frame)')
    n = ap.add_argument_group('neck fix')
    n.add_argument('--neck_median', type=int, default=5, help='temporal median window of the jaw displacement, frames (default 5)')
    n.add_argument('--neck_clip', type=float, default=15.0, help='maximum displacement, px (default 15)')
    n.add_argument('--neck_xfade', type=float, default=20.0, help='horizontal fade outside the jaw points, px (default 20)')
    n.add_argument('--neck_falloff', type=float, default=70.0, help='vertical fall-off below the jaw line, px (default 70)')
    n.add_argument('--fan_device', default='',
                   help='device for the landmark detector (default: cuda, i.e. the GPU of --gpu; cpu when --gpu is -1)')
    o = ap.add_argument_group('output')
    o.add_argument('--work', default='',
                   help='work directory (default: <out without .mp4>_work); only the entries this script writes there are removed '
                        'at the end, the directory itself only if this run created it; keep calibration files elsewhere')
    o.add_argument('--crf', type=int, default=18, help='x264 CRF (default 18)')
    o.add_argument('--save_pass1', action='store_true', help='with --neck on, also write <out>_noneck.mp4 from the first pass')
    o.add_argument('--keep_work', action='store_true', help='keep the sandbox, audio features and frames written under --work')
    o.add_argument('--prepare_only', action='store_true', help='build the sandbox and audio features, then stop (CPU only; keeps --work)')
    return ap.parse_args()


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


def select(A, C):
    z = np.load(A.motion)
    off = np.asarray(z['off'], np.int64)
    if not 0 <= A.span < len(off) - 1:
        sys.exit(f'--span {A.span}: the stream has {len(off) - 1} spans')
    a = int(off[A.span]) + A.start; b = int(off[A.span + 1])
    if A.frames > 0:
        b = min(b, a + A.frames)
    if b <= a:
        sys.exit('empty selection')
    rot = np.asarray(z['rot'][A.path, a:b], np.float64)
    tr = np.asarray(z['tr'][A.path, a:b], np.float64) if 'tr' in z.files else None
    if A.translation == 'generated' and tr is None:
        sys.exit("--translation generated: the stream has no 'tr'")
    au = None
    if A.expr:
        e = np.load(A.expr)
        if e.ndim != 3 or e.shape[2] != 6 or e.shape[1] != z['rot'].shape[1]:
            sys.exit(f'--expr shape {e.shape} does not match the motion stream {z["rot"].shape}')
        au = np.asarray(e[A.path, a:b], np.float64)
    return rot, tr, au, (a, b)


def sandbox(A, work, pm, M, au, base):
    import common as C
    data, model = work / 'data', work / 'model'
    for d in (data, model):
        d.mkdir(parents=True, exist_ok=True)
    src = Path(A.tg_data).resolve()
    for p in src.iterdir():
        q = data / p.name
        if p.name in SKIP or q.exists() or q.is_symlink():
            continue
        q.symlink_to(p)
    mdl = Path(A.tg_model).resolve()
    shutil.copy(mdl / 'cfg_args', model / 'cfg_args')
    ck = model / 'chkpnt_fuse_latest.pth'
    if not ck.exists():
        ck.symlink_to(mdl / 'chkpnt_fuse_latest.pth')
    vj = json.load(open(src / 'transforms_val.json'))
    frames = [dict(img_id=int(base), aud_id=k, transform_matrix=M[k].tolist()) for k in range(len(M))]
    tj = {k: vj[k] for k in vj if k != 'frames'}
    json.dump(dict(tj, frames=frames), open(data / 'transforms_val.json', 'w'))
    shutil.copy(data / 'transforms_val.json', data / 'transforms_train.json')      # not read with --eval; avoids falling back to the original
    vals = au if au is not None else np.tile(pm.au_median, (len(M), 1))
    C.write_au_csv(src / 'au.csv', data / 'au.csv', {k: dict(zip(C.AU6, map(float, vals[k]))) for k in range(len(M))})
    return data, model, tj, frames


def render(A, data, model, hu, tag, work):
    rdir = model / 'test' / 'ours_None' / 'renders'
    if rdir.exists():
        shutil.rmtree(rdir)
    env = dict(os.environ, TG_PRELOAD='1' if A.preload else '0', CUDA_VISIBLE_DEVICES=str(A.gpu))
    cmd = [A.tg_python, str(Path(A.tg_root).resolve() / 'synthesize_fuse.py'), '-S', str(data), '-M', str(model), '--eval', '--fast',
           '--frames_only', '--audio_extractor', A.audio_extractor, '--audio', str(hu)]
    t0 = time.time()
    with open(work / f'render_{tag}.log', 'w') as fh:
        r = subprocess.run(cmd, env=env, stdout=fh, stderr=subprocess.STDOUT, cwd=str(Path(A.tg_root).resolve()))
    files = sorted(rdir.glob('f_*.png'))
    if r.returncode != 0:
        sys.exit(f'rendering failed (rc {r.returncode}), see {work / f"render_{tag}.log"}')
    return rdir, files, round(time.time() - t0, 1)


def check_extractor(A):
    """the avatar's audio network takes the feature dimension of the extractor it was trained with: refuse a mismatch early"""
    import re
    cfg = Path(A.tg_model) / 'cfg_args'
    m = re.search(r"audio_extractor=['\"]([^'\"]*)['\"]", cfg.read_text()) if cfg.exists() else None
    if m is None:
        log(f'warning: no audio_extractor in {cfg}; using --audio_extractor {A.audio_extractor}')
        return None
    if m.group(1) != A.audio_extractor:
        sys.exit(f"the avatar was trained with audio_extractor '{m.group(1)}' ({cfg}); pass --audio_extractor {m.group(1)} "
                 f"(got '{A.audio_extractor}')")
    return m.group(1)


def open_work(work):
    """use --work only if it is new, empty of our entry names, or a work directory of this script; returns 'created by this run'"""
    created = not work.exists()
    work.mkdir(parents=True, exist_ok=True)
    if not (work / MARK).exists():
        clash = [x for x in OWN if (work / x).exists() or (work / x).is_symlink()]
        if clash:
            sys.exit(f'--work {work} already contains {clash} not written by this script; choose a new or empty directory')
        (work / MARK).write_text('work directory of stream_to_tg.py; the entries it writes here are removed at the end unless --keep_work\n')
    return created


def clean_work(work, created):
    """remove only what this script writes (never the files of others); the directory itself only if this run created it"""
    for x in OWN:
        p = work / x
        if p.is_symlink() or p.is_file():
            p.unlink()
        elif p.is_dir():
            shutil.rmtree(p)
    if created and not any(work.iterdir()):
        work.rmdir()


def audio_features(A, work, t0s, n):
    """TalkingGaussian audio features of the selected frames, [n, ...] in the layout of --audio_extractor"""
    import common as C
    post, shape = EXTRACTORS[A.audio_extractor]
    if A.audio_feat:
        h = np.load(A.audio_feat)
        if tuple(h.shape[1:]) != shape:
            sys.exit(f'--audio_feat has shape {h.shape}; {A.audio_extractor} features are [frames, {shape[0]}, {shape[1]}]')
        if len(h) < n:
            sys.exit(f'--audio_feat has {len(h)} frames, need {n}')
        return h[:n]
    if A.audio_extractor == 'esperanto':
        sys.exit('--audio_extractor esperanto: compute the features with the upstream data_utils/wav2vec.py and pass them with --audio_feat')
    c0 = min(A.context, t0s)
    ctx = work / 'audio_ctx.wav'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '%.4f' % (t0s - c0), '-t', '%.4f' % (n / C.FPS + c0 + A.context), '-i', str(A.wav),
                    '-vn', '-ac', '1', '-ar', '16000', str(ctx)], check=True, env=C.ffmpeg_env())
    if A.audio_extractor == 'hubert':
        import tg_hubert as H
        return H.segment_features(str(ctx), c0, n, A.context, A.hubert_model, A.hubert_device)
    # deepspeech: the upstream extractor (TalkingGaussian environment, TensorFlow), 25 fps windows [frames, 16, 29] starting at t = 0
    ds = work / 'audio_ctx_ds.npy'
    tg = Path(A.tg_root).resolve()
    with open(work / 'deepspeech.log', 'w') as fh:
        r = subprocess.run([A.tg_python, str(tg / 'data_utils' / 'deepspeech_features' / 'extract_ds_features.py'), '--input', str(ctx),
                            '--output', str(ds)], stdout=fh, stderr=subprocess.STDOUT, cwd=str(tg))
    if r.returncode != 0 or not ds.exists():
        sys.exit(f'DeepSpeech feature extraction failed (rc {r.returncode}), see {work / "deepspeech.log"}')
    f = np.load(ds); a = int(round(c0 * C.FPS))
    if tuple(f.shape[1:]) != shape or len(f) < a + n:
        sys.exit(f'DeepSpeech features {f.shape}: expected [>= {a + n}, {shape[0]}, {shape[1]}]')
    return f[a:a + n]


def encode(frames_dir, wav, out, crf):
    import common as C
    cmd = ['ffmpeg', '-v', 'error', '-y', '-framerate', '25', '-i', str(Path(frames_dir) / 'f_%05d.png'), '-i', str(wav),
           '-vf', 'pad=ceil(iw/2)*2:ceil(ih/2)*2', '-c:v', 'libx264', '-crf', str(crf), '-pix_fmt', 'yuv420p', '-c:a', 'aac', '-shortest', str(out)]
    subprocess.run(cmd, check=True, env=C.ffmpeg_env())


def main():
    A = parse()
    # one GPU setting for everything: the renderer inherits it, the landmark detector / HuBERT on 'cuda' use it (before any torch import)
    os.environ['CUDA_VISIBLE_DEVICES'] = str(A.gpu)
    no_gpu = str(A.gpu).strip() in ('', '-1')
    fan_device = A.fan_device or ('cpu' if no_gpu else 'cuda')
    import common as C
    t_all = time.time()
    trained_with = check_extractor(A)
    out = Path(A.out).resolve(); out.parent.mkdir(parents=True, exist_ok=True)
    work = (Path(A.work) if A.work else out.with_name(out.stem + '_work')).resolve()
    created = open_work(work)
    pm = C.PoseMap(A.pose_map)
    base = A.base_frame if A.base_frame >= 0 else pm.base_frame
    rot, tr, au, (a, b) = select(A, C)
    n = len(rot)
    log(f'stream frames {a}:{b} (span {A.span}, path {A.path}), {n} frames, translation {A.translation}, neck {A.neck}, K {A.av_offset}')

    # 1-2 cameras and sandbox
    M = pm.cameras(rot, tr, A.translation)
    data, model, tj, frames = sandbox(A, work, pm, M, au, base)

    # audio: exact segment for muxing, features with context
    t0s = A.wav_start + A.start / C.FPS
    seg = work / 'audio.wav'
    subprocess.run(['ffmpeg', '-v', 'error', '-y', '-ss', '%.4f' % t0s, '-t', '%.4f' % (n / C.FPS), '-i', str(A.wav), '-vn', '-ac', '1', '-ar', '16000', str(seg)],
                   check=True, env=C.ffmpeg_env())
    t_hu = time.time()
    h = audio_features(A, work, t0s, n)
    h = C.shift_block(h.astype(np.float32), A.av_offset)
    hu = work / f'audio_{EXTRACTORS[A.audio_extractor][0]}.npy'; np.save(hu, h)
    t_hu = round(time.time() - t_hu, 1)
    log(f'audio features ({A.audio_extractor}) {h.shape} ({t_hu} s)')

    if A.prepare_only:
        json.dump(dict(motion=str(A.motion), frames=[a, b], n=n, base_frame=int(base), audio_extractor=A.audio_extractor,
                       avatar_audio_extractor=trained_with, audio_feat=str(hu), data=str(data), model=str(model)),
                  open(work / 'prepare.json', 'w'), indent=1)
        log('prepared', work)
        return

    # 4 render
    rdir, files, t_r1 = render(A, data, model, hu, 'pass1', work)
    if len(files) != n:
        sys.exit(f'expected {n} frames, got {len(files)}')
    log(f'pass 1: {len(files)} frames ({t_r1} s)')
    rec = dict(motion=str(A.motion), expr=str(A.expr) or None, frames=[a, b], n=n, path=A.path, span=A.span, translation=A.translation,
               neck=A.neck, av_offset=A.av_offset, base_frame=int(base), pose_map=pm.path, audio_extractor=A.audio_extractor,
               secs=dict(audio=t_hu, pass1=t_r1))

    # 5 neck fix
    if A.neck == 'on':
        p1 = work / 'pass1'
        if p1.exists():
            shutil.rmtree(p1)
        shutil.move(str(rdir), str(p1))
        t_f = time.time()
        # jaw of the torso base frame (same detector as on the renders, started from the dataset landmarks), then of every render
        src = C.fan_landmarks([Path(A.tg_data) / 'gt_imgs' / f'{int(base)}.jpg'],
                              np.loadtxt(Path(A.tg_data) / 'ori_imgs' / f'{int(base)}.lms'), device=fan_device)[0]
        if not np.isfinite(src).all():
            sys.exit('landmark detection failed on the torso base frame; try another --base_frame')
        F = C.fan_landmarks(sorted(p1.glob('f_*.png')), src, device=fan_device)
        S = src[C.JAW]
        d, n_fail = C.neck_displacements(F[:, C.JAW, :2], S, A.neck_median, A.neck_clip)
        import imageio.v2 as iio
        torso = iio.imread(Path(A.tg_data) / 'torso_imgs' / f'{int(base)}.png')
        tdir = data / 'torso_neck'; tdir.mkdir(exist_ok=True)
        for k in range(n):
            iio.imwrite(tdir / f'{k}.png', C.neck_warp(torso, S, d[k], A.neck_xfade, A.neck_falloff))
            frames[k]['torso_path'] = f'torso_neck/{k}.png'
        json.dump(dict(tj, frames=frames), open(data / 'transforms_val.json', 'w'))
        t_f = round(time.time() - t_f, 1)
        mag = np.linalg.norm(d, axis=2)
        rec['neck_fix'] = dict(fan_failed=n_fail, disp_px_median=float(np.median(mag)), disp_px_p95=float(np.percentile(mag, 95)),
                               frames_with_torso_path=sum('torso_path' in f for f in frames), secs=t_f)
        log(f'neck fix: jaw displacement median {np.median(mag):.1f} px, p95 {np.percentile(mag, 95):.1f} px, landmark failures {n_fail}')
        if A.save_pass1:
            encode(p1, seg, out.with_name(out.stem + '_noneck.mp4'), A.crf)
        rdir, files, t_r2 = render(A, data, model, hu, 'pass2', work)
        if len(files) != n:
            sys.exit(f'expected {n} frames, got {len(files)}')
        rec['secs']['neck'] = t_f; rec['secs']['pass2'] = t_r2
        log(f'pass 2: {len(files)} frames ({t_r2} s)')

    # 6 mp4
    encode(rdir, seg, out, A.crf)
    rec['out'] = str(out); rec['secs']['total'] = round(time.time() - t_all, 1)
    json.dump(rec, open(out.with_suffix('.json'), 'w'), indent=1)
    if not A.keep_work:
        clean_work(work, created)
    log('wrote', out)


if __name__ == '__main__':
    main()
