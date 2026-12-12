"""Shared helpers of the driving scripts (no file is read at import time).

Conventions
-----------
GauTalk++ head pose (one row per frame at 25 fps):
  rot  [T, 3]  rotation vector (axis-angle) in DEGREES of R_rest^T R_t, where R_t is the tracked head rotation in the
               tracker's camera frame and R_rest the mean rotation of the recording span; components are about the head's
               own rest-pose axes x (lateral), y (vertical), z (frontal), i.e. roughly pitch, yaw, roll.
  tr   [T, 3]  head translation in the tracker's camera frame, minus its span mean, divided by the interocular distance
               (unitless).
TalkingGaussian camera: transform_matrix M (4x4, camera-to-world as written by its face tracker).  We use the
  equivalent head pose  R_head = M[:3, :3]^T,  t_head = -R_head M[:3, 3]  (head in camera coordinates), so that
  M[:3, :3] = R_head^T and M[:3, 3] = -R_head^T t_head.
"""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path

import numpy as np

AU6 = ('AU01_r', 'AU04_r', 'AU05_r', 'AU06_r', 'AU07_r', 'AU45_r')     # the six AU columns read by TalkingGaussian
FPS = 25.0
JAW = list(range(4, 13))                                               # 68-point jaw-line landmarks used by the neck fix


# ----------------------------------------------------------------------------------------------- rotations
def rotvec_deg(Rm):
    from scipy.spatial.transform import Rotation as Rot
    return np.degrees(Rot.from_matrix(np.asarray(Rm, np.float64)).as_rotvec())


def rotmat_deg(rv):
    from scipy.spatial.transform import Rotation as Rot
    return Rot.from_rotvec(np.radians(np.atleast_2d(np.asarray(rv, np.float64)))).as_matrix()


def karcher_mean(Rm, iters=50):
    """mean rotation (chordal initialisation + Karcher iterations)"""
    from scipy.spatial.transform import Rotation as Rot
    Rm = np.asarray(Rm, np.float64)
    U, _, Vt = np.linalg.svd(Rm.sum(0))
    M = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    for _ in range(iters):
        d = Rot.from_matrix(np.einsum('ji,tjk->tik', M, Rm)).as_rotvec().mean(0)
        M = M @ Rot.from_rotvec(d).as_matrix()
        if np.linalg.norm(d) < 1e-10:
            break
    return M


# ----------------------------------------------------------------------------------------------- EMICA
def emica_canonical(npz_path, n_frames=None):
    """Tracker output (npz with frame_ids, R_t [n,3,3] in PyTorch3D row-vector form, t_t [n,3], head_scale json with
    'interocular') -> rot [N, 3] (deg), tr [N, 3] (interocular units), ok [N] bool, in the GauTalk++ convention.
    Frames the tracker dropped are held from the previous good frame and marked ok = False."""
    d = np.load(npz_path, allow_pickle=True)
    ids = d['frame_ids'].astype(int)
    n = int(n_frames) if n_frames else int(ids.max()) + 1
    keep = ids < n
    ids = ids[keep]
    R_all = np.transpose(d['R_t'][keep], (0, 2, 1))             # row-vector -> column-vector convention
    t_all = d['t_t'][keep]
    R = np.tile(np.eye(3), (n, 1, 1)); t = np.zeros((n, 3)); ok = np.zeros(n, bool)
    R[ids] = R_all; t[ids] = t_all; ok[ids] = True
    last = None
    for i in range(n):
        if ok[i]:
            last = i
        elif last is not None:
            R[i] = R[last]; t[i] = t[last]
    if not ok[0] and ok.any():
        f = int(np.argmax(ok)); R[:f] = R[f]; t[:f] = t[f]
    hs = json.loads(str(d['head_scale']))['interocular']
    R_rest = karcher_mean(R[ok])
    rot = rotvec_deg(np.einsum('ji,tjk->tik', R_rest, R))
    tr = (t - t[ok].mean(0)) / hs
    return rot, tr, ok


# ----------------------------------------------------------------------------------------------- TalkingGaussian cameras
def tg_frames(data_dir):
    """all frames of transforms_train.json + transforms_val.json, sorted by img_id -> (frames, meta, train_ids)"""
    data_dir = Path(data_dir)
    tj = json.load(open(data_dir / 'transforms_train.json'))
    vj = json.load(open(data_dir / 'transforms_val.json'))
    fr = sorted(tj['frames'] + vj['frames'], key=lambda f: int(f['img_id']))
    meta = {k: vj[k] for k in ('focal_len', 'cx', 'cy') if k in vj}
    return fr, meta, np.array(sorted(int(f['img_id']) for f in tj['frames']))


def c2w_to_head(M):
    M = np.asarray(M, np.float64)
    Rh = np.swapaxes(M[..., :3, :3], -1, -2)
    th = -np.einsum('...ij,...j->...i', Rh, M[..., :3, 3])
    return Rh, th


def head_to_c2w(Rh, th):
    Rh = np.asarray(Rh, np.float64); th = np.asarray(th, np.float64)
    M = np.zeros(Rh.shape[:-2] + (4, 4))
    M[..., :3, :3] = np.swapaxes(Rh, -1, -2)
    M[..., :3, 3] = -np.einsum('...ij,...j->...i', np.swapaxes(Rh, -1, -2), th)
    M[..., 3, 3] = 1.0
    return M


class PoseMap:
    """GauTalk++ head pose -> TalkingGaussian transform matrices for one avatar (file written by fit_pose_map.py).

    rotation:     r = (rot - mean(rot)) @ L + r_mean ;  R_head = R0 @ exp(r)
    translation:  'median'    t_head = t_med (training median; the default)
                  'base'      t_head = translation of the torso base frame (head origin anchored to the torso image)
                  'generated' t_head = t_med + [tr - mean(tr), rot - mean(rot)] @ Wt
    The stream mean is removed in both cases, so the clip sits at the avatar's average training pose."""

    def __init__(self, path):
        z = np.load(path)
        self.L, self.r_mean, self.R0, self.t_med, self.Wt = z['L'], z['r_mean'], z['R0'], z['t_med'], z['Wt']
        self.t_base = z['t_base']
        self.base_frame = int(z['base_frame']); self.au_median = z['au_median'].astype(np.float64)
        self.path = str(path)

    def rotation(self, rot):
        rot = np.asarray(rot, np.float64)
        r = (rot - rot.mean(0)) @ self.L + self.r_mean
        return np.einsum('ij,tjk->tik', self.R0, rotmat_deg(r))

    def translation(self, n, rot=None, tr=None, mode='median'):
        if mode == 'median':
            return np.tile(self.t_med, (n, 1))
        if mode == 'base':
            return np.tile(self.t_base, (n, 1))
        if mode == 'generated':
            rot = np.asarray(rot, np.float64); tr = np.asarray(tr, np.float64)
            X = np.c_[tr - tr.mean(0), rot - rot.mean(0)]
            return self.t_med + X @ self.Wt
        raise ValueError(mode)

    def cameras(self, rot, tr=None, mode='median'):
        Rh = self.rotation(rot)
        th = self.translation(len(Rh), rot, tr, mode)
        return head_to_c2w(Rh, th)


# ----------------------------------------------------------------------------------------------- au.csv
def write_au_csv(src, dst, rows):
    """copy of TalkingGaussian's au.csv with {row index: {column: value}} replaced (header spacing kept)"""
    with open(src) as fh:
        rd = csv.reader(fh); hdr = next(rd); body = list(rd)
    ix = {h.strip(): k for k, h in enumerate(hdr)}
    for i, cv in rows.items():
        if i >= len(body):
            raise ValueError(f'au.csv has {len(body)} rows; the stream needs row {i}')
        for c, v in cv.items():
            body[i][ix[c]] = '%.6f' % v
    with open(dst, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(hdr); w.writerows(body)


def read_au_columns(path, cols=AU6):
    with open(path) as fh:
        rd = csv.reader(fh); hdr = [h.strip() for h in next(rd)]; body = list(rd)
    ix = [hdr.index(c) for c in cols]
    return np.array([[float(r[k]) for k in ix] for r in body], np.float64)


# ----------------------------------------------------------------------------------------------- audio
def ffmpeg_env():
    """environment for the system ffmpeg without the Python environment's preload / library path"""
    return {k: v for k, v in os.environ.items() if k not in ('LD_PRELOAD', 'LD_LIBRARY_PATH')}


def shift_block(feats, k):
    """audio features delayed by k frames: out[j] = feats[j - k] (edge-padded); k < 0 advances"""
    feats = np.asarray(feats); k = int(k)
    if k == 0:
        return feats
    if k > 0:
        return np.concatenate([np.repeat(feats[:1], k, 0), feats[:len(feats) - k]], 0)
    return np.concatenate([feats[-k:], np.repeat(feats[-1:], -k, 0)], 0)


# ----------------------------------------------------------------------------------------------- neck fix
def neck_displacements(fan_jaw, src_jaw, median=5, clip=15.0):
    """fan_jaw [T, 9, 2] jaw points detected on the rendered frames (NaN where detection failed), src_jaw [9, 2] jaw points
    of the torso image -> per-frame displacement [T, 9, 2] (median over `median` frames, |d| <= clip px), n_failed"""
    d = np.asarray(fan_jaw, np.float64) - np.asarray(src_jaw, np.float64)[None]
    bad = ~np.isfinite(d).all((1, 2)); d[bad] = 0.0
    h = median // 2
    ds = np.stack([np.median(d[max(0, j - h):j + h + 1], 0) for j in range(len(d))])
    nrm = np.linalg.norm(ds, axis=2, keepdims=True)
    return ds * np.minimum(1.0, clip / np.maximum(nrm, 1e-9)), int(bad.sum())


def neck_warp(img, src_jaw, d, xfade=20, falloff=70):
    """move the neck band of the torso image (RGBA) by the jaw displacement: interpolated along x between the jaw points
    (linear fade over `xfade` px outside them), full weight at and above the torso's jaw line, linearly to 0 at `falloff`
    px below it."""
    import cv2
    H, W = img.shape[:2]
    o = np.argsort(src_jaw[:, 0]); xs, ys, dx, dy = src_jaw[o, 0], src_jaw[o, 1], d[o, 0], d[o, 1]
    X = np.arange(W, dtype=np.float32)
    fade = np.clip(1 - np.maximum(xs[0] - X, X - xs[-1]).clip(0) / xfade, 0, 1)
    Dx = np.interp(X, xs, dx) * fade; Dy = np.interp(X, xs, dy) * fade; yj = np.interp(X, xs, ys)
    Y = np.arange(H, dtype=np.float32)[:, None]
    wv = np.clip(1 - (Y - yj[None, :]) / falloff, 0, 1)
    mx = (X[None, :] - Dx[None, :] * wv).astype(np.float32)
    my = (Y - Dy[None, :] * wv).astype(np.float32)
    return cv2.remap(img, mx, my, interpolation=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def fan_landmarks(frame_files, init_lms, device='cuda', iters=3):
    """2D 68-point landmarks (face_alignment) per frame -> [T, 68, 2], NaN where it failed.  No face detector: the face box
    comes from landmarks (init_lms [68, 2] for every frame, then the previous iteration's result), `iters` iterations."""
    import face_alignment
    from PIL import Image
    LT = face_alignment.LandmarksType
    lt = getattr(LT, 'TWO_D', None) or getattr(LT, '_2D')
    try:
        fa = face_alignment.FaceAlignment(lt, flip_input=False, device=device, compile=False)
    except TypeError:                                                   # face_alignment < 1.4
        fa = face_alignment.FaceAlignment(lt, flip_input=False, device=device)
    box = lambda l: [l[:, 0].min() - 15, l[:, 1].min() - 40, l[:, 0].max() + 15, l[:, 1].max() + 10, 1.0]
    out = np.full((len(frame_files), 68, 2), np.nan, np.float32)
    l0 = np.asarray(init_lms, np.float64)[:, :2]
    for k, f in enumerate(frame_files):
        img = np.asarray(Image.open(f).convert('RGB')); l = l0
        for _ in range(iters):
            r = fa.get_landmarks_from_image(img, detected_faces=[box(l)])
            if not r or not np.isfinite(r[0]).all():
                l = None; break
            l = np.asarray(r[0])[:, :2]
        if l is not None:
            out[k] = l
    del fa
    if str(device).startswith('cuda'):
        import torch
        torch.cuda.empty_cache()
    return out
