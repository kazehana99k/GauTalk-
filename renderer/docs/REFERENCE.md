# GauTalk++ Renderer Reference

**English** | [中文](REFERENCE_zh.md)

This file collects the details of `renderer/`. For the short guide see the [top-level README](../../README.md).

GauTalk++ generates, from speech and its word-level text, a head-motion parameter stream (six degrees of freedom) and an
expression parameter stream (facial action unit intensities) for a target speaker. This repository contains

- the GauTalk++ code that trains the models and generates the parameter streams (`gautalkpp/`), and
- a small overlay for [TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian) that renders those streams as video
  with a 3D Gaussian avatar of the speaker (`renderer/`).

TalkingGaussian itself is **not** included: you download it from its own repository at a fixed commit and apply our patches.
No avatar checkpoints, calibration files, person data or videos are distributed with this repository.

## 1. Repository layout

| Path | Content |
|---|---|
| `gautalkpp/` | GauTalk++ training, generation and readout code. Its own documentation: [`gautalkpp/README.md`](../../gautalkpp/README.md) |
| `renderer/UPSTREAM` | Upstream repository URL and the commit the patches are made against (also the two submodule commits) |
| `renderer/apply_overlay.sh` | Checks the upstream commit and applies the patches (`--tg_root DIR`, `--check`, `--help`) |
| `renderer/patches/` | Our changes to upstream files, as plain diffs (no upstream file is redistributed in full) |
| `renderer/drive/` | New scripts: `fit_pose_map.py` (per-avatar pose calibration), `stream_to_tg.py` (parameter stream + speech -> mp4), `tg_hubert.py` (TalkingGaussian audio features), `common.py` (shared helpers) |
| `renderer/requirements.txt` | What the rendering side needs in addition to the upstream environment |
| `LICENSE` | License of the code in this repository |

The patches:

| Patch | Applied to | What it changes |
|---|---|---|
| `0001-drive-inputs.patch` | `scene/dataset_readers.py`, `synthesize_fuse.py` | Each frame of `transforms_val.json` may carry `aud_id` (row of `au.csv` and of the audio features, default = `img_id`) separately from `img_id` (torso, masks, landmarks); optional per-frame `torso_path`; `TG_PRELOAD=0` loads images per frame instead of all up front; `--frames_only` writes one PNG per frame (and `--save_alpha` the head alpha) instead of keeping the sequence in memory; checkpoints load with `weights_only=False` on recent PyTorch; the "audio feature is too short" check compares `aud_id >= length` (upstream: `img_id > length`, off by one) |
| `0002-neck-torso-on-the-fly.patch` | `utils/camera_utils.py` | Frames loaded on the fly also use `torso_path`. Without it, `TG_PRELOAD=0` silently falls back to the original torso image and the neck fix (Section 4.2) never reaches the video |
| `0003-build-cxx17.patch` | `gridencoder/setup.py`, `gridencoder/backend.py` | `-std=c++17` (needed with CUDA 12 / PyTorch 2.x) |
| `0004-train-load-checkpoints.patch` | `train_face.py`, `train_mouth.py`, `train_fuse.py` | Checkpoints load with `weights_only=False` (PyTorch >= 2.6 refuses them otherwise and `train_fuse.py` stops when it reads the face and mouth checkpoints); older PyTorch falls back to the plain call |
| `0005-train-empty-hair-mask.patch` | `train_face.py` | The two hair-mask terms of the face loss are skipped on frames without any hair pixel (the mean over an empty selection is NaN and makes the whole loss NaN) |
| `0006-easyportrait-mmcv-without-ops.patch` | `data_utils/easyportrait/mmseg/models/losses/focal_loss.py` | EasyPortrait (teeth masks) imports with an mmcv built without its compiled ops (`mmcv._ext`); the loss it guards is not used by the teeth-mask inference |
| `sub-diff-gaussian-rasterization-cstdint.patch` | submodule `diff-gaussian-rasterization` | `#include <cstdint>` (newer compilers) |
| `sub-simple-knn-cfloat.patch` | submodule `simple-knn` | `#include <cfloat>` (newer compilers) |

With an unchanged `transforms_val.json` and `TG_PRELOAD` unset, the patched renderer behaves like upstream, apart from the
off-by-one of the audio length check (0001). Patches 0004–0006 change behaviour only where upstream would stop with an error or
produce a NaN loss.

## 2. Generating parameter streams (GauTalk++)

See [`gautalkpp/docs/REFERENCE.md`](../../gautalkpp/docs/REFERENCE.md): environment, third-party tools and input caches, the pipeline script
`gautalkpp/train.sh` and every program. The renderer reads two of its outputs per speaker:

- head motion `s11/gen/<A|B>/<P>/NEW_G30.npz` (relative to D80, the output root defined in `gautalkpp/docs/REFERENCE.md`;
  `A` / `B` is `ARM` of `gautalkpp/train.sh`, `NEW_G30` the stream with semantics on, `<P>` the speaker): `rot [paths, frames, 3]`,
  `tr [paths, frames, 3]`, `off` (span boundaries, number of spans + 1), `T` (frames per span), 25 fps;
- expression `s11/expr/<A|B>/<P>/EXPR_NEW_G30_au.npy`: `[paths, frames, 6]` = AU01, AU04, AU05, AU06, AU07, AU45
  (written by `expr/synthesize_expr.py --export_render` from the stream above).

## 3. Rendering

The commands below assume `GT=<this repository>` and `TG=<your TalkingGaussian checkout>`.

**Step 1. Get TalkingGaussian at the tested commit.**

```bash
git clone --recursive https://github.com/Fictionarry/TalkingGaussian.git "$TG"
git -C "$TG" checkout 9bd34f732e30cd94c0a9a087a125d2dda228e258
git -C "$TG" submodule update --init --recursive
```

**Step 2. Apply the overlay.**

```bash
bash "$GT/renderer/apply_overlay.sh" --tg_root "$TG"          # --check: dry run; --help: options
```

It refuses to patch any other commit (unless `--force`) and reports patches that are already applied.

**Step 3. Environment and CUDA extensions.** The upstream `environment.yml` pins Python 3.7, PyTorch 1.12 and CUDA 11.3
and builds the three extensions while the environment is created; we did not use it, and the patches have not been tested
with it. We tested one existing environment on Linux (it was not created from these instructions):

| Component | Tested version |
|---|---|
| Python / PyTorch / CUDA | 3.11.15 / 2.11.0+cu128 / nvcc 12.8, host compiler gcc 9 |
| PyTorch3D (face tracking) | 0.7.9 |
| face_alignment (landmarks, neck fix) | 1.5.0 |
| mmcv (EasyPortrait teeth masks) | 1.7.1, the package `mmcv` without compiled ops (not `mmcv-full`); needs patch 0006 |
| TensorFlow (DeepSpeech features only) | 2.21. `tg_hubert.py` keeps transformers from importing TensorFlow and computes HuBERT on the CPU without oneDNN: with both libraries in one process, we got wrong HuBERT features on a busy machine |
| transformers (HuBERT) / lpips | 4.45.1 / 0.1.4 |

The other packages are the unpinned pip packages of the upstream `environment.yml`, plus the models of the upstream README's
preparation section (face parsing, BFM 3DMM, EasyPortrait) and OpenFace for `au.csv`. Build the three extensions inside the
patched checkout (we set `TORCH_CUDA_ARCH_LIST` for our GPU and `CC` / `CXX` to gcc 9 / g++ 9):

```bash
cd "$TG"
pip install --no-build-isolation ./submodules/diff-gaussian-rasterization ./submodules/simple-knn ./gridencoder
pip install -r "$GT/renderer/requirements.txt"          # extra packages of the driving scripts; ffmpeg must be on PATH
```

**Step 4. Train an avatar of the target speaker, with HuBERT audio features.** Use the upstream preprocessing and training
of the upstream README in the patched checkout, with the audio extractor set to `hubert`:

```bash
cd "$TG"
python data_utils/process.py data/<avatar>/<avatar>.mp4      # 25 fps video, the speaker in every frame
# OpenFace FeatureExtraction on the same video, csv renamed to data/<avatar>/au.csv
export PYTHONPATH=./data_utils/easyportrait
python ./data_utils/easyportrait/create_teeth_mask.py ./data/<avatar>
python data_utils/hubert.py --wav data/<avatar>/aud.wav     # writes data/<avatar>/aud_hu.npy
# scripts/train_xx.sh: change the line audio_extractor='deepspeech' to audio_extractor='hubert'
bash scripts/train_xx.sh data/<avatar> output/<avatar> <gpu id>
```

`scripts/train_xx.sh` passes `--audio_extractor $audio_extractor` to `train_mouth.py`, `train_face.py`, `train_fuse.py` and
`synthesize_fuse.py`; its upstream default is `deepspeech`. The extractor of the avatar and `--audio_extractor` of
`stream_to_tg.py` (Step 7, default `hubert`) must be the same: the avatar's audio network takes 1024-dimensional HuBERT,
29-dimensional DeepSpeech or 44-dimensional Esperanto features. `stream_to_tg.py` reads `audio_extractor` from the avatar's
`cfg_args` and stops on a mismatch. (`process.py` also runs the DeepSpeech extractor by default; a HuBERT avatar does not use
its output. For a DeepSpeech avatar, note that it writes `aud.npy` while training reads `aud_ds.npy`.)

Our avatars were trained with our own modified copies of the upstream preprocessing and training scripts, not with the
patched upstream scripts above; training an avatar from scratch with the patched upstream scripts has not been run for this
repository. Of our modifications, this repository includes the ones that a user of the tested environment can hit:
0004 (checkpoint loading with PyTorch >= 2.6), 0005 (NaN face loss on frames without hair pixels) and 0006 (EasyPortrait with
mmcv without compiled ops). Not included: enlarging lips crops smaller than 64 px before LPIPS (only for videos well below the
recommended 512 px), tolerating frames without a detected face (upstream requires the speaker in every frame), our own
background-plate estimation, a fixed-focal and a fast mode of the face tracker, a larger PyTorch3D rasterization bin in the
face tracker, machine-specific process launching, and an optional residual motion module that was off for all avatars used
here. The avatar's data directory (`$TG/data/<avatar>`) and output directory (`$TG/output/<avatar>`) are what the next steps
read; neither is modified.

**Step 5. Calibrate the head pose of this avatar.** `fit_pose_map.py` needs the head pose that the EMICA tracker used for
the GauTalk++ inputs (see `gautalkpp/docs/REFERENCE.md`, Section 2) gives on the **same** 25 fps training video, frame for frame,
as one npz:

| Key | Shape | Meaning |
|---|---|---|
| `frame_ids` | `[n]`, int | 0-based index of each tracked frame in the 25 fps video, increasing; frames the tracker dropped are absent |
| `R_t` | `[n, 3, 3]` | head rotation in the tracker's camera frame, PyTorch3D row-vector convention (the scripts use `R_t[k].T` as the usual column-vector rotation matrix) |
| `t_t` | `[n, 3]` | head translation in the same camera frame |
| `head_scale` | 0-d string | a JSON object; its key `interocular` (interocular distance, the unit `tr` is divided by) is used |

Other keys are ignored. Dropped frames are filled from the previous tracked frame and left out of the fit. This repository
does not contain a program that runs EMICA on a video and writes this file.

```bash
python "$GT/renderer/drive/fit_pose_map.py" --tg_data "$TG/data/<avatar>" --emica <emica>/<video>.npz --out calib/<avatar>_pose_map.npz
```

It fits a linear map from the GauTalk++ rotation to the TalkingGaussian head rotation on the training frames, checks it on
the held-out tail (correlation >= 0.8 on every axis and >= 0.9 on the main axis, RMSE <= 2.5°, no lag between the two
trackers; exit code 3 if not), records the median head translation, chooses the torso base frame (eyes open, head rotation
and position closest to the training medians) and the training medians of the six AU inputs. Results: `<out>.npz` and
`<out>.json`.

**Step 6. Generate the parameter streams** for the speaker with `gautalkpp` (Section 2; steps `generate` and `expr` of
`gautalkpp/train.sh`): `s11/gen/<A|B>/<P>/NEW_G30.npz` and `s11/expr/<A|B>/<P>/EXPR_NEW_G30_au.npy`. Generation needs a
fine-tuned model of the speaker and runs only on the speaker's test spans listed in the person split file. Its input is the
per-person shard `<P>.pkl` under D80, which the `prepare` step builds from externally provided caches of each recording: EMICA
tracking (`npz/`), OpenFace (`of/`), scene cuts (`scdet/`), audio (`wav/`), 25 fps HuBERT features (`hub_full/`),
time-stamped ASR words (`asr_snapped/`, the source of the word-class labels) and `events/` (input table of
`gautalkpp/docs/REFERENCE.md`, Section 2). The repository contains no program that produces these caches from a raw recording, so the
released code cannot drive speech other than these test spans.

**Step 7. Render.**

```bash
python "$GT/renderer/drive/stream_to_tg.py" \
    --tg_root "$TG" --tg_data "$TG/data/<avatar>" --tg_model "$TG/output/<avatar>" \
    --pose_map calib/<avatar>_pose_map.npz --audio_extractor hubert \
    --motion <D80>/s11/gen/<A|B>/<P>/NEW_G30.npz --expr <D80>/s11/expr/<A|B>/<P>/EXPR_NEW_G30_au.npy \
    --wav <recording of the span>.wav --wav_start <seconds> --span 0 --start 0 --frames 250 \
    --out out/<P>_span0.mp4 --work work/<P>_span0
```

`--span` selects the test span, `--path` the generated sample, `--start / --frames` a part of the span; `--wav_start` is
the time of the span's first frame inside `--wav`. `generate` writes `NEW_G30.json` next to `NEW_G30.npz`; its entry
`spans[<span>]` gives the recording `unit` and the span's first frame `a` in that recording (25 fps). With the recording's
audio `wav/<unit>.wav` from the caches of Step 6 as `--wav`, `--wav_start` is `a / 25` (the script adds `--start` itself).
The selected frames must not exceed the rows of the avatar's `au.csv`
(the script stops otherwise). The script builds a sandbox under `--work` (links to the avatar's data, a new
`transforms_val.json` and `au.csv`), computes the TalkingGaussian audio features of `--audio_extractor` (`hubert`:
`tg_hubert.py`, CPU by default; `deepspeech`: the upstream extractor run with `--tg_python`; `esperanto`: only precomputed
features, `--audio_feat`), renders with `TG_PRELOAD=0`, applies the neck fix, and writes the mp4 (H.264, CRF 18) plus a json
with the settings. `--prepare_only` stops before rendering (CPU only), which is useful for checking inputs. Under `--work` the
script writes only its own entries (marked by the file `.stream_to_tg`; it refuses a directory holding entries of the same
names that it did not write) and removes them at the end unless `--keep_work`; keep calibration files in another directory.
`--gpu` (default 0) sets `CUDA_VISIBLE_DEVICES` for the script and the renderer, so the landmark detector of the neck fix
runs on the same GPU. `--gpu -1` (no GPU) works only with `--prepare_only`, because rendering needs a GPU. On first use,
`tg_hubert.py` downloads the HuBERT model from the Hugging Face hub (unless `--hubert_model` is a local directory), and the
upstream DeepSpeech extractor downloads its model to `~/.tensorflow/models`.

## 4. Options and conventions

### 4.1 Units and coordinate systems

| Quantity | Meaning |
|---|---|
| `rot` (GauTalk++) | Rotation vector (axis × angle) in **degrees** of `R_rest^T R_t`. `R_t` is the tracked head rotation in the tracker's camera frame, `R_rest` the mean rotation of the recording span; the components are about the head's own rest-pose axes x (lateral), y (vertical), z (frontal), i.e. roughly pitch, yaw, roll |
| `tr` (GauTalk++) | Head translation in the tracker's camera coordinates (PyTorch3D convention, as output by the EMICA tracker), minus its span mean, divided by the interocular distance (**unitless**) |
| AU inputs | OpenFace `_r` intensities (0–5); the renderer clips AU45 to [0, 2] itself |
| TalkingGaussian camera | `transform_matrix` in `transforms_*.json` (4×4, camera-to-world as written by its face tracker). The scripts use the equivalent head pose `R_head = M[:3,:3]^T`, `t_head = -R_head M[:3,3]` |
| Frame rate | 25 fps everywhere |

Both `rot` and `tr` are relative to the span; `stream_to_tg.py` removes the stream mean and places the clip at the
avatar's average training pose (rotation: `r = (rot - mean) @ L + r_mean`, `R_head = R0 · exp(r)`).

### 4.2 Neck fix (`--neck on|off`, default on)

TalkingGaussian composes the rendered head over a static torso image taken from one training frame. When the head turns
away from the pose it had in that frame, the chin no longer meets the neck of the torso image (a visible seam). With
`--neck on`, the frames are rendered once, 68-point landmarks are detected on them and on the torso base frame
(face_alignment, no face detector: the box comes from landmarks, three iterations), and per frame the neck band of the
torso image is warped so that its jaw line follows the rendered jaw (displacement of jaw points 4–12, 5-frame median,
at most 15 px, full weight at and above the jaw line and fading to zero 70 px below it, 20 px horizontal fade). The warped
torso images are passed through `torso_path` and the frames are rendered a second time. Parameters: `--neck_median`,
`--neck_clip`, `--neck_falloff`, `--neck_xfade`, `--fan_device`; `--save_pass1` also writes the unfixed first pass as
`<out>_noneck.mp4`. The second render pass needs patch 0002; without it the warped torso images are silently ignored.
The warp corrects small residuals only; the torso base frame is therefore chosen so that its head position and rotation
are close to the training medians (Step 5), and the head translation should stay fixed (Section 4.4).

### 4.3 Audio-visual offset (`--av_offset K`, default 0)

An avatar can learn a constant lead of the mouth over the audio from its training recording. With `K > 0` the renderer
receives the audio features of K frames earlier (`aud[j - K]` for output frame j); the muxed audio track is not moved and
each frame keeps its own AU row. In our avatars K was 1–3 frames; measure it with a lip-sync detector (e.g. SyncNet
offset) on a native replay of the avatar.

### 4.4 Head translation (`--translation`)

- `median` (default): the head stays at the median head translation of the avatar's training frames; only rotation is
  driven by the stream.
- `base`: the head stays at the translation of the torso base frame (head origin anchored exactly to the torso image).
- `generated`: the stream's `tr` (and `rot`) are mapped through a linear map fitted on high-passed training signals
  (`fit_pose_map.py`). The tracker that produces `tr` follows the head with its crop, so slow drift is not observable and
  the map is approximate; with a static torso, large translations also widen the neck seam beyond what the neck fix can
  correct.

### 4.5 Expression input

`--expr` gives the six AU inputs per frame. Without it they stay at the avatar's training medians (head motion only).
TalkingGaussian reads the AU row of each frame by `aud_id`; rows of `au.csv` that the stream does not use stay as they are.

### 4.6 Resources

On one RTX A6000, 150 frames (6 s) at 512×512 with an existing avatar: one render pass takes about 11–16 s including model
loading; the neck fix adds landmark detection and warping (about 25 s) and a second pass, about 50 s in total. Peak GPU
memory stayed below 1 GB. HuBERT features of a few seconds of speech take a few seconds on CPU; DeepSpeech features of a
16 s clip took about one minute on CPU.

### 4.7 Limitations

- The torso is a single static image; shoulders do not move.
- Rendering quality, mouth shapes and the audio-visual offset are those of the TalkingGaussian avatar.
- `tg_hubert.py` decodes audio with librosa and `stream_to_tg.py` with ffmpeg; the resulting features agree closely but are
  not bit-identical.

## 5. License

The code in this repository is released under the license in [`LICENSE`](../../LICENSE) (non-commercial research and education).
TalkingGaussian, its submodules (diff-gaussian-rasterization, simple-knn) and every other third-party component
(FLAME, EMICA, OpenFace, HuBERT, WhisperX, face_alignment, EasyPortrait, BFM, ...) and dataset are not part of this
repository; their own licenses and terms apply separately. The patches in `renderer/patches/` modify upstream files that
you obtain from the upstream repository.
