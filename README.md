# GauTalk++

**English** | [中文](README_zh.md)

GauTalk++ generates head motion and upper-face expression parameters from speech, and renders them as video with [TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian).

Head motion has six degrees of freedom (three rotations, three translations). Expression is given as facial action unit (AU) intensities, the per-frame muscle activations that OpenFace measures.

- `gautalkpp/`: training and generation of the parameter streams. See [gautalkpp/README.md](gautalkpp/README.md).
- `renderer/`: patches for TalkingGaussian and the scripts that render the streams. See [renderer/docs/REFERENCE.md](renderer/docs/REFERENCE.md).

No avatars, calibration files, speaker data or videos are included.

## Installation

Tested on Linux with Python 3.11, PyTorch 2.11 (CUDA 12.8) and gcc 9.

```bash
git clone https://github.com/kazehana99k/GauTalk-.git GauTalkPP
GT=$(pwd)/GauTalkPP
```

GauTalk++ environment:

```bash
conda create -n gautalk python=3.11
conda activate gautalk
pip install torch                              # the build for your CUDA version
pip install -r $GT/gautalkpp/requirements.txt
```

TalkingGaussian at the tested commit, with our patches:

```bash
git clone --recursive https://github.com/Fictionarry/TalkingGaussian.git
TG=$(pwd)/TalkingGaussian
git -C $TG checkout 9bd34f732e30cd94c0a9a087a125d2dda228e258
git -C $TG submodule update --init --recursive
bash $GT/renderer/apply_overlay.sh --tg_root $TG     # --check: dry run
```

Install the TalkingGaussian dependencies (see its README; the versions we tested are in [renderer/docs/REFERENCE.md](renderer/docs/REFERENCE.md)), then build the CUDA extensions in the patched checkout:

```bash
cd $TG
pip install --no-build-isolation ./submodules/diff-gaussian-rasterization ./submodules/simple-knn ./gridencoder
pip install -r $GT/renderer/requirements.txt          # ffmpeg must be on PATH
```

The pinned upstream `environment.yml` (Python 3.7, PyTorch 1.12) was not tested with the patches. TensorFlow is only needed for DeepSpeech features; `renderer/drive/tg_hubert.py` sets `USE_TF=0` so that it is not loaded.

## Preparation

Download these tools and data yourself, following their own licenses:

- [EMICA](https://github.com/radekd91/inferno) with the [FLAME 2020](https://flame.is.tue.mpg.de/) model: per-frame head pose.
- [OpenFace 2.x](https://github.com/TadasBaltrusaitis/OpenFace) `FeatureExtraction`: AU intensities.
- [HuBERT](https://huggingface.co/facebook/hubert-large-ls960-ft): speech features at 25 fps.
- [WhisperX](https://github.com/m-bain/whisperX): word timestamps.
- [HDTF](https://github.com/MRzzm/HDTF): multi-speaker pretraining and per-speaker fine-tuning.
- A long single-speaker recording: the reference speaker whose motion segments the model retrieves.
- [BEAT](https://github.com/PantoMatrix/PantoMatrix) (optional): extra training windows at affirmative words.
- TalkingGaussian preprocessing models (face parsing, BFM 2009, EasyPortrait): see the Preparation section of the TalkingGaussian README.

This repository does not include programs that turn raw video into the input caches (HuBERT features, word timestamps, EMICA pose, OpenFace AUs). Every input file and its default location is listed in [gautalkpp/docs/REFERENCE.md](gautalkpp/docs/REFERENCE.md).

## Usage

### Train the Avatar

Follow the TalkingGaussian pre-processing in `$TG`. Put the 25 fps training video at `data/<ID>/<ID>.mp4`.

```bash
cd $TG
python data_utils/process.py data/<ID>/<ID>.mp4
# OpenFace FeatureExtraction on the same video, csv renamed to data/<ID>/au.csv
export PYTHONPATH=./data_utils/easyportrait
python ./data_utils/easyportrait/create_teeth_mask.py ./data/<ID>
python data_utils/hubert.py --wav data/<ID>/aud.wav   # saved to data/<ID>/aud_hu.npy
```

Use HuBERT audio features: in `scripts/train_xx.sh`, change `audio_extractor='deepspeech'` to `audio_extractor='hubert'`. Then train:

```bash
bash scripts/train_xx.sh data/<ID> output/<ID> <GPU_ID>
```

### Train GauTalk++

Run `gautalkpp/train.sh` step by step. `DATA_ROOT` holds the input caches, `RUNTIME_ROOT` receives the outputs, and `WORK_ROOT` holds feature caches and third-party assets.

```bash
cd $GT/gautalkpp
export DATA_ROOT=<data> RUNTIME_ROOT=<outputs> WORK_ROOT=<work>
bash train.sh --step prepare TG_ROOT=$TG R91_ROOT=<r91> R90_ROOT=<r90>
bash train.sh --step pretrain EXCLUDE_G1=P1,P2 EXCLUDE_G2=P3,P4 EXCLUDE_G3=P5,P6
bash train.sh --step finetune PERSONS=P1,P3 PERSON_GROUP=P1=G1,P3=G2
```

`prepare` reads one checkpoint from `R91_ROOT` (`M2_PRIOR/ckpt/deltaseg_main.pt`); `R90_ROOT` is only used to build module paths. `EXCLUDE_<G>` lists the test speakers that pretraining group `G` leaves out. `PERSON_GROUP` tells which group each speaker is fine-tuned from. `bash train.sh --help` lists all variables, and `--dry_run` prints the commands without running them.

### Generate Motion and Expression

```bash
bash train.sh --step generate PERSONS=P1,P3
bash train.sh --step expr PERSONS=P1,P3
```

Streams are generated for each speaker's test spans in the split file. The outputs used for rendering are

- head motion: `$RUNTIME_ROOT/r80_noqwen/s11/gen/A/<P>/NEW_G30.npz`
- expression: `$RUNTIME_ROOT/r80_noqwen/s11/expr/A/<P>/EXPR_NEW_G30_au.npy` (AU01, AU04, AU05, AU06, AU07, AU45)

### Calibrate Pose

Map the GauTalk++ head pose to the avatar's camera. This needs the EMICA pose of the avatar's training video, saved as one npz (format in [renderer/docs/REFERENCE.md](renderer/docs/REFERENCE.md)).

```bash
python $GT/renderer/drive/fit_pose_map.py --tg_data $TG/data/<ID> --emica <emica>/<ID>.npz --out calib/<ID>_pose_map.npz
```

### Render

```bash
python $GT/renderer/drive/stream_to_tg.py \
    --tg_root $TG --tg_data $TG/data/<ID> --tg_model $TG/output/<ID> \
    --pose_map calib/<ID>_pose_map.npz \
    --motion $RUNTIME_ROOT/r80_noqwen/s11/gen/A/<P>/NEW_G30.npz \
    --expr $RUNTIME_ROOT/r80_noqwen/s11/expr/A/<P>/EXPR_NEW_G30_au.npy \
    --wav <recording>.wav --wav_start <seconds> --span 0 \
    --out out/<P>_span0.mp4
```

`--wav_start` is the time of the span's first frame in `--wav`: `a / 25`, with `a` from `spans[<span>]` in `NEW_G30.json`. The neck fix (`--neck on`, default) bends the neck of the static torso image to follow the rendered jaw. `--translation median` (default) keeps the head at the avatar's median position; `generated` uses the generated translation.

### Readouts (Optional)

```bash
bash train.sh --step read PERSONS=P1,P3
```

This compares the generated and real streams and writes json files to `$RUNTIME_ROOT/r80_noqwen/s11/read/`. The fields are explained in [gautalkpp/docs/REFERENCE.md](gautalkpp/docs/REFERENCE.md).

## Important Notice

- This code is for non-commercial research and education only. See [LICENSE](LICENSE).
- TalkingGaussian, its submodules, the third-party tools and the datasets are not part of this repository. Their own licenses apply.
- Do not use this code to make misleading videos of real people.

## Acknowledgement

Rendering uses [TalkingGaussian](https://github.com/Fictionarry/TalkingGaussian), built on [gaussian-splatting](https://github.com/graphdeco-inria/gaussian-splatting). Head pose comes from [EMICA](https://github.com/radekd91/inferno) with [FLAME](https://flame.is.tue.mpg.de/), AUs from [OpenFace](https://github.com/TadasBaltrusaitis/OpenFace), speech features from [HuBERT](https://github.com/facebookresearch/fairseq/tree/main/examples/hubert), word timestamps from [WhisperX](https://github.com/m-bain/whisperX), teeth masks from [EasyPortrait](https://github.com/hukenovs/easyportrait) and neck landmarks from [face_alignment](https://github.com/1adrianb/face-alignment). Training data come from [HDTF](https://github.com/MRzzm/HDTF) and [BEAT](https://github.com/PantoMatrix/PantoMatrix). Thanks for these great projects!
