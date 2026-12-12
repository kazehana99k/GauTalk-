# GauTalk++: Motion and Expression Generation

**English** | [中文](README_zh.md)

This directory trains the GauTalk++ models and generates head-motion and expression parameter streams. To render them as video, see the [top-level README](../README.md).

The programs start from preprocessed caches: HuBERT speech features, word timestamps, EMICA head pose and OpenFace AU intensities. Programs that build these caches from raw video are not included. All inputs, program options and readout fields are listed in [docs/REFERENCE.md](docs/REFERENCE.md).

## Installation

```bash
conda create -n gautalk python=3.11
conda activate gautalk
pip install torch                  # the build for your CUDA version
pip install -r requirements.txt
```

Run the programs with `python -I -B`. Training and generation use GPU 0; set `GPU=<n>` for another GPU or `GPU=-1` for CPU only.

## Layout

```
train.sh      pipeline script
scripts/      data preparation: context table, encoders, coarse classes, shards
s8/           reference-speaker calibration, segment library, realiser
s9/           motion-unit model training
s11/          generation and readouts
expr/         expression library, synthesis and readouts
gtlib/        library modules (gtlib/paths.py: root directories and file names)
arguments/    shared command-line option groups
docs/         reference
```

The model works on head-motion segments. A motion-unit model picks a class and a code for each segment from speech, word-class labels (marks for words in a word list, such as negations) and speaking state. A realiser turns them into continuous trajectories, using segments retrieved from the reference speaker. Expression is not trained: each segment takes one row of the speaker's own expression library, chosen by the generated segment length, brow levels and blink.

## Pipeline

`train.sh` runs the steps below. Every step needs `DATA_ROOT` (input caches), `RUNTIME_ROOT` (outputs) and `WORK_ROOT` (feature caches and third-party assets).

- `prepare`: builds the context table, encoders, coarse classes, speech embeddings and the HDTF and per-speaker shards. Needs `TG_ROOT`, `R91_ROOT` and `R90_ROOT`.
- `pretrain`: trains the reference-speaker model and the realiser, then pretrains each HDTF group. Needs `EXCLUDE_<G>` for every group, or `--no_exclude`.
- `finetune`: fine-tunes each speaker for 250 open-loop steps (the model is fed the real previous segments) and 250 closed-loop steps (it is fed its own generated segments). Needs `PERSONS` and `PERSON_GROUP`.
- `generate`: writes the motion streams with word-class labels on (`NEW_G30`) and nulled (`NEW_NULL`).
- `expr`: builds each speaker's expression library and writes the expression streams (CPU, no training).
- `read`: compares generated and real streams and writes json readouts (CPU).

```bash
export DATA_ROOT=<data> RUNTIME_ROOT=<outputs> WORK_ROOT=<work>
bash train.sh --step prepare TG_ROOT=<TalkingGaussian> R91_ROOT=<r91> R90_ROOT=<r90>
bash train.sh --step pretrain EXCLUDE_G1=P1,P2 EXCLUDE_G2=P3,P4 EXCLUDE_G3=P5,P6
bash train.sh --step finetune PERSONS=P1,P3 PERSON_GROUP=P1=G1,P3=G2
bash train.sh --step generate PERSONS=P1,P3
bash train.sh --step expr PERSONS=P1,P3
bash train.sh --step read PERSONS=P1,P3
```

`--step all` runs every step. `--dry_run` prints the commands, and `--help` lists all variables with their defaults.

BEAT is optional. `USE_BEAT=1 BEAT_HOLDOUT=<speakers>` prepares the BEAT data, and `ARM=B` trains with it (default `ARM=A`, without BEAT).

## Outputs

All outputs go under `<RUNTIME_ROOT>/r80_noqwen/` (called `D80` in the program help):

```
s8/ref/                        reference-speaker models, calibration, segment library, realiser
s9/pt/<G>_s<k>/                pretrained group models
s10/ft250/<ARM>/<P>_s<s>/      fine-tuned models
s11/gen/<ARM>/<P>/             motion streams NEW_G30.npz, NEW_NULL.npz (+ json)
expr/lib/                      expression libraries
s11/expr/<ARM>/<P>/            expression streams; EXPR_NEW_G30_au.npy is read by the renderer
s11/read/                      readout json
```

A motion stream holds `rot` and `tr` (`[samples, frames, 3]`, 25 fps), `off` (span boundaries) and `T` (frames per span). The renderer's expression file is `[samples, frames, 6]`: AU01, AU04, AU05, AU06, AU07, AU45.

## Running a Single Program

Each program can be run on its own:

```bash
python -I -B s11/synthesize_motion.py -h
```

The root options (`--data_root`, `--runtime_root`, `--work_root`, ...) are the same for every program and are listed at the end of each `-h`.

## License

Non-commercial research and education only, see [LICENSE](LICENSE). Third-party tools and datasets keep their own licenses.
