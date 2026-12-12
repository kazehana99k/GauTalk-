# GauTalk++ Reference: Inputs, Programs and Readouts

**English** | [中文](REFERENCE_zh.md)

This file collects the details of `gautalkpp/`. For the short guide see [README](../README.md).

> This directory is the parameter-generation part of the repository. To render the generated streams as video with TalkingGaussian, see the [top-level README](../../README.md) and the [renderer reference](../../renderer/docs/REFERENCE.md).

> This repository currently serves as a reference implementation of the method. Several preprocessed inputs must be prepared by the user (see the input table in Section 2); it cannot yet be reproduced in one step from public data alone.

This repository contains the training, generation and readout code for the head-motion and expression parameter part of GauTalk++. From speech and its word-level text, the method generates
a parameter stream of the speaker's head motion in six degrees of freedom (three rotation axes, three translation axes) and an expression parameter stream of facial action unit (AU) intensities, which can be passed to a renderer such as TalkingGaussian to produce video. The programs in this repository do not read raw audio or video directly:
their inputs are per-person shards and feature caches prepared in advance (HuBERT speech features, time-stamped ASR words, per-frame head pose obtained by tracking, etc.; see the input table in Section 2),
and the repository starts from these caches. The method has three layers, with expression attached after them:

1. **Motion-unit layer**: splits head motion into segments and, segment by segment, generates a segment class (K4 coarse class) and a discrete code from speech, word-class labels (designated words; see the table below) and speaking state;
2. **Realisation layer (realiser)**: turns classes and codes into continuous trajectories; segment details are retrieved from the segment library of the reference speaker;
3. **Personalisation**: group-wise pretraining on HDTF multi-person data, followed by 250 open-loop + 250 closed-loop fine-tuning steps for each target speaker;
4. **Expression**: no separate training. Using the per-segment conditions given by the head-motion generation, one row is retrieved from the target speaker's own expression segment library; the within-segment brow shape, the blinks and the AU04–07 curves are all taken from this row (Section 5, "Expression").

The repository contains the programs for the head-motion and expression parameter streams (AU01/02/04/05/06/07/45), not rendering. It contains code only; data, third-party tools and their weights must be prepared as described below.

### Terms used in this document and in the programs

| Term | Meaning |
|---|---|
| D80 | Root directory of this pipeline's outputs, `<runtime_root>/r80_noqwen/` (the directory name keeps the experiment number; see Section 3) |
| Reference speaker | The one reference speaker (a long single-person video) used by the segment library and the realisation layer. In the programs its value is fixed to `ref` (`--data ref`, `--query_attr_units ref` / `ref_retrieval`); the name its data uses in the data tree is given by `ref_name` of `--file_names` (default `ref`, i.e. the run directory `s8/ref/`), and the file name of its turning-point threshold file by `ref_hyst` (default `h_ref.npy`) |
| Designated words (word classes) | Word classes defined by the word list (class names in `CATS` of `s11/s11lib/common11.py`). The word-class label is one of the inputs of the motion-unit layer; semantic readouts are computed at words of these classes |
| K4 | The 4 coarse classes of segments (the motion-unit layer first generates the coarse class, then the discrete code) |
| E3 | The reference speaker's motion-unit layer model (`train_motion.py --arm E3`); `r80_k4.py` also contains a report-only comparison of the same name (agreement between the new and old K4 coarse classes); the two are unrelated |
| E4 | The legal-transition-mask check of `r80_k4.py` (report only) |
| CAL4 | The calibration file `CAL4_<arm>_….json` written by the calibration step (`s8/calibrate.py`); realiser training (`train_realiser.py fit --cal4`) reads it |
| h2set | HDTF training recording-unit table: which recording units and which segments enter pretraining (input table in Section 2) |
| Arm | The name of a set of generation or training settings, e.g. `NEW_G30` (semantics on), `NEW_NULL` (semantics nulled), `ARM=A / B` of train.sh |
| RB | The generated stream of an earlier version of the main model (reference baseline). Used as a comparison column in the readouts; this repository does not generate it, and it may be omitted |
| Gate, gate record | Checks that the programs perform at key steps (names of the form `G-XXX`), with results written as json; when a check fails, the program exits and states the reason |

## 1. Environment

- Linux, NVIDIA GPU (training and generation use GPU 0 by default; all readouts run on the CPU).
- Python 3.11, PyTorch 2.x (CUDA 12), numpy 1.26, scipy, scikit-learn, pandas, soundfile, threadpoolctl.
  Versions we tested: Python 3.11.15, torch 2.11.0+cu128, numpy 1.26.4, scipy 1.17.1, scikit-learn 1.9.0, pandas 3.0.3.
- We recommend always running with `python -I -B` (does not read user site-packages, does not write .pyc).

```bash
conda create -n gautalk python=3.11
conda activate gautalk
pip install torch numpy==1.26.4 scipy scikit-learn pandas soundfile threadpoolctl
# or install the tested versions: pip install -r requirements.txt (install torch separately for your machine's CUDA version)
```

The dependency list `requirements.txt` lists only the third-party Python packages that the repository's programs actually import, with versions taken from the environment we tested in.
It does not include the third-party tools (EMICA / FLAME, OpenFace, HuBERT, WhisperX, TalkingGaussian; see Section 2): these must be installed separately following their own instructions, and are only used when preparing the input caches.

GPU, threads and environment variables:
- GPU index: the environment variable `CUDA_VISIBLE_DEVICES`, or the program's `--gpu N`; 0 when neither is given.
- CPU only: `CUDA_VISIBLE_DEVICES=-1 RT_CPU=1` (or the program's `--device cpu`).
- Number of threads: `OMP_NUM_THREADS` or the program's `--threads N`.
- `GT_PYTHON`: the python used when library code starts a subprocess (default: the current interpreter); `GT_QWEN_PYTHON`: the python of the environment used for the sentence-vector feature step (only that step needs it).
- `GT_PATH_ALIASES='A=B;C=D'`: when the same directory has two spellings (e.g. a host path and a container mount path), the readouts replace prefix A with B before comparing paths in records (no replacement by default).

## 2. Third-party tools and data (this repository does not include their code or weights)

| Tool | What to download | What it is used to extract |
|---|---|---|
| EMICA (including the FLAME model) | EMICA code and pretrained weights, FLAME 2020 model | Per-frame head pose (rotation / translation), jaw, expression coefficients, shape code (npz) |
| OpenFace 2.x | The `FeatureExtraction` executable and models | Per-frame head pose and facial action unit intensities (csv), used for tracking checks and for expression (`_r` of AU01–07 and AU45, and `AU45_c`) |
| HuBERT | HuBERT speech pretrained model | Speech features aligned at 25 fps (the hub columns of the context) |
| WhisperX | WhisperX and its alignment model | Time-stamped words (the source of ASR words and word-class labels) |
| TalkingGaussian | Renderer code and scenes | Producing video from the generated parameter streams; some readouts read its scene files (`--tg_root`) |

Datasets: HDTF (multi-person pretraining and per-person fine-tuning), a long single-person video of one reference speaker (segment library and realisation layer), BEAT (affirmative-word windows; optional, see `USE_BEAT` in Section 4).
Please download them yourself in accordance with each dataset's license.

**This repository does not contain programs that go from raw video to the various caches.** The table below lists all inputs read by the steps: those marked "generated by this repository" are written by earlier steps, and those marked "provided externally" must be put in place beforehand
(default locations as in the table; each can be moved elsewhere with the listed parameter). Without the files marked as required among those "provided externally", the corresponding step cannot run.

| Input | Default location | Source | Read by / parameter to change it |
|---|---|---|---|
| Reference speaker segment cache (`spans.json`, `meta.pkl`, `s_*.npy`, `f_*.npy`) | `<data_root>/ob_base_r1/cache/` | Provided externally (required) | `--ref_cache` of `scripts/r80_*.py` |
| Reference speaker residual path tables (`rf.npy`, `rf_sd.npz`) | `<data_root>/sg/sgk2/resid/tables/` | Provided externally (required) | `--resid_tables` of `r80_sgk / r80_k4 / r80_es`; `--rf_sd` of `r80_b4g / r80_r40` |
| PCA of the HuBERT features (`s3_hubpca.npz`) | `<data_root>/csv/` | Provided externally (required) | `--hub_pca` of `r80_b4g / r80_r40` |
| Reference speaker normalisation reference (`ob_ref`; file name in `FILE_NAMES`) | `<data_root>/r16_pretrain/out/` | Provided externally (required) | `--ob_ref` of `r80_b4g / r80_r40` |
| Mean / standard deviation of the three segment shape quantities (`attr_stats`) | `STATS_FILE` of `gtlib/sg/p4attr.py` (inside the data tree) | Provided externally (required) | `--attr_stats` of `r80_b4g / r80_r40` |
| Reference speaker semantic components | `<data_root>/sg/p3/sem/feats/` | Provided externally (required) | `s8/prepare_ref_sem.py --part_dir` |
| Reference speaker segment duration bins and segment library features (`dur_edges.npy`, `h_ref.npy`; the file name of the latter is `ref_hyst` in `FILE_NAMES`) | `<data_root>/ob_base_r1/build/` | Provided externally (required) | Token library, calibration, realisation layer, generation, readouts (library modules) |
| Realisation layer segment example library (`exlib.npz`) | `<data_root>/sg/p3d/fix/out/` | Provided externally (required) | `train_realiser.py stats / fit`, generation (library modules) |
| Translation regression coefficients (`ref_fit.npz`) | `<data_root>/sg/p3d/diag/out/` | Provided externally (required) | Generation; `--ref_fit` of `read_s11 prepare / axes` |
| Early single-segment / joint model parameters (`s1_model.npz`, `s2_joint_model.npz`) | `<data_root>/csv/` | Provided externally (required) | `r80_b4g`, `r80_r40` (library modules) |
| Segment-level prior checkpoint (`deltaseg_main.pt`) | `<r91_root>/M2_PRIOR/ckpt/` | Provided externally (required) | `r80_b4g`, `r80_r40` (library modules); this is why prepare needs `--r91_root` |
| FLAME model (two files) | `<work_root>/EmoTaG/asset/flame/` | Provided externally (required) | `r80_b4g`, `r80_r40` |
| HuBERT feature and ASR word caches | Reference speaker: under `<work_root>/.scratch_r91/m13/`, `hub_full/<recording>.npy` (25 fps HuBERT features), `asr_snapped/<recording>.json` (time-stamped words), `wav/`; some library modules also read `<work_root>/.scratch_r91/m3/hub_m3.npz`. HDTF: `hub_full/`, `asr_snapped/` under `<runtime_root>/r30_hdtf/` (see the next row) | Provided externally (required) | Read by library modules; locations follow `--work_root`, `--runtime_root` |
| HDTF tracking units (`npz/`, `of/`, `scdet/`, `state/`, `wav/`, `events/`, `hub_full/`, `asr_snapped/`) | `<runtime_root>/r30_hdtf/` (if placed elsewhere, the environment variables `R30_D`, `R30_C`, `R30_TAGP` must also be set) | Provided externally (required) | `r80_b4g`, `r80_r40`; `read_s11 accept` also reads `asr_snapped/` |
| HDTF batch A/B identity table | `<data_root>/r30_hdtf/identity_B.json` | Provided externally (required) | `r80_b4g --identity` (`HDTF_IDENTITY` of train.sh) |
| Person split file (recording units of the 22 people, segment roles ft_tr / ft_va / test and group numbers) | `<data_root>/r40_multiid/out/SPLIT_R40.json` | Provided externally (required) | `r80_r40 --split`, `prepare_attr --split_json`, `synthesize_motion --split_file`, `--split_file` of each `read_s11` subcommand (the populations of `--persons 22 / 21` are also taken from it; these entry points pass it to `gtlib.paths.set_split_file`, and library functions read the same file through `gtlib.paths.split_file()`); `SPLIT_FILE` of train.sh |
| HDTF training recording-unit table (h2set) | `<runtime_root>/r80_noqwen/h2set/` (`NEW['h2set']` of `s8/gauhead/config.py`) | Provided externally (required; not generated by this repository, although it is under D80) | `--h2set` of the training programs with `--data hdtf30`, `prepare_beat --h2set`. Training checks that it and the shard index cover the same segments (comparing person, recording, start, length, number of segments and shard file name segment by segment, not shard md5), so it remains usable after prepare is rerun |
| HDTF three-axis shape quantity table (`hdtf_attr_v2.npz`) | `<runtime_root>/r75_axisattr/attr/` (`NEW['hdtf_attr']` of `config.py`) | Provided externally (`none` may be given to not use it) | `--hdtf_attr` of the training programs |
| Reference speaker shape quantity table directory | `<data_root>/r75_axisattr/attr/` | Provided externally (required) | `--attr_dir` of the training programs |
| Realisation layer references (`<data_root>/r10/train/ref/`, `<runtime_root>/r10/round2/ref/`, `round3/ref/`) | Data tree / runtime output tree | Provided externally (required) | Training and generation programs (library modules) |
| Sampling bounds for generation: population bounds `BOUNDS_R66.json`, per-person bounds `BOUNDS_R66_PERSON.json` | `<data_root>/r66_recipefix/out/gen_bounds/` | Provided externally (required with `--bounds own / pop`; this repository has no program that generates them) | `synthesize_motion --bounds_pop / --bounds_person` (`BOUNDS_POP`, `BOUNDS_PERSON` of train.sh). `--bounds own` requires every person to be in the per-person bounds file (the existing file contains only the 22 people of the split file) and reports an error otherwise; for other people use `BOUNDS=pop` or `none` |
| Per-person shards for the real side of the readouts (`<P>.pkl`, of which the test segments are used) | `<runtime_root>/r40_multiid/b4/` (`read_s11` default) | Provided externally, or the `D80/r40/b4` written by this repository's prepare (train.sh default) | `--real_shards` of each `read_s11` subcommand (`REAL_SHARDS` of train.sh); when a person's shard is missing, prepare prints this and does not list them, and accept reports an error |
| Injection sites `sites/<P>.json` | `<runtime_root>/r74_labelprobe/sites/` | Provided externally (used only by `axes`, `armsel`) | `read_s11 --sites_dir`; train.sh lists it only when RB streams are given (to run `axes`), and when a person's file is missing prints this and does not list them |
| Readout threshold file `S8_THRESHOLDS.json` | `<data_root>/r80_noqwen/gates/` (`THR` of `common11.py`) | Provided externally (computed on the streams of an earlier version of the model; this repository does not contain the program that generates it) | Read only by `accept` when streams of the earlier version of the model (RB) are given, and by `midchk`; `read_s11 prepare` also lists it only in these two cases |
| K4 class table and legal mask of the earlier version of the pipeline | `<data_root>/sg/p2b/coarse/codes/`, `sg/p2c_e/gates/` | Provided externally (optional) | `--old_classes`, `--old_legal_mask` of `r80_k4 build`: used only for the report-only comparisons E3 / E4; skipped with a printed note when absent |
| Encoders, centroids, sentence-vector PCA and old shard index of the earlier version of the pipeline | `<data_root>/sg/sgk2/vq/runs` etc. | Provided externally (optional) | Used only by `r80_k4 repro` and `r80_b4g --repro` (reproduction checks against old outputs); normal prepare does not read them |
| BEAT data | See `s9/prepare_beat.py -h` | Provided externally (with `USE_BEAT=1`) | `s9/prepare_beat.py` |
| OpenFace csv (one `<recording unit>.csv` per recording unit; the columns `confidence`, `success`, `AU01_r`–`AU07_r`, `AU45_r`, `AU45_c` are used) | `<runtime_root>/r30_hdtf/of/` | Provided externally (required for expr and the expression readouts) | `--of_dir` of `expr/*.py` (`OF_DIR` of train.sh) |
| Context table and normalisation reference, encoders, K4 coarse classes / centroids / legal mask, motion and speech embeddings, HDTF and per-person shards, semantic frames, per-person shape quantities | Under D80 (Section 3) | Generated by this repository (prepare) | The subsequent steps |

prepare does not require any "reproduces the old outputs" record; `r80_b4g / r80_r40` require the reproduction record written by `--repro` to have passed only when `--check_repro` is given.

## 3. Directories and root-directory parameters

All programs use the same set of root-directory parameters (taken by `gtlib/paths.py` before the program parses its own parameters, so they can be placed anywhere in the command;
the end of every program's `-h` lists this set):

| Parameter | Meaning |
|---|---|
| `--data_root DIR` | Experiment data tree: reference speaker caches, semantic components, frozen library data, shape quantity tables (see Section 2) |
| `--runtime_root DIR` | Runtime output tree: the outputs of this pipeline are under `<runtime_root>/r80_noqwen/` (hereafter D80); the HDTF tracking units are in `<runtime_root>/r30_hdtf/`. Exception: the check records of `r80_k4 / r80_es / r80_r40` are written by default to `<data_root>/r80_noqwen/gates/`, changed with `--gate_dir` (train.sh passes `GATE_DIR`, default `D80/gates`) |
| `--work_root DIR` | Work tree: feature caches (HuBERT, ASR, etc.) and third-party assets |
| `--tg_root DIR` | TalkingGaussian directory (used by some readouts; the library modules loaded by `r80_b4g`, `r80_r40` also need it) |
| `--r91_root` / `--r90_root` | Earlier experiment trees. Required by `r80_b4g`, `r80_r40` (prepare): the library modules they load build paths from these two roots, of which only `<r91_root>/M2_PRIOR/ckpt/deltaseg_main.pt` is actually read; the prepare step of train.sh requires all of `TG_ROOT`, `R91_ROOT`, `R90_ROOT` |
| `--hdtf_run_root` / `--hdtf_out_root` | Run / output roots of the staged HDTF code (needed only by programs that use `gtlib/hdtf/r30h_lib`) |
| `--file_names k=name,...` or `--file_names names.json` | File names of intermediate files (the defaults are neutral names, see `FILE_NAMES` in `gtlib/paths.py`; among them `ref_name` is the name of the reference speaker's data in the data tree and `ref_hyst` is its turning-point threshold file). Needed only when the data tree was generated with other names |

When a program uses a root directory that was not given, it exits immediately and names the missing parameter; only `-h` / `--help` given on its own needs no root directory.
Giving the same root-directory parameter twice, giving an empty value, or pointing `--file_names` to a nonexistent json all cause an exit.

Main outputs under D80 (written by the steps of Section 4; `h2set/` is not, see Section 2):

```
<runtime_root>/r80_noqwen/
  tables/            context table (142 columns, no large-language-model input), normalisation reference
  sgk2/runs/         motion / speech encoders (C_s0–8, VQ_c1_K8_s0–8)
  coarse/            K4 coarse classes, centroids, legal transition mask
  feats/             per-frame speech embeddings, per-segment motion embeddings, motion targets
  b4/AB/             HDTF shards (and the shard index one level up)
  r40/b4/<P>.pkl     per-person shards (for fine-tuning and generation)
  s8/sem/            reference speaker semantic frames
  s8/attr/           per-person three-axis shape quantities
  s8/ref/            reference speaker models (mlm/, e3/), calibration (calib/), token library (lib/), realisation layer (ld/, ref/) (REF_OUT of train.sh; directory name = ref_name of --file_names, default ref)
  s9/beat/           BEAT input shards (USE_BEAT=1)
  s9/pt/<G>_s<k>/    HDTF group pretrained models
  s10/ft250/<arm>/<P>_s<s>/   per-person fine-tuned models
  s11/gen/<arm>/<P>/  generated parameter streams (npz + json; semantics on NEW_G30, semantics off NEW_NULL)
  expr/lib/<P>.npz, <P>_au4.npz   per-person expression segment libraries (brow and blinks; AU04–07)
  s11/expr/<arm>/<P>/ expression parameter stream EXPR_NEW_G30.npz and EXPR_NEW_G30_au.npy for the renderer
  s11/read/          readout json
```

## 4. Pipeline script `train.sh`

`train.sh` chains the programs of Section 5 as prepare → pretrain → finetune → generate → expr → read; each step can also be run on its own.
It is not a one-step pipeline starting from raw video: the inputs of prepare are listed in Section 2.

```bash
bash train.sh --step pretrain DATA_ROOT=/path/data RUNTIME_ROOT=/path/runtime WORK_ROOT=/path/work \
     EXCLUDE_G1=P1,P2 EXCLUDE_G2=P3,P4 EXCLUDE_G3=P5,P6
bash train.sh --step finetune ... PERSONS=P1,P3 PERSON_GROUP=P1=G1,P3=G2
bash train.sh --dry_run --step all     # print the commands only (variables not given are shown as <VARIABLE_NAME>)
bash train.sh --help                   # list all variables, their defaults and descriptions
```

Required variables (the script reports an error and exits when one is missing):
- `DATA_ROOT`, `RUNTIME_ROOT`, `WORK_ROOT`;
- prepare: `TG_ROOT`, `R91_ROOT`, `R90_ROOT` (see Section 3);
- pretrain: `EXCLUDE_<group>` for every group in `PT_GROUPS` (default `G1 G2 G3`) (the test persons held out from that group, comma-separated; the precondition for cross-fitting).
  If every group really should use all persons, give `--no_exclude` explicitly; the training program itself, with `--data hdtf30`, also requires one of `--exclude_persons` and `--no_exclude`;
- finetune: `PERSONS` and `PERSON_GROUP` (which group's pretrained model each person is fine-tuned from; the person must be in that group's `EXCLUDE_<group>`);
- with `USE_BEAT=1`: `BEAT_HOLDOUT` (the held-out BEAT example speakers; train.sh also passes it as `--holdout` to `synthesize_beat / read_beat`; the default of both programs is the three used in the paper).

The finetune seed s starts from pretraining seed k = s − 3; when k is not in `SEEDS_PT`, the script reports an error and exits.

| Step | What it does | Inputs → outputs (variables) |
|---|---|---|
| prepare | Context table, encoders, K4 coarse classes, per-frame speech embeddings, HDTF and per-person shards, reference speaker semantic frames, per-person shape quantities; with `USE_BEAT=1` also BEAT shards and held-out targets | `DATA_ROOT`, `WORK_ROOT`, `HDTF_IDENTITY` → `D80`, `PREP_OUT`, `BEAT_OUT`, `BEAT_TARGETS` |
| pretrain | Reference speaker models (MLM → open-loop ol → s2 → closed-loop cl), calibration, token library, realisation layer; HDTF group pretraining (each group holds out `EXCLUDE_<group>`) | `PREP_OUT`, `D80` → `REF_OUT`, `PT_OUT` |
| finetune | Per-person 250 open-loop + 250 closed-loop fine-tuning steps (seed s uses pretraining seed k = s − 3) | `PT_OUT`, `D80/r40/b4` → `FT_OUT/<ARM>` |
| generate | Generates parameter streams, one with semantics on (NEW_G30) and one with semantics off (NEW_NULL); with `USE_BEAT=1` also generates the held-out BEAT speakers | `FT_OUT`, `REF_OUT/ld`, `SPLIT_FILE`, `BOUNDS_POP / BOUNDS_PERSON` (`BOUNDS`) → `GEN_OUT` |
| expr | Expression parameter streams (CPU, no training): builds the per-person expression libraries, then synthesises expression from the semantics-on generated stream NEW_G30 | `D80/r40/b4`, `OF_DIR`, `GEN_OUT`, `SPLIT_FILE` → `EXPR_LIB`, `EXPR_OUT` |
| read | Readouts (CPU), see below | `GEN_OUT`, `EXPR_OUT`, `REAL_SHARDS`, `OF_DIR`, `SPLIT_FILE` → `READ_OUT` |

`ARM=A` is the main model without BEAT; `ARM=B` adds BEAT affirmative-word windows in the two stages s2 / cl (requires `USE_BEAT=1`). With `USE_BEAT=0` (default), all BEAT steps are skipped with a printed note.

Streams used by the read step:
- `NEW_ON` / `NEW_OFF` generated by this repository (the NEW_G30 / NEW_NULL written by generate);
- the two streams of the earlier version of the model with semantics on / off, `RB_ON_TPL` / `RB_OFF_TPL` (path templates, `{P}` = person). This repository does not generate them; when they are not given, `accept` still reads all of the new model's own readouts, skips the comparison with the earlier version of the model (the `8.3` item of the output json and the RB columns of the tables, see Section 6) and prints a note; `axes` needs them and is skipped when they are not given;
- streams of public methods `METHODS_DIR/<P>/<method>.npz` (method names in `METHODS`). When not given, `accept` is run with `--no_methods`, skips the comparison with public methods and states this in the output;
  when given, all 13 methods must be present;
- `accept` reads the persons in `PERSONS` (train.sh passes `--persons "$PERSONS"`; when run on its own the default is `--persons 22` = the fixed 22 people of the split file).
  The real side takes the test segments of `REAL_SHARDS/<P>.pkl` (default: the `D80/r40/b4` written by prepare), so people outside the split file can also be read as long as they have per-person shards;
  the descriptive readouts of the 21 in-group people are done only with `--persons 22 / 21`. The `8.5` item of the output json checks whether the generation gate records are complete and passed; these gate records are written by check tools outside this repository,
  neither this repository nor train.sh generates them, and train.sh does not give `--gate_files` / `--train_gate_files`. When neither is given, `8.5` is recorded as "not run"
  (`status = not_run`, `PASS = null`): this means the item was not checked, not that the check failed; it does not count towards `hard_stop` (in this case `hard_stop` summarises only `8.1`, `8.2`, with a `hard_stop_note` explaining this).
  When gate records are given, `8.5` is checked as usual, and any missing record counts as a failure;
- with `USE_BEAT=1`, the held-out BEAT speakers are also read (`read_beat.py read`);
- expression parameter streams (`EXPR_OUT/<ARM>`): `read_expr.py intensity`; with `EXPR_CONTROLS=1` (default) also `read_expr.py frag` (needs the three control arms written by the expr step).

## 5. Programs and main parameters

Every program can be run on its own: `python -I -B <program> -h` shows all parameters; the root-directory parameters are in Section 3.

### Data preparation
| Program | Purpose | Main parameters |
|---|---|---|
| `scripts/r80_ctx.py` | Context table (hub / pa / ev_z / lex4 / presence, 142 columns) | `--qwen off` (no large-language-model columns), `--out`, `--ref_cache` |
| `scripts/r80_sgk.py` | Trains the motion / speech encoders | `--method C\|VQ`, `--cfg c1`, `--K 8`, `--seeds 0-8`, `--runs` (i.e. `--out`), `--ctx`, `--device` |
| `scripts/r80_k4.py` | K4 coarse classes, centroids, motion embeddings, legal mask | Positional argument `build` (`repro` is the reproduction check against the old tables), `--runs`, `--out`, `--feats_out`, `--gate_dir`, `--old_classes`, `--old_legal_mask` (optional comparison) |
| `scripts/r80_es.py` | Per-frame speech embeddings (GPU) | `--runs`, `--ctx`, `--feats` (the motion embeddings written by k4), `--out`, `--gate_dir`, `--device`, `--feat_cos_min` (default 0.999), `--emt_cos_min` (default 0.9999). The two checks verify that the embedding table and the encoder checkpoint come from the same training run; if the encoder was trained on another kind of device (trained in bf16 on GPU, checked on CPU), the cosine is about 0.9998, so use `--emt_cos_min 0.999` (`EMT_COS_MIN` of train.sh) |
| `scripts/r80_b4g.py` | HDTF shards | `--batch AB --identity <json> --tag AB`, `--out`, inputs (`--runs`, `--centroids`, `--ref142`, etc., see the table above), `--device`, `--check_repro` |
| `scripts/r80_r40.py` | Per-person shards | `--persons A,B` or `--all`, `--split`, `--out`, `--gate_dir`, the same input parameters as `r80_b4g`, `--device`, `--check_repro` |
| `s8/prepare_ref_sem.py` | Reference speaker semantic frames | `--part_dir`, `--spans`, `--splits 0-7`, `--out` |
| `s8/prepare_attr.py` | Per-person three-axis shape quantities | Subcommand `persons --out`; `verify` is a check |
| `s9/prepare_beat.py` | BEAT input shards | `--mode new`, `--out`, `--vq_runs`, `--centroids`, `--device` |
| `s11/beat/make_beat_targets.py` | Generation targets of the held-out BEAT speakers | `--beatfull`, `--persons`, `--check_sem_zero`, `--out` |

When output parameters such as `--out` of `scripts/r80_*.py` are not given, they write to the default locations under D80 (the directory structure above). All six programs have `--device` (`r80_ctx` and `r80_k4` compute only on the CPU and accept the parameter only for uniform commands); train.sh passes `--device cpu` when `GPU=-1`.

### Training
| Program | Purpose | Main parameters |
|---|---|---|
| `s9/train_mlm.py` | Masked pretraining of the motion-unit layer | `--data ref\|hdtf30`, `--seed`, `--runs`, `--exclude_persons` / `--no_exclude`, `--lib`, `--ref_sem`, `--sem_zero` |
| `s9/train_motion.py` | The stages of the motion-unit layer | `--stage ol\|s2\|cl\|ft_ol\|ft_cl`, `--arm E3\|PT\|FT`, `--init`, `--init_full`, `--dual_path`, `--ss_ramp`, `--beat ... --beat_holdout`, `--data person --person --person_pkl --person_attr --stats_from`, `--exclude_persons` / `--no_exclude`, `--freeze heads`, `--stop_after`, `--runs` |
| `s8/calibrate.py` | Reference speaker calibration (CAL4) | `--arm E3`, `--runs`, `--cl_tag`, `--attrs`, `--out_dir` |
| `s8/build_token_lib.py` | Segment token library | `--seed`, `--e3_runs`, `--cl_tag`, `--nd`, `--chunk_spans`, `--out` |
| `s8/train_realiser.py` | Realisation layer: `stats` (feature mean / standard deviation) and `fit` (training) | `stats --libs --out`; `fit --arm PA --seed --libs --cal4 --feat_stats --e3_runs --cl_tag --out` |

The reference value of `--data` and `--query_attr_units` is fixed to `ref` (`--query_attr_units ref_retrieval`: replaces only the retrieval); the name of the reference speaker's data in the data tree is given by `ref_name` of `--file_names`.

### Generation
| Program | Purpose | Main parameters |
|---|---|---|
| `s11/synthesize_motion.py` | Generates parameter streams | `--persons`, `--ckpt_tpl` (`{P}` person, `{s}` seed, `{k}`, `{G}`), `--seeds`, `--nd`, `--bounds own\|pop\|none`, `--bounds_pop`, `--bounds_person`, `--split_file`, `--query_attr_units`, `--ld_dir`, `--sem null`, `--inject <class>`, `--out`, `--device`, `--gpu` |
| `s11/beat/synthesize_beat.py` | Generation for the held-out BEAT speakers | `--beat_split`, `--holdout`; the parameters after `--` are those of synthesize_motion |

### Readouts (CPU)
| Program | Purpose | Main parameters |
|---|---|---|
| `s11/read_s11.py` | Main readouts: `prepare` (stream list and temporary npz), `accept`, `axes` (per axis over the six degrees of freedom), `units`, `midchk`, `armsel` | `--device cpu --threads N` (placed before the subcommand); `prepare --arm NAME=template --persons --tmp_dir --samples_out --for`; `accept/axes --arms_file --new NEW --rb RB --expect_cfg --out`; `accept/axes --persons`; `accept --no_methods`; `--split_file`, `--real_shards` of each subcommand. `accept` needs `NEW_ON / NEW_OFF`; `RB_ON / RB_OFF` may be absent (in which case the comparison with the earlier version of the model is skipped); it also needs the 13 public methods or `--no_methods`; `axes` needs four arms (see Section 4) |
| `s11/read_more.py` | Supplementary readouts: `style`, `met` (FD / FGD), `cmp20`, `classpause`, `attr87`, etc. | See `-h` of each subcommand |
| `s11/beat/read_beat.py` | BEAT affirmative-word readouts | `read --targets --arm NAME=directory --arm_role NAME=control\|beat --stream_name --persons --holdout --out` |
| `s8/read_sem80.py` | Temporary files of the semantic readouts and port checks | `prepare`, `port` |

### Expression (CPU, no training)

The expression step reads only the head-motion generated streams and the person's own data, does not change the head-motion generation, and has no trainable parameters:

1. **Own library** (`build_expr_lib.py`): each person uses only their own training segments (ft_tr). One row of the library is one segment: the retrieval key is the brow level (AU01, AU02) at the start / end of the segment and the segment length;
   the row also stores the within-segment brow residual (minus the line joining the start and end), the start frame and duration in frames of the blinks within the segment, the AU45_r waveform, and the whole-segment AU04–07 curves of the same segment.
2. **Retrieval and synthesis** (`synthesize_expr.py`): conditioned on each segment's duration, start and end brow levels, blink flag and position generated by the model, the row with the smallest normalised distance is taken from the same blink cell (with / without blink) of the person's own library;
   brow = the model's line joining start and end + that row's residual; the first blink is placed at the position given by the model, later ones follow that row's intervals and use that row's AU45_r waveform; AU04–07 take the curves of the same row, stretched to the segment length and smoothed at the joins.
   Each segment's row is selected by the conditions, not drawn at random. AU02 is used only for retrieval; the six quantities read by the renderer (AU01, AU04, AU05, AU06, AU07, AU45) are saved separately by `--export_render`.
3. **Readouts** (`read_expr.py`): parameter-level comparison, see Section 6. The three control arms written by `--controls` (SHUF: random rows of the same cell and length; XID: another person's library; CONST: the person's own median constant) are only for the `frag` readout and are not outputs of the method.

| Program | Purpose | Main parameters |
|---|---|---|
| `expr/build_expr_lib.py` | Per-person expression segment library | `--shard_dir`, `--of_dir`, `--split_file`, `--persons` (empty = everyone in the split file), `--out_dir` |
| `expr/synthesize_expr.py` | Synthesises expression parameter streams from the generated streams | `--gen_dir`, `--stream NEW_G30`, `--lib_dir`, `--shard_dir`, `--split_file`, `--persons`, `--controls`, `--export_render`, `--out_dir` |
| `expr/read_expr.py` | Expression readouts: `frag`, `intensity` | `--expr_dir`, `--stream`, `--shard_dir`, `--of_dir`, `--split_file`, `--persons`, `--nboot`, `--seed`, `--level`, `--out`; `frag --primary_level`; `intensity --arm name=template`; `--fake` first runs through the readout path (real-side values replaced by random numbers) |

Dependency: `tok_pose[:, 6:8]` and `tok_fine[:, 22:24]` of the generated stream are the brow levels at the start and end of each segment, respectively (same layout as the per-person shards).
The random seeds of the control arms and the donors of XID are defined by the index of each person after sorting everyone in the split file, so `--controls` needs the libraries of everyone; with a different population the control arms change accordingly.

### Other
- `gtlib/`: library modules for models, data and readouts (not run directly). `gtlib/paths.py` manages root directories and file names.

## 6. What is in the readout json and how to read it

The readout programs write only json (by default in `D80/s11/read/`). All intervals are 95% intervals obtained by resampling (bootstrap) over persons or recordings; `est` is the point estimate, `ci` the interval,
and `PASS` whether the criterion of that item holds (`null` = the item was skipped, with the reason in `skipped`).
"Response at words" Δ = the amount of motion at words of a class (e.g. yaw amount `yd`) minus the mean of matched ordinary-word controls; ρ = Δ(generated) / Δ(real), where 1 means the same amount as real. `8.1`–`8.5` in the key names are the numbers of the readout items, not section numbers of this document.

Output of `read_s11.py accept` (`kind = R80_S11_ACCEPT`):

| Key | Meaning |
|---|---|
| `streams` | Which streams were read: for each arm and each person, the stream file, md5 and checkpoint used |
| `new`, `rb`, `persons22`, `persons21_ingroup` | New model arm name, comparison arm name (`null` when not given), the persons read, the in-group persons |
| `8.1` | Effect of the semantic switch: the difference `T` in response at words (yaw amount `yd`) between the two streams with semantics on (`NEW_ON`) and nulled (`NEW_OFF`); `rule` is the text of the criterion |
| `8.2` | Comparison with public methods: the difference in ρ for each method `m`, ρ(new) − ρ(m) (quantities such as `yd`), with Bonferroni-corrected intervals; `population_ingroup21`, `contrast_secondary`, `symmetric_canon`, `secondary_V`, `all_methods` are descriptive-only additional readouts. `skipped` with `--no_methods` |
| `8.3` | Comparison with the earlier version of the model (RB): the differences in ρ and `T` and their lower bounds (thresholds from `S8_THRESHOLDS.json`); `skipped` when RB is not given |
| `8.4` | Motion level at ordinary words (`ordinary_words`: three columns, new model, RB, real) and too-high / too-low red flags (`red_flags`, only with RB) |
| `8.5` | Whether the generation gate records are complete and passed; "not run" when no gate records are given (`status = not_run`, `PASS = null`; see the note on the read step in Section 4) |
| `hard_stop` | Summary of `PASS` of the three items `8.1`, `8.2`, `8.5`; when `8.5` was not run, only `8.1`, `8.2` are summarised (with an additional `hard_stop_note`) |

Output of `read_expr.py` (parameter level: generated and real are compared on the frames of the same set of test segments, without rendering):

| File / key | Meaning |
|---|---|
| `EXPR_FRAG.json` (`kind = EXPR_FRAG`) | Four distances for AU04–07 and the brow: `D_dist` (Wasserstein distance between the distributions of per-frame values), `D_dyn` (difference in standard deviation within 100-frame windows), `D_vel` (distance between the distributions of per-frame differences), `D_cpl` (difference in within-window correlation between the brow and AU04–07). `arm_means` are the per-person means of the four arms; `primary.P1` = `D_dist` of FRAG − XID, `primary.P2` = `D_cpl` of FRAG − SHUF (intervals by resampling persons); `descriptive` gives each item of FRAG against the three controls; `strata` splits P1 into persons whose test segments and library come from different recordings / the same recording |
| `EXPR_INT.json` (`kind = EXPR_INT`) | `D_dist`, `D_dyn` of AU01/02/04/05/06/07 (each generated stream is compared to real separately and then averaged; `ours_pooled` is descriptive only), blink rate (`blink_rate_means`); when `--arm` is given, `paired` gives the "this stream − that stream" intervals by resampling persons and paired t intervals |

The outputs of the `read_more.py` subcommands are likewise organised as "item → `rule` / interval / `PASS` or descriptive only"; `read_beat.py read` gives the nodding readouts of the held-out BEAT speakers at affirmative-word windows.
Each json also has run-record fields (parameters, threads, root directories, md5 of input files) for review; these are not readouts.

## 7. Notes

- The json records written by the programs contain the run parameters, threads, root directories and file names used, and input file information, for review.
- Most programs refuse to overwrite existing output files; to rerun a step, use another output directory or first move the old outputs away (the three expression programs are an exception: they overwrite outputs of the same name directly).
- The expression readouts are only at the parameter level (AU intensities), without rendering; the expression library takes only the training part of the target speaker.

## 8. License

The code in this repository is released under `LICENSE`: non-commercial research and teaching use only; modifications and redistributions must retain the license text; commercial use is prohibited; provided as is, without any warranty.
Third-party components (TalkingGaussian and its renderer, FLAME, EMICA, OpenFace, HuBERT, WhisperX, etc.) and datasets (HDTF, BEAT, etc.) are not included in this repository; their own licenses apply separately.
