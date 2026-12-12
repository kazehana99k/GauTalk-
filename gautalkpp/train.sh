#!/usr/bin/env bash
# GauTalk++ head-motion and expression pipeline: prepare -> pretrain -> finetune -> generate -> expr -> read.
#
#   bash train.sh [--step all|prepare|pretrain|finetune|generate|expr|read] [--dry_run] [--no_exclude] [VAR=value ...]
#
# Every step only chains the repository programs; each program can also be run by hand (python <prog> -h).
# Inputs and outputs of every step are directories given by the variables below (override as VAR=value on the
# command line or in the environment).  --dry_run prints the commands without running them.
#
# Variables without a default that a step needs (the step stops with a message when one is missing):
#   DATA_ROOT, RUNTIME_ROOT, WORK_ROOT                 always
#   TG_ROOT, R91_ROOT, R90_ROOT                        prepare (r80_b4g / r80_r40 import library modules that resolve paths under them;
#                                                      a file is read only from R91_ROOT: M2_PRIOR/ckpt/deltaseg_main.pt)
#   EXCLUDE_<G> for every group G in PT_GROUPS         pretrain: test persons the group leaves out, P,P,... (cross-fitting);
#                                                      --no_exclude (or NO_EXCLUDE=1) pretrains on every person instead
#   PERSONS, PERSON_GROUP                              finetune / generate / expr / read: P,P,... and P=G,P=G,... (the group that left P out)
#   BEAT_HOLDOUT                                       USE_BEAT=1: the held-out BEAT speakers, P,P,...
#   RB_ON_TPL, RB_OFF_TPL                              read: streams of the earlier model with semantics on / off ({P} = person); optional:
#                                                      without them accept skips the comparison with the earlier model and axes is skipped
#   METHODS_DIR                                        read (accept): streams of the public methods, <METHODS_DIR>/<P>/<method>.npz;
#                                                      empty = the comparison with public methods is skipped (printed)
set -euo pipefail
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)

STEP=all; DRY=0
while [ $# -gt 0 ]; do
  case $1 in
    --step) STEP=$2; shift 2;;
    --step=*) STEP=${1#--step=}; shift;;
    --dry_run|--dry-run|-n) DRY=1; shift;;
    --no_exclude) export NO_EXCLUDE=1; shift;;
    -h|--help) awk 'NR == 1 {next} /^#/ {sub(/^# ?/, ""); print; next} {exit}' "$0"; echo; echo "Variables (default in parentheses):"
               grep -E '^: "\$\{[A-Z0-9_]+:=' "$0" | sed -E 's/^: "\$\{([A-Z0-9_]+):=(.*)\}" *# */  \1 (\2): /'; exit 0;;
    *=*) export "${1%%=*}=${1#*=}"; shift;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2;;
  esac
done

# ------------------------------------------------------------------ roots and environment
[ $DRY = 1 ] && { : "${DATA_ROOT:=<DATA_ROOT>}" "${RUNTIME_ROOT:=<RUNTIME_ROOT>}" "${WORK_ROOT:=<WORK_ROOT>}"; }   # dry run: placeholders
: "${DATA_ROOT:=}"                                   # experiment tree (raw caches, frozen-library data); required
: "${RUNTIME_ROOT:=}"                                # run-product tree (all outputs of this script); required
: "${WORK_ROOT:=}"                                   # work tree (scratch caches, third-party assets); required
: "${TG_ROOT:=}"                                     # TalkingGaussian checkout; required by prepare (r80_b4g / r80_r40), otherwise optional
: "${R91_ROOT:=}"                                    # older experiment tree (M2_PRIOR/ckpt/deltaseg_main.pt); required by prepare, otherwise optional
: "${R90_ROOT:=}"                                    # second older experiment tree; required by prepare (module paths only), otherwise optional
: "${FILE_NAMES:=}"                                  # data-file names, k=name,... or a json (gtlib/paths.py FILE_NAMES); optional
: "${PY:=python -I -B}"                              # python of the environment in README.md
: "${GPU:=0}"                                        # GPU index (CUDA_VISIBLE_DEVICES); CPU only: GPU=-1
: "${THREADS:=8}"                                    # OMP threads of CPU steps
# ------------------------------------------------------------------ step directories (input of a step = output of the one before)
: "${D80:=$RUNTIME_ROOT/r80_noqwen}"                 # prepare: encoder runs, feature tables, HDTF / person shards
: "${PREP_OUT:=$D80/s8}"                             # prepare: reference-speaker semantic frames (sem/), per-person attributes (attr/)
: "${BEAT_OUT:=$D80/s9/beat}"                        # prepare (USE_BEAT=1): BEAT full input shards
: "${BEAT_TARGETS:=$D80/s11/beat/targets_new}"      # prepare (USE_BEAT=1): held-out BEAT targets
: "${REF_OUT:=$PREP_OUT/ref}"                        # pretrain: reference-speaker model (mlm/, e3/), calibration, token libraries, realiser (ld/); the programs' default location <PREP_OUT>/<ref_name> (FILE_NAMES ref_name, default ref)
: "${PT_OUT:=$D80/s9/pt}"                            # pretrain: HDTF group models <G>_s<k>/
: "${FT_OUT:=$D80/s10/ft250}"                        # finetune: per-person models <ARM>/<P>_s<s>/
: "${GEN_OUT:=$D80/s11/gen}"                         # generate: motion streams <ARM>/<P>/ (semantics on: NEW_G30, off: NEW_NULL)
: "${READ_OUT:=$D80/s11/read}"                       # read: readout json
: "${OF_DIR:=$RUNTIME_ROOT/r30_hdtf/of}"             # expr / read: OpenFace csv per recording unit (AU columns; external input)
: "${EXPR_LIB:=$D80/expr/lib}"                       # expr: per-person expression libraries <P>.npz, <P>_au4.npz
: "${EXPR_OUT:=$D80/s11/expr}"                       # expr: expression streams <ARM>/<P>/EXPR_NEW_G30.npz (+ _au.npy for the renderer)
: "${EXPR_CONTROLS:=1}"                              # expr: 1 = also write the control arms SHUF / XID / CONST (needed by the expr frag readout; libraries of all split persons)
# ------------------------------------------------------------------ experiment settings
: "${HDTF_IDENTITY:=$DATA_ROOT/r30_hdtf/identity_B.json}"   # identity table of the HDTF A/B batch (prepare, r80_b4g)
: "${SPLIT_FILE:=$DATA_ROOT/r40_multiid/out/SPLIT_R40.json}"   # person split file: units, pieces ft_tr / ft_va / test and group of each person (prepare r80_r40, generate, read)
: "${GATE_DIR:=$D80/gates}"                          # prepare: check records of r80_k4 / r80_es / r80_r40
: "${EMT_COS_MIN:=0.9999}"                           # prepare, r80_es G-EMT80 threshold; 0.999 when the encoders were trained on another kind of device (GPU vs CPU)
: "${BOUNDS:=own}"                                   # generate: sampling bounds own (per person; the person must be in BOUNDS_PERSON) | pop | none
: "${BOUNDS_POP:=$DATA_ROOT/r66_recipefix/out/gen_bounds/BOUNDS_R66.json}"          # generate: population bounds (external input)
: "${BOUNDS_PERSON:=$DATA_ROOT/r66_recipefix/out/gen_bounds/BOUNDS_R66_PERSON.json}"   # generate: per-person bounds (external input)
: "${REAL_SHARDS:=$D80/r40/b4}"                      # read: real-side per-person shards <P>.pkl (test spans); default the prepare output
: "${SEEDS_REF:=0 1 2}"                              # reference-speaker model seeds
: "${PT_GROUPS:=G1 G2 G3}"                           # HDTF pretraining groups (cross-fitting: each group leaves its test persons EXCLUDE_<G> out)
: "${NO_EXCLUDE:=0}"                                 # 1 = pretrain every group on all persons (no EXCLUDE_<G>); same as --no_exclude
: "${SEEDS_PT:=0 1 2}"                               # pretraining seeds k
: "${USE_BEAT:=0}"                                   # 1 = prepare the BEAT shards, generate and read the held-out BEAT speakers; 0 = skip every BEAT step
: "${ARM:=A}"                                        # A = without BEAT, B = with the BEAT affirmation windows (needs USE_BEAT=1)
: "${PERSONS:=}"                                     # persons to finetune / generate / read, comma separated
: "${PERSON_GROUP:=}"                                # group of each person, P=G,P=G,... (the group that left P out)
: "${SEEDS_FT:=3 4 5}"                               # finetune / generation seeds s; pretrained seed k = s - 3
: "${BEAT_HOLDOUT:=}"                                # USE_BEAT=1: held-out BEAT speakers kept out of training, comma separated
: "${BEAT_ARGS:=--beat_bs 128 --beat_w 0.1875 --beat_aff_mult 2.0}"   # ARM=B: BEAT batch size, loss weight, affirmation-window multiplier
: "${BEAT_PT_GROUP:=${PT_GROUPS%% *}}"               # USE_BEAT=1: pretraining group whose model generates the held-out BEAT speakers
: "${BEAT_PT_SEED:=${SEEDS_PT%% *}}"                 # USE_BEAT=1: its pretraining seed k (generation seed k + 3)
: "${RB_ON_TPL:=}"                                   # read: earlier-model streams, semantics on ({P} = person); empty = no earlier-model comparison, axes skipped
: "${RB_OFF_TPL:=}"                                  # read: earlier-model streams, semantics off ({P} = person)
: "${METHODS_DIR:=}"                                 # read: public-method streams <METHODS_DIR>/<P>/<method>.npz; empty = comparison skipped
: "${METHODS:=artalk ethead dualtalk difface3d joyvasa anitalker emage dpt diffsheg dawn aniportrait ditto unils kdtalker}"   # read: public-method stream names

need() { local v; for v in "$@"; do [ -n "${!v:-}" ] || { [ $DRY = 1 ] && { printf -v "$v" '<%s>' "$v"; continue; }; echo "set $v (see --help)" >&2; exit 2; }; done; }
need DATA_ROOT RUNTIME_ROOT WORK_ROOT
case $USE_BEAT in 0|1) ;; *) echo "USE_BEAT must be 0 or 1" >&2; exit 2;; esac
case $ARM in A) ;; B) [ "$USE_BEAT" = 1 ] || { echo "ARM=B trains with the BEAT windows: set USE_BEAT=1" >&2; exit 2; };; *) echo "ARM must be A or B" >&2; exit 2;; esac
roots() {   # the common root options (built at each call, so roots required by a step and set by need() are included)
  ROOTS=(--data_root "$DATA_ROOT" --runtime_root "$RUNTIME_ROOT" --work_root "$WORK_ROOT")
  [ -n "$TG_ROOT" ] && ROOTS+=(--tg_root "$TG_ROOT")
  [ -n "$R91_ROOT" ] && ROOTS+=(--r91_root "$R91_ROOT")
  [ -n "$R90_ROOT" ] && ROOTS+=(--r90_root "$R90_ROOT")
  [ -n "$FILE_NAMES" ] && ROOTS+=(--file_names "$FILE_NAMES")
  return 0; }
if [ "$GPU" = -1 ]; then export CUDA_VISIBLE_DEVICES=-1 RT_CPU=1; DEV=(--device cpu); else export CUDA_VISIBLE_DEVICES=$GPU; DEV=(); fi
export OMP_NUM_THREADS=$THREADS

run() {   # run <program relative to the repo> <args...>: the program, its args, then the common roots
  local prog=$REPO/$1; shift; roots
  if [ $DRY = 1 ]; then echo "$PY $prog $* ${ROOTS[*]}"; else echo "+ $(basename "$prog") $*" >&2; $PY "$prog" "$@" "${ROOTS[@]}"; fi
}
group_of() { local p=$1 kv; for kv in ${PERSON_GROUP//,/ }; do [ "${kv%%=*}" = "$p" ] && { echo "${kv#*=}"; return; }; done
  [ $DRY = 1 ] && { echo "<group of $p>"; return; }; echo "no group for $p in PERSON_GROUP" >&2; exit 2; }
exclude_of() { local v="EXCLUDE_$1"; echo "${!v:-}"; }
check_groups() {   # every pretraining group has its left-out persons, unless NO_EXCLUDE=1
  [ "$NO_EXCLUDE" = 1 ] && { echo "NO_EXCLUDE=1: every group is pretrained on all persons (no person is left out)" >&2; return; }
  local G; for G in $PT_GROUPS; do
    [ -n "$(exclude_of "$G")" ] && continue
    [ $DRY = 1 ] && { printf -v "EXCLUDE_$G" '<EXCLUDE_%s>' "$G"; continue; }
    echo "set EXCLUDE_$G=P,P,... (test persons left out of group $G), or pass --no_exclude" >&2; exit 2; done; }
check_person_groups() {   # each person's group is a pretraining group that left the person out
  local P G; for P in ${PERSONS//,/ }; do G=$(group_of "$P"); [ $DRY = 1 ] && continue
    case " $PT_GROUPS " in *" $G "*) ;; *) echo "$P: group $G is not in PT_GROUPS ($PT_GROUPS)" >&2; exit 2;; esac
    [ "$NO_EXCLUDE" = 1 ] && continue
    case ",$(exclude_of "$G")," in *",$P,"*) ;; *) echo "$P is finetuned from group $G but is not in EXCLUDE_$G" >&2; exit 2;; esac; done; }
beat_args() { [ "$ARM" = B ] && echo "--beat $BEAT_OUT/BEATFULL80.pkl --beat_holdout $BEAT_HOLDOUT $BEAT_ARGS" || true; }
[ "$USE_BEAT" = 1 ] && need BEAT_HOLDOUT

# ------------------------------------------------------------------ 1. data preparation
step_prepare() {
  need HDTF_IDENTITY TG_ROOT R91_ROOT R90_ROOT
  run scripts/r80_ctx.py --qwen off "${DEV[@]}"   # context tables without LLM input -> D80/tables
  run scripts/r80_sgk.py --method C --seeds 0-8 "${DEV[@]}"                 # motion / speech encoders -> D80/sgk2/runs
  run scripts/r80_sgk.py --method VQ --cfg c1 --K 8 --seeds 0-8 "${DEV[@]}"
  run scripts/r80_k4.py build --gate_dir "$GATE_DIR" "${DEV[@]}"   # coarse classes, centroids, motion embeddings, legal mask -> D80/coarse, D80/feats
  run scripts/r80_es.py --gate_dir "$GATE_DIR" --emt_cos_min "$EMT_COS_MIN" "${DEV[@]}"   # per-frame speech embeddings -> D80/feats
  run scripts/r80_b4g.py --batch AB --identity "$HDTF_IDENTITY" --tag AB "${DEV[@]}"   # HDTF shards -> D80/b4/AB
  run scripts/r80_r40.py --all --split "$SPLIT_FILE" --gate_dir "$GATE_DIR" "${DEV[@]}"   # per-person shards -> D80/r40/b4
  run s8/prepare_ref_sem.py --part_dir "$DATA_ROOT/sg/p3/sem/feats" --spans "$DATA_ROOT/ob_base_r1/cache/spans.json" \
      --splits 0-7 --out "$PREP_OUT/sem/sem_noq.npy"                         # reference-speaker semantic frames (training splits 0-7 only)
  run s8/prepare_attr.py persons --split_json "$SPLIT_FILE" --out "$PREP_OUT/attr/persons_v2.npz"      # per-person three-axis attributes
  if [ "$USE_BEAT" = 1 ]; then
    run s9/prepare_beat.py --mode new --out "$BEAT_OUT/BEATFULL80.pkl" "${DEV[@]}"   # BEAT shards with the new encoders
    run s11/beat/make_beat_targets.py --beatfull "$BEAT_OUT/BEATFULL80.pkl" --persons "$BEAT_HOLDOUT" --check_sem_zero --out "$BEAT_TARGETS"
  else echo "USE_BEAT=0: BEAT shards and targets skipped" >&2; fi
}

# ------------------------------------------------------------------ 2. pretraining (reference speaker + realiser, then HDTF groups)
step_pretrain() {
  check_groups
  local s G k E3=E3
  for s in $SEEDS_REF; do
    run s9/train_mlm.py --data ref --seed $s --lib p3l --runs "$REF_OUT/mlm" --ref_sem "$PREP_OUT/sem/sem_noq.npy" --sem_zero 17:39 "${DEV[@]}"
    run s9/train_motion.py --stage ol --dual_path --seed $s --init "$REF_OUT/mlm/MLM_s$s.pt" --runs "$REF_OUT/e3" --arm $E3 "${DEV[@]}"
    run s9/train_motion.py --stage s2 --dual_path --ss_ramp 0 --seed $s --init "$REF_OUT/e3/${E3}_ol_s$s.pt" --init_full --runs "$REF_OUT/e3" --arm $E3 "${DEV[@]}"
    run s9/train_motion.py --stage cl --seed $s --init "$REF_OUT/e3/${E3}_s2_s$s.pt" --runs "$REF_OUT/e3" --arm $E3 "${DEV[@]}"
  done
  run s8/calibrate.py --arm $E3 --runs "$REF_OUT/e3" --cl_tag cl --attrs --out_dir "$REF_OUT/calib"
  for s in $SEEDS_REF; do run s8/build_token_lib.py --seed $s --e3_runs "$REF_OUT/e3" --cl_tag cl --nd 2 --chunk_spans 120 --out "$REF_OUT/lib"; done
  run s8/train_realiser.py stats --libs "$REF_OUT/lib" --out "$REF_OUT/ref/realiser_feat_stats.npz"
  for s in $SEEDS_REF; do
    run s8/train_realiser.py fit --arm PA --seed $s --libs "$REF_OUT/lib" --cal4 "$REF_OUT/calib/CAL4_${E3}_cfg1.5_gs3_own0.json" \
        --feat_stats "$REF_OUT/ref/realiser_feat_stats.npz" --e3_runs "$REF_OUT/e3" --cl_tag cl --out "$REF_OUT/ld"
  done
  for G in $PT_GROUPS; do for k in $SEEDS_PT; do
    local O="$PT_OUT/${G}_s$k" EX=(--no_exclude); [ "$NO_EXCLUDE" = 1 ] || EX=(--exclude_persons "$(exclude_of "$G")")
    run s9/train_mlm.py --data hdtf30 --seed $k "${EX[@]}" --runs "$O" "${DEV[@]}"
    run s9/train_motion.py --data hdtf30 --seed $k "${EX[@]}" --stage ol --arm PT --dual_path --init "$O/MLM_s$k.pt" --runs "$O" "${DEV[@]}"
    run s9/train_motion.py --data hdtf30 --seed $k "${EX[@]}" --stage s2 --out_tag s2_$ARM --arm PT --dual_path --ss_ramp 0 --init "$O/PT_ol_s$k.pt" --init_full $(beat_args) --runs "$O" "${DEV[@]}"
    run s9/train_motion.py --data hdtf30 --seed $k "${EX[@]}" --stage cl --out_tag cl_$ARM --arm PT --init "$O/PT_s2_${ARM}_s$k.pt" $(beat_args) --runs "$O" "${DEV[@]}"
  done; done
}

# ------------------------------------------------------------------ 3. per-person finetuning (250 steps open loop, then closed loop)
step_finetune() {
  need PERSONS PERSON_GROUP; check_person_groups
  local P s k G O
  for s in $SEEDS_FT; do k=$((s - 3))   # finetune seed s starts from pretraining seed k = s - 3, which must have been pretrained
    case " $SEEDS_PT " in *" $k "*) ;; *) echo "finetune seed $s needs pretraining seed k = s - 3 = $k, which is not in SEEDS_PT ($SEEDS_PT)" >&2; exit 2;; esac; done
  for P in ${PERSONS//,/ }; do G=$(group_of "$P"); for s in $SEEDS_FT; do
    k=$((s - 3)); O="$FT_OUT/$ARM/${P}_s$s"; local PT="$PT_OUT/${G}_s$k/PT_cl_${ARM}_s$k"
    local COM=(--data person --person "$P" --person_pkl "$D80/r40/b4/$P.pkl" --person_attr "$PREP_OUT/attr/persons_v2.npz" --seed $s --arm FT --stats_from "$PT.json")
    run s9/train_motion.py "${COM[@]}" --stage ft_ol --out_tag ol --freeze heads --dual_path --ss_ramp 0 --init "$PT.pt" --init_full --snap_dir "$O/snap" --stop_after 250 --runs "$O" "${DEV[@]}"
    run s9/train_motion.py "${COM[@]}" --stage ft_cl --out_tag cl --freeze heads --cl_eval --init "$O/FT_ol_s$s.pt" --stop_after 250 --runs "$O" "${DEV[@]}"
  done; done
}

# ------------------------------------------------------------------ 4. generation (motion streams with semantics on and off)
step_generate() {
  need PERSONS
  local tpl="$FT_OUT/$ARM/{P}_s{s}/FT_cl_s{s}.pt" nm sm
  for nm in NEW_G30 NEW_NULL; do sm=(); [ $nm = NEW_NULL ] && sm=(--sem null)
    run s11/synthesize_motion.py --paths redirect --arm $nm "${sm[@]}" --persons "$PERSONS" --ckpt_tpl "$tpl" --ckpt_tpl_all "$tpl" --ckpt_seed_offset 0 \
        --seeds $SEEDS_FT --nd 4 --bounds "$BOUNDS" --bounds_pop "$BOUNDS_POP" --bounds_person "$BOUNDS_PERSON" --split_file "$SPLIT_FILE" \
        --query_attr_units ref --ld_dir "$REF_OUT/ld" --out "$GEN_OUT/$ARM" "${DEV[@]}"
  done
  if [ "$USE_BEAT" = 1 ]; then
    local k=$BEAT_PT_SEED
    run s11/beat/synthesize_beat.py --beat_split "$BEAT_TARGETS/SPLIT_BEAT.json" --holdout "$BEAT_HOLDOUT" -- --paths redirect --persons "$BEAT_HOLDOUT" --split_file "$BEAT_TARGETS/SPLIT_BEAT.json" \
        --person_shards "$BEAT_TARGETS" --person_attr "$BEAT_TARGETS/persons_beat.npz" --ckpt_tpl "$PT_OUT/${BEAT_PT_GROUP}_s$k/PT_cl_${ARM}_s$k.pt" --ld_dir "$REF_OUT/ld" \
        --seeds $((k + 3)) --nd 4 --bounds pop --bounds_pop "$BOUNDS_POP" --bounds_person "$BOUNDS_PERSON" --query_attr_units ref --arm PTB_G30 --out "$GEN_OUT/beat_$ARM" "${DEV[@]}"
  else echo "USE_BEAT=0: held-out BEAT generation skipped" >&2; fi
}

# ------------------------------------------------------------------ 5. expression streams (CPU; no training)
step_expr() {
  need PERSONS
  local LP=(--persons "$PERSONS") CT=(); [ "$EXPR_CONTROLS" = 1 ] && { LP=(); CT=(--controls); }   # the control arms use the libraries of every person in the split file
  run expr/build_expr_lib.py --shard_dir "$D80/r40/b4" --of_dir "$OF_DIR" --split_file "$SPLIT_FILE" "${LP[@]}" --out_dir "$EXPR_LIB"
  run expr/synthesize_expr.py --gen_dir "$GEN_OUT/$ARM" --stream NEW_G30 --lib_dir "$EXPR_LIB" --shard_dir "$D80/r40/b4" --split_file "$SPLIT_FILE" \
      --persons "$PERSONS" "${CT[@]}" --export_render --out_dir "$EXPR_OUT/$ARM"
}

# ------------------------------------------------------------------ 6. readouts (CPU)
step_read() {
  need PERSONS
  local T="$READ_OUT/tmp" m ARMS=(--arm "NEW_ON=$GEN_OUT/$ARM/{P}/NEW_G30.npz" --arm "NEW_OFF=$GEN_OUT/$ARM/{P}/NEW_NULL.npz") MX=()
  local EXP="seeds=$SEEDS_FT,nd=4,bounds=$BOUNDS,units=ref,gamma_s=3.0,gamma_a=1.5" FOR=(accept) RS=(--split_file "$SPLIT_FILE" --real_shards "$REAL_SHARDS")
  [ -n "$RB_ON_TPL" ] && [ -n "$RB_OFF_TPL" ] && { ARMS+=(--arm "RB_ON=$RB_ON_TPL" --arm "RB_OFF=$RB_OFF_TPL"); FOR+=(axes); }
  if [ -n "$METHODS_DIR" ]; then for m in $METHODS; do ARMS+=(--arm "$m=$METHODS_DIR/{P}/$m.npz"); done
  else echo "METHODS_DIR is empty: the comparison with public methods is skipped (accept --no_methods)" >&2; MX=(--no_methods); fi
  run s11/read_s11.py --device cpu --threads "$THREADS" prepare "${ARMS[@]}" "${RS[@]}" --persons "$PERSONS" --tmp_dir "$T" \
      --samples_out "$READ_OUT/SAMPLES.md5" --for "${FOR[@]}"
  [ -n "$RB_ON_TPL" ] && [ -n "$RB_OFF_TPL" ] || echo "RB_ON_TPL / RB_OFF_TPL not set: accept skips the comparison with the earlier model" >&2
  run s11/read_s11.py --device cpu --threads "$THREADS" accept --arms_file "$T/ARMS.json" "${RS[@]}" --persons "$PERSONS" --new NEW --rb RB --expect_cfg "$EXP" "${MX[@]}" --out "$READ_OUT/ACC.json"
  if [ -n "$RB_ON_TPL" ] && [ -n "$RB_OFF_TPL" ]; then
    run s11/read_s11.py --device cpu --threads "$THREADS" axes --arms_file "$T/ARMS.json" "${RS[@]}" --persons "$PERSONS" --new NEW --rb RB --expect_cfg "$EXP" --out "$READ_OUT/AXES.json"
  else echo "RB_ON_TPL / RB_OFF_TPL not set: axes needs the earlier-model streams and is skipped" >&2; fi
  if [ "$USE_BEAT" = 1 ]; then
    local role=control; [ "$ARM" = B ] && role=beat
    run s11/beat/read_beat.py read --targets "$BEAT_TARGETS" --arm "BEAT=$GEN_OUT/beat_$ARM" --arm_role "BEAT=$role" --stream_name PTB_G30 --persons "$BEAT_HOLDOUT" --holdout "$BEAT_HOLDOUT" \
        --expect_cfg "seeds=$((BEAT_PT_SEED + 3)),nd=4,bounds=pop,units=ref,gamma_s=3.0,gamma_a=1.5" --out "$READ_OUT/BEAT.json"
  else echo "USE_BEAT=0: BEAT readout skipped" >&2; fi
  local EX=(--expr_dir "$EXPR_OUT/$ARM" --stream NEW_G30 --shard_dir "$REAL_SHARDS" --of_dir "$OF_DIR" --split_file "$SPLIT_FILE" --persons "$PERSONS")
  if [ "$EXPR_CONTROLS" = 1 ]; then run expr/read_expr.py frag "${EX[@]}" --out "$READ_OUT/EXPR_FRAG.json"
  else echo "EXPR_CONTROLS=0: no control arms, expr frag readout skipped" >&2; fi
  run expr/read_expr.py intensity "${EX[@]}" --out "$READ_OUT/EXPR_INT.json"
}

case $STEP in
  all) step_prepare; step_pretrain; step_finetune; step_generate; step_expr; step_read;;
  prepare|pretrain|finetune|generate|expr|read) step_$STEP;;
  *) echo "unknown step $STEP (all|prepare|pretrain|finetune|generate|expr|read)" >&2; exit 2;;
esac
