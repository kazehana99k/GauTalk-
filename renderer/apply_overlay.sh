#!/usr/bin/env bash
# Apply the GauTalk++ renderer patches to a TalkingGaussian checkout.
#
# usage: renderer/apply_overlay.sh --tg_root DIR [--check] [--skip_build_patches] [--force]
#
#   --tg_root DIR          TalkingGaussian clone (git clone --recursive https://github.com/Fictionarry/TalkingGaussian.git;
#                          git checkout <commit in renderer/UPSTREAM>; git submodule update --init --recursive)
#   --check                only test whether the patches apply (git apply --check); change nothing
#   --skip_build_patches   do not apply the C++17 / include patches (0003 and the two submodule patches; tested only with them applied)
#   --force                apply even if HEAD is not the commit in renderer/UPSTREAM
#
# Patches (renderer/patches/, plain git diffs against the upstream commit):
#   0001-drive-inputs.patch                         per-frame aud_id / img_id, optional torso_path, TG_PRELOAD, --frames_only, weights_only=False
#   0002-neck-torso-on-the-fly.patch                loadCamOnTheFly honours torso_path (needed by the neck fix with TG_PRELOAD=0)
#   0003-build-cxx17.patch                          gridencoder: -std=c++17 (CUDA 12 / PyTorch 2.x)
#   0004-train-load-checkpoints.patch               train_face / train_mouth / train_fuse: checkpoints load with weights_only=False
#   0005-train-empty-hair-mask.patch                train_face: skip the hair-mask terms on frames without hair pixels (else NaN)
#   0006-easyportrait-mmcv-without-ops.patch        EasyPortrait (teeth masks) imports with an mmcv built without its CUDA ops
#   sub-diff-gaussian-rasterization-cstdint.patch  submodule: #include <cstdint>
#   sub-simple-knn-cfloat.patch                    submodule: #include <cfloat>
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TG=""; CHECK=0; SKIPB=0; FORCE=0
while [ $# -gt 0 ]; do
  case "$1" in
    --tg_root) TG="$2"; shift 2;;
    --tg_root=*) TG="${1#*=}"; shift;;
    --check) CHECK=1; shift;;
    --skip_build_patches) SKIPB=1; shift;;
    --force) FORCE=1; shift;;
    -h|--help) sed -n '2,20p' "$0" | sed 's/^# \{0,1\}//'; exit 0;;
    *) echo "unknown argument: $1 (see --help)" >&2; exit 2;;
  esac
done
[ -n "$TG" ] || { echo "--tg_root is required (see --help)" >&2; exit 2; }
[ -d "$TG/.git" ] || [ -f "$TG/.git" ] || { echo "$TG is not a git checkout" >&2; exit 2; }
WANT="$(sed -n 's/^commit[[:space:]]*//p' "$HERE/UPSTREAM" | head -1)"
HAVE="$(git -C "$TG" rev-parse HEAD)"
if [ "$HAVE" != "$WANT" ]; then
  if [ $FORCE = 1 ]; then echo "warning: HEAD is $HAVE, patches were made against $WANT" >&2
  else echo "HEAD of $TG is $HAVE; expected $WANT (git -C $TG checkout $WANT, or --force)" >&2; exit 3; fi
fi
for s in submodules/diff-gaussian-rasterization submodules/simple-knn; do
  [ -f "$TG/$s/setup.py" ] || { echo "$TG/$s is empty: run git -C $TG submodule update --init --recursive" >&2; exit 3; }
done

P="$HERE/patches"
apply() {  # <repo dir> <patch>
  local dir="$1" patch="$2"
  if git -C "$dir" apply --check "$patch" 2>/dev/null; then
    if [ $CHECK = 1 ]; then echo "ok (would apply)  $(basename "$patch")"; else git -C "$dir" apply "$patch"; echo "applied           $(basename "$patch")"; fi
  elif git -C "$dir" apply --check --reverse "$patch" 2>/dev/null; then
    echo "already applied   $(basename "$patch")"
  else
    echo "FAILED            $(basename "$patch") (local changes in $dir?)" >&2; return 1
  fi
}
apply "$TG" "$P/0001-drive-inputs.patch"
apply "$TG" "$P/0002-neck-torso-on-the-fly.patch"
apply "$TG" "$P/0004-train-load-checkpoints.patch"
apply "$TG" "$P/0005-train-empty-hair-mask.patch"
apply "$TG" "$P/0006-easyportrait-mmcv-without-ops.patch"
if [ $SKIPB = 0 ]; then
  apply "$TG" "$P/0003-build-cxx17.patch"
  apply "$TG/submodules/diff-gaussian-rasterization" "$P/sub-diff-gaussian-rasterization-cstdint.patch"
  apply "$TG/submodules/simple-knn" "$P/sub-simple-knn-cfloat.patch"
fi
[ $CHECK = 1 ] || echo "done: $TG is ready; build the extensions as described in README (Rendering, step 3)"
