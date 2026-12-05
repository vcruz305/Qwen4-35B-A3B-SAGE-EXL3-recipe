#!/usr/bin/env bash
# Download the pinned Qwen4-35B-A3B pack from Hugging Face into $MODELS_DIR, then verify every
# payload file against the SHA256SUMS file.
#   bash scripts/download_and_verify.sh            target pack QUANT (default from env.sh)
#   bash scripts/download_and_verify.sh --all      both 4.65bpw and 3.27bpw target packs
#   DRY_RUN=1 bash scripts/download_and_verify.sh  print the file plan; no network, no writes
# Pins are immutable, so there is no fallback to main: a revision that does not resolve stops the run.
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

die() { echo "DOWNLOAD FAIL: $*" >&2; exit 1; }

MODE="${1:-}"
case "$MODE" in
  ""|--all) ;;
  *) die "unknown argument: $MODE (use --all)" ;;
esac
if [[ "${DRY_RUN:-0}" != 1 && ! -x "$PY" ]]; then die "run scripts/setup.sh first (it provides huggingface_hub and hf_xet)"; fi

plan_files() {
  awk -v pre="$2/" '
    { p = substr($0, index($0, "  ") + 2) }
    index(p, "/.cache/") > 0 { next }
    index(p, pre) != 1 { next }
    { print substr(p, length(pre) + 1) }' "$1"
}

verify_files() {
  local sums=$1 prefix=$2 filt n
  filt=$(mktemp "${TMPDIR:-/tmp}/verify.XXXXXX")
  awk -v pre="$prefix/" '
    { p = substr($0, index($0, "  ") + 2) }
    index(p, "/.cache/") > 0 { next }
    index(p, pre) != 1 { next }
    { print }' "$sums" > "$filt"
  n=$(wc -l < "$filt" | tr -d ' ')
  if (( n == 0 )); then rm -f "$filt"; die "no payload lines for $prefix in $(basename "$sums")"; fi
  if ( cd "$MODELS_DIR" && sha256sum -c --quiet "$filt" ); then
    echo "VERIFY PASS: $n files match $(basename "$sums") ($prefix)"
    rm -f "$filt"
  else
    rm -f "$filt"
    die "files under $MODELS_DIR differ from $(basename "$sums") ($prefix)"
  fi
}

fetch_one() {
  local repo=$1 rev=$2 local_dir=$3 sums=$4 prefix=$5 list n
  list=$(mktemp "${TMPDIR:-/tmp}/plan.XXXXXX")
  plan_files "$sums" "$prefix" > "$list"
  n=$(wc -l < "$list" | tr -d ' ')
  echo "plan: $repo @ ${rev:0:12}: $n payload files -> $local_dir"
  if [[ "${DRY_RUN:-0}" == 1 ]]; then
    sed 's/^/  /' "$list" | head -n 6
    rm -f "$list"
    return 0
  fi
  mkdir -p "$local_dir"
  HF_XET_HIGH_PERFORMANCE=1 HF_HUB_ENABLE_HF_TRANSFER=0 "$PY" - "$repo" "$rev" "$local_dir" "$list" <<'PY'
import sys
from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.utils import RevisionNotFoundError
repo, rev, local_dir, listing = sys.argv[1:5]
patterns = [line.strip() for line in open(listing) if line.strip()]
try:
    HfApi().model_info(repo, revision=rev)
except RevisionNotFoundError:
    sys.exit(f"pinned revision {rev} of {repo} does not resolve; refusing to fall back to another revision")
snapshot_download(repo_id=repo, revision=rev, local_dir=local_dir, max_workers=8, allow_patterns=patterns)
print(f"downloaded {len(patterns)} files of {repo} @ {rev[:12]} to {local_dir}")
PY
  rm -f "$list"
  verify_files "$sums" "$prefix"
}

check_disk() {
  mkdir -p "$MODELS_DIR"
  local free_gib
  free_gib=$(df -Pk "$MODELS_DIR" | awk 'NR==2 {print int($4 / 1048576)}')
  (( free_gib >= $1 )) || die "need $1 GiB free under $MODELS_DIR, have $free_gib GiB"
}

run_pack() {
  select_quant "$1" || die "bad quant $1"
  local need_gib=58
  if [[ "$1" == 4.65bpw ]]; then need_gib=64; fi
  if [[ "${DRY_RUN:-0}" != 1 ]]; then check_disk "$need_gib"; fi
  fetch_one "$PACK_REPO" "$PACK_REV" "$MODELS_DIR/$PACK_NAME" "$RECIPE_ROOT/$SUMS_PACK" "$PACK_NAME"
}

run_draft() {
  if [[ "${DRY_RUN:-0}" != 1 ]]; then check_disk 2; fi
  fetch_one "$DRAFT_REPO" "$DRAFT_REV" "$DRAFT_DIR" "$RECIPE_ROOT/$SUMS_DRAFT" "$DRAFT_NAME"
}

if [[ "$MODE" == --all ]]; then
  run_pack 4.65bpw
  run_pack 3.27bpw
  run_draft
else
  run_pack "$QUANT"
  if [[ "$DRAFT" == dflash2 ]]; then run_draft; fi
fi

echo "DOWNLOAD AND VERIFY DONE"
