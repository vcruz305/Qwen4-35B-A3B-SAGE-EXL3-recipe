#!/usr/bin/env bash
# Build the runtime into $RECIPE_HOME: a venv, the ExLlamaV3 fork at its pinned commit (the CUDA
# extension is compiled by the first import), and TabbyAPI base dependencies at its pinned commit.
# Touches nothing outside $RECIPE_HOME. Safe to re-run.
#   bash scripts/setup.sh           full install
#   bash scripts/setup.sh --check   verify an existing install only
set -euo pipefail
source "$(dirname -- "${BASH_SOURCE[0]}")/env.sh"

die() { echo "SETUP FAIL: $*" >&2; exit 1; }

if [[ "${1:-}" == "--check" ]]; then verify_runtime; exit; fi

# 1. CUDA toolkit: the pinned release, and the one that `nvcc` resolves to.
[[ -n "$CUDA_HOME" && -x "$CUDA_HOME/bin/nvcc" ]] || die "CUDA $CUDA_TAG toolkit not found at ${CUDA_HOME:-<unset>}. Install it, or set CUDA_HOME to a directory with bin/nvcc."
rel=$("$CUDA_HOME/bin/nvcc" --version | sed -n 's/.*release \([0-9][0-9.]*\),.*/\1/p')
[[ "$rel" == "$CUDA_TAG" ]] || die "$CUDA_HOME/bin/nvcc is release '$rel', expected $CUDA_TAG."
[[ "$(command -v nvcc)" == "$CUDA_HOME/bin/nvcc" ]] || die "nvcc resolves to $(command -v nvcc), not $CUDA_HOME/bin/nvcc. An older apt nvcc is shadowing the toolkit; fix PATH and retry."

# 2. The fork must be pinned to a full commit before anything is installed.
[[ "$EXL3_REF" =~ ^[0-9a-f]{40}$ ]] || die "EXL3_REF must be a full 40-character commit (got '$EXL3_REF')."

# 3. Host tools.
BASE_PYTHON="${BASE_PYTHON:-python3}"
command -v "$BASE_PYTHON" >/dev/null || die "python not found: $BASE_PYTHON (set BASE_PYTHON=)"
"$BASE_PYTHON" -c 'import sys; sys.exit(0 if sys.version_info >= (3, 10) else 1)' || die "Python 3.10+ required"
"$BASE_PYTHON" -c 'import venv, ensurepip' 2>/dev/null || die "python venv module missing (sudo apt install python3-venv)"
command -v git >/dev/null || die "git is required"
command -v g++ >/dev/null || die "a C++ compiler is required (sudo apt install build-essential)"
mkdir -p "$RECIPE_HOME"
free_gb=$(df -Pk "$RECIPE_HOME" | awk 'NR==2 {print int($4 / 1048576)}')
(( free_gb >= 12 )) || die "need about 12 GB free under $RECIPE_HOME, have ${free_gb} GB"

# 4. Venv and the pinned torch. pip keeps a matching install and replaces a different one.
[[ -x "$PY" ]] || "$BASE_PYTHON" -m venv "$VENV"
"$PY" -m pip install -q --upgrade pip wheel "setuptools<81"
"$PY" -m pip install -q "$TORCH_SPEC" --index-url "$TORCH_INDEX"
"$PY" -c "import torch, sys; sys.exit(0 if torch.version.cuda == '$CUDA_TAG' else 1)" || die "torch is not a CUDA $CUDA_TAG build"

# 5. Fork and TabbyAPI, detached at the pinned commits.
fetch() {  # fetch <dir> <repo> <ref>: clone once, then check out exactly <ref> (a full 40-character commit)
  local dir=$1 repo=$2 ref=$3
  [[ -d "$dir/.git" ]] || git clone -q "$repo" "$dir"
  git -C "$dir" fetch -q origin "$ref" || die "$repo does not serve commit $ref. Publish that commit, or point EXL3_REPO / TABBY_REPO at a remote that has it."
  git -C "$dir" checkout -q --detach FETCH_HEAD
  [[ "$(git -C "$dir" rev-parse HEAD)" == "$ref" ]] || die "$dir is not at $ref"
  echo "$(basename "$dir") at $(git -C "$dir" rev-parse --short HEAD)"
}
fetch "$RECIPE_HOME/exllamav3" "$EXL3_REPO" "$EXL3_REF"
fetch "$RECIPE_HOME/tabbyAPI" "$TABBY_REPO" "$TABBY_REF"

# 6. Runtime dependencies. A stock exllamav3 from PyPI must never stay installed: it lacks the Qwen4 MoE code.
"$PY" -m pip uninstall -q -y exllamav3 2>/dev/null || true
"$PY" -m pip install -q -r "$RECIPE_HOME/exllamav3/requirements.txt"
EXLLAMA_NOCOMPILE=1 "$PY" -m pip install -q --no-build-isolation --no-deps -e "$RECIPE_HOME/exllamav3"
# TabbyAPI base dependencies only. Its cu12 / GPU extras would replace torch and install a stock exllamav3.
(cd "$RECIPE_HOME/tabbyAPI" && "$PY" -m pip install -q .)
"$PY" -m pip install -q ninja uvloop hf_xet safetensors "huggingface_hub>=0.34"

# 7. Verify editable fork install and venv ninja.
[[ "$(command -v ninja)" == "$VENV/bin/ninja" ]] || die "ninja on PATH is $(command -v ninja), expected $VENV/bin/ninja"
_show="$("$PY" -m pip show exllamav3 2>/dev/null || true)"
[[ "$_show" == *"Editable project location: $RECIPE_HOME/exllamav3"* ]] || die "exllamav3 is not the editable fork install (a dependency replaced it)"

# 8. First import compiles the CUDA extension into TORCH_EXTENSIONS_DIR, then verify.
mkdir -p "$TORCH_EXTENSIONS_DIR"
echo "Compiling the CUDA extension on first import (slow the first time)..."
"$PY" -c 'import exllamav3'
verify_runtime
echo "$EXL3_REF" > "$RECIPE_HOME/.exl3_ref"
echo "$TABBY_REF" > "$RECIPE_HOME/.tabby_ref"
echo "SETUP DONE. Next: bash scripts/download_and_verify.sh"
