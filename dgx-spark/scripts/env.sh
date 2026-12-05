#!/usr/bin/env bash
# Pins, paths and settings for the Qwen4-35B-A3B EXL3 recipe, DGX Spark folder.
# Sourced by every script. Installs nothing. Override any value by exporting it before a script runs.
#
#   QUANT=4.65bpw|3.27bpw     target pack (default 4.65bpw)
#   DRAFT=dflash2|mtp|off     DFlash2 7-token drafter (default), built-in MTP head, or no drafting
#   SPARSE_DRAFT_HEAD=32768   dynamic sparse draft vocab columns for DFlash2 (0 = full 248K head)
#   EXL3_NGRAM_STREAM=0|1     0 holds the unquantized BF16 n-gram table in RAM (default on 121 GiB Spark);
#                             1 streams it from disk
#
# Pack revisions are immutable pins. The SHA256SUMS files decide what the files must be.

# --- runtime pins -----------------------------------------------------------------------------
# ExLlamaV3 fork: Qwen4MoeForConditionalGeneration, row_dim=128 n-gram, fused sigmoid GDN norm,
# one-row SiLU MoE, CoopMK on sm_80+, Qwen4Moe DFlash2 attn_input taps, QSA zero-sync, and tokenizer-compat.
export EXL3_REPO="${EXL3_REPO:-https://github.com/vcruz305/exllamav3.git}"
export EXL3_REF="${EXL3_REF:-63dc3d4651be74e84aceb502aa50ea44a39c2899}"
# TabbyAPI fork, pinned commit (supports draft_mode: model/mtp, sparse_draft_head, and exllamav3 backend).
export TABBY_REPO="${TABBY_REPO:-https://github.com/vcruz305/tabbyAPI.git}"
export TABBY_REF="${TABBY_REF:-a2898191eed710b55066d699ce829a976b4b3272}"
# PyTorch row for this folder: aarch64 host, CUDA 13.0 toolkit, sm_121 (GB10).
export TORCH_SPEC="${TORCH_SPEC:-torch==2.13.0}"
export TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
export CUDA_TAG="13.0"

# --- packs ------------------------------------------------------------------------------------
export QUANT="${QUANT:-4.65bpw}"
export DRAFT="${DRAFT:-dflash2}"
export SPARSE_DRAFT_HEAD="${SPARSE_DRAFT_HEAD:-32768}"

export DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
export DRAFT_REV="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
export DRAFT_NAME="Qwen4-35B-A3B-Dflash2"
export SUMS_DRAFT="SHA256SUMS.dflash2"

# select_quant <4.65bpw|3.27bpw>: sets the target pack's repo, pinned revision, local name and checksum file.
select_quant() {
  case "$1" in
    4.65bpw) PACK_REPO=vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw
             PACK_REV=439827025e0040aeba4bdab40dc3c1bb4892e5e2 ;;
    3.27bpw) PACK_REPO=vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw
             PACK_REV=634a808a77c81b984a513bc2d8d42b07b37dfb76 ;;
    *) echo "bad QUANT=$1 (4.65bpw or 3.27bpw)" >&2; return 1 ;;
  esac
  PACK_NAME="Qwen4-35B-A3B-SAGE-REXL3-$1"
  SUMS_PACK="SHA256SUMS.$1"
  export PACK_REPO PACK_REV PACK_NAME SUMS_PACK
}
select_quant "$QUANT" || { echo "bad QUANT=$QUANT" >&2; exit 1; }

case "$DRAFT" in
  dflash2|mtp|off) ;;
  *) echo "bad DRAFT=$DRAFT (dflash2, mtp or off)" >&2; exit 1 ;;
esac
export DRAFT

# --- paths ------------------------------------------------------------------------------------
_RECIPE_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
export RECIPE_ROOT="${RECIPE_ROOT:-$_RECIPE_ROOT}"
export RECIPE_HOME="${RECIPE_HOME:-$HOME/qwen4-exl3}"        # venv, fork, TabbyAPI, run directory
export MODELS_DIR="${MODELS_DIR:-$HOME/models}"              # each pack is a directory directly under this
export MODEL_DIR="${MODEL_DIR:-$MODELS_DIR/$PACK_NAME}"      # the selected target pack
export DRAFT_DIR="${DRAFT_DIR:-$MODELS_DIR/$DRAFT_NAME}"     # DFlash2 drafter directory (used when DRAFT=dflash2)
export VENV="$RECIPE_HOME/.venv"
export PY="$VENV/bin/python"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$RECIPE_HOME/torch_ext}"
export RUN_DIR="$RECIPE_HOME/run"

# --- CUDA toolchain ---------------------------------------------------------------------------
# No fallback to /usr/local/cuda: it can point at another release. The first import builds the
# extension for the arch list in effect; changing TORCH_CUDA_ARCH_LIST later forces a full rebuild.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-13.0}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-12.1a}"
# CUDA first, so an older system nvcc never shadows the pinned toolkit.
export PATH="$CUDA_HOME/bin:$VENV/bin:$PATH"
unset PYTHONPATH   # tool shells sometimes export one for another environment

# --- serve settings ---------------------------------------------------------------------------
export HOST="${HOST:-127.0.0.1}"                             # 127.0.0.2 if 127.0.0.1:PORT is already taken
export PORT="${PORT:-8000}"
# Per-request context. FP16 KV across 10 QSA + 1 MTP layer is 22,528 B/tok (~5.50 GiB at 262,144).
export MAX_SEQ_LEN="${MAX_SEQ_LEN:-262144}"
export CACHE_SIZE="${CACHE_SIZE:-$MAX_SEQ_LEN}"              # KV pool: multiple of 256, >= MAX_SEQ_LEN
export CACHE_MODE="${CACHE_MODE:-FP16}"                      # FP16 default on 121 GiB Spark; Q8/Q4 supported
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-1}"                 # concurrent streams
export CHUNK_SIZE="${CHUNK_SIZE:-2048}"
# Sampling temperature used only when a client sends none. Client values always win.
export TEMPERATURE="${TEMPERATURE:-0.7}"

# --- Qwen4-35B-A3B speed settings (measured winner on DGX Spark) ------------------------------
export EXL3_MOE_ROW="${EXL3_MOE_ROW:-1}"                     # device-only one-row SiLU MoE (1-row decode)
export EXL3_MOE_COOP_MIXEDK="${EXL3_MOE_COOP_MIXEDK:-1}"     # sync-free CoopMK for multi-row / MTP verify
export EXL3_NGRAM_STREAM="${EXL3_NGRAM_STREAM:-0}"           # 0 holds BF16 n-gram table in RAM; 1 streams from disk
export EXL3_NGRAM_LOCK="${EXL3_NGRAM_LOCK:-0}"               # 1 mlock()s the table (needs RLIMIT_MEMLOCK >= 40 GiB)
# shellcheck disable=SC2034  # read by serve.sh
QWEN4_KNOBS=(EXL3_MOE_ROW EXL3_MOE_COOP_MIXEDK EXL3_NGRAM_STREAM EXL3_NGRAM_LOCK)

# Curl for the server's API. The bearer header is added only when TABBY_API_KEY is set, and is never printed.
api_curl() {
  if [[ -n "${TABBY_API_KEY:-}" ]]; then curl -H "Authorization: Bearer $TABBY_API_KEY" "$@"; else curl "$@"; fi
}

# verify_runtime: the install is the pinned fork, the compiled extension loads, the Qwen4Moe
# architecture is registered, and the environment matches the pinned CUDA toolkit.
verify_runtime() {
  "$PY" - <<'PY'
import importlib.machinery, os, shutil, sys
import exllamav3, torch
from importlib.metadata import version
home = os.path.realpath(os.environ["RECIPE_HOME"])
venv = os.path.realpath(os.environ["VENV"])
problems = []

# 1. Package and compiled extension come from the pinned fork, not a stock wheel.
where = os.path.realpath(exllamav3.__file__)
if not where.startswith(home + os.sep):
    problems.append(f"exllamav3 imported from {where}, not from {home} (stock wheel or another venv?)")
ext = None
try:
    from exllamav3.ext import exllamav3_ext as ext
except Exception as e:
    problems.append(f"exllamav3.ext.exllamav3_ext does not import: {type(e).__name__}: {e}")
if ext is not None:
    ext_file = getattr(ext, "__file__", "") or ""
    if not any(ext_file.endswith(s) for s in importlib.machinery.EXTENSION_SUFFIXES):
        problems.append("exllamav3_ext is not a compiled extension file (the build did not run)")
    for sym in ("CoopMK", "MoeRow", "ngram_dequant", "gated_rms_norm"):
        if not hasattr(ext, sym):
            problems.append(f"exllamav3_ext lacks {sym}: not the Qwen4 fork build")

# 2. Qwen4Moe architecture, vision type, and tokenizer-compat support.
try:
    from exllamav3.architecture.architectures import get_architectures
    from exllamav3.architecture.qwen4_moe import Qwen4MoeConfig, Qwen4MoeModel
    import exllamav3.architecture.qwen3_vl as q3vl
    if Qwen4MoeConfig.arch_string != "Qwen4MoeForConditionalGeneration":
        problems.append(f"Qwen4MoeConfig.arch_string is {Qwen4MoeConfig.arch_string!r}")
    entry = get_architectures().get("Qwen4MoeForConditionalGeneration")
    arch_cls = entry.get("model_class") if isinstance(entry, dict) else entry
    if arch_cls is not Qwen4MoeModel:
        problems.append("Qwen4MoeForConditionalGeneration is not registered in the architecture table")
    with open(q3vl.__file__, encoding="utf-8") as f:
        if "qwen4_moe_vision" not in f.read():
            problems.append("qwen3_vl.py does not allow vision_config->model_type='qwen4_moe_vision'")
except Exception as e:
    problems.append(f"architecture import failed: {type(e).__name__}: {e}")

# 3. Toolchain and CUDA checks.
ninja = shutil.which("ninja")
if not ninja or not os.path.realpath(ninja).startswith(venv + os.sep):
    problems.append(f"ninja resolves to {ninja!r}, expected inside {venv}/bin")
if not torch.cuda.is_available():
    problems.append("torch reports no CUDA device")
want = os.environ.get("CUDA_TAG", "")
if want and torch.version.cuda != want:
    problems.append(f"torch was built for CUDA {torch.version.cuda}, expected {want}")

if problems:
    print("RUNTIME CHECK FAIL")
    for p in problems:
        print(" -", p)
    sys.exit(1)
print(f"RUNTIME CHECK PASS: exllamav3 {version('exllamav3')} at {where}, torch {torch.__version__} "
      f"(CUDA {torch.version.cuda}), extension {os.path.basename(ext.__file__)}")
PY
}
