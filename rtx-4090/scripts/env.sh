#!/usr/bin/env bash
# Pins, paths and settings for the Qwen4-35B-A3B EXL3 recipe, RTX 4090 (24 GB) folder.
# Sourced by every script. Installs nothing. Override any value by exporting it before a script runs.
#
#   QUANT=3.27bpw|4.65bpw     target pack (default 3.27bpw — fits 262,144 context + DFlash2 on 24 GB with Q4 KV)
#   DRAFT=dflash2|mtp|off     DFlash2 7-token drafter (default for 3.27bpw), built-in MTP (default for 4.65bpw), or off
#   SPARSE_DRAFT_HEAD=32768   dynamic sparse draft vocab columns for DFlash2 (0 = full 248K head)
#   EXL3_NGRAM_STREAM=1|0     1 streams the unquantized BF16 n-gram table from NVMe (default for 16-32 GB RAM);
#                             0 holds it in host RAM (recommended on 64 GB+ RAM hosts)
#
# Pack revisions are immutable pins. The SHA256SUMS files decide what the files must be.

# --- runtime pins -----------------------------------------------------------------------------
export EXL3_REPO="${EXL3_REPO:-https://github.com/vcruz305/exllamav3.git}"
export EXL3_REF="${EXL3_REF:-63dc3d4651be74e84aceb502aa50ea44a39c2899}"
export TABBY_REPO="${TABBY_REPO:-https://github.com/vcruz305/tabbyAPI.git}"
export TABBY_REF="${TABBY_REF:-a2898191eed710b55066d699ce829a976b4b3272}"
# PyTorch row for this folder: CUDA 12.8 toolkit, sm_89.
export TORCH_SPEC="${TORCH_SPEC:-torch==2.10.0}"
export TORCH_INDEX="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
export CUDA_TAG="12.8"

# --- packs ------------------------------------------------------------------------------------
export QUANT="${QUANT:-3.27bpw}"
if [[ -z "${DRAFT:-}" ]]; then
  if [[ "$QUANT" == "4.65bpw" ]]; then DRAFT=mtp; else DRAFT=dflash2; fi
fi
export DRAFT
export SPARSE_DRAFT_HEAD="${SPARSE_DRAFT_HEAD:-32768}"

export DRAFT_REPO="RadixArk/Qwen4-35B-A3B-Dflash2"
export DRAFT_REV="cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7"
export DRAFT_NAME="Qwen4-35B-A3B-Dflash2"
export SUMS_DRAFT="SHA256SUMS.dflash2"

select_quant() {
  case "$1" in
    4.65bpw) PACK_REPO=vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw
             PACK_REV=439827025e0040aeba4bdab40dc3c1bb4892e5e2 ;;
    3.27bpw) PACK_REPO=vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw
             PACK_REV=634a808a77c81b984a513bc2d8d42b07b37dfb76 ;;
    *) echo "bad QUANT=$1 (3.27bpw or 4.65bpw)" >&2; return 1 ;;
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
# No fallback to /usr/local/cuda: on WSL it can point at another release.
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.8}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.9+PTX}"
export PATH="$CUDA_HOME/bin:$VENV/bin:$PATH:/usr/lib/wsl/lib"
unset PYTHONPATH

# --- serve settings ---------------------------------------------------------------------------
export HOST="${HOST:-127.0.0.1}"                             # 127.0.0.2 when a WSL relay holds 127.0.0.1:PORT
export PORT="${PORT:-8000}"
# Per-request context. On a 24 GB card:
#   3.27bpw fits full 262,144 context with Q4 KV (~20.3 GiB VRAM with DFlash2).
#   4.65bpw fits at reduced context (default 32,768 with Q4 KV and MTP/off when QUANT=4.65bpw).
if [[ -z "${MAX_SEQ_LEN:-}" ]]; then
  if [[ "$QUANT" == "4.65bpw" ]]; then MAX_SEQ_LEN=32768; else MAX_SEQ_LEN=262144; fi
fi
export MAX_SEQ_LEN
export CACHE_SIZE="${CACHE_SIZE:-$MAX_SEQ_LEN}"              # KV pool: multiple of 256, >= MAX_SEQ_LEN
export CACHE_MODE="${CACHE_MODE:-Q4}"                        # Q4 KV fits full 262,144 context on 24 GB
export MAX_BATCH_SIZE="${MAX_BATCH_SIZE:-1}"                 # concurrent streams
export CHUNK_SIZE="${CHUNK_SIZE:-2048}"
export TEMPERATURE="${TEMPERATURE:-0.7}"

# --- Qwen4-35B-A3B speed settings (RTX 4090) --------------------------------------------------
export EXL3_MOE_ROW="${EXL3_MOE_ROW:-1}"                     # device-only one-row SiLU MoE (1-row decode)
export EXL3_MOE_COOP_MIXEDK="${EXL3_MOE_COOP_MIXEDK:-1}"     # sync-free CoopMK for multi-row / MTP verify
export EXL3_NGRAM_STREAM="${EXL3_NGRAM_STREAM:-1}"           # 1 streams BF16 n-gram from NVMe; 0 holds in host RAM (64 GB+ RAM)
export EXL3_NGRAM_LOCK="${EXL3_NGRAM_LOCK:-0}"
# shellcheck disable=SC2034  # read by serve.sh
QWEN4_KNOBS=(EXL3_MOE_ROW EXL3_MOE_COOP_MIXEDK EXL3_NGRAM_STREAM EXL3_NGRAM_LOCK)

api_curl() {
  if [[ -n "${TABBY_API_KEY:-}" ]]; then curl -H "Authorization: Bearer $TABBY_API_KEY" "$@"; else curl "$@"; fi
}

verify_runtime() {
  "$PY" - <<'PY'
import importlib.machinery, os, shutil, sys
import exllamav3, torch
from importlib.metadata import version
home = os.path.realpath(os.environ["RECIPE_HOME"])
venv = os.path.realpath(os.environ["VENV"])
problems = []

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
