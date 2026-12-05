# Qwen4-35B-A3B EXL3 on one 24 GB card

Serves [`vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw`](https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw) (default for 24 GB cards at full 262,144 context with Q4 KV) or the [4.65 bpw pack](https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw) (reduced context on 24 GB) through TabbyAPI on the [ExLlamaV3 fork](https://github.com/vcruz305/exllamav3), with speculative decode from the pack's built-in MTP head and the unquantized BF16 hashed n-gram table streamed from NVMe (0 GPU VRAM; or held in host RAM on 64 GB+ RAM desktops via `EXL3_NGRAM_STREAM=0`).

Status: direct-engine `exllamav3` 262,144-token Q4 KV fit and decode measured on RTX 4090 (24,564 MiB); full TabbyAPI single-stream, long-prompt, and concurrency sweep pending on this host.

## Quick start

Needs a 24 GB NVIDIA card with nothing else heavy on it, Python 3.10+, `git`, `g++`, and the CUDA 12.8 toolkit at `/usr/local/cuda-12.8` (with `bin/nvcc`). About 12 GB free under `RECIPE_HOME`, and about 58 GiB free under `MODELS_DIR` for the 3.27 bpw pack with its 38.15 GiB unquantized BF16 n-gram table. Run from this folder:

```bash
bash scripts/run.sh     # setup, download + verify, serve, wait for the endpoint, smoke test
```

Pick the pack, drafting mode, and n-gram residency with variables:

```bash
EXL3_NGRAM_STREAM=0 bash scripts/run.sh    # hold the 38.15 GiB BF16 n-gram table in host RAM (64 GB+ RAM hosts)
DRAFT=off bash scripts/run.sh              # target only, no built-in MTP drafting
QUANT=4.65bpw bash scripts/run.sh          # 4.65 bpw pack (defaults to MAX_SEQ_LEN=65536 Q4 KV on 24 GB)
RUN_BENCH=1 bash scripts/run.sh            # also runs bench.py (and bench_concurrency.py with MAX_BATCH_SIZE>=4)
```

Or stage by stage:

```bash
bash scripts/setup.sh                  # venv, fork and TabbyAPI at pinned commits, CUDA extension build
bash scripts/download_and_verify.sh    # pinned pack download, then sha256sum -c for every payload file
bash scripts/serve.sh                  # starts detached
bash scripts/guard.sh watch            # returns MILESTONE=SERVE_UP when this server serves the pack
bash scripts/smoke.sh                  # one chat request, must print SMOKE PASS
python3 scripts/bench.py               # single stream
python3 scripts/bench_concurrency.py --n 4   # needs MAX_BATCH_SIZE=4 or more
```

The API is OpenAI-compatible at `http://127.0.0.1:8000/v1`. On WSL, if Windows already holds `127.0.0.1:8000`, run with `HOST=127.0.0.2`.

Everything installs under `RECIPE_HOME` (default `~/qwen4-exl3`). Packs go to `MODELS_DIR` (default `~/models`).

## Settings

| Setting | Default | Note |
|---|---|---|
| `QUANT` | `3.27bpw` | default on 24 GB cards (fits full 262,144 context with Q4 KV); `4.65bpw` is supported at reduced context |
| `DRAFT` | `mtp` | built-in MTP head (`draft_mode: mtp`), or `off` |
| `MAX_SEQ_LEN` / `CACHE_SIZE` | `262144` (3.27bpw) / `65536` (4.65bpw) | Q4 KV across 10 QSA + 1 MTP layer is ~6,195 B/token (~1.51 GiB at 262K) |
| `CACHE_MODE` | `Q4` | fits full 262,144 context on 24 GB with ~5.8 GiB VRAM headroom |
| `MAX_BATCH_SIZE` | `1` | single-stream figures are taken at 1; use 4 for concurrency runs |
| `CHUNK_SIZE` | `2048` | prefill chunk |
| `TEMPERATURE` | `0.7` | fallback for requests that send no temperature |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | use `HOST=127.0.0.2` when a WSL relay holds `127.0.0.1:PORT` |

`scripts/env.sh` holds the pins and these defaults. `DRY_RUN=1 bash scripts/serve.sh` prints the config without starting anything.

| Variable | Value | What it does |
|---|---|---|
| `TORCH_CUDA_ARCH_LIST` | `8.9+PTX` | extension build target for sm_89. Changing it after the first build forces a full rebuild |
| `CUDA_HOME` | `/usr/local/cuda-12.8` | pinned toolkit; setup refuses if `nvcc` resolves elsewhere |
| `EXL3_MOE_ROW` | `1` | device-only one-row SiLU MoE path for single-row decode |
| `EXL3_MOE_COOP_MIXEDK` | `1` | sync-free CoopMK kernel path for multi-row / MTP verify |
| `EXL3_NGRAM_STREAM` | `1` | streams the 38.15 GiB unquantized BF16 n-gram table from NVMe (`0` holds in host RAM on 64 GB+ RAM hosts) |
| `EXL3_NGRAM_LOCK` | `0` | set `1` to `mlock()` n-gram pages (needs `RLIMIT_MEMLOCK` >= 40 GiB) |

## Measured speed

### Direct-engine verification (RTX 4090, 24,564 MiB, `MAX_SEQ_LEN=262144`, Q4 KV, draft off)

| Pack | N-gram mode | Load | Peak VRAM (alloc / reserved) | Prefill (512t) | Decode (128t) |
|---|---|---|---|---|---|
| 3.27 bpw | disk (`EXL3_NGRAM_STREAM=1`, K=5 baseline) | 20.9 s | 18.16 / 18.22 GiB (`5.78 GiB` free) | 756.9 tok/s | 52.30 tok/s |
| 3.27 bpw | RAM (`EXL3_NGRAM_STREAM=0`, K=5 baseline) | 47.4 s | 18.19 / 18.32 GiB (`5.68 GiB` free) | 652.8 tok/s | 52.06 tok/s |

### TabbyAPI single stream, long prompts, and concurrency

Pending full TabbyAPI `bench.py` + `bench_concurrency.py` run on RTX 4090 with the unquantized BF16 n-gram table and `draft_mode: mtp`.

## Known limits

- **TabbyAPI benchmarks on RTX 4090 are pending** (direct-engine 262,144 Q4 KV load/prefill/decode verified above; TabbyAPI tables will be filled in after running `bench.py` and `bench_concurrency.py` on this card).
- **Disk space on WSL2:** ensure the WSL2 virtual disk (`ext4.vhdx`) and underlying Windows host drive have at least ~70 GiB free before downloading a pack with the 38.15 GiB unquantized BF16 n-gram table.
- **Whole-token CUDA graph capture is not implemented for `qwen4_moe`.**
- **Not measured:** image input, tool-call parsing, JSON-schema or grammar-constrained output.

## Do not

- `pip install exllamav3` or use a stock wheel. `Qwen4MoeForConditionalGeneration` and the `row_dim=128` n-gram / fused sigmoid GDN / one-row SiLU MoE paths exist only in the pinned fork commit.
- Install TabbyAPI's GPU extras. They replace torch and the fork.
- Set `draft_mode: model`. Qwen4-35B-A3B uses its in-pack MTP head (`draft_mode: mtp`).
- Stop the server with `fuser -k` or `pkill`. Use `bash scripts/guard.sh stop`, which signals only the PID this recipe wrote.

## Runtime identity

| Component | Pin |
|---|---|
| Target packs | `vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw` @ `634a808a77c81b984a513bc2d8d42b07b37dfb76` (default) and `vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw` @ `439827025e0040aeba4bdab40dc3c1bb4892e5e2` |
| ExLlamaV3 fork | [`vcruz305/exllamav3`](https://github.com/vcruz305/exllamav3) @ `d526234122f18f54228aaac092c7f57ea9ed243d` |
| TabbyAPI | [`vcruz305/tabbyAPI`](https://github.com/vcruz305/tabbyAPI) @ `a2898191eed710b55066d699ce829a976b4b3272` |
| PyTorch and CUDA | torch 2.10.0 (`cu128` wheels), CUDA 12.8 toolkit, `TORCH_CUDA_ARCH_LIST=8.9+PTX` |
| Host | Ubuntu 22.04.5 LTS under WSL2, Python 3.10.12, NVIDIA GeForce RTX 4090 (24,564 MiB) |

## Cards tested on

| Card | Memory | Status |
|---|---|---|
| NVIDIA RTX 4090 | 24 GB (24,564 MiB reported) | Direct-engine 262K Q4 KV verified; TabbyAPI matrix pending |

Nothing else has been verified with these scripts.

## Layout

| Path | What |
|---|---|
| `scripts/env.sh` | pins, paths, settings, speed variables, `verify_runtime()` |
| `scripts/setup.sh` | venv, torch pin, fork and TabbyAPI at pinned commits, extension build; `--check` verifies an install |
| `scripts/download_and_verify.sh` | pinned downloads from Hugging Face, `sha256sum -c` against the `SHA256SUMS.*` files; `--all`, `DRY_RUN=1` |
| `scripts/serve.sh` | writes the TabbyAPI config and starts it detached; `DRY_RUN=1` prints it |
| `scripts/guard.sh` | `status`, `watch` (serving this pack, by PID and model name), `stop` (its own PID only) |
| `scripts/smoke.sh` | one chat request that must answer cleanly |
| `scripts/run.sh` | all stages in order, optional benchmarks |
| `scripts/bench.py` | single-stream speed: client and server rates |
| `scripts/bench_concurrency.py` | N concurrent streams |
| `SHA256SUMS.3.27bpw`, `SHA256SUMS.4.65bpw` | checksums of every payload file, relative to the models directory |
