# Qwen4-35B-A3B EXL3 on one 24 GB card

Serves [`vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw`](https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw) (default for 24 GB cards at full **262,144** context with Q4 KV and **DFlash2** in **19.0 GiB** VRAM) or the [4.65 bpw pack](https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw) (at 32,768 Q4 KV with built-in MTP in **22.3 GiB** VRAM) through TabbyAPI on the [ExLlamaV3 fork](https://github.com/vcruz305/exllamav3), with the unquantized BF16 hashed n-gram table streamed from NVMe (0 GPU VRAM; or held in host RAM on 64 GB+ RAM desktops via `EXL3_NGRAM_STREAM=0`).

Status: measured on one RTX 4090 (24,564 MiB) through TabbyAPI: single stream (DFlash2, MTP, and draft off), long prompts up to 67,547 tokens, two and four concurrent streams, and VRAM telemetry at `MAX_SEQ_LEN=262144` (3.27 bpw) and `32768` (4.65 bpw) with Q4 KV cache.

## Quick start

Needs a 24 GB NVIDIA card with nothing else heavy on it, Python 3.10+, `git`, `g++`, and the CUDA 12.8 toolkit at `/usr/local/cuda-12.8` (with `bin/nvcc`). About 12 GB free under `RECIPE_HOME`, and about 59 GiB free under `MODELS_DIR` for the 3.27 bpw pack with its 38.15 GiB unquantized BF16 n-gram table plus the 754 MiB DFlash2 drafter. Run from this folder:

```bash
bash scripts/run.sh     # setup, download + verify, serve, wait for the endpoint, smoke test
```

Pick the pack, drafting mode, and n-gram residency with variables:

```bash
EXL3_NGRAM_STREAM=0 bash scripts/run.sh    # hold the 38.15 GiB BF16 n-gram table in host RAM (64 GB+ RAM hosts)
DRAFT=mtp bash scripts/run.sh              # built-in MTP head (no separate drafter download)
DRAFT=off bash scripts/run.sh              # target only, no speculative drafting
SPARSE_DRAFT_HEAD=0 bash scripts/run.sh    # full 248K vocab head for DFlash2 (default 32768)
QUANT=4.65bpw bash scripts/run.sh          # 4.65 bpw pack (defaults to MAX_SEQ_LEN=32768 Q4 KV + DRAFT=mtp on 24 GB)
RUN_BENCH=1 bash scripts/run.sh            # also runs bench.py (and bench_concurrency.py with MAX_BATCH_SIZE>=4)
```

Or stage by stage:

```bash
bash scripts/setup.sh                  # venv, fork and TabbyAPI at pinned commits, CUDA extension build
bash scripts/download_and_verify.sh    # pinned pack + DFlash2 download, then sha256sum -c for every payload file
bash scripts/serve.sh                  # starts detached
bash scripts/guard.sh watch            # returns MILESTONE=SERVE_UP when this server serves the pack
bash scripts/smoke.sh                  # one chat request, must print SMOKE PASS
python3 scripts/bench.py               # single stream
python3 scripts/bench_concurrency.py --n 4   # needs MAX_BATCH_SIZE=4 or more (with DRAFT=off)
```

The API is OpenAI-compatible at `http://127.0.0.1:8000/v1`. On WSL, if Windows already holds `127.0.0.1:8000`, run with `HOST=127.0.0.2`.

Everything installs under `RECIPE_HOME` (default `~/qwen4-exl3`). Packs and drafter go to `MODELS_DIR` (default `~/models`).

## Settings

| Setting | Default | Note |
|---|---|---|
| `QUANT` | `3.27bpw` | default on 24 GB cards (fits full 262,144 context + DFlash2 in 19.0 GiB); `4.65bpw` supported at 32K + MTP |
| `DRAFT` | `dflash2` (3.27bpw) / `mtp` (4.65bpw) | `dflash2` (`RadixArk/Qwen4-35B-A3B-Dflash2`), `mtp` (built-in MTP head), or `off` |
| `SPARSE_DRAFT_HEAD` | `32768` | dynamic sparse draft vocab columns for DFlash2 (verify uses full 248K head; `0` disables) |
| `MAX_SEQ_LEN` / `CACHE_SIZE` | `262144` (3.27bpw) / `32768` (4.65bpw) | Q4 KV across 10 QSA + 1 MTP layer is ~6,195 B/token (~1.51 GiB at 262K) |
| `CACHE_MODE` | `Q4` | fits full 262,144 context + DFlash2 on 24 GB with ~5.5 GiB VRAM headroom |
| `MAX_BATCH_SIZE` | `1` | single-stream figures are taken at 1; use 4 with `DRAFT=off` for concurrency runs |
| `CHUNK_SIZE` | `2048` | prefill chunk |
| `TEMPERATURE` | `0.7` | fallback for requests that send no temperature; the measured runs pass theirs |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | use `HOST=127.0.0.2` when a WSL relay holds `127.0.0.1:PORT` |

`scripts/env.sh` holds the pins and these defaults. `DRY_RUN=1 bash scripts/serve.sh` prints the config without starting anything.

| Variable | Value | What it does |
|---|---|---|
| `TORCH_CUDA_ARCH_LIST` | `8.9+PTX` | extension build target for sm_89. Changing it after the first build forces a full rebuild |
| `CUDA_HOME` | `/usr/local/cuda-12.8` | pinned toolkit; setup refuses if `nvcc` resolves elsewhere |
| `EXL3_MOE_ROW` | `1` | device-only one-row SiLU MoE path for single-row decode |
| `EXL3_MOE_COOP_MIXEDK` | `1` | sync-free CoopMK kernel path for multi-row / DFlash2 / MTP verify (8.75× faster than unified fallback on sm_89) |
| `EXL3_NGRAM_STREAM` | `1` | streams the 38.15 GiB unquantized BF16 n-gram table from NVMe (`0` holds in host RAM on 64 GB+ RAM hosts) |
| `EXL3_NGRAM_LOCK` | `0` | set `1` to `mlock()` n-gram pages (needs `RLIMIT_MEMLOCK` >= 40 GiB) |

## Measured speed

tok/s, TabbyAPI on one RTX 4090 (24,564 MiB, WSL2), Q4 KV cache, 300 new tokens, unquantized BF16 n-gram table. The "all" columns are medians of 12 requests (three short prompts, four repeats each); code and prose are medians of 4.

| Setup | Pack | Context | Draft | Temp 0, all | Temp 0, code | Temp 0, prose | Temp 1, all | Temp 1, code | Temp 1, prose |
|---|---|---|---|---|---|---|---|---|---|
| `rtx-4090/` | 3.27 bpw | 262,144 | **DFlash2** (`full head`) | **77.6** | **126.5** | 62.5 | 60.1 | **126.2** | 52.3 |
| `rtx-4090/` | 3.27 bpw | 262,144 | **DFlash2** (`sp=32768`) | **74.2** | **124.2** | **67.5** | **66.9** | 88.6 | **55.4** |
| `rtx-4090/` | 3.27 bpw | 262,144 | MTP | 63.4 | 75.1 | 54.0 | 56.2 | 75.6 | 54.5 |
| `rtx-4090/` | 3.27 bpw | 262,144 | off | 47.6 | 44.9 | 46.7 | 47.9 | 48.3 | 47.7 |
| `rtx-4090/` | 4.65 bpw | 32,768 | MTP | 62.7 | 83.2 | 60.4 | 60.2 | 73.5 | 51.8 |
| `rtx-4090/` | 4.65 bpw | 32,768 | off | 45.8 | 45.9 | 44.8 | 45.5 | 45.5 | 46.5 |

### Short prompts, TabbyAPI, single stream (tok/s)

| Pack | Draft | Temp | All (median of 12) | Code | Prose | Devops | Max | Server counter, all |
|---|---|---|---|---|---|---|---|---|
| 3.27 bpw | **DFlash2** (`full head`) | 0 | **77.6** | **126.5** | 62.5 | **77.6** | 127.5 | 75.5 |
| 3.27 bpw | **DFlash2** (`full head`) | 1 | **60.1** | **126.2** | 52.3 | 60.1 | **152.9** | 58.8 |
| 3.27 bpw | **DFlash2** (`sp=32768`) | 0 | **74.2** | **124.2** | **67.5** | 73.2 | 134.4 | 72.3 |
| 3.27 bpw | **DFlash2** (`sp=32768`) | 1 | **66.9** | 88.6 | **55.4** | **66.9** | 106.8 | 65.5 |
| 3.27 bpw | MTP | 0 | **63.4** | 75.1 | 54.0 | 63.4 | 81.0 | 61.9 |
| 3.27 bpw | MTP | 1 | **56.2** | 75.6 | 54.5 | 55.4 | 81.0 | 55.2 |
| 3.27 bpw | draft off | 0 | **47.6** | 44.9 | 46.7 | 47.8 | — | 47.2 |
| 3.27 bpw | draft off | 1 | **47.9** | 48.3 | 47.7 | 49.3 | — | 47.5 |
| 4.65 bpw (32K) | MTP | 0 | **62.7** | 83.2 | 60.4 | 62.7 | 84.5 | 61.5 |
| 4.65 bpw (32K) | MTP | 1 | **60.2** | 73.5 | 51.8 | 60.2 | 82.2 | 58.8 |
| 4.65 bpw (32K) | draft off | 0 | **45.8** | 45.9 | 44.8 | 47.0 | 48.7 | 45.4 |
| 4.65 bpw (32K) | draft off | 1 | **45.5** | 45.5 | 46.5 | 44.7 | 47.7 | 44.9 |

### Long prompts, TabbyAPI, temp 0, one request each (prefill tok/s / decode tok/s)

| Pack | Context | Draft | 5,971 tokens | 18,042 tokens | 36,359 tokens | 67,547 tokens |
|---|---|---|---|---|---|---|
| 3.27 bpw | 262,144 | **DFlash2** (`sp=32768`) | 1,809 / **102.0** | 2,227 / **112.3** | 2,264 / **108.0** | **2,365** / **99.8** |
| 3.27 bpw | 262,144 | **DFlash2** (`full head`) | 1,788 / **108.4** | 2,192 / **101.0** | 2,209 / **90.3** | 1,779 / **104.2** |
| 3.27 bpw | 262,144 | MTP | 1,178 / 71.6 | 2,034 / 70.1 | 1,913 / 77.0 | 2,128 / 73.9 |
| 3.27 bpw | 262,144 | off | 1,990 / 47.3 | 2,383 / 45.2 | **2,497** / 48.4 | 2,419 / 43.2 |
| 4.65 bpw | 32,768 | MTP | 1,951 / 71.4 | **2,482** / **77.4** | — | — |
| 4.65 bpw | 32,768 | off | 2,245 / 47.9 | 2,438 / 47.4 | — | — |

### Concurrency, TabbyAPI, `MAX_BATCH_SIZE=4`, `DRAFT=off`, temp 0, 300 tokens

Short prompts, median of 4 rounds on `3.27 bpw` at `MAX_SEQ_LEN=262144` Q4 KV.

| Pack | Draft | Streams | Total (tok/s) | Per stream (tok/s) | Peak round total (tok/s) |
|---|---|---|---|---|---|
| 3.27 bpw | off | 2 | **80.2** | 40.1 | 84.5 |
| 3.27 bpw | off | 4 | **149.7** | 38.0 | 153.5 |

### GPU VRAM and power, TabbyAPI (`nvidia-smi`, 24,564 MiB total)

| Pack | Context | Draft | Batch | Loaded VRAM (MiB) | Headroom (GiB) | Startup |
|---|---|---|---|---|---|---|
| 3.27 bpw | 262,144 Q4 | DFlash2 (`sp=32768`) | 1 | **19,040** | **5.39 GiB** | 28.6 s |
| 3.27 bpw | 262,144 Q4 | DFlash2 (`full head`) | 1 | **19,030** | **5.40 GiB** | 28.6 s |
| 3.27 bpw | 262,144 Q4 | MTP | 1 | **19,090** | **5.35 GiB** | 28.6 s |
| 3.27 bpw | 262,144 Q4 | off | 1 | **18,204** | **6.21 GiB** | 27.1 s |
| 3.27 bpw | 262,144 Q4 | off | 4 | **18,392** | **6.03 GiB** | 27.1 s |
| 4.65 bpw | 32,768 Q4 | MTP | 1 | **22,344** | **2.17 GiB** | 33.1 s |
| 4.65 bpw | 32,768 Q4 | off | 1 | **21,858** | **2.64 GiB** | 31.6 s |

## Known limits

- **Whole-token CUDA graph capture is not implemented for `qwen4_moe`.** On WSL2 (WDDM), eager Python/CUDA kernel launch overhead caps single-stream GPU power at ~65–83 W; native Linux runs faster, and multi-stream concurrency (`n=4` reaching 149.7 tok/s) or DFlash2 (reaching 126.5 tok/s code, 152.9 tok/s peak) amortizes launch latency.
- **4.65 bpw on 24 GB:** The 4.65 bpw body (21.81 GiB) fits on 24 GB at 32,768 Q4 KV with built-in MTP or draft off (`22.3 GiB` / `21.9 GiB`), leaving insufficient headroom for the separate 754 MiB DFlash2 drafter + 8-step recurrent rollback history. Use `3.27 bpw` (default) for full 262,144 context + DFlash2 on 24 GB.
- **Disk space on WSL2:** ensure the WSL2 virtual disk (`ext4.vhdx`) and underlying Windows host drive have at least ~70 GiB free before downloading a pack with the 38.15 GiB unquantized BF16 n-gram table.
- **`sparse_draft_head` warms up over requests.** On a fresh cache (`~/.cache/exllamav3/token_stats`), set `SPARSE_DRAFT_HEAD=0` if you prefer immediate full-head DFlash2 acceptance on the first prompt (on RTX 4090's 1,008 GB/s memory bus, `SPARSE_DRAFT_HEAD=0` matches or beats `32768` on cold prompts).
- **Not measured:** image input, tool-call parsing, JSON-schema or grammar-constrained output.

## Do not

- `pip install exllamav3` or use a stock wheel. `Qwen4MoeForConditionalGeneration`, DFlash2 `attn_input` taps, and the `row_dim=128` n-gram / fused sigmoid GDN / one-row SiLU MoE / `sm_80+` CoopMK paths exist only in the pinned fork commit.
- Install TabbyAPI's GPU extras. They replace torch and the fork.
- Stop the server with `fuser -k` or `pkill`. Use `bash scripts/guard.sh stop`, which signals only the PID this recipe wrote.

## Runtime identity

| Component | Pin |
|---|---|
| Target packs | `vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw` @ `634a808a77c81b984a513bc2d8d42b07b37dfb76` (default) and `vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw` @ `439827025e0040aeba4bdab40dc3c1bb4892e5e2` |
| DFlash2 drafter | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) @ `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| ExLlamaV3 fork | [`vcruz305/exllamav3`](https://github.com/vcruz305/exllamav3) @ `63dc3d4651be74e84aceb502aa50ea44a39c2899` |
| TabbyAPI | [`vcruz305/tabbyAPI`](https://github.com/vcruz305/tabbyAPI) @ `a2898191eed710b55066d699ce829a976b4b3272` |
| PyTorch and CUDA | torch 2.10.0 (`cu128` wheels), CUDA 12.8 toolkit, `TORCH_CUDA_ARCH_LIST=8.9+PTX` |
| Host | Ubuntu 22.04.5 LTS under WSL2, Python 3.10.12, NVIDIA GeForce RTX 4090 (24,564 MiB) |

## Cards tested on

| Card | Memory | Status |
|---|---|---|
| NVIDIA RTX 4090 | 24 GB (24,564 MiB reported) | TabbyAPI measured (DFlash2, MTP, draft off, long ctx, concurrency) |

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
| `SHA256SUMS.3.27bpw`, `SHA256SUMS.4.65bpw`, `SHA256SUMS.dflash2` | checksums of every payload file, relative to the models directory |
