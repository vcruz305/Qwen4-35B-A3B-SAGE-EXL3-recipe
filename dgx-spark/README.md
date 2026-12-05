# Qwen4-35B-A3B EXL3 on one DGX Spark

Serves [`vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw`](https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw) (or the [3.27 bpw pack](https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw)) through TabbyAPI on the [ExLlamaV3 fork](https://github.com/vcruz305/exllamav3), with speculative decoding from **`RadixArk/Qwen4-35B-A3B-Dflash2`** (default, 7-token parallel block-diffusion drafter with `sparse_draft_head=32768`) or the pack's built-in **MTP** head, and the unquantized BF16 hashed n-gram table held in unified RAM (`EXL3_NGRAM_STREAM=0`).

Status: measured on one DGX Spark (GB10, 121 GiB unified memory) through TabbyAPI: single stream (DFlash2, MTP, and draft off), long prompts up to 98,734 tokens, two and four concurrent streams, memory, and thermal telemetry at `MAX_SEQ_LEN=262144` with FP16 KV cache.

## Quick start

Needs one DGX Spark (GB10, 121 GiB unified memory), Ubuntu 24.04 on aarch64, Python 3.10+ (3.12 measured), `git`, `g++`, and the CUDA 13.0 toolkit at `/usr/local/cuda-13.0` (with `bin/nvcc`). About 12 GB free under `RECIPE_HOME`, and about 65 GiB free under `MODELS_DIR` for the 4.65 bpw pack with its unquantized BF16 n-gram table plus the 754 MiB DFlash2 drafter. Run from this folder:

```bash
bash scripts/run.sh     # setup, download + verify, serve, wait for the endpoint, smoke test
```

Pick the pack and drafting mode with variables:

```bash
QUANT=3.27bpw bash scripts/run.sh          # 3.27 bpw pack (up to 187.9 tok/s code with DFlash2)
DRAFT=mtp bash scripts/run.sh              # built-in MTP head (no separate drafter repo)
DRAFT=off bash scripts/run.sh              # target only, no speculative drafting
SPARSE_DRAFT_HEAD=0 bash scripts/run.sh    # full 248K vocab head for DFlash2 (default 32768)
EXL3_NGRAM_STREAM=1 bash scripts/run.sh    # stream the 38.15 GiB n-gram table from NVMe instead of RAM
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

The API is OpenAI-compatible at `http://127.0.0.1:8000/v1`. Clients that append `/chat/completions` themselves need the base URL **including** `/v1`.

Everything installs under `RECIPE_HOME` (default `~/qwen4-exl3`). Packs and drafter go to `MODELS_DIR` (default `~/models`).

## Settings

| Setting | Default | Note |
|---|---|---|
| `QUANT` | `4.65bpw` | target pack; `3.27bpw` is also supported |
| `DRAFT` | `dflash2` | `dflash2` (`RadixArk/Qwen4-35B-A3B-Dflash2`), `mtp` (built-in MTP head), or `off` |
| `SPARSE_DRAFT_HEAD` | `32768` | dynamic sparse draft vocab columns for DFlash2 (verify uses full 248K head; `0` disables) |
| `MAX_SEQ_LEN` / `CACHE_SIZE` | `262144` / `262144` | measured on this host at this depth; FP16 KV across 10 QSA + 1 MTP layer is 22,528 bytes/token (~5.50 GiB at 262K) |
| `CACHE_MODE` | `FP16` | measured on Spark; `Q8` and `Q4` are also supported |
| `MAX_BATCH_SIZE` | `1` | single-stream figures are taken at 1; use 4 with `DRAFT=off` for the concurrency runs |
| `CHUNK_SIZE` | `2048` | prefill chunk |
| `TEMPERATURE` | `0.7` | fallback for requests that send no temperature; the measured runs pass theirs |
| `HOST` / `PORT` | `127.0.0.1` / `8000` | use `HOST=127.0.0.2` if `127.0.0.1:PORT` is already taken |

`scripts/env.sh` holds the pins and these defaults. It also sets the speed settings below, and `serve.sh` prints each one when it starts the server. `DRY_RUN=1 bash scripts/serve.sh` prints the config without starting anything.

| Variable | Value | What it does |
|---|---|---|
| `TORCH_CUDA_ARCH_LIST` | `12.1a` | extension build target for sm_121. Changing it after the first build forces a full rebuild |
| `CUDA_HOME` | `/usr/local/cuda-13.0` | pinned toolkit; setup refuses if `nvcc` resolves elsewhere |
| `EXL3_MOE_ROW` | `1` | device-only one-row SiLU MoE path for single-row decode |
| `EXL3_MOE_COOP_MIXEDK` | `1` | sync-free CoopMK kernel path for multi-row / DFlash2 / MTP verify |
| `EXL3_NGRAM_STREAM` | `0` | holds the 38.15 GiB unquantized BF16 n-gram table in RAM (`1` streams from NVMe) |
| `EXL3_NGRAM_LOCK` | `0` | set `1` to `mlock()` n-gram pages (needs `RLIMIT_MEMLOCK` >= 40 GiB) |

## Measured speed

tok/s, TabbyAPI, FP16 cache, `MAX_SEQ_LEN=262144`, 300 new tokens, unquantized BF16 n-gram table in RAM (`EXL3_NGRAM_STREAM=0`). The "all" columns are medians of 12 requests (three short prompts, four repeats each); code and prose are medians of 4. DFlash2 rows use `RadixArk/Qwen4-35B-A3B-Dflash2` with `sparse_draft_head=32768`.

| Setup | Pack | Draft | Temp 0, all | Temp 0, code | Temp 0, prose | Temp 1, all | Temp 1, code | Temp 1, prose |
|---|---|---|---|---|---|---|---|---|
| `dgx-spark/` | 4.65 bpw | **DFlash2** (`sp=32768`) | **77.4** | **126.2** | **65.0** | 56.7 | 110.1 | 50.3 |
| `dgx-spark/` | 4.65 bpw | MTP | 61.7 | 74.1 | 60.2 | 54.5 | 65.2 | 52.0 |
| `dgx-spark/` | 4.65 bpw | off | 53.3 | 53.1 | 53.3 | 52.8 | 52.6 | 52.9 |
| `dgx-spark/` | 3.27 bpw | **DFlash2** (`sp=32768`) | **78.6** | **187.9** | **65.0** | **64.6** | **98.5** | 53.8 |
| `dgx-spark/` | 3.27 bpw | MTP | 74.6 | 87.6 | 63.4 | 65.0 | 82.5 | 59.1 |
| `dgx-spark/` | 3.27 bpw | off | 62.1 | 62.0 | 62.1 | 61.8 | 61.8 | 61.7 |

### Method

Single stream, one request at a time, streamed, FP16 cache, `MAX_SEQ_LEN=262144`, 300 new tokens. Short prompts are the three fixed prompts in `bench.py` (code, prose, devops), four repeats each, so each temperature has 12 requests. The headline is the median of the 12 client rates, where the client rate is `completion_tokens / (time of last token - time of first token)`. The server's `usage.completion_tokens_per_sec` is shown as a cross-check. The per-prompt columns are medians of 4. Note: `sparse_draft_head` learns token frequencies across requests (cached under `~/.cache/exllamav3/token_stats`); steady-state DFlash2 figures are reported after warmup.

Long prompts: `bench.py --prompt-tokens ...`, one request per length. DFlash2 was measured at 5,971 / 18,042 / 36,359 / 67,547 tokens; MTP was measured at 12,004 / 24,082 / 98,734 tokens.

### Short prompts, TabbyAPI, single stream (tok/s)

| Pack | Draft | Temp | All (median of 12) | Code | Prose | Devops | Max | Server counter, all |
|---|---|---|---|---|---|---|---|---|
| 4.65 bpw | **DFlash2** (`sp=32768`) | 0 | **77.4** | **126.2** | **65.0** | **77.4** | 126.9 | 75.8 |
| 4.65 bpw | **DFlash2** (`sp=32768`) | 1 | **56.7** | **110.1** | 50.3 | 55.2 | 131.5 | 55.9 |
| 4.65 bpw | MTP | 0 | **61.7** | 74.1 | 60.2 | 61.7 | — | 60.8 |
| 4.65 bpw | MTP | 1 | **54.5** | 65.2 | 52.0 | 54.5 | — | 53.8 |
| 4.65 bpw | draft off | 0 | **53.3** | 53.1 | 53.3 | 53.1 | — | 52.9 |
| 4.65 bpw | draft off | 1 | **52.8** | 52.6 | 52.9 | 52.8 | — | 52.5 |
| 3.27 bpw | **DFlash2** (`sp=32768`) | 0 | **78.6** | **187.9** | **65.0** | **78.6** | **190.9** | 77.2 |
| 3.27 bpw | **DFlash2** (`sp=32768`) | 1 | **64.6** | **98.5** | 53.8 | 63.4 | 111.5 | 63.7 |
| 3.27 bpw | MTP | 0 | **74.6** | 87.6 | 63.4 | 74.6 | — | 73.4 |
| 3.27 bpw | MTP | 1 | **65.0** | 82.5 | 59.1 | 65.0 | — | 64.1 |
| 3.27 bpw | draft off | 0 | **62.1** | 62.0 | 62.1 | 62.2 | — | 61.7 |
| 3.27 bpw | draft off | 1 | **61.8** | 61.8 | 61.7 | 61.7 | — | 61.4 |

### Long prompts, TabbyAPI, one request each (prefill tok/s / decode tok/s)

#### DFlash2 (`temp 0`, `sparse_draft_head=32768`)

| Pack | 5,971 tokens | 18,042 tokens | 36,359 tokens | 67,547 tokens |
|---|---|---|---|---|
| 4.65 bpw | 1,890 / **82.5** | 2,076 / **88.9** | 2,057 / **87.3** | 2,100 / **89.6** |
| 3.27 bpw | 1,945 / **114.1** | 2,076 / **114.5** | 2,123 / **90.2** | 2,095 / **107.4** |

#### Built-in MTP

| Pack | Temp | 12,004 tokens | 24,082 tokens | 98,734 tokens |
|---|---|---|---|---|
| 4.65 bpw | 0 | 1,793 / 62.4 | 1,870 / 70.0 | 1,975 / 71.7 |
| 4.65 bpw | 1 | 1,932 / 64.9 | 2,013 / 64.0 | 1,982 / 68.2 |
| 3.27 bpw | 0 | 1,883 / 75.2 | 1,974 / 81.9 | 1,956 / 74.4 |
| 3.27 bpw | 1 | 1,890 / 82.3 | 1,970 / 77.4 | 1,953 / 72.2 |

### Concurrency, TabbyAPI, `MAX_BATCH_SIZE=4`, `DRAFT=off`, temp 0, 300 tokens

Short prompts, median of 3 rounds. Total is all streams together. Per stream is the median per-stream rate.

| Pack | Draft | Streams | Total (tok/s) | Per stream (tok/s) |
|---|---|---|---|---|
| 4.65 bpw | off | 2 | 82.7 | 41.4 |
| 4.65 bpw | off | 4 | 124.2 | 31.5 |
| 3.27 bpw | off | 2 | 94.3 | 47.2 |
| 3.27 bpw | off | 4 | 143.6 | 36.0 |

### Memory, TabbyAPI, `MAX_SEQ_LEN=262144`

The GPU shares the 121 GiB pool, so `nvidia-smi` reports no framebuffer. Figures are `MemAvailable` from `/proc/meminfo`, sampled at 1 Hz, with the 38.15 GiB unquantized BF16 n-gram table loaded in RAM (`EXL3_NGRAM_STREAM=0`). DFlash2 adds ~0.75 GiB BF16 drafter weights + sliding-window KV. After each stop, `MemAvailable` returned to within 0.6 GiB of its pre-launch value.

| Run | Pack | Draft | Pre-launch (GiB) | Lowest during run (GiB) | Footprint (GiB) |
|---|---|---|---|---|---|
| Single stream (short + long up to 98K) | 4.65 bpw | MTP | 118.93 | 46.17 | 72.77 |
| Single stream (short) | 4.65 bpw | off | 118.38 | 49.63 | 68.75 |
| Single stream (short + long up to 98K) | 3.27 bpw | MTP | 118.94 | 52.48 | 66.46 |
| Single stream (short) | 3.27 bpw | off | 118.95 | 54.80 | 64.14 |
| 2 and 4 streams, `MAX_BATCH_SIZE=4` | 4.65 bpw | off | 118.87 | 49.60 | 69.27 |
| 2 and 4 streams, `MAX_BATCH_SIZE=4` | 3.27 bpw | off | 118.88 | 55.57 | 63.31 |

### Thermal and power, TabbyAPI, 1 Hz telemetry

The 98,734-token prefill took ~50.0 s (4.65 bpw) and ~50.5 s (3.27 bpw). Peak SM clock stayed at 1,976 MHz under the host clock lock.

| Run | Peak z0 / z5 (°C) | Peak GPU die (°C) | Peak power (W) | Peak SM clock (MHz) |
|---|---|---|---|---|
| 4.65 bpw, MTP, single stream (short + 98K) | 68.7 / 63.8 | 59.0 | 31.1 | 1976 |
| 4.65 bpw, draft off, single stream | 68.4 / 58.7 | 55.0 | 20.9 | 1976 |
| 3.27 bpw, MTP, single stream (short + 98K) | 73.3 / 66.3 | 62.0 | 31.2 | 1976 |
| 3.27 bpw, draft off, single stream | 69.6 / 61.0 | 57.0 | 22.6 | 1976 |
| 4.65 bpw, draft off, 2 and 4 streams | 68.0 / 61.7 | 57.0 | 25.3 | 1976 |
| 3.27 bpw, draft off, 2 and 4 streams | 69.1 / 61.7 | 57.0 | 26.7 | 1976 |

## Correctness

| Check | Result |
|---|---|
| Pack structural & reload validation | PASS on both packs (0 errors; 3.27 bpw bit-exact reload `max_abs_diff = 0.0`) |
| Exact float64 fidelity vs `Qwen/Qwen4-35B-A3B` BF16 teacher (`exllamav3`, 6,144 domain tokens + 492 chat assistant tokens, unquantized BF16 n-gram) | 4.65 bpw: top-1 93.47% / KL 0.0589 (domain), 93.70% / KL 0.0290 (chat asst) · 3.27 bpw: top-1 90.36% / KL 0.1380 (domain), 91.06% / KL 0.0581 (chat asst) |
| DFlash2 greedy parity vs draft-off | 4.65 bpw JSON matched 256/256 tokens bit-for-bit across 44 consecutive verify+rollback rounds |
| TabbyAPI smoke: `Paris`, no control markers | PASS on all DFlash2, MTP, and draft-off launches (`4.65bpw`/`3.27bpw`, `MAX_BATCH_SIZE` 1 & 4) |
| Tool-call parsing, JSON/grammar constrained output, multimodal image input | not measured |

## Known limits

- **Whole-token CUDA graph capture is not implemented for `qwen4_moe`.** Decode runs eagerly through the fused one-row SiLU MoE, fused sigmoid GDN norm, and CoopMK kernels.
- **`sparse_draft_head` warms up over requests.** On the very first request on a fresh cache (`~/.cache/exllamav3/token_stats`), acceptance starts lower while token frequencies accumulate; set `SPARSE_DRAFT_HEAD=0` to use the full 248K head immediately.
- **Draft on is not guaranteed to be token-identical to draft off.** Speculative verification batches multiple positions (`T=8` for DFlash2, `T=4` for MTP) in one pass.
- **Long prompts are one request per length and temperature.** Their rates have no spread.
- **Concurrency rows use `DRAFT=off` and short prompts only (3 rounds).**
- **Memory footprint with `EXL3_NGRAM_STREAM=0` includes the 38.15 GiB unquantized BF16 n-gram table in RAM.** Set `EXL3_NGRAM_STREAM=1` to stream it from NVMe if running alongside other memory-heavy workloads.
- **Clock lock.** All published runs were under the host `1976 MHz` graphics clock cap.
- **`top_p` from `generation_config.json` is not applied** by this recipe. The fallback temperature (0.7) differs from `generation_config.json`.
- **Not measured:** image input, tool-call parsing, JSON-schema or grammar-constrained output.

## Do not

- `pip install exllamav3` or use a stock wheel. `Qwen4MoeForConditionalGeneration`, DFlash2 `attn_input` taps, and the `row_dim=128` n-gram / fused sigmoid GDN / one-row SiLU MoE / `sm_80+` CoopMK paths exist only in the pinned fork commit.
- Install TabbyAPI's GPU extras. They replace torch and the fork.
- Stop the server with `fuser -k` or `pkill`. Use `bash scripts/guard.sh stop`, which signals only the PID this recipe wrote.

## Runtime identity

| Component | Pin |
|---|---|
| Target packs | `vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw` @ `439827025e0040aeba4bdab40dc3c1bb4892e5e2` and `vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw` @ `634a808a77c81b984a513bc2d8d42b07b37dfb76` |
| DFlash2 drafter | [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) @ `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| ExLlamaV3 fork | [`vcruz305/exllamav3`](https://github.com/vcruz305/exllamav3) @ `63dc3d4651be74e84aceb502aa50ea44a39c2899` |
| TabbyAPI | [`vcruz305/tabbyAPI`](https://github.com/vcruz305/tabbyAPI) @ `a2898191eed710b55066d699ce829a976b4b3272` |
| PyTorch and CUDA | torch 2.13.0 (`cu130` wheels), CUDA 13.0 toolkit, `TORCH_CUDA_ARCH_LIST=12.1a` |
| Host | Ubuntu 24.04.5 LTS on aarch64, kernel `7.0.0-1019-nvidia`, NVIDIA driver `580.178.04`, GB10 VBIOS `9A.0B.34.00.00`, Python 3.12.3, NVIDIA GB10, 121 GiB unified memory |

## Cards tested on

| Card | Memory | Status |
|---|---|---|
| NVIDIA DGX Spark (GB10) | 121 GiB unified | TabbyAPI measured (DFlash2, MTP, draft off, long ctx, concurrency) |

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
| `SHA256SUMS.4.65bpw`, `SHA256SUMS.3.27bpw`, `SHA256SUMS.dflash2` | checksums of every payload file, relative to the models directory |
