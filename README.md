# Qwen4-35B-A3B EXL3 serving recipe

Serving recipes for **Qwen4-35B-A3B** quantized to EXL3 at **4.65 bpw** and **3.27 bpw** (with the unquantized BF16 hashed n-gram table streamed from disk or held in host RAM at 0 GPU VRAM), run through TabbyAPI on the ExLlamaV3 fork, with speculative decoding from **`RadixArk/Qwen4-35B-A3B-Dflash2`** (7-token parallel block-diffusion drafter, default) or the pack's built-in **MTP** head. One folder per setup. Each folder's README holds the numbers measured on that setup.

## Status

| Setup | Folder | Engine | Status |
|---|---|---|---|
| One DGX Spark (GB10) | [`dgx-spark/`](dgx-spark/README.md) | ExLlamaV3 fork + TabbyAPI, DFlash2 / MTP draft | Measured: TabbyAPI single stream (DFlash2, MTP, draft off), concurrency, long context (up to 98,734 tokens), memory, thermal |
| One 24 GB card (RTX 4090) | [`rtx-4090/`](rtx-4090/README.md) | ExLlamaV3 fork + TabbyAPI, DFlash2 / MTP draft | Measured: TabbyAPI single stream (DFlash2, MTP, draft off), concurrency, long context (up to 67,547 tokens), VRAM |

## Required repositories and model links

| Item | Link | Pin |
|---|---|---|
| Target pack, 4.65 bpw | <https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw> | revision `439827025e0040aeba4bdab40dc3c1bb4892e5e2` |
| Target pack, 3.27 bpw | <https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw> | revision `634a808a77c81b984a513bc2d8d42b07b37dfb76` |
| DFlash2 drafter (7-token parallel) | <https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2> | revision `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` |
| ExLlamaV3 fork (`qwen4_moe`, DFlash2 `attn_input` taps, `sm_80+` CoopMK, one-row SiLU MoE, `row_dim=128` n-gram) | <https://github.com/vcruz305/exllamav3> | commit `63dc3d4651be74e84aceb502aa50ea44a39c2899` |
| TabbyAPI fork | <https://github.com/vcruz305/tabbyAPI> | commit `a2898191eed710b55066d699ce829a976b4b3272` |

## Quick start

Pick the folder for your hardware and run from inside it:

```bash
cd dgx-spark       # or rtx-4090
bash scripts/run.sh
```

`run.sh` runs setup, download and verify, serve, wait for the endpoint, and a smoke test. Options are environment variables:

```bash
QUANT=3.27bpw bash scripts/run.sh          # 3.27 bpw pack (default on rtx-4090/; 4.65bpw default on dgx-spark/)
DRAFT=mtp bash scripts/run.sh              # built-in MTP head (no separate drafter repo; default is dflash2)
DRAFT=off bash scripts/run.sh              # target only, no speculative drafting
SPARSE_DRAFT_HEAD=0 bash scripts/run.sh    # full 248K vocab head for DFlash2 (default 32768)
EXL3_NGRAM_STREAM=0 bash scripts/run.sh    # hold the 38.15 GiB BF16 n-gram table in host RAM (default on dgx-spark/; 1 on rtx-4090/)
RUN_BENCH=1 bash scripts/run.sh            # also runs bench.py (and bench_concurrency.py with MAX_BATCH_SIZE>=4)
```

The API is OpenAI-compatible at `http://127.0.0.1:8000/v1`. On WSL, when a service on the Windows side already holds `127.0.0.1:8000`, run with `HOST=127.0.0.2`.

## Packs and drafter

Both packs keep the 20.97B-parameter hashed n-gram table (`ngram_embedding.safetensors`, 38.15 GiB unquantized BF16) host-resident / NVMe-streamed so it uses **0 bytes of discrete GPU VRAM**.

| Artifact | Bits | Device-resident payload | Host n-gram table (unquantized BF16) | Quality against `Qwen/Qwen4-35B-A3B` BF16 teacher (float64, 6,144 domain tokens / 492 chat assistant tokens) |
|---|---|---|---|---|
| [`Qwen4-35B-A3B-SAGE-REXL3-4.65bpw`](https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw) | 4.65 | 21.81 GiB (23.42 GB) in 3 shards + MTP mixer | 38.15 GiB (40.96 GB) | top-1 93.47% / KLD 0.0589 (domain) · top-1 93.70% / KLD 0.0290 (chat assistant) |
| [`Qwen4-35B-A3B-SAGE-REXL3-3.27bpw`](https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw) | 3.27 | 16.16 GiB (17.36 GB) in 3 shards + MTP mixer | 38.15 GiB (40.96 GB) | top-1 90.36% / KLD 0.1380 (domain) · top-1 91.06% / KLD 0.0581 (chat assistant) |
| [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | BF16 | 0.74 GiB (790 MB, 5-layer block-diffusion drafter) | — | Lossless speculative verification against target pack |

## Measured speed

tok/s. Short prompts, single stream, TabbyAPI, 300 new tokens, unquantized BF16 n-gram table (`MAX_SEQ_LEN=262144` except `rtx-4090/` 4.65 bpw at `32768`). The "all" columns are medians of 12 requests (three prompts, four repeats each); code and prose are medians of 4. Long prompts, memory, and per-prompt detail are in each folder.

| Setup | Pack | Draft | Temp 0, all | Temp 0, code | Temp 0, prose | Temp 1, all | Temp 1, code | Temp 1, prose |
|---|---|---|---|---|---|---|---|---|
| `dgx-spark/` | 4.65 bpw | **DFlash2** (`sp=32768`) | **77.4** | **126.2** | **65.0** | 56.7 | 110.1 | 50.3 |
| `dgx-spark/` | 4.65 bpw | MTP | 61.7 | 74.1 | 60.2 | 54.5 | 65.2 | 52.0 |
| `dgx-spark/` | 4.65 bpw | off | 53.3 | 53.1 | 53.3 | 52.8 | 52.6 | 52.9 |
| `dgx-spark/` | 3.27 bpw | **DFlash2** (`sp=32768`) | **78.6** | **187.9** | **65.0** | **64.6** | **98.5** | 53.8 |
| `dgx-spark/` | 3.27 bpw | MTP | 74.6 | 87.6 | 63.4 | 65.0 | 82.5 | 59.1 |
| `dgx-spark/` | 3.27 bpw | off | 62.1 | 62.0 | 62.1 | 61.8 | 61.8 | 61.7 |
| `rtx-4090/` | 3.27 bpw | **DFlash2** (`full head`) | **77.6** | **126.5** | 62.5 | 60.1 | **126.2** | 52.3 |
| `rtx-4090/` | 3.27 bpw | **DFlash2** (`sp=32768`) | **74.2** | **124.2** | **67.5** | **66.9** | 88.6 | **55.4** |
| `rtx-4090/` | 3.27 bpw | MTP | 63.4 | 75.1 | 54.0 | 56.2 | 75.6 | 54.5 |
| `rtx-4090/` | 3.27 bpw | off | 47.6 | 44.9 | 46.7 | 47.9 | 48.3 | 47.7 |
| `rtx-4090/` | 4.65 bpw (32K) | MTP | 62.7 | 83.2 | 60.4 | 60.2 | 73.5 | 51.8 |
| `rtx-4090/` | 4.65 bpw (32K) | off | 45.8 | 45.9 | 44.8 | 45.5 | 45.5 | 46.5 |

### Multi-stream concurrency

`MAX_BATCH_SIZE=4`, `DRAFT=off`, temp 0, 300 tokens, `MAX_SEQ_LEN=262144`.

| Setup | Pack | Streams | Total (tok/s) | Per stream (tok/s) |
|---|---|---|---|---|
| `dgx-spark/` | 4.65 bpw | 2 | 82.7 | 41.4 |
| `dgx-spark/` | 4.65 bpw | 4 | 124.2 | 31.5 |
| `dgx-spark/` | 3.27 bpw | 2 | 94.3 | 47.2 |
| `dgx-spark/` | 3.27 bpw | 4 | 143.6 | 36.0 |
| `rtx-4090/` | 3.27 bpw | 2 | 80.2 | 40.1 |
| `rtx-4090/` | 3.27 bpw | 4 | **149.7** | **38.0** |

Full tables, long-context rows, methods and caveats are in each folder's README.

## Cards tested on

| Card | Memory | Folder | Status |
|---|---|---|---|
| NVIDIA DGX Spark (GB10) | 121 GiB unified | `dgx-spark/` | TabbyAPI measured (DFlash2, MTP, draft off, long ctx, concurrency) |
| NVIDIA RTX 4090 | 24 GB (24,564 MiB reported) | `rtx-4090/` | TabbyAPI measured (DFlash2, MTP, draft off, long ctx, concurrency) |

Nothing else has been verified.

## Credits and license

- Pack, ExLlamaV3 fork changes and TabbyAPI fork: Victor Cruz.
- Base model: `Qwen/Qwen4-35B-A3B` (Apache 2.0). Weights are not redistributed in this repository.
- DFlash2 drafter: `RadixArk/Qwen4-35B-A3B-Dflash2`.
- ExLlamaV3 and TabbyAPI: their upstream authors.
- Recipe scripts and documentation: MIT.

## Layout

| Path | What |
|---|---|
| `dgx-spark/` | scripts, `SHA256SUMS.4.65bpw`, `SHA256SUMS.3.27bpw`, `SHA256SUMS.dflash2`, and the README for one DGX Spark |
| `rtx-4090/` | the same for a single 24 GB card |
| `LICENSE` | MIT |
