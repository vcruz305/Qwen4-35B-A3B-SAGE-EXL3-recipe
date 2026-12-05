# Qwen4-35B-A3B EXL3 serving recipe

Serving recipes for **Qwen4-35B-A3B** quantized to EXL3 at **4.65 bpw** and **3.27 bpw** (with the unquantized BF16 hashed n-gram table streamed from disk or held in host RAM at 0 GPU VRAM), run through TabbyAPI on the ExLlamaV3 fork, with speculative decoding from the pack's built-in **MTP** head. One folder per setup. Each folder's README holds the numbers measured on that setup.

## Status

| Setup | Folder | Engine | Status |
|---|---|---|---|
| One DGX Spark (GB10) | [`dgx-spark/`](dgx-spark/README.md) | ExLlamaV3 fork + TabbyAPI, built-in MTP draft | Measured: TabbyAPI single stream (MTP on and off), concurrency, long context (up to 98,734 tokens), memory, thermal |
| One 24 GB card (RTX 4090) | [`rtx-4090/`](rtx-4090/README.md) | ExLlamaV3 fork + TabbyAPI, built-in MTP draft | Direct-engine 262K Q4 KV load/decode measured; TabbyAPI sweep pending host recovery |

## Required repositories and model links

| Item | Link | Pin |
|---|---|---|
| Target pack, 4.65 bpw | <https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw> | revision `439827025e0040aeba4bdab40dc3c1bb4892e5e2` |
| Target pack, 3.27 bpw | <https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw> | revision `634a808a77c81b984a513bc2d8d42b07b37dfb76` |
| ExLlamaV3 fork (`qwen4_moe`, row_dim=128 n-gram, fused sigmoid GDN norm, one-row SiLU MoE) | <https://github.com/vcruz305/exllamav3> | commit `d526234122f18f54228aaac092c7f57ea9ed243d` |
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
DRAFT=off bash scripts/run.sh              # target only, no built-in MTP drafting
EXL3_NGRAM_STREAM=0 bash scripts/run.sh    # hold the 38.15 GiB BF16 n-gram table in host RAM (default on dgx-spark/; 1 on rtx-4090/)
RUN_BENCH=1 bash scripts/run.sh            # also runs bench.py (and bench_concurrency.py with MAX_BATCH_SIZE>=4)
```

The API is OpenAI-compatible at `http://127.0.0.1:8000/v1`. On WSL, when a service on the Windows side already holds `127.0.0.1:8000`, run with `HOST=127.0.0.2`.

## Packs

Both packs keep the 20.97B-parameter hashed n-gram table (`ngram_embedding.safetensors`, 38.15 GiB unquantized BF16) host-resident / NVMe-streamed so it uses **0 bytes of discrete GPU VRAM**.

| Artifact | Bits | Device-resident payload | Host n-gram table (unquantized BF16) | Quality against `Qwen/Qwen4-35B-A3B` BF16 teacher (float64, 6,144 domain tokens / 492 chat assistant tokens) |
|---|---|---|---|---|
| [`Qwen4-35B-A3B-SAGE-REXL3-4.65bpw`](https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-4.65bpw) | 4.65 | 21.81 GiB (23.42 GB) in 3 shards + MTP mixer | 38.15 GiB (40.96 GB) | top-1 93.47% / KLD 0.0589 (domain) · top-1 93.70% / KLD 0.0290 (chat assistant) |
| [`Qwen4-35B-A3B-SAGE-REXL3-3.27bpw`](https://huggingface.co/vcruz305/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw) | 3.27 | 16.16 GiB (17.36 GB) in 3 shards + MTP mixer | 38.15 GiB (40.96 GB) | top-1 90.36% / KLD 0.1380 (domain) · top-1 91.06% / KLD 0.0581 (chat assistant) |

## Measured speed

tok/s. Short prompts, single stream, TabbyAPI, `MAX_SEQ_LEN=262144`, 300 new tokens, unquantized BF16 n-gram table. The "all" columns are medians of 12 requests (three prompts, four repeats each); code and prose are medians of 4. Long prompts, memory and per-prompt detail are in each folder.

| Setup | Pack | Draft | Temp 0, all | Temp 0, code | Temp 0, prose | Temp 1, all | Temp 1, code | Temp 1, prose |
|---|---|---|---|---|---|---|---|---|
| `dgx-spark/` | 4.65 bpw | MTP (`draft_mode: mtp`) | 61.7 | 74.1 | 60.2 | 54.5 | 65.2 | 52.0 |
| `dgx-spark/` | 4.65 bpw | off | 53.3 | 53.1 | 53.3 | 52.8 | 52.6 | 52.9 |
| `dgx-spark/` | 3.27 bpw | MTP (`draft_mode: mtp`) | 74.6 | 87.6 | 63.4 | 65.0 | 82.5 | 59.1 |
| `dgx-spark/` | 3.27 bpw | off | 62.1 | 62.0 | 62.1 | 61.8 | 61.8 | 61.7 |
| `rtx-4090/` | 3.27 bpw | MTP / off | pending TabbyAPI run (direct-engine 262K Q4 KV draft-off: 52.3 tok/s) | — | — | — | — | — |

### Multi-stream concurrency

`MAX_BATCH_SIZE=4`, `DRAFT=off`, temp 0, 300 tokens, median of 3 rounds.

| Setup | Pack | Streams | Total (tok/s) | Per stream (tok/s) |
|---|---|---|---|---|
| `dgx-spark/` | 4.65 bpw | 2 | 82.7 | 41.4 |
| `dgx-spark/` | 4.65 bpw | 4 | 124.2 | 31.5 |
| `dgx-spark/` | 3.27 bpw | 2 | 94.3 | 47.2 |
| `dgx-spark/` | 3.27 bpw | 4 | 143.6 | 36.0 |

Full tables, methods and caveats are in each folder's README.

## Cards tested on

| Card | Memory | Folder | Status |
|---|---|---|---|
| NVIDIA DGX Spark (GB10) | 121 GiB unified | `dgx-spark/` | TabbyAPI measured |
| NVIDIA RTX 4090 | 24 GB (24,564 MiB reported) | `rtx-4090/` | Direct-engine 262K Q4 KV verified; TabbyAPI matrix pending |

Nothing else has been verified.

## Credits and license

- Pack, ExLlamaV3 fork changes and TabbyAPI fork: Victor Cruz.
- Base model: `Qwen/Qwen4-35B-A3B` (Apache 2.0). Weights are not redistributed in this repository.
- ExLlamaV3 and TabbyAPI: their upstream authors.
- Recipe scripts and documentation: MIT.

## Layout

| Path | What |
|---|---|
| `dgx-spark/` | scripts, `SHA256SUMS.4.65bpw`, `SHA256SUMS.3.27bpw`, and the README for one DGX Spark |
| `rtx-4090/` | the same for a single 24 GB card |
| `LICENSE` | MIT |
