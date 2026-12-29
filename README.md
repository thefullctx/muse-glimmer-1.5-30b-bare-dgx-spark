<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bare-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/bare-wordmark.svg">
    <img src="assets/bare-wordmark.svg" alt="BARE" width="220">
  </picture>
</p>

# Muse Glimmer 1.5 30B NVFP4 on a Single NVIDIA DGX Spark (BARE v0.13.0 + Multi-Lane DFlash-2)

Zero-Python, zero-Docker recipe for serving **[meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** (30B dense, 52 layers: 39 local 2K sliding-window + 13 global NoPE layers, ModelOpt `W4A16_NVFP4` attention + `NVFP4` MLP, 202,048 vocab, lazy native `sm_121a` ViT-G/14 vision encoder) with **[meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)** (DFlash-2 speculative decoding, one-pass wide-tree verification) on **1× NVIDIA DGX Spark (GB10 `sm_121a`)**, powered by **[BARE v0.13.0](https://github.com/thefullctx/bare-engine)** (a single 27.19 MB stripped Rust + CUDA binary; `8.74 MB` tarball). Built on [`@InB4DevOps`](https://github.com/InB4DevOps)'s initial port (`bare-engine#47`).

<p align="center">
  <img src="benchmarks/bare-v0.10.0-muse-glimmer-benchmark.png" alt="BARE v0.10.0 Muse Glimmer 1.5 30B NVFP4 peak benchmark on DGX Spark GB10: 272.0 tok/s copy/edit decode, 91.2 tok/s agentic Rust debug, 71.3 tok/s prose, 2,839 tok/s 2K cold prefill" width="82%">
  <br>
  <sub>Peak measured <code>FAST</code> throughput on BARE <code>v0.10.0</code> (co-drafter off). The Rust figure uses <code>--nvfp4-kv</code> (<code>M=32</code>); the other decode figures use this recipe's default BF16 KV (<code>M=64</code>). Full tables and raw data: <a href="https://github.com/thefullctx/bare-engine/blob/master/benchmarks/v0.10.0-muse-glimmer/README.md">bare-engine/benchmarks/v0.10.0-muse-glimmer</a>.</sub>
</p>

> **Highlights on 1× NVIDIA DGX Spark (GB10, 128 GB Unified Memory, `sm_121a`, `v0.13.0`):**
> - **`v0.13.0` — CUDA VMM Demand-Paged BF16 Global KV Slabs:** On by default with 2 MiB physical granules and fixed virtual addresses (preserving CUDA Graphs and bit-identical 128-token `EXACT` parity: `15.56` vs `15.53 tok/s`). `--nvfp4-kv` split-scale planes commit upfront through `MemoryGuard`. Side-by-side GB10 (`:8080` Qwen4 262K + `:8082` Muse 2-lane 65K) drops idle KV RAM from `6.78 GiB → 0.00 GiB` (**`+6.91 GiB`** free unified RAM immediately; Muse 2-lane alone `1.627 GiB → 0.000 GiB` idle, `52 MiB` after 1 turn; **`+6.38 GiB`** free after 1 turn on both, `98.4%` less KV RAM). Opt-in `--vmm-shrink` / `BARE_VMM_SHRINK=1` releases BF16 granules on reset (`--nvfp4-kv` stays mapped); `bare_vmm_*` Prometheus metrics on `/metrics` and `VMM KV` section in `bare inspect`. See [docs/VMM_KV_SLABS.md](https://github.com/thefullctx/bare-engine/blob/master/docs/VMM_KV_SLABS.md).
> - **`v0.12.0` — `.bssd` v2 Incremental Checkpoints & Fused Multi-Lane Default:** 64-token incremental pages, CRC-32C `pins.log`, exclusive `state.lock`, tiered guarantees (`bitwise_continuation`, `kv_restore`, `context_only`), post-turn prompt-boundary spills so reasoning-stripped clients keep SSD hits across restarts, `/v1/bare/checkpoints*` HTTP routes, `bare chat` `/save`/`/load`/`/checkpoints`/`/verify`/`/unpin`, `bare cache checkpoints|verify|unpin|gc|prune-legacy`, fused prefill+decode with **2 default batch lanes** (concurrent 7.1K prompt TTFT `6.14 → 4.22 s` FAST BF16), `bare xray`, OpenAI `/v1/responses`, and `bare monitor` model switching. See [docs/CHECKPOINTS.md](https://github.com/thefullctx/bare-engine/blob/master/docs/CHECKPOINTS.md).
> - **Lossless Load-Time Striping, Fused Top-16 & `EXACT` Prefill (`v0.11.1`, PRs #76–#79, #81):** Target BF16 projection striping (`qkvg`, `o_proj`, `lm_head`: **`+3.93%`** `FAST`+DFlash-2 decode, **`+4.53%`** BF16 / **`+5.77%`** NVFP4 4-lane `FAST`), DFlash-2 assistant NVFP4 striping (**`+1.02%`** `FAST`, **`+0.48%`** `EXACT`), fused BF16 draft logits into exact Top-16 (**`~0.33 → 0.041 ms`**, `+0.32%` end-to-end), pipelined `EXACT` wide MLP/projection prefill with 512-token default chunk (**`+31.58%`** @ 2K, `442.14 → 581.77 tok/s`; `BARE_MUSE_PREFILL_CHUNK=128` restores previous interval), and streaming `--dump-dflash-features` `BAREDF2` v1 capture (**`924 tok/s`** @ 1×1024). Zero extra VRAM, zero token drift.
> - **Weight-Shared Multi-Lane Serving (`v0.11.0`, `--batch-lanes 1..=8`):** Concurrent requests share one weight pass across active lanes with isolated KV/assistant rings (`MemoryGuard`-budgeted, `0` drift vs 1 lane): **`133.8 tok/s`** aggregate @ 4 lanes BF16 `FAST` greedy (`+156.6%` vs `52.1 tok/s` 1 lane, `+~0.5 GiB`/lane @ 16K) · **`128.8 tok/s`** NVFP4 `FAST` · **`51.3 tok/s`** `EXACT`.
> - **`flash_prefill4` + `cp.async` Causal Prefill (`v0.11.0`, `FAST`, `@InB4DevOps`):** **`2,200 tok/s`** @ 32K BF16 (`+6.9%` vs `2,058`) and **`2,129 tok/s`** @ 32K NVFP4 (`+3.4%`), bit-identical across all 8,192 scored held-out logit vectors.
> - **Striped Target MLP + Full 202K Draft Head (`v0.10.2`):** Lossless load-time 6-bit `ue4m3` scale packing (`@InB4DevOps`) and full 202,048-row draft head by default raise frozen `Prose` to **`76.9 tok/s`**, copy/edit to **`99.4 tok/s`**, and plain `M=1` to **`15.1 tok/s`** (`0` token drift).
> - **One-Pass Wide-Tree Verification (`FAST`, `v0.10.0`):** DFlash-2 trees are verified in a single pass of up to **`M=64`** rows with BF16 KV, or **`M=32`** with `--nvfp4-kv`. Width-invariant `flash_tree` Tensor Core attention cuts attention latency by **`-68%`** @ 2K · **`-76%`** @ 8K · **`-81%`** @ 32K (BF16 KV, `M=16`, vs `v0.9.5`).
> - **Peak Decode (`FAST`, co-drafter off):** **272.0 tok/s** (Copy/edit) · **184.1 tok/s** (JSON schema, sampled) · **91.2 tok/s** (Agentic Rust debug, `--nvfp4-kv`, sampled) · **71.3 tok/s** (Frozen `Prose`, **`+6.6%`** vs paired `v0.9.5`) vs. **13.4–13.5 tok/s** plain `M=1`.
> - **Cold Prefill (`FAST`, unchanged since `v0.9.4`):** **2,839 tok/s** (`0.721 s`) @ 2K · **2,611 tok/s** (`3.137 s`) @ 8K · **2,165 tok/s** (`15.134 s`) @ 32K.
> - **`EXACT` with `--nvfp4-kv` (`v0.10.0`):** Bit-exact 6-row KV-sharing `gqa_tree` decodes **`+6.2%`** faster @ 8K and **`+7.5%`** @ 32K; reference hashes are unchanged.
> - **Fresh-Thread `.bssd` Restore Fix (`v0.10.0`):** Cold NVMe prefix restores now bind the CUDA context on new SSD worker threads, verified on the first request of a fresh process (`0 / 808,192` differing logit bytes).
> - **Power (`FAST`, `v0.9.4`, `B=16`, `nvidia-smi` 100 ms sample, GPU-only):** **46.3–47.0 W** during speculative decode (**1.13–1.50 tok/J**).
> - **Earlier `EXACT` Improvements (`#48`, `#50`, `@InB4DevOps`):** Sustained `EXACT` visible prose decode **`+3.94%`** (`25.97 → 26.99 tok/s`), and `128`-token default `EXACT` prefill chunks cut worst-case cancellation latency from `2,244 → 306 ms` (`~7×` faster).
> - **Optional Startup Projection Adapter (`#49`, `@InB4DevOps`):** `--adapter <path>` loads one local projection-edit `.safetensors` file at startup (fused into post-norm, isolated automatically by `.bssd` cache identity).
> - **Prefix Cache L1/L2 (`.bssd` `O_DIRECT`) & Full ATEM Serving (measured on `v0.9.3`):** 2.2K-token turn TTFT drops from **980.2 ms** cold (`FAST`) to **143.3 ms** L1 hit / **174.3 ms** cold-process `.bssd` restore; ATEM tool calling (`78.4 tok/s`), masked-vocab `json_schema` (`69.7 tok/s`), and lazy `sm_121a` ViT-G/14 vision (`0 B` text-only overhead).
>
> Companion Spark recipes: [qwen4-35b-a3b-bare-dgx-spark](https://github.com/thefullctx/qwen4-35b-a3b-bare-dgx-spark) · [inkling-2-mini-bare-dgx-spark](https://github.com/thefullctx/inkling-2-mini-bare-dgx-spark) · Engine repo: [bare-engine](https://github.com/thefullctx/bare-engine)

---

## GB10 Benchmarks

### `v0.9.5` → `v0.10.0` `FAST` decode (apples-to-apples)

Frozen `scripts/bench_muse.py` prompts, chat template, greedy, BF16 KV, co-drafter off, interleaved `A B B A` (2 runs per arm), measured 2026-12-22 on one GB10:

| Workload | `v0.9.5` (`B=16`) | `v0.10.0` (`M=64`) | Change | Accept (`v0.9.5` / `v0.10.0`) |
| :--- | ---: | ---: | ---: | ---: |
| Prose (128 tok) | 66.91 tok/s | 71.34 tok/s | **+6.63%** | 35.3% / 9.6% |
| Rust code (128 tok) | 53.53 tok/s | 61.65 tok/s | **+15.16%** | 25.9% / 8.4% |
| Math reasoning (256 tok) | 79.71 tok/s | 70.35 tok/s | -11.75% | 41.9% / 9.9% |
| Code copy/edit (256 tok) | 60.87 tok/s | 69.89 tok/s | **+14.81%** | 30.6% / 9.7% |
| **Pooled** | 65.52 tok/s | 68.74 tok/s | **+4.91%** | — |

- **Acceptance:** the percentage divides by `M − 1` proposals per round (`15` at `B=16`, `63` at `M=64`), so the two columns are not directly comparable. For Prose, `9.6%` at `M=64` is ~6.05 accepted tokens per round vs. ~5.30 at `B=16`.
- **Math reasoning ran slower:** `flash_tree` sums in a different order, so `FAST` text can differ between releases, and this prompt followed a divergent trajectory. Within `v0.10.0`, `plain == DFlash-2` held on all 4 prompts.
- **Wide-tree gain over `M=16` (geomean across workloads):** `+13.3–15.6%` with BF16 KV at `M=64`, and `+9.8–10.6%` with `--nvfp4-kv` at `M=32`.

### `v0.9.4` `FAST` optimization (`17123dc` vs. `f017472`, interleaved `A/B/B/A`, 1 pair at 32K)

`FAST` prefill uses 1,024-row tiles (retaining 512-row `EXACT` dispatch), `mul.rn.bf16x2` packed weight scaling, 4-wide `pack_nvfp4`, a fused assistant `gate+up` launch, and a bounded short-stripe prefetch fix. Power below is sampled via `nvidia-smi` at 100 ms intervals (GPU core power only).

| `FAST` cold prefill | `f017472` | `v0.9.4` | Gain | TTFT |
| :--- | ---: | ---: | ---: | ---: |
| 2K (`2,048` tok) | 2,610 tok/s | 2,839 tok/s | +8.8% | 0.785 → 0.721 s |
| 8K (`8,192` tok) | 2,418 tok/s | 2,611 tok/s | +8.0% | 3.387 → 3.137 s |
| 32K (`32,768` tok) | 2,051 tok/s | 2,165 tok/s | +5.6% | 15.978 → 15.134 s |

| `FAST` decode (`256` tokens) | `f017472` | `v0.9.4` | Gain | Power (W) / tok/J |
| :--- | ---: | ---: | ---: | ---: |
| Copy / edit (`DFlash-2` + lookup) | 70.02 tok/s | 70.36 tok/s | +0.48% | 46.82 W / 1.503 |
| Code (Rust, `B=16` tree) | 57.58 tok/s | 57.89 tok/s | +0.54% | 46.95 W / 1.233 |
| Prose (`B=16` tree) | 52.14 tok/s | 52.47 tok/s | +0.63% | 46.31 W / 1.133 |
| Sampled `T=1.0`, Rust (`seed=42`) | 46.25 tok/s | 46.41 tok/s | +0.36% | 47.43 W / 0.979 |
| Sampled `T=1.0`, Prose (`seed=42`) | 43.31 tok/s | 43.54 tok/s | +0.53% | 47.58 W / 0.915 |
| Plain `M=1` (no drafter, 14.9 GB/step) | 13.27 tok/s | 13.31 tok/s | +0.30% | 42.74 W / 0.312 |

All 12 full teacher-forced logit hashes (`EXACT` and `FAST`) matched `f017472` bit-for-bit; `EXACT` prefill showed no regression (`534.96` / `480.87` / `380.23 tok/s` at 2K / 8K / 32K). In addition, PR #50 (`@InB4DevOps`) raised sustained `EXACT` visible prose decode from `25.97 → 26.99 tok/s` (`+3.94%`, `3,626` token IDs identical).

### `v0.9.3` full A/B/C baseline (`98316b3` vs. `98ca674`)

Measured on 2026-12-20 on one NVIDIA DGX Spark (driver `580.178.04`, CUDA `13.0.88`, `sm_121a`), interleaved `A B C C B A` (2 pairs for 2K/8K prefill and all decode suites; 1 pair for 32K prefill). Power values are single-sample NVML snapshots from local `bare bench` (GPU core power only). Full raw JSON and harness live in [`bare-engine/benchmarks/reference/muse-glimmer-1.5-30b-nvfp4.json`](https://github.com/thefullctx/bare-engine/blob/master/benchmarks/reference/muse-glimmer-1.5-30b-nvfp4.json).

### Decode (`256 tokens`, chat template)

| Workload | Baseline (`98ca674`) | `EXACT` | `FAST` | `FAST` W / tok/J |
| :--- | ---: | ---: | ---: | ---: |
| Copy / edit (`DFlash-2` + lookup) | 35.71 tok/s | 58.19 tok/s | 69.15 tok/s | 51.3 W / 1.35 |
| Code (Rust, `B=16` tree) | 34.44 tok/s | 56.59 tok/s | 56.72 tok/s | 51.2 W / 1.10 |
| Prose (`B=16` tree) | 33.24 tok/s | 48.17 tok/s | 51.53 tok/s | 50.8 W / 1.02 |
| Sampled `T=1.0`, Rust (`seed=42`) | 12.85 tok/s | 43.84 tok/s | 46.02 tok/s | — |
| Sampled `T=1.0`, Prose (`seed=42`) | 12.83 tok/s | 37.59 tok/s | 41.88 tok/s | — |
| Plain `M=1` (no drafter, 14.9 GB/step) | 13.18 tok/s | 13.52 tok/s | 13.21 tok/s | 44.3 W / 0.30 |

### Cold Prefill (uncached, wide TMA/NVFP4)

| Context | Baseline (`98ca674`) | `EXACT` | `FAST` | `FAST` TTFT | `FAST` vs. base |
| :--- | ---: | ---: | ---: | ---: | ---: |
| 2K (`2,048` tok) | 185.0 tok/s | 511.8 tok/s (4.01 s) | 2,536.1 tok/s | 0.81 s | 13.7× |
| 8K (`8,192` tok) | 156.9 tok/s | 469.8 tok/s (17.44 s) | 2,348.0 tok/s | 3.49 s | 15.0× |
| 32K (`32,768` tok) | 113.4 tok/s | 379.2 tok/s (86.41 s) | 2,010.6 tok/s | 16.30 s | 17.7× |

### Serving (`bare serve`)

| Capability | `EXACT` | `FAST` |
| :--- | ---: | ---: |
| 2.2K cold TTFT | 4,410.0 ms | 980.2 ms |
| Turn 2 L1 hit TTFT | 203.8 ms | 143.3 ms |
| First fresh-process `.bssd` restore TTFT (no warm-up) | 197.5 ms | 174.3 ms |
| ATEM tool call decode (`finish_reason: "tool_calls"`) | 68.30 tok/s | 78.43 tok/s |
| `json_schema` decode (valid JSON) | 52.37 tok/s | 69.69 tok/s |
| 448×448 `--image` lazy ViT-G/14 (TTFT / decode) | 5,947.6 ms / 81.37 tok/s | 4,904.4 ms / 65.66 tok/s |

### `EXACT` vs. `FAST`

- **`EXACT` (engine default):** Keeps the reference FP32 accumulation order. Greedy output hashes match `98ca674` bit-for-bit (`3e6fceddff6aade1` @ 32, `b564c84f2ab56665` @ 512), with `plain == DFlash-2` on every case.
- **`FAST` (opt-in, default in this recipe):** Same weight and activation precision (no extra quantization, no `--use_fast_math`); only reorders sums in `muse_w4a16_mma`, `muse_nvfp4_mlp_mma`, `muse_flash_prefill`, and (since `v0.10.0`) `flash_tree` attention (reported via `X-Bare-Execution`). Deterministic run-to-run with `plain == DFlash-2` parity. On `v0.9.3`, across 6×128-token teacher-forced prose/Rust probes, mean `|Δlogit|` was `0.39–0.48` (KL `0.010–0.029`, comparable to BARE `EXACT` vs. PyTorch `0.435` MAE), and all 8 reference pins produced the same hashes as `EXACT`.
- **`--nvfp4-kv` (off by default):** Stores the 13 global NoPE layers in NVFP4 instead of BF16, saving `299.0 MiB` at 32K tokens, but is not lossless vs. BF16 KV reference pins and decoded ~10% slower in the `v0.9.3` 32K probe (`121.8` vs. `135.2 tok/s`).

### Server Sampling Defaults (`v0.9.5`)

`bare serve` supports native `--default-temperature`, `--default-top-p`, `--default-top-k`, `--default-presence-penalty`, and `--default-repetition-penalty` flags (with `BARE_DEFAULT_*` env fallbacks). Defaults fill only omitted request fields — explicit client values always win, including `temperature: 0`, `top_k: 0` / `-1`, `presence_penalty: 0`, and `repetition_penalty: 1`. `/v1/messages` caps a default temperature above `1.0` at `1.0`, and `GET /v1/models` exposes configured defaults under `default_sampling`.

Measured on GB10 (`DFlash-2`, `FAST` mode) vs. the common `0.7 / 0.95 / 20 / presence 0.5 / repetition 1.05` agent preset:

| Workload | Baseline (`0.7 / 0.95 / 20 / 0.5 / 1.05`) | Recommended (`0.2 / 0.8 / 8 / 0.0 / 1.0`) | Gain |
| :--- | ---: | ---: | ---: |
| Code (decode tok/s) | 57.6 | 69.9 | **+21.3%** |
| Prose (decode tok/s) | 38.7 | 43.9 | **+13.4%** |
| Stage 2 `high` reasoning mean (decode tok/s) | 52.4 | 58.6 | **+11.8%** *(`100.5%` of greedy)* |
| `DFlash-2` acceptance | 28.1% | 32.1% | **+4.0 pts** |

- In the paired `T=0.2` Stage 1 ablation, `presence_penalty` and `repetition_penalty` taxed `DFlash-2` throughput by up to `9.1 tok/s` and acceptance by up to `6.2` points, so penalties default off here.
- If long sessions ever start looping, use the balanced fallback `--default-temperature 0.6 --default-top-p 0.8 --default-top-k 10 --default-presence-penalty 0.3 --default-repetition-penalty 1.03`.

---

## Quickstart

### Option A: One command with `bare serve`

```bash
# 1. Install BARE v0.13.0 (SHA-256 verified)
curl -fsSL https://raw.githubusercontent.com/thefullctx/bare-engine/master/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"

# 2. Serve Muse Glimmer 1.5 with wide-tree DFlash-2 (auto M=64), FAST mode, sampling defaults, and L1/.bssd prefix cache
bare serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --drafter dflash2 \
  --mode fast \
  --prefix-slots 2 \
  --max-seq-len 65536 \
  --default-temperature 0.2 \
  --default-top-p 0.8 \
  --default-top-k 8 \
  --default-presence-penalty 0.0 \
  --default-repetition-penalty 1.0 \
  --ssd-cache-dir ~/.cache/bare/muse-ssd \
  --ssd-cache-gb 32 \
  --host 127.0.0.1 \
  --port 8080
```

Set `HF_TOKEN` if the Hub requires authentication. `--drafter dflash2` auto-discovers an assistant checkpoint from `BARE_MUSE_GLIMMER_ASSISTANT` / `MUSE_GLIMMER_ASSISTANT`, a sibling `<target>-assistant` directory, or the local Hugging Face cache (without network requests).

Optional `v0.10.0+` / `v0.11.0` flags (`FAST` + DFlash-2; the defaults above need none of them):

- **`--batch-lanes <1..=8>`** (`v0.11.0`; `v0.12.0+` defaults to `2` fused prefill+decode lanes, pass `--batch-lanes 1` for lowest single-stream memory): serves concurrent requests with shared weight passes and isolated per-lane KV/assistant rings (`+~0.5 GiB`/lane BF16 or `+~0.35 GiB`/lane NVFP4 at 16K ctx; `0` token drift vs 1 lane).
- **`--verify-width <16|32|48|64>`** (or `BARE_MUSE_VERIFY_WIDTH`): overrides the automatic verification width (`64` with BF16 KV, `32` with `--nvfp4-kv`). It affects speed only; `EXACT` stays at `16`.
- **Grace-CPU co-drafter (off by default):** drafts from your local files and earlier turns. Turn it on with `--codrafter`, `--workspace-index <path[,path]>` (repeatable, or `BARE_WORKSPACE_INDEX`) to index source files, or `--codrafter-calib` to add the session calibrator. `--no-codrafter` keeps it off even when `BARE_WORKSPACE_INDEX` is set. It is opt-in because it can slow some workloads (greedy JSON dipped 9–10% at `M=64`).

### Option B: Turnkey scripts (`start.sh` / `status.sh` / `stop.sh` / `logs.sh`)

```bash
git clone https://github.com/thefullctx/muse-glimmer-1.5-30b-bare-dgx-spark.git
cd muse-glimmer-1.5-30b-bare-dgx-spark
cp .env.example .env
# Edit .env if using local model directories, a custom port, or BARE_MAX_MEM_GB=64
./start.sh
./status.sh
./logs.sh
./stop.sh
```

`start.sh` automatically resolves or downloads `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` when `BARE_SPEC=1`.

### Option C: Background `systemd` user service + `bare service`

```bash
mkdir -p ~/.config/systemd/user
cp systemd/muse-glimmer-1.5-30b-bare.service ~/.config/systemd/user/
systemctl --user daemon-reload
systemctl --user enable --now muse-glimmer-1.5-30b-bare.service
loginctl enable-linger "$USER"

# Inspect or manage via bare service
bare service --unit muse-glimmer-1.5-30b-bare.service status
bare service --unit muse-glimmer-1.5-30b-bare.service logs -f
```

> **Note:** Muse Glimmer uses `--drafter dflash2`, `--mode exact|fast`, optional `--adapter <path>`, and `--batch-lanes 1..=8`. It rejects `--fp8-dense`, `--exact-prefill`, `--lora`, and `--batch-lanes > 8`. Keep `--host 127.0.0.1` unless you also set `BARE_API_KEY` for LAN access.

---

## Connect Agents & Multimodal

### 1. Claude Code (Native Anthropic `/v1/messages`)

```bash
ANTHROPIC_BASE_URL=http://127.0.0.1:8080 \
ANTHROPIC_API_KEY=bare-local \
claude --model meta-models/Muse-Glimmer-1.5-30B-NVFP4
```

### 2. Hermes (`~/.hermes/config.yaml`)

```yaml
custom_providers:
  - name: Muse-Glimmer-1.5-30B (bare)
    base_url: http://127.0.0.1:8080/v1
    model: meta-models/Muse-Glimmer-1.5-30B-NVFP4
    api_mode: chat_completions
    context_length: 65536
    capabilities:
      vision: true
    models:
      meta-models/Muse-Glimmer-1.5-30B-NVFP4: {}
    models_discovered: true
```

### 3. OpenAI SDK / OpenCode / Aider (`/v1/chat/completions`)

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="bare-local")
resp = client.chat.completions.create(
    model="meta-models/Muse-Glimmer-1.5-30B-NVFP4",
    messages=[{"role": "user", "content": "What is the capital of France?"}],
    extra_body={"reasoning_effort": "low"},
)
print(resp.choices[0].message.content)
```

- Supported `reasoning_effort` levels: `low`, `medium`, `high`, `xhigh` (default). The ATEM chat template requires reasoning (`off` / `none` are unsupported).
- Supports OpenAI `tools` / `tool_choice` (`auto`, `none`, `required`, named), `response_format` (`json_object`, `json_schema`), and base64 `image_url` data URIs (the native ViT-G/14 shard loads lazily on the first image request).

---

## Configuration Knobs (`.env`)

| Variable | Default | Description |
| :--- | :---: | :--- |
| `BARE_BIN` | `bare` | Path to the installed `bare` binary |
| `BARE_MODEL` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | Hugging Face repo ID or local checkpoint directory |
| `BARE_DRAFTER_REPO` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | Assistant repo used when downloading a missing DFlash-2 drafter |
| `BARE_DRAFTER` | empty | Optional explicit path override for the DFlash-2 assistant directory |
| `BARE_ADAPTER` | empty | Optional startup projection-edit `.safetensors` path (fused into post-norm, isolated by `.bssd` cache identity; incompatible with `--lora*`) |
| `BARE_HOST` / `BARE_PORT` | `127.0.0.1` / `8080` | Bind address and TCP port |
| `BARE_API_KEY` | empty | Optional bearer / `x-api-key` secret (required for safe LAN binding; `status.sh` now sends it for `/metrics` and displays live `bare_vmm_*` gauges) |
| `BARE_CORS_ORIGIN` | empty | Optional allowed browser origin |
| `BARE_MODE` | `fast` | `fast` (reordered same-precision MMA/Flash) or `exact` (bit-identical to `98ca674`) |
| `BARE_DEFAULT_TEMPERATURE` | `0.2` | Native server default `temperature` (`0.0..=2.0`; blank leaves unset; explicit request wins) |
| `BARE_DEFAULT_TOP_P` | `0.8` | Native server default `top_p` (`0.0..=1.0`; blank leaves unset) |
| `BARE_DEFAULT_TOP_K` | `8` | Native server default `top_k` (`>=0`, or `0`/`-1` disabled; blank leaves unset) |
| `BARE_DEFAULT_PRESENCE_PENALTY` | `0.0` | Native server default `presence_penalty` (`-2.0..=2.0`; blank leaves unset) |
| `BARE_DEFAULT_REPETITION_PENALTY` | `1.0` | Native server default `repetition_penalty` (`(0.0, 4.0]`; blank leaves unset) |
| `BARE_SPEC` | `1` | `1` enables DFlash-2 speculative decoding (`0` disables) |
| `BARE_MUSE_VERIFY_WIDTH` | empty (`auto`) | `FAST` verification width: `16`, `32`, `48`, or `64` (`auto` = `64` BF16 KV / `32` NVFP4 KV; `EXACT` stays at `16`) |
| `BARE_WORKSPACE_INDEX` | empty (off) | Comma-separated paths to index; setting it turns on the opt-in CPU co-drafter (needs `BARE_MODE=fast` and `BARE_SPEC=1`) |
| `BARE_DRAFT_STEPS` | `auto` | Adaptive on-device tree (`auto`) or fixed linear chain `1..=15` |
| `BARE_SHORTLIST_LEN` | empty (full 202K head) | Optional lossless merge-order draft-head shortlist (`BARE v0.10.2+` defaults to the full 202K head; set e.g. `131072` to opt in) |
| `BARE_BATCH_LANES` | `2` | Concurrent serving lanes (`BARE v0.12.0+` default `2` fused prefill+decode lanes, `1..=8`; set `1` for lowest single-stream memory; `+~0.5 GiB`/lane BF16 at 16K ctx) |
| `BARE_NVFP4_KV` | `0` | `1` enables opt-in NVFP4 global KV (`-299 MiB` at 32K, not lossless) |
| `BARE_VMM_SHRINK` | `0` | `1` enables opt-in `--vmm-shrink` for BF16 global KV (releases BF16 granules on reset; `--nvfp4-kv` stays mapped) |
| `BARE_DISABLE_VMM` | `0` | `1` is a kill-switch passing `--no-vmm-kv` to force eager `cuMemAlloc` |
| `BARE_MAX_SEQ_LEN` | `65536` | Context capacity (checkpoint declares `1,048,576`, untested end to end) |
| `BARE_PREFIX_SLOTS` | `2` | Resident L1 LRU prefix slots (minimum `1`) |
| `BARE_MAX_MEM_GB` | empty | Optional unified memory cap in GiB (e.g. `64` to coexist with other services) |
| `BARE_SSD_CACHE_DIR` | `~/.cache/bare/muse-ssd` | Directory for zero-copy `O_DIRECT` `.bssd` NVMe prefix cache files (`.bssd` v2 incremental checkpoints + prompt-boundary spills; dedicated dir per `bare serve` instance) |
| `BARE_SSD_CACHE_GB` | `32` | Disk budget in GiB for `.bssd` prefix cache files |
| `HF_TOKEN` | empty | Optional Hugging Face token for gated/private downloads |

## License

This recipe is licensed under Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights retain their respective upstream licenses.
