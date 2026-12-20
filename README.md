<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/bare-wordmark-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/bare-wordmark.svg">
    <img src="assets/bare-wordmark.svg" alt="BARE" width="220">
  </picture>
</p>

# Muse Glimmer 1.5 30B NVFP4 on a Single NVIDIA DGX Spark (BARE v0.9.3 + B=16 DFlash-2)

Zero-Python, zero-Docker recipe for serving **[meta-models/Muse-Glimmer-1.5-30B-NVFP4](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4)** (30B dense, 52 layers: 39 local 2K sliding-window + 13 global NoPE layers, ModelOpt `W4A16_NVFP4` attention + `NVFP4` MLP, 202,048 vocab, lazy native `sm_121a` ViT-G/14 vision encoder) with **[meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant)** (`B=16` DFlash-2 speculative decoding) on **1× NVIDIA DGX Spark (GB10 `sm_121a`)**, powered by **[BARE v0.9.3](https://github.com/thefullctx/bare-engine)** (a single ~23.3 MB stripped Rust + CUDA binary; `7.4 MB` tarball). Built on [`@InB4DevOps`](https://github.com/InB4DevOps)'s initial port (`bare-engine#47`).

<p align="center">
  <img src="benchmarks/bare-muse-glimmer-1.5-benchmark.png" alt="BARE v0.9.3 Muse Glimmer 1.5 30B NVFP4 benchmark on DGX Spark GB10" width="82%">
</p>

> **Highlights on 1× NVIDIA DGX Spark (GB10, 128 GB Unified Memory, `sm_121a`):**
> - **Cold Prefill (`FAST`, wide TMA/NVFP4 + Flash):** **2,536.1 tok/s** (`0.81 s`, `13.7×`) @ 2K · **2,348.0 tok/s** (`3.49 s`, `15.0×`) @ 8K · **2,010.6 tok/s** (`16.30 s`, `17.7×`) @ 32K vs. the `98ca674` baseline.
> - **Decode (`256 tok`, chat, `B=16` DFlash-2 tree + 128K shortlist, `FAST` / `EXACT`):** **69.2 / 58.2 tok/s** (Copy/edit + lookup) · **56.7 / 56.6 tok/s** (Rust code) · **51.5 / 48.2 tok/s** (Prose) · **46.0 / 43.8 tok/s** (Sampled `T=1.0`, Rust, exact target distribution) · **41.9 / 37.6 tok/s** (Sampled `T=1.0`, Prose) vs. **13.5 / 13.2 tok/s** plain `M=1`.
> - **Power (`FAST` snapshot NVML, GPU-only):** **50.8–51.3 W** during speculative decode (**1.02–1.35 tok/J** snapshot) vs. **83.5–85.0 W** in `EXACT`.
> - **Prefix Cache L1/L2 (`.bssd` `O_DIRECT`):** 2.2K-token turn TTFT drops from **980.2 ms** cold (`FAST`) to **143.3 ms** L1 hit / **174.3 ms** cold-process first-request `.bssd` restore.
> - **Full ATEM Serving + Lazy Vision:** Native OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`, tool calling (`78.4 tok/s`), masked-vocab `json_schema` (`69.7 tok/s`), and lazy `sm_121a` MXFP8+NVFP4 ViT-G/14 vision (`0 B` overhead for text-only sessions).
>
> Companion Spark recipes: [qwen4-35b-a3b-bare-dgx-spark](https://github.com/thefullctx/qwen4-35b-a3b-bare-dgx-spark) · [inkling-2-mini-bare-dgx-spark](https://github.com/thefullctx/inkling-2-mini-bare-dgx-spark) · Engine repo: [bare-engine](https://github.com/thefullctx/bare-engine)

---

## GB10 Benchmarks (`v0.9.3` / `98316b3` vs. `98ca674`)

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
- **`FAST` (opt-in, default in this recipe):** Same weight and activation precision (no extra quantization, no `--use_fast_math`); only reorders sums in `muse_w4a16_mma`, `muse_nvfp4_mlp_mma`, and `muse_flash_prefill` (reported via `X-Bare-Execution`). Deterministic run-to-run with `plain == DFlash-2` parity. Across 6×128-token teacher-forced prose/Rust probes, mean `|Δlogit|` was `0.39–0.48` (KL `0.010–0.029`, comparable to BARE `EXACT` vs. PyTorch `0.435` MAE), and all 8 reference pins produced the same hashes as `EXACT`.
- **`--nvfp4-kv` (off by default):** Stores the 13 global NoPE layers in NVFP4 instead of BF16, saving `299.0 MiB` at 32K tokens, but is not lossless vs. BF16 KV reference pins and decoded ~10% slower in the 32K probe (`121.8` vs. `135.2 tok/s`).

---

## Quickstart

### Option A: One command with `bare serve`

```bash
# 1. Install BARE v0.9.3 (SHA-256 verified)
curl -fsSL https://raw.githubusercontent.com/thefullctx/bare-engine/master/install.sh | bash
export PATH="$HOME/.local/bin:$PATH"

# 2. Serve Muse Glimmer 1.5 with B=16 DFlash-2, FAST mode, and L1/.bssd prefix cache
bare serve meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --drafter dflash2 \
  --mode fast \
  --prefix-slots 2 \
  --max-seq-len 65536 \
  --ssd-cache-dir ~/.cache/bare/muse-ssd \
  --ssd-cache-gb 32 \
  --host 127.0.0.1 \
  --port 8080
```

Set `HF_TOKEN` if the Hub requires authentication. `--drafter dflash2` auto-discovers an assistant checkpoint from `BARE_MUSE_GLIMMER_ASSISTANT` / `MUSE_GLIMMER_ASSISTANT`, a sibling `<target>-assistant` directory, or the local Hugging Face cache (without network requests).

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

> **Note:** Muse Glimmer uses `--drafter dflash2`, `--mode exact|fast`, and `--batch-lanes 1`. It rejects `--fp8-dense`, `--exact-prefill`, `--lora`, and `--batch-lanes > 1`. Keep `--host 127.0.0.1` unless you also set `BARE_API_KEY` for LAN access.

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
| `BARE_HOST` / `BARE_PORT` | `127.0.0.1` / `8080` | Bind address and TCP port |
| `BARE_API_KEY` | empty | Optional bearer / `x-api-key` secret (required for safe LAN binding) |
| `BARE_CORS_ORIGIN` | empty | Optional allowed browser origin |
| `BARE_MODE` | `fast` | `fast` (reordered same-precision MMA/Flash) or `exact` (bit-identical to `98ca674`) |
| `BARE_SPEC` | `1` | `1` enables `B=16` DFlash-2 speculative decoding (`0` disables) |
| `BARE_DRAFT_STEPS` | `auto` | Adaptive on-device tree (`auto`) or fixed linear chain `1..=15` |
| `BARE_SHORTLIST_LEN` | `131072` | Lossless merge-order draft-head shortlist (`BARE_NO_SHORTLIST=1` disables) |
| `BARE_NVFP4_KV` | `0` | `1` enables opt-in NVFP4 global KV (`-299 MiB` at 32K, not lossless) |
| `BARE_MAX_SEQ_LEN` | `65536` | Context capacity (checkpoint declares `1,048,576`, untested end to end) |
| `BARE_PREFIX_SLOTS` | `2` | Resident L1 LRU prefix slots (minimum `1`) |
| `BARE_MAX_MEM_GB` | empty | Optional unified memory cap in GiB (e.g. `64` to coexist with other services) |
| `BARE_SSD_CACHE_DIR` | `~/.cache/bare/muse-ssd` | Directory for zero-copy `O_DIRECT` `.bssd` NVMe prefix cache files |
| `BARE_SSD_CACHE_GB` | `32` | Disk budget in GiB for `.bssd` prefix cache files |
| `HF_TOKEN` | empty | Optional Hugging Face token for gated/private downloads |

## License

This recipe is licensed under Apache-2.0. See [LICENSE](LICENSE) and [NOTICE](NOTICE). Model weights retain their respective upstream licenses.
