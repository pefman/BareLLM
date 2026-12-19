<div align="center">

# ⚡ BareLLM

**A custom-built, Blackwell-only inference engine for Qwen4-35B-A3B, written in Rust + CUDA.**

Native NVFP4 experts · BF16 tensor-core prefill · OpenAI-compatible `/v1` API · one codebase for every Blackwell card

[![rust](https://img.shields.io/badge/rust-edition_2024-000000?style=flat-square&logo=rust)](#)
[![gpu](https://img.shields.io/badge/GPU-Blackwell_sm__120-76b900?style=flat-square&logo=nvidia)](#)
[![license](https://img.shields.io/badge/license-MIT-blue?style=flat-square)](#-license)

</div>

---

BareLLM is a from-scratch inference engine built for one job: running
[**Qwen4-35B-A3B**](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4), a hybrid
linear-attention / Mixture-of-Experts model, as fast as possible on a single
consumer **NVIDIA Blackwell** GPU. There is no PyTorch and no Python on the hot
path. It is a Rust binary that talks to the CUDA driver directly, keeps the
model's 4-bit NVFP4 experts in their native format, and serves an
OpenAI-compatible HTTP API that existing clients can use as-is.

It does not try to be a general-purpose runtime. Every decision is tuned for
this model on this GPU family.

## ✨ Highlights

- **Blackwell-native.** Built for `sm_120` (RTX 5090 / 5080 / 5060 Ti 16 GB), with no fallback paths for older GPUs.
- **Native NVFP4 MoE.** Experts stay 4-bit end to end. A fused kernel computes all 8 routed experts of a token in two launches.
- **Fits a 16 GB card.** The 68 GB model is spread over VRAM, pinned RAM and disk by a planner that measures your machine at startup.
- **Fast prefill.** Prompts are processed in batches with BF16 tensor-core GEMMs (cuBLAS). Cold experts are read zero-copy straight from pinned RAM.
- **One codebase.** No per-GPU profiles: the same code path sizes itself from the VRAM, RAM and NVMe speed it measures.
- **OpenAI-compatible.** `/v1/chat/completions` (with streaming), `/v1/models`, `/health`.
- **Built-in benchmark.** `barellm bench` runs a ~10 s reproducible benchmark and saves JSON, with an A/B `--compare` mode.
- **Ground truth included.** A pure-Rust CPU reference implementation is kept as the numerical oracle.

## 📊 Performance

Measured on an **RTX 5080 16 GB**, Intel Core i7-14700K, 64 GB RAM, CUDA 13.5,
with `barellm bench` (see [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for every
commit's numbers and JSON files):

| Metric | Baseline (`main` before the Blackwell work) | Now |
|---|---:|---:|
| Decode speed (aggregate) | 3.11 tok/s | **45.46 tok/s** |
| Prefill speed (aggregate, 58–256-token prompts) | n/a | **210.44 tok/s** |
| Prefill speed, 2,048-token prompt (`--long`) | n/a | **283.97 tok/s** |
| Time to first token (short prompt) | n/a | **193.5 ms** |
| VRAM expert-cache hit rate (decode) | n/a | 96.2 % |

The baseline was measured with the earlier `gen`-based method (64 tokens), before `barellm bench` existed.
Later rows come from `bench-results/f254ade-stage-7b-zc-prefill.json` and `bench-results/f254ade-stage-7b-long2k.json`.

## 🖥️ Requirements

| | Minimum |
|---|---|
| GPU | NVIDIA **Blackwell** (`sm_120`): RTX 5090, RTX 5080, RTX 5060 Ti 16 GB |
| VRAM | ~16 GB (the planner refuses to run below ~15×10⁹ bytes) |
| System RAM | ~64 GB (planner floor 60×10⁹ bytes) |
| Disk | NVMe SSD; ~45 GB for the download + ~68 GB for the converted model |
| Software | Linux, NVIDIA driver + **CUDA toolkit 13.x** (developed on 13.5; NVRTC + cuBLAS), **Rust** stable with edition 2024 |

## 🚀 Quick start

### 1. Build

```console
$ git clone https://github.com/pefman/BareLLM && cd BareLLM
$ cargo build --release -p barellm-cli --features gpu    # GPU engine
$ ./install.sh                                           # optional: copy to ~/.cargo/bin
```

A plain `cargo build --release` builds a CPU-only binary (the reference path) that needs no CUDA toolkit.

### 2. Download the model (~44 GB)

```console
$ huggingface-cli download nvidia/Qwen4-35B-A3B-NVFP4 --local-dir models/nvfp4-official
```

### 3. Convert to `.barellm`

```console
$ ./target/release/barellm convert models/nvfp4-official/
Converting NVFP4 safetensors → .barellm
  Input:  models/nvfp4-official/
  Output: models/Qwen4-35B-A3B-NVFP4.barellm
✓ Conversion complete
  Default model set to /…/BareLLM/models/Qwen4-35B-A3B-NVFP4.barellm (in ~/.config/barellm/config.toml)
```

- **Naming:** the output is named after the source model plus `.barellm`. The name comes from the Hugging Face cache path (`models--org--Name`), else `_name_or_path` in `config.json`, else the README's `base_model` plus the quantization in `hf_quant_config.json` (so `Qwen/Qwen4-35B-A3B` + NVFP4 → `Qwen4-35B-A3B-NVFP4`), else the folder name.
- **Location:** by default the file goes to `./models/`, created if needed. Pass a second argument to choose your own path: `barellm convert <dir> /fast/disk/my.barellm`.
- **Remembered:** the absolute path is saved to `$XDG_CONFIG_HOME/barellm/config.toml` (usually `~/.config/barellm/config.toml`), so you don't have to type it again.

### 4. Serve

```console
$ ./target/release/barellm serve
barellm serve: model /…/models/Qwen4-35B-A3B-NVFP4.barellm (last conversion, recorded in ~/.config/barellm/config.toml)
barellm serve: ready for incoming connections on http://127.0.0.1:8080/v1
```

How `serve`, `gen` and `bench` pick a model:

1. A path you pass on the command line always wins.
2. Otherwise, the model recorded by the last `convert` (if that file still exists).
3. Otherwise, the newest `*.barellm` in `./models/`, then in `./`.
4. Otherwise it stops with a message telling you to convert a model or pass a path.

The engine logs which model it chose and why. The model id advertised on `/v1/models` is the file name without the extension (for example `Qwen4-35B-A3B-NVFP4`). Override it with `--model ID`.

### 5. Talk to it

```console
$ curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "Say hello in one sentence."}],
    "max_tokens": 64
  }'
```

With the OpenAI Python SDK:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
resp = client.chat.completions.create(
    model="Qwen4-35B-A3B-NVFP4",
    messages=[{"role": "user", "content": "Explain MoE models in two sentences."}],
    max_tokens=128,
)
print(resp.choices[0].message.content)
```

Set `"stream": true` to get Server-Sent Events. You can also generate straight from the terminal:

```console
$ ./target/release/barellm gen "Explain the theory of relativity in simple terms." --chat --max-tokens 64
```

---

## 🧠 How it works

### The big picture

```mermaid
flowchart LR
    HF["HF checkpoint<br/>NVFP4 safetensors"] -->|barellm convert| B[".barellm file<br/>weights + config + tokenizer"]
    B -->|startup| P["Hardware probe<br/>VRAM · RAM · NVMe speed"]
    P --> PL["Memory planner"]
    PL --> V["VRAM: trunk, KV cache,<br/>expert LRU cache"]
    PL --> RAM["Pinned RAM:<br/>expert tier"]
    PL --> D["Disk: anything left<br/>(mmap / streamed)"]
    V & RAM --> E["Decode + prefill engine"]
    E --> API["OpenAI /v1 server"]
```

Qwen4-35B-A3B has ~35B parameters, but only ~3B are active for each token. Every
layer has 256 small "experts" and a router that picks 8 of them per token. The
trick to running it fast on a 16 GB card is to keep the always-used weights (the
*trunk*) on the GPU and treat the experts as a cache.

### 1. Conversion (`barellm convert`)

NVIDIA publishes the model as sharded `safetensors` with NVFP4 (4-bit
floating point, with per-block FP8 scales and a global scale) experts. The converter:

1. Reads `model.safetensors.index.json` and memory-maps the shards.
2. Maps Hugging Face tensor names to BareLLM's internal names, and drops tensors the engine doesn't use.
3. Keeps the **experts in native NVFP4** (no re-quantization, so no quality loss) and stores the trunk, LM head and per-layer embeddings in BF16 / F32.
4. Precomputes the per-layer-embedding (PLE) hash constants.
5. Embeds the model **config** and the **BPE tokenizer**, so the output file is self-contained.
6. Writes everything into one `.barellm` file and records it as your default model.

### 2. The `.barellm` format

A single self-contained file, designed so loading is a read or mmap with no parsing of tensor data:

```
┌──────────────────────────────┐
│ Header (64 bytes)            │  magic "BARELLM", version, offsets, tensor count, alignment
├──────────────────────────────┤
│ Tensor data (64-byte aligned)│  raw payloads, ready to DMA
├──────────────────────────────┤
│ Metadata JSON                │  config · PLE constants · tokenizer · tensor_map
└──────────────────────────────┘
```

Full specification: [docs/specs/BARELLM_FORMAT.md](docs/specs/BARELLM_FORMAT.md).

### 3. Startup: probing the hardware and budgeting memory

There is **one code path for every card**. At startup BareLLM measures:

- free and total **VRAM** (`cudaMemGetInfo`),
- available and total **RAM**,
- a quick sequential **NVMe read** speed.

The planner (`crates/barellm-core/src/model/budget.rs`) then places each group of weights in this order:

1. **Trunk** (attention, linear-attention, shared-expert weights): VRAM first, else pinned RAM, else streamed from disk.
2. **n-gram (PLE) table**: RAM, then VRAM, then streamed (memory-mapped) from disk.
3. **Experts**: leftover VRAM becomes expert *slots*. Leftover RAM is split between a RAM expert tier and the KV cache, weighted by how fast your NVMe is.
4. **Context**: whatever KV space is left decides the maximum context (default request 64k tokens, capped by the model).

Below the floor (~16 GB VRAM / ~64 GB RAM) it refuses to run instead of silently
switching to a crippled mode. On a 5090 the same function simply gives more VRAM
slots. On the RTX 5080 it typically logs something like:

```
memory budget: nvme 2.9 GiB/s, reserve vram 1.50 GiB
  trunk: vram
  experts: 4807 VRAM slots (1.7 MiB each), 10240 RAM slots (1.7 MiB each)
  max context: 65536 tokens
```

The kernels are compiled for your GPU at startup with NVRTC (~0.3 s).

### 4. The three-tier expert cache

```mermaid
flowchart TB
    R["Router picks 8 experts"] --> Q{"In VRAM?"}
    Q -- "yes (~96%)" --> K["Fused NVFP4 kernel"]
    Q -- no --> T{"In pinned RAM tier?"}
    T -- yes --> DMA["Direct PCIe DMA<br/>into a recycled VRAM slot<br/>(LRU eviction)"] --> K
    T -- no --> N["Read from disk"] --> DMA
```

- **Tier 1: VRAM LRU cache.** Thousands of fixed-size expert slots. Slots are recycled, so there is no `cudaMalloc`/`cudaFree` after warmup. Eviction is plain LRU, which measured best (`--eviction lfu-lru` is available for comparison).
- **Tier 2: pinned RAM.** The RAM tier is page-locked with `cudaHostRegister`, so a miss is a single direct DMA over PCIe with no staging copy. That cut miss overhead from 2.99 to 0.22 ms per token.
- **Tier 3: disk.** Experts that don't fit in RAM are read from the `.barellm` file on demand. With 64 GB of RAM, all 10,240 experts fit in the RAM tier.
- **Zero-copy cold prefill.** During a long prompt, an expert that only 1–2 tokens use isn't worth loading. When the VRAM cache is full, the GPU reads such an expert straight from mapped pinned RAM, and it never displaces the hot decode experts (threshold: `BARELLM_PREFILL_ZC_MAX`, default 2).

### 5. Generating one token (decode)

```mermaid
flowchart LR
    T[token] --> EMB[Embedding + PLE]
    EMB --> L{"40 layers"}
    L -->|30 layers| GDN["Gated DeltaNet<br/>(linear attention,<br/>state on GPU)"]
    L -->|10 layers| QSA["Attention over KV cache<br/>(split-KV / flash-decoding)"]
    GDN & QSA --> MOE["Router → 8 experts<br/>fused NVFP4 kernel<br/>+ shared expert"]
    MOE --> L
    L --> HEAD["LM head (BF16)"] --> S[sample]
```

- **BF16 trunk in VRAM** with vectorized matrix-vector kernels.
- **Linear-attention (GDN) layers** keep their recurrent state and convolution history permanently on the GPU, so nothing goes back and forth over PCIe per token.
- **Attention layers** append K/V on the device and use a split-KV (flash-decoding style) kernel with a single-pass online softmax.
- **MoE:** the router runs on the GPU. A **fused 8-expert NVFP4 kernel** does gate+up+SwiGLU for all 8 experts in one launch and down-projection+accumulate in a second, decoding E2M1 values in registers. It reaches ~465 GB/s on cold weights.
- **CUDA graphs** replay the linear-attention layer chains to cut launch overhead (disable with `--no-graphs` in `bench`, or `BARELLM_NO_GRAPHS`).
- **Sync reduction:** the whole layer chain stays on the GPU. Host synchronizations dropped from 312 to a handful per token.

### 6. Reading the prompt (batched prefill)

Instead of feeding the prompt one token at a time, BareLLM processes it in chunks of 128 tokens:

- trunk projections run as **BF16 tensor-core GEMMs via cuBLAS**,
- linear-attention layers run a register-resident prefill scan,
- attention appends the whole chunk's K/V in one copy,
- MoE groups tokens by expert, so each expert is loaded once per chunk and multiplied against all of its tokens.

That took time-to-first-token from 1.3 s to ~0.19 s. Set `BARELLM_NO_BATCH_PREFILL` to compare with token-by-token prefill.

### 7. The n-gram table and memory pressure

Qwen4 has a large per-layer-embedding (n-gram) table. The planner prefers to keep
it in RAM. When RAM is short it moves it to VRAM or leaves it memory-mapped on disk,
where the OS page cache keeps the hot rows. This is how the engine copes with
low memory automatically: the same plan function, given smaller measurements,
makes a different placement. There is no separate "low-memory" code path.

### 8. The CPU reference: numerical ground truth

`barellm-core` contains a pure-Rust implementation of the whole model
(tokenizer, ops, NVFP4 codecs, the full decode graph). It's slow by design, but it
is the oracle. Quantization codecs have byte-exact goldens, and GPU kernels are
tested for parity against it. A build without `--features gpu` uses this path.

---

## 📏 Benchmarking (`barellm bench`)

```console
$ barellm bench                                   # default model, ~10 s of scenarios
$ barellm bench --long --label my-change          # adds a 2,048-token prefill scenario
$ barellm bench --compare bench-results/a.json bench-results/b.json
```

It loads the model once, warms up the cache, then runs three scenarios (two short
prompts and a 256-token prompt) with fixed seeds. It prints prefill/decode speed,
latency percentiles, cache hit rate and miss cost, and saves a JSON report
(default `bench-results/<timestamp>-<git-sha>.json`).

| Flag | Meaning |
|---|---|
| `--output PATH` | JSON report path |
| `--label NAME` | tag the run |
| `--context N` | context window (default 65536) |
| `--expert-cache N` | override VRAM expert slot count |
| `--vram-reserve-mb N` | VRAM reserve (default 1536; `--long` defaults to 2048) |
| `--eviction lru\|lfu-lru` | expert eviction policy (default `lru`) |
| `--no-graphs` | disable CUDA graphs |
| `--long-prompt-tok N` | length of the long scenario (default 256) |
| `--long` | also run the ~2k-token prefill scenario |
| `--compare A B` | diff two JSON reports |

## ⚙️ Configuration

**`barellm serve [model.barellm]`**: `--host H` (default 127.0.0.1), `--port P` (default 8080), `--model ID` (advertised id), `--context N` (default 65536).
Endpoints: `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (with `stream`).

**`barellm gen [model.barellm] <prompt>`**: `--max-tokens N` (default 32), `--temp T` (0 = greedy), `--seed N`, `--chat`, `--context N`.

**Other commands:** `convert <dir> [out.barellm]`, `tok encode|decode|vocab|checktok`, plus the legacy GGUF tools `quantize` / `quantize-trunk`. Run `barellm --help` for everything.

**Environment variables** (mainly for measurement):

| Variable | Effect |
|---|---|
| `BARELLM_VRAM_RESERVE_MB` | VRAM held back from the planner |
| `BARELLM_TRUNK_PLACEMENT=auto\|vram\|ram\|stream` | force the trunk placement |
| `BARELLM_EVICTION` | `lru` or `lfu-lru` |
| `BARELLM_PREFILL_ZC_MAX` | max tokens per expert for zero-copy prefill (default 2) |
| `BARELLM_NO_BATCH_PREFILL`, `BARELLM_NO_GRAPHS`, `BARELLM_NO_PIN_TIER` | turn off a single optimization |
| `BARELLM_PROFILE`, `BARELLM_PREFILL_PROF` | print timing breakdowns |

## 🧱 Project layout

```
crates/
├── barellm-cli        the barellm binary: convert, gen, serve, bench, tok
├── barellm-cuda       GPU engine: kernels (NVRTC), cuBLAS prefill, fused MoE,
│                      expert provider (VRAM LRU + pinned RAM tier), KV cache
├── barellm-core       CPU reference: dtypes, ops, NVFP4 codecs, model graph,
│                      memory planner (budget.rs), expert cache
├── barellm-container  .barellm file format
├── barellm-loader     format-agnostic weight loading
├── barellm-tok        BPE tokenizer
├── barellm-hf         Hugging Face checkpoint helpers
├── barellm-gguf       legacy GGUF reader
└── barellm-testkit    shared test helpers
docs/                  BENCHMARKS.md, STRATEGY.md, format spec, verified ground truth
bench-results/         JSON report for every benchmarked commit
tools/                 helper scripts
```

## 🧪 Development

```console
$ cargo test --workspace                               # CPU-only test suite, safe anywhere
$ cargo build --release -p barellm-cli --features gpu  # must build with zero warnings
$ ./target/release/barellm bench --label my-change     # measure, then --compare with the last JSON
```

Every performance commit carries a `Perf:` line, a bench JSON in `bench-results/`, and a row in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).
The working rules for contributors and AI agents are in [AGENTS.md](AGENTS.md).

## 🗺️ Roadmap

See [docs/STRATEGY.md](docs/STRATEGY.md) for the research behind these.

- **FP4 tensor-core MoE:** use Blackwell's native FP4 MMA instructions for expert math during prefill.
- **Continuous batching** in `serve` to serve several requests at once.
- **FP8 trunk:** halve trunk VRAM, freeing room for more expert slots.

## 📄 License

Code: **MIT** (see the workspace `Cargo.toml`).
Model: Qwen4-35B-A3B by Qwen. NVFP4 weights by NVIDIA ([nvidia/Qwen4-35B-A3B-NVFP4](https://huggingface.co/nvidia/Qwen4-35B-A3B-NVFP4)), under their own license.
Model files (`*.barellm`, `*.safetensors`) are never committed.
