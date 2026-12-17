<p align="center">
  <img src="assets/diagrams/hero.svg" width="100%" alt="Stride: an LLM inference engine built from scratch">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Apple%20Silicon-Metal%204-000000?logo=apple&logoColor=white" alt="Apple Silicon, Metal 4">
  <img src="https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white" alt="C++20">
  <img src="https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white" alt="Python 3.11">
  <img src="https://img.shields.io/badge/CMake-3.26%2B-064F8C?logo=cmake&logoColor=white" alt="CMake">
  <a href="https://github.com/darved2305/Stride/actions/workflows/checks.yml"><img src="https://img.shields.io/badge/CI-ASan%20%C2%B7%20UBSan%20%C2%B7%20TSan-2088FF?logo=githubactions&logoColor=white" alt="CI with sanitizers"></a>
  <a href="https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct"><img src="https://img.shields.io/badge/Qwen2.5-0.5B%20%C2%B7%201.5B-FFD21E?logo=huggingface&logoColor=black" alt="Qwen2.5 0.5B and 1.5B"></a>
</p>

Stride is an LLM inference engine built from scratch, from GPU kernels and memory management to serving thousands of requests. It reads the Qwen2.5 checkpoint itself, runs every transformer layer in its own Metal kernels, keeps the KV cache in its own paged allocator, batches many conversations into one GPU step and streams the answers through an OpenAI-style API.

No other inference engine runs underneath. The dependencies are a tokenizer, NumPy, Apple's Accelerate, Metal and Metal Performance Shaders. Loading, attention, caching, sampling, scheduling and serving are written here.

<p align="center">
  <img src="assets/charts/hero-stats.svg" width="100%" alt="2.1x faster first token than MLX-LM on 0.5B, 2.2x on 1.5B, 1.31x faster than llama.cpp on long prompts, no errors in a 60 minute soak">
</p>

## The problem

Running a language model on your own machine sounds simple until more than one person uses it.

| What makes it hard | Why it hurts | What Stride does |
|---|---|---|
| Every new token reads every weight | A 0.5B model in FP16 is about 1 GB of weights, read once per token. Decode speed is set by memory bandwidth, not compute. | int8 weights with one scale per 128 values, unpacked inside the GPU core right before the multiply. Half the bytes, close to half the time. |
| The KV cache grows with every token | Reserving the full context for every request wastes most of the memory, and contiguous buffers fragment. | A paged cache: 16-token pages, a page table per request, one shared pool. Memory grows a page at a time. |
| Prompts and replies are different work | A prompt is thousands of rows of matrix math. A reply is one row that waits on memory. One kernel is not good at both. | Separate kernels for each. Prompt attention runs on the GPU's matrix units (Metal 4 `matmul2d`). Decode attention splits long contexts into chunks that run side by side. |
| Many users share one GPU | Static batches wait for the slowest reply. One long prompt can freeze everyone else. One heavy user can starve the rest. | Continuous batching with chunked prompts, replies scheduled first, and a fair queue that serves the least-served API key next. |
| Many requests start the same way | System prompts and documents get recomputed for every message. | Prefix sharing: identical full pages are stored once and reused, but only within the same API key. |

## Architecture

<p align="center">
  <img src="assets/diagrams/architecture.svg" width="100%" alt="Stride architecture: serve, schedule, remember and compute layers, checked against Transformers and MLX-LM">
</p>

A request comes in over HTTP, gets checked against its key's limits and waits in the scheduler. One engine thread owns the model. On every step it asks the scheduler which rows to run (every active reply gets one row, new prompts fill the rest in chunks), reserves KV pages for them, sends one command buffer to the GPU, samples the next token for each request on four CPU threads and streams the text back. When a reply ends, is cancelled or its client disconnects, its pages go back to the pool on that same step.

The model code is layered so each level can check the one above it:

| Backend | What it is | Used for |
|---|---|---|
| `numpy` | Plain NumPy in FP32, written to be read | The reference every other backend is compared to |
| `cpu-scalar` | Hand-written C++ loops | Checking the native code without BLAS |
| `cpu` | C++ with Accelerate BLAS | Fast CPU path, Linux CI |
| `metal-fp32` | Metal kernels, FP32 storage | Checking the GPU kernels at full precision |
| `metal` | Metal kernels, FP16 storage, FP32 math | Serving |
| `metal-int8` | Metal kernels, int8 weights in groups of 128 | Serving, the fastest |

<p align="center">
  <img src="assets/diagrams/gpu-layer.svg" width="100%" alt="One transformer layer as a chain of Metal kernels">
</p>

The red boxes are kernels written for this project. `project_rotary` computes the Q and K projections, adds the bias and applies RoPE before anything is written to memory. `project_gated` multiplies the gate and up projections in one pass and applies SiLU in registers, so the large gate/up result never leaves the GPU core. Attention has two kernels: one for prompts that runs on the matrix units, and one for single tokens that splits the key range across threadgroups. Each specialized kernel checks itself at startup and falls back to the plain path if the GPU gives a wrong answer, so older Macs without the matrix units still run.

## The ideas inside

### Prefill and decode

<p align="center">
  <img src="assets/diagrams/prefill-decode.svg" width="90%" alt="A sequence growing one token per step after a single prefill step">
</p>

The first step processes the whole prompt at once and fills the cache. Every step after that adds one token per request and reads everything cached so far. The two phases have opposite bottlenecks, so Stride measures and tunes them separately.

### Continuous batching

<p align="center">
  <img src="assets/diagrams/batching.svg" width="100%" alt="Static batching leaves idle slots; continuous batching fills them with new requests">
</p>

In a static batch, a finished request leaves its slot empty until the slowest one is done. Stride rebuilds the batch on every step. A finished request frees its slot right away and a waiting one takes it.

The scheduler puts replies first, so someone already reading an answer never stalls behind another person's 2,000-token prompt. Prompts go in chunks of up to 128 rows, with at most 256 rows per step and 8 requests live. Each API key has a weight, a cap on open and active requests and a tokens-per-minute budget. The next request comes from the key that has received the least weighted work, where one decode row counts as 10 prompt rows (measured at 10.2x in int8). A request that does not fit can be passed over at most 8 times before it goes first.

On the 0.5B model:

- 8 conversations through HTTP, 200 tokens each: **1,167 tokens/s** in int8 and 796 in FP16 with greedy decoding, 1,119 and 775 with Qwen's default sampling.
- One key sends 12 long requests while another sends short chats. The short chats wait **57 ms at worst** for their first word (median 34 ms).

### Paged KV cache

<p align="center">
  <img src="assets/diagrams/paged-kv.svg" width="100%" alt="Requests map logical pages to scattered physical pages through page tables">
</p>

`pages.cpp` owns a free list of fixed pages. Each handle carries a generation number, so a stale handle is caught instead of reading someone else's data. A step reserves its pages, runs, and commits only if every layer succeeded. Free plus used always equals capacity, and the allocator is checked against a simple model of itself over 100,000 random actions.

### Prefix sharing

<p align="center">
  <img src="assets/diagrams/prefix-sharing.svg" width="100%" alt="Two chats from the same key share pages for a common prefix; another key gets its own pages">
</p>

When a page fills, the cache publishes it under its parent page, its API key and its exact token IDs. If that page already exists, the new copy is dropped and the existing one is pinned instead. A later request walks the index page by page and reuses everything that matches. If another request from the same key is still computing those pages, the newcomer waits for them instead of computing them twice.

### Split decode attention

<p align="center">
  <img src="assets/diagrams/split-decode.svg" width="100%" alt="Keys split into chunks, each chunk scored by a threadgroup, results merged with rescaling">
</p>

During decode, each new token attends to every cached key. One threadgroup per head would walk them one after another. Stride splits the keys into up to 12 chunks of at least 128 keys. Each chunk keeps its own running maximum, sum and weighted values, and `merge_rows` combines them with the usual softmax rescale. Inside a chunk, 16 lanes share each key, so their loads sit next to each other in memory. The split depends only on each row's own length, so a batched step and a single step give the same bits.

### int8 weights

<p align="center">
  <img src="assets/diagrams/int8.svg" width="100%" alt="FP16 weights quantized to int8 groups of 128 with one scale each">
</p>

Every 128 weights share one FP16 scale and are stored as int8. The GPU unpacks them right before the multiply, so the full FP16 matrix is never rebuilt in memory. Quality against FP16 is in the results below.

### Details that are easy to get wrong

- **Sampling.** Greedy, temperature, top-k, top-p, min-p and repetition penalty, in a fixed order. Random numbers come from Philox counters checked against the Random123 known answers, so the same seed gives the same text however requests are batched. The sampler finds the ranked prefix it needs without sorting all 151,936 vocabulary entries.
- **Text.** The chat template is rebuilt byte for byte from the official one. Streaming holds bytes back until they form valid UTF-8 and until a stop string can no longer match across a token boundary.
- **Loading.** The SafeTensors file is checked against a pinned SHA-256 before use. The GPU backends upload straight from the memory-mapped BF16 file one row at a time, so loading never holds a second full copy.
- **Speculation.** Prompt-lookup decoding with no draft model: guesses come from earlier text, are verified in one step and are kept only if they match greedy output exactly. Off by default.

## Everything that is implemented

<details>
<summary><b>The full list, by layer</b></summary>

**Model and math**
- Qwen2.5-0.5B-Instruct and Qwen2.5-1.5B-Instruct, pinned by revision and SHA-256. Other checkpoints are refused.
- Bounded SafeTensors reader: checked offsets, shapes and dtypes, rejects duplicate or overlapping tensors and path traversal.
- BF16 widened by bit conversion, tied embedding counted once.
- Pre-norm blocks, RMSNorm, split-half RoPE, grouped-query attention with QKV biases, SiLU-gated MLP, tied head.
- NumPy reference model with activation taps on any layer.

**Native code**
- One C++20 core with pybind11 bindings. Native errors become typed Python exceptions.
- Scalar and Accelerate CPU kernels. Linux builds run on the CPU with portable kernels.
- Metal backend in Objective-C++: FP32, FP16 and int8 weights, FP32 accumulation.
- Fused Q/K projection with bias and RoPE. Fused gate/up with SiLU, int8 unpacked in threadgroup memory.
- Prompt attention on the matrix units through Metal 4 `matmul2d`, with a simdgroup kernel as fallback.
- Split decode attention with chunk merging.
- Startup self-checks for every specialized kernel, with fallback.
- Scratch arena planned by first and last use. Debug builds poison freed memory.

**Memory**
- Paged KV cache with page tables, generations, pins and credits. Transactional reserve, commit and abort.
- Prefix index keyed by exact token IDs and API key. Idle pages evicted oldest and deepest first, with a cap per key.
- Released pages filled with NaN.

**Scheduling and generation**
- Continuous batching with chunked prompts and replies first.
- Weighted fair queuing across API keys with a limit on how often a request is passed over.
- Per-key limits on open requests, active requests and tokens per minute.
- Deadlines, cancellation and disconnects return pages on the same step.
- Multi-threaded native sampler, Philox seeds, stop strings across token boundaries.
- Prompt-lookup speculation with exact greedy acceptance and KV rollback.

**Serving**
- `stride-serve`: `/v1/chat/completions`, `/v1/completions` (text or token IDs), `/v1/models`, server-sent events.
- `POST /v1/requests/{id}/cancel`, allowed only for the key that made the request.
- API keys stored as SHA-256 digests, checked before the body is read, reloaded without a restart.
- Limits on body size, queue length, memory, time and slow readers. Overload gets an immediate 429 with `Retry-After`.
- `/metrics` in Prometheus text format, `/livez` and `/readyz`. `/livez` fails when the engine thread has died.
- Listens on localhost only.

**Tools**
- `tools/snapshot.py` downloads a pinned model and checks every file.
- `tools/oracle.py` produces reference fixtures from Transformers in its own environment.
- `bench/` measures kernels, prompts, decode, quality, other engines, HTTP load, open-loop traces and long soaks.

</details>

## Results

One Apple M6 Mac with 16 GB of memory, Qwen2.5 Instruct, the same prompt token IDs for every engine. MLX-LM 0.32.2 runs through its own `generate_step`. llama.cpp runs through `llama-bench` with its faster batch size. Each cell is the median of alternating rounds, and each Stride number is paired with the other engine's number from the same session: the 0.5B MLX-LM pairs are from December 17, the llama.cpp pairs from December 14.

<p align="center">
  <img src="assets/charts/first-token-wins.svg" width="100%" alt="Stride first token speedups: 2.24x, 2.09x, 1.39x and 1.07x over MLX-LM, 1.31x, 1.29x and 1.17x over llama.cpp">
</p>

<p align="center">
  <img src="assets/charts/first-token-fp16.svg" width="100%" alt="Time to first token, Stride paired with MLX-LM and with llama.cpp at 128 and 2,016 prompt tokens">
</p>

**Time to first token, ranked.** Lower ms is better.

| Model | Weights | Prompt tokens | Stride | Other engine | Stride is |
|---|---|---:|---:|---:|---:|
| 1.5B | FP16 | 128 | **34.7 ms** | MLX-LM 77.9 ms | **2.24x faster** |
| 0.5B | FP16 | 128 | **13.9 ms** | MLX-LM 29.1 ms | **2.09x faster** |
| 0.5B | int8 | 128 | **13.7 ms** | MLX-LM 19.1 ms | **1.39x faster** |
| 0.5B | FP16 | 2,016 | **134.9 ms** | llama.cpp 176.8 ms | **1.31x faster** |
| 0.5B | FP16 | 128 | **13.3 ms** | llama.cpp 17.2 ms | **1.29x faster** |
| 0.5B | int8 | 2,016 | **142.5 ms** | llama.cpp 166.2 ms | **1.17x faster** |
| 0.5B | FP16 | 2,016 | **125.6 ms** | MLX-LM 134.5 ms | **1.07x faster** |

Short prompts are where people feel latency most: a chat turn, a tool call, a follow-up question. That is where Stride wins by the widest margin. A short step does little besides launch kernels, and Stride keeps that path short: one command buffer per step, kernels chosen by measured row-count cutoffs, and logits computed only for the last row.

**Correctness.** Every backend is compared with Hugging Face Transformers in FP32, layer by layer, on chat, code, Unicode and page-boundary prompts, for both models. Batched, paged and shared-prefix steps give the same bits as running each request alone.

**int8 against FP16.** Perplexity rises 0.07% to 0.12% on prose, science and code (25,587 tokens each). The top token matches FP16 97.5% to 98.8% of the time. Retrieval, JSON extraction and next-line code tasks move by less than one point.

**Under load.** A 60-minute soak with 12 users and 3 keys in int8: 23,293 requests, no server errors, no cut-off streams, no pages left after drain, resident memory 4 MB lower at the end than at the start, and a fixed check prompt that gave identical output all 1,572 times. First word p50 43 ms, p95 230 ms, with 32% of prompt tokens served from shared pages.

## How it is checked

<p align="center">
  <img src="assets/diagrams/correctness.svg" width="100%" alt="Transformers fixtures compared with every Stride backend; cached, paged, batched and shared paths compared with single runs">
</p>

The reference fixtures come from Transformers 4.48.3 in a separate environment that Stride never imports. They hold rotated Q and K, V, every layer's output and the final logits, so a mismatch points at the first layer that drifts. Tolerances are fixed per model and are never loosened to let a kernel through. Native code runs under AddressSanitizer, UndefinedBehaviorSanitizer and ThreadSanitizer in CI on every push.

## Quickstart

Needs an Apple Silicon Mac, Python 3.11, [uv](https://docs.astral.sh/uv/), the Xcode command line tools and about 1 GB of disk for the 0.5B model. The Metal kernels compile when the model opens. The matrix-unit attention path needs an M5 or later on macOS 26; other Macs use the fallback kernel.

```sh
uv venv --python 3.11
uv pip sync --require-hashes requirements/locks/stride-macos-arm64.txt
uv pip install --no-deps .

.venv/bin/python -m tools.snapshot --out ~/.local/share/stride/models/qwen2.5-0.5b-instruct
export M=~/.local/share/stride/models/qwen2.5-0.5b-instruct/manifest.json

.venv/bin/stride --manifest $M --backend metal-int8 --prompt "The capital of France is" --max-tokens 20
```

The snapshot step downloads a pinned revision and checks every file's SHA-256. Add `--model Qwen/Qwen2.5-1.5B-Instruct` for the larger model. Nothing else touches the network.

Serve it:

```sh
.venv/bin/stride-serve --manifest $M --model-name qwen --port 8000

curl -N http://127.0.0.1:8000/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen","stream":true,"messages":[{"role":"user","content":"Why is the sky blue?"}]}'
```

Add `--keys keys.json` to require API keys. `--new-key NAME` creates one and prints it once.

Run the checks:

```sh
.venv/bin/python -m pytest
cmake --preset address && cmake --build build/address && ctest --test-dir build/address
```

Tests that need real weights are skipped unless `STRIDE_MANIFEST` and `STRIDE_FIXTURES` are set.

## Repository layout

```text
src/stride/
  reference/          NumPy model: ops, attention, KV, the readable version
  loading.py          bounded SafeTensors reader, BF16 conversion
  text.py             tokenizer, chat template, streaming UTF-8 and stop strings
  runtime.py          backend selection
  generation.py       prefill, decode, stops, usage
  scheduler.py        continuous batching, chunked prompts, fair order
  engine.py           the one thread that owns the model
  sampling.py         sampling order and Philox seeds
  speculation.py      prompt-lookup drafts
  server.py           stride-serve, SSE, limits, cancel, metrics
  keys.py tenants.py  API keys and per-key budgets
native/
  core/               weights, arena, paged cache, prefix index, model plan, bindings
  cpu/                scalar and Accelerate kernels, native sampler
  metal/              backend.mm and the .metal kernels
tools/                snapshot, oracle fixtures, host inventory, tuning
bench/                kernels, generation, quality, other engines, load, soak, traces
tests/                unit, integration against real weights, native C++
```

## Built on

<p align="center">
  <img src="assets/diagrams/built-with.svg" width="100%" alt="Apple Metal, C++20, Python, CMake, NumPy, FastAPI; Qwen2.5, Transformers, MLX-LM, llama.cpp">
</p>

## Tried and dropped

- **int4 weights.** Even with GPTQ and tuned scales, the top token matched FP16 only 89.7% to 93.1% of the time on this model. That misses the 95% bar, so int4 is not shipped.
- **A custom int8 matrix kernel for prompts.** It gave the same bits as the existing path but was slower than Apple's MPS multiply on every long prompt tried, so it was reverted.
- **Partial-page prefix copies.** A replay study showed that even free copies would cut first-token p95 by at most 2.8%, under the 5% bar set before the study, so the full experiment was not run.

## Where Stride is still behind

| Case | Stride | Best other engine | Stride takes |
|---|---:|---:|---:|
| Decode, 0.5B FP16, per token | 8.40 to 8.94 ms | 7.93 to 8.21 ms | 6 to 9% longer |
| Decode, 0.5B int8, per token | 4.91 to 5.38 ms | 4.61 to 4.94 ms | 7 to 9% longer |
| First token, 0.5B int8, 2,016 tokens | 129.7 ms | MLX-LM 116.5 ms | 11% longer |
| First token, 1.5B, 2,016 tokens | 415 ms FP16, 431 ms int8 | MLX-LM 387, 370 ms | 7%, 16% longer |

Decode is limited by how fast the weights stream from memory, and Stride already reads them at about 106 to 117 GB/s. On the 1.5B 2,016-token prompt, the feed-forward multiplies already run at about 18 TFLOPS on the matrix units. Prompt attention takes about 100 ms of the 415 to 431 at roughly 3.5 TFLOPS: that kernel was tuned for the 0.5B's 64-wide heads, and it is the next thing to fix. The 1.5B MLX-LM numbers come from an earlier session than Stride's.

Not built yet: GGUF loading, structured output, CUDA, more than one process or machine, and TLS. The server listens on localhost only, so put a proxy in front before exposing it. Requests are capped at 2,048 tokens by default, prompt and reply together.

The Qwen2.5 weights are licensed by their authors under Apache 2.0 and are not part of this repository.
