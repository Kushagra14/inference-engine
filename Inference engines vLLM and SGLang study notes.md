# Inference engines: vLLM and SGLang study notes

*Interview prep and deep understanding · 23 December 2026*

## How to use this document

Each topic follows the same order: **what it is, why it exists, what it fixes, how it works**, then traps. Read sections 1 to 5 first. They carry most interview questions.

Sources are listed at the end. vLLM changes quickly, so check version-specific behaviour against the release you run. Benchmark numbers from the SGLang guide are that author’s measurements on specific hardware, not general rules.

## 1. The core problem

A model generates one token at a time, and each new token needs the **keys and values (K, V)** of all earlier tokens. An engine stores them in the **KV cache** so they are not recomputed.

| Phase | What happens | Usually limited by |
| --- | --- | --- |
| Prefill | All prompt tokens run at once | Compute |
| Decode | One new token per request per step | Memory bandwidth |

Almost every feature in an engine answers one of four questions:

1. Can I avoid computing something again?
2. Who gets GPU memory?
3. How do I keep the GPU busy?
4. How do I spread work across GPUs?

**Metrics:** TTFT is time to first token. TPOT is time per output token. ITL is the gap between streamed tokens. Throughput is tokens per second across all users.

## 2. vLLM architecture

### Why it is split into processes

Tokenising, HTTP handling and scheduling are Python CPU work. In one process they would contend for the same interpreter lock and leave the GPU waiting.

| Process | Job | How many |
| --- | --- | --- |
| API server | HTTP, tokenise, detokenise, stream | 1 or more |
| Engine core | Scheduler and KV cache manager | 1 per data-parallel rank |
| GPU worker | Loads weights, runs the forward pass | 1 per GPU |

Layering: `API server → EngineCore (Scheduler) → Executor → Worker → ModelRunner → Model`. With `-tp=4` that is 1 API server, 1 engine core and 4 workers.

### Scheduler

There is no separate prefill loop and decode loop. Each step the scheduler has a **token budget**. Running requests are served first, then waiting requests are admitted if budget and KV blocks allow. A long prompt is cut into chunks to fit (**chunked prefill**), so prefill and decode can share a step.

If blocks run out, a running request is **preempted**: its blocks are freed and it is recomputed later.

### Paged KV cache

**Defect it fixes:** reserving one large contiguous region per request wastes memory and fragments it.

**Fix:** memory is divided into fixed-size **blocks** (often 16 tokens). Each request has a **block table** mapping its token positions to blocks, much like virtual memory pages. Attention kernels read through that table.

### Automatic prefix caching

Each full block is hashed from its tokens **and the hash of the block before it**. A new request computes the same hashes and reuses matching blocks. Freed blocks stay reusable until evicted, least recently used first. Matching stops at the first different block, so put stable content first in prompts.

## 3. SGLang, and how it differs

### Architecture

Three parts: the tokenizer manager, the scheduler (which owns the GPU) and the detokenizer, connected by ZMQ.

### Radix tree (RadixAttention)

KV is stored in **slots** (one per token by default), indexed by a tree keyed on token sequences.

- **Reuse:** find the longest matching prefix and compute only the rest. At least the last prompt token is always computed, because its logits are needed.
- **Eviction:** when the pool is short, remove the least recently used **unlocked leaves**. Running requests lock their path.

### Admission forecast and retraction

**Problem:** answer length is unknown at admission. Reserving the maximum wastes memory. Reserving nothing risks running out mid-decode.

**Fix:** running requests are charged `remaining max_new_tokens × new_token_ratio`. A new request must fit its input plus its full maximum. The ratio starts at 0.7 and falls while things go well. If the pool fills, a request is **retracted** to the waiting queue and the ratio jumps up. `ignore_eos` requests are charged at 1.0.

Example: with 1,000 tokens free and 700 held back, a request needing 500 waits, although 1,000 slots are physically empty. The difference from vLLM is the **admission rule**, not blocks versus slots.

### Side by side

| Topic | vLLM | SGLang |
| --- | --- | --- |
| KV unit | Blocks | Slots |
| Prefix lookup | Chained block hashes | Radix tree |
| Admission | Allocates as tokens arrive | Forecasts future output |
| When short of memory | Preempt | Retract |

The guide’s head-to-head (Qwen3-8B on one L4) tied on normal loads. With a full pool, vLLM gave new users a first token sooner and SGLang gave running users smoother streams. With mixed prompt lengths arriving one by one, vLLM led on both until SGLang’s `--enable-mixed-chunk` was turned on.

## 4. Memory: sizing and data types

### Cost per token

`bytes = 2 (K and V) × KV heads × head dim × layers × bytes per value`

Qwen3-0.6B in 16-bit: 2 × 8 × 128 × 28 × 2 = 114,688 bytes. For 64 requests × 3,000 tokens that is about 22 GB in 16-bit, or 11 GB in FP8.

Size the pool from **peak load**, not from free memory. Leave room for activations. If only 11% of the pool is used, a bigger pool changes nothing.

### FP8 KV with BF16 weights

1. K and V are computed in BF16.
2. They are divided by a scale, rounded to FP8 and stored.
3. The kernel reads FP8, converts **on the chip**, and computes attention with a BF16 query.

- **Gain:** about 2 times the KV capacity, and half the KV bytes read.
- **Loss:** rounding happens at write time and converting back does not recover it. A value of 0.7183 becomes about 0.6875.
- **Scale:** E4M3 tops out at 448. A bad scale clips large values or erases small ones.
- **Trap:** a separate dequantise pass writes BF16 copies to memory. For 1 GB of FP8 KV that is 5 GB of traffic against 2 GB for plain BF16.
- **Cost in prefill:** the conversion is tiny next to the matrix multiplies.

### HiCache and offloading

Evicted KV can move to host RAM or storage and be copied back instead of recomputed. It helps only when the prefixes users return to do not fit on the GPU. vLLM does the same through KV connectors.

## 5. Keeping the GPU busy

### Overlap (asynchronous) scheduling

**Defect:** the CPU and GPU take turns, so the GPU idles while the CPU prepares the next batch.

**Fix:** while the GPU runs batch N, the CPU prepares batch N+1. The tokens N will produce are left as placeholders that the GPU fills. While N+1 runs, the CPU handles N’s results. A request that finished in N may get one wasted token.

### Chunked prefill

A long prompt runs in pieces. K and V of each chunk are stored in the normal cache, and later chunks attend to them. The first output token appears after the last chunk.

### CUDA graphs

**Defect:** each step launches many small kernels from Python, and launching costs CPU time.

**Fix:** record the launches once for a given shape and replay them with one call. Costs startup time and GPU memory. Gains are small when reading weights dominates the step.

### Speculative decoding

A cheap drafter guesses several tokens and the target model checks them in one pass, keeping the correct prefix. It saves weight reads, but the drafter and its KV take memory, which can hurt large batches.

### Structured output

A grammar (from a JSON schema, regex or EBNF) is compiled once and cached. Each step the CPU builds a **mask over token ids**, banned logits are set to minus infinity, softmax and sampling run, and the grammar state advances. It guarantees format, not truth.

## 6. vLLM model runner

### What it is

The object in each worker that turns the scheduler’s decision into a GPU forward pass: it builds input tensors (token ids, positions, block tables, sampling settings), sets attention metadata, runs the model or replays a CUDA graph, then samples.

### Why a second version (MRV2)

The first runner gained features it was not designed for, especially async scheduling.

| Defect in V1 | MRV2 fix |
| --- | --- |
| Persistent state tensors doubled as model inputs, so joins and finishes forced reordering | Each request owns a fixed row. Inputs are gathered from that state on the GPU |
| Async added afterwards, protected by barriers | Designed async-first, with no CPU sync points in the loop |
| Large tables such as block tables are costly to move | Copy only the changes and apply them with one kernel (`StagedWriteTensor`) |
| Input preparation and sampling work in Python and large tensors | Triton kernels prepare inputs and sample |
| `dummy_run` did profiling, compile, graph capture and warmup | CUDA graph capture has its own explicit manager |

The design document describes MRV2 as not yet feature-complete, so check which runner your model uses.

### Life of one step

1. Apply the scheduler’s changes to persistent state.
2. Build this step’s input batch.
3. Choose execution: a matching CUDA graph, or eager.
4. Run the model. Attention reads and writes KV through block tables.
5. Project to logits, apply masks and penalties, sample.
6. Return tokens to the engine core.

## 7. torch.compile in vLLM

### What it is and why

**Defect of eager PyTorch:** every operation is dispatched from Python and launches its own kernel. Small operations such as norm, multiply and activation each read and write GPU memory.

**Fix:** capture the model as a graph and compile it, so neighbouring operations can be **fused** and Python overhead drops.

| Stage | Job |
| --- | --- |
| Dynamo | Traces the Python `forward` into a graph |
| Graph passes | Rewrite and split the graph, including vLLM fusion passes |
| Inductor | Generates fused Triton kernels from the graph |
| CUDA graphs | Record the launches of the compiled pieces and replay them |

Compilation and CUDA graphs solve different problems: Inductor makes better kernels, CUDA graphs make launching them cheaper.

### Guards, the central issue

A **guard** is a check Dynamo adds for an assumption made while tracing, such as a shape or a Python value. If a later call fails the check, PyTorch **recompiles**.

In a server that is unacceptable: one request would stall everyone while a compile runs. vLLM’s rule is that **all compilation finishes before serving**, and no request triggers a new one. It gets there like this:

1. **Opaque custom ops.** The whole attention operation is wrapped as `torch.ops.vllm.unified_attention_with_output`. Dynamo sees one node and never traces the KV cache logic, block tables or backend choice inside it, so none of that can create guards. The model is still captured as one full graph.
2. **Dynamic shapes.** The number of tokens in a batch is marked as symbolic, so one compiled graph serves many sizes. Source code marks this on the model’s `forward` (the `support_torch_compile` decorator).
3. **Guard dropping.** After compiling, vLLM’s backend reuses the compiled code without re-checking the guards.

| Dynamic shape mode | Behaviour |
| --- | --- |
| `backed` (default) | Fastest. Guards may be added and then ignored, which can be unsound |
| `backed_size_oblivious` | Middle ground, experimental |
| `unbacked` | Guaranteed not to be guarded. May miss optimisations or raise data-dependent errors |

**The risk to mention in an interview:** dropping guards is safe only if the model really behaves the same for all inputs. A Python branch on a value that changes between requests gets baked in from tracing, and the server returns wrong results with no error. Tensor-level operations such as `torch.where` avoid this.

### Why the graph is split at attention

The operations between two attention calls are simple per-token work and easy to capture in a CUDA graph. Attention is harder. vLLM can therefore use:

- **Piecewise CUDA graphs:** capture the pieces between attention calls and run attention eagerly. Flexible, and used for prefill or mixed batches.
- **Full CUDA graphs:** include attention when the backend supports it. Mainly for uniform decode batches.

### Cache, sizes and debugging

- Compiled artifacts are cached on disk under a key built from the configs and the traced source files, so a code change triggers a rebuild.
- `compile_sizes` compiles tuned kernels for exact batch sizes. Autotuning is slow, so it is off by default.
- If output looks wrong, try `VLLM_DISABLE_COMPILE_CACHE=1`, then `--enforce-eager`. If eager is correct, suspect compilation or graphs.

## 8. Custom kernels: not everything goes through Inductor

**Why:** a general compiler cannot match hand-written kernels for attention, mixture-of-experts or some quantised operations. Hardware vendors also need their own.

There are three routes, often mixed in one model:

| Route | Who writes the kernel | Typical use |
| --- | --- | --- |
| Inductor fusion | Compiler | Norms, activations, element-wise chains |
| `CustomOp` with a platform method | vLLM or a plugin author | `forward_cuda`, `forward_hip`, `forward_native` and so on |
| Library kernels behind an opaque op | FlashAttention, FlashInfer and others | Attention, MoE |

`CustomOp` classes register by name, and `compilation_config.custom_ops` enables or disables them. A subtle point: **when the Inductor backend is active, custom ops are disabled by default**, so Inductor can fuse the native PyTorch version. Attention backends are selected separately.

To keep your own kernel opaque to the compiler, register it as a torch custom op. The fake implementation tells the tracer the output shape without running the kernel. This is a generic PyTorch sketch, not vLLM code:

```python
@torch.library.custom_op("demo::scaled_mul", mutates_args=())
def scaled_mul(x, y, scale: float) -> torch.Tensor:
    return my_triton_kernel(x, y, scale)

@scaled_mul.register_fake
def _(x, y, scale):
    return torch.empty_like(x)
```

**Trade-off:** an opaque op is under your control, but the compiler cannot fuse across its boundary.

## 9. Parallelism

| Type | What is split | Shortage it fixes |
| --- | --- | --- |
| Tensor (TP) | Matrices inside each layer | Model too big or slow for one GPU |
| Pipeline (PP) | Groups of layers | Model too big |
| Data (DP) | Requests across copies | Too many users |
| Expert (EP) | MoE experts | Too many experts |
| Prefill context (PCP) | A long prompt’s tokens | Slow prefill |
| Decode context (DCP) | KV cache by sequence position | KV duplication and long-context decode |

### Prefill context parallel (PCP)

**Defect:** prefill work grows roughly with the square of prompt length, so long prompts have a high TTFT. Extra TP does not split the sequence.

**How it works:**

- The scheduler does not know about PCP. Each rank cuts its share from the global batch in the model runner and pads it (a **virtual batch**).
- A contiguous split is unbalanced, because late tokens attend to much more. Each rank gets one early chunk and one late chunk (**head-tail**).
- New K and V are gathered so each rank has the full cache (when DCP is 1), and outputs are gathered back into order.
- Decode requests are shared out round-robin.

PCP multiplies the number of GPUs. It runs on MRV2 and targets MLA models such as the DeepSeek family.

### Decode context parallel (DCP)

**Defect:** when TP is larger than the number of KV heads (MLA, or GQA with few KV heads), several GPUs store identical KV.

**How it works:**

- Token positions are dealt round-robin across DCP ranks, so each stores only part of each sequence. A contiguous split would push every new token onto the last rank.
- One block id covers `block size × DCP` tokens across the group, so the scheduler manages one shared set of block tables.
- KV stays local. Ranks exchange queries and partial results instead.
- Each rank produces a partial output and the log of its softmax denominator (**LSE**). These are combined to give the exact full attention result: with `w_r = exp(LSE_r - max LSE)`, the output is `sum(w_r × O_r) / sum(w_r)`.

DCP adds no GPUs. It raises KV capacity and lowers TPOT on long sequences, but the extra communication can **raise** TPOT on short ones. PCP and DCP can be combined, with more restrictions on model and backend support.

## 10. Disaggregated prefill and decode

### What and why

**Defect:** a large prefill sharing a GPU with decoding causes pauses in other users’ streams.

**Fix:** run prefill and decode as separate instances and move the KV between them. Each side can have its own parallelism and be scaled on its own.

It controls tail ITL and lets TTFT and ITL be tuned separately. vLLM’s documentation states that it **does not improve throughput**, and marks the feature experimental.

### In vLLM

```
router -> prefill instance (kv_producer) --KV via connector--> decode instance (kv_consumer)
```

- A **connector** moves KV: NixlConnector, MooncakeConnector, LMCache and others, set with `--kv-transfer-config`.
- One part runs beside the scheduler and plans transfers. Another runs in the workers and executes them, layer by layer.
- `enable_kv_checksum` verifies transferred blocks. `kv_load_failure_policy` chooses to fail or recompute.

**Trap:** a broken transfer can still return HTTP 200 with empty or wrong text (the SGLang guide saw this in one test). Check output content and token counts, not status codes alone.

**Disaggregation and parallelism are independent:** one says where each phase runs, the other how work is split inside each instance.

## 11. Tuning and diagnosis

| Symptom | Likely cause | Try |
| --- | --- | --- |
| Preemptions or retractions | KV pool full | More memory fraction, FP8 KV, lower concurrency |
| High TTFT, long prompts | Prefill compute | Prefix caching, PCP, more prefill capacity |
| Uneven ITL | Prefill interfering with decode | Chunk size, mixed chunks, disaggregation |
| Slow decode, pool mostly empty | Weight reads | Weight quantisation, batching, speculative decoding |
| Low cache hit rate | Changing text early in prompt | Move ids and dates to the end |
| Slow startup | Compile and graph capture | Keep the compile cache, capture fewer sizes |

Order of work: read the startup log, set memory, set concurrency, load test with real prompt lengths, then change one thing at a time and repeat runs.

## 12. Interview questions

**Why is decode memory-bound?** Each step does little arithmetic but must read the weights and each request’s KV.

**Why paged KV?** It removes contiguous reservation and fragmentation, and enables sharing.

**Block hashing or radix tree?** Hashing matches whole blocks with cheap lookups. A tree matches at token level and orders eviction by branch.

**Preemption or retraction?** Both free a running request’s KV under pressure. The bigger difference is at admission, where SGLang reserves for forecast output.

**What does a guard do, and why drop them?** It protects a tracing assumption and triggers recompilation when broken. Servers cannot afford that pause, so vLLM compiles up front and must then keep behaviour input-independent.

**CUDA graph or torch.compile?** Compile generates fused kernels. CUDA graphs replay launches.

**When does DCP hurt?** Short sequences, where communication costs more than the KV reads it saves.

**Does disaggregation raise throughput?** Not by itself. It isolates latency and allows separate scaling.

**FP8 KV: does attention run in FP8?** In the setup described here, values are converted on the chip and combined with BF16 queries. Precision was lost when they were stored.

**A server is slow. What first?** Identify the limit: queue length, KV usage, preemptions, TTFT against TPOT. Then pick the lever.

## 13. llm-d (to be added)

Questions to answer while reading:

- How does it choose a replica: cache contents, load or both?
- How does it learn what each replica has cached?
- How does it deploy prefill and decode separately?
- What happens when a replica or a KV transfer fails?

## 14. Semantic routing (to be added)

This is a different decision from llm-d: **which model** should answer, not which replica.

- What signal classifies a request?
- How much latency does routing add?
- What happens when it picks the wrong model?

## Sources

- [Inside SGLang (Rohit Ghumare)](https://rohitghumare.com/guides/inside-sglang/)
- [vLLM architecture overview](https://docs.vllm.ai/en/latest/design/arch_overview/)
- [Model Runner V2 design](https://docs.vllm.ai/en/latest/design/model_runner_v2/)
- [torch.compile integration](https://docs.vllm.ai/en/latest/design/torch_compile/)
- [CustomOp](https://docs.vllm.ai/en/latest/design/custom_op/)
- [Context parallelism](https://docs.vllm.ai/en/latest/design/context_parallel/)
- [Disaggregated prefilling](https://docs.vllm.ai/en/latest/features/disagg_prefill/)
