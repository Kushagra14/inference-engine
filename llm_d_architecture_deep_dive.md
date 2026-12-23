# Deep Dive into `llm-d`: Distributed LLM Inference Architecture

> **Reference:** [https://llm-d.ai/docs/architecture](https://llm-d.ai/docs/architecture) (v1.1 / v1.0 GA)

This guide consolidates **why `llm-d` is needed**, how it abstracts workers and inference engines, how **KV caches**, **CUDA graphs**, and **policy/RBAC controls** work, how **Gateway + EPP (`ext-proc`)** routes requests, and how multi-node GPU workers and heterogeneous workloads are orchestrated in production.

---

## 1. Why `llm-d` Is Needed (The Core Problem)

Traditional Kubernetes load balancers (Services, Ingress, round-robin L7 proxies) were designed for **stateless web servers** where every request costs roughly the same compute. **LLM inference breaks those assumptions:**

1. **Compute vs. Memory Asymmetry:** The **Prefill** phase (reading the prompt) is compute-bound, while the **Decode** phase (generating tokens one by one) is memory-bandwidth-bound. Mixing both on the same GPU worker causes latency spikes.
2. **Stateful KV Cache Affinity:** Recomputing the Key-Value (KV) cache for shared system prompts or multi-turn conversations wastes massive GPU compute. Round-robin routing destroys cache hit rates.
3. **Heterogeneous Engines & Hardware:** Teams want to mix and match **vLLM**, **SGLang**, and **TensorRT-LLM** across different GPU types and topologies without rewriting their API gateway or routing logic.
4. **Enterprise Governance & Multi-Tenancy:** Production platforms need fair-share scheduling, priority queuing, SLO-aware routing (TTFT / TPOT), RBAC, and multi-tenant isolation.

**`llm-d` solves this by sitting on top of Kubernetes** (built on the **Gateway API Inference Extension / GAIE**) and cleanly separating:
* **The Control / Routing Plane** (L7 Proxy + Endpoint Picker + Flow Control + Policies)
* **The Compute / Data Plane** (Model Servers running vLLM, SGLang, or TensorRT-LLM, managed as orchestrated GPU worker groups)

---

## 2. High-Level Architecture Diagram

```text
                        [ Clients: OpenAI API / Multimodal / Batch / Async ]
                                                 |
                                                 v
+---------------------------------------------------------------------------------------------------+
|                                   1. ROUTER & POLICY PLANE                                        |
|                                                                                                   |
|   +------------------+   ext-proc   +---------------------------------------------------------+   |
|   |  L7 Proxy (GAIE) |<------------>|               Endpoint Picker (EPP)                     |   |
|   |  - Auth / TLS    |    (gRPC)    |  - Request Handling (Parsing, Headers, Admission)       |   |
|   |  - Gateway API   |              |  - Flow Control (Multi-priority queues, Fair-share)     |   |
|   |  - Model Routing |              |  - Filter-Score-Pick Pipeline (YAML Plugins)            |   |
|   +--------+---------+              |  - Latency Predictor (Online ML for TTFT / TPOT SLOs)   |   |
|            |                        |  - Data Layer (Live Telemetry + K8s API + KV Index)     |   |
|            |                        +----------------------------+----------------------------+   |
+------------|-----------------------------------------------------|--------------------------------+
             | Routes to selected Pod                              | Watches Metrics & KV Events
             v                                                     v
+---------------------------------------------------------------------------------------------------+
|                       2. INFERENCE POOL & ORCHESTRATION (LWS / DisaggregatedSet)                  |
|                                                                                                   |
|  +---------------------------+      RDMA / NIXL / Mooncake       +----------------------------+   |
|  |   Prefill Worker Group    | --------------------------------> |   Decode Worker Group      |   |
|  |  (Compute-bound GPUs)     |        (KV Cache Transfer)        |  (Memory-bandwidth GPUs)   |   |
|  |                           |                                   |                            |   |
|  |  [vLLM | SGLang | TRT-LLM]|                                   | [vLLM | SGLang | TRT-LLM]  |   |
|  +-------------+-------------+                                   +-------------+--------------+   |
|                |                                                               |                  |
+----------------|---------------------------------------------------------------|------------------+
                 |                                                               |
                 v                                                               v
+---------------------------------------------------------------------------------------------------+
|                             3. TIERED KV CACHE & PEER-TO-PEER SHARING                             |
|                                                                                                   |
|     [ GPU HBM (L1) ]  <--->  [ Host CPU RAM (L2) ]  <--->  [ Local NVMe / SSD (L3) ]              |
|                                      ^                                                            |
|                                      |  P2P KV-Cache Sharing (Pull prefix blocks from peers)      |
|                                      v                                                            |
|                         [ Other Worker Pods in the InferencePool ]                                |
+---------------------------------------------------------------------------------------------------+
```

---

## 3. The 7 Core Functional Areas of `llm-d`

### 3.1 Router (Intelligent Entry Point)
Instead of writing a custom network proxy from scratch, `llm-d` extends standard L7 proxies using Kubernetes **Gateway API Inference Extension (GAIE)**:
* **`InferencePool` (CRD):** Bridges Gateway routing rules with backend model server pods using label selectors and attaches the `ext-proc` (external processor) hook.
* **L7 Proxy:** Accepts incoming requests (e.g., `/v1/chat/completions`), matches the route by model name (or default fallback), and asks the **Endpoint Picker (EPP)** where to send them via gRPC `ext-proc`.
* **Endpoint Picker (EPP):** The brain of `llm-d`. Runs Request Handling, Flow Control, the `Filter → Score → Pick` pipeline, Latency Predictor (TTFT/TPOT), and the real-time Data Layer.

### 3.2 Model Servers (Connecting Different Inference Engines)
`llm-d` abstracts routing and orchestration from the inference engine itself. You connect different engines by deploying them as backend pods inside an `InferencePool` that expose standard telemetry and metrics to the EPP:

| Engine | Key Capabilities in `llm-d` | KV Transfer / Cache Tech |
| :--- | :--- | :--- |
| **vLLM** | Default engine; PagedAttention, wide expert parallelism, dynamic LoRA serving | Native tiered offloading + `NixlConnector` (RDMA) for P/D disaggregation |
| **SGLang** | High-performance serving with RadixAttention & prefill bootstrap room coordination | HiCache (hierarchical caching) + Mooncake / NIXL transfer backends |
| **TensorRT-LLM** | NVIDIA's `trtllm-serve` with optimized In-Flight Batching and specialized kernels | Optimized TensorRT-LLM KV & engine runtime |

### 3.3 Disaggregation & Wide Expert Parallelism
* **Prefill / Decode (P/D) Disaggregation:** Prefill workers crunch the input prompt (compute-bound) while Decode workers generate output tokens (memory-bound). Once prefill finishes, the computed KV cache is shipped to the decode worker over high-speed **RDMA** (`NIXL` / `Mooncake`).
* **Wide Expert Parallelism (for MoE models):** Coordinates data-parallel attention and expert-parallel MLP layers across multi-node slices with rank-aware routing.

### 3.4 KV Cache Management
Turns KV cache from an isolated pod resource into a **cluster-wide resource**:
* **Prefix-Cache Aware Routing:** Steers requests with shared prefixes to pods that already hold those KV blocks.
* **KV-Cache Indexing:** Event-driven tracking inside the EPP knowing *which* pods hold *which* cached blocks in real time.
* **Tiered KV Offloading:** Extends cache capacity beyond GPU HBM into **CPU RAM** and **SSD**.
* **P2P KV-Cache Sharing:** Pulls cached prefix KV blocks directly from a peer worker's CPU tier instead of recomputing them.

### 3.5 Model Server Orchestration (Managing "X GPUs" & Separate Workers)
When you want specific GPU allocations (e.g., *"Give this model slice $X$ GPUs across 2 nodes"*), `llm-d` relies on two Kubernetes custom resource controllers:
* **`LeaderWorkerSet` (LWS):** Deploys multi-node accelerator pod groups with leader-worker topology, **gang scheduling** (all pods start together), and **all-or-nothing restart semantics**.
* **`DisaggregatedSet`:** Orchestrates multi-role topologies (such as separate Prefill and Decode pools) as **synchronized, versioned slices** for zero-downtime upgrades.

### 3.6 Autoscaling (SLO-Aware)
* **KEDA + EPP Metrics:** Scales pods based on real-time queuing signals exported by the EPP (queue depth, pool saturation, token backlog).
* **SLO-Aware Autoscaling:** Closed-loop scaling based on remaining latency headroom against TTFT/TPOT SLO targets.

### 3.7 Batch and Async Serving
* **Batch Gateway:** OpenAI-compatible Batch API (`/v1/batches`, `/v1/files`) for offline/batch inference jobs.
* **Async Processor:** Lightweight dispatch agent pulling tasks from message queues (Redis, Pub/Sub) and metering dispatch against the Router's **Flow Control** so background work only uses spare capacity.

---

## 4. Policy Controls, RBAC & Multi-Tenancy

Policy and access controls operate across **three complementary layers**:
1. **Gateway / L7 Proxy (Access Layer):** Enforces TLS, JWT/OAuth authentication, API keys, and model-level access rules before a request enters an `InferencePool`.
2. **EPP Flow Control (Inference Layer):** Extracts tenant/priority headers, enforces admission control (`429` shedding under overload), applies multi-priority queuing (e.g., interactive chat > batch), and enforces fair-share scheduling across tenants.
3. **Kubernetes RBAC (Infrastructure Layer):** Controls *who* can create or modify `InferencePool`, `LeaderWorkerSet`, `DisaggregatedSet`, `HTTPRoute`, and EPP policy YAML manifests.

---

## 5. Model Storage, CUDA Graphs & Worker Lifecycle

`llm-d` **does not** store model weights or CUDA graphs inside the Router or EPP. Those belong strictly inside the Model Server pods:
1. **Model Storage & Loading Phase:** Model weights live in external object storage (S3, GCS, Hugging Face) or shared persistent volumes / NVMe caches. When Kubernetes (`LWS` or `DisaggregatedSet`) schedules a worker pod requesting $X$ GPUs, the container pulls weights, shards them across the assigned GPUs, and loads them into GPU HBM. **During startup, the pod is not `Ready` and receives no traffic.**
2. **CUDA Graph Capture & Storage:** CUDA graphs are compiled and held **in GPU memory inside each model server process** (`vLLM`, `SGLang`, or `TensorRT-LLM`) during startup/warmup. They eliminate CPU kernel-launch overhead during decode steps and are tied to that specific worker's GPU memory addresses and batch sizes—they are not shared across pods.

---

## 6. Inter-Engine Serving & GPU/Engine Selection

### 6.1 Is Inter-Inference-Engine Serving Possible?
Yes, in two distinct patterns:
1. **Multi-Engine Pools (Side-by-Side Serving):** You can run `vLLM`, `SGLang`, and `TensorRT-LLM` across different pods in the same cluster (e.g., vLLM serving Model A, SGLang serving Model B or a specialized variant). The `llm-d` Router sits above them using standardized telemetry and OpenAI-compatible APIs.
2. **Cross-Engine Prefill/Decode (P/D) Handoff:** Doing Prefill in one engine (e.g., SGLang) and Decode in another (e.g., vLLM) requires identical KV-cache memory layout and transfer protocols (`NIXL` over RDMA or `Mooncake`). In production, Prefill and Decode are almost always kept on the **same engine type** (e.g., vLLM → vLLM) to guarantee layout compatibility and avoid conversion overhead.

### 6.2 Who Selects the GPU and Inference Engine?
Selection happens in **two distinct phases**:
* **Deployment Time (Platform Engineer + Kubernetes — Static):**
  * **Engine:** Defined by the container image (`vllm`, `sglang`, `trtllm-serve`) inside `LeaderWorkerSet` or `DisaggregatedSet`.
  * **GPU:** Enforced by standard Kubernetes scheduling (`nodeSelector`, `tolerations`, `resources.limits["nvidia.com/gpu"]`, accelerator labels like H100, H200, B200, AMD ROCm, Intel Gaudi).
  * **Variants:** Pods are logically labeled inside an `InferencePool` (e.g., `role: prefill`, `role: decode`, `tier: h200`).
* **Request Time (`llm-d` Router / EPP — Dynamic):**
  * Once pods are running, the EPP picks *which already-running pod* (and therefore which GPU slice/engine) handles each incoming request based on live KV-cache affinity, queue depth, and predicted latency SLOs.

---

## 7. Deep Dive: Gateway + EPP (`ext-proc`) Flow

```text
User Request (POST /v1/chat/completions)
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│  L7 Proxy / Gateway (Data Plane, e.g., Envoy)            │
│  • TLS, Auth/RBAC, HTTP/2 SSE token streaming            │
│  • Matches route to GAIE InferencePool                   │
└──────────────┬───────────────────────────────────────────┘
               │  1. gRPC ext-proc call (headers/metadata)
               ▼
┌──────────────────────────────────────────────────────────┐
│  Endpoint Picker (EPP) — The Routing Brain               │
│  • Request Inspection & Admission Control (429 shedding) │
│  • Flow Control (Multi-priority, Fair-share queuing)     │
│  • Data Layer (Live metrics + KV-Cache Indexer)          │
│  • Latency Predictor (Online ML for TTFT / TPOT)         │
│  • Pipeline: Filter ──► Score ──► Pick                   │
└──────────────┬───────────────────────────────────────────┘
               │  2. Returns target Pod IP (or P+D pair)
               ▼
┌──────────────────────────────────────────────────────────┐
│  L7 Proxy forwards request directly to chosen Pod IP     │
│  (vLLM / SGLang / TensorRT-LLM on H100 / H200 / B200)    │
└──────────────────────────────────────────────────────────┘
```

### Core Responsibilities of the EPP
1. **Request Inspection & Admission Control:** Reads headers (tenant, priority, model) and prompt length to admit, queue, or shed (`429`) requests under overload.
2. **Flow Control:** Multi-priority queues and fair-share scheduling across tenants.
3. **Real-Time Telemetry & KV-Cache Indexing:** Tracks live queue depth, GPU HBM usage, token backlog, and which pods hold cached prefix KV blocks.
4. **Latency Prediction:** Online ML regression models estimating TTFT and TPOT per candidate pod.
5. **Filter → Score → Pick Pipeline:**
   * **Filter:** Drops unhealthy, overloaded, or mismatched pods (wrong role/variant/LoRA).
   * **Score:** Ranks remaining pods by prefix KV-cache hit rate, load, and latency headroom.
   * **Pick:** Returns the single best Pod IP (or Prefill + Decode pair) back to the Gateway via gRPC `ext-proc`.

### Why Split Gateway and EPP via `ext-proc`?
* **No Reinventing the Proxy:** Reuses battle-tested L7 proxies (like Envoy) for TLS, connection pooling, RBAC, and SSE token streaming.
* **Sub-millisecond Control Plane:** Only request headers/metadata pause briefly for the gRPC `ext-proc` lookup; the heavy request/response stream stays on the fast L7 data plane.
* **Pluggable Intelligence:** Swap or tune EPP plugins declaratively in YAML without touching or restarting the Gateway proxy.

---

## 8. Is Routing Automatic, Declarative, or Input-Driven?

Routing is **automatic by default** and customized via **declarative YAML**—you do **not** put routing logic inside user prompts:

1. **Out-of-the-Box (Automatic):** With default `InferencePool` + EPP settings, the router automatically inspects healthy pods, queue depths, and prefix cache hits to pick the best pod.
2. **Declarative Policy (YAML Config — Most Common):** Configure the EPP's `Filter → Score → Pick` pipeline, plugin weights (e.g., KV-cache affinity vs. queue depth), and tenant priority rules in YAML.
3. **Optional Request Headers (Input):** Clients optionally pass lightweight metadata (`model`, `x-tenant-id`, priority class). The prompt text itself is only inspected passively by the KV-Cache Indexer to check for cached prefix blocks.

### Default Model Fallback & No Semantic Routing
* **Model Matching & Default Fallback:** The Gateway matches the incoming `model` field to its corresponding `InferencePool`. If a client **does not specify a model**, it routes to whatever **default fallback `InferencePool` / model** the Gateway is configured with (or returns a `400`/`404` if no fallback route exists).
* **No Semantic Routing in `llm-d`:** `llm-d` does **not** perform semantic routing (it does not inspect prompt *meaning* to decide between a coding model vs. a chat model). It routes strictly on **model name, headers/policies, KV-cache locality, GPU load, and predicted latency SLOs**.

---

## 9. Summary Cheat Sheet: Who Owns What?

| Responsibility | Handled By |
| :--- | :--- |
| Auth, TLS, API Routing, Default Fallback, `InferencePool` | **L7 Proxy (Gateway API Inference Extension)** |
| Smart Routing, Priority Queues, Fair-Share, Latency Prediction | **Endpoint Picker (EPP) via gRPC `ext-proc`** |
| Tracking KV Cache locations & coordinating P2P sharing | **EPP Data Layer + KV-Cache Indexing** |
| Weight loading, PagedAttention/RadixAttention, **CUDA Graphs**, LoRA | **Model Servers (`vLLM` / `SGLang` / `TensorRT-LLM`)** |
| Requesting $X$ GPUs, multi-node gang scheduling, P/D versioned rollouts | **`LeaderWorkerSet` (LWS) & `DisaggregatedSet`** |
| Offline/Batch & Message-Queue workloads | **Batch Gateway & Async Processor** |