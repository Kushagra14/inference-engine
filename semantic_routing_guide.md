# Semantic Routing: Architecture & Reference Guide

A semantic router acts as a **traffic controller** in front of your LLMs. It inspects an incoming prompt, evaluates it against a **policy ("recipe")**, and dispatches it to the fastest/cheapest model capable of handling it reliably.

## 1. What Is the Router Model?

In most production systems, the router is **not** a generative LLM. Calling an LLM to decide which LLM to call often defeats the cost and latency benefits. Instead, routers typically use:

* **Embedding Model + Vector Similarity (Most Common):** A lightweight bi-encoder (e.g., `bge-small`, `all-MiniLM`, `text-embedding-3-small`) converts the prompt into a vector and computes cosine similarity against pre-computed example vectors for each route.
* **Lightweight Classifier:** A small encoder-only model (e.g., DeBERTa, SetFit, MLP, Logistic Regression) fine-tuned on prompt-to-model labels to output route probabilities or a complexity score ($0$ to $1$).
* **Micro-LLM / SLM (Used Sparingly):** Only used when routing requires subtle multi-turn reasoning. Typically a 0.5B–3B model constrained to emit a single classification token or JSON label.

## 2. Signals Used to Classify Requests

* **Semantic Intent (Embedding Distance):** Determines the topic or task type (e.g., code generation, SQL, casual chat, legal reasoning).
* **Lexical / Keyword Overlap (BM25 / Regex):** Catches exact technical tokens, stack traces, error codes, or code syntax.
* **Estimated Complexity / Risk:** Based on prompt length, math/code symbols, constraint counts, or multi-step verbs (*"compare, prove, refactor"*).
* **Deterministic Metadata:** User tier (free vs. enterprise), token count (context window limits), or required capabilities (vision, tool calling, JSON mode).

## 3. Routing Latency Overhead

Because routing skips text generation, its latency is minimal compared to LLM time-to-first-token (typically 300–2,000+ ms):

| Routing Method | Typical Added Latency |
| :--- | :--- |
| Deterministic rules / regex / token count | $< 1\text{ ms}$ |
| Local embedding model + in-memory vector search (FAISS/NumPy) | $5\text{–}25\text{ ms}$ |
| Local small classifier (ONNX / quantized DeBERTa) | $10\text{–}40\text{ ms}$ |
| Hosted embedding API call | $40\text{–}150\text{ ms}$ |
| Small LLM router (single-token classification) | $100\text{–}350\text{ ms}$ |

## 4. Handling Misrouting (When It Picks the Wrong Model)

Misrouting occurs in two directions:

* **Over-routing** *(simple prompt sent to a big model):* Hurts cost and latency slightly, but preserves output quality.
* **Under-routing** *(hard prompt sent to a small model):* Hurts quality and user experience.

### Standard Mitigations

1. **Deterministic Pre-Filters:** Force-route obvious high-signal prompts (e.g., code blocks, `Traceback`, `TypeError`, file extensions) before running similarity checks.
2. **Confidence Floor + Margin Check:** Avoid blind `argmax`. Require both a minimum similarity score (e.g., $\ge 0.75$) and a clear gap over the runner-up (e.g., $\text{top}_1 - \text{top}_2 \ge 0.08$). Otherwise, fall back to a stronger default model.
3. **Hybrid Scoring (Cosine + BM25):** Combine semantic embeddings with exact keyword matching so obscure library names or error codes aren't missed.
4. **Cascade Escalation (Output Safety Net):** If the chosen small model fails JSON/schema validation, hits a tool-call error, produces low log-probs, or expresses uncertainty, automatically retry on the frontier model.
5. **Feedback Loop:** Log fallbacks, escalations, and user thumbs-down signals, label them with the right route, and add them to the next version of the frozen bank.

## 5. Frozen Bank & Recipes

### What Is a Frozen Bank?

A **frozen bank** is a static, versioned collection of curated reference prompts mapped to routes (and optionally golden answers for semantic caching). It is "frozen" because embeddings are computed **offline** and kept read-only in production for predictable, testable behavior.

**Workflow to build and maintain:**

1. Collect 20–200 representative prompts per category (e.g., `simple_faq`, `coding_debug`, `deep_reasoning`).
2. Embed them once offline, attach route metadata, and store them in a read-only index (FAISS, Qdrant, or NumPy array).
3. At runtime, embed the incoming prompt and run $k$-NN similarity search against the frozen bank.
4. When updating, curate logged misses into a **v2 frozen bank**, validate against an offline eval set, and swap the index atomically.

## 6. Architecture Diagram

Below is the end-to-end production architecture combining hard recipe rules, a hybrid frozen-bank router (Cosine + BM25), confidence fallbacks, cascade escalation, and the offline feedback loop.

```mermaid
flowchart TD
    U[User Request / Prompt] --> P[Stage 1: Deterministic Pre-Filters / Recipe]
    
    P -- "Token limit / Tools / Code syntax / Enterprise" --> R_DIRECT[Direct Route]
    P -- "No hard rule matched" --> H[Stage 2: Hybrid Semantic Router]
    
    subgraph FB ["Frozen Bank (Read-Only, Versioned v1)"]
        direction LR
        VEC[(Dense Vectors\nCosine Similarity)]
        LEX[(BM25 Index\nExact Keywords)]
    end
    
    H --> VEC
    H --> LEX
    VEC --> FUSE[Score Fusion\nα · Cosine + (1-α) · BM25]
    LEX --> FUSE
    
    FUSE --> GATE{"Confidence Gate\nscore ≥ 0.75 AND\nmargin ≥ 0.08?"}
    
    GATE -- "Yes" --> TIER1[Chosen Tier Model\ne.g. Small / Specialist LLM]
    GATE -- "No (Uncertain)" --> FALLBACK[Fallback Model\nStrong Mid / Frontier LLM]
    R_DIRECT --> TIER1
    
    TIER1 --> CHECK{"Stage 3: Post-Call Check\nSchema valid? Tool OK?\nConfident?"}
    CHECK -- "Pass" --> OUT[Return Response to User]
    CHECK -- "Fail" --> ESC[Escalate & Retry on Frontier LLM]
    FALLBACK --> OUT
    ESC --> OUT
    
    GATE -. "Log uncertain" .-> LOG[(Telemetry & Feedback Logs)]
    CHECK -. "Log escalations" .-> LOG
    OUT -. "Thumbs up / down" .-> LOG
    LOG -. "Curate & Offline Eval" .-> FB
```

## 7. Comparison of Routing Strategies

| Dimension | Embedding-Based Semantic Routing | Fine-Tuned Classifier Routing | LLM Cascade Routing |
| :--- | :--- | :--- | :--- |
| **How it works** | Embeds prompt and compares against a frozen bank using cosine similarity. | Runs a fine-tuned encoder (DeBERTa, SetFit) or MLP trained on `(prompt, best_model)` pairs. | Calls the cheap model first; escalates to a larger model only if output checks fail. |
| **Added Latency** | **Low:** ~5–20 ms local; ~40–150 ms via hosted API. | **Low–Medium:** ~10–40 ms local quantized/ONNX. | **Variable:** 0 ms on tier-1 success; adds full tier-1 round-trip on escalations. |
| **Routing Accuracy** | **Good for intent/topic**; weaker on subtle reasoning difficulty. | **Highest pre-request accuracy** given enough in-domain preference data. | **Highest effective output quality** because it evaluates the actual generated answer. |
| **Maintenance Effort** | **Low:** Curate examples, tune thresholds, version the frozen bank. | **High:** Needs labeled preference data, retraining pipelines, and drift monitoring. | **Low–Medium:** Requires reliable escalation checks (log-probs, schemas, judges). |
| **Cost Profile** | Very cheap overhead; strong savings when intent maps cleanly to model tiers. | Moderate upfront labeling/training cost; near-zero inference cost once deployed. | Pays twice on escalated requests (cheap + frontier), still saves if most resolve on tier 1. |

## 8. BM25 (Best Matching 25) Explained

**BM25** is a classic keyword-based ranking algorithm used in search engines (e.g., Elasticsearch, Lucene). It scores how well a document matches a query using **exact word overlap**, improving on basic word counts and TF-IDF via three principles:

1. **Inverse Document Frequency (IDF):** Rare words (like `NullPointerException`) carry much more weight than common words (like `in` or `the`).
2. **Term Frequency Saturation ($k_1$):** Repeated occurrences help, but with diminishing returns—controlled by $k_1$ (typically $1.2\text{–}2.0$).
3. **Length Normalization ($b$):** Shorter, focused matches beat long, bloated documents containing the same word once—controlled by $b$ (typically $0.75$).

### Formula

$$\text{BM25}(D, Q) = \sum_{q \in Q} \text{IDF}(q) \cdot \frac{f(q, D) \cdot (k_1 + 1)}{f(q, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)}$$

* $f(q, D)$: Frequency of query term $q$ in document $D$.
* $|D| / \text{avgdl}$: Ratio of document length to the average document length in the collection.
* $k_1$: Controls how quickly term-frequency gains saturate.
* $b$: Controls the strength of the document-length penalty ($0$ = none, $1$ = full).

### Why BM25 Complements Embeddings

| Query Example | Embedding / Cosine Similarity | BM25 |
| :--- | :--- | :--- |
| *"my script keeps crashing"* | **Strong** — maps "crashing" $\approx$ "bug/exception" | **Weak** — fails if there is no exact word overlap |
| *"ERR_CONNECTION_REFUSED in uvicorn"* | **Weak** — rare error codes often have vague embeddings | **Strong** — locks directly onto the exact tokens |

## 9. Evaluation: Offline & Online

To trust a semantic router in production, evaluate it both **before deployment (offline)** and **continuously in traffic (online)**.

### A. Offline Evaluation (Pre-Deployment)

Build a **golden evaluation set** of 500–2,000+ historical prompts (stratified across categories and edge cases) labeled with the ground-truth optimal route or actual quality scores from both your small and frontier models.

**Core Offline Metrics:**

* **Under-Routing Rate (False Negatives — Most Critical):** Percentage of hard prompts mistakenly sent to a cheap model. Track this strictly per tier (e.g., target $< 2\text{–}5\%$).
* **Over-Routing Rate (False Positives):** Percentage of simple prompts sent to an expensive model. Impacts cost savings, not quality.
* **Cost-Savings vs. Quality Retention Curve:** Sweep your confidence threshold $\tau$ from $0.5$ to $0.95$ and plot:
  $$\text{Cost Savings} = 1 - \frac{\text{Total Routed Cost}}{\text{All-Frontier Baseline Cost}}$$
  $$\text{Quality Retention} = \frac{\text{Routed Eval Score}}{\text{All-Frontier Eval Score}}$$
* **Confusion Matrix by Route:** Reveals which categories overlap in embedding space (e.g., `sql` vs. `coding_debug`), guiding where to add better frozen-bank examples or regex rules.
* **Router Latency (P50 / P95 / P99):** Measure end-to-end routing time on target hardware before shipping.

**Offline Evaluation Checklist:**
1. Hold out an **unseen test split** that is never included in the frozen bank.
2. Run **regression tests** whenever updating the frozen bank from `v1` to `v2` or changing the embedding model.
3. Include **adversarial / ambiguous prompts** (e.g., short vague messages like *"fix this"* or mixed-intent prompts) to verify they hit the fallback model instead of getting misrouted.

### B. Online Evaluation (In Production)

Once deployed, monitor routing health continuously using shadow traffic, canary rollouts, and live telemetry:

* **Shadow Mode (0% Risk Rollout):** Route all traffic through the existing baseline while logging what the new router *would* have chosen. Compare predicted routes and latencies without affecting users.
* **A/B & Canary Experiments:** Roll out to $5\% \to 25\% \to 100\%$ of traffic. Compare against an all-frontier or prior-router control group.
* **Live Operational Metrics:**
  * **Route Distribution Drift:** Sudden spikes in fallback rate or a collapse to a single route signal distribution shift.
  * **Cascade Escalation Rate:** Track how often tier-1 outputs fail validation and trigger a retry on the frontier model. High escalation rates erase cost savings and inflate tail latency.
  * **User Signal Proxies:** Thumbs-up/down ratio, copy/accept rates, follow-up *"that didn't work / try again"* reformulations, and session abandonment.
  * **Actual Cost per Successful Task:** Include router overhead + failed tier-1 retries + frontier tokens.
* **Online Audit Sampling:** Sample $1\text{–}5\%$ of live routed requests daily, run an **LLM-as-a-Judge** (or human review) comparing the chosen tier's response against the frontier model's response, and feed disagreements back into the next frozen bank version.

## 10. Minimal Python Implementation

Below is a self-contained Python implementation demonstrating:
1. A **frozen reference bank** per route.
2. **Deterministic regex pre-filters** in the recipe.
3. **Hybrid scoring** combining cosine similarity (embeddings) and **BM25** (exact keywords).
4. **Confidence floor + margin check** falling back to a stronger model when uncertain.
5. A **post-call cascade escalation hook**.

*Dependencies:* `pip install numpy` (swap `MockEmbedder` with `sentence-transformers` or your preferred embedding API in production).

```python
import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import numpy as np


@dataclass
class RoutePolicy:
    name: str
    target_model: str
    examples: List[str]
    patterns: List[str]  # Optional deterministic regex pre-filters


@dataclass
class RoutingDecision:
    route: str
    model: str
    confidence: float
    margin: float
    reason: str


class SimpleBM25:
    """Lightweight BM25 scorer over frozen bank examples."""

    def __init__(self, corpus: List[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.docs = [self._tokenize(doc) for doc in corpus]
        self.doc_lens = [len(d) for d in self.docs]
        self.avgdl = sum(self.doc_lens) / max(len(self.docs), 1)
        self.df = Counter()
        for doc in self.docs:
            for term in set(doc):
                self.df[term] += 1
        self.n_docs = len(self.docs)

    @staticmethod
    def _tokenize(text: str) -> List[str]:
        return re.findall(r"[a-zA-Z0-9_]+", text.lower())

    def score_all(self, query: str) -> np.ndarray:
        q_tokens = self._tokenize(query)
        scores = np.zeros(self.n_docs, dtype=np.float32)
        for i, doc in enumerate(self.docs):
            tf = Counter(doc)
            dl = self.doc_lens[i]
            doc_score = 0.0
            for q in q_tokens:
                if q not in tf:
                    continue
                idf = math.log(1.0 + (self.n_docs - self.df[q] + 0.5) / (self.df[q] + 0.5))
                denom = tf[q] + self.k1 * (1.0 - self.b + self.b * (dl / max(self.avgdl, 1e-6)))
                doc_score += idf * (tf[q] * (self.k1 + 1.0)) / denom
            scores[i] = doc_score
        # Normalize to [0, 1] for hybrid fusion
        max_s = scores.max()
        return scores / max_s if max_s > 0 else scores


class HybridSemanticRouter:
    """Recipe-driven router using Regex + Cosine Similarity + BM25 + Cascade."""

    def __init__(
        self,
        policies: List[RoutePolicy],
        embed_fn: Callable[[List[str]], np.ndarray],
        fallback_model: str = "frontier-llm",
        alpha: float = 0.7,            # Weight for cosine similarity (1-alpha for BM25)
        min_score: float = 0.65,       # Confidence floor
        min_margin: float = 0.08,      # Gap between top-1 and top-2 route
    ):
        self.policies = policies
        self.policy_map = {p.name: p for p in policies}
        self.embed_fn = embed_fn
        self.fallback_model = fallback_model
        self.alpha = alpha
        self.min_score = min_score
        self.min_margin = min_margin

        # Build Frozen Bank offline once
        self.bank_texts: List[str] = []
        self.bank_routes: List[str] = []
        for policy in policies:
            for ex in policy.examples:
                self.bank_texts.append(ex)
                self.bank_routes.append(policy.name)

        self.bank_vectors = self._l2_normalize(self.embed_fn(self.bank_texts))
        self.bm25 = SimpleBM25(self.bank_texts)

    @staticmethod
    def _l2_normalize(vecs: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.maximum(norms, 1e-8)

    def route(self, prompt: str) -> RoutingDecision:
        # 1. Deterministic Pre-Filters (Recipe Hard Rules)
        for policy in self.policies:
            for pattern in policy.patterns:
                if re.search(pattern, prompt, flags=re.IGNORECASE):
                    return RoutingDecision(
                        route=policy.name,
                        model=policy.target_model,
                        confidence=1.0,
                        margin=1.0,
                        reason=f"hard_rule:{pattern}",
                    )

        # 2. Hybrid Scoring against Frozen Bank (Cosine + BM25)
        q_vec = self._l2_normalize(self.embed_fn([prompt]))[0]
        cosine_scores = self.bank_vectors @ q_vec
        bm25_scores = self.bm25.score_all(prompt)
        hybrid_scores = self.alpha * cosine_scores + (1.0 - self.alpha) * bm25_scores

        # Aggregate max score per route
        route_scores: Dict[str, float] = {p.name: 0.0 for p in self.policies}
        for route_name, score in zip(self.bank_routes, hybrid_scores):
            if score > route_scores[route_name]:
                route_scores[route_name] = float(score)

        ranked = sorted(route_scores.items(), key=lambda x: x[1], reverse=True)
        top_route, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0
        margin = top_score - second_score

        # 3. Confidence Floor & Margin Check
        if top_score < self.min_score or margin < self.min_margin:
            return RoutingDecision(
                route="fallback",
                model=self.fallback_model,
                confidence=round(top_score, 3),
                margin=round(margin, 3),
                reason="uncertain_fallback",
            )

        return RoutingDecision(
            route=top_route,
            model=self.policy_map[top_route].target_model,
            confidence=round(top_score, 3),
            margin=round(margin, 3),
            reason="hybrid_frozen_bank",
        )

    def execute_with_cascade(
        self,
        prompt: str,
        call_llm: Callable[[str, str], str],
        validator: Callable[[str], bool],
    ) -> Tuple[str, RoutingDecision, bool]:
        """Executes routed model and escalates to fallback_model if output fails check."""
        decision = self.route(prompt)
        response = call_llm(decision.model, prompt)
        escalated = False

        if decision.model != self.fallback_model and not validator(response):
            escalated = True
            response = call_llm(self.fallback_model, prompt)

        return response, decision, escalated


# --- Example Usage ---
if __name__ == "__main__":
    # Define Recipe Policies & Frozen Bank examples
    policies = [
        RoutePolicy(
            name="casual_chat",
            target_model="small-fast-llm",
            examples=[
                "hi how are you",
                "tell me a quick joke",
                "good morning",
            ],
            patterns=[],
        ),
        RoutePolicy(
            name="coding",
            target_model="coder-llm",
            examples=[
                "fix this python TypeError in my loop",
                "write a SQL query to group by user_id",
                "ERR_CONNECTION_REFUSED in uvicorn server",
            ],
            patterns=[r"```", r"Traceback", r"\b(def|class|SELECT\s+.*FROM)\b"],
        ),
    ]

    # Replace with real embedder (e.g., SentenceTransformer("BAAI/bge-small-en-v1.5").encode)
    def dummy_embed(texts: List[str]) -> np.ndarray:
        vocab = ["hi", "joke", "python", "sql", "error", "server", "uvicorn"]
        return np.array(
            [[1.0 if w in t.lower() else 0.0 for w in vocab] + [0.1] for t in texts],
            dtype=np.float32,
        )

    router = HybridSemanticRouter(policies=policies, embed_fn=dummy_embed)

    test_prompts = [
        "good morning!",
        "Traceback (most recent call last): KeyError: 'id'",
        "ERR_CONNECTION_REFUSED when starting uvicorn",
        "compare macroeconomic policy effects across emerging markets",
    ]

    for p in test_prompts:
        print(f"Prompt: {p!r}\n  -> {router.route(p)}")
```