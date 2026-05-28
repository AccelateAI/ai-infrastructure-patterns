# ai-infrastructure-patterns

Production infrastructure patterns for AI systems — the plumbing that makes LLM applications reliable, cost-controlled, and scalable. Five patterns, each standalone, each solving a real operational problem.

Built by [Accelate](https://github.com/AccelateAI) — AI engineering for startups.

---

## Architecture

```mermaid
graph TD
    Client["Client Request"]

    subgraph Intake["Request Intake"]
        Client --> CB["Circuit Breaker\n(fail fast on outage)"]
        CB --> Router["Model Router\n(route by complexity)"]
        Router --> Cache["Semantic Cache\n(skip LLM if similar)"]
    end

    subgraph Execution["Execution"]
        Cache -->|miss| Queue["Async Job Queue\n(decouple + bound concurrency)"]
        Cache -->|hit| CachedResp["Cached Response"]
        Queue --> LLM["LLM API\n(OpenAI / Anthropic)"]
    end

    subgraph Observability["Observability"]
        LLM --> Monitor["Cost Monitor\n(per-tenant spend tracking)"]
        Monitor -->|threshold| Alert["Alert / Webhook"]
    end

    LLM --> Response["Response to Client"]
```

---

## Quick Start

```bash
git clone https://github.com/AccelateAI/ai-infrastructure-patterns
cd ai-infrastructure-patterns
pip install ".[dev]"
pytest tests/
```

Each pattern is self-contained — import only what you need.

---

## Patterns

### 1. Async Job Queue

Decouple HTTP request intake from LLM execution. Return a `job_id` immediately; clients poll for results. Prevents timeouts on long LLM calls and gives you controlled concurrency.

```python
from patterns.queue.async_job_queue import AsyncJobQueue

async def llm_worker(job):
    # your LLM call here
    return {"answer": "..."}

queue = AsyncJobQueue(worker_fn=llm_worker, max_concurrent=3)
job_id = await queue.enqueue({"query": "Summarize this document..."})

# Later:
job = queue.get_status(job_id)
print(job.status, job.result)
```

**When to use:** LLM calls take 5–30s, or you need to cap concurrent API calls to stay within rate limits.

---

### 2. Semantic Cache

Cache LLM responses by semantic similarity — not exact string match. A query that is ≥95% similar to a cached query returns the cached response without hitting the API.

```python
from patterns.caching.semantic_cache import SemanticCache

cache = SemanticCache(similarity_threshold=0.95, ttl_seconds=3600)

# Before calling LLM:
cached = cache.lookup(query_embedding)
if cached:
    return cached

# After calling LLM:
cache.store(query, query_embedding, llm_response)
```

**When to use:** Your users ask variations of the same questions (support bots, FAQ systems, document Q&A). Can reduce LLM costs 30–60% in high-repetition workloads.

---

### 3. Multi-Model Router

Route requests to the cheapest model tier that meets quality requirements. Simple factual queries go to `gpt-4o-mini`; complex reasoning goes to `gpt-4o`. Routing itself uses the cheap model.

```python
from patterns.routing.model_router import routed_complete

result = await routed_complete(
    query="What is the capital of France?",
    context="",
)
print(result["model_used"])       # "gpt-4o-mini"
print(result["complexity"])       # "simple"
```

**When to use:** You have a mix of simple and complex queries and want to optimize cost without sacrificing quality on hard tasks. Typical savings: 5–10× on simple query volume.

---

### 4. Circuit Breaker

Stop hammering a failing LLM API. After N consecutive failures, the circuit opens and subsequent calls fail immediately with `CircuitOpenError`. After a recovery timeout, one probe request goes through — if it succeeds, the circuit closes.

```python
from patterns.circuit_breaker.breaker import CircuitBreaker, CircuitOpenError

breaker = CircuitBreaker(failure_threshold=5, recovery_timeout_s=60)

try:
    result = await breaker.call(my_llm_fn, prompt)
except CircuitOpenError:
    return {"error": "Service temporarily unavailable. Retry in 60s."}
```

**When to use:** Any production service calling an external LLM API. Without a circuit breaker, a 30s LLM timeout × 1000 queued requests = your server is down for 8+ hours.

---

### 5. Cost Monitor

Track LLM spend per tenant, per model, per endpoint — with configurable alert callbacks when a daily budget is exceeded.

```python
from monitoring.cost_monitor import CostMonitor, UsageRecord

def on_budget_exceeded(tenant_id, spent, cap):
    send_slack_alert(f"Tenant {tenant_id} spent ${spent:.2f} (cap: ${cap:.2f})")

monitor = CostMonitor(alert_fn=on_budget_exceeded)
monitor.set_threshold("acme-corp", daily_cap_usd=5.00)

# After each LLM call:
monitor.record(UsageRecord(
    model="gpt-4o-mini",
    input_tokens=1200,
    output_tokens=400,
    tenant_id="acme-corp",
))

print(monitor.spend_by_model())   # {"gpt-4o-mini": 0.00021}
print(monitor.spend_by_tenant())  # {"acme-corp": 0.00021}
```

---

## Configuration Reference

| Pattern | Key Config | Default |
|---|---|---|
| Job Queue | `max_concurrent` | `3` |
| Semantic Cache | `similarity_threshold` | `0.95` |
| Semantic Cache | `ttl_seconds` | `3600` |
| Semantic Cache | `max_entries` | `1000` |
| Model Router | `MODEL_TIERS` dict | mini/mini/gpt-4o |
| Circuit Breaker | `failure_threshold` | `5` |
| Circuit Breaker | `recovery_timeout_s` | `60.0` |
| Circuit Breaker | `success_threshold` | `2` |

---

## Design Decisions

**Why in-process implementations instead of Redis/Celery?**

Starting with in-process code makes the pattern legible without infrastructure dependencies. The `AsyncJobQueue` uses `asyncio.Queue` internally — the same semantics as a Redis queue, just local. Swapping to Redis means replacing the queue backend, not redesigning the pattern. Get the pattern right first; add infrastructure when scale demands it.

**Why cosine similarity for semantic caching instead of exact-match?**

Exact-match cache hit rate is near zero for LLM workloads — users rarely type identical queries. Semantic similarity at ≥95% cosine catches paraphrases ("What's the weather?" vs "How's the weather today?") while maintaining high precision. The threshold is tunable; go lower for creative tasks, higher for factual ones where subtle differences matter.

**Why route using the cheap model to decide which model to use?**

The routing call costs ~$0.0001 and adds ~100ms. If it redirects even one query from GPT-4o ($0.015/1K output) to GPT-4o-mini ($0.0006/1K output), it pays for itself 25×. The key insight: classification is a simple task even if the query itself isn't — the cheap model is good enough to classify complexity.

**Why three states in the circuit breaker instead of just open/closed?**

The HALF_OPEN state is the recovery mechanism. Without it, once open the circuit stays open forever (manual reset required) or reopens immediately on the first failure after the timeout (no real recovery). HALF_OPEN lets you test recovery with a single probe request before committing to fully closed.

**Why a cost monitor instead of just reading the OpenAI dashboard?**

The OpenAI dashboard is per-account, not per-tenant. If you serve 50 customers from one API key, you need tenant-level attribution to bill them accurately and to detect a runaway customer before they exhaust your daily budget. The monitor gives you that attribution at zero infrastructure cost.

---

## Known Trade-offs

- **Job queue is in-process only.** `AsyncJobQueue` doesn't survive restarts and doesn't distribute across workers. For production multi-worker deployments, use Celery + Redis or a managed queue (SQS, Cloud Tasks).
- **Semantic cache requires an embedding call per query.** You're trading one cheap API call (embedding: ~$0.00002) to potentially avoid an expensive one (GPT-4o: ~$0.01+). The math works at any non-trivial query volume.
- **Model router adds ~100ms latency.** For latency-critical paths, use the heuristic fast path (short query → simple, long context → complex) and skip the LLM classification call.
- **Cost monitor is in-memory.** Resets on restart. Persist records to a database for billing-critical applications.
- **Circuit breaker failure count is not distributed.** Each process instance has its own breaker state. In a multi-process deployment, use a shared Redis counter for coordinated circuit breaking.

---

## Running Tests

```bash
pip install ".[dev]"
pytest tests/ -v
```

---

## License

MIT — use freely, attribution appreciated.

---

*Built by [Accelate](https://github.com/AccelateAI) · Production AI engineering for startups*
