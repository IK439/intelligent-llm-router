# Intelligent LLM Router

An asynchronous, multi-provider LLM orchestration engine that dynamically routes requests according to complexity, with fault tolerance, cost estimation and performance observability.

## Features

- Hybrid deterministic and AI-based complexity classification.
- Complexity-based model selection.
- OpenAI and Anthropic provider adapters.
- Automatic cross-provider fallback.
- Exponential backoff with jitter.
- Provider timeouts and overall request deadlines.
- Token usage and estimated cost tracking.
- Structured operational logging.
- Bounded asynchronous concurrency benchmarking.
- Zero-cost mock execution.
- Optional live API execution.
- 28 passing automated tests.

## Architecture

```mermaid
flowchart TD
    A[User Request] --> B[Deterministic Classifier]
    B --> C{Complexity Known?}
    C -->|Yes| E[Model Router]
    C -->|No| D[AI Classifier]
    D --> E
    E --> F[Primary Provider]
    F --> G{Successful?}
    G -->|Yes| J[Telemetry]
    G -->|Retryable Failure| H[Retry Policy]
    H -->|Success| J
    H -->|Exhausted| I[Fallback Provider]
    I -->|Success| J
    J --> K[Response]
```

## Routing Strategy

| Complexity | Primary | Fallback |
|---|---|---|
| Low | OpenAI Lightweight | Anthropic Lightweight |
| Medium | OpenAI Balanced | Anthropic Balanced |
| High | Anthropic Advanced | OpenAI Advanced |

Model tiers are configurable rather than tied to specific model versions.

## Performance Benchmark

Benchmark conducted locally using 300 simulated requests per execution mode and a concurrency limit of 10.

| Metric | Sequential | Concurrent |
|---|---:|---:|
| Requests | 300 | 300 |
| Total duration | 30.40s | 3.05s |
| Mean processing latency | 101.33ms | 101.19ms |
| Throughput | 9.87 req/s | 98.22 req/s |

**Measured speedup: 9.95x**

The benchmark demonstrates the effectiveness of asynchronous orchestration for simulated I/O-bound workloads.

## Technology Stack

- Python 3.12
- Asyncio
- Pydantic
- OpenAI SDK
- Anthropic SDK
- Pytest
- Pytest-asyncio

## Getting Started

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python main.py
```

Mock execution is enabled by default and requires no API credentials.

## Live Execution

Copy `.env.example` to `.env` and configure provider credentials, model identifiers and token pricing.

```bash
python main.py --live
```

Live execution incurs API charges.

## Testing

```bash
python -m pytest -q
```

The automated test suite covers classification, routing, retry behaviour, provider fallback, invalid inputs, request deadlines and application smoke testing.

**Current result: 28 passing tests.**

## Benchmarking

```bash
python benchmark.py
```

## Engineering Considerations

- Provider abstraction and dependency injection.
- Separation of concerns.
- Asynchronous resource lifecycle management.
- Resilient external service integration.
- Cost-aware architectural design.
- Credential isolation through environment variables.
- Operational logging without recording prompt content.

## Limitations

- Benchmark results use simulated provider latency rather than live API performance.
- Concurrent processing latency excludes semaphore queueing time.
- Live provider execution has not yet been independently validated.
- Token-based costs are estimates rather than authoritative billing records.
- Classification accuracy and actual cost savings have not been empirically evaluated.
- The default mock classifier does not simulate realistic AI classification.
- The overall request deadline may expire before fallback completes.
- Production-grade distributed rate limiting and persistent telemetry are outside the current scope.