import asyncio
from statistics import mean
from time import perf_counter

from src.ai_classifier import AIClassifier
from src.classifier import ComplexityClassifier
from src.config import FALLBACK_ROUTES, MODEL_ROUTES
from src.providers.factory import create_provider
from src.providers.mock_provider import MockProvider
from src.router import LLMRouter


async def benchmark():
    configs = set(MODEL_ROUTES.values()) | set(FALLBACK_ROUTES.values())

    router = LLMRouter(
        classifier=ComplexityClassifier(),
        ai_classifier=AIClassifier(MockProvider("mock", "classifier")),
        providers={config: create_provider(config) for config in configs},
    )

    prompts = [
        "Hello",
        "Summarise this document",
        "Analyse this system architecture",
    ] * 100

    # Measure individual request latency.
    async def measure(prompt):
        start = perf_counter()
        await router.route(prompt)
        return (perf_counter() - start) * 1000

    # Measure sequential execution.
    start = perf_counter()
    sequential = [await measure(p) for p in prompts]
    sequential_time = perf_counter() - start

    # Limit concurrent requests to 10.
    semaphore = asyncio.Semaphore(10)

    async def bounded_measure(prompt):
        async with semaphore:
            return await measure(prompt)

    # Measure concurrent execution.
    start = perf_counter()
    concurrent = await asyncio.gather(*(bounded_measure(p) for p in prompts))
    concurrent_time = perf_counter() - start

    print(f"Requests per run: {len(prompts)}")
    print(f"Sequential duration: {sequential_time:.2f}s")
    print(f"Concurrent duration: {concurrent_time:.2f}s")
    print(f"Sequential mean latency: {mean(sequential):.2f}ms")
    print(f"Concurrent mean latency: {mean(concurrent):.2f}ms")
    print(f"Sequential throughput: {len(prompts) / sequential_time:.2f} req/s")
    print(f"Concurrent throughput: {len(prompts) / concurrent_time:.2f} req/s")
    print(f"Speedup: {sequential_time / concurrent_time:.2f}x")


if __name__ == "__main__":
    asyncio.run(benchmark())
