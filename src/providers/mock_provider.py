import asyncio
from time import perf_counter

from src.models import LLMResponse
from src.providers.base import BaseProvider


class MockProvider(BaseProvider):
    def __init__(self, name: str, model: str):
        self.name = name
        self.model = model

    async def generate(self, prompt: str) -> LLMResponse:
        start = perf_counter()

        # Simulate network latency.
        await asyncio.sleep(0.1)

        return LLMResponse(
            provider=self.name,
            model=self.model,
            content=f"Mock response to: {prompt}",
            input_tokens=100,
            output_tokens=50,
            cost_usd=0.0,
            latency_ms=(perf_counter() - start) * 1000,
        )
