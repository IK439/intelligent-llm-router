from time import perf_counter

from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncOpenAI,
)

from src.models import LLMResponse
from src.providers.base import BaseProvider
from src.retry import RetryableProviderError


class OpenAIProvider(BaseProvider):
    def __init__(
        self,
        client: AsyncOpenAI,
        model: str,
        input_price: float,
        output_price: float,
    ):
        self.client = client
        self.model = model
        self.input_price = input_price
        self.output_price = output_price

    async def generate(self, prompt: str) -> LLMResponse:
        start = perf_counter()

        try:
            response = await self.client.responses.create(
                model=self.model,
                input=prompt,
                max_output_tokens=1024,
            )

        except (APIConnectionError, APITimeoutError) as exc:
            raise RetryableProviderError("OpenAI connection failure.") from exc

        except APIStatusError as exc:
            if exc.status_code == 429 or exc.status_code >= 500:
                raise RetryableProviderError("OpenAI temporarily unavailable.") from exc

            raise

        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

        # Calculate estimated cost using prices per million tokens.
        cost = (
            input_tokens * self.input_price + output_tokens * self.output_price
        ) / 1_000_000

        return LLMResponse(
            provider="openai",
            model=self.model,
            content=response.output_text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            latency_ms=(perf_counter() - start) * 1000,
        )
