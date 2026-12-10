from time import perf_counter

from anthropic import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    AsyncAnthropic,
)

from src.models import LLMResponse
from src.providers.base import BaseProvider
from src.retry import RetryableProviderError


class AnthropicProvider(BaseProvider):
    def __init__(
        self,
        client: AsyncAnthropic,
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
            response = await self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                messages=[{"role": "user", "content": prompt}],
            )

        except (APIConnectionError, APITimeoutError) as exc:
            raise RetryableProviderError("Anthropic connection failure.") from exc

        except APIStatusError as exc:
            if exc.status_code == 429 or exc.status_code >= 500:
                raise RetryableProviderError(
                    "Anthropic temporarily unavailable."
                ) from exc

            raise

        # Extract text from the provider's content blocks.
        content = "".join(
            block.text for block in response.content if block.type == "text"
        )

        input_tokens = response.usage.input_tokens
        output_tokens = response.usage.output_tokens

        cost = (
            input_tokens * self.input_price + output_tokens * self.output_price
        ) / 1_000_000

        return LLMResponse(
            provider="anthropic",
            model=self.model,
            content=content,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost_usd=cost,
            latency_ms=(perf_counter() - start) * 1000,
        )
