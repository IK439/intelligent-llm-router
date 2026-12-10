import asyncio
import random

from src.models import LLMResponse
from src.providers.base import BaseProvider


# Represents a temporary provider failure.
class RetryableProviderError(Exception):
    pass


async def generate_with_retry(
    provider: BaseProvider,
    prompt: str,
    max_attempts: int = 3,
    base_delay: float = 0.5,
    timeout: float = 15.0,
) -> LLMResponse:

    if max_attempts < 1:
        raise ValueError("At least one attempt is required.")

    for attempt in range(max_attempts):
        try:
            # Enforce a timeout for each attempt.
            return await asyncio.wait_for(
                provider.generate(prompt),
                timeout=timeout,
            )

        except (RetryableProviderError, TimeoutError):
            # Propagate the failure when retries are exhausted.
            if attempt == max_attempts - 1:
                raise

            # Calculate exponential backoff with jitter.
            delay = base_delay * (2**attempt)
            jitter = random.uniform(0, delay * 0.25)

            await asyncio.sleep(delay + jitter)

    raise RuntimeError("Unexpected retry state.")
