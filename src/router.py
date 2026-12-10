import asyncio

from src.ai_classifier import AIClassifier
from src.classifier import Complexity, ComplexityClassifier
from src.config import FALLBACK_ROUTES, MODEL_ROUTES, ModelConfig
from src.models import LLMResponse
from src.providers.base import BaseProvider
from src.retry import RetryableProviderError, generate_with_retry
from src.telemetry import record_response


class LLMRouter:
    def __init__(
        self,
        classifier: ComplexityClassifier,
        ai_classifier: AIClassifier,
        providers: dict[ModelConfig, BaseProvider],
    ):
        self.classifier = classifier
        self.ai_classifier = ai_classifier
        self.providers = providers

    async def route(
        self,
        prompt: str,
        timeout: float = 30.0,
    ) -> LLMResponse:

        # Enforce an overall request deadline.
        return await asyncio.wait_for(
            self._route(prompt),
            timeout=timeout,
        )

    async def _route(self, prompt: str) -> LLMResponse:

        # Reject empty requests.
        if not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        # Attempt deterministic classification.
        complexity = self.classifier.classify(prompt)

        # Delegate uncertain requests to AI.
        if complexity == Complexity.UNKNOWN:
            complexity = await self.ai_classifier.classify(prompt)

        primary = self.providers[MODEL_ROUTES[complexity]]

        try:
            # Attempt primary generation with bounded retries.
            response = await generate_with_retry(primary, prompt)

        except (RetryableProviderError, TimeoutError):
            # Switch providers after exhausting primary retries.
            fallback = self.providers[FALLBACK_ROUTES[complexity]]

            response = await generate_with_retry(fallback, prompt)

        # Record operational metrics.
        record_response(response)

        return response
