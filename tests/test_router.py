from unittest.mock import AsyncMock

import pytest

from src.ai_classifier import AIClassifier
from src.classifier import Complexity, ComplexityClassifier
from src.config import FALLBACK_ROUTES, MODEL_ROUTES
from src.models import LLMResponse
from src.retry import RetryableProviderError, generate_with_retry
from src.router import LLMRouter


@pytest.fixture
def providers():
    # Create simulated providers for every configured route.
    configs = set(MODEL_ROUTES.values()) | set(FALLBACK_ROUTES.values())

    return {
        config: AsyncMock(
            **{
                "generate.return_value": LLMResponse(
                    provider=config.provider,
                    model=config.model,
                    content="Test response",
                    input_tokens=10,
                    output_tokens=5,
                    cost_usd=0.0,
                    latency_ms=1.0,
                )
            }
        )
        for config in configs
    }


@pytest.fixture
def router(providers):
    return LLMRouter(
        classifier=ComplexityClassifier(),
        ai_classifier=AIClassifier(AsyncMock()),
        providers=providers,
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt, complexity",
    [
        ("Hello", Complexity.LOW),
        ("Summarise this document", Complexity.MEDIUM),
        ("Debug this architecture", Complexity.HIGH),
    ],
)
async def test_correct_routing(router, providers, prompt, complexity):
    response = await router.route(prompt)
    expected = MODEL_ROUTES[complexity]

    assert response.provider == expected.provider
    assert response.model == expected.model

    providers[expected].generate.assert_awaited_once_with(prompt)


@pytest.mark.asyncio
async def test_empty_prompt(router):
    with pytest.raises(ValueError):
        await router.route("   ")


@pytest.mark.asyncio
async def test_ai_classification(router):
    router.ai_classifier.provider.generate.return_value = LLMResponse(
        provider="mock",
        model="classifier",
        content="medium",
        input_tokens=10,
        output_tokens=1,
        cost_usd=0.0,
        latency_ms=1.0,
    )

    response = await router.route("Explain photosynthesis")

    assert response.model == "balanced"


@pytest.mark.asyncio
async def test_provider_fallback(router, providers, monkeypatch):
    # Eliminate retry delays during testing.
    monkeypatch.setattr("src.retry.asyncio.sleep", AsyncMock())

    primary = providers[MODEL_ROUTES[Complexity.LOW]]
    fallback = providers[FALLBACK_ROUTES[Complexity.LOW]]

    primary.generate.side_effect = RetryableProviderError()

    response = await router.route("Hello")

    assert response.provider == "anthropic"
    assert primary.generate.await_count == 3
    assert fallback.generate.await_count == 1


@pytest.mark.asyncio
async def test_permanent_error_is_not_retried():
    provider = AsyncMock()
    provider.generate.side_effect = ValueError("Invalid request")

    with pytest.raises(ValueError):
        await generate_with_retry(provider, "Hello")

    assert provider.generate.await_count == 1


@pytest.mark.asyncio
async def test_retry_exhaustion():
    provider = AsyncMock()
    provider.generate.side_effect = RetryableProviderError()

    with pytest.raises(RetryableProviderError):
        await generate_with_retry(
            provider,
            "Hello",
            max_attempts=3,
            base_delay=0,
        )

    assert provider.generate.await_count == 3


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "classification",
    ["invalid", "", "unknown", "unexpected response"],
)
async def test_invalid_ai_classification(router, classification):
    router.ai_classifier.provider.generate.return_value = LLMResponse(
        provider="mock",
        model="classifier",
        content=classification,
        input_tokens=10,
        output_tokens=1,
        cost_usd=0.0,
        latency_ms=1.0,
    )

    response = await router.route("Explain photosynthesis")

    assert response.model == "advanced"


@pytest.mark.asyncio
async def test_classifier_unavailable(router, monkeypatch):
    monkeypatch.setattr("src.retry.asyncio.sleep", AsyncMock())

    router.ai_classifier.provider.generate.side_effect = RetryableProviderError()

    response = await router.route("Explain photosynthesis")

    assert response.model == "advanced"
    assert router.ai_classifier.provider.generate.await_count == 2


@pytest.mark.asyncio
async def test_both_providers_unavailable(router, providers, monkeypatch):
    monkeypatch.setattr("src.retry.asyncio.sleep", AsyncMock())

    primary = providers[MODEL_ROUTES[Complexity.LOW]]
    fallback = providers[FALLBACK_ROUTES[Complexity.LOW]]

    primary.generate.side_effect = RetryableProviderError()
    fallback.generate.side_effect = RetryableProviderError()

    with pytest.raises(RetryableProviderError):
        await router.route("Hello")

    assert primary.generate.await_count == 3
    assert fallback.generate.await_count == 3


@pytest.mark.asyncio
async def test_overall_request_deadline(router, providers):
    import asyncio

    async def slow_response(prompt):
        await asyncio.sleep(1)

    primary = providers[MODEL_ROUTES[Complexity.LOW]]
    primary.generate.side_effect = slow_response

    with pytest.raises(TimeoutError):
        await router.route("Hello", timeout=0.01)

    assert primary.generate.await_count == 1

    fallback = providers[FALLBACK_ROUTES[Complexity.LOW]]
    fallback.generate.assert_not_awaited()
