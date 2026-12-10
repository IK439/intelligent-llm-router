import logging

from src.models import LLMResponse

logger = logging.getLogger("llm_router")


def record_response(response: LLMResponse) -> None:

    # Record operational metrics without logging user content.
    logger.info(
        "provider=%s model=%s input_tokens=%d "
        "output_tokens=%d cost_usd=%.6f latency_ms=%.2f",
        response.provider,
        response.model,
        response.input_tokens,
        response.output_tokens,
        response.cost_usd,
        response.latency_ms,
    )
