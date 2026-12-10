from dataclasses import dataclass

from src.classifier import Complexity


@dataclass(frozen=True)
class ModelConfig:
    provider: str
    model: str


# Primary model routes.
MODEL_ROUTES = {
    Complexity.LOW: ModelConfig("openai", "lightweight"),
    Complexity.MEDIUM: ModelConfig("openai", "balanced"),
    Complexity.HIGH: ModelConfig("anthropic", "advanced"),
}


# Fallback model routes.
FALLBACK_ROUTES = {
    Complexity.LOW: ModelConfig("anthropic", "lightweight"),
    Complexity.MEDIUM: ModelConfig("anthropic", "balanced"),
    Complexity.HIGH: ModelConfig("openai", "advanced"),
}
