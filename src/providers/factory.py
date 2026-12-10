from src.config import ModelConfig
from src.providers.base import BaseProvider
from src.providers.mock_provider import MockProvider


def create_provider(config: ModelConfig) -> BaseProvider:
    # Create a simulated provider for zero-cost execution.
    return MockProvider(config.provider, config.model)
