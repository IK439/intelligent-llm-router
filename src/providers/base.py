from abc import ABC, abstractmethod

from src.models import LLMResponse


class BaseProvider(ABC):
    @abstractmethod
    async def generate(self, prompt: str) -> LLMResponse:
        pass
