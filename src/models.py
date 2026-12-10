from pydantic import BaseModel, Field


class LLMResponse(BaseModel):
    provider: str
    model: str
    content: str
    input_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    cost_usd: float = Field(ge=0)
    latency_ms: float = Field(ge=0)
