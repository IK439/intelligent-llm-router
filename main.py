import argparse
import asyncio
import logging
import os
from contextlib import AsyncExitStack

from anthropic import AsyncAnthropic
from dotenv import load_dotenv
from openai import AsyncOpenAI

from src.ai_classifier import AIClassifier
from src.classifier import Complexity, ComplexityClassifier
from src.config import FALLBACK_ROUTES, MODEL_ROUTES
from src.providers.anthropic_provider import AnthropicProvider
from src.providers.factory import create_provider
from src.providers.mock_provider import MockProvider
from src.providers.openai_provider import OpenAIProvider
from src.router import LLMRouter


async def main(live: bool = False):

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
    )

    configs = set(MODEL_ROUTES.values())
    configs.update(FALLBACK_ROUTES.values())

    # Automatically close provider clients on exit.
    async with AsyncExitStack() as stack:
        providers = {}

        if live:
            load_dotenv()

            # Reuse one client per provider.
            openai_client = await stack.enter_async_context(AsyncOpenAI(max_retries=0))

            anthropic_client = await stack.enter_async_context(
                AsyncAnthropic(max_retries=0)
            )

            for config in configs:
                prefix = f"{config.provider}_{config.model}".upper()

                model = os.environ[f"{prefix}_MODEL"]
                input_price = float(os.environ[f"{prefix}_INPUT_PRICE"])
                output_price = float(os.environ[f"{prefix}_OUTPUT_PRICE"])

                if not (
                    0 < input_price < float("inf") and 0 < output_price < float("inf")
                ):
                    raise ValueError("Invalid model pricing.")

                if config.provider == "openai":
                    provider = OpenAIProvider(
                        openai_client,
                        model,
                        input_price,
                        output_price,
                    )
                else:
                    provider = AnthropicProvider(
                        anthropic_client,
                        model,
                        input_price,
                        output_price,
                    )

                providers[config] = provider

            classifier_provider = providers[MODEL_ROUTES[Complexity.LOW]]

        else:
            providers = {config: create_provider(config) for config in configs}

            classifier_provider = MockProvider("mock", "classifier")

        router = LLMRouter(
            classifier=ComplexityClassifier(),
            ai_classifier=AIClassifier(classifier_provider),
            providers=providers,
        )

        prompts = [
            "Hello",
            "Summarise this document",
            "Analyse this system architecture",
        ]

        for prompt in prompts:
            response = await router.route(prompt)

            print(f"\nPrompt: {prompt}")
            print(f"Provider: {response.provider}")
            print(f"Model: {response.model}")
            print(f"Response: {response.content}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--live",
        action="store_true",
        help="Enable billable AI provider requests.",
    )

    args = parser.parse_args()

    asyncio.run(main(live=args.live))
