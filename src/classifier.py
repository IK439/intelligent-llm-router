import re
from enum import Enum


class Complexity(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"
    UNKNOWN = "unknown"


class ComplexityClassifier:
    def classify(self, prompt: str) -> Complexity:
        # Normalise and tokenise the prompt.
        words = set(re.findall(r"\b\w+\b", prompt.lower()))

        # Identify potentially complex tasks.
        high_keywords = {
            "architecture",
            "debug",
            "vulnerability",
            "concurrency",
            "optimise",
            "refactor",
        }

        # Identify moderately complex tasks.
        medium_keywords = {
            "summarise",
            "summarize",
            "translate",
            "rewrite",
            "compare",
        }

        if words & high_keywords:
            return Complexity.HIGH

        if words & medium_keywords:
            return Complexity.MEDIUM

        if words and words <= {"hello", "hi", "hey"}:
            return Complexity.LOW

        # Delegate uncertain requests to the AI classifier later.
        return Complexity.UNKNOWN
