import pytest

from src.classifier import Complexity, ComplexityClassifier


@pytest.mark.parametrize(
    "prompt, expected",
    [
        ("Hello", Complexity.LOW),
        ("HI", Complexity.LOW),
        ("Hey!", Complexity.LOW),
        ("Summarise this document", Complexity.MEDIUM),
        ("Translate this sentence", Complexity.MEDIUM),
        ("Compare these products", Complexity.MEDIUM),
        ("Analyse this architecture", Complexity.HIGH),
        ("Debug this application", Complexity.HIGH),
        ("Summarise this architecture", Complexity.HIGH),
        ("What is the capital of France?", Complexity.UNKNOWN),
        ("", Complexity.UNKNOWN),
        ("   ", Complexity.UNKNOWN),
    ],
)
def test_complexity_classification(prompt, expected):
    classifier = ComplexityClassifier()

    assert classifier.classify(prompt) == expected
