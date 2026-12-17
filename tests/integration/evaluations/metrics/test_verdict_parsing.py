import pytest

from dynamiq.evaluations.metrics.utils import parse_binary_verdict


@pytest.mark.parametrize(
    "value", [True, 1, 1.0, "1", "1.0", "true", "Yes", "yes", "Yes.", "yes.", "  YES.  ", "Yes!", "True."]
)
def test_parse_binary_verdict_reads_positive_verdicts(value):
    assert parse_binary_verdict(value) is True


@pytest.mark.parametrize("value", [False, 0, "0", "false", "No", "no.", " NO! "])
def test_parse_binary_verdict_reads_negative_verdicts(value):
    assert parse_binary_verdict(value) is False


@pytest.mark.parametrize("value", ["0.5", "supported", "yes or no", ".", "", None, ["yes"], 0.5, 2])
def test_parse_binary_verdict_counts_ambiguous_values_as_negative(value):
    assert parse_binary_verdict(value) is False
