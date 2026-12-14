from typing import Any

from dynamiq.utils.logger import logger

POSITIVE_VERDICT_STRINGS = frozenset({"true", "yes"})
NEGATIVE_VERDICT_STRINGS = frozenset({"false", "no"})


def parse_binary_verdict(value: Any) -> bool:
    """
    Read a binary verdict returned by an LLM judge.

    Accepts booleans, the numbers 0 and 1 (also as strings such as "1" or "1.0"), and "true"/"false" or "yes"/"no"
    in any letter case, with or without a closing "." or "!". Any other value counts as a negative verdict and is
    logged, so a malformed reply can only lower the score of its own sample and does not abort the other samples of a
    run.

    Args:
        value: The verdict as parsed from the LLM's JSON output.

    Returns:
        bool: True for a positive verdict, False otherwise.
    """
    if isinstance(value, bool):
        return value
    if isinstance(value, int | float) and value in (0, 1):
        return value == 1
    if isinstance(value, str):
        normalized = value.strip().rstrip(".!").rstrip().lower()
        if normalized in POSITIVE_VERDICT_STRINGS:
            return True
        if normalized in NEGATIVE_VERDICT_STRINGS:
            return False
        try:
            number = float(normalized)
        except ValueError:
            pass
        else:
            if number in (0, 1):
                return number == 1
    logger.warning(f"Unrecognized verdict {value!r:.100} from the LLM judge; counting it as negative.")
    return False
