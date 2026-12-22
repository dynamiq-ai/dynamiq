import json

from dynamiq.nodes.validators.base import BaseValidator


def _reject_constant(constant: str):
    raise ValueError(f"{constant} is not valid JSON")


class ValidJSON(BaseValidator):
    """
    Class that provides functionality to check if a value matches a basic JSON structure.
    """

    def validate(self, content: str | dict):
        """
        Validates if the provided string is a properly formatted JSON.

        Args:
            content(str): The value to check.

        Raises:
            ValueError: If the value is not a properly formatted JSON.

        """
        try:
            if not isinstance(content, str):
                content = json.dumps(content, allow_nan=False)

            json.loads(content, parse_constant=_reject_constant)
        except (ValueError, TypeError) as error:
            raise ValueError(
                f"Value is not valid JSON. Value: '{content}'. Error details: {str(error)}"
            )
