"""OpenRouter ids of the models the benchmark runs, by price tier."""

TIERS: dict[str, list[str]] = {
    "frontier": [
        "anthropic/claude-fable-5.2",
        "anthropic/claude-opus-5.5",
        "anthropic/claude-sonnet-5.5",
        "openai/gpt-6.2-astra",
        "openai/gpt-6.2-sol",
        "google/gemini-4-carbon",
        "google/gemini-4-neon",
        "x-ai/grok-4.7",
    ],
    "low-cost": [
        "anthropic/claude-haiku-5.5",
        "openai/gpt-6-luna",
        "openai/gpt-6.1-terra",
        "google/gemini-3.8-flash",
        "google/gemini-3.5-flash-lite",
        "google/gemini-4-hydrogen",
        "qwen/qwen4-max",
    ],
    "open-weight": [
        "deepseek/deepseek-v4-pro-0813",
        "deepseek/deepseek-v4.1-flash-1017",
        "z-ai/glm-5.4",
        "moonshotai/kimi-k3.1-pro",
        "minimax/minimax-m4",
        "minimax/minimax-m3.1-flash",
        "mistralai/mistral-large-4-0",
        "mistralai/mistral-small-2603",
        "google/gemma-4-31b-it",
        "qwen/qwen3.8-27b",
    ],
}


def tier_of(model: str) -> str:
    """The tier that lists ``model`` (its free variant counts), or "other"."""
    listed = model.removesuffix(":free")
    return next((tier for tier, models in TIERS.items() if listed in models), "other")
