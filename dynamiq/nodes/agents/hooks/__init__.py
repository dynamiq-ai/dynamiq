from typing import TYPE_CHECKING

from dynamiq.nodes.agents.hooks.core import (
    ALLOW,
    HOOK_REGISTRY,
    TRUSTED_SCOPE_KEY,
    Allow,
    Ask,
    Block,
    BlockAs,
    Decision,
    Hook,
    HookContext,
    HookErrorPolicy,
    HookPoint,
    HookRun,
    HookRunner,
    LiveAnswerFilter,
    Modify,
    Skip,
    ToolCall,
    ToolResult,
    current_hook_ctx,
    register_hook,
    resolve_hook,
)
from dynamiq.utils.lazy_imports import lazy_exports

if TYPE_CHECKING:
    from dynamiq.nodes.agents.hooks.builtin import (
        CallLimitHook,
        DetectorConfig,
        GuardHook,
        JudgementHook,
        JudgementHookQuestion,
        PIIHook,
        PromptInjectionHook,
        RegexHook,
        TextGuardHook,
        ToolPolicyHook,
        TransformHook,
    )

_LAZY_EXPORTS = {
    "CallLimitHook": ".builtin",
    "DetectorConfig": ".builtin",
    "GuardHook": ".builtin",
    "JudgementHook": ".builtin",
    "JudgementHookQuestion": ".builtin",
    "PIIHook": ".builtin",
    "PromptInjectionHook": ".builtin",
    "RegexHook": ".builtin",
    "TextGuardHook": ".builtin",
    "ToolPolicyHook": ".builtin",
    "TransformHook": ".builtin",
}

lazy_exports(__name__, _LAZY_EXPORTS, globals())

__all__ = [
    "hook_json_schemas",
    "ALLOW",
    "HOOK_REGISTRY",
    "TRUSTED_SCOPE_KEY",
    "Allow",
    "Ask",
    "Block",
    "BlockAs",
    "CallLimitHook",
    "Decision",
    "DetectorConfig",
    "GuardHook",
    "Hook",
    "HookContext",
    "HookErrorPolicy",
    "HookPoint",
    "HookRun",
    "HookRunner",
    "JudgementHook",
    "JudgementHookQuestion",
    "LiveAnswerFilter",
    "Modify",
    "PIIHook",
    "PromptInjectionHook",
    "RegexHook",
    "Skip",
    "TextGuardHook",
    "ToolCall",
    "ToolPolicyHook",
    "ToolResult",
    "TransformHook",
    "current_hook_ctx",
    "register_hook",
    "resolve_hook",
]


def hook_json_schemas() -> dict[str, dict]:
    """JSON schema of every built-in hook, keyed by its ``type`` (its import path): lets a UI render a form per hook
    type.

    Each schema describes the hook as it is written in a config, so it has the ``type`` property too, written as a
    node's is."""
    # Deferred import: keeps regex/detector/judgement SDKs off the default Agent import path.
    from dynamiq.nodes.agents.hooks import builtin  # noqa: F401

    schemas = {}
    for hook_type, hook_class in sorted({cls.import_path(): cls for cls in HOOK_REGISTRY.values()}.items()):
        schema = hook_class.model_json_schema()
        schema["properties"] = {"type": {"type": "string", "enum": [hook_type]}, **schema.get("properties", {})}
        schema["required"] = ["type", *schema.get("required", [])]
        schemas[hook_type] = schema
    return schemas
