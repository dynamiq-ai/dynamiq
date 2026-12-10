"""Prompt management system for agents.

This package provides:
- AgentPromptManager for centralized prompt management
- Registry for model-specific prompt overrides
- Default prompts and templates
"""

from dynamiq.nodes.agents.prompts.manager import AgentPromptManager
from dynamiq.nodes.agents.prompts.registry import get_prompt_constant, get_registry, register_model_prompts

__all__ = ["AgentPromptManager", "get_prompt_constant", "get_registry", "register_model_prompts"]
