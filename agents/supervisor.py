"""Backward-compatible imports for the former LangGraph supervisor module."""

from __future__ import annotations

from typing import Any

from agents.harness import (
    AgentState,
    CustomerServiceHarness,
    HARNESS_SYSTEM_PROMPT,
    create_agent_harness,
)

SUPERVISOR_SYSTEM_PROMPT = HARNESS_SYSTEM_PROMPT


def create_supervisor_graph(*args: Any, **kwargs: Any) -> CustomerServiceHarness:
    """Compatibility alias; new code should use ``create_agent_harness``."""
    return create_agent_harness(*args, **kwargs)


__all__ = [
    "AgentState",
    "CustomerServiceHarness",
    "SUPERVISOR_SYSTEM_PROMPT",
    "create_agent_harness",
    "create_supervisor_graph",
]
