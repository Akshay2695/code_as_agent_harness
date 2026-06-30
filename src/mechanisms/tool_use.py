"""
Layer 2: Tool Use for Agent Harness.

Implements the tool-use layer connecting agents to the harness infrastructure.

Paper reference: §3.3 — "Tool usage (§3.3) connects the agent to governed executable
interfaces, including APIs, repositories, terminals, sandboxes, verification tools, and
workflow orchestrators."
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..harness.registry import ToolRegistry, ToolSpec

logger = logging.getLogger("code_harness.tool_use")


@dataclass
class ToolCall:
    """A single tool invocation with its result."""
    tool_name: str
    args: dict[str, Any]
    result: Any = None
    success: bool = True
    error: str = ""
    latency_ms: float = 0.0


@dataclass
class ToolUseLog:
    """Audit log of all tool calls made during task execution."""
    calls: list[ToolCall] = field(default_factory=list)

    def add(self, call: ToolCall) -> None:
        self.calls.append(call)

    def summary(self) -> dict[str, Any]:
        tool_counts: dict[str, int] = {}
        for c in self.calls:
            tool_counts[c.tool_name] = tool_counts.get(c.tool_name, 0) + 1
        success_rate = sum(1 for c in self.calls if c.success) / max(len(self.calls), 1)
        return {
            "total_calls": len(self.calls),
            "tool_counts": tool_counts,
            "success_rate": success_rate,
        }


class HarnessToolUser:
    """
    Manages tool invocation within the agent harness.

    Wraps the ToolRegistry with permission checking, audit logging,
    and result formatting for LLM consumption.

    Paper reference: §3.3 — tools as "governed executable interfaces" with
    "permission tiers" and "audit logs."
    """

    def __init__(
        self,
        registry: ToolRegistry,
        enabled_tools: list[str] | None = None,
        permission_level: str = "standard",
    ):
        self.registry = registry
        self.enabled_tools = set(enabled_tools or [t["name"] for t in registry.list_tools()])
        self.permission_level = permission_level
        self.log = ToolUseLog()

    def call(self, tool_name: str, args: dict[str, Any]) -> ToolCall:
        """Call a tool and return a structured ToolCall result."""
        import time

        if tool_name not in self.enabled_tools:
            call = ToolCall(
                tool_name=tool_name,
                args=args,
                result=None,
                success=False,
                error=f"Tool '{tool_name}' not enabled",
            )
            self.log.add(call)
            return call

        t0 = time.perf_counter()
        try:
            result = self.registry.call(tool_name, args, self.permission_level)
            call = ToolCall(
                tool_name=tool_name,
                args=args,
                result=result,
                success=True,
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
        except Exception as e:
            call = ToolCall(
                tool_name=tool_name,
                args=args,
                result=None,
                success=False,
                error=str(e),
                latency_ms=(time.perf_counter() - t0) * 1000,
            )
            logger.warning(f"Tool call failed: {tool_name}: {e}")

        self.log.add(call)
        return call

    def format_result_for_llm(self, call: ToolCall) -> str:
        """Format a tool result as a string for inclusion in LLM context."""
        if not call.success:
            return f"[Tool Error: {call.tool_name}] {call.error}"

        result = call.result
        if hasattr(result, "stdout"):
            return f"[{call.tool_name}] stdout: {result.stdout[:500]}\nstderr: {result.stderr[:200]}"
        elif isinstance(result, dict):
            return f"[{call.tool_name}] {json.dumps(result, indent=2)[:500]}"
        elif isinstance(result, list):
            return f"[{call.tool_name}] {str(result)[:500]}"
        else:
            return f"[{call.tool_name}] {str(result)[:500]}"

    def get_available_tools(self) -> list[dict[str, Any]]:
        """Get specs for all enabled tools."""
        all_tools = {t["name"]: t for t in self.registry.list_tools()}
        return [all_tools[name] for name in self.enabled_tools if name in all_tools]
