"""
Tool and skill registry for the harness.

Paper reference: §3.3 — "Tool usage connects the agent to governed executable interfaces,
including APIs, repositories, terminals, sandboxes, verification tools, and workflow
orchestrators." §3.5 — reusable skills stored and retrieved from memory.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable

logger = logging.getLogger("code_harness.registry")


@dataclass
class ToolSpec:
    """Specification of a harness tool available to agents."""
    name: str
    description: str
    args: list[str]
    fn: Callable[..., Any]
    permission_level: str = "standard"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "args": self.args,
            "permission_level": self.permission_level,
        }


@dataclass
class Skill:
    """
    A reusable code skill stored in the skill library.

    Paper reference: §3.2 — "storing reusable experience" and §3.5 —
    "reusable skills" as part of harness infrastructure.
    """
    skill_id: str
    name: str
    description: str
    code: str
    usage_count: int = 0
    success_rate: float = 1.0
    tags: list[str] = field(default_factory=list)


class ToolRegistry:
    """
    Registry of all harness tools available to agents.

    Paper reference: §3.3 — "connects the agent to governed executable interfaces."
    Implements permission-based access and audit logging.
    """

    def __init__(self):
        self._tools: dict[str, ToolSpec] = {}
        self._call_log: list[dict[str, Any]] = []
        self._register_builtin_tools()

    def register(self, spec: ToolSpec) -> None:
        self._tools[spec.name] = spec
        logger.debug(f"Registered tool: {spec.name}")

    def get(self, name: str) -> ToolSpec | None:
        return self._tools.get(name)

    def list_tools(self) -> list[dict[str, Any]]:
        return [t.to_dict() for t in self._tools.values()]

    def call(self, tool_name: str, args: dict[str, Any], permission: str = "standard") -> Any:
        """Invoke a tool with permission checking and audit logging."""
        spec = self._tools.get(tool_name)
        if spec is None:
            raise ValueError(f"Unknown tool: {tool_name}")

        PERMISSION_LEVELS = {"readonly": 0, "standard": 1, "elevated": 2}
        if PERMISSION_LEVELS.get(spec.permission_level, 1) > PERMISSION_LEVELS.get(permission, 1):
            raise PermissionError(f"Tool '{tool_name}' requires '{spec.permission_level}' permission")

        self._call_log.append({"tool": tool_name, "args": args})
        logger.debug(f"Tool call: {tool_name}({args})")

        return spec.fn(**args)

    def get_call_count(self) -> int:
        return len(self._call_log)

    def _register_builtin_tools(self) -> None:
        """Register built-in harness tools."""
        from .executor import SandboxedExecutor
        executor = SandboxedExecutor()

        self.register(ToolSpec(
            name="python_executor",
            description="Execute Python code and return stdout/stderr",
            args=["code"],
            fn=lambda code: executor.execute(code),
            permission_level="standard",
        ))

        self.register(ToolSpec(
            name="test_runner",
            description="Run unit tests against a solution",
            args=["solution_code", "test_code"],
            fn=lambda solution_code, test_code: executor.execute_tests(solution_code, test_code),
            permission_level="standard",
        ))

        self.register(ToolSpec(
            name="file_reader",
            description="Read a file's contents (limited to /tmp)",
            args=["path"],
            fn=self._safe_read_file,
            permission_level="readonly",
        ))

        self.register(ToolSpec(
            name="search",
            description="Search for a pattern in code or text",
            args=["text", "pattern"],
            fn=lambda text, pattern: [
                line for line in text.splitlines() if pattern.lower() in line.lower()
            ],
            permission_level="readonly",
        ))

        self.register(ToolSpec(
            name="syntax_check",
            description="Check Python code for syntax errors",
            args=["code"],
            fn=self._syntax_check,
            permission_level="readonly",
        ))

    @staticmethod
    def _safe_read_file(path: str) -> str:
        """Read files only from /tmp for safety."""
        import os
        path = os.path.realpath(path)
        if not path.startswith("/tmp"):
            raise PermissionError("file_reader only allows reading from /tmp")
        with open(path) as f:
            return f.read()

    @staticmethod
    def _syntax_check(code: str) -> dict[str, Any]:
        import ast
        try:
            ast.parse(code)
            return {"valid": True, "error": None}
        except SyntaxError as e:
            return {"valid": False, "error": str(e)}


class SkillLibrary:
    """
    Persistent library of reusable code skills.

    Paper reference: §3.2 — "episodic/skill memory" as a harness mechanism for
    long-horizon tasks. §3.5 — "reusable skills" promoted from agent trajectories.
    """

    def __init__(self):
        self._skills: dict[str, Skill] = {}

    def add_skill(self, skill: Skill) -> None:
        self._skills[skill.skill_id] = skill
        logger.debug(f"Skill added: {skill.name}")

    def search(self, query: str, top_k: int = 3) -> list[Skill]:
        """Simple keyword-based skill search (in production: embedding-based)."""
        query_lower = query.lower()
        scored = []
        for skill in self._skills.values():
            score = 0
            for word in query_lower.split():
                if word in skill.description.lower() or word in " ".join(skill.tags).lower():
                    score += 1
            if score > 0:
                scored.append((score, skill))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [s for _, s in scored[:top_k]]

    def update_success_rate(self, skill_id: str, success: bool) -> None:
        if skill_id in self._skills:
            s = self._skills[skill_id]
            s.usage_count += 1
            alpha = 0.1
            s.success_rate = (1 - alpha) * s.success_rate + alpha * (1.0 if success else 0.0)

    def list_skills(self) -> list[dict[str, Any]]:
        return [
            {"id": s.skill_id, "name": s.name, "description": s.description,
             "usage_count": s.usage_count, "success_rate": s.success_rate}
            for s in self._skills.values()
        ]
