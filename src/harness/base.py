"""
Base harness classes and data structures.

Paper reference: §1 Introduction — "An agent harness refers to the software layer that
surrounds an LLM with tools, APIs, sandboxes, memory, validators, permission boundaries,
execution loops, and feedback channels, thereby turning a stateless model into a functional
agent capable of long-running task execution."
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TaskStatus(str, Enum):
    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    SUCCESS = "success"
    FAILED = "failed"
    TIMEOUT = "timeout"


class VerificationResult(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    ERROR = "error"
    PARTIAL = "partial"


@dataclass
class ExecutionResult:
    """Result of sandboxed code execution."""
    stdout: str
    stderr: str
    return_value: Any
    success: bool
    execution_time_ms: float
    error_type: str | None = None


@dataclass
class VerificationReport:
    """Outcome of the verification oracle (tests, static analysis)."""
    result: VerificationResult
    passed_tests: int
    total_tests: int
    errors: list[str] = field(default_factory=list)
    coverage: float = 0.0

    @property
    def pass_rate(self) -> float:
        if self.total_tests == 0:
            return 0.0
        return self.passed_tests / self.total_tests


@dataclass
class HarnessStep:
    """A single step in the agent's execution trajectory.

    Paper reference: §3.4 — "plans form contracts over intended changes, execution
    applies them inside sandboxed and permissioned environments, and verification uses
    deterministic sensors and human-review gates."
    """
    step_id: int
    action_type: str
    description: str
    code: str = ""
    execution_result: ExecutionResult | None = None
    verification_report: VerificationReport | None = None
    llm_calls: int = 0
    tool_calls: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "step_id": self.step_id,
            "action_type": self.action_type,
            "description": self.description,
            "code_length": len(self.code),
            "success": self.execution_result.success if self.execution_result else None,
            "verification": self.verification_report.result.value if self.verification_report else None,
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
        }


@dataclass
class AgentTrajectory:
    """Full trajectory of an agent solving a task.

    Paper reference: §5.2.1 — trajectory efficiency metrics: "number of tool calls,
    tokens, edits, executions, and wall-clock time."
    """
    task_id: str
    task_description: str
    steps: list[HarnessStep] = field(default_factory=list)
    final_code: str = ""
    status: TaskStatus = TaskStatus.PENDING
    total_llm_calls: int = 0
    total_tool_calls: int = 0
    total_tokens: int = 0
    wall_time_ms: float = 0.0
    pev_iterations: int = 0

    def add_step(self, step: HarnessStep) -> None:
        self.steps.append(step)
        self.total_llm_calls += step.llm_calls
        self.total_tool_calls += step.tool_calls

    def to_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "status": self.status.value,
            "n_steps": len(self.steps),
            "total_llm_calls": self.total_llm_calls,
            "total_tool_calls": self.total_tool_calls,
            "total_tokens": self.total_tokens,
            "wall_time_ms": self.wall_time_ms,
            "pev_iterations": self.pev_iterations,
            "steps": [s.to_dict() for s in self.steps],
        }


@dataclass
class Task:
    """A coding task with specification and ground-truth tests."""
    task_id: str
    description: str
    function_signature: str
    examples: list[dict[str, Any]] = field(default_factory=list)
    test_cases: list[dict[str, Any]] = field(default_factory=list)
    canonical_solution: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def get_test_code(self) -> str:
        """Generate pytest-compatible test code from test cases."""
        lines = [f"# Auto-generated tests for task: {self.task_id}"]
        for i, tc in enumerate(self.test_cases):
            inp = tc.get("input", "")
            expected = tc.get("expected_output", "")
            lines.append(f"\ndef test_case_{i}():")
            lines.append(f"    result = solution({inp})")
            lines.append(f"    assert result == {expected!r}, f'Expected {expected!r}, got {{result!r}}'")
        return "\n".join(lines)
