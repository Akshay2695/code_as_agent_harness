"""
Layer 1: Code for Environment Modeling.

Represents environment state as executable/inspectable code artifacts:
tests, execution traces, repositories, and simulators.

Paper reference: §2.3 — "Code for environment modeling represents world state, transition
dynamics, and feedback signals through program states, repositories, simulators, tests,
and logs that agents can execute, edit, and query."
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..harness.executor import SandboxedExecutor
from ..harness.base import ExecutionResult

logger = logging.getLogger("code_harness.environment")


@dataclass
class EnvironmentState:
    """
    Represents the current state of the code environment as inspectable artifacts.

    Paper reference: §2.3 — "The evolving program represents task progress in a
    persistent, modifiable form across steps."
    """
    current_code: str = ""
    test_suite: str = ""
    execution_trace: list[dict[str, Any]] = field(default_factory=list)
    repository_files: dict[str, str] = field(default_factory=dict)
    passing_tests: int = 0
    total_tests: int = 0
    error_history: list[str] = field(default_factory=list)

    def record_execution(self, code: str, result: ExecutionResult) -> None:
        """Record an execution step to the trace."""
        self.execution_trace.append({
            "code_snippet": code[:200],
            "stdout": result.stdout[:500],
            "stderr": result.stderr[:500],
            "success": result.success,
            "error_type": result.error_type,
        })
        if not result.success and result.stderr:
            self.error_history.append(result.stderr[:300])

    def to_context_string(self) -> str:
        """Serialize state to a string for inclusion in LLM prompts."""
        parts = []
        if self.current_code:
            parts.append(f"Current solution:\n```python\n{self.current_code[:1000]}\n```")
        if self.test_suite:
            parts.append(f"Test suite:\n```python\n{self.test_suite[:500]}\n```")
        if self.passing_tests > 0 or self.total_tests > 0:
            parts.append(f"Test status: {self.passing_tests}/{self.total_tests} passing")
        if self.error_history:
            parts.append(f"Recent errors:\n" + "\n".join(self.error_history[-3:]))
        if self.execution_trace:
            last = self.execution_trace[-1]
            parts.append(
                f"Last execution: {'SUCCESS' if last['success'] else 'FAILED'}\n"
                f"Output: {last['stdout'][:200]}"
            )
        return "\n\n".join(parts)


class CodeEnvironment:
    """
    Code-centric environment that tracks state through executable artifacts.

    Implements the environment-as-code paradigm: tests define correctness,
    execution traces define history, and the repository defines the world model.

    Paper reference: §2.3 — "software-engineering or interactive environments use
    codebases, execution traces, tests, and runtime feedback as structured representations
    of environment state and dynamics, in which agents plan, act, and revise their behavior
    [yang2023intercode, jimenez2023swe, liu2023agentbench]."
    """

    def __init__(self, task_description: str, executor: SandboxedExecutor | None = None):
        self.task_description = task_description
        self.executor = executor or SandboxedExecutor()
        self.state = EnvironmentState()
        self._step_count = 0

    def set_test_suite(self, test_code: str) -> None:
        """Set the verification oracle (test suite) for this environment."""
        self.state.test_suite = test_code

    def step(self, code: str) -> dict[str, Any]:
        """
        Execute a code action and return the environment observation.

        This implements the core environment step loop from §2.3:
        the agent submits code, the environment executes it, and returns
        structured feedback (stdout, test results, error signals).
        """
        self._step_count += 1
        self.state.current_code = code

        exec_result = self.executor.execute(code)
        self.state.record_execution(code, exec_result)

        observation: dict[str, Any] = {
            "step": self._step_count,
            "execution_success": exec_result.success,
            "stdout": exec_result.stdout,
            "stderr": exec_result.stderr,
            "error_type": exec_result.error_type,
        }

        if self.state.test_suite and exec_result.success:
            test_result = self.executor.execute_tests(code, self.state.test_suite)
            from ..harness.verifier import TestOracle
            oracle = TestOracle(self.executor)
            report = oracle.verify(code, self.state.test_suite)
            self.state.passing_tests = report.passed_tests
            self.state.total_tests = report.total_tests

            observation["test_result"] = report.result.value
            observation["pass_rate"] = report.pass_rate
            observation["test_errors"] = report.errors[:3]
        else:
            observation["test_result"] = "not_run" if not exec_result.success else "no_tests"
            observation["pass_rate"] = 0.0
            observation["test_errors"] = []

        observation["environment_context"] = self.state.to_context_string()
        return observation

    def reset(self) -> dict[str, Any]:
        """Reset the environment to initial state."""
        self.state = EnvironmentState()
        self._step_count = 0
        return {
            "task": self.task_description,
            "step": 0,
            "environment_context": "",
        }


class ExecutionTraceAnalyzer:
    """
    Analyzes execution traces to extract feedback for the agent.

    Paper reference: §2.3 — "execution traces" as structured representations;
    §3.4 — traces used in the PEV loop to inform verification and revision decisions.
    """

    def analyze(self, trace: list[dict[str, Any]]) -> dict[str, Any]:
        """Extract insights from the execution trace."""
        if not trace:
            return {"summary": "No trace available", "pattern": "none"}

        errors = [t for t in trace if not t.get("success", True)]
        successes = [t for t in trace if t.get("success", False)]

        error_types: dict[str, int] = {}
        for t in errors:
            et = t.get("error_type", "unknown")
            error_types[et] = error_types.get(et, 0) + 1

        common_error = max(error_types, key=lambda k: error_types[k]) if error_types else None

        pattern = "improving" if len(successes) > len(errors) else "struggling"
        if len(errors) > 0 and len(successes) == 0:
            pattern = "blocked"

        return {
            "total_steps": len(trace),
            "successes": len(successes),
            "failures": len(errors),
            "error_types": error_types,
            "common_error": common_error,
            "pattern": pattern,
            "last_error": errors[-1].get("stderr", "") if errors else "",
            "summary": (
                f"{len(successes)}/{len(trace)} steps succeeded. "
                f"Most common error: {common_error or 'none'}. "
                f"Pattern: {pattern}."
            ),
        }
