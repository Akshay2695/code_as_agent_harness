"""
Layer 2: Plan-Execute-Verify (PEV) Control Loop.

The core control mechanism of the code-as-agent harness.

Paper reference: §3.4 — "Harness Control through the Plan, Execute, and Verify Loop
reframes feedback-driven debugging as a broader control process: plans form contracts
over intended changes, execution applies them inside sandboxed and permissioned
environments, and verification uses deterministic sensors and human-review gates to
decide whether the state should be accepted, revised, escalated, or rolled back."
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from ..harness.base import (
    AgentTrajectory,
    HarnessStep,
    Task,
    TaskStatus,
    VerificationResult,
)
from ..harness.executor import SandboxedExecutor
from ..harness.verifier import TestOracle, StaticAnalyzer
from ..interface.environment import CodeEnvironment
from ..llm.client import BaseLLMClient
from ..llm.prompts import CODER_SYSTEM, DEBUGGER_SYSTEM, TESTER_SYSTEM
from ..mechanisms.memory import ContextManager
from ..mechanisms.planner import HierarchicalPlanner, Plan
from ..utils import extract_code_blocks

logger = logging.getLogger("code_harness.pev_loop")


@dataclass
class PEVConfig:
    """Configuration for the PEV control loop."""
    max_iterations: int = 5
    execution_timeout: float = 10.0
    require_tests: bool = True
    static_analysis: bool = True
    max_retries_on_timeout: int = 1
    early_stop_on_pass: bool = True


@dataclass
class PEVIterationResult:
    """Result of a single PEV iteration."""
    iteration: int
    plan_summary: str
    code: str
    execution_success: bool
    verification_result: VerificationResult
    pass_rate: float
    errors: list[str]
    feedback: str


class PEVLoop:
    """
    Plan-Execute-Verify control loop — the central harness control mechanism.

    Each iteration:
      1. PLAN  — (re)plan based on current state and feedback
      2. EXECUTE — run generated code in sandbox
      3. VERIFY — check against oracle (tests + static analysis)
      4. DECIDE — accept / revise / escalate / rollback

    Paper reference: §3.4 — This loop is the operationalization of the harness
    as a "feedback-driven control process." The loop continues until verification
    passes or max_iterations is reached.
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        config: PEVConfig | None = None,
        context_manager: ContextManager | None = None,
    ):
        self.llm = llm
        self.config = config or PEVConfig()
        self.context_manager = context_manager or ContextManager()
        self.executor = SandboxedExecutor(timeout=self.config.execution_timeout)
        self.oracle = TestOracle(self.executor)
        self.analyzer = StaticAnalyzer()
        self.planner = HierarchicalPlanner(llm)

    def run(self, task: Task) -> AgentTrajectory:
        """
        Run the full PEV loop for a task and return the execution trajectory.

        Paper reference: §3.4 — "plans form contracts over intended changes,
        execution applies them inside sandboxed and permissioned environments,
        and verification uses deterministic sensors."
        """
        import time
        t_start = time.perf_counter()

        trajectory = AgentTrajectory(
            task_id=task.task_id,
            task_description=task.description,
        )
        trajectory.status = TaskStatus.IN_PROGRESS

        env = CodeEnvironment(task.description, self.executor)
        if task.test_cases:
            env.set_test_suite(task.get_test_code())

        context = self.context_manager.build_context(task.description)

        test_code = self._generate_tests(task)
        self.context_manager.observe(f"Test suite generated ({len(test_code)} chars)", "test_generation")

        current_code = ""
        current_feedback = ""

        for iteration in range(1, self.config.max_iterations + 1):
            logger.info(f"[PEV] Task {task.task_id} — Iteration {iteration}/{self.config.max_iterations}")
            step = HarnessStep(
                step_id=iteration,
                action_type="pev_iteration",
                description=f"PEV iteration {iteration}",
            )

            new_code = self._plan_and_generate(
                task, current_code, current_feedback, context, iteration
            )
            step.llm_calls += 1
            current_code = new_code
            step.code = new_code

            exec_result = self.executor.execute(new_code)
            step.execution_result = exec_result

            if not exec_result.success:
                current_feedback = self._format_execution_feedback(exec_result)
                self.context_manager.observe(
                    f"Execution failed: {exec_result.error_type}: {exec_result.stderr[:200]}",
                    "execution_error",
                )
                trajectory.add_step(step)
                continue

            report = self.oracle.verify(new_code, test_code)
            step.verification_report = report
            trajectory.pev_iterations = iteration

            if self.config.static_analysis:
                static_issues = self.analyzer.analyze(new_code)
                self.context_manager.observe(
                    f"Static analysis: {len(static_issues.get('errors', []))} errors, "
                    f"{len(static_issues.get('warnings', []))} warnings",
                    "static_analysis",
                )

            logger.info(
                f"[PEV] Iteration {iteration}: {report.result.value} "
                f"({report.passed_tests}/{report.total_tests} tests)"
            )

            if report.result == VerificationResult.PASS:
                trajectory.add_step(step)
                trajectory.final_code = new_code
                trajectory.status = TaskStatus.SUCCESS
                self.context_manager.store_episode(
                    task.description, new_code, report.__dict__, success=True
                )
                break
            else:
                current_feedback = self._format_verification_feedback(report)
                self.context_manager.observe(
                    f"Verification {report.result.value}: {report.passed_tests}/{report.total_tests} passed",
                    "verification_result",
                )
                trajectory.add_step(step)

        if trajectory.status != TaskStatus.SUCCESS:
            trajectory.status = TaskStatus.FAILED
            trajectory.final_code = current_code
            self.context_manager.store_episode(
                task.description, current_code, {}, success=False
            )

        trajectory.wall_time_ms = (time.perf_counter() - t_start) * 1000
        trajectory.total_tokens = self.llm.usage.total_prompt_tokens + self.llm.usage.total_completion_tokens
        return trajectory

    def _generate_tests(self, task: Task) -> str:
        """Generate a test suite for the task (the 'V' oracle)."""
        if task.test_cases:
            return task.get_test_code()

        prompt = (
            f"Task: {task.description}\n"
            f"Function signature: {task.function_signature}\n\n"
            f"Write comprehensive unit tests."
        )
        response = self.llm.chat(prompt, system=TESTER_SYSTEM)
        blocks = extract_code_blocks(response)
        return blocks[0] if blocks else ""

    def _plan_and_generate(
        self,
        task: Task,
        current_code: str,
        feedback: str,
        context: str,
        iteration: int,
    ) -> str:
        """Generate or revise code based on current state and feedback."""
        if iteration == 1 or not current_code:
            prompt = (
                f"Task: {task.description}\n"
                f"Function signature: {task.function_signature}\n"
            )
            if context:
                prompt += f"\n{context}"
            if task.examples:
                examples_str = "\n".join(
                    f"  Input: {e.get('input', '')} → Output: {e.get('output', '')}"
                    for e in task.examples[:3]
                )
                prompt += f"\nExamples:\n{examples_str}"
            system = CODER_SYSTEM
        else:
            prompt = (
                f"The following code has issues:\n```python\n{current_code}\n```\n\n"
                f"Feedback:\n{feedback}\n\n"
                f"Task: {task.description}\n"
                f"Provide a FIXED version of the code."
            )
            system = DEBUGGER_SYSTEM

        response = self.llm.chat(prompt, system=system)
        blocks = extract_code_blocks(response)
        return blocks[0] if blocks else response

    @staticmethod
    def _format_execution_feedback(result) -> str:
        return (
            f"Execution failed with {result.error_type}:\n"
            f"{result.stderr[:500]}"
        )

    @staticmethod
    def _format_verification_feedback(report) -> str:
        lines = [
            f"Tests: {report.passed_tests}/{report.total_tests} passed "
            f"(pass rate: {report.pass_rate:.1%})"
        ]
        if report.errors:
            lines.append("Failures:")
            for err in report.errors[:5]:
                lines.append(f"  - {err}")
        return "\n".join(lines)
