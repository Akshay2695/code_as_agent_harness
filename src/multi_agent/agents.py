"""
Role-specialized agents for multi-agent harness orchestration.

Paper reference: §4.1 — "Early systems such as ChatDev, MetaGPT, and AgentCoder
demonstrate this shift by dividing software-development responsibilities among distinct
agents such as architect, programmer, tester, reviewer, and executor."

Each agent reads/writes to the SharedHarnessState, implementing the
"shared code-centric harness substrate" (§4.3).
"""

from __future__ import annotations

import json
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from ..harness.executor import SandboxedExecutor
from ..harness.verifier import TestOracle
from ..llm.client import BaseLLMClient
from ..llm.prompts import (
    ARCHITECT_SYSTEM,
    CODER_SYSTEM,
    DEBUGGER_SYSTEM,
    REVIEWER_SYSTEM,
    TESTER_SYSTEM,
)
from ..multi_agent.shared_state import ArtifactStatus, CodeArtifact, SharedHarnessState
from ..utils import extract_code_blocks

logger = logging.getLogger("code_harness.agents")


@dataclass
class AgentOutput:
    """Output from a single agent's work turn."""
    agent_id: str
    role: str
    action: str
    artifact_id: str | None = None
    content: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)
    success: bool = True
    message: str = ""


class BaseAgent(ABC):
    """Base class for all role-specialized agents in the multi-agent harness."""

    def __init__(self, agent_id: str, role: str, llm: BaseLLMClient, shared_state: SharedHarnessState):
        self.agent_id = agent_id
        self.role = role
        self.llm = llm
        self.shared_state = shared_state
        self.turn_count = 0

    @abstractmethod
    def act(self, task_description: str, **kwargs) -> AgentOutput:
        pass

    def _broadcast(self, message: str) -> None:
        self.shared_state.broadcast(self.agent_id, message)

    def _log(self, msg: str) -> None:
        logger.info(f"[{self.role.upper()}:{self.agent_id}] {msg}")


class ArchitectAgent(BaseAgent):
    """
    Architect agent — designs the solution approach and API contract.

    Paper reference: §4.1 — "architect" role in ChatDev/MetaGPT-style systems.
    Creates the high-level design that the Coder implements.
    """

    def __init__(self, llm: BaseLLMClient, shared_state: SharedHarnessState):
        super().__init__("architect-1", "architect", llm, shared_state)

    def act(self, task_description: str, **kwargs) -> AgentOutput:
        self.turn_count += 1
        self._log(f"Designing solution for: {task_description[:80]}")

        prompt = f"Design a solution for this task:\n{task_description}"
        response = self.llm.chat(prompt, system=ARCHITECT_SYSTEM)

        design = self._parse_design(response)
        artifact = CodeArtifact(
            artifact_id="design-1",
            content=json.dumps(design, indent=2),
            artifact_type="design",
            author=self.agent_id,
        )
        self.shared_state.put_artifact(artifact)
        self._broadcast(f"Design ready: {design.get('signature', 'unknown signature')}")

        return AgentOutput(
            agent_id=self.agent_id,
            role=self.role,
            action="design",
            artifact_id="design-1",
            content=json.dumps(design),
            metadata=design,
            success=True,
            message=f"Architecture designed: {design.get('approach', '')}",
        )

    def _parse_design(self, response: str) -> dict[str, Any]:
        import re
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        return {
            "design": response[:200],
            "signature": "def solution(*args)",
            "edge_cases": [],
            "approach": response[:100],
        }


class CoderAgent(BaseAgent):
    """
    Coder agent — implements the solution based on the architect's design.

    Paper reference: §4.1 — "programmer" role. Reads the design from shared state,
    generates code, and writes the solution artifact back.
    """

    def __init__(self, llm: BaseLLMClient, shared_state: SharedHarnessState):
        super().__init__("coder-1", "coder", llm, shared_state)

    def act(self, task_description: str, **kwargs) -> AgentOutput:
        self.turn_count += 1
        self._log("Implementing solution")

        design_artifact = self.shared_state.get_artifact("design-1")
        design_context = ""
        if design_artifact:
            try:
                design = json.loads(design_artifact.content)
                design_context = (
                    f"\nDesign:\n"
                    f"- Signature: {design.get('signature', '')}\n"
                    f"- Approach: {design.get('approach', '')}\n"
                    f"- Edge cases: {design.get('edge_cases', [])}"
                )
            except Exception:
                design_context = f"\nDesign: {design_artifact.content[:200]}"

        feedback_context = ""
        review = self.shared_state.get_artifact("review-1")
        if review and review.status == ArtifactStatus.REJECTED:
            try:
                review_data = json.loads(review.content)
                issues = review_data.get("issues", [])
                feedback_context = f"\nPrevious review issues:\n" + "\n".join(f"- {i}" for i in issues)
            except Exception:
                feedback_context = f"\nPrevious review: {review.content[:200]}"

        current_solution = self.shared_state.get_artifact("solution-1")
        if current_solution and feedback_context:
            prompt = (
                f"Fix this code:\n```python\n{current_solution.content}\n```\n"
                f"Task: {task_description}{design_context}{feedback_context}"
            )
            system = DEBUGGER_SYSTEM
        else:
            prompt = f"Implement: {task_description}{design_context}"
            system = CODER_SYSTEM

        response = self.llm.chat(prompt, system=system)
        blocks = extract_code_blocks(response)
        code = blocks[0] if blocks else response

        existing = self.shared_state.get_artifact("solution-1")
        if existing:
            existing.update(code, self.agent_id, "New implementation")
            self.shared_state.put_artifact(existing)
            artifact_id = "solution-1"
        else:
            artifact = CodeArtifact(
                artifact_id="solution-1",
                content=code,
                artifact_type="solution",
                author=self.agent_id,
            )
            self.shared_state.put_artifact(artifact)
            artifact_id = "solution-1"

        self._broadcast(f"Solution written ({len(code)} chars)")

        return AgentOutput(
            agent_id=self.agent_id,
            role=self.role,
            action="implement",
            artifact_id=artifact_id,
            content=code,
            success=True,
            message=f"Solution implemented ({len(code)} chars)",
        )


class TesterAgent(BaseAgent):
    """
    Tester agent — writes and runs tests against the solution.

    Paper reference: §4.1 — "tester" role. Generates tests, runs them,
    and writes results to shared state for the reviewer.
    """

    def __init__(self, llm: BaseLLMClient, shared_state: SharedHarnessState, executor: SandboxedExecutor | None = None):
        super().__init__("tester-1", "tester", llm, shared_state)
        self.executor = executor or SandboxedExecutor()
        self.oracle = TestOracle(self.executor)

    def act(self, task_description: str, **kwargs) -> AgentOutput:
        self.turn_count += 1
        self._log("Generating and running tests")

        solution_artifact = self.shared_state.get_artifact("solution-1")
        if not solution_artifact:
            return AgentOutput(
                agent_id=self.agent_id,
                role=self.role,
                action="test",
                success=False,
                message="No solution artifact found",
            )

        solution_code = solution_artifact.content
        test_artifact = self.shared_state.get_artifact("tests-1")

        if not test_artifact:
            prompt = f"Task: {task_description}\n\nWrite unit tests for:\n```python\n{solution_code[:800]}\n```"
            response = self.llm.chat(prompt, system=TESTER_SYSTEM)
            blocks = extract_code_blocks(response)
            test_code = blocks[0] if blocks else response

            artifact = CodeArtifact(
                artifact_id="tests-1",
                content=test_code,
                artifact_type="tests",
                author=self.agent_id,
            )
            self.shared_state.put_artifact(artifact)
        else:
            test_code = test_artifact.content

        report = self.oracle.verify(solution_code, test_code)
        test_results = {
            "result": report.result.value,
            "passed": report.passed_tests,
            "total": report.total_tests,
            "pass_rate": report.pass_rate,
            "errors": report.errors[:5],
        }

        results_artifact = CodeArtifact(
            artifact_id="test-results-1",
            content=json.dumps(test_results),
            artifact_type="test_results",
            author=self.agent_id,
        )
        self.shared_state.put_artifact(results_artifact)

        self._broadcast(
            f"Tests: {report.passed_tests}/{report.total_tests} passed ({report.result.value})"
        )

        return AgentOutput(
            agent_id=self.agent_id,
            role=self.role,
            action="test",
            artifact_id="test-results-1",
            content=json.dumps(test_results),
            metadata=test_results,
            success=report.result.value in ("pass", "partial"),
            message=f"{report.passed_tests}/{report.total_tests} tests passed",
        )


class ReviewerAgent(BaseAgent):
    """
    Reviewer agent — reviews code quality and decides approve/reject.

    Paper reference: §4.1 — "reviewer" role. Reads solution + test results,
    produces a structured review, and either approves or rejects the artifact.
    §4.2 — "independent coordination and verification channels."
    """

    def __init__(self, llm: BaseLLMClient, shared_state: SharedHarnessState, confidence_threshold: float = 0.7):
        super().__init__("reviewer-1", "reviewer", llm, shared_state)
        self.confidence_threshold = confidence_threshold

    def act(self, task_description: str, **kwargs) -> AgentOutput:
        self.turn_count += 1
        self._log("Reviewing solution")

        solution_artifact = self.shared_state.get_artifact("solution-1")
        test_results_artifact = self.shared_state.get_artifact("test-results-1")

        if not solution_artifact:
            return AgentOutput(
                agent_id=self.agent_id,
                role=self.role,
                action="review",
                success=False,
                message="No solution to review",
            )

        solution_code = solution_artifact.content
        test_summary = ""
        if test_results_artifact:
            try:
                tr = json.loads(test_results_artifact.content)
                test_summary = (
                    f"\nTest results: {tr['passed']}/{tr['total']} passed ({tr['result']})"
                )
            except Exception:
                test_summary = f"\nTest results: {test_results_artifact.content[:200]}"

        prompt = (
            f"Task: {task_description}\n\n"
            f"Code to review:\n```python\n{solution_code[:1500]}\n```"
            f"{test_summary}"
        )
        response = self.llm.chat(prompt, system=REVIEWER_SYSTEM)

        review_data = self._parse_review(response)
        review_artifact = CodeArtifact(
            artifact_id="review-1",
            content=json.dumps(review_data),
            artifact_type="review",
            author=self.agent_id,
        )

        approved = (
            review_data.get("approved", False)
            and review_data.get("confidence", 0.0) >= self.confidence_threshold
        )

        if approved:
            solution_artifact.approve(self.agent_id)
            self.shared_state.put_artifact(solution_artifact)
            review_artifact.approve(self.agent_id)
            self._broadcast("Solution APPROVED")
        else:
            issues = review_data.get("issues", [])
            solution_artifact.reject(self.agent_id, "; ".join(issues[:2]))
            self.shared_state.put_artifact(solution_artifact)
            review_artifact.reject(self.agent_id, "; ".join(issues[:2]))
            self._broadcast(f"Solution REJECTED: {', '.join(issues[:2])}")

        self.shared_state.put_artifact(review_artifact)

        return AgentOutput(
            agent_id=self.agent_id,
            role=self.role,
            action="review",
            artifact_id="review-1",
            content=json.dumps(review_data),
            metadata=review_data,
            success=approved,
            message="APPROVED" if approved else f"REJECTED: {review_data.get('issues', ['unknown'])[:1]}",
        )

    def _parse_review(self, response: str) -> dict[str, Any]:
        import re
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        approved = "approved" in response.lower() and "rejected" not in response.lower()
        return {
            "approved": approved,
            "issues": [] if approved else ["Review parsing failed"],
            "suggestions": [],
            "confidence": 0.8 if approved else 0.3,
        }
