"""
Multi-agent orchestrator for the code-as-agent harness.

Paper reference: §4.1 — "Improved Coding Support through Multi-agent Collaboration."
§4.2 — "Execution Feedback and Shared-Harness Synchronization."
§4.4 — "Patterns and Trends" in multi-agent coordination.

Implements the role-based workflow:
  Architect → Coder → Tester → Reviewer → (loop back to Coder if rejected)
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from typing import Any

from ..harness.base import AgentTrajectory, HarnessStep, Task, TaskStatus
from ..harness.executor import SandboxedExecutor
from ..llm.client import BaseLLMClient
from ..multi_agent.agents import (
    AgentOutput,
    ArchitectAgent,
    CoderAgent,
    ReviewerAgent,
    TesterAgent,
)
from ..multi_agent.shared_state import ArtifactStatus, SharedHarnessState

logger = logging.getLogger("code_harness.orchestrator")


@dataclass
class OrchestrationConfig:
    """Configuration for multi-agent orchestration."""
    max_rounds: int = 3
    confidence_threshold: float = 0.7
    require_all_roles: bool = True
    roles: list[str] = field(default_factory=lambda: ["architect", "coder", "tester", "reviewer"])


@dataclass
class OrchestrationResult:
    """Result of multi-agent orchestration for a single task."""
    task_id: str
    final_code: str
    success: bool
    rounds: int
    agent_outputs: list[AgentOutput] = field(default_factory=list)
    shared_state_summary: dict[str, Any] = field(default_factory=dict)
    total_llm_calls: int = 0
    wall_time_ms: float = 0.0

    def to_trajectory(self) -> AgentTrajectory:
        traj = AgentTrajectory(
            task_id=self.task_id,
            task_description=f"Multi-agent task {self.task_id}",
            final_code=self.final_code,
            status=TaskStatus.SUCCESS if self.success else TaskStatus.FAILED,
            total_llm_calls=self.total_llm_calls,
            wall_time_ms=self.wall_time_ms,
            pev_iterations=self.rounds,
        )
        for i, output in enumerate(self.agent_outputs):
            step = HarnessStep(
                step_id=i,
                action_type=f"{output.role}:{output.action}",
                description=output.message,
                code=output.content if output.role in ("coder",) else "",
                llm_calls=1,
            )
            traj.steps.append(step)
        return traj


class MultiAgentOrchestrator:
    """
    Orchestrates role-specialized agents through a structured collaboration workflow.

    Implements the ChatDev/MetaGPT-style pipeline with:
    - Shared code artifact state
    - Role-specialized agents (architect, coder, tester, reviewer)
    - Iterative refinement when review rejects

    Paper reference: §4.1 — "Coordinated through structured communication protocols
    and shared code artifacts, these role-specialized agents turn code from a mere
    output target into the shared substrate through which the overall harness plans,
    acts, verifies, and improves itself."
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        config: OrchestrationConfig | None = None,
        executor: SandboxedExecutor | None = None,
    ):
        self.llm = llm
        self.config = config or OrchestrationConfig()
        self.executor = executor or SandboxedExecutor()

    def run(self, task: Task) -> OrchestrationResult:
        """Run the multi-agent pipeline for a task."""
        t_start = time.perf_counter()
        shared_state = SharedHarnessState()
        all_outputs: list[AgentOutput] = []

        architect = ArchitectAgent(self.llm, shared_state)
        coder = CoderAgent(self.llm, shared_state)
        tester = TesterAgent(self.llm, shared_state, self.executor)
        reviewer = ReviewerAgent(self.llm, shared_state, self.config.confidence_threshold)

        logger.info(f"[Orchestrator] Starting multi-agent pipeline for task: {task.task_id}")

        arch_out = architect.act(task.description)
        all_outputs.append(arch_out)
        logger.info(f"  [Architect] {arch_out.message}")

        final_code = ""
        success = False

        for round_num in range(1, self.config.max_rounds + 1):
            logger.info(f"[Orchestrator] Round {round_num}/{self.config.max_rounds}")

            code_out = coder.act(task.description)
            all_outputs.append(code_out)
            logger.info(f"  [Coder] {code_out.message}")

            test_out = tester.act(task.description)
            all_outputs.append(test_out)
            logger.info(f"  [Tester] {test_out.message}")

            review_out = reviewer.act(task.description)
            all_outputs.append(review_out)
            logger.info(f"  [Reviewer] {review_out.message}")

            approved_solution = shared_state.get_approved_solution()
            if approved_solution:
                final_code = approved_solution.content
                success = True
                logger.info(f"[Orchestrator] Solution approved in round {round_num}")
                break

            if round_num < self.config.max_rounds:
                logger.info(f"[Orchestrator] Solution rejected — starting round {round_num + 1}")

        if not success:
            latest = shared_state.get_latest_solution()
            if latest:
                final_code = latest.content

        wall_time_ms = (time.perf_counter() - t_start) * 1000
        total_llm_calls = sum(
            a.turn_count for a in [architect, coder, tester, reviewer]
        )

        return OrchestrationResult(
            task_id=task.task_id,
            final_code=final_code,
            success=success,
            rounds=round_num,
            agent_outputs=all_outputs,
            shared_state_summary=shared_state.summary(),
            total_llm_calls=total_llm_calls,
            wall_time_ms=wall_time_ms,
        )
