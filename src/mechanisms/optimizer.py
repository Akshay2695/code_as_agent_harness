"""
Layer 2: Adaptive Harness Optimization.

Implements self-improving harness via trajectory analysis and LLM-driven optimization.

Paper reference: §3.5 — "Agentic harness engineering (§3.5) studies how the harness
itself can be measured and improved through deep telemetry, evolution agents,
replay-based evaluation, and governed harness mutation."
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..harness.base import AgentTrajectory, TaskStatus
from ..llm.client import BaseLLMClient
from ..llm.prompts import HARNESS_OPTIMIZER_SYSTEM

logger = logging.getLogger("code_harness.optimizer")


@dataclass
class HarnessMetrics:
    """
    Telemetry metrics collected from harness execution.

    Paper reference: §5.2.1 — trajectory efficiency: "number of tool calls,
    tokens, edits, executions, and wall-clock time."
    """
    total_tasks: int = 0
    successful_tasks: int = 0
    failed_tasks: int = 0
    avg_pev_iterations: float = 0.0
    avg_llm_calls: float = 0.0
    avg_tool_calls: float = 0.0
    avg_wall_time_ms: float = 0.0
    avg_tokens: float = 0.0
    recovery_rate: float = 0.0
    common_error_types: dict[str, int] = field(default_factory=dict)

    @property
    def success_rate(self) -> float:
        if self.total_tasks == 0:
            return 0.0
        return self.successful_tasks / self.total_tasks

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_tasks": self.total_tasks,
            "success_rate": self.success_rate,
            "avg_pev_iterations": self.avg_pev_iterations,
            "avg_llm_calls": self.avg_llm_calls,
            "avg_tool_calls": self.avg_tool_calls,
            "avg_wall_time_ms": self.avg_wall_time_ms,
            "avg_tokens": self.avg_tokens,
            "recovery_rate": self.recovery_rate,
            "common_errors": self.common_error_types,
        }


@dataclass
class OptimizationRecommendation:
    """A harness optimization recommendation produced by the optimizer agent."""
    analysis: str
    recommendations: list[str]
    priority_changes: dict[str, Any]
    estimated_improvement: float = 0.0


class HarnessOptimizer:
    """
    Adaptive harness optimizer that analyzes trajectories and suggests improvements.

    Implements the "evolution agent" concept from §3.5: the harness is treated as
    a first-class artifact that can be measured, analyzed, and improved.

    Paper reference: §3.5 — "deep telemetry, evolution agents, replay-based evaluation,
    and governed harness mutation." The optimizer acts as a meta-agent that observes
    harness performance and proposes configuration changes.
    """

    def __init__(self, llm: BaseLLMClient):
        self.llm = llm
        self._trajectory_buffer: list[AgentTrajectory] = []

    def record_trajectory(self, trajectory: AgentTrajectory) -> None:
        """Add a completed trajectory to the optimization buffer."""
        self._trajectory_buffer.append(trajectory)

    def compute_metrics(self) -> HarnessMetrics:
        """Compute aggregate metrics from recorded trajectories."""
        if not self._trajectory_buffer:
            return HarnessMetrics()

        trajectories = self._trajectory_buffer
        n = len(trajectories)
        successful = [t for t in trajectories if t.status == TaskStatus.SUCCESS]
        failed = [t for t in trajectories if t.status == TaskStatus.FAILED]

        recovered = sum(
            1 for t in successful
            if t.pev_iterations > 1
        )

        error_types: dict[str, int] = {}
        for t in trajectories:
            for step in t.steps:
                if step.execution_result and step.execution_result.error_type:
                    et = step.execution_result.error_type
                    error_types[et] = error_types.get(et, 0) + 1

        metrics = HarnessMetrics(
            total_tasks=n,
            successful_tasks=len(successful),
            failed_tasks=len(failed),
            avg_pev_iterations=sum(t.pev_iterations for t in trajectories) / n,
            avg_llm_calls=sum(t.total_llm_calls for t in trajectories) / n,
            avg_tool_calls=sum(t.total_tool_calls for t in trajectories) / n,
            avg_wall_time_ms=sum(t.wall_time_ms for t in trajectories) / n,
            avg_tokens=sum(t.total_tokens for t in trajectories) / n,
            recovery_rate=recovered / max(len(successful), 1),
            common_error_types=error_types,
        )
        return metrics

    def optimize(self, current_config: dict[str, Any]) -> OptimizationRecommendation:
        """
        Analyze collected trajectories and recommend harness improvements.

        Paper reference: §3.5 — "replay-based evaluation" and "governed harness mutation."
        The optimizer reviews trajectory telemetry and proposes config changes.
        """
        metrics = self.compute_metrics()
        trajectory_summary = self._build_trajectory_summary(metrics)

        prompt = (
            f"Current harness config:\n{json.dumps(current_config, indent=2)}\n\n"
            f"Performance summary:\n{trajectory_summary}\n\n"
            f"Suggest improvements to the harness configuration."
        )
        system = HARNESS_OPTIMIZER_SYSTEM.format(trajectory_summary=trajectory_summary)
        response = self.llm.chat(prompt, system=system)

        return self._parse_recommendation(response, metrics)

    def _build_trajectory_summary(self, metrics: HarnessMetrics) -> str:
        lines = [
            f"Tasks: {metrics.total_tasks} total, {metrics.successful_tasks} successful "
            f"({metrics.success_rate:.1%} success rate)",
            f"Avg PEV iterations: {metrics.avg_pev_iterations:.1f}",
            f"Avg LLM calls: {metrics.avg_llm_calls:.1f}",
            f"Avg tokens: {metrics.avg_tokens:.0f}",
            f"Avg wall time: {metrics.avg_wall_time_ms:.0f}ms",
            f"Recovery rate: {metrics.recovery_rate:.1%}",
        ]
        if metrics.common_error_types:
            top_errors = sorted(metrics.common_error_types.items(), key=lambda x: x[1], reverse=True)[:3]
            lines.append(f"Top errors: {', '.join(f'{k}({v})' for k, v in top_errors)}")
        return "\n".join(lines)

    @staticmethod
    def _parse_recommendation(response: str, metrics: HarnessMetrics) -> OptimizationRecommendation:
        """Parse optimizer response into structured recommendation."""
        import re
        json_match = re.search(r'\{.*\}', response, re.DOTALL)
        if json_match:
            try:
                data = json.loads(json_match.group())
                return OptimizationRecommendation(
                    analysis=data.get("analysis", response[:300]),
                    recommendations=data.get("recommendations", []),
                    priority_changes=data.get("priority_changes", {}),
                    estimated_improvement=0.1 if metrics.success_rate < 0.8 else 0.05,
                )
            except json.JSONDecodeError:
                pass
        return OptimizationRecommendation(
            analysis=response[:500],
            recommendations=["Increase max_pev_iterations", "Add more test cases"],
            priority_changes={},
            estimated_improvement=0.05,
        )

    def apply_recommendations(
        self, config: dict[str, Any], recommendation: OptimizationRecommendation
    ) -> dict[str, Any]:
        """
        Apply priority changes from a recommendation to the config.

        Paper reference: §3.5 — "governed harness mutation" — changes are applied
        only to safe, pre-approved configuration keys.
        """
        SAFE_KEYS = {
            "harness.max_pev_iterations",
            "harness.planning.max_subtasks",
            "harness.memory.episodic_memory_top_k",
            "harness.memory.working_memory_capacity",
        }

        import copy
        new_config = copy.deepcopy(config)
        for key, value in recommendation.priority_changes.items():
            if key not in SAFE_KEYS:
                logger.warning(f"Skipping unsafe config mutation: {key}")
                continue
            parts = key.split(".")
            node = new_config
            for part in parts[:-1]:
                node = node.setdefault(part, {})
            node[parts[-1]] = value
            logger.info(f"Config updated: {key} = {value}")

        return new_config
