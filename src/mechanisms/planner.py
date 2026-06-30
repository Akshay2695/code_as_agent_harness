"""
Layer 2: Planning for Agent Harness.

Implements task decomposition and hierarchical planning strategies.

Paper reference: §3.1 — "Planning organizes long-horizon task execution by externalizing
goals into decompositions, structural constraints, search trajectories, or
workflow-level orchestration."
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..llm.client import BaseLLMClient
from ..llm.prompts import PLANNER_SYSTEM

logger = logging.getLogger("code_harness.planner")


@dataclass
class SubTask:
    """A single planned subtask in a decomposed plan."""
    id: int
    description: str
    type: str
    depends_on: list[int] = field(default_factory=list)
    status: str = "pending"
    result: Any = None

    def is_ready(self, completed_ids: set[int]) -> bool:
        return all(dep in completed_ids for dep in self.depends_on)


@dataclass
class Plan:
    """A hierarchical task plan produced by the planner."""
    task_description: str
    subtasks: list[SubTask]
    strategy: str = "sequential"

    def get_ready_tasks(self, completed_ids: set[int]) -> list[SubTask]:
        """Return subtasks whose dependencies are all completed."""
        return [t for t in self.subtasks if t.status == "pending" and t.is_ready(completed_ids)]

    def mark_complete(self, task_id: int, result: Any = None) -> None:
        for t in self.subtasks:
            if t.id == task_id:
                t.status = "completed"
                t.result = result
                return

    def is_complete(self) -> bool:
        return all(t.status == "completed" for t in self.subtasks)

    def to_dict(self) -> dict[str, Any]:
        return {
            "task": self.task_description,
            "strategy": self.strategy,
            "subtasks": [
                {"id": t.id, "description": t.description, "type": t.type,
                 "status": t.status, "depends_on": t.depends_on}
                for t in self.subtasks
            ],
        }


class TaskPlanner:
    """
    LLM-based task planner that decomposes a coding task into subtasks.

    Paper reference: §3.1 — "Planning (§3.1) organizes long-horizon task execution by
    externalizing goals into decompositions." The planner creates a structured plan
    that the PEV loop (§3.4) will execute and verify.
    """

    def __init__(self, llm: BaseLLMClient, max_subtasks: int = 5):
        self.llm = llm
        self.max_subtasks = max_subtasks

    def plan(self, task_description: str, context: str = "") -> Plan:
        """Decompose a task into a sequence of subtasks."""
        prompt = f"Task: {task_description}"
        if context:
            prompt += f"\n\nContext:\n{context}"
        prompt += f"\n\nDecompose into at most {self.max_subtasks} subtasks."

        response = self.llm.chat(prompt, system=PLANNER_SYSTEM)

        subtasks = self._parse_plan(response)
        if not subtasks:
            subtasks = self._fallback_plan(task_description)

        return Plan(
            task_description=task_description,
            subtasks=subtasks,
            strategy="sequential",
        )

    def _parse_plan(self, response: str) -> list[SubTask]:
        """Parse LLM plan response into SubTask objects."""
        import re
        json_match = re.search(r'\[.*\]', response, re.DOTALL)
        if json_match:
            try:
                raw = json.loads(json_match.group())
                subtasks = []
                for item in raw[:self.max_subtasks]:
                    subtasks.append(SubTask(
                        id=item.get("id", len(subtasks) + 1),
                        description=item.get("description", ""),
                        type=item.get("type", "code_generation"),
                        depends_on=item.get("depends_on", []),
                    ))
                return subtasks
            except (json.JSONDecodeError, KeyError, TypeError):
                logger.warning("Failed to parse plan JSON, using fallback")
        return []

    @staticmethod
    def _fallback_plan(task: str) -> list[SubTask]:
        """Default 4-step plan when LLM parsing fails."""
        return [
            SubTask(1, "Analyze task requirements", "analysis", []),
            SubTask(2, f"Implement solution: {task[:50]}", "code_generation", [1]),
            SubTask(3, "Write unit tests", "verification", [2]),
            SubTask(4, "Run tests and fix failures", "code_generation", [3]),
        ]


class HierarchicalPlanner:
    """
    Hierarchical planner that creates multi-level task decompositions.

    Paper reference: §3.1 — "structural constraints, search trajectories,
    or workflow-level orchestration." Hierarchical planning improves on flat
    decompositions for complex long-horizon tasks.
    """

    def __init__(self, llm: BaseLLMClient, max_subtasks: int = 8):
        self.llm = llm
        self.flat_planner = TaskPlanner(llm, max_subtasks=max_subtasks)

    def plan(self, task_description: str, context: str = "") -> Plan:
        """Create a hierarchical plan with dependency tracking."""
        base_plan = self.flat_planner.plan(task_description, context)

        analysis_tasks = [t for t in base_plan.subtasks if t.type == "analysis"]
        impl_tasks = [t for t in base_plan.subtasks if t.type == "code_generation"]
        verify_tasks = [t for t in base_plan.subtasks if t.type == "verification"]

        ordered: list[SubTask] = []
        counter = 1
        analysis_ids = []
        for t in analysis_tasks:
            t.id = counter
            t.depends_on = []
            ordered.append(t)
            analysis_ids.append(counter)
            counter += 1

        impl_ids = []
        for t in impl_tasks:
            t.id = counter
            t.depends_on = analysis_ids
            ordered.append(t)
            impl_ids.append(counter)
            counter += 1

        for t in verify_tasks:
            t.id = counter
            t.depends_on = impl_ids
            ordered.append(t)
            counter += 1

        if not ordered:
            ordered = self.flat_planner._fallback_plan(task_description)

        return Plan(
            task_description=task_description,
            subtasks=ordered,
            strategy="hierarchical",
        )
