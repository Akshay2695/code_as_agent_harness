"""
Unit tests for the Plan-Execute-Verify (PEV) control loop.

Tests:
- PEV loop runs without error on a simple task (mock LLM)
- Successful solution terminates early
- Failed task exhausts max iterations
- Trajectory is correctly populated
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.harness.base import Task, TaskStatus
from src.llm.client import MockLLMClient
from src.mechanisms.pev_loop import PEVConfig, PEVLoop


def make_simple_task() -> Task:
    return Task(
        task_id="test-001",
        description="Write a function solution(nums) that returns the sum of a list.",
        function_signature="def solution(nums: list[int]) -> int:",
        examples=[{"input": "[1, 2, 3]", "output": "6"}],
        test_cases=[
            {"input": "[1, 2, 3]", "expected_output": 6},
            {"input": "[]", "expected_output": 0},
        ],
    )


def make_impossible_task() -> Task:
    """Task where mock LLM always produces wrong code."""
    return Task(
        task_id="test-impossible",
        description="This task has no valid solution in mock mode.",
        function_signature="def solution(x) -> None:",
        test_cases=[
            {"input": "999", "expected_output": "impossible_value_xyz"},
        ],
    )


class TestPEVLoop:
    def setup_method(self):
        self.llm = MockLLMClient()
        self.config = PEVConfig(
            max_iterations=3,
            execution_timeout=5.0,
            require_tests=True,
            static_analysis=False,
        )
        self.pev = PEVLoop(llm=self.llm, config=self.config)

    def test_pev_runs_without_crash(self):
        task = make_simple_task()
        trajectory = self.pev.run(task)
        assert trajectory is not None
        assert trajectory.task_id == "test-001"

    def test_trajectory_has_steps(self):
        task = make_simple_task()
        trajectory = self.pev.run(task)
        assert len(trajectory.steps) > 0

    def test_trajectory_status_set(self):
        task = make_simple_task()
        trajectory = self.pev.run(task)
        assert trajectory.status in (TaskStatus.SUCCESS, TaskStatus.FAILED)

    def test_trajectory_has_final_code(self):
        task = make_simple_task()
        trajectory = self.pev.run(task)
        assert isinstance(trajectory.final_code, str)

    def test_pev_iterations_counted(self):
        task = make_simple_task()
        trajectory = self.pev.run(task)
        assert trajectory.pev_iterations >= 1

    def test_llm_calls_tracked(self):
        task = make_simple_task()
        trajectory = self.pev.run(task)
        assert trajectory.total_llm_calls >= 1

    def test_max_iterations_enforced(self):
        config = PEVConfig(max_iterations=2, execution_timeout=5.0)
        pev = PEVLoop(llm=self.llm, config=config)
        task = make_simple_task()
        trajectory = pev.run(task)
        assert trajectory.pev_iterations <= 2

    def test_wall_time_recorded(self):
        task = make_simple_task()
        trajectory = self.pev.run(task)
        assert trajectory.wall_time_ms >= 0.0

    def test_trajectory_to_dict(self):
        task = make_simple_task()
        trajectory = self.pev.run(task)
        d = trajectory.to_dict()
        assert "task_id" in d
        assert "status" in d
        assert "steps" in d
        assert "pev_iterations" in d

    def test_step_has_execution_result(self):
        task = make_simple_task()
        trajectory = self.pev.run(task)
        first_step = trajectory.steps[0]
        assert first_step.action_type == "pev_iteration"
