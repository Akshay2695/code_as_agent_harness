"""
Unit tests for the multi-agent orchestration layer.

Tests:
- SharedHarnessState stores and retrieves artifacts
- All role agents run without crashing (mock LLM)
- Orchestrator produces a valid OrchestrationResult
- Shared state conflict resolution (version ordering)
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.harness.base import Task
from src.llm.client import MockLLMClient
from src.multi_agent.agents import ArchitectAgent, CoderAgent, ReviewerAgent, TesterAgent
from src.multi_agent.orchestrator import MultiAgentOrchestrator, OrchestrationConfig
from src.multi_agent.shared_state import ArtifactStatus, CodeArtifact, SharedHarnessState


def make_task() -> Task:
    return Task(
        task_id="ma-test-001",
        description="Write a function solution(nums) that returns the sum of a list.",
        function_signature="def solution(nums: list[int]) -> int:",
        test_cases=[
            {"input": "[1, 2, 3]", "expected_output": 6},
            {"input": "[]", "expected_output": 0},
        ],
    )


class TestSharedHarnessState:
    def setup_method(self):
        self.state = SharedHarnessState()

    def test_put_and_get_artifact(self):
        artifact = CodeArtifact(
            artifact_id="art-1",
            content="def solution(): pass",
            artifact_type="solution",
            author="coder-1",
        )
        self.state.put_artifact(artifact)
        result = self.state.get_artifact("art-1")
        assert result is not None
        assert result.content == "def solution(): pass"

    def test_get_nonexistent_returns_none(self):
        result = self.state.get_artifact("does-not-exist")
        assert result is None

    def test_list_artifacts_by_type(self):
        self.state.put_artifact(CodeArtifact("s1", "code", "solution", "coder"))
        self.state.put_artifact(CodeArtifact("t1", "tests", "tests", "tester"))
        solutions = self.state.list_artifacts(artifact_type="solution")
        assert len(solutions) == 1
        assert solutions[0].artifact_id == "s1"

    def test_broadcast_message(self):
        self.state.broadcast("agent-1", "Hello agents")
        messages = self.state.get_messages()
        assert len(messages) == 1
        assert messages[0]["sender"] == "agent-1"

    def test_get_messages_since(self):
        self.state.broadcast("a1", "msg 1")
        self.state.broadcast("a2", "msg 2")
        self.state.broadcast("a3", "msg 3")
        msgs = self.state.get_messages(since=1)
        assert len(msgs) == 2

    def test_version_conflict_keeps_latest(self):
        art = CodeArtifact("art-1", "v1", "solution", "coder", version=1)
        self.state.put_artifact(art)
        art_old = CodeArtifact("art-1", "old", "solution", "coder", version=0)
        self.state.put_artifact(art_old)
        result = self.state.get_artifact("art-1")
        assert result.content == "v1"

    def test_approve_artifact(self):
        art = CodeArtifact("art-1", "code", "solution", "coder")
        art.approve("reviewer-1")
        assert art.status == ArtifactStatus.APPROVED

    def test_reject_artifact(self):
        art = CodeArtifact("art-1", "code", "solution", "coder")
        art.reject("reviewer-1", "missing edge cases")
        assert art.status == ArtifactStatus.REJECTED
        assert "missing edge cases" in art.review_comments[-1]

    def test_summary(self):
        self.state.put_artifact(CodeArtifact("s1", "code", "solution", "coder"))
        summary = self.state.summary()
        assert summary["total_artifacts"] == 1
        assert "artifact_statuses" in summary

    def test_get_approved_solution_returns_none_when_none(self):
        result = self.state.get_approved_solution()
        assert result is None


class TestAgents:
    def setup_method(self):
        self.llm = MockLLMClient()
        self.state = SharedHarnessState()
        self.task = make_task()

    def test_architect_runs(self):
        agent = ArchitectAgent(self.llm, self.state)
        output = agent.act(self.task.description)
        assert output.success
        assert output.artifact_id == "design-1"
        assert self.state.get_artifact("design-1") is not None

    def test_coder_runs_after_architect(self):
        ArchitectAgent(self.llm, self.state).act(self.task.description)
        agent = CoderAgent(self.llm, self.state)
        output = agent.act(self.task.description)
        assert output.success
        assert self.state.get_artifact("solution-1") is not None

    def test_tester_runs_after_coder(self):
        ArchitectAgent(self.llm, self.state).act(self.task.description)
        CoderAgent(self.llm, self.state).act(self.task.description)
        agent = TesterAgent(self.llm, self.state)
        output = agent.act(self.task.description)
        assert output.artifact_id == "test-results-1"

    def test_reviewer_runs_after_tester(self):
        ArchitectAgent(self.llm, self.state).act(self.task.description)
        CoderAgent(self.llm, self.state).act(self.task.description)
        TesterAgent(self.llm, self.state).act(self.task.description)
        agent = ReviewerAgent(self.llm, self.state)
        output = agent.act(self.task.description)
        assert output.artifact_id == "review-1"

    def test_tester_without_solution_fails_gracefully(self):
        agent = TesterAgent(self.llm, self.state)
        output = agent.act(self.task.description)
        assert not output.success
        assert "No solution" in output.message


class TestOrchestrator:
    def setup_method(self):
        self.llm = MockLLMClient()
        self.config = OrchestrationConfig(max_rounds=2, confidence_threshold=0.5)
        self.orchestrator = MultiAgentOrchestrator(llm=self.llm, config=self.config)
        self.task = make_task()

    def test_orchestrator_runs_without_crash(self):
        result = self.orchestrator.run(self.task)
        assert result is not None

    def test_result_has_final_code(self):
        result = self.orchestrator.run(self.task)
        assert isinstance(result.final_code, str)

    def test_result_has_rounds(self):
        result = self.orchestrator.run(self.task)
        assert result.rounds >= 1

    def test_result_has_agent_outputs(self):
        result = self.orchestrator.run(self.task)
        assert len(result.agent_outputs) > 0

    def test_result_converts_to_trajectory(self):
        result = self.orchestrator.run(self.task)
        traj = result.to_trajectory()
        assert traj.task_id == self.task.task_id
        assert len(traj.steps) > 0

    def test_shared_state_summary_populated(self):
        result = self.orchestrator.run(self.task)
        assert "total_artifacts" in result.shared_state_summary
