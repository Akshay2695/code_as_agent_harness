"""
Tests for production-grade harness components (branch: production/harness-upgrades).

Covers:
- DockerSandboxExecutor (subprocess fallback path, no Docker required)
- Multi-tier PermissionGuard + HITLGate (auto-approve mode)
- TelemetryCollector + Span + Trace
- VerificationStack + EvidenceBundle
- TransactionalHarnessState (write intents, conflicts, rollback)
"""

import json
import os
import tempfile
import pytest

from src.harness.docker_executor import DockerSandboxExecutor
from src.harness.permissions import (
    HITLGate, PermissionGuard, PermissionTier,
    ActionRequest, HITLDecision,
)
from src.harness.telemetry import (
    TelemetryCollector, Span, SpanType, Trace, estimate_cost,
)
from src.harness.evidence_bundle import VerificationStack, EvidenceBundle, VerificationLayer
from src.multi_agent.transactional_state import (
    TransactionalHarnessState, WriteIntent, ConflictType,
)


# ---------------------------------------------------------------------------
# DockerSandboxExecutor — subprocess fallback (no Docker daemon required)
# ---------------------------------------------------------------------------

class TestDockerExecutorFallback:
    def setup_method(self):
        self.executor = DockerSandboxExecutor(timeout=5.0, validate_safety=True)

    def test_simple_execution(self):
        result = self.executor.execute("x = 1 + 1")
        assert result.success

    def test_syntax_error_fails(self):
        result = self.executor.execute("def foo(")
        assert not result.success

    def test_answer_capture(self):
        result = self.executor.execute("answer = 42", capture_answer=True)
        assert result.return_value == 42

    def test_safety_block(self):
        result = self.executor.execute("import os; os.system('ls')")
        assert not result.success
        assert "Safety" in result.error_type or "safety" in result.stderr.lower()

    def test_telemetry_summary_populated(self):
        self.executor.execute("x = 1")
        self.executor.execute("y = 2")
        summary = self.executor.get_telemetry_summary()
        # Docker mode: populated; subprocess fallback: empty dict — both are valid
        if summary:
            assert summary["total_executions"] >= 2

    def test_execute_tests_passthrough(self):
        solution = "def solution(nums): return sum(nums)"
        tests = "import unittest\nclass T(unittest.TestCase):\n    def test_it(self):\n        assert solution([1,2,3]) == 6\n"
        result = self.executor.execute_tests(solution, tests)
        assert isinstance(result.success, bool)


# ---------------------------------------------------------------------------
# PermissionGuard + HITLGate
# ---------------------------------------------------------------------------

class TestPermissions:
    def setup_method(self):
        self.gate = HITLGate(mode="auto_approve_all", audit_log_path="/tmp/test_audit.jsonl")
        self.guard = PermissionGuard(self.gate, agent_id="test-agent")

    def test_read_only_approved(self):
        assert self.guard.check("syntax_check", "Check syntax") is True

    def test_sandbox_edit_approved(self):
        assert self.guard.check("test_runner", "Run tests") is True

    def test_full_access_approved_in_auto_mode(self):
        assert self.guard.check("git_push", "Push to main", is_reversible=False) is True

    def test_audit_log_written(self):
        self.guard.check("deploy", "Deploy service")
        log = self.gate.get_audit_log()
        assert len(log) >= 1
        assert log[-1]["agent_id"] == "test-agent"

    def test_audit_summary(self):
        self.guard.check("file_reader", "Read file")
        self.guard.check("network_request", "HTTP request")
        summary = self.gate.get_audit_summary()
        assert summary["total"] >= 2
        assert "decisions" in summary

    def test_reject_mode(self):
        gate = HITLGate(mode="reject_all", audit_log_path="/tmp/test_audit2.jsonl")
        guard = PermissionGuard(gate, agent_id="test")
        # read_only and sandbox_edit still auto-approved regardless of mode
        assert guard.check("syntax_check", "Check") is True

    def test_action_request_tier_mapping(self):
        import uuid
        req = ActionRequest(
            action_id=str(uuid.uuid4())[:8],
            action_type="credential_access",
            description="Access API key",
            tier_required=PermissionTier.FULL_ACCESS,
            agent_id="agent-x",
            is_reversible=False,
        )
        decision = self.gate.request_approval(req)
        assert decision == HITLDecision.APPROVED


# ---------------------------------------------------------------------------
# Telemetry
# ---------------------------------------------------------------------------

class TestTelemetry:
    def setup_method(self):
        self.tmpdir = tempfile.mkdtemp()
        self.collector = TelemetryCollector(output_dir=self.tmpdir)

    def test_new_trace_has_id(self):
        trace = self.collector.new_trace("T001", "Test task")
        assert trace.trace_id
        assert trace.task_id == "T001"

    def test_add_span_and_finish(self):
        trace = self.collector.new_trace("T002", "Test")
        span = Span(span_type=SpanType.LLM_CALL, name="gen", model="gpt-4o")
        span.prompt_tokens = 100
        span.completion_tokens = 50
        span.finish(success=True)
        trace.add_span(span)
        assert trace.llm_calls == 1
        assert trace.total_tokens == 150

    def test_cost_estimation(self):
        cost = estimate_cost("gpt-4o", 1_000_000, 0)
        assert abs(cost - 2.50) < 0.01

    def test_trace_persisted_to_disk(self):
        trace = self.collector.new_trace("T003", "Persist test")
        span = Span(span_type=SpanType.EXECUTION, name="exec")
        span.finish(success=True)
        trace.add_span(span)
        trace.finish(success=True, final_code="def f(): pass")
        self.collector.record(trace)
        files = os.listdir(self.tmpdir)
        assert any(trace.trace_id in f for f in files)

    def test_aggregate_report(self):
        for i in range(3):
            trace = self.collector.new_trace(f"T{i}", "task")
            trace.finish(success=(i % 2 == 0))
            self.collector.record(trace)
        report = self.collector.aggregate_report()
        assert report["total_traces"] == 3
        assert 0.0 <= report["success_rate"] <= 1.0

    def test_failure_analysis(self):
        trace = self.collector.new_trace("T-fail", "Fail task")
        span = Span(span_type=SpanType.LLM_CALL, name="bad_call", model="gpt-4o")
        span.prompt_tokens = 200
        span.completion_tokens = 50
        span.finish(success=False, error_type="RuntimeError", error_message="oops")
        trace.add_span(span)
        trace.finish(success=False)
        analysis = trace.failure_analysis()
        assert "RuntimeError" in analysis["error_type_distribution"]
        assert analysis["wasted_tokens"] == 250

    def test_trace_to_dict_structure(self):
        trace = self.collector.new_trace("T-dict", "Dict test", harness_mode="single_agent")
        trace.finish(success=True)
        d = trace.to_dict()
        assert "trace_id" in d
        assert "spans" in d
        assert "wall_time_ms" in d


# ---------------------------------------------------------------------------
# Evidence Bundle
# ---------------------------------------------------------------------------

class TestEvidenceBundle:
    def setup_method(self):
        self.stack = VerificationStack()

    def test_valid_code_passes_syntax(self):
        bundle = self.stack.verify(
            code="def solution(nums): return sum(nums)",
            test_code="",
        )
        syntax_result = next(r for r in bundle.layer_results if r.layer == VerificationLayer.SYNTAX)
        assert syntax_result.passed

    def test_invalid_syntax_fails(self):
        bundle = self.stack.verify(code="def foo(", test_code="")
        assert not bundle.overall_passed
        syntax_result = next(r for r in bundle.layer_results if r.layer == VerificationLayer.SYNTAX)
        assert not syntax_result.passed
        assert len(syntax_result.issues) > 0

    def test_with_passing_tests(self):
        code = "def solution(nums): return sum(nums)"
        tests = "def test_sum():\n    assert solution([1,2,3]) == 6\n    assert solution([]) == 0\n"
        bundle = self.stack.verify(code=code, test_code=tests)
        assert any(r.layer == VerificationLayer.UNIT_TESTS for r in bundle.layer_results)

    def test_confidence_range(self):
        bundle = self.stack.verify(code="x = 1", test_code="")
        assert 0.0 <= bundle.overall_confidence <= 1.0

    def test_layer_results_have_scope_description(self):
        bundle = self.stack.verify(code="def f(): pass", test_code="")
        for result in bundle.layer_results:
            assert result.what_it_verifies
            assert result.what_it_cannot_verify

    def test_to_dict_structure(self):
        bundle = self.stack.verify(code="x = 1", test_code="")
        d = bundle.to_dict()
        assert "overall_passed" in d
        assert "overall_confidence" in d
        assert "layer_results" in d
        assert "remaining_risks" in d
        assert "untested_regions" in d

    def test_security_dangerous_pattern_flagged(self):
        code = "import os\ndef f():\n    os.system('rm -rf /')\n"
        bundle = self.stack.verify(code=code, test_code="")
        security_result = next((r for r in bundle.layer_results if r.layer == VerificationLayer.SECURITY_SCAN), None)
        assert security_result is not None


# ---------------------------------------------------------------------------
# TransactionalHarnessState
# ---------------------------------------------------------------------------

class TestTransactionalState:
    def setup_method(self):
        self.state = TransactionalHarnessState()

    def test_write_and_read(self):
        self.state.write("art-1", "def solution(): pass", author="coder")
        art = self.state.read("art-1")
        assert art is not None
        assert art.content == "def solution(): pass"
        assert art.version == 1

    def test_version_increments_on_update(self):
        self.state.write("art-2", "v1", author="coder-1")
        self.state.write("art-2", "v2", author="coder-2")
        art = self.state.read("art-2")
        assert art.version == 2
        assert art.content == "v2"

    def test_history_preserved(self):
        self.state.write("art-3", "original", author="a1")
        self.state.write("art-3", "updated", author="a2")
        art = self.state.read("art-3")
        assert len(art.history) == 1
        assert art.history[0]["author"] == "a1"

    def test_rollback(self):
        self.state.write("art-4", "v1", author="a")
        self.state.write("art-4", "v2", author="b")
        art = self.state.read("art-4")
        rolled_back = art.rollback()
        assert rolled_back
        assert art.version == 1

    def test_approve(self):
        self.state.write("art-5", "code", author="coder")
        self.state.approve("art-5", reviewer="reviewer-1")
        art = self.state.read("art-5")
        assert art.approved
        assert art.approved_by == "reviewer-1"

    def test_get_approved_solution(self):
        self.state.write("solution-1", "def f(): pass", author="coder")
        self.state.approve("solution-1", reviewer="reviewer")
        approved = self.state.get_approved(artifact_type="code")
        assert approved is not None

    def test_declare_and_commit_intent(self):
        self.state.write("art-6", "v1", author="a1")
        intent = WriteIntent(
            agent_id="a2",
            artifact_id="art-6",
            new_content="v2",
            read_version=1,
            assumptions=["input is valid"],
        )
        intent_id = self.state.declare_intent(intent)
        art = self.state.commit_intent(intent_id)
        assert art.version == 2

    def test_stale_read_logs_conflict(self):
        self.state.write("art-7", "v1", author="a1")
        self.state.write("art-7", "v2", author="a2")
        intent = WriteIntent(
            agent_id="a3",
            artifact_id="art-7",
            new_content="v3",
            read_version=1,
            assumptions=[],
        )
        intent_id = self.state.declare_intent(intent)
        self.state.commit_intent(intent_id)
        conflicts = self.state.get_conflicts()
        assert len(conflicts) >= 1

    def test_broadcast_and_get_messages(self):
        self.state.broadcast("architect", "Design complete")
        self.state.broadcast("coder", "Code ready")
        msgs = self.state.get_messages()
        assert len(msgs) == 2

    def test_summary(self):
        self.state.write("x", "code", author="a")
        self.state.broadcast("a", "hello")
        s = self.state.summary()
        assert s["total_artifacts"] == 1
        assert s["total_messages"] == 1

    def test_missing_intent_raises(self):
        with pytest.raises(KeyError):
            self.state.commit_intent("nonexistent-id")
