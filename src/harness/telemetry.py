"""
Deep telemetry and structured tracing for the agent harness.

Paper reference: §3.5.1 — "Deep Telemetry as the Optimization Substrate"
  "A shallow log may record only the final answer or pass/fail result. Deep telemetry
   records the decision process in greater detail: prompts and retrieved context, token
   usage and cost, model/tool latency, tool arguments, permission requests, edited files,
   sandbox snapshots, command outputs, test results, stack traces, lint warnings, branch
   decisions, rejected alternatives, human interventions, and final task outcome."

  "Token-cost traces reveal when retrieval or reflection stages consume budget without
   improving verification outcomes. Decision-tree traces show where the agent repeatedly
   chooses unproductive tools. Failure traces cluster recurring patterns such as missing
   dependencies, weak tests, hallucinated APIs, flaky sandboxes."

  "These signals are linked to concrete artifacts, they can be replayed and compared
   across harness versions." (replay-based evaluation)
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

logger = logging.getLogger("code_harness.telemetry")


class SpanType(str, Enum):
    LLM_CALL = "llm_call"
    TOOL_CALL = "tool_call"
    EXECUTION = "execution"
    VERIFICATION = "verification"
    PLANNING = "planning"
    MEMORY_RETRIEVE = "memory_retrieve"
    MEMORY_STORE = "memory_store"
    HITL_GATE = "hitl_gate"
    PEV_ITERATION = "pev_iteration"
    AGENT_TURN = "agent_turn"


@dataclass
class Span:
    """
    A single telemetry span — the atomic unit of a deep trace.

    Paper reference: §3.5.1 — maps to the "structured traces that connect model
    decisions, harness actions, environment states, and outcomes."
    """
    span_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    trace_id: str = ""
    parent_span_id: str = ""
    span_type: SpanType = SpanType.LLM_CALL
    name: str = ""
    start_time: float = field(default_factory=time.perf_counter)
    end_time: float = 0.0
    success: bool = True

    # LLM fields
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""
    prompt_preview: str = ""

    # Tool / execution fields
    tool_name: str = ""
    tool_args: dict[str, Any] = field(default_factory=dict)
    exit_code: int = 0

    # Verification fields
    tests_passed: int = 0
    tests_total: int = 0
    pass_rate: float = 0.0
    static_issues: int = 0

    # Cost fields
    estimated_cost_usd: float = 0.0

    # Error fields
    error_type: str = ""
    error_message: str = ""

    # Arbitrary metadata
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        if self.end_time > 0:
            return (self.end_time - self.start_time) * 1000
        return 0.0

    def finish(self, success: bool = True, **kwargs: Any) -> "Span":
        self.end_time = time.perf_counter()
        self.success = success
        for k, v in kwargs.items():
            if hasattr(self, k):
                setattr(self, k, v)
        return self

    def to_dict(self) -> dict[str, Any]:
        d = {
            "span_id": self.span_id,
            "trace_id": self.trace_id,
            "parent_span_id": self.parent_span_id,
            "span_type": self.span_type.value,
            "name": self.name,
            "duration_ms": round(self.duration_ms, 2),
            "success": self.success,
        }
        if self.prompt_tokens or self.completion_tokens:
            d["tokens"] = {"prompt": self.prompt_tokens, "completion": self.completion_tokens}
            d["model"] = self.model
        if self.tool_name:
            d["tool"] = {"name": self.tool_name, "args": self.tool_args}
        if self.tests_total:
            d["verification"] = {"passed": self.tests_passed, "total": self.tests_total, "pass_rate": self.pass_rate}
        if self.error_type:
            d["error"] = {"type": self.error_type, "message": self.error_message[:200]}
        if self.estimated_cost_usd:
            d["cost_usd"] = self.estimated_cost_usd
        if self.metadata:
            d["metadata"] = self.metadata
        return d


@dataclass
class Trace:
    """
    A full trajectory trace for one task — contains all spans.

    Paper reference: §3.5.1 — "Because these signals are linked to concrete artifacts,
    they can be replayed and compared across harness versions."
    """
    trace_id: str = field(default_factory=lambda: str(uuid.uuid4())[:12])
    task_id: str = ""
    task_description: str = ""
    harness_mode: str = ""
    llm_provider: str = ""
    llm_model: str = ""
    start_time: float = field(default_factory=time.perf_counter)
    end_time: float = 0.0
    success: bool = False
    spans: list[Span] = field(default_factory=list)
    final_code: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def wall_time_ms(self) -> float:
        if self.end_time > 0:
            return (self.end_time - self.start_time) * 1000
        return 0.0

    @property
    def total_tokens(self) -> int:
        return sum(s.prompt_tokens + s.completion_tokens for s in self.spans)

    @property
    def total_cost_usd(self) -> float:
        return sum(s.estimated_cost_usd for s in self.spans)

    @property
    def llm_calls(self) -> int:
        return sum(1 for s in self.spans if s.span_type == SpanType.LLM_CALL)

    @property
    def tool_calls(self) -> int:
        return sum(1 for s in self.spans if s.span_type == SpanType.TOOL_CALL)

    @property
    def pev_iterations(self) -> int:
        return sum(1 for s in self.spans if s.span_type == SpanType.PEV_ITERATION)

    def add_span(self, span: Span) -> None:
        span.trace_id = self.trace_id
        self.spans.append(span)

    def finish(self, success: bool, final_code: str = "") -> "Trace":
        self.end_time = time.perf_counter()
        self.success = success
        self.final_code = final_code
        return self

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "task_id": self.task_id,
            "task_description": self.task_description[:120],
            "harness_mode": self.harness_mode,
            "llm_provider": self.llm_provider,
            "llm_model": self.llm_model,
            "success": self.success,
            "wall_time_ms": round(self.wall_time_ms, 1),
            "total_tokens": self.total_tokens,
            "total_cost_usd": round(self.total_cost_usd, 6),
            "llm_calls": self.llm_calls,
            "tool_calls": self.tool_calls,
            "pev_iterations": self.pev_iterations,
            "span_count": len(self.spans),
            "spans": [s.to_dict() for s in self.spans],
            "metadata": self.metadata,
        }

    def failure_analysis(self) -> dict[str, Any]:
        """
        Cluster failure patterns from spans.
        Paper reference: §3.5.1 — "Failure traces cluster recurring patterns such as
        missing dependencies, weak tests, hallucinated APIs, flaky sandboxes."
        """
        error_spans = [s for s in self.spans if not s.success and s.error_type]
        error_types: dict[str, int] = {}
        for s in error_spans:
            error_types[s.error_type] = error_types.get(s.error_type, 0) + 1
        wasted_llm = [s for s in self.spans if s.span_type == SpanType.LLM_CALL and not s.success]
        return {
            "error_type_distribution": error_types,
            "wasted_llm_calls": len(wasted_llm),
            "wasted_tokens": sum(s.prompt_tokens + s.completion_tokens for s in wasted_llm),
            "total_failed_spans": len(error_spans),
        }


# Token cost estimates (per 1M tokens, USD) — update as models change
TOKEN_COSTS: dict[str, dict[str, float]] = {
    "gpt-4o": {"prompt": 2.50, "completion": 10.00},
    "gpt-4o-mini": {"prompt": 0.15, "completion": 0.60},
    "gpt-4": {"prompt": 30.00, "completion": 60.00},
    "claude-3-5-haiku-20241022": {"prompt": 0.80, "completion": 4.00},
    "claude-3-5-sonnet-20241022": {"prompt": 3.00, "completion": 15.00},
    "mock-gpt": {"prompt": 0.0, "completion": 0.0},
}


def estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    costs = TOKEN_COSTS.get(model, {"prompt": 2.50, "completion": 10.00})
    return (prompt_tokens * costs["prompt"] + completion_tokens * costs["completion"]) / 1_000_000


class TelemetryCollector:
    """
    Central telemetry collector — stores all traces, persists to JSONL.

    Paper reference: §3.5.1 — "In production systems, this role is increasingly served
    by observability and reliability stacks that record traces, metrics, prompts,
    model traffic, eval results, and cost signals."
    """

    def __init__(self, output_dir: str = "logs/telemetry"):
        self.output_dir = output_dir
        self._traces: list[Trace] = []
        self._lock = threading.Lock()
        os.makedirs(output_dir, exist_ok=True)

    def new_trace(self, task_id: str, task_description: str, harness_mode: str = "", llm_model: str = "", llm_provider: str = "") -> Trace:
        trace = Trace(
            task_id=task_id,
            task_description=task_description,
            harness_mode=harness_mode,
            llm_model=llm_model,
            llm_provider=llm_provider,
        )
        return trace

    def record(self, trace: Trace) -> None:
        """Persist a completed trace."""
        with self._lock:
            self._traces.append(trace)
        path = Path(self.output_dir) / f"trace_{trace.trace_id}.json"
        try:
            with open(path, "w") as f:
                json.dump(trace.to_dict(), f, indent=2)
        except Exception as e:
            logger.warning(f"Failed to persist trace {trace.trace_id}: {e}")

    def aggregate_report(self) -> dict[str, Any]:
        """
        Aggregate all traces into a report.
        Paper reference: §3.5.1 — "Token-cost traces reveal when retrieval or reflection
        stages consume budget without improving verification outcomes."
        """
        with self._lock:
            traces = list(self._traces)
        if not traces:
            return {}
        n = len(traces)
        successes = sum(1 for t in traces if t.success)
        return {
            "total_traces": n,
            "success_rate": successes / n,
            "avg_wall_time_ms": sum(t.wall_time_ms for t in traces) / n,
            "avg_total_tokens": sum(t.total_tokens for t in traces) / n,
            "total_cost_usd": sum(t.total_cost_usd for t in traces),
            "avg_llm_calls": sum(t.llm_calls for t in traces) / n,
            "avg_tool_calls": sum(t.tool_calls for t in traces) / n,
            "avg_pev_iterations": sum(t.pev_iterations for t in traces) / n,
        }
