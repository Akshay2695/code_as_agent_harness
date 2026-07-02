# Production Deployment Guide

This document describes all production-grade changes implemented in the
`production/harness-upgrades` branch, mapped directly to paper recommendations.

---

## Production Changes Summary

| Paper Section | Recommendation | Implementation |
|---|---|---|
| §3.4.3 | Docker sandbox isolation | `src/harness/docker_executor.py` |
| §3.4.3 / §5.2.5 | Multi-tier permission model | `src/harness/permissions.py` |
| §3.5.1 | Deep telemetry / structured traces | `src/harness/telemetry.py` |
| §5.2.2 | Verification evidence bundle | `src/harness/evidence_bundle.py` |
| §5.2.4 | Transactional shared program state | `src/multi_agent/transactional_state.py` |
| §5.2.5 | HITL governance gate + audit log | `src/harness/permissions.py` (`HITLGate`) |

---

## 1. Docker Sandbox Isolation (§3.4.3)

> *"The sandboxed environment provides an isolated filesystem, dependency state, shell,
> language runtime, and resource boundary in which agent-generated actions can be run
> without directly compromising the host system."*

### Requirements
```bash
pip install docker
# Docker daemon must be running
docker pull python:3.11-slim
```

### Configuration (`configs/production.yaml`)
```yaml
harness:
  sandbox:
    backend: docker
    image: python:3.11-slim
    memory_limit: 256m
    cpu_limit: "1"
    network_disabled: true
```

### Usage
```python
from src.harness.docker_executor import DockerSandboxExecutor

executor = DockerSandboxExecutor(
    timeout=10.0,
    image="python:3.11-slim",
    memory_limit="256m",
    network_disabled=True,
    telemetry_dir="logs/sandbox_telemetry",
)
result = executor.execute("print('hello from Docker')")
print(executor.get_telemetry_summary())
```

**Graceful fallback:** If Docker daemon is unavailable, automatically falls back to
subprocess executor with a warning — no code changes needed.

---

## 2. Multi-Tier Permission Model + HITL Gate (§3.4.3, §5.2.5)

> *"A multi-tier model separates low-risk observation from high-risk action."*
> *"Actions in the final tier should be guarded by mandatory HITL gates."*

### Three Tiers

| Tier | Allowed Actions | HITL Required |
|---|---|---|
| `READ_ONLY` | file reads, logs, static analysis | No |
| `SANDBOX_EDIT` | code edits, test execution, sandboxed deps | No |
| `FULL_ACCESS` | network, credentials, deploy, git push, db writes | **Yes** |

### Usage
```python
from src.harness.permissions import HITLGate, PermissionGuard, PermissionTier

# Production: interactive CLI prompt for full-access actions
gate = HITLGate(mode="interactive", audit_log_path="logs/audit.jsonl")
guard = PermissionGuard(gate, agent_id="coder-1")

# This will auto-approve (sandbox_edit tier)
approved = guard.check("test_runner", "Run unit tests", is_reversible=True)

# This will prompt for human approval (full_access tier)
approved = guard.check(
    "git_push",
    "Push changes to main branch",
    write_set=["main"],
    risk_reason="Irreversible push to production branch",
    is_reversible=False,
)

# CI mode: auto-approve everything
gate_ci = HITLGate(mode="auto_approve_all")
```

### Audit Log
Every decision is written to `logs/audit.jsonl`:
```json
{"action_id": "a3b1c2d4", "action_type": "git_push", "tier_required": "full_access",
 "agent_id": "coder-1", "decision": "approved", "decided_by": "human",
 "reason": "Interactive HITL approval", "risk_surfaced": "Irreversible push",
 "rollback_available": false, "timestamp": "2026-07-01T12:00:00Z"}
```

---

## 3. Deep Telemetry (§3.5.1)

> *"Deep telemetry records: prompts and retrieved context, token usage and cost,
> model/tool latency, tool arguments, permission requests, edited files, sandbox
> snapshots, command outputs, test results, stack traces, lint warnings."*

### Usage
```python
from src.harness.telemetry import TelemetryCollector, Span, SpanType, estimate_cost

collector = TelemetryCollector(output_dir="logs/telemetry")

trace = collector.new_trace("HE-001", "Sum of even numbers", harness_mode="single_agent", llm_model="gpt-4o")

# Record an LLM span
span = Span(span_type=SpanType.LLM_CALL, name="generate_code", model="gpt-4o")
span.prompt_tokens = 512
span.completion_tokens = 128
span.estimated_cost_usd = estimate_cost("gpt-4o", 512, 128)
span.finish(success=True)
trace.add_span(span)

trace.finish(success=True, final_code="def solution(nums): return sum(x for x in nums if x%2==0)")
collector.record(trace)

print(collector.aggregate_report())
print(trace.failure_analysis())
```

Each trace is saved as `logs/telemetry/trace_<id>.json` with full span tree.

---

## 4. Verification Evidence Bundle (§5.2.2)

> *"Every accepted action should carry an evidence bundle containing the checks run,
> the assumptions preserved, the untested regions, and the remaining risks."*

### Layers Composed
1. **Syntax** — `ast.parse()`, confidence 1.0
2. **Static analysis** — undefined names, unused imports, confidence 0.7
3. **Type check** — mypy (optional), confidence 0.8
4. **Unit tests** — pytest via SandboxedExecutor, confidence up to 0.9
5. **Coverage** — coverage.py (optional), confidence 0.5
6. **Security scan** — bandit (optional), confidence 0.75

### Usage
```python
from src.harness.evidence_bundle import VerificationStack

stack = VerificationStack()
bundle = stack.verify(
    code="def solution(nums): return sum(x for x in nums if x % 2 == 0)",
    test_code="def test_evens():\n    assert solution([1,2,3,4]) == 6\n",
    task_description="Sum of even numbers",
)

print(bundle.overall_passed)       # True / False
print(bundle.overall_confidence)   # 0.0 – 1.0
print(bundle.layers_passed)        # ['syntax', 'static_analysis', 'unit_tests', ...]
print(bundle.remaining_risks)      # ['2 untested code region(s)', ...]
print(bundle.to_dict())            # Full structured output
```

### Optional tool installation
```bash
pip install mypy bandit coverage pytest
```

---

## 5. Transactional Shared State (§5.2.4)

> *"Each action should declare its read set, write set, assumptions, version
> dependencies, verifier obligations, and conflict policy."*

### Usage
```python
from src.multi_agent.transactional_state import (
    TransactionalHarnessState, WriteIntent, ConflictPolicy
)

state = TransactionalHarnessState(default_conflict_policy=ConflictPolicy.LAST_WRITE_WINS)

# Agent A writes
state.write("solution-1", "def solution(nums): return sum(nums)", author="coder-1")

# Agent B declares intent before writing (version-aware)
intent = WriteIntent(
    agent_id="coder-2",
    artifact_id="solution-1",
    new_content="def solution(nums): return sum(x for x in nums if x % 2 == 0)",
    read_version=1,
    assumptions=["input is a list of ints"],
    conflict_policy=ConflictPolicy.LAST_WRITE_WINS,
)
intent_id = state.declare_intent(intent)
artifact = state.commit_intent(intent_id)

print(f"Version: {artifact.version}")         # 2
print(f"Conflicts: {state.get_conflicts()}")  # [] if no conflict
print(state.summary())
```

---

## Quick Start (Production)

```bash
# 1. Set environment variables
cp .env.example .env
# Edit .env with real credentials

# 2. Start Docker daemon (for sandbox isolation)
docker pull python:3.11-slim

# 3. Install optional production deps
pip install docker mypy bandit coverage

# 4. Run with production config
export $(cat .env | grep -v '#' | xargs)
python -m src.evaluate --config configs/production.yaml --n-tasks 10
```

---

## Architecture Diagram

```
User Request
     │
     ▼
PermissionGuard (§3.4.3, §5.2.5)
  ├── READ_ONLY  → auto-approve
  ├── SANDBOX_EDIT → auto-approve
  └── FULL_ACCESS → HITLGate → human approval → AuditLog
     │
     ▼
PEV Loop (§3.4)
  ├── Plan  → HierarchicalPlanner
  ├── Execute → DockerSandboxExecutor (§3.4.3)
  │              └── TelemetryCollector (§3.5.1)
  └── Verify → VerificationStack → EvidenceBundle (§5.2.2)
                 ├── syntax
                 ├── static_analysis
                 ├── type_check
                 ├── unit_tests
                 ├── coverage
                 └── security_scan
     │
     ▼
Multi-Agent (§4, §5.2.4)
  └── TransactionalHarnessState
        ├── WriteIntent (read/write set declaration)
        ├── Conflict detection (version + assumption)
        └── Rollback / merge / reject resolution
```
