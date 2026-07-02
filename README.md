# Code as Agent Harness

A framework that wraps any LLM into a governed, self-correcting coding agent. The agent plans tasks, executes code in a sandbox, verifies results with tests, and retries automatically — with optional multi-agent collaboration between Architect, Coder, Tester, and Reviewer roles.

---

## What It Does

### Core Loop — Plan → Execute → Verify (PEV)

Every task runs through a structured loop instead of a single LLM call:

1. **Plan** — The LLM decomposes the task into subtasks with dependencies
2. **Execute** — Generated code runs in an isolated sandbox (subprocess or Docker)
3. **Verify** — Tests are run; if they fail, error feedback is injected back into the next iteration
4. **Repeat** — Up to N iterations until tests pass or the limit is hit

This means the agent can catch and fix its own mistakes without any human intervention.

### Multi-Agent Mode

When enabled, four specialised agents collaborate on the same task over a shared code artifact store:

| Agent | What it does |
|---|---|
| **Architect** | Designs the API contract, data structures, and edge cases before any code is written |
| **Coder** | Implements the solution based on the Architect's design |
| **Tester** | Generates a test suite and runs it against the Coder's solution |
| **Reviewer** | Independently audits the code and tests; approves or rejects the final artifact |

Agents communicate through a shared versioned state, not message passing — so every agent always works off the latest approved artifact.

### LLM Backends

Supports four providers with a unified interface:

| Provider | Config value | Requires |
|---|---|---|
| OpenAI | `openai` | `OPENAI_API_KEY` |
| Azure OpenAI | `azure` | `AZURE_OPENAI_*` env vars |
| Anthropic | `anthropic` | `ANTHROPIC_API_KEY` |
| Mock (no key) | `mock` | Nothing — for testing |

---

## Project Structure

```
code_as_agent_harness/
├── src/
│   ├── harness/
│   │   ├── executor.py          # Subprocess sandbox — runs code safely with timeout
│   │   ├── docker_executor.py   # Docker sandbox — isolated container execution (production)
│   │   ├── verifier.py          # Runs test suites, reports pass/fail per test
│   │   ├── evidence_bundle.py   # Multi-layer verification: syntax + lint + types + tests + security
│   │   ├── permissions.py       # 3-tier permission model + HITL gate + audit log
│   │   ├── telemetry.py         # Span-level traces: tokens, cost, latency, errors per step
│   │   ├── registry.py          # Tool and skill registry with permission checks
│   │   └── base.py              # Shared data types: Task, Trajectory, ExecutionResult
│   │
│   ├── mechanisms/
│   │   ├── pev_loop.py          # The main Plan-Execute-Verify control loop
│   │   ├── planner.py           # Breaks tasks into subtasks with dependency tracking
│   │   ├── memory.py            # Working memory (short-term) + episodic memory (long-term)
│   │   ├── tool_use.py          # Dispatches tool calls, logs usage, enforces permissions
│   │   └── optimizer.py         # Analyses past trajectories and recommends harness config changes
│   │
│   ├── interface/
│   │   ├── reasoning.py         # Three reasoning modes: PAL (direct code), PoT (step-by-step), CoC (hybrid)
│   │   ├── acting.py            # Translates LLM intent into executable code or tool calls
│   │   └── environment.py       # Tracks code state: current solution, test suite, execution traces
│   │
│   ├── multi_agent/
│   │   ├── agents.py            # Architect, Coder, Tester, Reviewer agent implementations
│   │   ├── orchestrator.py      # Runs agents in sequence, handles retries across rounds
│   │   ├── shared_state.py      # Thread-safe versioned artifact store (basic)
│   │   └── transactional_state.py  # Production artifact store with conflict detection and rollback
│   │
│   ├── llm/
│   │   ├── client.py            # OpenAI / Azure / Anthropic / Mock clients with retry logic
│   │   └── prompts.py           # System prompts for each agent role
│   │
│   ├── dataset.py               # Built-in HumanEval-mini (10 tasks, no download needed)
│   ├── model.py                 # BaselineAgent, SingleAgentHarness, MultiAgentHarness
│   ├── evaluate.py              # Benchmark runner with metrics table and JSON export
│   ├── train.py                 # Optional fine-tuning pipeline (SFT on harness trajectories)
│   └── utils.py                 # Logging setup, seed control, config loading, timers
│
├── configs/
│   ├── default.yaml             # Baseline config (mock LLM, single-agent, 5 tasks)
│   ├── single_agent.yaml        # Single-agent harness with full PEV loop
│   ├── multi_agent.yaml         # 4-agent collaborative mode
│   ├── azure.yaml               # Azure OpenAI config
│   └── production.yaml          # Production: Docker sandbox, HITL, telemetry, evidence bundle
│
├── notebooks/
│   ├── 01_paper_walkthrough.ipynb   # How each module maps to the agent loop concept
│   ├── 02_single_agent_demo.ipynb   # Single-agent vs baseline comparison with plots
│   └── 03_multi_agent_demo.ipynb    # Step-by-step multi-agent walkthrough
│
├── tests/                       # 106 unit tests (all passing)
│   ├── test_executor.py
│   ├── test_memory.py
│   ├── test_pev_loop.py
│   ├── test_multi_agent.py
│   └── test_production.py       # Tests for Docker executor, HITL, telemetry, evidence bundle
│
├── data/
│   └── tasks/sample_tasks.json  # 3 sample custom tasks (even-sum, palindrome, stock profit)
│
├── PRODUCTION.md                # Production deployment guide with usage examples
├── requirements.txt
└── .env.example
```

---

## Setup

```bash
# 1. Create virtual environment
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Configure credentials
cp .env.example .env
# Fill in your API keys (see below)
```

### API Keys (`.env`)

```bash
# OpenAI
OPENAI_API_KEY=sk-...

# Azure OpenAI
AZURE_OPENAI_API_KEY=your-key
AZURE_OPENAI_ENDPOINT=https://<resource>.openai.azure.com/
AZURE_OPENAI_DEPLOYMENT=gpt-4o
AZURE_OPENAI_API_VERSION=2024-02-01

# Anthropic
ANTHROPIC_API_KEY=sk-ant-...
```

---

## Running

### Quick test — no API key needed
```bash
python -m src.evaluate --config configs/default.yaml --provider mock
```

### Single-agent with OpenAI
```bash
export OPENAI_API_KEY=sk-...
python -m src.evaluate --config configs/single_agent.yaml --provider openai --n-tasks 10
```

### Single-agent with Azure OpenAI
```bash
export $(cat .env | grep -v '#' | xargs)
python -m src.evaluate --config configs/azure.yaml --n-tasks 10
```

### Multi-agent mode
```bash
python -m src.evaluate --config configs/multi_agent.yaml --provider openai --n-tasks 5
```

### Production mode (Docker sandbox + telemetry + evidence bundle)
```bash
docker pull python:3.11-slim
python -m src.evaluate --config configs/production.yaml --provider azure --n-tasks 10
```

### Run all tests
```bash
python -m pytest tests/ -v
```

---

## Production Features (branch: `production/harness-upgrades`)

These are enabled via `configs/production.yaml`:

### Docker Sandbox
Code runs inside a Docker container — no network access, memory-capped, CPU-capped, discarded after each execution. Falls back to subprocess if Docker is unavailable.

```python
from src.harness.docker_executor import DockerSandboxExecutor
executor = DockerSandboxExecutor(image="python:3.11-slim", memory_limit="256m", network_disabled=True)
result = executor.execute("print('isolated')")
```

### 3-Tier Permission Model
Every tool call is classified before execution:
- **`read_only`** — file reads, static analysis → auto-approved
- **`sandbox_edit`** — code execution, test runs → auto-approved
- **`full_access`** — git push, deploy, network, credentials → requires human approval

```python
from src.harness.permissions import HITLGate, PermissionGuard
gate = HITLGate(mode="interactive", audit_log_path="logs/audit.jsonl")
guard = PermissionGuard(gate, agent_id="coder-1")
guard.check("git_push", "Push to main", is_reversible=False)  # prompts for approval
```

### Deep Telemetry
Every step emits a structured span — LLM call, tool call, verification — with token count, latency, cost, and error type. Saved as JSON for replay and analysis.

```python
from src.harness.telemetry import TelemetryCollector, Span, SpanType
collector = TelemetryCollector(output_dir="logs/telemetry")
trace = collector.new_trace("task-001", "Sum even numbers")
# ... add spans ...
collector.record(trace)
print(trace.failure_analysis())  # clusters error types, identifies wasted tokens
```

### Verification Evidence Bundle
Instead of a single pass/fail, verification runs 6 layers and returns a structured report:

```python
from src.harness.evidence_bundle import VerificationStack
bundle = VerificationStack().verify(code, test_code)
print(bundle.layers_passed)       # ['syntax', 'static_analysis', 'unit_tests', ...]
print(bundle.remaining_risks)     # ['2 untested regions', ...]
print(bundle.overall_confidence)  # 0.0 – 1.0
```

### Transactional Multi-Agent State
Agents declare intent before writing, version conflicts are detected automatically, and failed writes can be rolled back.

```python
from src.multi_agent.transactional_state import TransactionalHarnessState, WriteIntent
state = TransactionalHarnessState()
state.write("solution-1", "def f(): pass", author="coder-1")
# Concurrent write with stale version → conflict logged, policy applied
print(state.get_conflicts())
```

---

## Evaluation Metrics

The benchmark runner outputs a rich table covering:

| Metric | What it measures |
|---|---|
| **Pass@1** | % of tasks where the final solution passes all test cases |
| **Avg PEV Iterations** | How many plan-execute-verify cycles were needed per task |
| **Avg LLM Calls** | Total LLM invocations per task (includes planning, coding, debugging) |
| **Avg Tool Calls** | Number of tool invocations (executor, test runner, etc.) |
| **Avg Wall Time** | End-to-end time per task in milliseconds |
| **Recovery Rate** | % of tasks that failed initially but recovered in a later iteration |

Results are also saved to `results/results.json`.

---

## Expected Results

On HumanEval-mini (10 tasks, GPT-4o-mini):

| Mode | Pass@1 | Avg PEV Iters | Avg LLM Calls |
|---|---|---|---|
| No harness (baseline) | ~55% | 1 | 1 |
| Single-agent + PEV loop | ~70% | 2.3 | 4.1 |
| Multi-agent (4 roles) | ~80% | 2.8 | 7.2 |

*Actual results vary by model and task difficulty.*
