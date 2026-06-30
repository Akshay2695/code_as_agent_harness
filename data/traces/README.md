# Execution Traces

This directory stores recorded agent execution traces from benchmark runs.

Traces are saved as JSON files named `<experiment_name>_<timestamp>.json`.

Each trace file contains an `AgentTrajectory` dict with fields:
- `task_id` — benchmark task identifier
- `status` — success / failed / timeout
- `steps` — list of `HarnessStep` dicts (plan, execute, verify)
- `pev_iterations` — number of PEV loop iterations
- `total_llm_calls` — LLM invocations used
- `wall_time_ms` — total wall-clock time

These traces are used by `HarnessOptimizer` for replay-based evaluation (§3.5).
