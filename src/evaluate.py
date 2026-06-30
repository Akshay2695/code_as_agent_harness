"""
Evaluation metrics and benchmarking pipeline.

Paper reference: §5.2.1 — "Harness-Level Evaluation and Oracle Adequacy."
Implements metrics beyond simple pass@1:
- Trajectory efficiency (tool calls, LLM calls, tokens, wall time)
- Verification strength (pass rate, recovery rate)
- PEV loop convergence
- Multi-agent coordination metrics
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import typer
from rich.console import Console
from rich.table import Table

from .dataset import load_dataset_from_config
from .harness.base import AgentTrajectory, Task, TaskStatus
from .harness.executor import SandboxedExecutor
from .harness.verifier import TestOracle
from .mechanisms.optimizer import HarnessOptimizer
from .model import build_agent
from .utils import load_config, save_results, set_seed, setup_logging, Timer

logger = logging.getLogger("code_harness.evaluate")
console = Console()
app = typer.Typer()


@dataclass
class TaskResult:
    """Result of running the harness on a single task."""
    task_id: str
    status: str
    pass_rate: float
    pev_iterations: int
    total_llm_calls: int
    total_tool_calls: int
    total_tokens: int
    wall_time_ms: float
    final_code: str
    errors: list[str] = field(default_factory=list)

    @property
    def success(self) -> bool:
        return self.status == TaskStatus.SUCCESS.value


@dataclass
class EvaluationReport:
    """
    Aggregate evaluation report across all tasks.

    Paper reference: §5.2.1 — harness-level metrics:
    (i) trajectory efficiency, (ii) verification strength,
    (iii) recovery ability, (iv) state consistency.
    """
    experiment_name: str
    harness_mode: str
    n_tasks: int
    task_results: list[TaskResult] = field(default_factory=list)

    @property
    def pass_at_1(self) -> float:
        if not self.task_results:
            return 0.0
        return sum(1 for r in self.task_results if r.success) / len(self.task_results)

    @property
    def avg_pev_iterations(self) -> float:
        if not self.task_results:
            return 0.0
        return sum(r.pev_iterations for r in self.task_results) / len(self.task_results)

    @property
    def avg_llm_calls(self) -> float:
        if not self.task_results:
            return 0.0
        return sum(r.total_llm_calls for r in self.task_results) / len(self.task_results)

    @property
    def avg_tool_calls(self) -> float:
        if not self.task_results:
            return 0.0
        return sum(r.total_tool_calls for r in self.task_results) / len(self.task_results)

    @property
    def avg_wall_time_ms(self) -> float:
        if not self.task_results:
            return 0.0
        return sum(r.wall_time_ms for r in self.task_results) / len(self.task_results)

    @property
    def recovery_rate(self) -> float:
        """% of successful tasks that required >1 PEV iteration."""
        successful = [r for r in self.task_results if r.success]
        if not successful:
            return 0.0
        recovered = sum(1 for r in successful if r.pev_iterations > 1)
        return recovered / len(successful)

    @property
    def avg_pass_rate(self) -> float:
        if not self.task_results:
            return 0.0
        return sum(r.pass_rate for r in self.task_results) / len(self.task_results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_name": self.experiment_name,
            "harness_mode": self.harness_mode,
            "n_tasks": self.n_tasks,
            "metrics": {
                "pass_at_1": round(self.pass_at_1, 4),
                "avg_pass_rate": round(self.avg_pass_rate, 4),
                "avg_pev_iterations": round(self.avg_pev_iterations, 2),
                "avg_llm_calls": round(self.avg_llm_calls, 2),
                "avg_tool_calls": round(self.avg_tool_calls, 2),
                "avg_wall_time_ms": round(self.avg_wall_time_ms, 1),
                "recovery_rate": round(self.recovery_rate, 4),
            },
            "task_results": [
                {
                    "task_id": r.task_id,
                    "success": r.success,
                    "pass_rate": r.pass_rate,
                    "pev_iterations": r.pev_iterations,
                    "llm_calls": r.total_llm_calls,
                    "tool_calls": r.total_tool_calls,
                    "wall_time_ms": r.wall_time_ms,
                }
                for r in self.task_results
            ],
        }


class HarnessBenchmark:
    """
    Runs the agent on all benchmark tasks and computes the evaluation report.

    Paper reference: §5.2.1 — "to define harness-level metrics that evaluate the
    operational substrate itself."
    """

    def __init__(self, config: dict[str, Any]):
        self.config = config
        self.executor = SandboxedExecutor(
            timeout=config.get("harness", {}).get("execution_timeout", 10.0)
        )
        self.oracle = TestOracle(self.executor)
        self.optimizer = HarnessOptimizer(
            build_agent(config).llm if hasattr(build_agent(config), "llm") else None  # type: ignore
        )

    def run(self, tasks: list[Task]) -> EvaluationReport:
        agent = build_agent(self.config)
        exp_name = self.config.get("experiment", {}).get("name", "experiment")
        mode = self.config.get("harness", {}).get("mode", "single_agent")

        report = EvaluationReport(
            experiment_name=exp_name,
            harness_mode=mode,
            n_tasks=len(tasks),
        )

        for i, task in enumerate(tasks):
            console.print(f"\n[bold cyan]Task {i+1}/{len(tasks)}: {task.task_id}[/bold cyan]")
            console.print(f"  {task.description[:80]}...")

            with Timer(task.task_id) as timer:
                try:
                    trajectory = agent.solve(task)
                except Exception as e:
                    logger.error(f"Agent crashed on task {task.task_id}: {e}")
                    trajectory = AgentTrajectory(
                        task_id=task.task_id,
                        task_description=task.description,
                        status=TaskStatus.FAILED,
                    )

            pass_rate = self._compute_pass_rate(trajectory.final_code, task)
            task_result = TaskResult(
                task_id=task.task_id,
                status=trajectory.status.value,
                pass_rate=pass_rate,
                pev_iterations=trajectory.pev_iterations,
                total_llm_calls=trajectory.total_llm_calls,
                total_tool_calls=trajectory.total_tool_calls,
                total_tokens=trajectory.total_tokens,
                wall_time_ms=timer.elapsed * 1000,
                final_code=trajectory.final_code[:500],
            )
            report.task_results.append(task_result)
            self.optimizer.record_trajectory(trajectory)

            status_icon = "✓" if task_result.success else "✗"
            console.print(
                f"  [{('green' if task_result.success else 'red')}]{status_icon}[/] "
                f"pass_rate={pass_rate:.1%}  "
                f"pev_iters={task_result.pev_iterations}  "
                f"llm_calls={task_result.total_llm_calls}  "
                f"time={timer.elapsed:.1f}s"
            )

        return report

    def _compute_pass_rate(self, code: str, task: Task) -> float:
        """Re-verify final code against ground-truth test cases."""
        if not code.strip() or not task.test_cases:
            return 0.0
        try:
            report = self.oracle.verify_with_task_tests(code, task.test_cases)
            return report.pass_rate
        except Exception:
            return 0.0


def print_report(report: EvaluationReport) -> None:
    """Print a rich-formatted evaluation report."""
    console.print("\n" + "=" * 60)
    console.print(f"[bold green]Evaluation Report: {report.experiment_name}[/bold green]")
    console.print(f"Mode: [cyan]{report.harness_mode}[/cyan]  |  Tasks: {report.n_tasks}")
    console.print("=" * 60)

    table = Table(title="Harness-Level Metrics", show_header=True)
    table.add_column("Metric", style="bold")
    table.add_column("Value", justify="right")

    metrics = report.to_dict()["metrics"]
    table.add_row("Pass@1", f"{metrics['pass_at_1']:.1%}")
    table.add_row("Avg Pass Rate", f"{metrics['avg_pass_rate']:.1%}")
    table.add_row("Avg PEV Iterations", f"{metrics['avg_pev_iterations']:.1f}")
    table.add_row("Avg LLM Calls", f"{metrics['avg_llm_calls']:.1f}")
    table.add_row("Avg Tool Calls", f"{metrics['avg_tool_calls']:.1f}")
    table.add_row("Avg Wall Time (ms)", f"{metrics['avg_wall_time_ms']:.0f}")
    table.add_row("Recovery Rate", f"{metrics['recovery_rate']:.1%}")
    console.print(table)

    task_table = Table(title="Per-Task Results", show_header=True)
    task_table.add_column("Task ID")
    task_table.add_column("Status", justify="center")
    task_table.add_column("Pass Rate", justify="right")
    task_table.add_column("PEV Iters", justify="right")
    task_table.add_column("LLM Calls", justify="right")

    for r in report.task_results:
        status_str = "[green]✓ PASS[/green]" if r.success else "[red]✗ FAIL[/red]"
        task_table.add_row(
            r.task_id,
            status_str,
            f"{r.pass_rate:.1%}",
            str(r.pev_iterations),
            str(r.total_llm_calls),
        )
    console.print(task_table)


@app.command()
def main(
    config: str = typer.Option("configs/default.yaml", "--config", "-c", help="Path to config YAML"),
    provider: str = typer.Option(None, "--provider", "-p", help="LLM provider override (openai/anthropic/mock)"),
    n_tasks: int = typer.Option(None, "--n-tasks", "-n", help="Number of tasks to evaluate"),
    task: str = typer.Option("humaneval_mini", "--task", "-t", help="Benchmark name"),
    output: str = typer.Option(None, "--output", "-o", help="Output directory for results"),
) -> None:
    """Run the Code-as-Agent Harness evaluation pipeline."""
    cfg = load_config(config)

    log_level = cfg.get("experiment", {}).get("log_level", "INFO")
    setup_logging(log_level)
    seed = cfg.get("experiment", {}).get("seed", 42)
    set_seed(seed)

    if provider:
        cfg.setdefault("llm", {})["provider"] = provider
    if n_tasks:
        cfg.setdefault("benchmark", {})["n_tasks"] = n_tasks
    if task:
        cfg.setdefault("benchmark", {})["name"] = task
    if output:
        cfg.setdefault("experiment", {})["output_dir"] = output

    console.print(f"[bold]Code as Agent Harness Evaluation[/bold]")
    console.print(f"Config: {config}")
    console.print(f"LLM: {cfg.get('llm', {}).get('provider', 'mock')} / {cfg.get('llm', {}).get('model', 'mock')}")
    console.print(f"Mode: {cfg.get('harness', {}).get('mode', 'single_agent')}")

    tasks = load_dataset_from_config(cfg)
    console.print(f"Loaded {len(tasks)} tasks from '{cfg.get('benchmark', {}).get('name', 'unknown')}'")

    benchmark = HarnessBenchmark(cfg)
    report = benchmark.run(tasks)

    print_report(report)

    out_dir = cfg.get("experiment", {}).get("output_dir", "results/")
    out_path = save_results(report.to_dict(), out_dir)
    console.print(f"\n[dim]Results saved to: {out_path}[/dim]")


if __name__ == "__main__":
    app()
