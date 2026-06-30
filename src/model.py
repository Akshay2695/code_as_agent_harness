"""
Agent model definitions — combines all harness layers into coherent agent configurations.

Paper reference: The paper describes three system configurations (§1, §4):
1. Single agent with basic code generation (baseline)
2. Single agent with full harness (PEV + memory + tools)
3. Multi-agent with shared harness substrate
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

from .harness.base import AgentTrajectory, Task
from .harness.executor import SandboxedExecutor
from .harness.registry import ToolRegistry
from .llm.client import BaseLLMClient, create_llm_client
from .mechanisms.memory import ContextManager, EpisodicMemory, WorkingMemory
from .mechanisms.optimizer import HarnessOptimizer
from .mechanisms.pev_loop import PEVConfig, PEVLoop
from .multi_agent.orchestrator import MultiAgentOrchestrator, OrchestrationConfig

logger = logging.getLogger("code_harness.model")


@dataclass
class AgentConfig:
    """Configuration for any harness agent mode."""
    mode: str = "single_agent"
    llm_provider: str = "mock"
    llm_model: str = "mock-gpt"
    temperature: float = 0.2
    max_tokens: int = 2048
    max_pev_iterations: int = 5
    execution_timeout: float = 10.0
    use_episodic_memory: bool = False
    working_memory_capacity: int = 20
    max_agent_rounds: int = 3
    enabled_tools: list[str] = field(default_factory=lambda: [
        "python_executor", "test_runner", "syntax_check"
    ])


class BaselineAgent:
    """
    Baseline: single LLM call, no harness (no PEV, no memory, no tools).

    Paper reference: The paper demonstrates that code-as-harness systems outperform
    baseline single-call generation. This baseline is the comparison point.
    """

    def __init__(self, llm: BaseLLMClient):
        self.llm = llm
        self.executor = SandboxedExecutor()

    def solve(self, task: Task) -> AgentTrajectory:
        from .harness.base import HarnessStep, TaskStatus
        from .harness.verifier import TestOracle
        from .llm.prompts import CODER_SYSTEM
        from .utils import extract_code_blocks

        prompt = (
            f"Task: {task.description}\n"
            f"Signature: {task.function_signature}"
        )
        response = self.llm.chat(prompt, system=CODER_SYSTEM)
        blocks = extract_code_blocks(response)
        code = blocks[0] if blocks else response

        exec_result = self.executor.execute(code)
        oracle = TestOracle(self.executor)
        test_code = task.get_test_code()
        report = oracle.verify(code, test_code) if test_code.strip() else None

        step = HarnessStep(
            step_id=1,
            action_type="baseline_generation",
            description="Single-shot code generation",
            code=code,
            execution_result=exec_result,
            verification_report=report,
            llm_calls=1,
        )

        traj = AgentTrajectory(
            task_id=task.task_id,
            task_description=task.description,
            final_code=code,
            pev_iterations=1,
        )
        traj.add_step(step)
        traj.status = (
            TaskStatus.SUCCESS
            if (report and report.pass_rate == 1.0) or exec_result.success
            else TaskStatus.FAILED
        )
        return traj


class SingleAgentHarness:
    """
    Full single-agent harness: PEV loop + memory + tool use.

    Paper reference: §3 — implements all five harness mechanisms:
    planning, memory, tool use, PEV control, optimization.
    """

    def __init__(self, llm: BaseLLMClient, config: AgentConfig):
        self.llm = llm
        self.config = config
        self.executor = SandboxedExecutor(timeout=config.execution_timeout)
        self.registry = ToolRegistry()
        self.context_manager = ContextManager(
            working_memory=WorkingMemory(capacity=config.working_memory_capacity),
            episodic_memory=EpisodicMemory(use_embeddings=config.use_episodic_memory),
        )
        self.pev = PEVLoop(
            llm=llm,
            config=PEVConfig(
                max_iterations=config.max_pev_iterations,
                execution_timeout=config.execution_timeout,
            ),
            context_manager=self.context_manager,
        )

    def solve(self, task: Task) -> AgentTrajectory:
        return self.pev.run(task)


class MultiAgentHarness:
    """
    Multi-agent harness: orchestrates architect, coder, tester, reviewer agents.

    Paper reference: §4 — multi-agent orchestration over shared code substrate.
    """

    def __init__(self, llm: BaseLLMClient, config: AgentConfig):
        self.llm = llm
        self.config = config
        self.executor = SandboxedExecutor(timeout=config.execution_timeout)
        self.orchestrator = MultiAgentOrchestrator(
            llm=llm,
            config=OrchestrationConfig(max_rounds=config.max_agent_rounds),
            executor=self.executor,
        )

    def solve(self, task: Task) -> AgentTrajectory:
        result = self.orchestrator.run(task)
        return result.to_trajectory()


def build_agent(config: dict[str, Any]) -> BaselineAgent | SingleAgentHarness | MultiAgentHarness:
    """Factory: build the right agent from a config dict."""
    llm_cfg = config.get("llm", {})
    harness_cfg = config.get("harness", {})

    llm = create_llm_client(
        provider=llm_cfg.get("provider", "mock"),
        model=llm_cfg.get("model"),
        temperature=llm_cfg.get("temperature", 0.2),
        max_tokens=llm_cfg.get("max_tokens", 2048),
    )

    memory_cfg = harness_cfg.get("memory", {})
    agent_config = AgentConfig(
        mode=harness_cfg.get("mode", "single_agent"),
        llm_provider=llm_cfg.get("provider", "mock"),
        llm_model=llm_cfg.get("model", "mock-gpt"),
        temperature=llm_cfg.get("temperature", 0.2),
        max_tokens=llm_cfg.get("max_tokens", 2048),
        max_pev_iterations=harness_cfg.get("max_pev_iterations", 5),
        execution_timeout=harness_cfg.get("execution_timeout", 10.0),
        use_episodic_memory=memory_cfg.get("use_embeddings", False),
        working_memory_capacity=memory_cfg.get("working_memory_capacity", 20),
        max_agent_rounds=harness_cfg.get("multi_agent", {}).get("max_rounds", 3),
        enabled_tools=harness_cfg.get("tools", {}).get("enabled", ["python_executor"]),
    )

    mode = agent_config.mode
    if mode == "baseline":
        logger.info("Building baseline agent (no harness)")
        return BaselineAgent(llm)
    elif mode == "multi_agent":
        logger.info("Building multi-agent harness")
        return MultiAgentHarness(llm, agent_config)
    else:
        logger.info("Building single-agent harness with PEV loop")
        return SingleAgentHarness(llm, agent_config)
