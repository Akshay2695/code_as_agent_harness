"""
Layer 1: Code for Acting.

Implements the code-as-action grounding layer where LLM plans are executed as programs.

Paper reference: §2.2 — "Code for acting translates high-level intent into executable
operations grounded in embodied, GUI, software, or tool-use environments."

References: liang2023code (Code as Policies), ahn2022can (SayCan), yang2023intercode.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from ..harness.executor import SandboxedExecutor
from ..harness.registry import ToolRegistry
from ..llm.client import BaseLLMClient
from ..llm.prompts import TOOL_USE_SYSTEM, format_tool_descriptions
from ..utils import extract_code_blocks

logger = logging.getLogger("code_harness.acting")


@dataclass
class ActionResult:
    action_type: str
    code: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    execution_results: list[Any] = field(default_factory=list)
    final_output: Any = None
    success: bool = True
    error: str = ""


class CodeActor:
    """
    Translates high-level intent (from the planner) into executable code actions.

    Supports two action modes:
    1. Direct code execution — LLM generates code that is directly executed
    2. Tool-use — LLM selects tools from the registry and dispatches them

    Paper reference: §2.2 — "robotic and embodied agents use generated programs as
    executable policies for interacting with physical or simulated worlds."
    In our implementation, the 'world' is a Python execution environment.
    """

    def __init__(
        self,
        llm: BaseLLMClient,
        tool_registry: ToolRegistry,
        executor: SandboxedExecutor | None = None,
        max_tool_iterations: int = 5,
    ):
        self.llm = llm
        self.registry = tool_registry
        self.executor = executor or SandboxedExecutor()
        self.max_tool_iterations = max_tool_iterations

    def act_with_code(self, intent: str, context: str = "") -> ActionResult:
        """
        Generate and execute code to fulfill an intent.

        This implements 'Code-as-Policy' style acting (Liang et al. 2023).
        """
        from ..llm.prompts import CODER_SYSTEM
        prompt = f"Task: {intent}"
        if context:
            prompt += f"\n\nContext:\n{context}"

        response = self.llm.chat(prompt, system=CODER_SYSTEM)
        code_blocks = extract_code_blocks(response)
        code = code_blocks[0] if code_blocks else response

        exec_result = self.executor.execute(code)

        return ActionResult(
            action_type="code_execution",
            code=code,
            execution_results=[exec_result],
            final_output=exec_result.stdout if exec_result.success else None,
            success=exec_result.success,
            error=exec_result.stderr if not exec_result.success else "",
        )

    def act_with_tools(self, goal: str, context: str = "") -> ActionResult:
        """
        Use the tool registry in an agentic loop to accomplish a goal.

        Implements ReAct-style tool use (Yao et al. 2023) where the LLM
        iteratively selects tools, executes them, and reasons about results.

        Paper reference: §3.3 — "Tool usage connects the agent to governed executable
        interfaces." The loop terminates when the agent outputs {"done": true}.
        """
        tools = self.registry.list_tools()
        tool_desc = format_tool_descriptions(tools)
        system = TOOL_USE_SYSTEM.format(tool_descriptions=tool_desc)

        history = []
        all_tool_calls = []
        all_results = []

        prompt = f"Goal: {goal}"
        if context:
            prompt += f"\n\nContext:\n{context}"
        history.append(prompt)

        for iteration in range(self.max_tool_iterations):
            full_prompt = "\n---\n".join(history)
            response = self.llm.chat(full_prompt, system=system)
            history.append(f"Agent: {response}")

            parsed = self._parse_tool_call(response)
            if parsed is None:
                continue

            if parsed.get("done"):
                return ActionResult(
                    action_type="tool_use",
                    code="",
                    tool_calls=all_tool_calls,
                    execution_results=all_results,
                    final_output=parsed.get("answer"),
                    success=True,
                )

            tool_name = parsed.get("tool", "")
            args = parsed.get("args", {})

            try:
                result = self.registry.call(tool_name, args)
                all_tool_calls.append({"tool": tool_name, "args": args})
                all_results.append(result)
                history.append(f"Tool result ({tool_name}): {result}")
                logger.debug(f"Tool call #{iteration+1}: {tool_name}({args})")
            except Exception as e:
                history.append(f"Tool error: {e}")
                logger.warning(f"Tool call failed: {tool_name}: {e}")

        return ActionResult(
            action_type="tool_use",
            code="",
            tool_calls=all_tool_calls,
            execution_results=all_results,
            final_output=None,
            success=False,
            error=f"Max tool iterations ({self.max_tool_iterations}) reached without completion",
        )

    @staticmethod
    def _parse_tool_call(text: str) -> dict | None:
        """Extract JSON tool call or done signal from LLM output."""
        text = text.strip()
        import re
        json_match = re.search(r'\{[^{}]*\}', text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group())
            except json.JSONDecodeError:
                pass
        return None


class ProgramPolicy:
    """
    Code-as-Policy style executable action policy.

    Represents an agent's action plan as an executable Python function that can be
    called with environment observations and returns action sequences.

    Paper reference: §2.2 — "robotic and embodied agents use generated programs as
    executable policies [liang2023code]."
    """

    def __init__(self, policy_code: str, executor: SandboxedExecutor | None = None):
        self.policy_code = policy_code
        self.executor = executor or SandboxedExecutor()
        self._valid = False
        self._validate()

    def _validate(self) -> None:
        result = self.executor.execute(self.policy_code)
        self._valid = result.success

    def execute(self, observation: dict[str, Any] | None = None) -> Any:
        """Execute the policy given an observation."""
        obs_code = ""
        if observation:
            obs_lines = [f"{k} = {v!r}" for k, v in observation.items()]
            obs_code = "\n".join(obs_lines)
        result = self.executor.execute(self.policy_code, setup_code=obs_code)
        return result

    @property
    def is_valid(self) -> bool:
        return self._valid
