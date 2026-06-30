"""
Layer 1: Code for Reasoning.

Implements PAL, PoT, and Chain-of-Code reasoning paradigms.

Paper reference: §2.1 — "Code for reasoning externalizes internal logic into verifiable
computation, allowing external interpreters, symbolic solvers, execution traces, or
process rewards to check and refine reasoning."

References:
- PAL: Gao et al. 2023 "PAL: Program-aided Language Models"
- PoT: Chen et al. 2022 "Program of Thoughts Prompting"
- CoC: Li et al. 2023 "Chain of Code"
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

from ..harness.executor import SandboxedExecutor
from ..llm.client import BaseLLMClient
from ..llm.prompts import PAL_SYSTEM, POT_SYSTEM, CHAIN_OF_CODE_SYSTEM
from ..utils import extract_code_blocks

logger = logging.getLogger("code_harness.reasoning")


@dataclass
class ReasoningResult:
    method: str
    question: str
    generated_code: str
    answer: Any
    execution_success: bool
    stdout: str
    stderr: str


class PALReasoner:
    """
    Program-Aided Language (PAL) reasoner.

    Maps a question to a Python program that computes the answer.
    The LLM writes the code; the interpreter executes it.

    Paper reference: §2.1 — "Program-aided reasoning methods externalize intermediate
    computation into executable code [chen2022program, gao2023pal]."
    """

    def __init__(self, llm: BaseLLMClient, executor: SandboxedExecutor | None = None):
        self.llm = llm
        self.executor = executor or SandboxedExecutor()

    def reason(self, question: str) -> ReasoningResult:
        """Generate PAL program for question and execute it."""
        prompt = f"Question: {question}\n\nWrite Python code to answer this:"
        response = self.llm.chat(prompt, system=PAL_SYSTEM)
        code_blocks = extract_code_blocks(response)
        code = code_blocks[0] if code_blocks else response

        result = self.executor.execute(code, capture_answer=True)

        return ReasoningResult(
            method="PAL",
            question=question,
            generated_code=code,
            answer=result.return_value,
            execution_success=result.success,
            stdout=result.stdout,
            stderr=result.stderr,
        )


class PoTReasoner:
    """
    Program of Thoughts (PoT) reasoner.

    Decomposes reasoning into steps expressed as annotated code.

    Paper reference: §2.1 — externalization of intermediate reasoning into "executable code"
    where each thought step has a corresponding executable expression.
    """

    def __init__(self, llm: BaseLLMClient, executor: SandboxedExecutor | None = None):
        self.llm = llm
        self.executor = executor or SandboxedExecutor()

    def reason(self, question: str) -> ReasoningResult:
        prompt = (
            f"Question: {question}\n\n"
            "Decompose your reasoning into step-by-step Python code with comments explaining each step."
        )
        response = self.llm.chat(prompt, system=POT_SYSTEM)
        code_blocks = extract_code_blocks(response)
        code = code_blocks[0] if code_blocks else response

        result = self.executor.execute(code, capture_answer=True)

        return ReasoningResult(
            method="PoT",
            question=question,
            generated_code=code,
            answer=result.return_value,
            execution_success=result.success,
            stdout=result.stdout,
            stderr=result.stderr,
        )


class ChainOfCodeReasoner:
    """
    Chain-of-Code (CoC) reasoner.

    Interleaves natural language reasoning with executable code blocks.
    Can simulate execution for non-Python (qualitative) reasoning steps.

    Paper reference: §2.1 — "li2023chain" — interleaving code and language for
    reasoning that requires both computation and qualitative judgment.
    """

    def __init__(self, llm: BaseLLMClient, executor: SandboxedExecutor | None = None):
        self.llm = llm
        self.executor = executor or SandboxedExecutor()

    def reason(self, question: str, allow_simulation: bool = True) -> ReasoningResult:
        prompt = (
            f"Question: {question}\n\n"
            "Reason step by step, mixing natural language and Python code. "
            "Use code when computation is needed. Assign the final answer to `answer`."
        )
        response = self.llm.chat(prompt, system=CHAIN_OF_CODE_SYSTEM)
        code_blocks = extract_code_blocks(response)

        if code_blocks:
            code = "\n\n".join(code_blocks)
            result = self.executor.execute(code, capture_answer=True)
        else:
            code = ""
            result_answer = self._simulate_answer(response) if allow_simulation else None
            return ReasoningResult(
                method="CoC",
                question=question,
                generated_code=response,
                answer=result_answer,
                execution_success=True,
                stdout=response,
                stderr="",
            )

        return ReasoningResult(
            method="CoC",
            question=question,
            generated_code=code,
            answer=result.return_value,
            execution_success=result.success,
            stdout=result.stdout,
            stderr=result.stderr,
        )

    def _simulate_answer(self, text: str) -> str | None:
        """Extract answer from natural language when no code is present."""
        import re
        patterns = [
            r"answer is[:\s]+(.+?)(?:\.|$)",
            r"therefore[,:\s]+(.+?)(?:\.|$)",
            r"result[:\s]+(.+?)(?:\.|$)",
        ]
        for pattern in patterns:
            match = re.search(pattern, text, re.IGNORECASE)
            if match:
                return match.group(1).strip()
        return None


class ReasoningRouter:
    """
    Routes reasoning tasks to the appropriate method based on task type.

    Paper reference: §2.1 — different code-for-reasoning strategies are suited
    to different task types (arithmetic, symbolic, qualitative).
    """

    def __init__(self, llm: BaseLLMClient, executor: SandboxedExecutor | None = None):
        self.pal = PALReasoner(llm, executor)
        self.pot = PoTReasoner(llm, executor)
        self.coc = ChainOfCodeReasoner(llm, executor)

    def reason(self, question: str, method: str = "auto") -> ReasoningResult:
        if method == "pal":
            return self.pal.reason(question)
        elif method == "pot":
            return self.pot.reason(question)
        elif method == "coc":
            return self.coc.reason(question)
        else:
            return self._auto_route(question)

    def _auto_route(self, question: str) -> ReasoningResult:
        """Heuristic routing based on question keywords."""
        q_lower = question.lower()
        if any(kw in q_lower for kw in ["calculate", "compute", "how many", "what is the value"]):
            return self.pal.reason(question)
        elif any(kw in q_lower for kw in ["step by step", "explain", "why", "qualitative"]):
            return self.coc.reason(question)
        else:
            return self.pot.reason(question)
