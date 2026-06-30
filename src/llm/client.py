"""
LLM backend abstraction supporting OpenAI, Anthropic, and a Mock provider.

The mock provider is used for testing/sanity-checks without API keys.
Paper reference: The paper evaluates systems using GPT-4, Claude, etc. — this
abstraction lets the harness be model-agnostic.
"""

from __future__ import annotations

import json
import logging
import os
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

logger = logging.getLogger("code_harness.llm")


@dataclass
class LLMMessage:
    role: str
    content: str


@dataclass
class LLMResponse:
    content: str
    model: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0


@dataclass
class LLMUsageStats:
    total_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_latency_ms: float = 0.0

    def update(self, response: LLMResponse) -> None:
        self.total_calls += 1
        self.total_prompt_tokens += response.prompt_tokens
        self.total_completion_tokens += response.completion_tokens
        self.total_latency_ms += response.latency_ms

    def to_dict(self) -> dict[str, Any]:
        return {
            "total_calls": self.total_calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_latency_ms": self.total_latency_ms,
        }


class BaseLLMClient(ABC):
    """Abstract base for all LLM clients."""

    def __init__(self, model: str, temperature: float = 0.2, max_tokens: int = 2048):
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.usage = LLMUsageStats()

    @abstractmethod
    def complete(self, messages: list[LLMMessage], system: str = "") -> LLMResponse:
        pass

    def chat(self, user_message: str, system: str = "") -> str:
        messages = [LLMMessage(role="user", content=user_message)]
        response = self.complete(messages, system=system)
        self.usage.update(response)
        return response.content


class OpenAIClient(BaseLLMClient):
    """OpenAI API client with retry logic."""

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.2, max_tokens: int = 2048):
        super().__init__(model, temperature, max_tokens)
        try:
            from openai import OpenAI
            self._client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        except ImportError:
            raise ImportError("Install openai: pip install openai>=1.30.0")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def complete(self, messages: list[LLMMessage], system: str = "") -> LLMResponse:
        all_messages = []
        if system:
            all_messages.append({"role": "system", "content": system})
        all_messages.extend({"role": m.role, "content": m.content} for m in messages)

        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=all_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        return LLMResponse(
            content=resp.choices[0].message.content or "",
            model=self.model,
            prompt_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            completion_tokens=resp.usage.completion_tokens if resp.usage else 0,
            latency_ms=latency_ms,
        )


class AzureOpenAIClient(BaseLLMClient):
    """
    Azure OpenAI client — uses the openai SDK's AzureOpenAI class.

    Required env vars:
        AZURE_OPENAI_API_KEY      — your Azure OpenAI key
        AZURE_OPENAI_ENDPOINT     — e.g. https://<resource>.openai.azure.com/
        AZURE_OPENAI_API_VERSION  — e.g. 2024-02-01  (defaults to 2024-02-01)
        AZURE_OPENAI_DEPLOYMENT   — deployment name (overrides model arg)
    """

    def __init__(
        self,
        model: str = "gpt-4o",
        temperature: float = 0.2,
        max_tokens: int = 2048,
        api_version: str | None = None,
    ):
        deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT") or model
        super().__init__(deployment, temperature, max_tokens)
        try:
            from openai import AzureOpenAI
        except ImportError:
            raise ImportError("Install openai>=1.30.0: pip install openai>=1.30.0")

        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
        api_key = os.environ.get("AZURE_OPENAI_API_KEY")
        version = api_version or os.environ.get("AZURE_OPENAI_API_VERSION", "2024-02-01")

        if not endpoint:
            raise ValueError("AZURE_OPENAI_ENDPOINT env var is required for Azure OpenAI")
        if not api_key:
            raise ValueError("AZURE_OPENAI_API_KEY env var is required for Azure OpenAI")

        self._client = AzureOpenAI(
            api_key=api_key,
            azure_endpoint=endpoint,
            api_version=version,
        )
        logger.info(f"AzureOpenAI client ready: endpoint={endpoint} deployment={self.model} api_version={version}")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def complete(self, messages: list[LLMMessage], system: str = "") -> LLMResponse:
        all_messages = []
        if system:
            all_messages.append({"role": "system", "content": system})
        all_messages.extend({"role": m.role, "content": m.content} for m in messages)

        t0 = time.perf_counter()
        resp = self._client.chat.completions.create(
            model=self.model,
            messages=all_messages,
            temperature=self.temperature,
            max_tokens=self.max_tokens,
        )
        latency_ms = (time.perf_counter() - t0) * 1000

        return LLMResponse(
            content=resp.choices[0].message.content or "",
            model=self.model,
            prompt_tokens=resp.usage.prompt_tokens if resp.usage else 0,
            completion_tokens=resp.usage.completion_tokens if resp.usage else 0,
            latency_ms=latency_ms,
        )


class AnthropicClient(BaseLLMClient):
    """Anthropic Claude API client."""

    def __init__(self, model: str = "claude-3-5-haiku-20241022", temperature: float = 0.2, max_tokens: int = 2048):
        super().__init__(model, temperature, max_tokens)
        try:
            import anthropic
            self._client = anthropic.Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"))
        except ImportError:
            raise ImportError("Install anthropic: pip install anthropic>=0.28.0")

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=1, max=10))
    def complete(self, messages: list[LLMMessage], system: str = "") -> LLMResponse:
        t0 = time.perf_counter()
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": [{"role": m.role, "content": m.content} for m in messages],
        }
        if system:
            kwargs["system"] = system
        resp = self._client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000

        return LLMResponse(
            content=resp.content[0].text if resp.content else "",
            model=self.model,
            prompt_tokens=resp.usage.input_tokens if resp.usage else 0,
            completion_tokens=resp.usage.output_tokens if resp.usage else 0,
            latency_ms=latency_ms,
        )


class MockLLMClient(BaseLLMClient):
    """
    Deterministic mock LLM client for testing without API keys.

    Returns pre-baked responses that demonstrate all harness components.
    Paper reference: The harness architecture must be testable independently of the model.
    """

    MOCK_RESPONSES: dict[str, str] = {
        "plan": json.dumps([
            {"id": 1, "description": "Understand the problem", "type": "analysis", "depends_on": []},
            {"id": 2, "description": "Write solution function", "type": "code_generation", "depends_on": [1]},
            {"id": 3, "description": "Write tests", "type": "verification", "depends_on": [2]},
            {"id": 4, "description": "Run and validate", "type": "verification", "depends_on": [3]},
        ]),
        "code": '```python\ndef solution(nums):\n    """Return the sum of all numbers."""\n    return sum(nums)\n\ndef add(a, b):\n    """Add two numbers."""\n    return a + b\n```',
        "test": '```python\ndef test_solution():\n    assert solution([1, 2, 3]) == 6\n    assert solution([]) == 0\n    assert solution([-1, 1]) == 0\n\ndef test_add():\n    assert add(2, 3) == 5\n    assert add(0, 0) == 0\n    assert add(-1, 1) == 0\n```',
        "review": json.dumps({
            "approved": True,
            "issues": [],
            "suggestions": ["Consider adding type hints"],
            "confidence": 0.9,
        }),
        "architect": json.dumps({
            "design": "Implement a simple summation function",
            "signature": "def solution(nums: list[int]) -> int",
            "edge_cases": ["empty list", "negative numbers", "single element"],
            "approach": "Use Python built-in sum()",
        }),
        "debug": '```python\n# Root cause: was using multiplication instead of addition\ndef solution(nums):\n    """Return the sum of all numbers."""\n    return sum(nums)  # Fixed: was sum() but with wrong logic\n```',
        "pal": '```python\n# PAL: Program-Aided Language reasoning\nval1 = 15\nval2 = 27\nresult = val1 + val2\nanswer = result  # 42\n```',
        "optimize": json.dumps({
            "analysis": "Agent took 4 iterations due to missing edge cases in initial plan",
            "recommendations": ["Add edge case analysis to planning phase", "Pre-generate tests before coding"],
            "priority_changes": {"planning.max_subtasks": 6},
        }),
    }

    def __init__(self, model: str = "mock-gpt", temperature: float = 0.2, max_tokens: int = 2048):
        super().__init__(model, temperature, max_tokens)

    def complete(self, messages: list[LLMMessage], system: str = "") -> LLMResponse:
        combined = " ".join(m.content for m in messages) + " " + system
        combined_lower = combined.lower()

        if "plan" in combined_lower or "decompose" in combined_lower or "subtask" in combined_lower:
            content = self.MOCK_RESPONSES["plan"]
        elif "test" in combined_lower and ("write" in combined_lower or "unit" in combined_lower):
            content = self.MOCK_RESPONSES["test"]
        elif "review" in combined_lower or "approve" in combined_lower:
            content = self.MOCK_RESPONSES["review"]
        elif "architect" in combined_lower or "design" in combined_lower or "signature" in combined_lower:
            content = self.MOCK_RESPONSES["architect"]
        elif "debug" in combined_lower or "fix" in combined_lower or "error" in combined_lower:
            content = self.MOCK_RESPONSES["debug"]
        elif "pal" in combined_lower or "program-aided" in combined_lower:
            content = self.MOCK_RESPONSES["pal"]
        elif "optimize" in combined_lower or "improve harness" in combined_lower:
            content = self.MOCK_RESPONSES["optimize"]
        else:
            content = self.MOCK_RESPONSES["code"]

        time.sleep(0.05)
        return LLMResponse(
            content=content,
            model=self.model,
            prompt_tokens=len(combined.split()),
            completion_tokens=len(content.split()),
            latency_ms=50.0,
        )


def create_llm_client(
    provider: str = "mock",
    model: str | None = None,
    temperature: float = 0.2,
    max_tokens: int = 2048,
) -> BaseLLMClient:
    """Factory function — maps provider name to client class."""
    provider = provider.lower()
    if provider == "openai":
        return OpenAIClient(model=model or "gpt-4o-mini", temperature=temperature, max_tokens=max_tokens)
    elif provider == "anthropic":
        return AnthropicClient(model=model or "claude-3-5-haiku-20241022", temperature=temperature, max_tokens=max_tokens)
    elif provider in ("azure", "azure_openai", "azureopenai"):
        return AzureOpenAIClient(model=model or "gpt-4o", temperature=temperature, max_tokens=max_tokens)
    elif provider == "mock":
        return MockLLMClient(model=model or "mock-gpt", temperature=temperature, max_tokens=max_tokens)
    else:
        raise ValueError(f"Unknown LLM provider: {provider}. Choose from: openai, azure, anthropic, mock")
