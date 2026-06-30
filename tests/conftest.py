"""
Pytest configuration and shared fixtures.
"""

import sys
import os
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.harness.base import Task
from src.harness.executor import SandboxedExecutor
from src.llm.client import MockLLMClient
from src.utils import set_seed


@pytest.fixture(autouse=True)
def fixed_seed():
    """Fix random seed for all tests."""
    set_seed(42)


@pytest.fixture
def mock_llm():
    return MockLLMClient()


@pytest.fixture
def executor():
    return SandboxedExecutor(timeout=5.0, validate_safety=True)


@pytest.fixture
def simple_task():
    return Task(
        task_id="fixture-001",
        description="Write a function solution(nums) that returns the sum of a list.",
        function_signature="def solution(nums: list[int]) -> int:",
        examples=[{"input": "[1, 2, 3]", "output": "6"}],
        test_cases=[
            {"input": "[1, 2, 3]", "expected_output": 6},
            {"input": "[]", "expected_output": 0},
        ],
        canonical_solution="def solution(nums): return sum(nums)",
    )


@pytest.fixture
def correct_solution():
    return "def solution(nums):\n    return sum(nums)\n"


@pytest.fixture
def broken_solution():
    return "def solution(nums):\n    return nums[0]  # wrong: returns first element\n"
