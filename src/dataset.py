"""
Dataset loading for benchmark tasks.

Includes a built-in HumanEval-mini dataset (10 representative tasks) that requires
no external downloads, plus support for loading full HumanEval via datasets library.

Paper reference: The paper evaluates systems on HumanEval, SWE-Bench, etc. We provide
a minimal built-in subset for reproducibility without external dependencies.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .harness.base import Task

logger = logging.getLogger("code_harness.dataset")

HUMANEVAL_MINI: list[dict[str, Any]] = [
    {
        "task_id": "HE-001",
        "description": "Write a function `solution(nums)` that returns the sum of all even numbers in a list.",
        "function_signature": "def solution(nums: list[int]) -> int:",
        "examples": [
            {"input": "[1, 2, 3, 4, 5, 6]", "output": "12"},
            {"input": "[]", "output": "0"},
        ],
        "test_cases": [
            {"input": "[1, 2, 3, 4, 5, 6]", "expected_output": 12},
            {"input": "[]", "expected_output": 0},
            {"input": "[-2, -1, 0, 1, 2]", "expected_output": 0},
            {"input": "[2, 4, 6, 8]", "expected_output": 20},
        ],
        "canonical_solution": "def solution(nums): return sum(x for x in nums if x % 2 == 0)",
    },
    {
        "task_id": "HE-002",
        "description": "Write a function `solution(s)` that checks if a string is a palindrome (ignoring case and spaces).",
        "function_signature": "def solution(s: str) -> bool:",
        "examples": [
            {"input": "'racecar'", "output": "True"},
            {"input": "'hello'", "output": "False"},
        ],
        "test_cases": [
            {"input": "'racecar'", "expected_output": True},
            {"input": "'hello'", "expected_output": False},
            {"input": "'A man a plan a canal Panama'", "expected_output": True},
            {"input": "''", "expected_output": True},
            {"input": "'a'", "expected_output": True},
        ],
        "canonical_solution": "def solution(s): s2 = s.replace(' ', '').lower(); return s2 == s2[::-1]",
    },
    {
        "task_id": "HE-003",
        "description": "Write a function `solution(n)` that returns the nth Fibonacci number (0-indexed, so solution(0)=0, solution(1)=1).",
        "function_signature": "def solution(n: int) -> int:",
        "examples": [
            {"input": "0", "output": "0"},
            {"input": "7", "output": "13"},
        ],
        "test_cases": [
            {"input": "0", "expected_output": 0},
            {"input": "1", "expected_output": 1},
            {"input": "7", "expected_output": 13},
            {"input": "10", "expected_output": 55},
        ],
        "canonical_solution": "def solution(n):\n    if n <= 1: return n\n    a, b = 0, 1\n    for _ in range(2, n+1): a, b = b, a+b\n    return b",
    },
    {
        "task_id": "HE-004",
        "description": "Write a function `solution(nums)` that returns the two numbers from a list that sum to zero, or an empty list if none exist.",
        "function_signature": "def solution(nums: list[int]) -> list[int]:",
        "examples": [
            {"input": "[-3, 1, 2, 3]", "output": "[-3, 3]"},
            {"input": "[1, 2, 3]", "output": "[]"},
        ],
        "test_cases": [
            {"input": "[-3, 1, 2, 3]", "expected_output": [-3, 3]},
            {"input": "[1, 2, 3]", "expected_output": []},
            {"input": "[]", "expected_output": []},
            {"input": "[0, 0]", "expected_output": [0, 0]},
        ],
        "canonical_solution": (
            "def solution(nums):\n"
            "    seen = set()\n"
            "    for n in nums:\n"
            "        if -n in seen: return sorted([n, -n])\n"
            "        seen.add(n)\n"
            "    return []"
        ),
    },
    {
        "task_id": "HE-005",
        "description": "Write a function `solution(words)` that groups anagrams together. Each group should be sorted internally. The result list should be sorted by the first element of each group.",
        "function_signature": "def solution(words: list[str]) -> list[list[str]]:",
        "examples": [
            {"input": "['eat', 'tea', 'tan', 'ate', 'nat', 'bat']", "output": "[['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]"},
        ],
        "test_cases": [
            {"input": "['eat', 'tea', 'tan', 'ate', 'nat', 'bat']",
             "expected_output": [["ate", "eat", "tea"], ["bat"], ["nat", "tan"]]},
            {"input": "[]", "expected_output": []},
            {"input": "['a']", "expected_output": [["a"]]},
        ],
        "canonical_solution": (
            "def solution(words):\n"
            "    from collections import defaultdict\n"
            "    groups = defaultdict(list)\n"
            "    for w in words: groups[tuple(sorted(w))].append(w)\n"
            "    return sorted([sorted(g) for g in groups.values()])"
        ),
    },
    {
        "task_id": "HE-006",
        "description": "Write a function `solution(matrix)` that rotates an n×n matrix 90 degrees clockwise in-place and returns it.",
        "function_signature": "def solution(matrix: list[list[int]]) -> list[list[int]]:",
        "examples": [
            {"input": "[[1,2],[3,4]]", "output": "[[3,1],[4,2]]"},
        ],
        "test_cases": [
            {"input": "[[1,2],[3,4]]", "expected_output": [[3, 1], [4, 2]]},
            {"input": "[[1]]", "expected_output": [[1]]},
            {"input": "[[1,2,3],[4,5,6],[7,8,9]]", "expected_output": [[7, 4, 1], [8, 5, 2], [9, 6, 3]]},
        ],
        "canonical_solution": (
            "def solution(matrix):\n"
            "    n = len(matrix)\n"
            "    for i in range(n):\n"
            "        for j in range(i+1, n): matrix[i][j], matrix[j][i] = matrix[j][i], matrix[i][j]\n"
            "    for row in matrix: row.reverse()\n"
            "    return matrix"
        ),
    },
    {
        "task_id": "HE-007",
        "description": "Write a function `solution(s)` that finds the length of the longest substring without repeating characters.",
        "function_signature": "def solution(s: str) -> int:",
        "examples": [
            {"input": "'abcabcbb'", "output": "3"},
            {"input": "'bbbbb'", "output": "1"},
        ],
        "test_cases": [
            {"input": "'abcabcbb'", "expected_output": 3},
            {"input": "'bbbbb'", "expected_output": 1},
            {"input": "''", "expected_output": 0},
            {"input": "'pwwkew'", "expected_output": 3},
        ],
        "canonical_solution": (
            "def solution(s):\n"
            "    seen = {}\n"
            "    left = 0\n"
            "    best = 0\n"
            "    for right, c in enumerate(s):\n"
            "        if c in seen and seen[c] >= left: left = seen[c] + 1\n"
            "        seen[c] = right\n"
            "        best = max(best, right - left + 1)\n"
            "    return best"
        ),
    },
    {
        "task_id": "HE-008",
        "description": "Write a function `solution(nums)` that returns the maximum product of any two numbers in the list.",
        "function_signature": "def solution(nums: list[int]) -> int:",
        "examples": [
            {"input": "[3, 1, 4, 2]", "output": "12"},
            {"input": "[-5, -3, 1]", "output": "15"},
        ],
        "test_cases": [
            {"input": "[3, 1, 4, 2]", "expected_output": 12},
            {"input": "[-5, -3, 1]", "expected_output": 15},
            {"input": "[0, 0, 1]", "expected_output": 0},
            {"input": "[1, 2]", "expected_output": 2},
        ],
        "canonical_solution": (
            "def solution(nums):\n"
            "    s = sorted(nums)\n"
            "    return max(s[0]*s[1], s[-1]*s[-2])"
        ),
    },
    {
        "task_id": "HE-009",
        "description": "Write a function `solution(n)` that returns True if n is a perfect number (sum of proper divisors equals n), False otherwise.",
        "function_signature": "def solution(n: int) -> bool:",
        "examples": [
            {"input": "6", "output": "True"},
            {"input": "12", "output": "False"},
        ],
        "test_cases": [
            {"input": "6", "expected_output": True},
            {"input": "28", "expected_output": True},
            {"input": "12", "expected_output": False},
            {"input": "1", "expected_output": False},
        ],
        "canonical_solution": (
            "def solution(n):\n"
            "    if n < 2: return False\n"
            "    return sum(i for i in range(1, n) if n % i == 0) == n"
        ),
    },
    {
        "task_id": "HE-010",
        "description": "Write a function `solution(prices)` that returns the maximum profit from buying and selling a stock once. You must buy before you sell.",
        "function_signature": "def solution(prices: list[int]) -> int:",
        "examples": [
            {"input": "[7, 1, 5, 3, 6, 4]", "output": "5"},
            {"input": "[7, 6, 4, 3, 1]", "output": "0"},
        ],
        "test_cases": [
            {"input": "[7, 1, 5, 3, 6, 4]", "expected_output": 5},
            {"input": "[7, 6, 4, 3, 1]", "expected_output": 0},
            {"input": "[1]", "expected_output": 0},
            {"input": "[2, 4, 1]", "expected_output": 2},
        ],
        "canonical_solution": (
            "def solution(prices):\n"
            "    if not prices: return 0\n"
            "    min_p = prices[0]\n"
            "    best = 0\n"
            "    for p in prices:\n"
            "        best = max(best, p - min_p)\n"
            "        min_p = min(min_p, p)\n"
            "    return best"
        ),
    },
]


class HumanEvalMiniDataset:
    """
    Built-in HumanEval-mini dataset (10 tasks, no external downloads needed).

    Paper reference: HumanEval is one of the key benchmarks referenced throughout
    the paper (§5.2.1). This mini version enables sanity-check experiments locally.
    """

    def __init__(self, n_tasks: int | None = None):
        self._tasks = HUMANEVAL_MINI[:n_tasks] if n_tasks else HUMANEVAL_MINI

    def get_tasks(self) -> list[Task]:
        return [self._dict_to_task(d) for d in self._tasks]

    @staticmethod
    def _dict_to_task(d: dict[str, Any]) -> Task:
        return Task(
            task_id=d["task_id"],
            description=d["description"],
            function_signature=d["function_signature"],
            examples=d.get("examples", []),
            test_cases=d.get("test_cases", []),
            canonical_solution=d.get("canonical_solution", ""),
        )

    def __len__(self) -> int:
        return len(self._tasks)


class HumanEvalDataset:
    """
    Full HumanEval dataset loader (requires `datasets` library).
    Falls back to HumanEvalMiniDataset if not available.
    """

    def __init__(self, n_tasks: int | None = None, split: str = "test"):
        self.n_tasks = n_tasks
        self.split = split

    def get_tasks(self) -> list[Task]:
        try:
            from datasets import load_dataset
            ds = load_dataset("openai_humaneval", split=self.split)
            tasks = []
            for item in (ds if self.n_tasks is None else ds.select(range(min(self.n_tasks, len(ds))))):
                task = Task(
                    task_id=item["task_id"],
                    description=item["prompt"],
                    function_signature=item["entry_point"],
                    test_cases=[{"input": "", "expected_output": item.get("canonical_solution", "")}],
                    canonical_solution=item.get("canonical_solution", ""),
                )
                tasks.append(task)
            return tasks
        except Exception as e:
            logger.warning(f"Failed to load full HumanEval: {e}. Falling back to mini dataset.")
            return HumanEvalMiniDataset(n_tasks=self.n_tasks).get_tasks()


def load_dataset_from_config(config: dict) -> list[Task]:
    """Load benchmark tasks from config specification."""
    bench = config.get("benchmark", {})
    name = bench.get("name", "humaneval_mini")
    n_tasks = bench.get("n_tasks", None)
    split = bench.get("split", "test")

    if name == "humaneval_mini":
        return HumanEvalMiniDataset(n_tasks=n_tasks).get_tasks()
    elif name == "humaneval":
        return HumanEvalDataset(n_tasks=n_tasks, split=split).get_tasks()
    else:
        logger.warning(f"Unknown dataset: {name}. Using humaneval_mini.")
        return HumanEvalMiniDataset(n_tasks=n_tasks).get_tasks()
