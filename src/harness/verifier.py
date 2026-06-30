"""
Verification oracle: runs tests and static analysis to check solution correctness.

Paper reference: §3.4 — "verification uses deterministic sensors and human-review gates
to decide whether the state should be accepted, revised, escalated, or rolled back."
§5.2.1 — oracle adequacy: verifiers must capture intended task, not just narrow proxies.
§5.2.2 — "execution is only as reliable as the oracle attached to it."
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

from .base import VerificationReport, VerificationResult
from .executor import SandboxedExecutor

logger = logging.getLogger("code_harness.verifier")


class TestOracle:
    """
    Verification oracle based on executable unit tests.

    Implements the 'V' in the Plan-Execute-Verify loop (§3.4).
    Parses test output to produce a structured VerificationReport.
    """

    def __init__(self, executor: SandboxedExecutor | None = None):
        self.executor = executor or SandboxedExecutor()

    def verify(self, solution_code: str, test_code: str) -> VerificationReport:
        """Run tests against solution and return structured report."""
        if not solution_code.strip():
            return VerificationReport(
                result=VerificationResult.ERROR,
                passed_tests=0,
                total_tests=0,
                errors=["No solution code provided"],
            )

        result = self.executor.execute_tests(solution_code, test_code)

        if result.error_type == "SafetyError":
            return VerificationReport(
                result=VerificationResult.ERROR,
                passed_tests=0,
                total_tests=0,
                errors=[result.stderr],
            )

        passed, total, errors = self._parse_output(result.stdout, result.stderr)
        coverage = passed / total if total > 0 else 0.0

        if not result.success and total == 0:
            return VerificationReport(
                result=VerificationResult.ERROR,
                passed_tests=0,
                total_tests=0,
                errors=[result.stderr] if result.stderr else ["Execution failed with no output"],
            )

        if passed == total and total > 0:
            verdict = VerificationResult.PASS
        elif passed > 0:
            verdict = VerificationResult.PARTIAL
        else:
            verdict = VerificationResult.FAIL

        return VerificationReport(
            result=verdict,
            passed_tests=passed,
            total_tests=total,
            errors=errors,
            coverage=coverage,
        )

    def verify_with_task_tests(self, solution_code: str, test_cases: list[dict]) -> VerificationReport:
        """
        Generate and run tests from structured test case dicts.

        Paper reference: §2.3 — "software-engineering or interactive environments use
        codebases, execution traces, tests, and runtime feedback as structured
        representations of environment state."
        """
        test_lines = ["# Auto-generated test harness"]
        for i, tc in enumerate(test_cases):
            inp = tc.get("input", "")
            expected = tc.get("expected_output")
            test_lines.append(f"\ndef test_case_{i}():")
            test_lines.append(f"    result = solution({inp})")
            test_lines.append(f"    assert result == {expected!r}, f'Expected {expected!r}, got {{result!r}}'")

        test_code = "\n".join(test_lines)
        return self.verify(solution_code, test_code)

    @staticmethod
    def _parse_output(stdout: str, stderr: str) -> tuple[int, int, list[str]]:
        """Parse test runner output to extract pass/fail counts."""
        passed = stdout.count("PASS:")
        failed = stdout.count("FAIL:") + stdout.count("ERROR:")
        total = passed + failed

        errors = []
        for line in (stdout + "\n" + stderr).splitlines():
            if line.startswith("FAIL:") or line.startswith("ERROR:"):
                errors.append(line)

        if total == 0:
            match = re.search(r"(\d+) passed", stdout)
            if match:
                passed = int(match.group(1))
                total = passed
            match_f = re.search(r"(\d+) failed", stdout)
            if match_f:
                failed_count = int(match_f.group(1))
                total = passed + failed_count

        return passed, total, errors


class StaticAnalyzer:
    """
    Lightweight static analysis for code quality checks.

    Paper reference: §5.2.2 — "static analyzers may over-approximate" but are useful
    as a first-pass verification signal before expensive dynamic testing.
    """

    def analyze(self, code: str) -> dict[str, list[str]]:
        """Return dict of {category: [issues]}."""
        issues: dict[str, list[str]] = {"warnings": [], "errors": []}

        if not code.strip():
            issues["errors"].append("Empty code")
            return issues

        import ast
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            issues["errors"].append(f"Syntax error: {e}")
            return issues

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                if not (node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)):
                    issues["warnings"].append(f"Function '{node.name}' missing docstring")
                if not node.returns:
                    issues["warnings"].append(f"Function '{node.name}' missing return type annotation")
            if isinstance(node, ast.Try):
                for handler in node.handlers:
                    if handler.type is None:
                        issues["warnings"].append("Bare except clause — consider catching specific exceptions")

        return issues
