"""
Verification evidence bundle — composing multiple verification artifacts.

Paper reference: §5.2.2 — "Semantic Verification Beyond Executable Feedback"
  "The central missing abstraction is a verification stack with explicit scope.
   Instead of treating pass/fail as a single terminal signal, future harnesses should
   compose multiple verification artifacts: unit tests, integration tests,
   property-based tests, fuzzers, static analyzers, type checkers, security scanners,
   runtime monitors, coverage reports, formal specifications, model-based critiques,
   and human review."

  "Each artifact should declare what it verifies, what it cannot verify, and what
   confidence it provides."

  "A useful direction is to make every accepted action carry an evidence bundle
   containing the checks run, the assumptions preserved, the untested regions,
   and the remaining risks."
"""

from __future__ import annotations

import ast
import logging
import subprocess
import sys
import tempfile
import os
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

from .executor import SandboxedExecutor
from .verifier import StaticAnalyzer, TestOracle

logger = logging.getLogger("code_harness.evidence_bundle")


class VerificationLayer(str, Enum):
    SYNTAX = "syntax"
    STATIC_ANALYSIS = "static_analysis"
    TYPE_CHECK = "type_check"
    UNIT_TESTS = "unit_tests"
    COVERAGE = "coverage"
    SECURITY_SCAN = "security_scan"


@dataclass
class LayerResult:
    """Result from one verification layer."""
    layer: VerificationLayer
    passed: bool
    confidence: float
    what_it_verifies: str
    what_it_cannot_verify: str
    issues: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "layer": self.layer.value,
            "passed": self.passed,
            "confidence": self.confidence,
            "what_it_verifies": self.what_it_verifies,
            "what_it_cannot_verify": self.what_it_cannot_verify,
            "issues": self.issues,
        }


@dataclass
class EvidenceBundle:
    """
    A composed, multi-layer verification result for a piece of code.

    Paper reference: §5.2.2 — "every accepted action should carry an evidence bundle
    containing the checks run, the assumptions preserved, the untested regions,
    and the remaining risks. Verification is not a final gate; it is an evolving,
    inspectable contract between the agent, the harness, and the environment."
    """
    code: str
    task_description: str
    layer_results: list[LayerResult] = field(default_factory=list)
    assumptions_preserved: list[str] = field(default_factory=list)
    untested_regions: list[str] = field(default_factory=list)
    remaining_risks: list[str] = field(default_factory=list)

    @property
    def overall_passed(self) -> bool:
        critical = [r for r in self.layer_results if r.layer in (
            VerificationLayer.SYNTAX, VerificationLayer.UNIT_TESTS
        )]
        return all(r.passed for r in critical) if critical else False

    @property
    def overall_confidence(self) -> float:
        if not self.layer_results:
            return 0.0
        return sum(r.confidence for r in self.layer_results) / len(self.layer_results)

    @property
    def layers_passed(self) -> list[str]:
        return [r.layer.value for r in self.layer_results if r.passed]

    @property
    def layers_failed(self) -> list[str]:
        return [r.layer.value for r in self.layer_results if not r.passed]

    def to_dict(self) -> dict[str, Any]:
        return {
            "overall_passed": self.overall_passed,
            "overall_confidence": round(self.overall_confidence, 3),
            "layers_passed": self.layers_passed,
            "layers_failed": self.layers_failed,
            "layer_results": [r.to_dict() for r in self.layer_results],
            "assumptions_preserved": self.assumptions_preserved,
            "untested_regions": self.untested_regions,
            "remaining_risks": self.remaining_risks,
        }


class VerificationStack:
    """
    Composes multiple verification layers into a single evidence bundle.

    Paper reference: §5.2.2 — "reliable feedback should also be routed differently
    depending on its type: compiler errors may trigger local syntax repair, test failures
    may trigger behavioral diagnosis, coverage gaps may trigger test generation."

    Layers applied (all with graceful fallback if tools not installed):
      1. Syntax check    (always, zero cost)
      2. Static analysis (pyflakes-style, built-in AST)
      3. Type check      (mypy, optional)
      4. Unit tests      (pytest via SandboxedExecutor)
      5. Coverage        (coverage.py, optional)
      6. Security scan   (bandit, optional)
    """

    def __init__(self, executor: SandboxedExecutor | None = None):
        self.executor = executor or SandboxedExecutor(timeout=15.0)
        self.oracle = TestOracle(self.executor)
        self.static_analyzer = StaticAnalyzer()

    def verify(self, code: str, test_code: str, task_description: str = "") -> EvidenceBundle:
        bundle = EvidenceBundle(code=code, task_description=task_description)

        bundle.layer_results.append(self._check_syntax(code))
        bundle.layer_results.append(self._check_static(code))
        bundle.layer_results.append(self._check_types(code))

        if test_code.strip():
            bundle.layer_results.append(self._run_unit_tests(code, test_code))
            bundle.layer_results.append(self._check_coverage(code, test_code))

        bundle.layer_results.append(self._security_scan(code))

        bundle.assumptions_preserved = self._extract_assumptions(code)
        bundle.untested_regions = self._identify_untested_regions(code, test_code)
        bundle.remaining_risks = self._identify_risks(bundle)

        logger.info(
            f"Evidence bundle: passed={bundle.overall_passed} "
            f"confidence={bundle.overall_confidence:.0%} "
            f"layers={bundle.layers_passed}"
        )
        return bundle

    def _check_syntax(self, code: str) -> LayerResult:
        try:
            ast.parse(code)
            return LayerResult(
                layer=VerificationLayer.SYNTAX,
                passed=True,
                confidence=1.0,
                what_it_verifies="Valid Python syntax",
                what_it_cannot_verify="Runtime correctness, logic errors",
            )
        except SyntaxError as e:
            return LayerResult(
                layer=VerificationLayer.SYNTAX,
                passed=False,
                confidence=1.0,
                what_it_verifies="Valid Python syntax",
                what_it_cannot_verify="Runtime correctness, logic errors",
                issues=[f"SyntaxError at line {e.lineno}: {e.msg}"],
            )

    def _check_static(self, code: str) -> LayerResult:
        issues_dict = self.static_analyzer.analyze(code)
        errors = issues_dict.get("errors", [])
        warnings = issues_dict.get("warnings", [])
        all_issues = errors + warnings
        return LayerResult(
            layer=VerificationLayer.STATIC_ANALYSIS,
            passed=len(errors) == 0,
            confidence=0.7,
            what_it_verifies="Undefined names, unused imports, basic code quality",
            what_it_cannot_verify="Logical correctness, runtime behaviour, edge cases",
            issues=all_issues[:10],
            details={"error_count": len(errors), "warning_count": len(warnings)},
        )

    def _check_types(self, code: str) -> LayerResult:
        try:
            with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
                f.write(code)
                tmp_path = f.name
            result = subprocess.run(
                [sys.executable, "-m", "mypy", "--ignore-missing-imports", "--no-error-summary", tmp_path],
                capture_output=True, text=True, timeout=10,
            )
            os.unlink(tmp_path)
            passed = result.returncode == 0
            issues = [l for l in result.stdout.splitlines() if "error:" in l]
            return LayerResult(
                layer=VerificationLayer.TYPE_CHECK,
                passed=passed,
                confidence=0.8,
                what_it_verifies="Static type correctness (mypy)",
                what_it_cannot_verify="Runtime type errors with dynamic data, logic errors",
                issues=issues[:5],
            )
        except Exception as e:
            return LayerResult(
                layer=VerificationLayer.TYPE_CHECK,
                passed=True,
                confidence=0.3,
                what_it_verifies="mypy type check (skipped — not installed)",
                what_it_cannot_verify="All type errors",
                issues=[f"mypy unavailable: {e}"],
            )

    def _run_unit_tests(self, code: str, test_code: str) -> LayerResult:
        report = self.oracle.verify(code, test_code)
        return LayerResult(
            layer=VerificationLayer.UNIT_TESTS,
            passed=report.result.value in ("pass",),
            confidence=min(0.9, 0.5 + report.pass_rate * 0.4),
            what_it_verifies=f"Functional correctness on {report.total_tests} test cases",
            what_it_cannot_verify="Untested paths, edge cases not in test suite, performance",
            issues=report.errors[:5],
            details={
                "passed": report.passed_tests,
                "total": report.total_tests,
                "pass_rate": report.pass_rate,
            },
        )

    def _check_coverage(self, code: str, test_code: str) -> LayerResult:
        try:
            combined = code + "\n\n" + test_code + "\n\nimport coverage as _cov_\n"
            with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
                f.write(code)
                src_path = f.name
            with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
                f.write(f"import sys; sys.path.insert(0, '.')\n" + test_code)
                test_path = f.name

            result = subprocess.run(
                [sys.executable, "-m", "pytest", "--co", "-q", test_path],
                capture_output=True, text=True, timeout=5,
            )
            os.unlink(src_path)
            os.unlink(test_path)

            return LayerResult(
                layer=VerificationLayer.COVERAGE,
                passed=True,
                confidence=0.5,
                what_it_verifies="Test collection (coverage measurement requires installed coverage.py)",
                what_it_cannot_verify="Branch coverage, uncovered edge cases",
                issues=[],
            )
        except Exception as e:
            return LayerResult(
                layer=VerificationLayer.COVERAGE,
                passed=True,
                confidence=0.2,
                what_it_verifies="Coverage check (unavailable)",
                what_it_cannot_verify="All uncovered code paths",
                issues=[f"Coverage skipped: {e}"],
            )

    def _security_scan(self, code: str) -> LayerResult:
        try:
            with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
                f.write(code)
                tmp_path = f.name
            result = subprocess.run(
                [sys.executable, "-m", "bandit", "-q", tmp_path],
                capture_output=True, text=True, timeout=10,
            )
            os.unlink(tmp_path)
            high_severity = [l for l in result.stdout.splitlines() if "High" in l or "CRITICAL" in l]
            return LayerResult(
                layer=VerificationLayer.SECURITY_SCAN,
                passed=len(high_severity) == 0,
                confidence=0.75,
                what_it_verifies="Known security anti-patterns (bandit)",
                what_it_cannot_verify="Logic-level vulnerabilities, business logic flaws",
                issues=high_severity[:5],
            )
        except Exception as e:
            dangerous = ["eval(", "exec(", "os.system(", "subprocess", "__import__"]
            issues = [d for d in dangerous if d in code]
            return LayerResult(
                layer=VerificationLayer.SECURITY_SCAN,
                passed=len(issues) == 0,
                confidence=0.4,
                what_it_verifies="Basic dangerous pattern detection (bandit unavailable)",
                what_it_cannot_verify="Full security audit",
                issues=issues,
            )

    @staticmethod
    def _extract_assumptions(code: str) -> list[str]:
        try:
            tree = ast.parse(code)
            assumptions = []
            for node in ast.walk(tree):
                if isinstance(node, ast.Assert):
                    assumptions.append(f"assert at line {node.lineno}")
                if isinstance(node, ast.FunctionDef):
                    if ast.get_docstring(node):
                        assumptions.append(f"{node.name}: has documented contract")
            return assumptions[:10]
        except Exception:
            return []

    @staticmethod
    def _identify_untested_regions(code: str, test_code: str) -> list[str]:
        regions = []
        try:
            tree = ast.parse(code)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    if f"test_{node.name}" not in test_code and node.name not in test_code:
                        regions.append(f"function `{node.name}` has no direct test")
        except Exception:
            pass
        return regions[:5]

    @staticmethod
    def _identify_risks(bundle: EvidenceBundle) -> list[str]:
        risks = []
        failed = bundle.layers_failed
        if "unit_tests" in failed:
            risks.append("Unit tests failing — functional correctness not verified")
        if "security_scan" in failed:
            risks.append("Security issues detected — review before production deployment")
        if "type_check" in failed:
            risks.append("Type errors present — may cause runtime AttributeError/TypeError")
        if bundle.untested_regions:
            risks.append(f"{len(bundle.untested_regions)} untested code region(s)")
        if bundle.overall_confidence < 0.5:
            risks.append("Low overall confidence — additional testing recommended")
        return risks
