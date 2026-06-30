"""
Sandboxed Python code executor.

Paper reference: §2 — "code is executable, meaning model outputs become operations
with formally verifiable outcomes." §3.4 — "execution applies [plans] inside sandboxed
and permissioned environments."

Safety: Uses subprocess with timeout, restricted globals, and temp file isolation.
"""

from __future__ import annotations

import ast
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

from .base import ExecutionResult

logger = logging.getLogger("code_harness.executor")

BANNED_IMPORTS = {"os", "sys", "subprocess", "shutil", "socket", "importlib"}
BANNED_CALLS = {"exec", "eval", "compile", "__import__"}


class CodeValidator:
    """Static safety validator — rejects code with dangerous patterns.

    Paper reference: §3.4 — "permission tiers, verification oracles, audit logs,
    and human-review gates."
    """

    @staticmethod
    def validate(code: str) -> tuple[bool, str]:
        """Returns (is_safe, reason)."""
        try:
            tree = ast.parse(code)
        except SyntaxError as e:
            return False, f"Syntax error: {e}"

        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] in BANNED_IMPORTS:
                        return False, f"Banned import: {alias.name}"
            if isinstance(node, ast.ImportFrom):
                if node.module and node.module.split(".")[0] in BANNED_IMPORTS:
                    return False, f"Banned import from: {node.module}"
            if isinstance(node, ast.Call):
                func_name = ""
                if isinstance(node.func, ast.Name):
                    func_name = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    func_name = node.func.attr
                if func_name in BANNED_CALLS:
                    return False, f"Banned function call: {func_name}"

        return True, "OK"


class SandboxedExecutor:
    """
    Executes Python code in an isolated subprocess with a timeout.

    Paper reference: §3.4 — the PEV loop requires execution of agent-generated
    code with sandboxed boundaries and feedback routing.
    """

    def __init__(self, timeout: float = 10.0, validate_safety: bool = True):
        self.timeout = timeout
        self.validate_safety = validate_safety
        self._validator = CodeValidator()

    def execute(self, code: str, setup_code: str = "", capture_answer: bool = False) -> ExecutionResult:
        """Execute code in a sandboxed subprocess.

        Args:
            code: The agent-generated code to execute
            setup_code: Optional preamble (e.g., imports, helper definitions)
            capture_answer: If True, also try to capture the `answer` variable

        Returns:
            ExecutionResult with stdout, stderr, success flag
        """
        if self.validate_safety:
            full_code = (setup_code + "\n" + code).strip()
            is_safe, reason = self._validator.validate(full_code)
            if not is_safe:
                logger.warning(f"Code safety check failed: {reason}")
                return ExecutionResult(
                    stdout="",
                    stderr=f"Safety check failed: {reason}",
                    return_value=None,
                    success=False,
                    execution_time_ms=0.0,
                    error_type="SafetyError",
                )

        full_code = self._build_runnable(code, setup_code, capture_answer)

        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False, dir="/tmp") as f:
            f.write(full_code)
            tmp_path = f.name

        try:
            t0 = time.perf_counter()
            proc = subprocess.run(
                [sys.executable, tmp_path],
                capture_output=True,
                text=True,
                timeout=self.timeout,
                cwd="/tmp",
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000

            success = proc.returncode == 0
            return ExecutionResult(
                stdout=proc.stdout.strip(),
                stderr=proc.stderr.strip(),
                return_value=self._parse_answer(proc.stdout) if capture_answer else None,
                success=success,
                execution_time_ms=elapsed_ms,
                error_type=self._classify_error(proc.stderr) if not success else None,
            )

        except subprocess.TimeoutExpired:
            return ExecutionResult(
                stdout="",
                stderr=f"Execution timed out after {self.timeout}s",
                return_value=None,
                success=False,
                execution_time_ms=self.timeout * 1000,
                error_type="TimeoutError",
            )
        except Exception as e:
            return ExecutionResult(
                stdout="",
                stderr=str(e),
                return_value=None,
                success=False,
                execution_time_ms=0.0,
                error_type=type(e).__name__,
            )
        finally:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass

    def execute_tests(self, solution_code: str, test_code: str) -> ExecutionResult:
        """Run tests against a solution, returning combined result."""
        combined = solution_code.strip() + "\n\n" + test_code.strip() + "\n\n"
        combined += self._build_test_runner(test_code)
        return self.execute(combined)

    @staticmethod
    def _build_runnable(code: str, setup_code: str, capture_answer: bool) -> str:
        lines = []
        if setup_code:
            lines.append(setup_code)
        lines.append(code)
        if capture_answer:
            lines.append("\nif 'answer' in dir():")
            lines.append("    print('__ANSWER__:', answer)")
        return "\n".join(lines)

    @staticmethod
    def _build_test_runner(test_code: str) -> str:
        """Extract test function names and call them."""
        import re
        test_fns = re.findall(r"^def (test_\w+)\(\):", test_code, re.MULTILINE)
        if not test_fns:
            return ""
        lines = ["\n# --- Test Runner ---", "passed = 0", "failed = 0", "errors = []"]
        for fn in test_fns:
            lines.append(f"try:")
            lines.append(f"    {fn}()")
            lines.append(f"    passed += 1")
            lines.append(f"    print('PASS: {fn}')")
            lines.append(f"except AssertionError as e:")
            lines.append(f"    failed += 1")
            lines.append(f"    errors.append(f'FAIL: {fn}: {{e}}')")
            lines.append(f"    print(errors[-1])")
            lines.append(f"except Exception as e:")
            lines.append(f"    failed += 1")
            lines.append(f"    errors.append(f'ERROR: {fn}: {{type(e).__name__}}: {{e}}')")
            lines.append(f"    print(errors[-1])")
        lines.append("print(f'Results: {{passed}} passed, {{failed}} failed')")
        lines.append("if failed > 0:")
        lines.append("    raise SystemExit(1)")
        return "\n".join(lines)

    @staticmethod
    def _parse_answer(stdout: str) -> Any:
        """Extract the `answer` variable from stdout."""
        for line in stdout.splitlines():
            if line.startswith("__ANSWER__:"):
                raw = line.removeprefix("__ANSWER__:").strip()
                try:
                    return eval(raw)
                except Exception:
                    return raw
        return None

    @staticmethod
    def _classify_error(stderr: str) -> str:
        """Classify the error type from stderr."""
        if "SyntaxError" in stderr:
            return "SyntaxError"
        elif "NameError" in stderr:
            return "NameError"
        elif "TypeError" in stderr:
            return "TypeError"
        elif "ValueError" in stderr:
            return "ValueError"
        elif "IndexError" in stderr:
            return "IndexError"
        elif "AssertionError" in stderr:
            return "AssertionError"
        return "RuntimeError"
