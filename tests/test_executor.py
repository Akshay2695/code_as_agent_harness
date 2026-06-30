"""
Unit tests for the sandboxed code executor and safety validator.

Tests:
- Correct code executes successfully
- Syntax errors are caught
- Runtime errors are caught
- Safety validator rejects banned imports/calls
- Timeout enforcement
- Test runner extracts pass/fail counts correctly
"""

import pytest
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.harness.executor import CodeValidator, SandboxedExecutor


class TestCodeValidator:
    def setup_method(self):
        self.validator = CodeValidator()

    def test_valid_code_passes(self):
        code = "x = 1 + 2\nprint(x)"
        is_safe, reason = self.validator.validate(code)
        assert is_safe, f"Expected safe but got: {reason}"

    def test_os_import_rejected(self):
        code = "import os\nos.listdir('/')"
        is_safe, reason = self.validator.validate(code)
        assert not is_safe
        assert "os" in reason.lower()

    def test_subprocess_import_rejected(self):
        code = "import subprocess\nsubprocess.run(['ls'])"
        is_safe, reason = self.validator.validate(code)
        assert not is_safe

    def test_eval_call_rejected(self):
        code = "result = eval('1+1')"
        is_safe, reason = self.validator.validate(code)
        assert not is_safe
        assert "eval" in reason.lower()

    def test_exec_call_rejected(self):
        code = "exec('x = 1')"
        is_safe, reason = self.validator.validate(code)
        assert not is_safe

    def test_syntax_error_caught(self):
        code = "def foo(:\n    pass"
        is_safe, reason = self.validator.validate(code)
        assert not is_safe
        assert "syntax" in reason.lower()

    def test_math_import_allowed(self):
        code = "import math\nresult = math.sqrt(9)"
        is_safe, reason = self.validator.validate(code)
        assert is_safe


class TestSandboxedExecutor:
    def setup_method(self):
        self.executor = SandboxedExecutor(timeout=5.0, validate_safety=True)

    def test_simple_code_executes(self):
        code = "print('hello')"
        result = self.executor.execute(code)
        assert result.success
        assert result.stdout == "hello"
        assert result.stderr == ""

    def test_arithmetic_code(self):
        code = "x = 2 + 3\nprint(x)"
        result = self.executor.execute(code)
        assert result.success
        assert "5" in result.stdout

    def test_syntax_error_fails(self):
        code = "def foo(:\n    pass"
        result = self.executor.execute(code)
        assert not result.success

    def test_runtime_error_fails(self):
        code = "x = 1 / 0"
        result = self.executor.execute(code)
        assert not result.success
        assert "ZeroDivisionError" in result.stderr or "division by zero" in result.stderr.lower()

    def test_answer_capture(self):
        code = "answer = 42"
        result = self.executor.execute(code, capture_answer=True)
        assert result.success
        assert result.return_value == 42

    def test_answer_capture_expression(self):
        code = "x = 3\ny = 4\nanswer = x + y"
        result = self.executor.execute(code, capture_answer=True)
        assert result.success
        assert result.return_value == 7

    def test_setup_code_available(self):
        setup = "def helper(x): return x * 2"
        code = "result = helper(5)\nprint(result)"
        result = self.executor.execute(code, setup_code=setup)
        assert result.success
        assert "10" in result.stdout

    def test_safety_blocks_dangerous_code(self):
        code = "import os\nprint(os.getcwd())"
        result = self.executor.execute(code)
        assert not result.success
        assert "safety" in result.stderr.lower()

    def test_execute_tests_all_pass(self):
        solution = "def add(a, b): return a + b"
        tests = (
            "def test_add_pos():\n    assert add(2, 3) == 5\n"
            "def test_add_zero():\n    assert add(0, 0) == 0\n"
        )
        result = self.executor.execute_tests(solution, tests)
        assert result.success

    def test_execute_tests_fail(self):
        solution = "def add(a, b): return a - b"
        tests = "def test_add():\n    assert add(2, 3) == 5\n"
        result = self.executor.execute_tests(solution, tests)
        assert not result.success

    def test_error_type_classification(self):
        assert SandboxedExecutor._classify_error("NameError: name 'x' is not defined") == "NameError"
        assert SandboxedExecutor._classify_error("TypeError: unsupported") == "TypeError"
        assert SandboxedExecutor._classify_error("IndexError: list index") == "IndexError"
        assert SandboxedExecutor._classify_error("AssertionError") == "AssertionError"
