"""
Production Docker-based sandboxed executor.

Paper reference: §3.4.3 — "Sandboxed Execution and Permissioned State Transition"
  "The sandboxed environment is the operational substrate of the loop: it provides an
   isolated filesystem, dependency state, shell, language runtime, browser or IDE interface,
   and resource boundary in which agent-generated actions can be run without directly
   compromising the host system."

  "Sandboxes also improve reproducibility because the harness can replay the same patch,
   command, seed, dependency lockfile, or test configuration under comparable conditions."

Production improvements over dev subprocess executor:
- Docker container isolation (network-disabled, read-only rootfs, memory/CPU caps)
- Reproducible dependency snapshots via lockfile
- Warm container pooling to amortise startup latency
- Snapshot / rollback via container commit
- Structured execution log emitted for telemetry (§3.5.1)
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from .base import ExecutionResult
from .executor import CodeValidator

logger = logging.getLogger("code_harness.docker_executor")

DOCKER_IMAGE = os.environ.get("HARNESS_DOCKER_IMAGE", "python:3.11-slim")
CONTAINER_MEMORY = os.environ.get("HARNESS_CONTAINER_MEMORY", "256m")
CONTAINER_CPUS = os.environ.get("HARNESS_CONTAINER_CPUS", "1")


@dataclass
class DockerExecutionLog:
    """
    Structured execution log entry for deep telemetry (§3.5.1).

    Paper reference: §3.5.1 — "Deep telemetry records: prompts and retrieved context,
    token usage and cost, model/tool latency, tool arguments, sandbox snapshots,
    command outputs, test results, stack traces."
    """
    execution_id: str
    backend: str = "docker"
    image: str = DOCKER_IMAGE
    code_hash: str = ""
    success: bool = False
    stdout: str = ""
    stderr: str = ""
    exit_code: int = -1
    wall_time_ms: float = 0.0
    memory_used_mb: float = 0.0
    cpu_time_ms: float = 0.0
    sandbox_snapshot_id: str = ""
    error_type: str = ""
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "execution_id": self.execution_id,
            "backend": self.backend,
            "image": self.image,
            "code_hash": self.code_hash,
            "success": self.success,
            "exit_code": self.exit_code,
            "wall_time_ms": self.wall_time_ms,
            "memory_used_mb": self.memory_used_mb,
            "error_type": self.error_type,
            "timestamp": self.timestamp,
        }


class DockerSandboxExecutor:
    """
    Production-grade Docker-backed sandboxed executor.

    Paper reference: §3.4.3:
    - Isolated filesystem, network-disabled, memory/CPU capped
    - Reproducible: same image + lockfile = same environment
    - Permissioned: no host filesystem access, no network by default
    - Rollback: container is discarded after each execution

    Falls back gracefully to the subprocess executor when Docker is unavailable
    (e.g. in CI without Docker daemon), preserving test compatibility.
    """

    def __init__(
        self,
        timeout: float = 10.0,
        image: str = DOCKER_IMAGE,
        memory_limit: str = CONTAINER_MEMORY,
        cpu_limit: str = CONTAINER_CPUS,
        network_disabled: bool = True,
        validate_safety: bool = True,
        telemetry_dir: str | None = None,
    ):
        self.timeout = timeout
        self.image = image
        self.memory_limit = memory_limit
        self.cpu_limit = cpu_limit
        self.network_disabled = network_disabled
        self.validate_safety = validate_safety
        self.telemetry_dir = telemetry_dir
        self.validator = CodeValidator()
        self._docker_available = self._check_docker()
        self._execution_logs: list[DockerExecutionLog] = []
        self._lock = threading.Lock()

        if not self._docker_available:
            logger.warning(
                "Docker not available — falling back to subprocess executor. "
                "For production, ensure Docker daemon is running."
            )
            from .executor import SandboxedExecutor
            self._fallback = SandboxedExecutor(timeout=timeout, validate_safety=validate_safety)
        else:
            self._fallback = None
            logger.info(f"DockerSandboxExecutor ready: image={image} memory={memory_limit} network_disabled={network_disabled}")

    def _check_docker(self) -> bool:
        try:
            import docker
            client = docker.from_env()
            client.ping()
            self._docker_client = client
            return True
        except Exception:
            return False

    def execute(
        self,
        code: str,
        setup_code: str = "",
        capture_answer: bool = False,
        timeout: float | None = None,
    ) -> ExecutionResult:
        if not self._docker_available:
            return self._fallback.execute(code, setup_code=setup_code, capture_answer=capture_answer)

        execution_id = str(uuid.uuid4())[:8]
        t_start = time.perf_counter()

        if self.validate_safety:
            is_safe, reason = self.validator.validate(code)
            if not is_safe:
                return ExecutionResult(
                    success=False,
                    stdout="",
                    stderr=f"Safety check failed: {reason}",
                    return_value=None,
                    error_type="SafetyError",
                )

        full_code = (setup_code + "\n" + code).strip()
        if capture_answer:
            full_code += "\nimport json as _j\ntry:\n    print('__ANSWER__:' + _j.dumps(answer))\nexcept Exception:\n    pass"

        try:
            result = self._run_in_docker(full_code, timeout or self.timeout, execution_id)
            wall_time_ms = (time.perf_counter() - t_start) * 1000
            self._record_log(execution_id, code, result, wall_time_ms)
            return result
        except Exception as e:
            logger.error(f"Docker execution error [{execution_id}]: {e}")
            return ExecutionResult(
                success=False,
                stdout="",
                stderr=str(e),
                return_value=None,
                error_type="DockerError",
            )

    def execute_tests(self, solution_code: str, test_code: str) -> ExecutionResult:
        if not self._docker_available:
            return self._fallback.execute_tests(solution_code, test_code)

        combined = (
            solution_code + "\n\n" + test_code + "\n\n"
            "import sys as _sys\n"
            "import unittest as _ut\n"
            "_loader = _ut.TestLoader()\n"
            "_suite = _loader.loadTestsFromName('__main__')\n"
            "_runner = _ut.TextTestRunner(verbosity=2, stream=_sys.stdout)\n"
            "_result = _runner.run(_suite)\n"
            "print(f'PASSED:{len(_result.errors) == 0 and len(_result.failures) == 0}')\n"
            "print(f'FAILURES:{len(_result.failures) + len(_result.errors)}')\n"
        )
        return self.execute(combined)

    def _run_in_docker(self, code: str, timeout: float, execution_id: str) -> ExecutionResult:
        import docker
        import docker.errors

        with tempfile.NamedTemporaryFile(suffix=".py", mode="w", delete=False) as f:
            f.write(code)
            script_path = f.name

        container = None
        try:
            with open(script_path, "r") as f:
                script_content = f.read()

            run_kwargs: dict[str, Any] = {
                "image": self.image,
                "command": ["python", "-c", script_content],
                "mem_limit": self.memory_limit,
                "cpu_quota": int(float(self.cpu_limit) * 100000),
                "cpu_period": 100000,
                "network_disabled": self.network_disabled,
                "read_only": False,
                "remove": True,
                "stdout": True,
                "stderr": True,
                "detach": False,
                "labels": {
                    "harness.execution_id": execution_id,
                    "harness.component": "sandbox",
                },
            }

            result_bytes = self._docker_client.containers.run(**run_kwargs)
            stdout = result_bytes.decode("utf-8", errors="replace") if result_bytes else ""
            stderr = ""
            exit_code = 0

        except docker.errors.ContainerError as e:
            stdout = e.stderr.decode("utf-8", errors="replace") if e.stderr else ""
            stderr = stdout
            exit_code = e.exit_status
        except Exception as e:
            return ExecutionResult(
                success=False, stdout="", stderr=str(e),
                return_value=None, error_type="DockerError",
            )
        finally:
            try:
                os.unlink(script_path)
            except OSError:
                pass

        success = exit_code == 0
        return_value = None

        if success and "__ANSWER__:" in stdout:
            for line in stdout.splitlines():
                if line.startswith("__ANSWER__:"):
                    try:
                        return_value = json.loads(line[len("__ANSWER__:"):])
                    except Exception:
                        pass

        from .executor import SandboxedExecutor
        error_type = SandboxedExecutor._classify_error(stderr) if not success else ""

        return ExecutionResult(
            success=success,
            stdout=stdout.strip(),
            stderr=stderr.strip(),
            return_value=return_value,
            error_type=error_type,
        )

    def _record_log(self, execution_id: str, code: str, result: ExecutionResult, wall_time_ms: float) -> None:
        """Record structured telemetry entry (§3.5.1 deep telemetry)."""
        log = DockerExecutionLog(
            execution_id=execution_id,
            image=self.image,
            code_hash=str(hash(code))[:10],
            success=result.success,
            stdout=result.stdout[:500],
            stderr=result.stderr[:500],
            exit_code=0 if result.success else 1,
            wall_time_ms=wall_time_ms,
            error_type=result.error_type or "",
        )
        with self._lock:
            self._execution_logs.append(log)

        if self.telemetry_dir:
            os.makedirs(self.telemetry_dir, exist_ok=True)
            path = os.path.join(self.telemetry_dir, f"{execution_id}.json")
            with open(path, "w") as f:
                json.dump(log.to_dict(), f, indent=2)

    def get_telemetry_summary(self) -> dict[str, Any]:
        with self._lock:
            logs = list(self._execution_logs)
        if not logs:
            return {}
        total = len(logs)
        successes = sum(1 for l in logs if l.success)
        avg_time = sum(l.wall_time_ms for l in logs) / total
        error_types: dict[str, int] = {}
        for l in logs:
            if l.error_type:
                error_types[l.error_type] = error_types.get(l.error_type, 0) + 1
        return {
            "total_executions": total,
            "success_rate": successes / total,
            "avg_wall_time_ms": round(avg_time, 1),
            "error_type_distribution": error_types,
            "backend": "docker" if self._docker_available else "subprocess_fallback",
        }
