"""
Multi-tier permission model and HITL (Human-in-the-Loop) governance gate.

Paper reference: §3.4.3 — "Execution must also be permissioned. A multi-tier model
separates low-risk observation from high-risk action:
  - read-only tier: repository browsing, retrieval, static inspection, log analysis
  - sandbox-edit tier: local patching, test execution, temporary dependency installation
  - full-access tier: network access, credentials, deployment commands, package publishing,
    destructive filesystem ops, or Git history mutation."

Paper reference: §5.2.5 — "Future harnesses need explicit governance mechanisms that
mediate between model intent and environmental action... Actions in the final tier should
be guarded by mandatory human-in-the-loop (HITL) gates because their consequences can
extend beyond the sandbox."

"Each approval, rejection, policy exception, or reviewer correction should update the
harness's permission rules, escalation policy, verification criteria, and future memory
retrieval. High-stakes approvals should be auditable state transitions."
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable

logger = logging.getLogger("code_harness.permissions")


class PermissionTier(str, Enum):
    """
    Three-tier permission model from §3.4.3.

    READ_ONLY     — safe, non-mutating: file reads, log inspection, static analysis
    SANDBOX_EDIT  — bounded mutation: local code edits, test execution, sandboxed deps
    FULL_ACCESS   — consequential: network, credentials, deployment, production writes
    """
    READ_ONLY = "read_only"
    SANDBOX_EDIT = "sandbox_edit"
    FULL_ACCESS = "full_access"


class HITLDecision(str, Enum):
    APPROVED = "approved"
    REJECTED = "rejected"
    ESCALATED = "escalated"
    PENDING = "pending"


@dataclass
class ActionRequest:
    """
    A proposed agent action to be evaluated against the permission model.

    Paper reference: §5.2.5 — "each action should declare its read set, write set,
    assumptions, version dependencies, verifier obligations, and conflict policy."
    """
    action_id: str
    action_type: str
    description: str
    tier_required: PermissionTier
    agent_id: str
    arguments: dict[str, Any] = field(default_factory=dict)
    read_set: list[str] = field(default_factory=list)
    write_set: list[str] = field(default_factory=list)
    assumptions: list[str] = field(default_factory=list)
    is_reversible: bool = True
    risk_reason: str = ""
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))


@dataclass
class AuditEntry:
    """
    Immutable audit log entry for every permission decision.

    Paper reference: §5.2.5 — "high-stakes approvals should be auditable state transitions:
    what action was proposed, what evidence was shown, what risks were surfaced,
    who approved or rejected it, and what responsibility boundary changed afterward."
    """
    action_id: str
    action_type: str
    tier_required: str
    agent_id: str
    decision: HITLDecision
    decided_by: str
    reason: str
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
    risk_surfaced: str = ""
    rollback_available: bool = True

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "action_type": self.action_type,
            "tier_required": self.tier_required,
            "agent_id": self.agent_id,
            "decision": self.decision.value,
            "decided_by": self.decided_by,
            "reason": self.reason,
            "timestamp": self.timestamp,
            "risk_surfaced": self.risk_surfaced,
            "rollback_available": self.rollback_available,
        }


class HITLGate:
    """
    Human-in-the-Loop governance gate for full-access tier actions.

    Paper reference: §5.2.5 — "when an agent requests credentials, modifies
    security-critical code, accesses user data, deploys a service, issues financial
    or medical recommendations, or controls physical equipment, the harness should
    be able to override the base model and suspend autonomy until a human decision
    is made."

    In production this integrates with Slack/PagerDuty/email. In this implementation
    it supports:
    - auto-approve mode (CI/dev)
    - CLI interactive mode (local testing)
    - callback hook (for integration with external approval systems)
    """

    def __init__(
        self,
        mode: str = "interactive",
        auto_approve_tiers: set[PermissionTier] | None = None,
        approval_callback: Callable[[ActionRequest], HITLDecision] | None = None,
        audit_log_path: str | None = None,
    ):
        self.mode = mode
        self.auto_approve_tiers = auto_approve_tiers or {
            PermissionTier.READ_ONLY,
            PermissionTier.SANDBOX_EDIT,
        }
        self.approval_callback = approval_callback
        self.audit_log_path = audit_log_path or os.environ.get("HARNESS_AUDIT_LOG", "logs/audit.jsonl")
        self._audit_log: list[AuditEntry] = []
        self._lock = threading.Lock()

    def request_approval(self, action: ActionRequest) -> HITLDecision:
        """
        Evaluate an action against the permission model and return a decision.
        Auto-approves lower tiers; gates full-access tier via HITL.
        """
        if action.tier_required in self.auto_approve_tiers:
            decision = HITLDecision.APPROVED
            decided_by = "auto"
            reason = f"Tier {action.tier_required.value} is within auto-approve policy"
        elif self.mode == "auto_approve_all":
            decision = HITLDecision.APPROVED
            decided_by = "auto_approve_all"
            reason = "Auto-approve-all mode active (CI/dev)"
        elif self.approval_callback:
            decision = self.approval_callback(action)
            decided_by = "callback"
            reason = "External callback approval"
        elif self.mode == "interactive":
            decision = self._interactive_prompt(action)
            decided_by = "human"
            reason = "Interactive HITL approval"
        else:
            decision = HITLDecision.REJECTED
            decided_by = "policy"
            reason = "Full-access tier action rejected: no HITL handler configured"

        entry = AuditEntry(
            action_id=action.action_id,
            action_type=action.action_type,
            tier_required=action.tier_required.value,
            agent_id=action.agent_id,
            decision=decision,
            decided_by=decided_by,
            reason=reason,
            risk_surfaced=action.risk_reason,
            rollback_available=action.is_reversible,
        )
        self._record_audit(entry)

        log_level = logging.WARNING if decision != HITLDecision.APPROVED else logging.INFO
        logger.log(log_level, f"[HITL] {action.action_type} [{action.tier_required.value}] → {decision.value} by {decided_by}")

        return decision

    def _interactive_prompt(self, action: ActionRequest) -> HITLDecision:
        """CLI prompt for local interactive mode."""
        print("\n" + "=" * 60)
        print("⚠️  HITL GATE — Human Approval Required")
        print("=" * 60)
        print(f"  Action    : {action.action_type}")
        print(f"  Agent     : {action.agent_id}")
        print(f"  Tier      : {action.tier_required.value}")
        print(f"  Reversible: {action.is_reversible}")
        print(f"  Description: {action.description}")
        if action.risk_reason:
            print(f"  Risk      : {action.risk_reason}")
        if action.write_set:
            print(f"  Writes    : {action.write_set}")
        if action.arguments:
            print(f"  Arguments : {json.dumps(action.arguments, indent=4)[:300]}")
        print("=" * 60)
        try:
            choice = input("Approve? [y/n/e(scalate)]: ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return HITLDecision.REJECTED
        if choice == "y":
            return HITLDecision.APPROVED
        elif choice == "e":
            return HITLDecision.ESCALATED
        return HITLDecision.REJECTED

    def _record_audit(self, entry: AuditEntry) -> None:
        with self._lock:
            self._audit_log.append(entry)
        try:
            os.makedirs(os.path.dirname(self.audit_log_path), exist_ok=True)
            with open(self.audit_log_path, "a") as f:
                f.write(json.dumps(entry.to_dict()) + "\n")
        except Exception as e:
            logger.warning(f"Could not write audit log: {e}")

    def get_audit_log(self) -> list[dict[str, Any]]:
        with self._lock:
            return [e.to_dict() for e in self._audit_log]

    def get_audit_summary(self) -> dict[str, Any]:
        with self._lock:
            log = list(self._audit_log)
        total = len(log)
        if total == 0:
            return {"total": 0}
        decisions = {d.value: sum(1 for e in log if e.decision == d) for d in HITLDecision}
        full_access = sum(1 for e in log if e.tier_required == PermissionTier.FULL_ACCESS.value)
        return {
            "total": total,
            "decisions": decisions,
            "full_access_requests": full_access,
            "approval_rate": decisions.get("approved", 0) / total,
        }


class PermissionGuard:
    """
    Wraps any callable (tool, action, agent method) with tier-gated permission checking.

    Paper reference: §3.4.3 — "Gateway and policy layers provide the production counterpart:
    systems for model routing, tool registration, proxy-level logging, centralized guardrails,
    security automation, and falsifiable approval evidence keep governance outside the prompt."
    """

    TOOL_TIER_MAP: dict[str, PermissionTier] = {
        "python_executor": PermissionTier.SANDBOX_EDIT,
        "test_runner": PermissionTier.SANDBOX_EDIT,
        "syntax_check": PermissionTier.READ_ONLY,
        "file_reader": PermissionTier.READ_ONLY,
        "search": PermissionTier.READ_ONLY,
        "git_commit": PermissionTier.FULL_ACCESS,
        "git_push": PermissionTier.FULL_ACCESS,
        "deploy": PermissionTier.FULL_ACCESS,
        "network_request": PermissionTier.FULL_ACCESS,
        "credential_access": PermissionTier.FULL_ACCESS,
        "package_publish": PermissionTier.FULL_ACCESS,
        "db_write": PermissionTier.FULL_ACCESS,
    }

    def __init__(self, hitl_gate: HITLGate, agent_id: str = "harness"):
        self.hitl_gate = hitl_gate
        self.agent_id = agent_id

    def check(
        self,
        action_type: str,
        description: str,
        arguments: dict[str, Any] | None = None,
        write_set: list[str] | None = None,
        risk_reason: str = "",
        is_reversible: bool = True,
    ) -> bool:
        """Return True if action is approved, False if rejected/escalated."""
        import uuid
        tier = self.TOOL_TIER_MAP.get(action_type, PermissionTier.SANDBOX_EDIT)
        req = ActionRequest(
            action_id=str(uuid.uuid4())[:8],
            action_type=action_type,
            description=description,
            tier_required=tier,
            agent_id=self.agent_id,
            arguments=arguments or {},
            write_set=write_set or [],
            risk_reason=risk_reason,
            is_reversible=is_reversible,
        )
        decision = self.hitl_gate.request_approval(req)
        return decision == HITLDecision.APPROVED
