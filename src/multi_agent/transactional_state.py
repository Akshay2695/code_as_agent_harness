"""
Transactional shared program state for multi-agent harness.

Paper reference: §5.2.4 — "Transactional Shared Program State and Semantic Conflict Resolution"
  "The missing abstraction is transactional shared program state. Agents should not merely
   append messages to a common log; each action should declare its read set, write set,
   assumptions, version dependencies, verifier obligations, and conflict policy."

  "Conflicts should be detected not only at the level of file diffs, but also at the
   level of plans, tests, retrieved evidence, permissions, memory entries, and latent
   user requirements."

  "Future harnesses need conflict-resolution mechanisms that are semantic rather than
   purely textual, including semantic merge, rollback, dependency-aware locking,
   belief-state reconciliation, conflict explanation, and re-verification after merge."
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger("code_harness.transactional_state")


class ConflictPolicy(str, Enum):
    LAST_WRITE_WINS = "last_write_wins"
    FIRST_WRITE_WINS = "first_write_wins"
    REQUIRE_MERGE = "require_merge"
    REJECT_CONFLICT = "reject_conflict"


class ConflictType(str, Enum):
    VERSION_CONFLICT = "version_conflict"
    ASSUMPTION_CONFLICT = "assumption_conflict"
    WRITE_WRITE_CONFLICT = "write_write_conflict"
    STALE_READ = "stale_read"


@dataclass
class WriteIntent:
    """
    Declares what an agent intends to write before executing.

    Paper reference: §5.2.4 — "each action should declare its read set, write set,
    assumptions, version dependencies, verifier obligations, and conflict policy."
    """
    agent_id: str
    artifact_id: str
    new_content: str
    read_version: int
    assumptions: list[str] = field(default_factory=list)
    conflict_policy: ConflictPolicy = ConflictPolicy.LAST_WRITE_WINS
    verifier_obligations: list[str] = field(default_factory=list)


@dataclass
class Conflict:
    """Describes a detected semantic conflict between two writes."""
    conflict_id: str = field(default_factory=lambda: str(uuid.uuid4())[:8])
    conflict_type: ConflictType = ConflictType.VERSION_CONFLICT
    artifact_id: str = ""
    agent_a: str = ""
    agent_b: str = ""
    description: str = ""
    resolution: str = ""
    resolved: bool = False
    timestamp: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "conflict_id": self.conflict_id,
            "type": self.conflict_type.value,
            "artifact_id": self.artifact_id,
            "agent_a": self.agent_a,
            "agent_b": self.agent_b,
            "description": self.description,
            "resolution": self.resolution,
            "resolved": self.resolved,
        }


@dataclass
class VersionedArtifact:
    """
    A versioned, transactional code artifact with full history.

    Paper reference: §5.2.4 — "Classical version control, databases, CRDTs, and build
    systems provide useful analogies, but agentic systems add conflicts that conventional
    tools do not see: incompatible plans, stale memories, duplicated subtasks, inconsistent
    tool authority, and divergent interpretations of the user's goal."
    """
    artifact_id: str
    artifact_type: str
    author: str
    content: str
    version: int = 1
    content_hash: str = ""
    assumptions: list[str] = field(default_factory=list)
    verifier_obligations: list[str] = field(default_factory=list)
    history: list[dict[str, Any]] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
    approved: bool = False
    approved_by: str = ""

    def __post_init__(self):
        self.content_hash = self._hash(self.content)

    @staticmethod
    def _hash(content: str) -> str:
        return hashlib.sha256(content.encode()).hexdigest()[:12]

    def commit(self, new_content: str, author: str, assumptions: list[str] | None = None) -> None:
        self.history.append({
            "version": self.version,
            "author": self.author,
            "content_hash": self.content_hash,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        })
        self.content = new_content
        self.content_hash = self._hash(new_content)
        self.author = author
        self.version += 1
        self.assumptions = assumptions or self.assumptions
        self.approved = False
        self.approved_by = ""

    def rollback(self) -> bool:
        """Roll back to previous version from history."""
        if not self.history:
            return False
        prev = self.history.pop()
        self.version = prev["version"]
        self.author = prev["author"]
        self.content_hash = prev["content_hash"]
        logger.info(f"Rolled back {self.artifact_id} to v{self.version}")
        return True


class TransactionalHarnessState:
    """
    Production multi-agent shared state with transactional semantics.

    Upgrades over basic SharedHarnessState:
    - Write intents with declared read/write sets
    - Version-based conflict detection
    - Assumption-level conflict detection
    - Rollback on conflict (configurable policy)
    - Full conflict log for audit

    Paper reference: §5.2.4 — "synchronization alone does not provide transactional
    semantics or assumption-level consistency: these mechanisms often synchronize
    artifacts but not assumptions."
    """

    def __init__(self, default_conflict_policy: ConflictPolicy = ConflictPolicy.LAST_WRITE_WINS):
        self._artifacts: dict[str, VersionedArtifact] = {}
        self._conflicts: list[Conflict] = []
        self._messages: list[dict[str, Any]] = []
        self._pending_intents: dict[str, WriteIntent] = {}
        self._lock = threading.RLock()
        self.default_conflict_policy = default_conflict_policy

    def declare_intent(self, intent: WriteIntent) -> str:
        """
        Agent declares intent to write before executing.
        Returns an intent_id for use in commit_intent().

        Paper reference: §5.2.4 — "each action should declare its read set, write set,
        assumptions, version dependencies, verifier obligations, and conflict policy."
        """
        intent_id = str(uuid.uuid4())[:8]
        with self._lock:
            existing = self._artifacts.get(intent.artifact_id)
            if existing and existing.version != intent.read_version:
                conflict = Conflict(
                    conflict_type=ConflictType.STALE_READ,
                    artifact_id=intent.artifact_id,
                    agent_a=intent.agent_id,
                    agent_b=existing.author,
                    description=(
                        f"Agent {intent.agent_id} read v{intent.read_version} "
                        f"but current is v{existing.version}"
                    ),
                )
                self._conflicts.append(conflict)
                logger.warning(f"[TxState] Stale read detected: {conflict.description}")

                if intent.conflict_policy == ConflictPolicy.REJECT_CONFLICT:
                    raise RuntimeError(f"Stale read conflict on {intent.artifact_id}: {conflict.description}")

            self._pending_intents[intent_id] = intent
        return intent_id

    def commit_intent(self, intent_id: str) -> VersionedArtifact:
        """
        Execute a previously declared write intent.
        Detects and resolves write-write conflicts.
        """
        with self._lock:
            intent = self._pending_intents.pop(intent_id, None)
            if not intent:
                raise KeyError(f"No pending intent with id {intent_id}")

            existing = self._artifacts.get(intent.artifact_id)

            if existing:
                conflict = self._detect_conflict(existing, intent)
                if conflict:
                    self._conflicts.append(conflict)
                    resolution = self._resolve_conflict(existing, intent, conflict)
                    if resolution == "reject":
                        raise RuntimeError(f"Conflict rejected: {conflict.description}")
                    elif resolution == "rollback":
                        existing.rollback()
                        return existing

                existing.commit(
                    intent.new_content,
                    intent.agent_id,
                    assumptions=intent.assumptions,
                )
                existing.verifier_obligations = intent.verifier_obligations
                artifact = existing
            else:
                artifact = VersionedArtifact(
                    artifact_id=intent.artifact_id,
                    artifact_type="code",
                    author=intent.agent_id,
                    content=intent.new_content,
                    assumptions=intent.assumptions,
                    verifier_obligations=intent.verifier_obligations,
                )
                self._artifacts[intent.artifact_id] = artifact

            logger.info(f"[TxState] Committed {intent.artifact_id} v{artifact.version} by {intent.agent_id}")
            return artifact

    def write(
        self,
        artifact_id: str,
        content: str,
        author: str,
        artifact_type: str = "code",
        assumptions: list[str] | None = None,
    ) -> VersionedArtifact:
        """Convenience: declare + commit in one step."""
        with self._lock:
            existing = self._artifacts.get(artifact_id)
            read_version = existing.version if existing else 0

        intent = WriteIntent(
            agent_id=author,
            artifact_id=artifact_id,
            new_content=content,
            read_version=read_version,
            assumptions=assumptions or [],
            conflict_policy=self.default_conflict_policy,
        )
        intent_id = self.declare_intent(intent)
        return self.commit_intent(intent_id)

    def read(self, artifact_id: str) -> VersionedArtifact | None:
        with self._lock:
            return self._artifacts.get(artifact_id)

    def approve(self, artifact_id: str, reviewer: str) -> None:
        with self._lock:
            art = self._artifacts.get(artifact_id)
            if art:
                art.approved = True
                art.approved_by = reviewer
                logger.info(f"[TxState] {artifact_id} v{art.version} approved by {reviewer}")

    def get_approved(self, artifact_type: str = "code") -> VersionedArtifact | None:
        with self._lock:
            candidates = [
                a for a in self._artifacts.values()
                if a.approved and a.artifact_type == artifact_type
            ]
            return max(candidates, key=lambda a: a.version) if candidates else None

    def broadcast(self, sender: str, message: str, metadata: dict | None = None) -> None:
        with self._lock:
            self._messages.append({
                "sender": sender, "message": message,
                "metadata": metadata or {},
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            })

    def get_messages(self, since: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return self._messages[since:]

    def get_conflicts(self) -> list[dict[str, Any]]:
        with self._lock:
            return [c.to_dict() for c in self._conflicts]

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_artifacts": len(self._artifacts),
                "total_messages": len(self._messages),
                "total_conflicts": len(self._conflicts),
                "pending_intents": len(self._pending_intents),
                "approved_artifacts": sum(1 for a in self._artifacts.values() if a.approved),
            }

    def _detect_conflict(self, existing: VersionedArtifact, intent: WriteIntent) -> Conflict | None:
        if existing.version != intent.read_version and intent.read_version > 0:
            return Conflict(
                conflict_type=ConflictType.WRITE_WRITE_CONFLICT,
                artifact_id=intent.artifact_id,
                agent_a=intent.agent_id,
                agent_b=existing.author,
                description=(
                    f"Write-write conflict: agent read v{intent.read_version} "
                    f"but {existing.author} already committed v{existing.version}"
                ),
            )
        shared_assumptions = set(existing.assumptions) & set(intent.assumptions)
        if shared_assumptions and existing.content != intent.new_content:
            overlap = list(shared_assumptions)[:2]
            return Conflict(
                conflict_type=ConflictType.ASSUMPTION_CONFLICT,
                artifact_id=intent.artifact_id,
                agent_a=intent.agent_id,
                agent_b=existing.author,
                description=f"Assumption conflict on: {overlap}",
            )
        return None

    def _resolve_conflict(
        self,
        existing: VersionedArtifact,
        intent: WriteIntent,
        conflict: Conflict,
    ) -> str:
        """
        Apply conflict resolution policy.
        Paper reference: §5.2.4 — "semantic merge, rollback, dependency-aware locking,
        belief-state reconciliation."
        """
        policy = intent.conflict_policy or self.default_conflict_policy

        if policy == ConflictPolicy.LAST_WRITE_WINS:
            conflict.resolution = "last_write_wins: new content accepted"
            conflict.resolved = True
            return "accept"
        elif policy == ConflictPolicy.FIRST_WRITE_WINS:
            conflict.resolution = "first_write_wins: new content rejected"
            conflict.resolved = True
            return "rollback"
        elif policy == ConflictPolicy.REJECT_CONFLICT:
            conflict.resolution = "conflict rejected by policy"
            return "reject"
        else:
            conflict.resolution = "last_write_wins (fallback)"
            conflict.resolved = True
            return "accept"
