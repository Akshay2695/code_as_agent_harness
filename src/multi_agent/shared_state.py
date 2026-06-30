"""
Shared code-centric harness substrate for multi-agent systems.

Paper reference: §4.3 — "Position: The Shared Code-Centric Harness Substrate"
— "once these responsibilities are distributed across specialized roles, the agent
harness itself becomes more modular, inspectable, and adaptable."
§4.2 — "Execution Feedback and Shared-Harness Synchronization."
§5.2.4 — "Transactional Shared Program State and Semantic Conflict Resolution."
"""

from __future__ import annotations

import logging
import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger("code_harness.shared_state")


class ArtifactStatus(str, Enum):
    DRAFT = "draft"
    REVIEWED = "reviewed"
    APPROVED = "approved"
    REJECTED = "rejected"


@dataclass
class CodeArtifact:
    """
    A shared code artifact in the multi-agent harness substrate.

    Paper reference: §4 — "code as the shared substrate through which the overall
    harness plans, acts, verifies, and improves itself."
    """
    artifact_id: str
    content: str
    artifact_type: str
    author: str
    status: ArtifactStatus = ArtifactStatus.DRAFT
    version: int = 1
    review_comments: list[str] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def update(self, new_content: str, author: str, comment: str = "") -> None:
        """Update artifact content (creates new version)."""
        self.content = new_content
        self.author = author
        self.version += 1
        self.status = ArtifactStatus.DRAFT
        if comment:
            self.review_comments.append(f"v{self.version} ({author}): {comment}")

    def approve(self, reviewer: str) -> None:
        self.status = ArtifactStatus.APPROVED
        self.review_comments.append(f"APPROVED by {reviewer}")

    def reject(self, reviewer: str, reason: str) -> None:
        self.status = ArtifactStatus.REJECTED
        self.review_comments.append(f"REJECTED by {reviewer}: {reason}")


class SharedHarnessState:
    """
    Thread-safe shared state for multi-agent code coordination.

    Implements a "shared code-centric harness substrate" where all agents
    read from and write to a common, versioned store of code artifacts.

    Paper reference: §4.3 — "shared code artifacts support multi-agent coordination,
    review, and verification." §5.2.4 — conflict resolution through versioned state.
    """

    def __init__(self):
        self._artifacts: dict[str, CodeArtifact] = {}
        self._messages: list[dict[str, Any]] = []
        self._lock = threading.RLock()
        self._event_log: list[dict[str, Any]] = []

    def put_artifact(self, artifact: CodeArtifact) -> None:
        """Store or update an artifact (thread-safe)."""
        with self._lock:
            existing = self._artifacts.get(artifact.artifact_id)
            if existing and existing.version >= artifact.version:
                logger.warning(
                    f"Conflict: artifact {artifact.artifact_id} v{artifact.version} "
                    f"behind current v{existing.version} — keeping latest"
                )
                return
            self._artifacts[artifact.artifact_id] = artifact
            self._log_event("put_artifact", artifact.artifact_id, artifact.author)

    def get_artifact(self, artifact_id: str) -> CodeArtifact | None:
        with self._lock:
            return self._artifacts.get(artifact_id)

    def list_artifacts(self, artifact_type: str | None = None) -> list[CodeArtifact]:
        with self._lock:
            arts = list(self._artifacts.values())
            if artifact_type:
                arts = [a for a in arts if a.artifact_type == artifact_type]
            return arts

    def broadcast(self, sender: str, message: str, metadata: dict | None = None) -> None:
        """Broadcast a message to all agents (shared message bus)."""
        with self._lock:
            entry = {"sender": sender, "message": message, "metadata": metadata or {}}
            self._messages.append(entry)
            self._log_event("broadcast", sender, message[:100])

    def get_messages(self, since: int = 0) -> list[dict[str, Any]]:
        with self._lock:
            return self._messages[since:]

    def get_latest_solution(self) -> CodeArtifact | None:
        """Get the most recently updated solution artifact."""
        with self._lock:
            solutions = [a for a in self._artifacts.values() if a.artifact_type == "solution"]
            if not solutions:
                return None
            return max(solutions, key=lambda a: a.version)

    def get_approved_solution(self) -> CodeArtifact | None:
        """Get the most recently approved solution artifact."""
        with self._lock:
            approved = [
                a for a in self._artifacts.values()
                if a.artifact_type == "solution" and a.status == ArtifactStatus.APPROVED
            ]
            if not approved:
                return None
            return max(approved, key=lambda a: a.version)

    def summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "total_artifacts": len(self._artifacts),
                "total_messages": len(self._messages),
                "artifact_statuses": {
                    status.value: sum(1 for a in self._artifacts.values() if a.status == status)
                    for status in ArtifactStatus
                },
                "event_count": len(self._event_log),
            }

    def _log_event(self, event_type: str, subject: str, detail: str = "") -> None:
        self._event_log.append({
            "type": event_type,
            "subject": subject,
            "detail": detail,
        })
