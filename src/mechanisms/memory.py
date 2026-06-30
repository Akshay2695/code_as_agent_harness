"""
Layer 2: Memory and Context Engineering for Agent Harness.

Implements working memory, episodic memory, and context window management.

Paper reference: §3.2 — "Memory and context engineering (§3.2) manage mutable state
across long interactions by preserving working context, retrieving repository evidence,
storing reusable experience, supporting shared histories, and offloading state beyond
the active context window."
"""

from __future__ import annotations

import logging
from collections import deque
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger("code_harness.memory")


@dataclass
class MemoryEntry:
    """A single entry in the agent's memory."""
    id: str
    content: str
    entry_type: str
    metadata: dict[str, Any] = field(default_factory=dict)
    importance: float = 1.0
    access_count: int = 0

    def summarize(self, max_chars: int = 200) -> str:
        return f"[{self.entry_type}] {self.content[:max_chars]}"


class WorkingMemory:
    """
    Fixed-capacity working memory (equivalent to active context window).

    Implements recency-based eviction when capacity is exceeded.

    Paper reference: §3.2 — "preserving working context" and "offloading state beyond
    the active context window." Working memory holds the most recent and relevant
    observations, plans, and execution results for the current task.
    """

    def __init__(self, capacity: int = 20):
        self.capacity = capacity
        self._entries: deque[MemoryEntry] = deque(maxlen=capacity)
        self._counter = 0

    def add(self, content: str, entry_type: str, importance: float = 1.0, **metadata) -> str:
        """Add an entry to working memory. Returns entry ID."""
        entry_id = f"wm_{self._counter:04d}"
        self._counter += 1
        entry = MemoryEntry(
            id=entry_id,
            content=content,
            entry_type=entry_type,
            metadata=metadata,
            importance=importance,
        )
        self._entries.append(entry)
        return entry_id

    def get_context(self, max_entries: int | None = None, types: list[str] | None = None) -> str:
        """Build a context string from recent memory entries."""
        entries = list(self._entries)
        if types:
            entries = [e for e in entries if e.entry_type in types]
        if max_entries:
            entries = entries[-max_entries:]
        return "\n".join(e.summarize() for e in entries)

    def get_recent(self, n: int = 5) -> list[MemoryEntry]:
        entries = list(self._entries)
        return entries[-n:]

    def clear(self) -> None:
        self._entries.clear()

    def __len__(self) -> int:
        return len(self._entries)


class EpisodicMemory:
    """
    Long-term episodic memory storing past task experiences.

    Supports retrieval by similarity for few-shot prompting and skill reuse.

    Paper reference: §3.2 — "storing reusable experience" — episodic memory stores
    solved tasks and their solutions, enabling retrieval-augmented generation for
    new similar tasks. This is analogous to the "experience replay" in RL systems.
    """

    def __init__(self, use_embeddings: bool = False, top_k: int = 3):
        self._episodes: list[dict[str, Any]] = []
        self.use_embeddings = use_embeddings
        self.top_k = top_k
        self._encoder = None

        if use_embeddings:
            self._load_encoder()

    def _load_encoder(self) -> None:
        """Lazy-load sentence encoder for embedding-based retrieval."""
        try:
            from sentence_transformers import SentenceTransformer
            self._encoder = SentenceTransformer("all-MiniLM-L6-v2")
            logger.info("Loaded sentence encoder for episodic memory retrieval")
        except ImportError:
            logger.warning("sentence-transformers not available; falling back to keyword search")
            self.use_embeddings = False

    def store(self, task: str, solution: str, test_results: dict[str, Any], success: bool) -> None:
        """Store a completed task episode."""
        self._episodes.append({
            "task": task,
            "solution": solution,
            "test_results": test_results,
            "success": success,
        })

    def retrieve(self, query: str) -> list[dict[str, Any]]:
        """Retrieve the most similar past episodes for a query."""
        if not self._episodes:
            return []

        if self.use_embeddings and self._encoder is not None:
            return self._embedding_retrieve(query)
        else:
            return self._keyword_retrieve(query)

    def _keyword_retrieve(self, query: str) -> list[dict[str, Any]]:
        """Keyword overlap retrieval (fallback)."""
        query_words = set(query.lower().split())
        scored = []
        for ep in self._episodes:
            ep_words = set(ep["task"].lower().split())
            score = len(query_words & ep_words) / max(len(query_words | ep_words), 1)
            if score > 0:
                scored.append((score, ep))
        scored.sort(key=lambda x: x[0], reverse=True)
        return [ep for _, ep in scored[: self.top_k]]

    def _embedding_retrieve(self, query: str) -> list[dict[str, Any]]:
        """Cosine similarity retrieval using sentence embeddings."""
        import numpy as np
        query_emb = self._encoder.encode(query)
        task_texts = [ep["task"] for ep in self._episodes]
        task_embs = self._encoder.encode(task_texts)
        scores = (task_embs @ query_emb) / (
            np.linalg.norm(task_embs, axis=1) * np.linalg.norm(query_emb) + 1e-8
        )
        top_indices = np.argsort(scores)[::-1][: self.top_k]
        return [self._episodes[i] for i in top_indices]

    def format_for_prompt(self, episodes: list[dict[str, Any]]) -> str:
        """Format retrieved episodes as few-shot examples for LLM prompting."""
        if not episodes:
            return ""
        lines = ["## Relevant past experience:"]
        for i, ep in enumerate(episodes, 1):
            status = "✓" if ep["success"] else "✗"
            lines.append(f"\n### Example {i} {status}")
            lines.append(f"Task: {ep['task'][:200]}")
            if ep["success"]:
                lines.append(f"Solution:\n```python\n{ep['solution'][:400]}\n```")
        return "\n".join(lines)

    def __len__(self) -> int:
        return len(self._episodes)


class ContextManager:
    """
    Manages agent context across multiple interaction turns.

    Combines working memory + episodic retrieval into a coherent prompt context.

    Paper reference: §3.2 — "context window" management and "shared histories"
    across long-horizon agent interactions.
    """

    def __init__(
        self,
        working_memory: WorkingMemory | None = None,
        episodic_memory: EpisodicMemory | None = None,
        max_context_chars: int = 8000,
    ):
        self.working = working_memory or WorkingMemory()
        self.episodic = episodic_memory or EpisodicMemory()
        self.max_context_chars = max_context_chars

    def build_context(self, task: str, query: str = "") -> str:
        """Build a combined context for the agent from memory sources."""
        parts = []

        past = self.episodic.retrieve(query or task)
        if past:
            parts.append(self.episodic.format_for_prompt(past))

        wm_context = self.working.get_context(max_entries=10)
        if wm_context:
            parts.append(f"## Current working memory:\n{wm_context}")

        context = "\n\n".join(parts)
        if len(context) > self.max_context_chars:
            context = context[: self.max_context_chars] + "\n...[context truncated]"
        return context

    def observe(self, content: str, entry_type: str, **metadata) -> None:
        """Add an observation to working memory."""
        self.working.add(content, entry_type, **metadata)

    def store_episode(self, task: str, solution: str, results: dict, success: bool) -> None:
        """Store a completed task to episodic memory."""
        self.episodic.store(task, solution, results, success)
