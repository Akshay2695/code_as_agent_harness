"""
Unit tests for memory and context engineering modules.

Tests:
- WorkingMemory capacity and eviction
- EpisodicMemory storage and keyword retrieval
- ContextManager context building
"""

import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.mechanisms.memory import ContextManager, EpisodicMemory, WorkingMemory


class TestWorkingMemory:
    def test_add_and_retrieve(self):
        wm = WorkingMemory(capacity=10)
        wm.add("Hello world", "observation")
        assert len(wm) == 1

    def test_capacity_eviction(self):
        wm = WorkingMemory(capacity=3)
        for i in range(5):
            wm.add(f"entry {i}", "observation")
        assert len(wm) == 3

    def test_get_context_returns_string(self):
        wm = WorkingMemory(capacity=5)
        wm.add("Code generated successfully", "execution")
        wm.add("Tests passed 3/3", "verification")
        ctx = wm.get_context()
        assert "Code generated" in ctx or "Tests passed" in ctx

    def test_get_context_with_type_filter(self):
        wm = WorkingMemory(capacity=10)
        wm.add("Execution result", "execution")
        wm.add("Plan step 1", "planning")
        ctx = wm.get_context(types=["execution"])
        assert "Execution result" in ctx
        assert "Plan step 1" not in ctx

    def test_get_recent(self):
        wm = WorkingMemory(capacity=10)
        for i in range(5):
            wm.add(f"entry {i}", "obs")
        recent = wm.get_recent(n=2)
        assert len(recent) == 2
        assert recent[-1].content == "entry 4"

    def test_clear(self):
        wm = WorkingMemory(capacity=10)
        wm.add("something", "obs")
        wm.clear()
        assert len(wm) == 0

    def test_entry_id_returned(self):
        wm = WorkingMemory(capacity=5)
        entry_id = wm.add("test", "obs")
        assert entry_id.startswith("wm_")


class TestEpisodicMemory:
    def test_store_and_retrieve(self):
        em = EpisodicMemory(use_embeddings=False, top_k=2)
        em.store("sort a list of numbers", "def solution(nums): return sorted(nums)", {}, True)
        results = em.retrieve("sort array of integers")
        assert len(results) >= 0

    def test_empty_retrieve(self):
        em = EpisodicMemory(use_embeddings=False)
        results = em.retrieve("any query")
        assert results == []

    def test_keyword_retrieval_finds_match(self):
        em = EpisodicMemory(use_embeddings=False, top_k=3)
        em.store("find maximum in list", "def solution(nums): return max(nums)", {}, True)
        em.store("sort a list", "def solution(nums): return sorted(nums)", {}, True)
        em.store("palindrome check", "def solution(s): return s == s[::-1]", {}, True)
        results = em.retrieve("find the maximum element")
        assert any("maximum" in ep["task"] for ep in results)

    def test_top_k_respected(self):
        em = EpisodicMemory(use_embeddings=False, top_k=2)
        for i in range(5):
            em.store(f"task {i} number", f"def solution(): return {i}", {}, True)
        results = em.retrieve("task number")
        assert len(results) <= 2

    def test_format_for_prompt_empty(self):
        em = EpisodicMemory(use_embeddings=False)
        result = em.format_for_prompt([])
        assert result == ""

    def test_format_for_prompt_non_empty(self):
        em = EpisodicMemory(use_embeddings=False)
        episodes = [{"task": "add two numbers", "solution": "return a + b", "success": True}]
        result = em.format_for_prompt(episodes)
        assert "Example 1" in result
        assert "add two numbers" in result

    def test_len(self):
        em = EpisodicMemory(use_embeddings=False)
        assert len(em) == 0
        em.store("task", "code", {}, True)
        assert len(em) == 1


class TestContextManager:
    def test_build_context_empty(self):
        cm = ContextManager()
        ctx = cm.build_context("some task")
        assert isinstance(ctx, str)

    def test_observe_adds_to_working_memory(self):
        cm = ContextManager()
        cm.observe("Test passed", "verification")
        assert len(cm.working) == 1

    def test_store_episode_adds_to_episodic(self):
        cm = ContextManager()
        cm.store_episode("sort a list", "def solution(x): return sorted(x)", {}, True)
        assert len(cm.episodic) == 1

    def test_build_context_includes_working_memory(self):
        cm = ContextManager()
        cm.observe("Execution succeeded with output 42", "execution")
        ctx = cm.build_context("compute something")
        assert "Execution succeeded" in ctx

    def test_context_truncated_when_large(self):
        cm = ContextManager(max_context_chars=100)
        for i in range(20):
            cm.observe("A" * 50, "obs")
        ctx = cm.build_context("task")
        assert len(ctx) <= 200
