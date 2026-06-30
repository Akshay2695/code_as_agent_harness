"""
Optional fine-tuning pipeline for harness-aware LLM training.

Paper reference: §3.5 — "Agentic Harness Engineering for Adaptive Harness Optimization."
While the paper primarily studies prompt-based / API-based agents, fine-tuning on
agent trajectories is a natural extension for improving harness-native models.

Note: Full fine-tuning requires GPU resources. This module provides:
1. Trajectory-to-SFT dataset conversion (trajectory distillation)
2. A training loop skeleton using HuggingFace Transformers
3. Checkpoint saving/loading with seed control
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .harness.base import AgentTrajectory, TaskStatus
from .utils import set_seed, setup_logging

logger = logging.getLogger("code_harness.train")


@dataclass
class TrainingConfig:
    """Configuration for fine-tuning."""
    model_name: str = "Salesforce/codegen-350M-mono"
    output_dir: str = "checkpoints/"
    num_epochs: int = 3
    batch_size: int = 4
    learning_rate: float = 2e-5
    max_seq_length: int = 512
    seed: int = 42
    warmup_steps: int = 100
    save_steps: int = 500
    eval_steps: int = 250
    fp16: bool = False
    gradient_accumulation_steps: int = 1


class TrajectoryDataset:
    """
    Converts agent trajectories into supervised fine-tuning (SFT) examples.

    Paper reference: §3.5 — "replay-based evaluation" — successful trajectories
    are distilled into training data for improving the base model's harness-awareness.

    Format: (prompt=task_description, response=successful_solution_code)
    Only includes trajectories where the harness verified success.
    """

    def __init__(self, trajectories: list[AgentTrajectory]):
        self.examples = self._extract_examples(trajectories)
        logger.info(f"Extracted {len(self.examples)} training examples from {len(trajectories)} trajectories")

    @staticmethod
    def _extract_examples(trajectories: list[AgentTrajectory]) -> list[dict[str, str]]:
        examples = []
        for traj in trajectories:
            if traj.status != TaskStatus.SUCCESS or not traj.final_code:
                continue
            examples.append({
                "prompt": (
                    f"# Task: {traj.task_description}\n"
                    f"# Write a Python solution.\n\n"
                ),
                "response": traj.final_code,
            })
        return examples

    def save(self, path: str | Path) -> None:
        """Save dataset to JSONL for training."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            for ex in self.examples:
                f.write(json.dumps(ex) + "\n")
        logger.info(f"Dataset saved to {path} ({len(self.examples)} examples)")

    def __len__(self) -> int:
        return len(self.examples)


class HarnessTrainer:
    """
    Fine-tuning trainer for harness-aware code generation.

    Requires: transformers, torch, accelerate (GPU recommended).
    Falls back gracefully if dependencies not installed.

    Paper reference: §3.5 — model improvement through trajectory-based fine-tuning,
    creating a feedback loop between harness performance and model capability.
    """

    def __init__(self, config: TrainingConfig):
        self.config = config
        set_seed(config.seed)
        self._check_dependencies()

    def _check_dependencies(self) -> None:
        try:
            import torch
            import transformers
            self._has_deps = True
            device = "cuda" if torch.cuda.is_available() else "cpu"
            logger.info(f"Training backend: transformers {transformers.__version__}, device: {device}")
        except ImportError:
            self._has_deps = False
            logger.warning(
                "transformers/torch not installed. Fine-tuning unavailable. "
                "Install with: pip install torch transformers accelerate"
            )

    def train(self, dataset: TrajectoryDataset, eval_dataset: TrajectoryDataset | None = None) -> None:
        """Run the fine-tuning loop."""
        if not self._has_deps:
            logger.error("Cannot train: missing dependencies (torch, transformers)")
            return

        if len(dataset) == 0:
            logger.error("Training dataset is empty. Collect successful trajectories first.")
            return

        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            DataCollatorForLanguageModeling,
            Trainer,
            TrainingArguments,
        )

        logger.info(f"Loading model: {self.config.model_name}")
        tokenizer = AutoTokenizer.from_pretrained(self.config.model_name)
        tokenizer.pad_token = tokenizer.eos_token

        model = AutoModelForCausalLM.from_pretrained(self.config.model_name)

        def tokenize(examples: list[dict]) -> dict:
            texts = [ex["prompt"] + ex["response"] for ex in examples]
            return tokenizer(
                texts,
                truncation=True,
                max_length=self.config.max_seq_length,
                padding="max_length",
            )

        train_encodings = tokenize(dataset.examples)

        class SimpleDataset(torch.utils.data.Dataset):
            def __init__(self, encodings):
                self.encodings = encodings

            def __len__(self):
                return len(self.encodings["input_ids"])

            def __getitem__(self, idx):
                return {k: torch.tensor(v[idx]) for k, v in self.encodings.items()}

        train_ds = SimpleDataset(train_encodings)

        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=self.config.num_epochs,
            per_device_train_batch_size=self.config.batch_size,
            learning_rate=self.config.learning_rate,
            warmup_steps=self.config.warmup_steps,
            save_steps=self.config.save_steps,
            evaluation_strategy="steps" if eval_dataset else "no",
            eval_steps=self.config.eval_steps if eval_dataset else None,
            fp16=self.config.fp16 and torch.cuda.is_available(),
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            seed=self.config.seed,
            logging_dir=os.path.join(self.config.output_dir, "logs"),
            logging_steps=50,
            report_to="none",
        )

        trainer = Trainer(
            model=model,
            args=training_args,
            train_dataset=train_ds,
            data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
        )

        logger.info("Starting fine-tuning...")
        trainer.train()

        model.save_pretrained(self.config.output_dir)
        tokenizer.save_pretrained(self.config.output_dir)
        logger.info(f"Model saved to {self.config.output_dir}")

    def load_checkpoint(self, checkpoint_dir: str) -> Any:
        """Load a saved checkpoint for inference."""
        if not self._has_deps:
            raise ImportError("transformers not installed")
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir)
        model = AutoModelForCausalLM.from_pretrained(checkpoint_dir)
        logger.info(f"Loaded checkpoint from {checkpoint_dir}")
        return model, tokenizer
