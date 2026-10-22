"""Answer generation with a local Hugging Face model.

torch and transformers take seconds to import, so they are imported
inside Generator only: search commands never pay that cost.
"""

import os
import re
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.generation.context import select_context
from src.generation.prompt import NO_SOURCE_ANSWER, build_messages
from src.io_utils import RagError
from src.models import MinimalSource

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
CONTEXT_TOKEN_BUDGET = 3000
MAX_CONTEXT_SOURCES = 5
MAX_NEW_TOKENS = 256
REPETITION_PENALTY = 1.1

THINK_BLOCK = re.compile(r"<think>.*?(</think>|$)", re.DOTALL)


class Generator:
    """Answers questions from retrieved sources with a causal LM."""

    def __init__(self, model_name: str = DEFAULT_MODEL) -> None:
        """Download (first run only) and load the model and tokenizer.

        Args:
            model_name: A Hugging Face model id.

        Raises:
            RagError: If the model cannot be downloaded or loaded.
        """
        # Keep the model inside the repo unless the user chose a location.
        os.environ.setdefault("HF_HOME",
                              str(Path.cwd() / ".cache" / "huggingface"))
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as exc:
            raise RagError(f"Missing dependency: {exc}") from exc

        print(f"Loading {model_name}...")
        try:
            self.tokenizer: Any = AutoTokenizer.from_pretrained(model_name)
            self.model: Any = AutoModelForCausalLM.from_pretrained(
                model_name, dtype=torch.float32)
        except (OSError, ValueError) as exc:
            raise RagError(f"Cannot load model {model_name}: {exc}") from exc
        self.model.eval()
        self.torch: Any = torch
        self.file_cache: Dict[str, Optional[str]] = {}

    def count_tokens(self, text: str) -> int:
        """Return the number of model tokens of a text.

        Args:
            text: Any text.

        Returns:
            Its length in tokens.
        """
        return len(self.tokenizer.encode(text, add_special_tokens=False))

    def _generate(self, messages: List[Dict[str, str]]) -> str:
        """Run the model on chat messages.

        Args:
            messages: The system and user messages.

        Returns:
            The generated text, without the prompt.
        """
        prompt = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with self.torch.inference_mode():
            output = self.model.generate(
                **inputs,
                max_new_tokens=MAX_NEW_TOKENS,
                do_sample=False,
                repetition_penalty=REPETITION_PENALTY,
                pad_token_id=self.tokenizer.eos_token_id,
            )
        new_tokens = output[0][inputs["input_ids"].shape[1]:]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True)
        return str(text)

    def answer(self, question: str, sources: List[MinimalSource]) -> str:
        """Answer a question grounded in the given sources.

        Args:
            question: The user's question.
            sources: The retrieved sources, best first.

        Returns:
            The answer. Without usable sources the model is not called
            and a fixed message is returned.
        """
        context = select_context(sources, self.count_tokens,
                                 CONTEXT_TOKEN_BUDGET, MAX_CONTEXT_SOURCES,
                                 self.file_cache)
        if not question.strip() or not context:
            return NO_SOURCE_ANSWER
        text = self._generate(build_messages(question, context))
        text = THINK_BLOCK.sub("", text).strip()
        return text or NO_SOURCE_ANSWER
