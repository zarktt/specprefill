"""HuggingFace-compatible wrapper for speculative prefill.

Drop-in replacement for AutoModelForCausalLM that uses speculative
prefill under the hood. You load a draft + verifier pair and the
wrapper handles the rest.
"""

from typing import Optional

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    PreTrainedModel,
    GenerationConfig,
)

from .scheduler import PrefillConfig
from .speculative_prefill import speculative_prefill, standard_prefill, PrefillResult


class SpecPrefillForCausalLM:
    """
    Wraps a draft/verifier model pair to provide a HuggingFace-like
    interface with speculative prefill baked in.

    Usage:
        model = SpecPrefillForCausalLM.from_pretrained(
            draft_model_name="meta-llama/Llama-3-8B",
            verifier_model_name="meta-llama/Llama-3-70B",
        )
        output = model.generate(input_ids, max_new_tokens=128)
    """

    def __init__(
        self,
        draft_model: PreTrainedModel,
        verifier_model: PreTrainedModel,
        tokenizer: AutoTokenizer,
        prefill_config: Optional[PrefillConfig] = None,
    ):
        self.draft_model = draft_model
        self.verifier_model = verifier_model
        self.tokenizer = tokenizer
        self.config = prefill_config or PrefillConfig()
        self._last_prefill_result: Optional[PrefillResult] = None

    @classmethod
    def from_pretrained(
        cls,
        draft_model_name: str,
        verifier_model_name: str,
        prefill_config: Optional[PrefillConfig] = None,
        torch_dtype: torch.dtype = torch.float16,
        device_map: str = "auto",
        **kwargs,
    ) -> "SpecPrefillForCausalLM":
        """Load both models from HuggingFace hub or local path."""
        tokenizer = AutoTokenizer.from_pretrained(verifier_model_name)

        draft_model = AutoModelForCausalLM.from_pretrained(
            draft_model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            **kwargs,
        )
        verifier_model = AutoModelForCausalLM.from_pretrained(
            verifier_model_name,
            torch_dtype=torch_dtype,
            device_map=device_map,
            **kwargs,
        )

        return cls(draft_model, verifier_model, tokenizer, prefill_config)

    def prefill(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> PrefillResult:
        """Run speculative prefill and return the result."""
        result = speculative_prefill(
            input_ids=input_ids,
            draft_model=self.draft_model,
            verifier_model=self.verifier_model,
            config=self.config,
            attention_mask=attention_mask,
        )
        self._last_prefill_result = result
        return result

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        max_new_tokens: int = 128,
        temperature: float = 1.0,
        top_p: float = 0.9,
        do_sample: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        """
        Generate with speculative prefill.

        First runs speculative prefill to populate the KV cache,
        then decodes autoregressively with the verifier model.
        """
        # step 1: speculative prefill
        self.prefill(input_ids, attention_mask)

        # step 2: autoregressive decoding with verifier
        gen_config = GenerationConfig(
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=do_sample,
            **kwargs,
        )

        output_ids = self.verifier_model.generate(
            input_ids=input_ids,
            attention_mask=attention_mask,
            generation_config=gen_config,
        )
        return output_ids

    @property
    def last_prefill_result(self) -> Optional[PrefillResult]:
        return self._last_prefill_result

    def __repr__(self):
        draft_name = getattr(self.draft_model.config, "_name_or_path", "unknown")
        verifier_name = getattr(self.verifier_model.config, "_name_or_path", "unknown")
        return f"SpecPrefillForCausalLM(draft={draft_name}, verifier={verifier_name})"
