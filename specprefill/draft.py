"""Draft model runner for speculative prefill.

Runs the smaller model forward on prompt chunks to build up speculative
KV cache entries. The assumption is that this model is significantly
faster than the verifier, making the overall speculate-then-verify cycle
cheaper than just running the verifier on the full prompt.
"""

import time
from typing import Optional

import torch
from transformers import PreTrainedModel

from .kv_cache import KVCacheManager


class DraftRunner:
    """
    Wraps a HuggingFace model to run chunked prefill and extract
    KV cache states for speculation.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        cache_manager: KVCacheManager,
        chunk_size: int = 128,
    ):
        self.model = model
        self.cache_manager = cache_manager
        self.chunk_size = chunk_size
        self.model.eval()

        self._last_chunk_ms: float = 0.0
        self._total_tokens: int = 0

    @torch.no_grad()
    def run_chunk(
        self,
        input_ids: torch.Tensor,
        start_pos: int,
        end_pos: int,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Run the draft model on a chunk of the prompt.
        Returns the hidden states and updates the KV cache manager.
        """
        chunk_ids = input_ids[:, start_pos:end_pos]

        t0 = time.perf_counter()

        position_ids = torch.arange(
            start_pos, end_pos, device=chunk_ids.device
        ).unsqueeze(0).expand(chunk_ids.shape[0], -1)

        outputs = self.model(
            input_ids=chunk_ids,
            position_ids=position_ids,
            attention_mask=attention_mask,
            use_cache=True,
            output_hidden_states=True,
            return_dict=True,
        )

        if outputs.past_key_values is not None:
            for layer_idx, (k, v) in enumerate(outputs.past_key_values):
                # only grab the new entries for this chunk
                new_k = k[:, :, start_pos:end_pos, :]
                new_v = v[:, :, start_pos:end_pos, :]
                self.cache_manager.update_draft_cache(layer_idx, new_k, new_v)

        elapsed = (time.perf_counter() - t0) * 1000
        self._last_chunk_ms = elapsed
        self._total_tokens += (end_pos - start_pos)

        return outputs.hidden_states[-1]

    def run_full_prompt(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> list[torch.Tensor]:
        """Process entire prompt in chunks. Returns hidden states per chunk."""
        seq_len = input_ids.shape[1]
        all_hidden = []

        for start in range(0, seq_len, self.chunk_size):
            end = min(start + self.chunk_size, seq_len)
            h = self.run_chunk(input_ids, start, end, attention_mask)
            all_hidden.append(h)

        return all_hidden

    @property
    def tokens_per_second(self) -> float:
        if self._last_chunk_ms == 0:
            return 0.0
        return (self._total_tokens / self._last_chunk_ms) * 1000
