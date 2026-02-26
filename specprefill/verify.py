"""Verification logic for speculative prefill.

The verifier runs the large model on selected verification points to
check whether the draft model's KV cache entries are acceptable. We
compare hidden state similarity — if the draft's representations are
close enough, the KV entries are "accepted" and we skip recomputing
them with the verifier.
"""

import torch
from typing import Optional

from transformers import PreTrainedModel

from .kv_cache import KVCacheManager


def cosine_similarity_batched(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Cosine similarity along the last dim, averaged over positions."""
    a_norm = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
    b_norm = b / (b.norm(dim=-1, keepdim=True) + 1e-8)
    sim = (a_norm * b_norm).sum(dim=-1)
    return sim.mean()


class Verifier:
    """
    Runs the verifier (large) model on selected token positions to
    check draft KV cache quality.
    """

    def __init__(
        self,
        model: PreTrainedModel,
        cache_manager: KVCacheManager,
        acceptance_threshold: float = 0.92,
    ):
        self.model = model
        self.cache_manager = cache_manager
        self.threshold = acceptance_threshold
        self.model.eval()

        self._scores: list[float] = []

    @torch.no_grad()
    def verify_chunk(
        self,
        input_ids: torch.Tensor,
        start_pos: int,
        end_pos: int,
        draft_hidden: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ) -> bool:
        """
        Run the verifier on a chunk and compare against draft hidden states.
        Returns True if the chunk is accepted.
        """
        chunk_ids = input_ids[:, start_pos:end_pos]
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

        verifier_hidden = outputs.hidden_states[-1]

        # handle dimension mismatch between draft and verifier hidden states
        if draft_hidden.shape[-1] != verifier_hidden.shape[-1]:
            min_dim = min(draft_hidden.shape[-1], verifier_hidden.shape[-1])
            draft_cmp = draft_hidden[..., :min_dim]
            verifier_cmp = verifier_hidden[..., :min_dim]
        else:
            draft_cmp = draft_hidden
            verifier_cmp = verifier_hidden

        score = cosine_similarity_batched(draft_cmp, verifier_cmp).item()
        self._scores.append(score)

        accepted = score >= self.threshold

        if accepted:
            self.cache_manager.accept_draft_range(start_pos, end_pos)
        else:
            self.cache_manager.reject_after(start_pos)

        return accepted

    def verify_full(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
    ):
        """
        Standard full prefill with the verifier model. Used as fallback
        when speculative prefill has too many rejections.
        """
        return self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )

    @property
    def mean_score(self) -> float:
        if not self._scores:
            return 0.0
        return sum(self._scores) / len(self._scores)

    def reset_stats(self):
        self._scores = []
