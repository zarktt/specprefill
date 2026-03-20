"""KV cache utilities for speculative prefill.

Handles the bookkeeping of transferring KV entries between a draft model
and a verifier model, including alignment and trimming when the verifier
rejects some of the draft's speculative entries.
"""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class KVCacheSlice:
    """A slice of KV cache from a single layer."""

    key: torch.Tensor   # (batch, heads, seq_len, head_dim)
    value: torch.Tensor  # same shape

    @property
    def seq_len(self) -> int:
        return self.key.shape[2]

    def trim(self, end_pos: int) -> "KVCacheSlice":
        return KVCacheSlice(
            key=self.key[:, :, :end_pos, :],
            value=self.value[:, :, :end_pos, :],
        )


class KVCacheManager:
    """
    Manages KV cache entries produced by the draft model and handles
    alignment with the verifier's cache format.

    The tricky part: draft and verifier models usually have different
    numbers of KV heads (GQA), so we need to handle the head dimension
    mapping carefully.
    """

    def __init__(
        self,
        draft_num_heads: int,
        draft_head_dim: int,
        verifier_num_heads: int,
        verifier_head_dim: int,
        num_layers_draft: int,
        num_layers_verifier: int,
        device: str = "cuda",
        dtype: torch.dtype = torch.float16,
    ):
        self.draft_num_heads = draft_num_heads
        self.draft_head_dim = draft_head_dim
        self.verifier_num_heads = verifier_num_heads
        self.verifier_head_dim = verifier_head_dim
        self.num_layers_draft = num_layers_draft
        self.num_layers_verifier = num_layers_verifier
        self.device = device
        self.dtype = dtype

        self._draft_cache: list[Optional[KVCacheSlice]] = [None] * num_layers_draft
        self._verified_cache: list[Optional[KVCacheSlice]] = [None] * num_layers_verifier
        self._accepted_len = 0

    def update_draft_cache(self, layer_idx: int, keys: torch.Tensor, values: torch.Tensor):
        """Store draft model's KV outputs for a given layer."""
        if self._draft_cache[layer_idx] is None:
            self._draft_cache[layer_idx] = KVCacheSlice(key=keys, value=values)
        else:
            existing = self._draft_cache[layer_idx]
            self._draft_cache[layer_idx] = KVCacheSlice(
                key=torch.cat([existing.key, keys], dim=2),
                value=torch.cat([existing.value, values], dim=2),
            )

    def get_draft_cache(self, layer_idx: int) -> Optional[KVCacheSlice]:
        return self._draft_cache[layer_idx]

    def accept_draft_range(self, start_pos: int, end_pos: int):
        """Mark a range of draft cache entries as accepted."""
        self._accepted_len = max(self._accepted_len, end_pos)

    def reject_after(self, pos: int):
        """
        Trim all draft cache entries after the given position.
        Called when the verifier rejects a chunk — we need to roll back.
        """
        for i in range(self.num_layers_draft):
            if self._draft_cache[i] is not None:
                self._draft_cache[i] = self._draft_cache[i].trim(pos)
        self._accepted_len = min(self._accepted_len, pos)

    def project_to_verifier(
        self,
        layer_idx_draft: int,
        layer_idx_verifier: int,
        projection: Optional[torch.Tensor] = None,
    ) -> Optional[KVCacheSlice]:
        """
        Project draft KV cache to verifier's head layout.

        When head dims differ we need a learned projection matrix.
        When only num_heads differs (GQA) we can tile/repeat.
        """
        draft_slice = self._draft_cache[layer_idx_draft]
        if draft_slice is None:
            return None

        k, v = draft_slice.key, draft_slice.value

        # handle head count mismatch via repetition (GQA-style)
        if self.draft_num_heads != self.verifier_num_heads:
            repeat_factor = self.verifier_num_heads // self.draft_num_heads
            k = k.repeat_interleave(repeat_factor, dim=1)
            v = v.repeat_interleave(repeat_factor, dim=1)

        # handle head dim mismatch via projection
        if self.draft_head_dim != self.verifier_head_dim and projection is not None:
            k = torch.matmul(k, projection)
            v = torch.matmul(v, projection)

        return KVCacheSlice(key=k, value=v)

    def clear(self):
        """Reset everything."""
        self._draft_cache = [None] * self.num_layers_draft
        self._verified_cache = [None] * self.num_layers_verifier
        self._accepted_len = 0

    @property
    def accepted_length(self) -> int:
        return self._accepted_len

    def draft_cache_length(self) -> int:
        """Current length of draft cache (from first layer that has data)."""
        for s in self._draft_cache:
            if s is not None:
                return s.seq_len
        return 0
