"""Prefill scheduler — coordinates chunked speculative prefill across
a draft/verifier model pair.

The basic idea: split the prompt into chunks, run the draft model on each
chunk to build up a speculative KV cache, then verify in bulk (or
incrementally) with the larger model. If the draft is good enough we skip
redundant verifier compute and cut TTFT.
"""

from dataclasses import dataclass
from typing import Optional

import torch


@dataclass
class PrefillConfig:
    """Knobs for the speculative prefill scheduler."""

    draft_chunk_size: int = 128
    verify_stride: int = 64  # how many tokens between verification points
    max_speculative_tokens: int = 512
    acceptance_threshold: float = 0.92  # cosine-sim threshold for KV acceptance
    fallback_to_full: bool = True  # if too many rejections, just do normal prefill
    max_rejection_rate: float = 0.3
    device: str = "cuda"
    dtype: Optional[torch.dtype] = None

    def __post_init__(self):
        if self.dtype is None:
            self.dtype = torch.float16


@dataclass
class ChunkPlan:
    """A planned chunk of tokens to speculatively prefill."""

    start_pos: int
    end_pos: int
    needs_verification: bool = True
    verified: bool = False
    accepted: bool = False


class PrefillScheduler:
    """
    Decides how to split a prompt into chunks for speculative prefill
    and tracks which chunks have been verified/accepted.
    """

    def __init__(self, config: PrefillConfig):
        self.config = config
        self.chunks: list[ChunkPlan] = []
        self._rejection_count = 0
        self._total_verified = 0

    def plan(self, seq_len: int) -> list[ChunkPlan]:
        """Create a chunk plan for a prompt of the given length."""
        self.chunks = []
        self._rejection_count = 0
        self._total_verified = 0

        chunk_size = self.config.draft_chunk_size
        verify_stride = self.config.verify_stride

        pos = 0
        while pos < seq_len:
            end = min(pos + chunk_size, seq_len)

            # every verify_stride tokens gets a verification point
            needs_verify = (end % verify_stride == 0) or (end == seq_len)

            self.chunks.append(ChunkPlan(
                start_pos=pos,
                end_pos=end,
                needs_verification=needs_verify,
            ))
            pos = end

        return self.chunks

    def mark_verified(self, chunk_idx: int, accepted: bool):
        """Record verification result for a chunk."""
        chunk = self.chunks[chunk_idx]
        chunk.verified = True
        chunk.accepted = accepted
        self._total_verified += 1
        if not accepted:
            self._rejection_count += 1

    def should_fallback(self) -> bool:
        """Check if we've hit too many rejections and should bail."""
        if self._total_verified == 0:
            return False
        rejection_rate = self._rejection_count / self._total_verified
        return (
            self.config.fallback_to_full
            and rejection_rate > self.config.max_rejection_rate
        )

    def accepted_ranges(self) -> list[tuple[int, int]]:
        """Return token ranges that were accepted by the verifier."""
        return [(c.start_pos, c.end_pos) for c in self.chunks if c.accepted]

    @property
    def rejection_rate(self) -> float:
        if self._total_verified == 0:
            return 0.0
        return self._rejection_count / self._total_verified

    def __repr__(self):
        n_accepted = sum(1 for c in self.chunks if c.accepted)
        return (
            f"PrefillScheduler(chunks={len(self.chunks)}, "
            f"accepted={n_accepted}, rej_rate={self.rejection_rate:.2f})"
        )
