"""Main speculative prefill loop.

Ties together the scheduler, draft runner, and verifier to do speculative
prefill end-to-end. This is the entry point you probably want.
"""

import time
import logging
from dataclasses import dataclass
from typing import Optional

import torch
from transformers import PreTrainedModel

from .scheduler import PrefillScheduler, PrefillConfig
from .draft import DraftRunner
from .verify import Verifier
from .kv_cache import KVCacheManager

logger = logging.getLogger(__name__)


@dataclass
class PrefillResult:
    """Result of a speculative prefill run."""

    ttft_ms: float
    num_chunks: int
    accepted_chunks: int
    rejected_chunks: int
    fallback_used: bool
    acceptance_rate: float
    draft_time_ms: float
    verify_time_ms: float
    total_tokens: int


def _build_cache_manager(
    draft_model: PreTrainedModel,
    verifier_model: PreTrainedModel,
    device: str = "cuda",
    dtype: torch.dtype = torch.float16,
) -> KVCacheManager:
    """Extract model configs and build a cache manager."""
    dc = draft_model.config
    vc = verifier_model.config

    # handle different config attr names across model families
    draft_heads = getattr(dc, "num_key_value_heads", dc.num_attention_heads)
    draft_dim = dc.hidden_size // dc.num_attention_heads
    verifier_heads = getattr(vc, "num_key_value_heads", vc.num_attention_heads)
    verifier_dim = vc.hidden_size // vc.num_attention_heads

    return KVCacheManager(
        draft_num_heads=draft_heads,
        draft_head_dim=draft_dim,
        verifier_num_heads=verifier_heads,
        verifier_head_dim=verifier_dim,
        num_layers_draft=dc.num_hidden_layers,
        num_layers_verifier=vc.num_hidden_layers,
        device=device,
        dtype=dtype,
    )


def speculative_prefill(
    input_ids: torch.Tensor,
    draft_model: PreTrainedModel,
    verifier_model: PreTrainedModel,
    config: Optional[PrefillConfig] = None,
    attention_mask: Optional[torch.Tensor] = None,
) -> PrefillResult:
    """
    Run speculative prefill on a prompt.

    The draft model processes chunks of the prompt to build speculative
    KV cache entries, then the verifier checks them. Accepted entries
    are reused; rejected ones trigger recomputation.

    Args:
        input_ids: tokenized prompt, shape (batch, seq_len)
        draft_model: smaller/faster model for speculation
        verifier_model: larger model that verifies draft output
        config: scheduler configuration
        attention_mask: optional attention mask

    Returns:
        PrefillResult with timing and acceptance statistics
    """
    if config is None:
        config = PrefillConfig()

    seq_len = input_ids.shape[1]
    t_start = time.perf_counter()

    cache_mgr = _build_cache_manager(
        draft_model, verifier_model, config.device, config.dtype
    )
    scheduler = PrefillScheduler(config)
    draft_runner = DraftRunner(draft_model, cache_mgr, chunk_size=config.draft_chunk_size)
    verifier = Verifier(verifier_model, cache_mgr, config.acceptance_threshold)

    chunks = scheduler.plan(seq_len)
    logger.info(f"planned {len(chunks)} chunks for seq_len={seq_len}")

    draft_time = 0.0
    verify_time = 0.0
    accepted = 0
    rejected = 0
    fallback = False

    for i, chunk in enumerate(chunks):
        # --- draft phase ---
        t0 = time.perf_counter()
        draft_hidden = draft_runner.run_chunk(
            input_ids, chunk.start_pos, chunk.end_pos, attention_mask
        )
        draft_time += (time.perf_counter() - t0) * 1000

        # --- verify phase (only at verification points) ---
        if chunk.needs_verification:
            t0 = time.perf_counter()
            ok = verifier.verify_chunk(
                input_ids, chunk.start_pos, chunk.end_pos,
                draft_hidden, attention_mask
            )
            verify_time += (time.perf_counter() - t0) * 1000

            scheduler.mark_verified(i, ok)
            if ok:
                accepted += 1
            else:
                rejected += 1

            # bail out if rejection rate is too high
            if scheduler.should_fallback():
                logger.warning(
                    f"rejection rate {scheduler.rejection_rate:.2f} exceeded threshold, "
                    "falling back to full verifier prefill"
                )
                t0 = time.perf_counter()
                verifier.verify_full(input_ids, attention_mask)
                verify_time += (time.perf_counter() - t0) * 1000
                fallback = True
                break
        else:
            # not a verification point — optimistically accept
            scheduler.mark_verified(i, True)
            accepted += 1

    ttft = (time.perf_counter() - t_start) * 1000

    total_verified = accepted + rejected
    acc_rate = accepted / total_verified if total_verified > 0 else 0.0

    return PrefillResult(
        ttft_ms=ttft,
        num_chunks=len(chunks),
        accepted_chunks=accepted,
        rejected_chunks=rejected,
        fallback_used=fallback,
        acceptance_rate=acc_rate,
        draft_time_ms=draft_time,
        verify_time_ms=verify_time,
        total_tokens=seq_len,
    )


def standard_prefill(
    input_ids: torch.Tensor,
    model: PreTrainedModel,
    attention_mask: Optional[torch.Tensor] = None,
) -> float:
    """Baseline: just run the verifier on the whole prompt. Returns TTFT in ms."""
    model.eval()
    t0 = time.perf_counter()
    with torch.no_grad():
        model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=True,
            return_dict=True,
        )
    return (time.perf_counter() - t0) * 1000
