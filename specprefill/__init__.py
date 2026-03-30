"""Speculative prefill for LLM inference."""

__version__ = "0.1.0"

from .scheduler import PrefillScheduler, PrefillConfig
from .speculative_prefill import speculative_prefill, PrefillResult
from .hf_wrapper import SpecPrefillForCausalLM
