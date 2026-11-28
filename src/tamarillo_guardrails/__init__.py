"""Tamarillo Guardrails — Apache-2.0 local AI agent security, RAG groundedness, and observability adapters."""

from .groundedness import GroundednessGuard, GroundednessResult, HallucinatedSpan, topk_lme_score
from .injection_span import InjectionSpan, InjectionSpanGuard, SanitizeResult, extract_injection_spans
from .prompt_compressor import TamarilloPromptCompressor
from .refusal import RefusalGuard, RefusalResult, decode_refusal_logits

__all__ = [
    "GroundednessGuard",
    "GroundednessResult",
    "HallucinatedSpan",
    "InjectionSpan",
    "InjectionSpanGuard",
    "RefusalGuard",
    "RefusalResult",
    "SanitizeResult",
    "TamarilloPromptCompressor",
    "decode_refusal_logits",
    "extract_injection_spans",
    "topk_lme_score",
]
