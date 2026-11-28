"""Tamarillo Guardrails — Apache-2.0 local AI agent security, RAG groundedness, and observability adapters."""

from .groundedness import GroundednessGuard, GroundednessResult, HallucinatedSpan, topk_lme_score
from .injection_span import InjectionSpan, InjectionSpanGuard, SanitizeResult, extract_injection_spans
from .prompt_compressor import TamarilloPromptCompressor

__all__ = [
    "GroundednessGuard",
    "GroundednessResult",
    "HallucinatedSpan",
    "InjectionSpan",
    "InjectionSpanGuard",
    "SanitizeResult",
    "TamarilloPromptCompressor",
    "extract_injection_spans",
    "topk_lme_score",
]
