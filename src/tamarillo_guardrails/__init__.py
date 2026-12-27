"""Tamarillo Guardrails — Apache-2.0 local AI agent security, forensics, RAG groundedness, and observability adapters."""

__version__ = "0.5.2"

from .factcheck_gate import FactCheckGate, FactCheckGateResult, decode_factcheck_logits
from .forensics import (
    AIImageForensicsGuard,
    AITextForensicsGuard,
    ForensicsResult,
    VoiceDeepfakeGuard,
    check_speech_activity_16k,
    decode_binary_forensics,
    default_text_forensics_onnx_filename,
    normalize_waveform_16k,
    preprocess_image_rgb,
)
from .groundedness import GroundednessGuard, GroundednessResult, HallucinatedSpan, topk_lme_score
from .injection_span import InjectionSpan, InjectionSpanGuard, SanitizeResult, extract_injection_spans
from .mcp_guardrail import GuardrailVerdict, MCPGuardrailPipeline
from .phishing import PhishingGuard, PhishingResult, decode_phishing_logits
from .prompt_compressor import TamarilloPromptCompressor
from .prompt_injection import PromptInjectionGuard, PromptInjectionResult, decode_prompt_injection_logits
from .prompt_router import ComplexityRouteResult, PromptComplexityRouter, decode_complexity_logits
from .refusal import RefusalGuard, RefusalResult, decode_refusal_logits
from .zeroshot_policy import PolicyScore, ZeroShotPolicyGuard, ZeroShotPolicyResult, decode_nli_entailment

__all__ = [
    "AIImageForensicsGuard",
    "AITextForensicsGuard",
    "ComplexityRouteResult",
    "FactCheckGate",
    "FactCheckGateResult",
    "ForensicsResult",
    "GroundednessGuard",
    "GroundednessResult",
    "GuardrailVerdict",
    "HallucinatedSpan",
    "InjectionSpan",
    "InjectionSpanGuard",
    "MCPGuardrailPipeline",
    "PhishingGuard",
    "PhishingResult",
    "PolicyScore",
    "PromptComplexityRouter",
    "PromptInjectionGuard",
    "PromptInjectionResult",
    "RefusalGuard",
    "RefusalResult",
    "SanitizeResult",
    "TamarilloPromptCompressor",
    "VoiceDeepfakeGuard",
    "ZeroShotPolicyGuard",
    "ZeroShotPolicyResult",
    "check_speech_activity_16k",
    "decode_binary_forensics",
    "decode_complexity_logits",
    "decode_factcheck_logits",
    "decode_nli_entailment",
    "decode_phishing_logits",
    "decode_prompt_injection_logits",
    "decode_refusal_logits",
    "default_text_forensics_onnx_filename",
    "extract_injection_spans",
    "normalize_waveform_16k",
    "preprocess_image_rgb",
    "topk_lme_score",
]
