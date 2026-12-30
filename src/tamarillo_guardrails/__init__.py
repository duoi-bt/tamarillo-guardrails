"""Tamarillo Guardrails — Apache-2.0 local AI agent security, forensics, RAG groundedness, and observability adapters."""

__version__ = "0.6.0"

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
from .gibberish import GIBBERISH_LABELS, GibberishGuard, GibberishResult, decode_gibberish_logits
from .groundedness import GroundednessGuard, GroundednessResult, HallucinatedSpan, topk_lme_score
from .injection_span import InjectionSpan, InjectionSpanGuard, SanitizeResult, extract_injection_spans
from .mcp_guardrail import GuardrailVerdict, MCPGuardrailPipeline
from .phishing import PhishingGuard, PhishingResult, decode_phishing_logits
from .pii_secrets import (
    PIIEntity,
    PIIRedactResult,
    PIISecretsGuard,
    default_pii_onnx_filename,
    extract_pii_entities,
)
from .prompt_compressor import TamarilloPromptCompressor
from .prompt_injection import PromptInjectionGuard, PromptInjectionResult, decode_prompt_injection_logits
from .prompt_router import ComplexityRouteResult, PromptComplexityRouter, decode_complexity_logits
from .refusal import RefusalGuard, RefusalResult, decode_refusal_logits
from .response_safety import (
    RESPONSE_SAFETY_LABELS,
    ResponseSafetyGuard,
    ResponseSafetyResult,
    decode_response_safety_logits,
)
from .toxicity import (
    RECOMMENDED_SAFETY_THRESHOLDS,
    TOXICITY_LABELS,
    ToxicityGuard,
    ToxicityResult,
    cost_weighted_threshold,
    decode_toxicity_logits,
    default_toxicity_onnx_filename,
)
from .zeroshot_policy import PolicyScore, ZeroShotPolicyGuard, ZeroShotPolicyResult, decode_nli_entailment

__all__ = [
    "AIImageForensicsGuard",
    "AITextForensicsGuard",
    "ComplexityRouteResult",
    "FactCheckGate",
    "FactCheckGateResult",
    "ForensicsResult",
    "GIBBERISH_LABELS",
    "GibberishGuard",
    "GibberishResult",
    "GroundednessGuard",
    "GroundednessResult",
    "GuardrailVerdict",
    "HallucinatedSpan",
    "InjectionSpan",
    "InjectionSpanGuard",
    "MCPGuardrailPipeline",
    "PIIEntity",
    "PIIRedactResult",
    "PIISecretsGuard",
    "PhishingGuard",
    "PhishingResult",
    "PolicyScore",
    "PromptComplexityRouter",
    "PromptInjectionGuard",
    "PromptInjectionResult",
    "RECOMMENDED_SAFETY_THRESHOLDS",
    "RESPONSE_SAFETY_LABELS",
    "RefusalGuard",
    "RefusalResult",
    "ResponseSafetyGuard",
    "ResponseSafetyResult",
    "SanitizeResult",
    "TOXICITY_LABELS",
    "TamarilloPromptCompressor",
    "ToxicityGuard",
    "ToxicityResult",
    "VoiceDeepfakeGuard",
    "ZeroShotPolicyGuard",
    "ZeroShotPolicyResult",
    "check_speech_activity_16k",
    "cost_weighted_threshold",
    "decode_binary_forensics",
    "decode_complexity_logits",
    "decode_factcheck_logits",
    "decode_gibberish_logits",
    "decode_nli_entailment",
    "decode_phishing_logits",
    "decode_prompt_injection_logits",
    "decode_refusal_logits",
    "decode_response_safety_logits",
    "decode_toxicity_logits",
    "default_pii_onnx_filename",
    "default_text_forensics_onnx_filename",
    "default_toxicity_onnx_filename",
    "extract_injection_spans",
    "extract_pii_entities",
    "normalize_waveform_16k",
    "preprocess_image_rgb",
    "topk_lme_score",
]
