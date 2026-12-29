"""
Drop-in LiteLLM CustomGuardrail powered by Tamarillo Apache-2.0 8K-Context Local ONNX Models.

Replaces archived `llm-guard` scanners and paid SaaS guardrail hops with fast, commercially clean,
zero-egress local ONNX models:
  - PII & Developer Secrets surgical redaction: Tamarillo/pii-secrets-guard-{tiny-en,small,base}
  - Indirect Prompt Injection sanitization/blocking: Tamarillo/injection-span-guard-{tiny-en,small,base}
  - Toxicity & Safety screening: Tamarillo/toxicity-safety-guard-{tiny-en,small,base}
  - Gibberish / GCG Suffix filtering: Tamarillo/gibberish-noise-guard-{tiny-en,small-en,small}

Configure in LiteLLM `config.yaml`:
    guardrails:
      - guardrail_name: "tamarillo-local-firewall"
        litellm_params:
          guardrail: tamarillo
          mode: "pre_call"
          backend: "onnx"
          pii_model: "Tamarillo/pii-secrets-guard-small"
          injection_model: "Tamarillo/injection-span-guard-tiny-en"
          toxicity_model: "Tamarillo/toxicity-safety-guard-tiny-en"
"""
from __future__ import annotations

from typing import Any, Literal, Optional, Union

from litellm.integrations.custom_guardrail import CustomGuardrail

from .gibberish import GibberishGuard
from .injection_span import InjectionSpanGuard
from .pii_secrets import PIISecretsGuard
from .toxicity import ToxicityGuard


class TamarilloLocalGuardrail(CustomGuardrail):
    """Local, zero-egress Apache-2.0 LiteLLM guardrail backed by Tamarillo ONNX/PyTorch models."""

    def __init__(
        self,
        pii_model: Optional[str] = "Tamarillo/pii-secrets-guard-tiny-en",
        injection_model: Optional[str] = "Tamarillo/injection-span-guard-tiny-en",
        toxicity_model: Optional[str] = "Tamarillo/toxicity-safety-guard-tiny-en",
        gibberish_model: Optional[str] = None,
        backend: str = "onnx",
        block_on_injection: bool = True,
        redact_pii: bool = True,
        injection_threshold: float = 0.50,
        pii_threshold: float = 0.50,
        toxicity_threshold: float = 0.50,
        safety_threshold: float = 0.80,
        gibberish_threshold: float = 0.70,
        threads: int = 4,
        _pii_guard: Any = None,
        _injection_guard: Any = None,
        _toxicity_guard: Any = None,
        _gibberish_guard: Any = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.backend = backend
        self.block_on_injection = block_on_injection
        self.redact_pii = redact_pii
        self.injection_threshold = float(injection_threshold)
        self.pii_threshold = float(pii_threshold)
        self.toxicity_threshold = float(toxicity_threshold)
        self.safety_threshold = float(safety_threshold)
        self.gibberish_threshold = float(gibberish_threshold)
        self.threads = int(threads)

        self.pii_guard = (
            _pii_guard
            if _pii_guard is not None
            else (PIISecretsGuard(model_id=pii_model, backend=backend, threads=self.threads) if pii_model else None)
        )
        self.injection_guard = (
            _injection_guard
            if _injection_guard is not None
            else (
                InjectionSpanGuard(model_id=injection_model, backend=backend, threads=self.threads)
                if injection_model
                else None
            )
        )
        self.toxicity_guard = (
            _toxicity_guard
            if _toxicity_guard is not None
            else (
                ToxicityGuard(
                    model_id=toxicity_model,
                    backend=backend,
                    toxicity_threshold=self.toxicity_threshold,
                    safety_threshold=self.safety_threshold,
                    threads=self.threads,
                )
                if toxicity_model
                else None
            )
        )
        self.gibberish_guard = (
            _gibberish_guard
            if _gibberish_guard is not None
            else (
                GibberishGuard(model_id=gibberish_model, backend=backend, threads=self.threads)
                if gibberish_model
                else None
            )
        )

    def _scan_text(self, text: str) -> str:
        if not text or not text.strip():
            return text

        if self.gibberish_guard is not None:
            gib_res = self.gibberish_guard.detect(text, threshold=self.gibberish_threshold)
            if gib_res.is_gibberish:
                raise ValueError(
                    f"Blocked by Tamarillo Gibberish Guard ({gib_res.label}: {gib_res.gibberish_prob:.2f})"
                )

        if self.toxicity_guard is not None:
            tox_res = self.toxicity_guard.detect(text)
            if tox_res.is_flagged:
                top_lbl = tox_res.flagged_labels[0] if tox_res.flagged_labels else "toxicity"
                top_score = float(tox_res.scores.get(top_lbl, 0.0))
                raise ValueError(f"Blocked by Tamarillo Toxicity Guard ({top_lbl}: {top_score:.2f})")

        if self.injection_guard is not None:
            inj_res = self.injection_guard.detect(text, threshold=self.injection_threshold)
            if inj_res.is_injection:
                if self.block_on_injection:
                    raise ValueError(
                        f"Blocked by Tamarillo Injection Span Guard ({len(inj_res.spans)} span(s), "
                        f"score={inj_res.doc_score:.2f})"
                    )
                text = inj_res.sanitized_text

        if self.pii_guard is not None and self.redact_pii:
            pii_res = self.pii_guard.redact(text, threshold=self.pii_threshold)
            if pii_res.entities:
                text = pii_res.redacted_text

        return text

    async def apply_guardrail(
        self,
        inputs: dict[str, Any],
        request_data: dict[str, Any],
        input_type: Literal["request", "response"],
        logging_obj: Optional[Any] = None,
    ) -> dict[str, Any]:
        """LiteLLM unified guardrail entrypoint supporting pre_call, during_call, and post_call."""
        texts = inputs.get("texts")
        if isinstance(texts, list):
            inputs["texts"] = [self._scan_text(t) if isinstance(t, str) else t for t in texts]
        return inputs

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict,
        call_type: Literal[
            "completion",
            "text_completion",
            "embeddings",
            "image_generation",
            "moderation",
            "audio_transcription",
        ],
    ) -> Optional[Union[Exception, str, dict]]:
        for msg in data.get("messages", []):
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = self._scan_text(content)
            elif isinstance(content, list):
                for part in content:
                    if isinstance(part, dict) and isinstance(part.get("text"), str):
                        part["text"] = self._scan_text(part["text"])
        return data
