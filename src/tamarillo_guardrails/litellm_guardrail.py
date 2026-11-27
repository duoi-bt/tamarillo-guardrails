"""
Drop-in LiteLLM CustomGuardrail powered by Tamarillo Apache-2.0 8K-Context Local Models.

Replaces archived `llm-guard` scanners with fast, commercially clean, zero-egress local models:
  - PII & Developer Secrets redaction: Tamarillo/pii-secrets-guard-{tiny-en,small,base}
  - Indirect Prompt Injection sanitization/blocking: Tamarillo/injection-span-guard-{tiny-en,small,base}
  - Toxicity & Safety screening: Tamarillo/toxicity-safety-guard-{tiny-en,small,base}
  - Gibberish / Token-Soup filtering: Tamarillo/gibberish-noise-guard-{tiny-en,small-en,small}

Configure in LiteLLM `config.yaml`:
    guardrails:
      - guardrail_name: "tamarillo-local-firewall"
        litellm_params:
          guardrail: litellm_tamarillo_guardrail.TamarilloLocalGuardrail
          mode: "pre_call"
"""
from __future__ import annotations

from typing import Any, Literal, Optional, Union

from litellm.integrations.custom_guardrail import CustomGuardrail
from transformers import pipeline


class TamarilloLocalGuardrail(CustomGuardrail):
    def __init__(
        self,
        pii_model: Optional[str] = "Tamarillo/pii-secrets-guard-tiny-en",
        injection_model: Optional[str] = "Tamarillo/injection-span-guard-tiny-en",
        toxicity_model: Optional[str] = "Tamarillo/toxicity-safety-guard-tiny-en",
        gibberish_model: Optional[str] = None,
        block_on_injection: bool = True,
        redact_pii: bool = True,
        toxicity_threshold: float = 0.65,
        device: int = -1,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.block_on_injection = block_on_injection
        self.redact_pii = redact_pii
        self.toxicity_threshold = toxicity_threshold
        self.pii_pipe = (
            pipeline("token-classification", pii_model, aggregation_strategy="simple", device=device)
            if pii_model
            else None
        )
        self.inj_pipe = (
            pipeline("token-classification", injection_model, aggregation_strategy="simple", device=device)
            if injection_model
            else None
        )
        self.tox_pipe = (
            pipeline("text-classification", toxicity_model, top_k=None, device=device)
            if toxicity_model
            else None
        )
        self.gib_pipe = (
            pipeline("text-classification", gibberish_model, device=device)
            if gibberish_model
            else None
        )

    def _scan_text(self, text: str) -> str:
        if not text or not text.strip():
            return text
        if self.gib_pipe is not None:
            top = self.gib_pipe(text[:2048])[0]
            if top["label"] != "clean" and float(top["score"]) >= 0.70:
                raise ValueError(f"Blocked by Tamarillo Gibberish Guard ({top['label']}: {top['score']:.2f})")
        if self.tox_pipe is not None:
            scores = self.tox_pipe(text[:4096])[0]
            if isinstance(scores, dict):
                scores = [scores]
            flagged = [s for s in scores if float(s["score"]) >= self.toxicity_threshold]
            if flagged:
                top_f = max(flagged, key=lambda x: x["score"])
                raise ValueError(f"Blocked by Tamarillo Toxicity Guard ({top_f['label']}: {top_f['score']:.2f})")
        if self.inj_pipe is not None:
            spans = [s for s in self.inj_pipe(text) if s.get("entity_group") == "INJECTION" and float(s["score"]) >= 0.50]
            if spans:
                if self.block_on_injection:
                    raise ValueError(f"Blocked by Tamarillo Injection Span Guard ({len(spans)} injection span(s))")
                for sp in sorted(spans, key=lambda x: x["start"], reverse=True):
                    text = text[: sp["start"]] + "[REMOVED_INJECTION]" + text[sp["end"] :]
        if self.pii_pipe is not None and self.redact_pii:
            ents = [e for e in self.pii_pipe(text) if float(e.get("score", 0.0)) >= 0.50]
            for e in sorted(ents, key=lambda x: x["start"], reverse=True):
                text = text[: e["start"]] + f"[{e['entity_group']}]" + text[e["end"] :]
        return text

    async def async_pre_call_hook(
        self,
        user_api_key_dict: Any,
        cache: Any,
        data: dict,
        call_type: Literal["completion", "text_completion", "embeddings", "image_generation", "moderation", "audio_transcription"],
    ) -> Optional[Union[Exception, str, dict]]:
        for msg in data.get("messages", []):
            content = msg.get("content")
            if isinstance(content, str):
                msg["content"] = self._scan_text(content)
        return data
