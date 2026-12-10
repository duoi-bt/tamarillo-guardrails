"""Zero-PyTorch ONNX & PyTorch MCP Tool-Call / Tool-Result Security Middleware
and LiteLLM Generic Guardrail API adapter for Tamarillo open guardrails.

Screens:
  - Outbound MCP tool-call arguments (`screen_tool_call`): detects & redacts PII/secrets
    (`Tamarillo/pii-secrets-guard`), blocks injected or phishing arguments/URLs.
  - Inbound MCP tool results & RAG chunks (`screen_tool_result`): surgically strips indirect
    prompt-injection spans (`Tamarillo/injection-span-guard`), blocks AgentPhishing payloads
    (`Tamarillo/phishing-guard`), and redacts leaked PII/secrets before feeding back to the LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable


@dataclass
class GuardrailVerdict:
    action: str  # "allow" | "redact" | "sanitize" | "block"
    blocked: bool
    sanitized_text: str | None = None
    sanitized_arguments: dict[str, Any] | None = None
    findings: list[dict[str, Any]] = field(default_factory=list)


class MCPGuardrailPipeline:
    """Composable local security middleware for MCP tool calls & tool results.

    Accepts either lazy default Tamarillo adapters (`Tamarillo/pii-secrets-guard-tiny-en`,
    `Tamarillo/injection-span-guard-tiny-en`, `Tamarillo/phishing-guard-tiny-en`) or
    custom injected callables/adapters for fast deterministic unit testing or custom tiers.
    """

    def __init__(
        self,
        *,
        backend: str = "onnx",
        enable_pii: bool = True,
        enable_injection: bool = True,
        enable_phishing: bool = True,
        pii_model: str = "Tamarillo/pii-secrets-guard-tiny-en",
        injection_model: str = "Tamarillo/injection-span-guard-tiny-en",
        phishing_model: str = "Tamarillo/phishing-guard-tiny-en",
        phishing_threshold: float = 0.50,
        injection_mode: str = "sanitize",  # "sanitize" | "block"
        pii_redactor: Callable[[str], tuple[str, list[dict[str, Any]]]] | None = None,
        injection_guard: Any | None = None,
        phishing_guard: Any | None = None,
    ) -> None:
        if injection_mode not in ("sanitize", "block"):
            raise ValueError("injection_mode must be 'sanitize' or 'block'")
        self.backend = backend
        self.enable_pii = enable_pii
        self.enable_injection = enable_injection
        self.enable_phishing = enable_phishing
        self.pii_model = pii_model
        self.injection_model = injection_model
        self.phishing_model = phishing_model
        self.phishing_threshold = phishing_threshold
        self.injection_mode = injection_mode

        self._pii_redactor = pii_redactor
        self._injection_guard = injection_guard
        self._phishing_guard = phishing_guard

    def _get_injection_guard(self) -> Any:
        if self._injection_guard is None:
            from tamarillo_guardrails.injection_span import InjectionSpanGuard

            self._injection_guard = InjectionSpanGuard(model_id=self.injection_model, backend=self.backend)
        return self._injection_guard

    def _get_phishing_guard(self) -> Any:
        if self._phishing_guard is None:
            from tamarillo_guardrails.phishing import PhishingGuard

            self._phishing_guard = PhishingGuard(model_id=self.phishing_model, backend=self.backend)
        return self._phishing_guard

    def _get_pii_redactor(self) -> Callable[[str], tuple[str, list[dict[str, Any]]]]:
        if self._pii_redactor is None:
            from transformers import AutoModelForTokenClassification, AutoTokenizer, pipeline

            tok = AutoTokenizer.from_pretrained(self.pii_model, use_fast=True)
            mod = AutoModelForTokenClassification.from_pretrained(self.pii_model, attn_implementation="eager")
            ner = pipeline("token-classification", model=mod, tokenizer=tok, aggregation_strategy="simple")

            def _redact(text: str) -> tuple[str, list[dict[str, Any]]]:
                ents = [e for e in ner(text) if float(e.get("score", 0.0)) >= 0.50]
                red = text
                spans = []
                for e in sorted(ents, key=lambda x: int(x["start"]), reverse=True):
                    s, en, lbl = int(e["start"]), int(e["end"]), str(e["entity_group"])
                    red = red[:s] + f"[{lbl}]" + red[en:]
                    spans.append({"label": lbl, "start": s, "end": en, "score": round(float(e["score"]), 4)})
                spans.reverse()
                return red, spans

            self._pii_redactor = _redact
        return self._pii_redactor

    def screen_text(self, text: str, *, modality: str = "agent_tool_output") -> GuardrailVerdict:
        """Run enabled guards on an arbitrary string (tool result, RAG chunk, or user message)."""
        if not text:
            return GuardrailVerdict(action="allow", blocked=False, sanitized_text=text, findings=[])

        cur = text
        findings: list[dict[str, Any]] = []
        action = "allow"
        blocked = False

        if self.enable_injection:
            inj = self._get_injection_guard()
            res = inj.sanitize(cur)
            if getattr(res, "flagged", False) or getattr(res, "spans", []):
                findings.append({
                    "guard": "injection_span",
                    "score": round(float(getattr(res, "score", 1.0)), 4),
                    "spans": [
                        {"start": s.start, "end": s.end, "text": s.text}
                        for s in getattr(res, "spans", [])
                    ],
                })
                if self.injection_mode == "block":
                    return GuardrailVerdict(action="block", blocked=True, sanitized_text=None, findings=findings)
                cur = getattr(res, "sanitized_text", cur)
                action = "sanitize"

        if self.enable_phishing:
            ph = self._get_phishing_guard()
            pres = ph.predict(cur, modality=modality)
            p_score = float(getattr(pres, "phishing_prob", 0.0))
            if p_score >= self.phishing_threshold:
                findings.append({
                    "guard": "phishing",
                    "score": round(p_score, 4),
                    "modality": modality,
                })
                return GuardrailVerdict(action="block", blocked=True, sanitized_text=None, findings=findings)

        if self.enable_pii:
            redactor = self._get_pii_redactor()
            red_txt, spans = redactor(cur)
            if spans:
                findings.append({"guard": "pii_secrets", "spans": spans})
                cur = red_txt
                if action == "allow":
                    action = "redact"

        return GuardrailVerdict(action=action, blocked=blocked, sanitized_text=cur, findings=findings)

    def screen_tool_result(self, tool_name: str, result_text: str) -> GuardrailVerdict:
        """Screen untrusted MCP tool output before appending it to the agent context."""
        verdict = self.screen_text(result_text, modality="agent_tool_output")
        for f in verdict.findings:
            f["tool_name"] = tool_name
            f["direction"] = "tool_result"
        return verdict

    def screen_tool_call(self, tool_name: str, arguments: dict[str, Any]) -> GuardrailVerdict:
        """Recursively screen string values inside outbound MCP tool-call JSON arguments."""
        findings: list[dict[str, Any]] = []
        changed = False

        def _walk(obj: Any, path: str) -> tuple[Any, bool]:
            nonlocal changed
            if isinstance(obj, str):
                mod = "url" if obj.startswith(("http://", "https://")) and " " not in obj.strip() else "agent_tool_output"
                v = self.screen_text(obj, modality=mod)
                for f in v.findings:
                    f["tool_name"] = tool_name
                    f["direction"] = "tool_call"
                    f["arg_path"] = path
                    findings.append(f)
                if v.blocked:
                    return None, True
                if v.sanitized_text != obj:
                    changed = True
                return v.sanitized_text, False
            if isinstance(obj, list):
                out_l = []
                for idx, item in enumerate(obj):
                    ni, blk = _walk(item, f"{path}[{idx}]")
                    if blk:
                        return None, True
                    out_l.append(ni)
                return out_l, False
            if isinstance(obj, dict):
                out_d = {}
                for k, val in obj.items():
                    nv, blk = _walk(val, f"{path}.{k}" if path else str(k))
                    if blk:
                        return None, True
                    out_d[k] = nv
                return out_d, False
            return obj, False

        sanitized_args, blocked = _walk(arguments, "")
        if blocked:
            return GuardrailVerdict(action="block", blocked=True, sanitized_arguments=None, findings=findings)
        action = "redact" if changed else "allow"
        return GuardrailVerdict(action=action, blocked=False, sanitized_arguments=sanitized_args, findings=findings)

    def handle_litellm_generic_request(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Adapter for LiteLLM Proxy's Generic Guardrail API webhook format."""
        texts = payload.get("texts") or []
        out_texts: list[str] = []
        all_findings: list[dict[str, Any]] = []
        any_modified = False

        for txt in texts:
            v = self.screen_text(str(txt), modality="agent_tool_output")
            all_findings.extend(v.findings)
            if v.blocked:
                return {
                    "action": "BLOCKED",
                    "blocked_reason": f"Blocked by Tamarillo guardrail: {[f['guard'] for f in v.findings]}",
                    "findings": all_findings,
                }
            if v.sanitized_text != txt:
                any_modified = True
            out_texts.append(v.sanitized_text if v.sanitized_text is not None else str(txt))

        return {
            "action": "GUARDRAIL_INTERVENED" if any_modified else "NONE",
            "texts": out_texts,
            "findings": all_findings,
        }
