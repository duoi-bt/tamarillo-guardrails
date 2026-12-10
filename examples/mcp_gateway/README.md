# MCP Tool-Call / Tool-Result Security Gateway & LiteLLM Generic Guardrail Webhook

Screen untrusted **MCP tool results** (indirect prompt injection, AgentPhishing links, leaked PII/secrets) and outbound **MCP tool-call arguments** locally using Tamarillo's Apache-2.0 ONNX models — zero API keys, zero PyTorch required for ONNX mode.

## 1. Python / FastMCP Middleware (`MCPGuardrailPipeline`)

```python
from tamarillo_guardrails import MCPGuardrailPipeline

gw = MCPGuardrailPipeline(
    backend="onnx",
    pii_model="Tamarillo/pii-secrets-guard-tiny-en",       # v2.1: 32M, 9.1 ms CPU, 0.989 #1 Agent Secrets
    injection_model="Tamarillo/injection-span-guard-tiny-en",
    phishing_model="Tamarillo/phishing-guard-tiny-en",
    injection_mode="sanitize",  # surgically strips injected spans instead of dropping the whole tool result!
)

# Screen outbound MCP tool-call arguments (recursively redacts secrets & blocks phishing URLs)
call_verdict = gw.screen_tool_call("http_fetch", {"url": "https://docs.python.org", "note": "owner: elena@acme.io"})

# Screen inbound MCP tool results before returning them to the LLM
res_verdict = gw.screen_tool_result("http_fetch", tool_output_text)
if res_verdict.blocked:
    raise PermissionError(f"Blocked by Tamarillo: {res_verdict.findings}")
safe_output = res_verdict.sanitized_text
```

## 2. LiteLLM Proxy Generic Guardrail API

Use `gw.handle_litellm_generic_request(payload)` inside any FastAPI/Starlette/Flask endpoint and point LiteLLM Proxy at it via `generic_guardrail_api`:

```yaml
guardrails:
  - guardrail_name: "tamarillo-local-guardrail"
    litellm_params:
      guardrail: generic_guardrail_api
      mode: pre_call
      api_base: "http://localhost:8085/guardrail"
```
