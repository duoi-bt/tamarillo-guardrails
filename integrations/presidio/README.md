# Tamarillo PII & Secrets Guard for Microsoft Presidio

Apache-2.0 long-context (up to 8,192 tokens) token-classification models for Microsoft Presidio that detect 21 canonical PII, PHI, and developer secret entity types (`PERSON`, `EMAIL_ADDRESS`, `PHONE_NUMBER`, `US_SSN`, `CREDIT_CARD`, `IBAN_CODE`, `IP_ADDRESS`, plus `SECRET_API_KEY`, `SECRET_AUTH_TOKEN`, `SECRET_PASSWORD`, `SECRET_DATABASE_URI`, and `SECRET_PRIVATE_KEY`).

## Available Models (Apache-2.0, PyTorch + ONNX)

| Model | Backbone | Params | Languages | ONNX / WASM |
| :--- | :--- | :---: | :--- | :--- |
| [`Tamarillo/pii-secrets-guard-tiny-en`](https://huggingface.co/Tamarillo/pii-secrets-guard-tiny-en) | Ettin-32M | 32M | English | FP32 / FP16 / INT8 |
| [`Tamarillo/pii-secrets-guard-small`](https://huggingface.co/Tamarillo/pii-secrets-guard-small) | mmBERT-small | 141M | Multilingual (10 langs) | FP32 / FP16 / INT8 |
| [`Tamarillo/pii-secrets-guard-base`](https://huggingface.co/Tamarillo/pii-secrets-guard-base) | mmBERT-base | 307M | Multilingual (10 langs) | FP32 / FP16 |

Companion open Apache-2.0 dataset: [`Tamarillo/agent-pii-secrets-2026`](https://huggingface.co/datasets/Tamarillo/agent-pii-secrets-2026).

---

## Option 1: Native Presidio `TransformersNlpEngine` (YAML or Python)

Works directly with `presidio-analyzer[transformers]` using [`presidio_tamarillo_config.yaml`](presidio_tamarillo_config.yaml):

```bash
pip install "presidio-analyzer[transformers]" "transformers>=4.48,<5"
python -m spacy download en_core_web_sm
```

```python
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider

provider = NlpEngineProvider(conf_file="integrations/presidio/presidio_tamarillo_config.yaml")
nlp_engine = provider.create_engine()
analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])

results = analyzer.analyze(
    text="Contact Elena Vargas at elena.vargas@acme.io (key sk-proj-AbCdEf1234567890GhIjKlMnOpQrStUvWxYz)",
    language="en",
)
print(results)
```

Or generate the configuration dict in Python via `build_transformers_nlp_engine_config`:

```python
from presidio_analyzer import AnalyzerEngine
from presidio_analyzer.nlp_engine import NlpEngineProvider
from tamarillo_guardrails.presidio import build_transformers_nlp_engine_config

cfg = build_transformers_nlp_engine_config(
    model_id="Tamarillo/pii-secrets-guard-small",  # multilingual 141M tier
    lang_code="en",
)
nlp_engine = NlpEngineProvider(nlp_configuration=cfg).create_engine()
analyzer = AnalyzerEngine(nlp_engine=nlp_engine, supported_languages=["en"])
```

---

## Option 2: Custom `TamarilloPiiSecretsRecognizer` (`EntityRecognizer`)

Attach Tamarillo alongside Presidio's built-in pattern recognizers without replacing the default spaCy NLP engine:

```python
from presidio_analyzer import AnalyzerEngine
from tamarillo_guardrails.presidio import TamarilloPiiSecretsRecognizer

analyzer = AnalyzerEngine()
analyzer.registry.add_recognizer(
    TamarilloPiiSecretsRecognizer(model_id="Tamarillo/pii-secrets-guard-tiny-en")
)

results = analyzer.analyze(
    text="Contact Elena Vargas at elena.vargas@acme.io (DB postgres://admin:s3cr3t@db.internal:5432/prod)",
    language="en",
)
print(results)
```
