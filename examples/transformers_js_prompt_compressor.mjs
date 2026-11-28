/**
 * Client-side / Node.js 8K-context extractive prompt compression using
 * @huggingface/transformers (ONNX Runtime / WebAssembly) with Apache-2.0
 * Tamarillo/prompt-compressor-tiny-en (61 MB FP16) or prompt-compressor-small (256 MB q8).
 *
 * Install: npm install @huggingface/transformers
 * Run:     node examples/transformers_js_prompt_compressor.mjs
 */
import { AutoTokenizer, AutoModelForTokenClassification } from "@huggingface/transformers";

const MODEL_ID = process.env.TAMARILLO_PC_MODEL || "Tamarillo/prompt-compressor-tiny-en";
const DTYPE = MODEL_ID.includes("tiny-en") ? "fp16" : "q8";

function sigmoid(x) {
  const xc = Math.max(-40, Math.min(40, x));
  return 1 / (1 + Math.exp(-xc));
}

export async function compressPrompt(text, rate = 0.5) {
  const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
  const model = await AutoModelForTokenClassification.from_pretrained(MODEL_ID, { dtype: DTYPE });
  const enc = await tokenizer(text, { truncation: true, max_length: 2048 });
  const { logits } = await model(enc);

  const ids = Array.from(enc.input_ids.data, (x) => Number(x));
  const specialIds = new Set(
    [tokenizer.cls_token_id, tokenizer.sep_token_id, tokenizer.bos_token_id, tokenizer.eos_token_id, tokenizer.pad_token_id]
      .filter((v) => v !== undefined && v !== null)
      .map(Number)
  );

  const groups = [];
  for (let i = 0; i < ids.length; i++) {
    if (specialIds.has(ids[i])) continue;
    const pKeep = sigmoid(logits.data[i * 2 + 1] - logits.data[i * 2]);
    const piece = tokenizer.decode([ids[i]], { skip_special_tokens: true });
    if (groups.length === 0 || /^\s/.test(piece)) {
      groups.push({ ids: [ids[i]], probs: [pKeep] });
    } else {
      groups[groups.length - 1].ids.push(ids[i]);
      groups[groups.length - 1].probs.push(pKeep);
    }
  }

  const words = groups
    .map((g) => ({
      text: tokenizer.decode(g.ids, { skip_special_tokens: true }).trim(),
      prob: g.probs.reduce((a, b) => a + b, 0) / g.probs.length,
    }))
    .filter((w) => w.text.length > 0);

  const k = Math.max(1, Math.min(words.length, Math.round(words.length * rate)));
  const thr = [...words.map((w) => w.prob)].sort((a, b) => b - a)[k - 1];
  const kept = words.filter((w) => w.prob >= thr).slice(0, k).map((w) => w.text);
  return {
    compressed_prompt: kept.join(" "),
    origin_words: words.length,
    compressed_words: kept.length,
    ratio: `${(words.length / Math.max(kept.length, 1)).toFixed(2)}x`,
  };
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const sample =
    'Kubernetes cluster telemetry dump archived by periodic observability cron job for standard compliance retention. {"incident_id": "INC-48291", "pod": "checkout-svc", "reason": "OOMKilled", "memory_mb": 4096} Routine metrics scraping and TLS certificate checks remained within SLA targets.';
  const res = await compressPrompt(sample, 0.5);
  console.log(JSON.stringify(res, null, 2));
}
