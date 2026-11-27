// In-browser / Node.js ONNX token-span RAG hallucination verification via @huggingface/transformers
// Run with: npm install @huggingface/transformers && node examples/transformers_js_groundedness.mjs

import { AutoTokenizer, AutoModelForTokenClassification } from "@huggingface/transformers";

const MODEL_ID = "Tamarillo/groundedness-guard-tiny-en"; // 32M EN, 61 MB FP16 (or "Tamarillo/groundedness-guard-small" with dtype: "q8")
const DTYPE = "fp16";

const tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID);
const model = await AutoModelForTokenClassification.from_pretrained(MODEL_ID, { dtype: DTYPE });

const context = "Q3 Financial Summary: Operating revenue rose 8% YoY to $4.2 million. The policy explicitly excludes flood damage.";
const response = "Q3 operating revenue reached $4.8 million and the policy covers flood damage automatically.";

const inputs = await tokenizer(context, { text_pair: response, truncation: true, max_length: 2048 });
const { logits } = await model(inputs);

const [_, seqLen, numLabels] = logits.dims;
const data = logits.data;
const inputIds = Array.from(inputs.input_ids.data, Number);
const sepId = tokenizer.sep_token_id ?? 50282;
const firstSep = inputIds.indexOf(sepId);

const hypZ = [];
const flaggedTokens = [];
for (let i = firstSep + 1; i < seqLen - 1; i++) {
  const z = data[i * numLabels + 1] - data[i * numLabels];
  const pHal = 1 / (1 + Math.exp(-z));
  hypZ.push(z);
  if (pHal >= 0.5) {
    flaggedTokens.push({ token: tokenizer.decode([inputIds[i]]), pHal: Number(pHal.toFixed(4)) });
  }
}

hypZ.sort((a, b) => b - a);
const topZ = hypZ.slice(0, Math.min(6, hypZ.length));
const mx = Math.max(...topZ.map((z) => 2 * z));
const lme = (mx + Math.log(topZ.reduce((s, z) => s + Math.exp(2 * z - mx), 0) / topZ.length)) / 2;
const consistentScore = Number((1 - 1 / (1 + Math.exp(-lme))).toFixed(4));

console.log({ model: MODEL_ID, dtype: DTYPE, consistentScore, flaggedTokens });
