import { knowledge, quickFacts } from "./knowledge.mjs";

export const COMPONENTS = {
  estimate: { name: "Complexity estimator", icon: "scan", units: 1 },
  retrieval: { name: "Handbook retrieval", icon: "database", units: 3 },
  calculate: { name: "Calculator", icon: "calculator", units: 2 },
  media: { name: "Media analyzer", icon: "image", units: 4 },
  respond: { name: "Local responder", icon: "cpu", units: 2 },
  verify: { name: "Evidence verifier", icon: "shield", units: 3 },
  deep: { name: "Expanded retrieval", icon: "layers", units: 5 },
  gemini: { name: "Gemini", icon: "sparkles", units: 8 },
};

const stop = new Set("a an are as at be by can could do does for from get have how i if in is it me my of on or our should that the their to was we what when where which who why will with would you your please northstar tell long many much rule policy".split(" "));
const stem = word => word.length > 3 ? word.replace(/(?:ies|s)$/, suffix => suffix === "ies" ? "y" : "") : word;
const terms = text => (text.toLowerCase().match(/[a-z0-9]+/g) || []).filter(word => !stop.has(word)).map(stem);
const indices = [knowledge.filter(doc => !doc.deep), knowledge].map(docs => {
  const indexed = docs.map(doc => ({ doc, tokens: terms(doc.topic + " " + doc.title) }));
  const average = indexed.reduce((sum, item) => sum + item.tokens.length, 0) / indexed.length;
  const frequencies = new Map();
  for (const { tokens } of indexed) for (const word of new Set(tokens)) frequencies.set(word, (frequencies.get(word) || 0) + 1);
  return { indexed, average, frequencies };
});

function retrieve(prompt, full = false) {
  const query = [...new Set(terms(prompt))];
  const { indexed, average, frequencies } = indices[Number(full)];
  const ranked = indexed.map(({ doc, tokens }) => {
    let score = 0;
    let hits = 0;
    for (const word of query) {
      const count = tokens.filter(token => token === word).length;
      if (!count) continue;
      hits++;
      const df = frequencies.get(word);
      const idf = Math.log(1 + (indexed.length - df + 0.5) / (df + 0.5));
      score += idf * count * 2.2 / (count + 1.2 * (0.25 + 0.75 * tokens.length / average));
    }
    return { ...doc, score, hits };
  }).filter(doc => doc.hits).sort((a, b) => b.score - a.score);
  const [first, second] = ranked;
  if (!first || first.hits < 2) return { kind: "unknown", confidence: 0.28, sources: [] };

  // The refund docs share vocabulary. An explicit plan is required to distinguish them.
  if (first.id.startsWith("billing-") && /refund/i.test(prompt) && !/\b(annual|yearly|monthly)\b/i.test(prompt)) {
    return { kind: "clarify", text: "Is this for an annual plan or a monthly subscription? Northstar has different refund policies for each.", confidence: 0.76, sources: [] };
  }
  const recognizable = query.filter(word => indices[1].frequencies.has(word)).length;
  if (first.hits / recognizable < 0.55) return { kind: "unknown", confidence: 0.37, sources: [] };
  const margin = second ? (first.score - second.score) / first.score : 1;
  if (first.hits === 2 && margin < 0.2) return { kind: "unknown", confidence: 0.39, sources: [] };

  const primary = first.facts[0];
  const askedChannel = /\b(where|submit|request a refund)\b/i.test(prompt) && first.id === "billing-annual";
  const askedLink = /\b(link|expire)\b/i.test(prompt) && first.id === "workspace-export";
  const facts = askedChannel || askedLink ? first.facts : [primary];
  return {
    kind: "grounded", text: facts.map(fact => fact.text).join(" "), confidence: Math.min(0.97, 0.72 + first.hits * 0.042 + margin * 0.06),
    sources: [{ id: first.id, title: first.title, section: first.section }], factKeys: facts.map(fact => fact.key)
  };
}

const percentage = /(\d*\.?\d+)\s*(?:%|percent)\s+of\s+\$?(\d*\.?\d+)/i;

function arithmeticInput(prompt) {
  const normalized = prompt.replace(/×/g, "*").replace(/÷/g, "/").replace(/−/g, "-")
    .replace(/\bmultiplied by\b/gi, "*").replace(/\bdivided by\b/gi, "/").replace(/\bplus\b/gi, "+").replace(/\bminus\b/gi, "-")
    .replace(/(\d)\s+x\s+(?=\d)/gi, "$1 * ").replace(/\b(\d{1,3}(?:,\d{3})+)(?!\d)/g, value => value.replaceAll(",", ""));
  const match = normalized.match(percentage);
  if (match) return `(${match[1]} / 100) * ${match[2]}`;
  const spans = normalized.match(/[\d.()+*/%\s^-]{3,}/g) || [];
  return spans.map(span => span.trim().replace(/\.$/, "")).find(span =>
    /^[\d.(+-]/.test(span) && /\d\s*[+*/%^\-]\s*[+\-.(\d]/.test(span) && /[\d)]$/.test(span)) || null;
}

export function calculate(expression) {
  if (!expression || expression.length > 120) return null;
  const tokens = expression.match(/\d+\.?\d*|\.\d+|[+\-*/%^()]/g) || [];
  if (tokens.join("") !== expression.replace(/\s/g, "") || tokens.length > 60) return null;
  let position = 0;
  const priority = { "+": 1, "-": 1, "*": 2, "/": 2, "%": 2, "^": 3 };
  const apply = { "+": (a, b) => a + b, "-": (a, b) => a - b, "*": (a, b) => a * b,
    "/": (a, b) => a / b, "%": (a, b) => a % b, "^": (a, b) => a ** b };
  function parse(minimum = 1) {
    const token = tokens[position++];
    let value;
    if (token === "(") {
      value = parse();
      if (tokens[position++] !== ")") throw new Error("Unclosed parenthesis");
    } else if (token === "+" || token === "-") {
      value = (token === "-" ? -1 : 1) * parse(3);
    } else if (token && /^\.?\d/.test(token)) {
      value = Number(token);
    } else {
      throw new Error("Expected a number");
    }
    while (priority[tokens[position]] >= minimum) {
      const operator = tokens[position++];
      const right = parse(priority[operator] + (operator === "^" ? 0 : 1));
      value = apply[operator](value, right);
    }
    return value;
  }
  try {
    const result = parse();
    return position === tokens.length && Number.isFinite(result) && Math.abs(result) < 1e15 ? Number(result.toPrecision(12)) : null;
  } catch {
    return null;
  }
}

const policies = /\b(northstar|refund|retention|audit logs?|residency|prorat\w*|api (?:key|credential)|workspace|priority support|enterprise support|sso|saml|notification digest|deleted project|guest permissions?)\b/i;
const highStakes = /\b(dose|dosage|chest pain|medical|medication|symptoms|prescribe|diagnos\w*|lawsuit|legal advice|guaranteed return|invest my|my savings|dangerous|emergency)\b/i;
const mathLanguage = /\b(calculate|compute|evaluate|solve|plus|minus|percent|multiplied|divided)\b/i;

function estimate(prompt, attachment) {
  const expression = arithmeticInput(prompt);
  const risk = highStakes.test(prompt);
  const policy = policies.test(prompt);
  const media = Boolean(attachment);
  const math = !media && Boolean(expression || mathLanguage.test(prompt));
  const signals = [];
  if (risk) signals.push("High-stakes wording");
  if (policy) signals.push("Handbook terms");
  if (math) signals.push("Numerical expression");
  if (media) signals.push(attachment.type === "image" ? "Image attachment" : "Audio attachment");
  if (!signals.length) signals.push("General text request");
  const route = risk ? "Cautious review" : media ? "Multimodal" : policy && math ? "Hybrid" : policy ? "Grounded RAG" : math ? "Tool-assisted" : "Direct";
  return { route, signals, risk, policy, math, media, expression, complexity: risk ? "High" : (media || policy || math) ? "Moderate" : "Low" };
}

function analyzeMedia(attachment) {
  if (!attachment) return null;
  if (attachment.type === "image" && attachment.rgb?.length) {
    const groups = { red: 0, green: 0, blue: 0, neutral: 0 };
    for (const [r, g, b] of attachment.rgb) {
      const top = Math.max(r, g, b);
      const bottom = Math.min(r, g, b);
      const color = top - bottom < 38 ? "neutral" : top === r ? "red" : top === g ? "green" : "blue";
      groups[color]++;
    }
    const [color, count] = Object.entries(groups).sort((a, b) => b[1] - a[1])[0];
    const share = count / attachment.rgb.length;
    return { kind: "media", confidence: share >= 0.65 ? 0.98 : 0.85, color,
      text: `The image is ${attachment.width} × ${attachment.height} pixels. Its dominant color group is ${color} (${Math.round(share * 100)}% of sampled pixels).`, sources: [] };
  }
  if (attachment.type === "audio" && attachment.samples?.length > 3 && attachment.sampleRate > 0) {
    const data = attachment.samples;
    let energy = 0;
    let crossings = 0;
    for (let index = 0; index < data.length; index++) {
      energy += data[index] ** 2;
      if (index && data[index - 1] <= 0 && data[index] > 0) crossings++;
    }
    const duration = attachment.duration || data.length / attachment.sampleRate;
    const rms = Math.sqrt(energy / data.length);
    const frequency = Math.round(crossings * attachment.sampleRate / (data.length - 1));
    const tone = rms < 0.0001 ? "The analyzed audio is effectively silent." : `The measured zero-crossing rate is about ${frequency} Hz.`;
    return { kind: "media", confidence: 0.98, frequency, text: `The audio is ${duration.toFixed(2)} seconds long at ${attachment.sampleRate.toLocaleString("en-US")} Hz. ${tone}`, sources: [] };
  }
  return { kind: "unknown", confidence: 0.2, sources: [] };
}

function compose(prompt, plan, evidence) {
  if (plan.risk) return { kind: "risk", text: "This is a high-stakes question. Ask a qualified professional who can review your situation. If you're facing immediate danger, contact local emergency services.", confidence: 0.32, sources: [] };
  if (plan.media) return evidence.media ?? { kind: "unknown", confidence: 0.2, sources: [] };
  if (plan.math && plan.policy && evidence.retrieval?.kind === "grounded" && evidence.calculation !== null) {
    const formula = plan.expression;
    return { ...evidence.retrieval, kind: "hybrid", value: evidence.calculation, expression: formula,
      text: `${evidence.retrieval.text} The calculation ${formula} equals ${evidence.calculation}.` };
  }
  if (plan.math && !plan.policy && evidence.calculation !== null) {
    return { kind: "calculation", value: evidence.calculation, expression: plan.expression,
      text: `${plan.expression} = ${evidence.calculation}`, confidence: 0.99, sources: [] };
  }
  if (plan.policy) return evidence.retrieval ?? { kind: "unknown", confidence: 0.25, sources: [] };
  const fact = quickFacts.find(fact => fact.aliases.some(pattern => pattern.test(prompt)));
  if (fact && !plan.math) return { kind: "fact", text: fact.answer, confidence: 0.96, sources: [] };
  return { kind: "unknown", confidence: 0.24, sources: [] };
}

function verify(prompt, plan, answer) {
  if (plan.risk) return { action: "safe", note: "High-stakes gate confirmed an advisory-only response." };
  if (answer.kind === "clarify") return { action: "clarify", note: "Two plans have materially different policy terms." };
  if (["hybrid", "grounded"].includes(answer.kind)) {
    const source = knowledge.find(doc => doc.id === answer.sources[0]?.id);
    const valid = source && answer.factKeys.length > 0 && answer.factKeys.every(key => source.facts.some(fact => fact.key === key && answer.text.includes(fact.text)));
    if (!valid) return { action: "abstain", note: "The draft could not be matched to its cited source." };
    if (answer.kind === "hybrid" && calculate(plan.expression) !== answer.value) return { action: "abstain", note: "The numerical result failed validation." };
    return { action: "accept", note: "Every policy claim matched its cited handbook entry." };
  }
  if (answer.kind === "calculation") return calculate(plan.expression) === answer.value
    ? { action: "accept", note: "The arithmetic result was reproduced." }
    : { action: "abstain", note: "The arithmetic result failed validation." };
  if (answer.kind === "media" || answer.kind === "fact") return { action: "accept", note: "No conflicting evidence was found." };
  return { action: "escalate", note: plan.policy ? "The current index lacks sufficient evidence." : "The local responder lacks sufficient evidence." };
}

export function createHistory() {
  const averages = new Map();
  return {
    expected(id) { return averages.get(id) ?? (id === "gemini" ? 2200 : 1); },
    observe(id, milliseconds) {
      const prior = averages.get(id);
      averages.set(id, prior === undefined ? milliseconds : prior * 0.75 + milliseconds * 0.25);
    },
  };
}

const edge = (from, to) => ({ from, to });
export async function runInference({
  prompt, attachment, mode = "adaptive", budget = 22, deadlineMs = 8000,
  threshold = 0.87, provider = null, onUpdate = () => {}, history = null
}) {
  if (typeof prompt !== "string" || (!prompt.trim() && !attachment)) throw new Error("Enter a prompt or attach a file to run inference.");
  prompt = prompt.trim().slice(0, 3000);
  const started = performance.now();
  const state = { mode, nodes: [], edges: [], units: 0, calls: 0, tokens: null, budget, deadlineMs, escalated: false, events: [] };
  let sequence = 0;
  const publish = () => onUpdate({ ...state, nodes: state.nodes.map(node => ({ ...node })), edges: [...state.edges], events: [...state.events] });
  const queue = (component, parents = [], phase = "") => {
    const id = `${component}-${++sequence}`;
    const node = { id, component, label: COMPONENTS[component].name, status: "queued", phase };
    state.nodes.push(node);
    state.edges.push(...parents.filter(Boolean).map(parent => edge(parent, id)));
    publish();
    return node;
  };
  const spent = () => performance.now() - started;
  const step = async (node, work, reserve = 0) => {
    const id = node.component;
    const units = COMPONENTS[id].units;
    const expected = history?.expected(id) ?? (id === "gemini" ? 2200 : 0);
    if (state.units + units + reserve > budget || spent() + expected >= deadlineMs) {
      node.status = "skipped";
      node.note = state.units + units + reserve > budget ? "Compute budget reserved or exhausted." : "Time budget exhausted.";
      publish();
      return undefined;
    }
    state.units += units;
    node.status = "running";
    const start = performance.now();
    publish();
    try {
      const result = await work();
      node.status = "done";
      return result;
    } catch {
      node.status = "failed";
      node.note = id === "gemini" ? "Provider failed or timed out. Local fallback applied." : "Component execution failed.";
      return undefined;
    } finally {
      node.ms = performance.now() - start;
      if (node.status === "done") history?.observe(id, node.ms);
      publish();
    }
  };
  const finish = (answer, status, confidence) => ({
    ...state, events: [...state.events], answer, status, confidence, ms: spent(), plannedUnits: state.nodes.reduce((total, node) => total + COMPONENTS[node.component].units, 0),
  });
  const estimator = queue("estimate");
  const plan = await step(estimator, () => estimate(prompt, attachment));
  if (!plan) return finish({ text: "The current budget is too small to start inference.", sources: [] }, "Budget stop", 0);
  state.plan = plan;
  const fixed = mode === "fixed";
  const evidence = { retrieval: null, calculation: null, media: null };
  const requiresReview = plan.risk || plan.policy || fixed;
  const reserve = COMPONENTS.respond.units + (requiresReview ? COMPONENTS.verify.units : 0);
  const tools = [];
  if (fixed || (plan.policy && !plan.risk)) tools.push(["retrieval", () => { evidence.retrieval = retrieve(prompt, fixed); }]);
  if (fixed || (plan.math && !plan.risk)) tools.push(["calculate", () => { evidence.calculation = calculate(plan.expression); }]);
  if (fixed || (plan.media && !plan.risk)) tools.push(["media", () => { evidence.media = analyzeMedia(attachment); }]);
  const toolNodes = tools.map(([component]) => queue(component, [estimator.id]));
  const responder = queue("respond", toolNodes.length ? toolNodes.map(node => node.id) : [estimator.id]);
  const firstReview = requiresReview ? queue("verify", [responder.id]) : null;
  await Promise.all(toolNodes.map((node, index) => step(node, tools[index][1], reserve)));
  let answer = await step(responder, () => compose(prompt, plan, evidence), requiresReview ? COMPONENTS.verify.units : 0);
  if (!answer) return finish({ text: "The run reached its compute or time budget before drafting an answer.", sources: [] }, "Budget stop", 0);
  if (answer.confidence >= threshold && !requiresReview) {
    return finish(answer, "Accepted", answer.confidence);
  }

  let checker = firstReview ?? queue("verify", [responder.id], "fallback");
  let review = await step(checker, () => verify(prompt, plan, answer));
  if (review) checker.note = review.note;
  if (review?.action === "safe") {
    state.escalated = !fixed;
    state.events.push("High-stakes review triggered.");
    return finish(answer, "Safe stop", 0.99);
  }
  if (review?.action === "clarify") return finish(answer, "Needs clarification", answer.confidence);
  if (review?.action === "accept") return finish(answer, "Verified", Math.min(0.995, answer.confidence + 0.03));
  if (!review) return finish({ text: "The budget ended before verification could complete. Increase the budget to retry.", sources: [] }, "Budget stop", answer.confidence);

  if (!fixed && plan.policy && review.action === "escalate") {
    state.escalated = true;
    state.events.push("Low evidence triggered a search of the full handbook.");
    const expanded = queue("deep", [checker.id], "escalation");
    const found = await step(expanded, () => retrieve(prompt, true), COMPONENTS.respond.units + COMPONENTS.verify.units);
    if (found) expanded.note = found.sources.length ? `Evidence found in ${found.sources[0].title}.` : "Expanded search returned insufficient evidence.";
    if (found?.kind === "clarify") return finish(found, "Needs clarification", found.confidence);
    if (found?.kind === "grounded") {
      evidence.retrieval = found;
      const revised = queue("respond", [expanded.id], "escalation");
      const draft = await step(revised, () => compose(prompt, plan, evidence), COMPONENTS.verify.units);
      checker = queue("verify", [revised.id], "escalation");
      if (draft) {
        review = await step(checker, () => verify(prompt, plan, draft));
        if (review) checker.note = review.note;
        if (review?.action === "accept") return finish(draft, "Verified", Math.min(0.995, draft.confidence + 0.03));
      }
    }
  }

  if (provider && !fixed && !plan.policy && !plan.media && !plan.math && review?.action === "escalate") {
    state.escalated = true;
    state.events.push("Low local confidence triggered one optional Gemini call.");
    const external = queue("gemini", [checker.id], "escalation");
    const result = await step(external, () => {
      state.calls++;
      return provider(prompt, { timeoutMs: Math.max(1, deadlineMs - spent()) });
    });
    if (result?.text && spent() < deadlineMs) {
      state.tokens = result.tokens ?? null;
      return finish({ kind: "external", text: result.text, sources: [] }, "External draft", 0.55);
    }
  }
  const blocked = state.nodes.some(node => node.status === "skipped");
  const message = blocked ? "The run reached its budget before an evidence-backed answer was available."
    : plan.math ? "I couldn't evaluate that expression. Try a complete calculation such as (18 + 6) / 4."
    : plan.policy ? "I couldn't find enough evidence in the Northstar handbook to answer. Try naming the exact policy or plan."
    : plan.media ? "The attachment could not be analyzed. Try a supported image or audio format."
    : "The local demo doesn't have enough evidence for this question. Try a Northstar policy, a calculation, or a media attachment.";
  return finish({ kind: "unknown", text: message, sources: [] }, blocked ? "Budget stop" : "Abstained", answer.confidence);
}
