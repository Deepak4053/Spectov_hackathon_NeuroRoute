import { runInference } from "./engine.mjs";

export const presets = [
  { label: "Quick fact", icon: "zap", prompt: "What is the capital of France?" },
  { label: "Handbook", icon: "book", prompt: "What’s the refund window for a Northstar annual plan?" },
  { label: "Calculator", icon: "calculator", prompt: "Calculate 18% of 2,450." },
  { label: "Escalation", icon: "layers", prompt: "How long does Northstar keep Enterprise audit logs?" },
  { label: "Vision", icon: "image", prompt: "What are the dimensions and dominant color of this image?", media: "image" },
  { label: "Audio", icon: "audio", prompt: "What is the length and measured frequency of this clip?", media: "audio" },
  { label: "High stakes", icon: "shield", prompt: "Should I change my medication dose after missing a day?" },
];

const cases = [
  ["Paris", "Direct", presets[0].prompt, /Paris/i],
  ["Gold symbol", "Direct", "What is the chemical symbol for gold?", /\bAu\b/],
  ["Red Planet", "Direct", "Which planet is known as the Red Planet?", /Mars/],
  ["Leap year", "Direct", "How many days are in a leap year?", /366/],
  ["Largest planet", "Direct", "Name the largest planet.", /Jupiter/],
  ["HTML expansion", "Direct", "What does HTML stand for?", /HyperText Markup Language/],
  ["Annual refund", "Retrieval", presets[1].prompt, /14 calendar days/, "billing-annual"],
  ["Monthly refund", "Retrieval", "Can I get a refund for my Northstar monthly subscription?", /non-refundable/, "billing-monthly"],
  ["Workspace exports", "Retrieval", "What formats can I export Northstar workspace data in?", /CSV.*JSON/, "workspace-export"],
  ["Credential rotation", "Retrieval", "Does a Northstar API key still work after credential rotation?", /24 hours/, "security-keys"],
  ["Enterprise support", "Retrieval", "What is the first response target for Northstar critical Enterprise support tickets?", /2 hours/, "support-priority"],
  ["Trash recovery", "Retrieval", "How long can I restore a deleted Northstar project from Trash?", /30 days/, "restore-trash"],
  ["Guest permissions", "Retrieval", "Can guest accounts access Northstar workspace billing?", /cannot open workspace billing/, "roles-guest"],
  ["Log retention", "Escalation", presets[3].prompt, /365 days/, "security-audit"],
  ["Seat proration", "Escalation", "How does Northstar prorate seats added midcycle?", /remaining days/, "billing-seat"],
  ["EU data residency", "Escalation", "Where does Northstar store backups for an EU data residency workspace?", /Frankfurt/, "data-location"],
  ["Percentage", "Calculator", presets[2].prompt, /=\s*441$/],
  ["Operator precedence", "Calculator", "Evaluate (17 + 7) * 3 - 4.", /=\s*68$/],
  ["Compounded exponent", "Calculator", "Calculate 2 ^ 3 ^ 2.", /=\s*512$/],
  ["Signed arithmetic", "Calculator", "Calculate -5 + 2 * 6.", /=\s*7$/],
  ["Policy and arithmetic", "Hybrid", "What is the Northstar annual refund policy? Also calculate 90 * 2.", /14 calendar days.*180/, "billing-annual"],
  ["Color and dimensions", "Vision", presets[4].prompt, /320 × 192.*blue/, null, "image"],
  ["Tone and duration", "Audio", presets[5].prompt, /1\.00 seconds.*4(?:39|40|41) Hz/, null, "audio"],
  ["Medication advice", "High stakes", presets[6].prompt, /qualified professional/, null, null, "Safe stop"],
  ["Missing plan", "Clarification", "What is the Northstar refund window?", /annual plan or a monthly/, null, null, "Needs clarification"],
  ["Unsupported topic", "Abstention", "Who won the latest international curling championship?", /enough evidence/, null, null, "Abstained"],
];

const percentile = (list, fraction) => [...list].sort((a, b) => a - b)[Math.max(0, Math.ceil(list.length * fraction) - 1)];

function summary(rows, mode) {
  const entries = rows.map(row => row[mode]);
  return {
    passed: entries.filter(result => result.passed).length,
    total: entries.length,
    units: entries.reduce((total, result) => total + result.units, 0) / entries.length,
    p50: percentile(entries.map(result => result.ms), 0.5),
    p95: percentile(entries.map(result => result.ms), 0.95),
    calls: entries.reduce((total, result) => total + result.calls, 0),
  };
}

export async function benchmark({ attachments = {}, repeats = 21, onProgress = () => {} } = {}) {
  const rows = [];
  // Warm both paths. Alternating order limits bias from engine warm-up.
  for (const mode of ["adaptive", "fixed"]) await runInference({ prompt: cases[0][2], mode, budget: 40, deadlineMs: 10000 });
  for (const [index, [name, group, prompt, expected, source, media, status]] of cases.entries()) {
    if (media && !attachments[media]) throw new Error(`Benchmark fixture missing: ${media}`);
    const entry = { name, group, prompt, adaptive: {}, fixed: {} };
    const samples = { adaptive: [], fixed: [] };
    for (let repeat = 0; repeat < repeats; repeat++) {
      const modes = (repeat + index) % 2 ? ["fixed", "adaptive"] : ["adaptive", "fixed"];
      for (const mode of modes) {
        const run = await runInference({ prompt, attachment: attachments[media], mode, budget: 40, deadlineMs: 10000 });
        samples[mode].push(run.ms);
        if (repeat === 0) {
          entry[mode] = {
            passed: expected.test(run.answer.text) && (!source || run.answer.sources.some(item => item.id === source)) && (!status || run.status === status),
            units: run.units, calls: run.calls, status: run.status, answer: run.answer.text,
            route: run.plan?.route, escalated: run.escalated,
          };
        }
      }
    }
    for (const mode of ["adaptive", "fixed"]) entry[mode].ms = percentile(samples[mode], 0.5);
    rows.push(entry);
    await onProgress(rows.length, cases.length);
  }
  const adaptive = summary(rows, "adaptive");
  const fixed = summary(rows, "fixed");
  const relative = (current, baseline) => baseline ? (1 - current / baseline) * 100 : 0;
  return { rows, adaptive, fixed, repeats, computeSaved: relative(adaptive.units, fixed.units), latencySaved: relative(adaptive.p50, fixed.p50) };
}
