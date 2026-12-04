import { test } from "node:test";
import assert from "node:assert/strict";
import { calculate, createHistory, runInference } from "../dist/engine.mjs";
import { benchmark } from "../dist/benchmark.mjs";
import { fixtures } from "./fixtures.mjs";

test("arithmetic precedence, signed powers, invalid input and infinities", () => {
  assert.equal(calculate("(17 + 7) * 3 - 4"), 68);
  assert.equal(calculate("2 ^ 3 ^ 2"), 512);
  assert.equal(calculate("-2 ^ 2"), -4);
  assert.equal(calculate("2 ^ -2"), 0.25);
  assert.equal(calculate("1 / 0"), null);
  assert.equal(calculate("1 + bad"), null);
});

test("direct route stops at acceptance without retrieval, tools or review", async () => {
  const result = await runInference({ prompt: "What is the capital of France?" });
  assert.equal(result.status, "Accepted");
  assert.deepEqual(result.nodes.map(node => node.component), ["estimate", "respond"]);
  assert.equal(result.units, 3);
});

test("expanded retrieval grows the DAG and verifies the regenerated answer", async () => {
  const result = await runInference({ prompt: "How long does Northstar keep Enterprise audit logs?" });
  assert.equal(result.status, "Verified");
  assert.equal(result.escalated, true);
  assert.match(result.answer.text, /365 days/);
  assert.equal(result.answer.sources[0].id, "security-audit");
  const branch = result.nodes.find(node => node.component === "deep");
  const prior = result.nodes.find(node => node.component === "verify");
  assert.ok(result.edges.some(edge => edge.from === prior.id && edge.to === branch.id));
  assert.equal(result.calls, 0);
});

test("tight compute budget records skipped nodes and keeps accounting bounded", async () => {
  const result = await runInference({ prompt: "How long does Northstar keep Enterprise audit logs?", budget: 12 });
  assert.equal(result.status, "Budget stop");
  assert.ok(result.nodes.some(node => node.component === "deep" && node.status === "skipped"));
  assert.ok(result.units <= result.budget);
});

test("history updates measured estimates and deadline can stop a planned stage", async () => {
  const history = createHistory();
  history.observe("respond", 100);
  history.observe("respond", 80);
  assert.equal(history.expected("respond"), 95);
  const result = await runInference({ prompt: "What is the capital of France?", history, deadlineMs: 50 });
  assert.equal(result.status, "Budget stop");
});

test("Gemini fallback is opt-in and invoked at most once with a bounded timeout", async () => {
  let attempts = 0;
  const provider = async (prompt, { timeoutMs }) => {
    attempts++;
    assert.match(prompt, /operating systems/);
    assert.ok(timeoutMs > 0 && timeoutMs <= 5000);
    return { text: "An external answer.", tokens: 71 };
  };
  const result = await runInference({ prompt: "Why do operating systems use virtual memory?", provider, deadlineMs: 5000 });
  assert.equal(result.status, "External draft");
  assert.equal(result.calls, 1);
  assert.equal(result.tokens, 71);
  await runInference({ prompt: "Should I change my medication dose?", provider });
  await runInference({ prompt: "What is the Northstar refund window?", provider });
  await runInference({ prompt: "Why do operating systems use virtual memory?", provider, mode: "fixed" });
  assert.equal(attempts, 1);
});

test("failed provider returns a local abstention without a second request", async () => {
  const result = await runInference({ prompt: "Explain virtual memory.", provider: async () => { throw new Error("quota"); } });
  assert.equal(result.status, "Abstained");
  assert.equal(result.calls, 1);
  assert.equal(result.nodes.at(-1).status, "failed");
});

test("curated benchmark passes the same cases with fewer adaptive compute units", async () => {
  const result = await benchmark({ attachments: await fixtures(), repeats: 3 });
  const misses = result.rows.filter(row => !row.adaptive.passed || !row.fixed.passed).map(row => row.name);
  assert.deepEqual(misses, []);
  assert.equal(result.adaptive.calls, 0);
  assert.ok(result.computeSaved > 25);
});
