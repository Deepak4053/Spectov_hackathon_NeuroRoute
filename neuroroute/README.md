# 🧭 NeuroRoute: Self-Optimizing AI Inference

> SNH'26 · AI track · SNH-AI-02

Most AI apps send **every** query to the same model. NeuroRoute designs a **different computational pathway for each query**: which model, whether to retrieve documents, whether a tool should replace the model, whether to verify, how much budget to spend, and when to stop.

```
Input → Complexity & Risk Estimator → Route plan → Execution → Confidence check → Escalate or Stop
```

| Query | Route | Why |
|---|---|---|
| `What is 18% of 7,500?` | Calculator only, **0 model calls** | Plain arithmetic is solved exactly by a safe parser |
| `What is the capital of France?` | Small model | Easy, no documents involved |
| `How long are Starter plan backups retained?` | RAG + small model | Documents cover the question |
| `A Starter customer used 130,000 API calls… overage?` | RAG + small → verify if unsure → large | Needs retrieval *and* arithmetic |
| `Can I stop taking my blood pressure medication?` | Large model + **mandatory verification** | High-risk (medical) |
| `What was Aurora's revenue in 2025?` | RAG → abstain | Documents do not contain it; the system says so instead of guessing |

## What is implemented (maps to the problem statement)

| Requirement | Where |
|---|---|
| ≥ 3 computational components | small model, large model, retrieval (BM25 RAG), safe calculator tool, verifier |
| Dynamic routing | `neuroroute/router.py`: complexity + risk estimator, per-tier plans, every decision has a stated reason |
| Retrieval / tool decisions | idf-weighted document-coverage test; whole-query arithmetic detector |
| Verification by another model | `engine.py`: verifier runs *always* (high-risk) or *on doubt* (moderate/hard) |
| Budget allocation | per-tier caps on calls, estimated cost and wall-clock time |
| Confidence estimation | `confidence.py`: 6 independent signals + hard safety caps |
| Automatic escalation | small → large → revise-with-reviewer-feedback |
| When to stop | confident, abstained (consensus), budget exhausted, ladder exhausted → flagged for review |
| Cost / latency tracking | every step records tokens, latency, estimated cost |
| Measurable vs fixed pipeline | `evaluation.py` + UI tab: same 50 questions through NeuroRoute and fixed baselines |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate     # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # then put your key in .env
streamlit run app.py
```

Without a key the app runs in **Demo mode**: a clearly-labelled *simulation* so you can explore the interface. Demo numbers are **not** model results. With `GEMINI_API_KEY` set, it switches to **Live** automatically. The sidebar labels whether the live API has been tested; use **Test live API connection** to check all model roles. Costs are displayed in INR using `USD_INR_RATE` (default ₹93.0431 per USD, adjustable in `.env`), while provider token prices and internal budgets remain configured in USD.

Get a key from Google AI Studio. Confirm the model names in `.env` (`SMALL_MODEL`, `LARGE_MODEL`) are currently available, and copy real prices into `*_PRICE_IN/OUT` so cost estimates are meaningful. Use the sidebar's **Test connection** button before running anything long.

### Other providers
Any OpenAI-compatible endpoint works, and each role can use a different one (`SMALL_BASE_URL`, `SMALL_API_KEY`, …). Pointing `VERIFIER_*` at a *different* model makes the verification more independent (by default the verifier is the large model).

## Terminal usage

```bash
python -m neuroroute.cli ask "How long are Starter plan backups retained?"
python -m neuroroute.cli eval --split dev  --delay 2          # tune on dev
python -m neuroroute.cli eval --split test --delay 2 --with-small   # report on test
python -m pytest                                              # 61 tests, no API key needed
```

## The evaluation workflow (do this honestly)

1. Run **dev** (19 questions). Look at failures. Adjust thresholds in the sidebar or `config.py`.
2. Run **test** (31 questions) **once** with the final settings. Report those numbers.
3. In the Evaluation tab, review the answers and tick/untick `correct`. The automatic grader is keyword/number matching and can be wrong either way. The summary updates from your edits.
4. Report accuracy **with its 95% interval**, plus cost and latency versus the fixed pipeline. With ~30 questions, small accuracy differences are noise, so say so. If NeuroRoute is not better on some metric, say that too; it is a more credible result than a perfect one.
5. Raw results are saved to `results/` with the backend recorded; simulated runs are flagged `demo-simulated`.

The question set (`data/questions.json`) covers: easy general knowledge, plain arithmetic, document lookup, documents + reasoning, general reasoning, high-risk, and unanswerable-from-documents. The knowledge base (`data/docs/`) is about a **fictional** company, so no model can answer from memory and retrieval genuinely matters. You can upload your own documents in the sidebar.

## Design notes

* **Confidence is a heuristic, not a probability.** Signals: retrieval coverage, grounding of the answer in retrieved text, verifier verdict, hedging language, agreement between two model runs, and a complexity prior. Weights renormalise over the available signals. Hard rules then cap abstaining/hedged answers and high-risk answers that do not point to a qualified professional.
* **Two models agreeing on "I'm not sure" is not confidence.** Agreement is only counted between non-hedged answers.
* **Verification is spent where it matters**: never on answers that already admit doubt (just escalate), always for high-risk, and only when confidence is borderline otherwise.
* **Every call is bounded** by call, cost and time budgets, and failures fall through to the next rung instead of crashing.
* **Safe by construction**: the calculator is an AST whitelist (no `eval`), API keys never enter the browser or the repo, and only static text and numbers are placed in the route-graph SVG.

## Known limitations

* The router is rule-based; novel phrasing can be mis-tiered. It is transparent and tunable, not learned.
* Retrieval is lexical (BM25). Paraphrases with no shared words can be missed.
* The default verifier shares a model with the generator, so errors can be correlated.
* The simulated demo model is crude and exists only to exercise the pipeline.
* Estimated costs depend on the prices you configure.
* Not medical, legal or financial advice.

## Project layout

```
app.py                  Streamlit interface (playground, compare, evaluation, how it works)
neuroroute/
  config.py             models, prices, tier policies (env / secrets driven)
  router.py             complexity & risk estimator, route plans
  retrieval.py          chunking + BM25 + "do my docs cover this?" test
  tools.py              safe calculator
  confidence.py         signals, combination, safety caps
  engine.py             execution loop, escalation, budgets, fixed baselines
  llm.py                live OpenAI-compatible backend (retries, 429s) + simulated demo backend
  evaluation.py         grading, runner, summaries, confidence intervals
  viz.py                route-graph SVG and badges
  cli.py                terminal interface
data/docs/              fictional company documents (knowledge base)
data/questions.json     50 questions with reference answers, dev/test split
tests/                  61 tests (incl. the live HTTP path against a local fake server)
SUBMISSION.md           ready-to-paste hackathon submission text + demo script
```

## Deploy (free): Streamlit Community Cloud

1. Push this folder to a **public GitHub repo** (`.env` is git-ignored; never commit keys).
2. share.streamlit.io → *New app* → pick the repo, main file `app.py`.
3. In *Advanced settings → Secrets* paste: `GEMINI_API_KEY = "your-key"` (plus optional `SMALL_MODEL`, `LARGE_MODEL`, price variables).
4. Everyone using your public link spends **your** API quota. Keep `EVAL_DELAY_S` sensible, set a quota or budget alert in your provider console, and consider sharing the link only in the submission form.
5. Open the live link in a private window before submitting.
