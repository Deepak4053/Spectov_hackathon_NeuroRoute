# SNH'26 Submission: NeuroRoute

Use these sections for the submission form. Fill in the remaining `⟦…⟧` disclosure based on your own work.

**Track:** AI **Problem statement:** SNH-AI-02 · NeuroRoute: Self-Optimizing AI Inference Architecture

## Project title
NeuroRoute: Self-Optimizing AI Inference Architecture

## Problem being addressed
Production AI systems usually run a fixed pipeline (input → one model → output). Easy questions waste an expensive model, hard or risky ones get no verification, and nothing tells the system when to stop. This wastes cost and latency and hides unreliable answers.

## Target users
Teams that run LLM-backed assistants (support bots, internal knowledge assistants) and need predictable cost, speed and trustworthiness; developers who want a transparent routing layer in front of their models.

## Solution overview
NeuroRoute builds a different computational pathway for every query: **Input → Complexity & Risk Estimator → Route plan → Execution → Confidence check → Escalate or Stop**. It decides which model runs, whether to retrieve documents, whether a calculator tool replaces the model, whether another model must verify the result, how much budget to allocate, and when to stop reasoning. It abstains when documents do not contain the answer.

## Key features
- Per-query routing across 5 components: small model, large model, BM25 retrieval (RAG), safe calculator tool, verifier model
- Complexity and risk estimator; every routing decision is explained in plain language
- Multi-signal confidence score (retrieval coverage, answer grounding, verifier verdict, hedging, model agreement, prior) with hard safety caps
- Automatic escalation (small → large → revise with reviewer feedback) with per-tier budgets for calls, cost and time
- Local calculations and policy checks on retrieved evidence, with citations and zero model calls when the inputs are clear
- Mandatory verification for high-risk (medical/legal/financial) queries; abstention when documents lack the answer
- Live route graph, execution trace, per-step latency/token/cost tracking
- Built-in evaluation vs fixed pipelines on a 50-question set (dev/test split, confidence intervals, manual review, CSV/JSON export)

## Technical implementation
The Python engine uses BM25 retrieval, a local calculator, and an OpenAI-compatible client for the Gemini API. The Streamlit interface supports typed questions and text extracted from TXT, Markdown, and PDFs. The project includes automated routing, document, and interface tests, plus live-backend tests against a local HTTP server.

## Technology stack
Python 3, Streamlit, pandas, OpenAI Python SDK (used as an HTTP client for the Gemini OpenAI-compatible endpoint), pypdf, pytest.

## Architecture / workflow
See the *How it works* tab and the [project README](../README.md). The estimator chooses a route, then the engine runs that route and checks confidence before it stops or escalates.

## Third-party technologies, models, datasets and tools (disclosure)
- The live comparison used `gemini-3.1-flash-lite` for the small role and `gemini-3.6-flash` for the large role and verifier.
- Libraries: Streamlit, pandas, openai (client), pypdf, pytest (all open source)
- Data: knowledge base and 50-question test set are original, written for this project about a fictional company
- AI-assisted development: ⟦name the AI coding assistant(s) you used, e.g. Claude⟧ was used to help write code; I reviewed, ran and can explain all of it

## Results from a small live comparison

On three selected test questions, NeuroRoute and the fixed baseline each answered 3/3 correctly and made three model calls. Mean latency was 2.74 s versus 3.92 s. Estimated total cost was $0.000594 versus $0.000944. NeuroRoute spent an extra call on verification for the high-risk question, which took 6.65 s versus 4.85 s. [Questions, model settings, and pricing assumptions](../README.md#recorded-live-comparison)

## Potential impact
Cuts spend and latency on easy traffic, spends extra compute only where risk or difficulty demands it, and makes unreliable answers visible (low-confidence flag, abstention) instead of silently wrong.

## Limitations (honest)
Rule-based router; lexical retrieval; confidence is a heuristic, not a calibrated probability; default verifier shares a model with the generator; results depend on configured prices and the small test set.

## Demo video script (about 2.5 minutes)
1. (15 s) The problem: one fixed model for every query wastes money and hides risk.
2. (30 s) Playground: run *Easy* then *Calculation*. Show the route graph: small model only, then calculator with zero model calls.
3. (35 s) Run *From documents* and *Docs + math*. Show retrieval and sources, and escalation arrows if they occur.
4. (30 s) Run *High-risk*: show mandatory verification and the confidence signals.
5. (20 s) Run *Not in docs*: show the system abstaining instead of guessing.
6. (30 s) Evaluation tab: results versus the fixed pipeline, honestly including any weak spots.
7. (10 s) Show the three-question live comparison and point to the automated routing tests.

## Before you click Submit
- [ ] Track = AI; repo is public and the README renders
- [ ] Live demo link opens in a private browser window
- [ ] No API key in the repo (`git log -p | grep -i key`); `.env` is not committed
- [ ] Results table filled from a **live** run, not demo mode
- [ ] Demo video uploaded and link opens without login
- [ ] AI tools and models disclosed
- [ ] Submit by **5 Dec**; keep 6 Dec as backup
