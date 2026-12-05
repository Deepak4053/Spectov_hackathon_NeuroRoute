# SNH'26 Submission: NeuroRoute

Copy each section into the matching field of the submission form. **Fill the `⟦…⟧` placeholders with your own real results**; do not submit invented or simulated numbers (the rules treat fabricated results as grounds for disqualification).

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
- Mandatory verification for high-risk (medical/legal/financial) queries; abstention when documents lack the answer
- Live route graph, execution trace, per-step latency/token/cost tracking
- Built-in evaluation vs fixed pipelines on a 50-question set (dev/test split, confidence intervals, manual review, CSV/JSON export)

## Technical implementation
Python; Streamlit interface; OpenAI-compatible client (Gemini models via the Gemini API); BM25 retrieval implemented from scratch; AST-whitelist calculator; rule-based estimator; heuristic multi-signal confidence; retry/backoff and rate-limit handling; 61 automated tests (including the live HTTP path against a local fake server).

## Technology stack
Python 3, Streamlit, pandas, OpenAI Python SDK (used as an HTTP client for the Gemini OpenAI-compatible endpoint), pypdf, pytest.

## Architecture / workflow
See the *How it works* tab and the [project README](../README.md). The estimator chooses a route, then the engine runs that route and checks confidence before it stops or escalates.

## Third-party technologies, models, datasets and tools (disclosure)
- Models via API: ⟦small model name⟧ and ⟦large model name⟧ (Google Gemini API); verifier: ⟦same as large / other⟧
- Libraries: Streamlit, pandas, openai (client), pypdf, pytest (all open source)
- Data: knowledge base and 50-question test set are original, written for this project about a fictional company
- AI-assisted development: ⟦name the AI coding assistant(s) you used, e.g. Claude⟧ was used to help write code; I reviewed, ran and can explain all of it

## Results (fill from YOUR live run on the **test** split)
| System | Accuracy (95% CI) | Avg latency | Total est. cost | Avg calls |
|---|---|---|---|---|
| NeuroRoute | ⟦ ⟧ | ⟦ ⟧ | ⟦ ⟧ | ⟦ ⟧ |
| Fixed: RAG + large | ⟦ ⟧ | ⟦ ⟧ | ⟦ ⟧ | ⟦ ⟧ |

Mention: number of questions, grading method (automatic + manual review), model names, price assumptions, and where NeuroRoute did *not* help.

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
7. (10 s) Wrap-up: transparent, tunable, tested (61 tests).

## Before you click Submit
- [ ] Track = AI; repo is public and the README renders
- [ ] Live demo link opens in a private browser window
- [ ] No API key in the repo (`git log -p | grep -i key`); `.env` is not committed
- [ ] Results table filled from a **live** run, not demo mode
- [ ] Demo video uploaded and link opens without login
- [ ] AI tools and models disclosed
- [ ] Submit by **5 Dec**; keep 6 Dec as backup
