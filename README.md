# NeuroRoute

[**Open the live Streamlit demo**](https://spectovhackathonneuroroute.streamlit.app/)

NeuroRoute is a Python inference router that decides how much work an AI query needs. A straightforward calculation can go to a local calculator. A question about a document can search for supporting passages. A harder question can use a larger model, ask a verifier to review the answer, and revise within a budget.

The Streamlit Playground handles text questions and text-based documents. It shows the path each question took, why the router chose it, and how many model calls it made. Each run includes a confidence score, elapsed time, estimated cost, and the reason it stopped.

## Architecture

```mermaid
flowchart LR
    Input([Question]) --> Estimator[Complexity and risk estimator]
    Estimator -->|Plain arithmetic| Calculator[Calculator]
    Estimator -->|Document evidence needed| Retrieval[BM25 document retrieval]
    Estimator -->|Easy or moderate| Small[Small model]
    Estimator -->|Hard or high risk| Large[Large model]
    Retrieval --> Small
    Retrieval --> Large
    Retrieval -->|Supported calculation or policy rule| Calculator
    Calculator --> Output([Result and execution trace])
    Small --> Confidence{Confidence check}
    Large --> Confidence
    Confidence -->|Review under tier policy| Verifier[Verifier]
    Verifier -->|Verdict| Confidence
    Confidence -->|Escalate within budget| Large
    Confidence -->|Revise with feedback| Revise[Revise answer]
    Revise --> Confidence
    Confidence -->|Stop| Output
```

The estimator uses question length, reasoning and risk cues, and document relevance to select a tier. Each tier sets a confidence threshold, a verification policy, and budgets for model calls, estimated spend, and time. Confidence combines the signals available for that answer, such as retrieval coverage, grounding, hedging, model agreement, and the verifier verdict. It is a routing heuristic. When the system finishes below its threshold, it can flag an answer for review or abstain when the evidence is missing.

After retrieval, NeuroRoute can calculate an overage charge, annual price, storage allowance, or service credit, or check a rate limit or refund window. The local tool uses the values in the retrieved passages and cites them in the answer. Unmatched or conflicting evidence follows the model route.

## Try the demo

Open the Playground and select an example or upload a file under **Documents**. Demo mode works without API credentials. For live model calls, paste a Gemini key into **API access** in the sidebar. It applies to the current session. **Preview route** shows the planned path without sending a model request.

| In the Playground | What to look for |
| --- | --- |
| **Easy** | “What is the capital of India?” uses the small model. The answer is New Delhi. |
| **Calculation** | The local calculator returns **1,350** for *18% of 7,500*, with **0 model calls**. |
| **From documents** | Auto retrieves the Starter backup policy and cites the passage giving **7 days**. Expand **Sources used** to read it. |
| **Docs + math** | The router retrieves the API allowance and overage rate, then computes **₹15** locally with two citations and zero model calls. |
| **Reasoning** and **High-risk** | In Demo mode the sky question escalates from the small model to the large model. The medication question starts with the large model and goes to a verifier. |
| **Not in docs** | The router searches for Aurora Cloud’s revenue and abstains when it finds no supporting figure. |

**Auto** is the default. Upload a TXT, Markdown, or text-based PDF and ask about it in the same Playground. For example, ask *Summarize my uploaded file*, then enter *18% of 7,500* to see the route switch from a cited document answer to the calculator. Built-in examples always use Auto and the sample library. Choose **Uploaded documents only** or **Sample documents only** when every answer must come from that source. PDF citations include page headings when available.

## Compare routes and evaluate

Use **Compare with fixed pipeline** to run one question through both pathways. The fixed baseline retrieves context and uses the same model for every question. The **Evaluation** tab runs both systems on the same questions from a shared dataset of 19 development and 31 test questions. It reports accuracy, average and p95 latency, estimated cost, and model calls. You can review the automatic grades and export CSV or JSON results.

Demo mode runs without an API key. It uses real routing, retrieval, and calculator logic with simulated model responses and timings. Use the Live backend to measure provider performance. The verifier can use a separate model, and its default configuration shares the large model.

### Recorded live comparison

Both pipelines ran on three selected test questions with the same sample knowledge base. The questions covered arithmetic (`q16`), document retrieval (`q23`), and a high-risk prompt (`q46`). The run used `gemini-3.1-flash-lite` for the small role and `gemini-3.6-flash` for the large role, verifier, and fixed baseline. The adaptive route had a two-call limit per question, and API retries were disabled. The automatic grades were checked against the answers.

| Pipeline | Correct | Mean latency | Total model calls | Estimated total cost (USD) |
| --- | ---: | ---: | ---: | ---: |
| NeuroRoute | 3/3 | 2.74 s | 3 | $0.000594 |
| Fixed retrieval + large model | 3/3 | 3.92 s | 3 | $0.000944 |

On these three questions, NeuroRoute had **30% lower mean latency** and **37% lower estimated cost**. It used zero model calls for arithmetic, a small-model call for document retrieval, and two calls on the high-risk question, including verification. That high-risk route took **6.65 s** versus **4.85 s** for the fixed pipeline.

These figures come from a single run on three selected questions from the 31-question test split. Estimated costs use token counts and the configured example prices per million input and output tokens ($0.10 and $0.40 for the small model, $0.50 and $3.00 for the large model and verifier).

### Demo regression check

After adding the local document tool, the same 31 Demo-mode questions scored **30/31** for NeuroRoute and **23/31** for the fixed baseline. All four previously missed document-reasoning cases passed with cited answers and zero model calls. This rerun includes the cases used to develop the new rules and shows that they behave as expected. The live comparison above measures actual provider requests on its stated three-question sample.

## Project structure

| Path | Purpose |
| --- | --- |
| [`neuroroute/app.py`](neuroroute/app.py) | Streamlit Playground, comparisons, and evaluation |
| [`router.py`](neuroroute/neuroroute/router.py) | Complexity and risk estimator and route planning |
| [`engine.py`](neuroroute/neuroroute/engine.py) and [`confidence.py`](neuroroute/neuroroute/confidence.py) | Execution, verification, scoring, escalation, and budgets |
| [`retrieval.py`](neuroroute/neuroroute/retrieval.py) and [`tools.py`](neuroroute/neuroroute/tools.py) | Document extraction, BM25 search, and the local calculator |
| [`document_tools.py`](neuroroute/neuroroute/document_tools.py) | Calculations and policy checks supported by retrieved passages |
| [`llm.py`](neuroroute/neuroroute/llm.py) | Simulated and live model backends |
| [`neuroroute/data/`](neuroroute/data/) and [`neuroroute/tests/`](neuroroute/tests/) | Sample documents, evaluation questions, and automated tests |

## Clone and run

```bash
git clone https://github.com/Deepak4053/Spectov_hackathon_NeuroRoute.git
cd Spectov_hackathon_NeuroRoute/neuroroute
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

With no key, the app starts in Demo mode. To configure live Gemini inference for the server, copy [`.env.example`](neuroroute/.env.example) to `.env` and set `GEMINI_API_KEY` and the model names available to your account. Live document Q&A can send retrieved excerpts to the configured model provider. [Open the local app](http://localhost:8501)

Run the automated suite from the app directory with `python -m pytest -q`.
