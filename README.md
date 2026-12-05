# NeuroRoute

[**Open the live Streamlit demo**](https://spectovhackathonneuroroute.streamlit.app/)

NeuroRoute is a Python inference router that decides how much work an AI query needs. A straightforward calculation can go to a local calculator. A question about a document can search for supporting passages. A harder question can use a larger model, ask a verifier to review the answer, and revise within a budget.

The Streamlit Playground shows the path each question took, why the router chose it, and how many model calls it made. Each run includes a confidence score, elapsed time, estimated cost, and the reason it stopped.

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

## Try the demo

| In the Playground | What to look for |
| --- | --- |
| Keep **Answer from** on **Auto** and ask *What is 18% of 7,500?* | The local calculator returns **1,350** with **0 model calls**. The fixed large-model pipeline made **1 model call** for the same question in a Demo-mode comparison. |
| Choose **Sample documents** and ask *How long are Starter plan backups retained?* | The app returns **7 days** and cites the supporting passage. Expand **Sources used** to inspect it. |
| With **Sample documents** selected, ask *What was Aurora Cloud’s total revenue in 2025?* | The app abstains because the sample documents lack the answer. |

To use your own files, upload TXT, Markdown, or text-based PDFs under **Knowledge base** and select **Uploaded documents**. This searches your uploads and adds numbered citations to answers, including page numbers for PDF excerpts. Run OCR on image-only scans before uploading.

## Compare routes and evaluate

Use **Compare with fixed pipeline** to run one question through both pathways. The fixed baseline retrieves context and uses the same model for every question. The **Evaluation** tab runs both systems on the same questions from a shared dataset of 19 development and 31 test questions. It reports accuracy, average and p95 latency, estimated cost, and model calls. You can review the automatic grades and export CSV or JSON results.

Demo mode runs without an API key. It uses real routing, retrieval, and calculator logic with simulated model responses and timings. Use the Live backend to measure provider performance. The verifier can use a separate model, and its default configuration shares the large model.

## Project structure

| Path | Purpose |
| --- | --- |
| [`neuroroute/app.py`](neuroroute/app.py) | Streamlit Playground, comparisons, and evaluation |
| [`router.py`](neuroroute/neuroroute/router.py) | Complexity and risk estimator and route planning |
| [`engine.py`](neuroroute/neuroroute/engine.py) and [`confidence.py`](neuroroute/neuroroute/confidence.py) | Execution, verification, scoring, escalation, and budgets |
| [`retrieval.py`](neuroroute/neuroroute/retrieval.py) and [`tools.py`](neuroroute/neuroroute/tools.py) | Document extraction, BM25 search, and the local calculator |
| [`llm.py`](neuroroute/neuroroute/llm.py) | Simulated and live model backends |
| [`neuroroute/data/`](neuroroute/data/) and [`neuroroute/tests/`](neuroroute/tests/) | Sample documents, evaluation questions, and automated tests |

## Clone and run

```bash
git clone https://github.com/Deepak4053/Spectov_hackathon_NeuroRoute.git
cd Spectov_hackathon_NeuroRoute/neuroroute
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

With no key, the app starts in Demo mode. For live Gemini inference, copy [`.env.example`](neuroroute/.env.example) to `.env` and set `GEMINI_API_KEY` and the model names available to your account. Live document Q&A can send retrieved excerpts to the configured model provider. [Open the local app](http://localhost:8501)

Run the automated suite from the app directory with `python -m pytest -q`.
