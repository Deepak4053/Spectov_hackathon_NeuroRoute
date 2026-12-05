# NeuroRoute

**Adaptive AI inference with Python and Streamlit.** A calculation can go straight to a local calculator. A question about a PDF can look up the relevant passages. A difficult or high-risk question can use a stronger model and a verifier.

## How it works

**Estimate complexity and risk → plan a route → execute → check confidence → escalate or stop**

The Playground shows what ran, the model calls, latency, estimated cost, and why the route stopped. Use **Compare with fixed pipeline** to run the same question through both approaches.

## Try a document question

Set **Answer from** to **Sample documents** and ask *How long are Starter plan backups retained?* NeuroRoute returns **7 days** with a source citation. You can also upload a TXT, Markdown, or text-based PDF and choose **Uploaded documents**. If it can’t find supporting evidence, it says so.

Document Q&A works in Demo mode without an API key. Demo model metrics are simulated.

## Project structure

| Path | Purpose |
| --- | --- |
| [`neuroroute/app.py`](neuroroute/app.py) | Streamlit interface and route visualization |
| [`neuroroute/neuroroute/`](neuroroute/neuroroute/) | Routing, document retrieval, model execution, and verification |
| [`neuroroute/data/`](neuroroute/data/) | Sample documents and evaluation questions |
| [`neuroroute/tests/`](neuroroute/tests/) | Inference and document Q&A tests |

## Clone and run

```bash
git clone https://github.com/Deepak4053/Spectov_hackathon_NeuroRoute.git
cd Spectov_hackathon_NeuroRoute/neuroroute
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

To enable Gemini, copy `.env.example` to `.env` and set your API key and model names. With no key, the app starts in Demo mode. [Open the local app](http://localhost:8501)
