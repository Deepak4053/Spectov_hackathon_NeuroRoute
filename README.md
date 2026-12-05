# NeuroRoute

NeuroRoute is a Python and Streamlit app for adaptive AI inference. It estimates the difficulty and risk of each question, then chooses whether to search documents, use a calculator, call a model, or verify an answer. The app shows the route it took, why it stopped, how long it took, and the estimated cost. The Evaluation tab compares adaptive routing with fixed pipelines.

Upload a TXT, Markdown, or text-based PDF in the sidebar to ask questions about it. NeuroRoute cites matching passages and tells you when it lacks enough evidence. Document Q&A works in Demo mode without an API key. Demo model metrics are simulated.

## Project structure

| Path | Purpose |
| --- | --- |
| `neuroroute/app.py` | Streamlit playground, comparison, and evaluation |
| `neuroroute/neuroroute/` | Routing, document retrieval, tools, confidence, and model execution |
| `neuroroute/data/` | Sample documents and evaluation questions |
| `neuroroute/tests/` | Automated tests for the engine and document Q&A |

## Clone and run

```bash
git clone https://github.com/Deepak4053/Spectov_hackathon_NeuroRoute.git
cd Spectov_hackathon_NeuroRoute/neuroroute
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). To use Gemini for live inference, copy `.env.example` to `.env`, add your key, and set the model names available to your account.
