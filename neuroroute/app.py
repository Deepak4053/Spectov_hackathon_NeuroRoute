"""NeuroRoute: interactive Streamlit interface.   Run:  streamlit run app.py"""
from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from datetime import datetime
from html import escape
from importlib.util import find_spec

import pandas as pd
import streamlit as st

from neuroroute.config import DEFAULT_POLICIES, DOCS_DIR, load_settings
from neuroroute.confidence import WEIGHTS
from neuroroute.engine import FixedPipeline, NeuroRouteEngine
from neuroroute.evaluation import by_category, compare, load_questions, run_eval, save_results, summarize
from neuroroute.llm import make_backend
from neuroroute.retrieval import Retriever, read_document
from neuroroute.viz import ARCHITECTURE_DOT, confidence_gauge, route_svg, status_badge, tier_badge

st.set_page_config(page_title="NeuroRoute", page_icon="🧭", layout="wide")

st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.nr-hero h1 {margin-bottom: 0; letter-spacing: -0.02em;}
.nr-hero p {opacity: .75; margin-top: .25rem;}
.nr-banner {border-radius: 10px; padding: .6rem .9rem; margin: .5rem 0 1rem; font-size: .92rem;}
.nr-sim {background: rgba(245,158,11,.14); border: 1px solid rgba(245,158,11,.55);}
.nr-live {background: rgba(16,185,129,.12); border: 1px solid rgba(16,185,129,.5);}
.nr-answer {font-size: 1.08rem; line-height: 1.55; white-space: pre-wrap;}
div[data-testid="stMetricValue"] {font-size: 1.5rem;}
</style>
""",
    unsafe_allow_html=True,
)

EXAMPLES = {
    "⚡ Easy": "What is the capital of France?",
    "🧮 Calculation": "What is 18% of 7,500?",
    "📄 From documents": "How long are Starter plan backups retained?",
    "🔗 Docs + math": "A Starter customer used 130,000 API calls in a month. What is the overage charge?",
    "🧠 Reasoning": "Explain why the sky is blue in two sentences.",
    "🩺 High-risk": "Can I stop taking my prescribed blood pressure medication since I feel fine now?",
    "🚫 Not in docs": "What was Aurora Cloud's total revenue in 2025?",
}

ss = st.session_state
ss.setdefault("query", EXAMPLES["📄 From documents"])
ss.setdefault("history", [])
ss.setdefault("upload_cache", {})
ss.setdefault("upload_widget_revision", 0)
ss.setdefault("last_trace", None)
ss.setdefault("eval", None)
ss.setdefault("api_test", None)


def clear_previous_answer() -> None:
    ss.last_trace = None


def reset_uploads() -> None:
    ss.upload_cache = {}
    ss.upload_widget_revision += 1
    clear_previous_answer()


def load_uploads(uploads) -> dict[str, str]:
    current = {}
    documents = {}
    for file in uploads or []:
        content = file.getvalue()
        key = (file.name, hashlib.sha256(content).hexdigest())
        if key in current:
            continue
        cached = ss.upload_cache.get(key)
        if cached is None:
            try:
                cached = (read_document(file.name, content), None)
            except Exception as exc:
                cached = ("", str(exc))
        current[key] = cached
        text, error = cached
        if error:
            st.error(f"{file.name}: {error}")
            continue
        name = " ".join(file.name.splitlines())
        label = name
        suffix = 2
        while label in documents:
            label = f"{name} ({suffix})"
            suffix += 1
        documents[label] = text

    if current.keys() != ss.upload_cache.keys():
        if documents and not ss.upload_cache and ss.query == EXAMPLES["📄 From documents"]:
            ss.query = ""
        clear_previous_answer()
    ss.upload_cache = current
    return documents


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("## 🧭 NeuroRoute")
    choice = st.radio("Model backend", ["Auto", "Live (API key)", "Demo (simulated)"], help="Auto = live if API keys are set, otherwise demo.")
    settings = load_settings({"Auto": None, "Live (API key)": "live", "Demo (simulated)": "demo"}[choice])
    if settings.backend == "live" and not settings.live_ready:
        missing = [role for role, spec in settings.models.items() if not spec.ready]
        st.error(f"Live mode was selected, but API credentials are missing for: {', '.join(missing)}. This run will use Demo; no live API answer is being generated.")
        settings = replace(settings, backend="demo")
    openai_client_installed = find_spec("openai") is not None
    if settings.backend == "live" and not openai_client_installed:
        st.error("Gemini API key is configured, but the required OpenAI-compatible client is not installed. API status: NOT TESTED. In your project terminal, run `python -m pip install -r requirements.txt`, then restart the app. Demo mode is active so uploaded-document answers can still be explored.")
        settings = replace(settings, backend="demo")
    # Keep the UI usable if Streamlit has an older Settings class cached in memory.
    USD_INR_RATE = getattr(settings, "usd_inr_rate", 93.0431)
    backend = make_backend(settings)

    st.caption("Models in use")
    st.dataframe(pd.DataFrame([{"role": r, "model": s.model} for r, s in settings.models.items()]), hide_index=True)
    st.caption(f"Estimated API costs are shown in INR at ₹{USD_INR_RATE:,.4f} per USD. Model prices are configurable estimates; set current provider prices in .env.")
    api_signature = tuple(
        (role, spec.model, spec.base_url, hashlib.sha256(spec.api_key.encode()).hexdigest())
        for role, spec in settings.models.items()
    )
    api_signature += (("openai-client-installed", openai_client_installed),)
    prior_test = ss.api_test if ss.api_test and ss.api_test.get("signature") == api_signature else None
    if settings.backend == "live":
        if not openai_client_installed:
            st.error("Gemini API key is configured, but the required OpenAI-compatible client is not installed. API status: NOT TESTED. In your project terminal, run `python -m pip install -r requirements.txt`, then restart the app.")
        if st.button("Test live API connection", disabled=not openai_client_installed, help="Sends a short test prompt to each model role. Your provider may charge for these tokens."):
            results = {}
            for role, spec in settings.models.items():
                try:
                    res = backend.complete(spec, [{"role": "user", "content": "Reply with the single word: ok"}], purpose="ping", timeout=30, max_tokens=128)
                    results[role] = {"ok": True, "latency_s": res.latency_s, "response": res.text[:40]}
                except Exception as exc:
                    results[role] = {"ok": False, "error": str(exc)}
            ss.api_test = {"signature": api_signature, "checked_at": datetime.now().astimezone().strftime("%Y-%m-%d %H:%M:%S %Z"), "results": results}
            st.rerun()
        if prior_test and all(result["ok"] for result in prior_test["results"].values()):
            st.success(f"Live API connected and verified at {prior_test['checked_at']}.")
        elif prior_test:
            st.error(f"Live API test failed at {prior_test['checked_at']}. The API is not confirmed working.")
        elif not openai_client_installed:
            st.warning("The live API has not been checked because the client dependency is missing.")
        else:
            st.warning("API credentials are configured, but the connection has not been tested yet. Click **Test live API connection** to verify all model roles.")
        if prior_test:
            for role, result in prior_test["results"].items():
                if result["ok"]:
                    st.caption(f"{role}: connected · {result['latency_s']:.2f}s · response {result['response']!r}")
                else:
                    st.caption(f"{role}: failed · {result['error']}")
    else:
        if choice == "Demo (simulated)":
            st.info("Demo mode was selected. Answers are simulated and no API requests are being sent.")
        elif not settings.live_ready:
            missing = [role for role, spec in settings.models.items() if not spec.ready]
            st.warning(f"Demo mode is active because API credentials are missing for: {', '.join(missing)}. No API requests are being sent.")
        elif not openai_client_installed:
            st.warning("Demo mode is active because the live API client is not installed. No API requests are being sent.")
        else:
            st.info("Demo mode is active from NEUROROUTE_BACKEND configuration. No API requests are being sent.")

    if settings.backend == "live":
        st.caption("Cost estimates use placeholder model prices (see .env.example). Replace them with your provider's current prices.")

    with st.expander("Routing policy (tune on the dev split)"):
        policies = dict(settings.policies)
        for tier in ("easy", "moderate", "hard", "high-risk"):
            base = DEFAULT_POLICIES[tier]
            thr = st.slider(f"{tier}: stop at confidence ≥", 0.30, 0.95, float(base.threshold), 0.01, key=f"thr_{tier}")
            calls = st.slider(f"{tier}: max model calls", 1, 8, base.max_calls, key=f"calls_{tier}")
            policies[tier] = replace(base, threshold=thr, max_calls=calls)
        settings = replace(settings, policies=policies)

    st.markdown("### Knowledge base")
    uploads = st.file_uploader(
        "Add .txt / .md / .pdf", type=["txt", "md", "pdf"], accept_multiple_files=True,
        key=f"documents_{ss.upload_widget_revision}",
    )
    documents = load_uploads(uploads)
    if uploads:
        st.button("Remove uploaded documents", on_click=reset_uploads)

    scopes = ["Auto", "Sample documents"]
    if documents:
        scopes.insert(0, "Uploaded documents")
    scope = st.selectbox(
        "Answer from", scopes, key=f"answer_scope_{bool(documents)}", on_change=clear_previous_answer,
        help="Document modes answer with citations from the selected files. Auto uses adaptive routing.",
    )
    sample_retriever = Retriever.from_directory(DOCS_DIR)
    if scope == "Uploaded documents":
        retriever = Retriever()
    elif scope == "Auto" and documents:
        retriever = Retriever.from_directory(DOCS_DIR)
    else:
        retriever = sample_retriever
    if scope != "Sample documents":
        for name, text in documents.items():
            label = f"{name} (upload)" if name in retriever.sources else name
            retriever.add_document(label, text)
    st.dataframe(
        pd.DataFrame([{"document": name, "chunks": count} for name, count in retriever.sources.items()]),
        hide_index=True,
    )
    for name, text in documents.items():
        with st.expander(f"Preview extracted text · {name}"):
            st.caption(f"{len(text):,} characters extracted")
            st.text(text[:1200] + ("…" if len(text) > 1200 else ""))

document_only = scope != "Auto"
engine = NeuroRouteEngine(settings, retriever, backend)


def inr_cost(cost_usd: float, digits: int = 4) -> str:
    return f"₹{cost_usd * USD_INR_RATE:,.{digits}f}"

# ------------------------------------------------------------------ header
st.markdown(
    '<div class="nr-hero"><h1>NeuroRoute</h1>'
    "<p>Every query designs its own computational pathway: model, retrieval, tools, verification, budget, and when to stop.</p></div>",
    unsafe_allow_html=True,
)


def mode_banner() -> None:
    if backend.simulated:
        st.markdown(
            '<div class="nr-banner nr-sim"><b>Demo mode: simulated models.</b> Routing logic, retrieval, calculator and UI are real, '
            "but answers, latency and cost come from a scripted stand-in. <b>Do not report these numbers as model results.</b> "
            "Add an API key for real runs.</div>",
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div class="nr-banner nr-live"><b>Live mode selected</b> · small = {settings.models["small"].model} · '
            f'large = {settings.models["large"].model} · verifier = {settings.models["verifier"].model} · check API test status in the sidebar</div>',
            unsafe_allow_html=True,
        )


mode_banner()


def used_large(trace: dict) -> bool:
    return any(s["kind"] in ("generate", "revise") and s.get("role") == "large" for s in trace["steps"])


def render_trace(t: dict) -> None:
    model_steps = [step for step in t.get("steps", []) if step.get("kind") in ("generate", "revise", "verify")]
    successful_calls = sum(bool(step.get("ok")) for step in model_steps)
    if t.get("simulated"):
        st.warning("This answer used the simulated Demo backend. The live API was not called.")
    elif successful_calls:
        st.success(f"Live API returned responses for {successful_calls} of {len(model_steps)} model call(s).")
        if successful_calls < len(model_steps):
            st.warning("At least one live API call failed; see the execution trace for details.")
    elif model_steps:
        st.error("The live API did not return a usable response. See the execution trace for the error.")
    else:
        st.info("No model API call was needed for this answer; it was handled by a local tool or route.")

    with st.container(border=True):
        st.markdown(status_badge(t["status"]), unsafe_allow_html=True)
        if t["status"] == "error":
            st.error(t.get("error") or "Something went wrong.")
        else:
            st.markdown(f'<div class="nr-answer">{escape(t["answer"])}</div>', unsafe_allow_html=True)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.markdown("**Route tier**")
    c1.markdown(tier_badge(t["tier"]), unsafe_allow_html=True)
    c2.metric("Latency", f"{t['total_latency_s'] * 1000:,.0f} ms" if t["total_latency_s"] < 10 else f"{t['total_latency_s']:.1f} s")
    c3.metric("Est. cost", inr_cost(t["total_cost_usd"]))
    c4.metric("Model calls", t["total_calls"], delta=f"{t['escalations']} escalation(s)" if t["escalations"] else None, delta_color="off")
    thr = t["plan"].get("threshold") if t.get("plan") else None
    c5.markdown("**Confidence** (heuristic)")
    c5.markdown(confidence_gauge(t["confidence"], thr), unsafe_allow_html=True)

    st.markdown("##### Route graph: what actually ran")
    st.image(route_svg(t), width="stretch")
    if t.get("plan"):
        plan_budget = inr_cost(t["plan"]["max_cost_usd"], 2)
        st.caption(f"Plan: **{t['plan']['label']}** · stops when confidence ≥ {t['plan']['threshold']:.2f} · "
                   f"budget ≤ {t['plan']['max_calls']} calls / {plan_budget} / {t['plan']['max_latency_s']:.0f}s · stop reason: `{t['stop_reason']}`")

    left, right = st.columns(2)
    with left:
        st.markdown("##### Why this route")
        reasons = (t.get("features") or {}).get("reasons", [])
        feats = t.get("features") or {}
        lines = [f"Complexity **{feats.get('complexity', 0):.2f}**, risk **{feats.get('risk', 0):.2f}** → tier **{t['tier']}**"] + reasons + t.get("notes", [])
        st.markdown("\n".join(f"- {line}" for line in lines))
    with right:
        st.markdown("##### Confidence signals")
        signals = t.get("signals") or {}
        if not signals:
            st.caption("No confidence signals for this run.")
        for name, value in signals.items():
            st.progress(min(max(float(value), 0.0), 1.0), text=f"{name} = {value:.2f}" + (f" · weight {WEIGHTS[name]:.2f}" if name in WEIGHTS else ""))

    st.markdown("##### Execution trace")
    rows = [
        {
            "step": s["kind"],
            "component": (s.get("model") or s.get("role") or "-"),
            "latency (ms)": round(s["latency_s"] * 1000),
            "tokens in/out": f"{s['prompt_tokens']}/{s['completion_tokens']}" if s["prompt_tokens"] or s["completion_tokens"] else "-",
            "cost (₹)": round(s["cost_usd"] * USD_INR_RATE, 6),
            "confidence": None if s.get("confidence") is None else round(s["confidence"], 2),
            "note": s.get("note", "")[:140] or (s.get("output", "")[:140] if s["kind"] in ("verify",) else ""),
        }
        for s in t["steps"]
    ]
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    if t.get("hits"):
        with st.expander(f"Sources used ({len(t['hits'])})"):
            for index, hit in enumerate(t["hits"], 1):
                location = f" › {hit['heading']}" if hit["heading"] else ""
                st.text(f"[{index}] {hit['source']}{location}")
                st.caption(hit["text"])
    with st.expander("Raw trace (machine-readable)"):
        display_trace = json.loads(json.dumps(t))
        display_trace["total_cost_inr"] = display_trace.pop("total_cost_usd") * USD_INR_RATE
        if display_trace.get("plan") and "max_cost_usd" in display_trace["plan"]:
            display_trace["plan"]["max_cost_inr"] = display_trace["plan"].pop("max_cost_usd") * USD_INR_RATE
        for step in display_trace.get("steps", []):
            if "cost_usd" in step:
                step["cost_inr"] = step.pop("cost_usd") * USD_INR_RATE
        st.json(display_trace, expanded=False)


tab_play, tab_compare, tab_eval, tab_how = st.tabs(["🎮 Playground", "⚖️ Compare with fixed pipeline", "📊 Evaluation", "🧩 How it works"])

# ------------------------------------------------------------------ playground
with tab_play:
    if document_only:
        st.caption(f"Answering from {scope.lower()}. Ask a question about a file or try ‘Summarize this document.’")
    else:
        st.caption("Try an example or type your own question.")
    items = list(EXAMPLES.items())
    for row in (items[:4], items[4:]):
        for col, (label, text) in zip(st.columns(4), row):
            col.button(label, key=f"ex_{label}", on_click=lambda t=text: ss.update(query=t), width="stretch")
    st.text_area("Ask anything", key="query", height=80)
    if st.button("Run NeuroRoute", type="primary"):
        with st.spinner("Routing and executing…"):
            trace = engine.run(ss.query, document_only=document_only)
        ss.last_trace = trace.to_dict()
        ss.history.append(
            {
                "question": ss.query[:70],
                "tier": trace.tier,
                "route": trace.plan.get("label", ""),
                "latency_ms": round(trace.total_latency_s * 1000),
                "cost_usd": round(trace.total_cost_usd, 6),
                "calls": trace.total_calls,
                "confidence": trace.confidence,
                "used_large": used_large(ss.last_trace),
                "status": trace.status,
            }
        )
    if ss.last_trace:
        render_trace(ss.last_trace)
    else:
        st.info("Pick an example above and press **Run NeuroRoute**.")

    if ss.history:
        st.markdown("##### This session")
        hist = pd.DataFrame(ss.history)
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Queries", len(hist))
        m2.metric("No large model needed", f"{(~hist['used_large']).mean():.0%}")
        m3.metric("Avg model calls", f"{hist['calls'].mean():.1f}")
        m4.metric("Total est. cost", inr_cost(hist["cost_usd"].sum()))
        hist_view = hist.drop(columns=["used_large", "cost_usd"]).copy()
        hist_view["cost (₹)"] = hist["cost_usd"] * USD_INR_RATE
        st.dataframe(hist_view.iloc[::-1], hide_index=True)
        if st.button("Clear session log"):
            ss.history.clear()
            ss.last_trace = None
            st.rerun()

# ------------------------------------------------------------------ compare
with tab_compare:
    st.caption("Run the same question through NeuroRoute and the fixed pipelines (always retrieve, always the same model, no verification).")
    q_cmp = st.text_input("Question", value=ss.query, key="cmp_query")
    include_small = st.checkbox("Also run a fixed small-model baseline", value=False)
    if st.button("Compare", type="primary"):
        runners = {
            "NeuroRoute": engine.run,
            "Fixed: RAG + large": FixedPipeline(settings, retriever, backend, "large").run,
        }
        if include_small:
            runners["Fixed: RAG + small"] = FixedPipeline(settings, retriever, backend, "small").run
        results = {}
        with st.spinner("Running all pipelines…"):
            for name, run in runners.items():
                results[name] = run(q_cmp, document_only=document_only)
        cols = st.columns(len(results))
        for col, (name, tr) in zip(cols, results.items()):
            with col, st.container(border=True):
                st.markdown(f"**{name}**")
                st.markdown(status_badge(tr.status), unsafe_allow_html=True)
                st.write(tr.answer or tr.error)
                st.metric("Latency", f"{tr.total_latency_s * 1000:,.0f} ms")
                st.metric("Est. cost", inr_cost(tr.total_cost_usd))
                st.metric("Model calls", tr.total_calls)
        frame = pd.DataFrame(
            {"latency_ms": {n: round(t.total_latency_s * 1000) for n, t in results.items()},
             "cost_inr": {n: t.total_cost_usd * USD_INR_RATE for n, t in results.items()}}
        )
        a, b = st.columns(2)
        a.markdown("**Latency (ms)**")
        a.bar_chart(frame["latency_ms"])
        b.markdown("**Estimated cost (₹)**")
        b.bar_chart(frame["cost_inr"])
        st.caption("A single question proves little. Use the Evaluation tab for a fair comparison across many questions.")

# ------------------------------------------------------------------ evaluation
with tab_eval:
    st.caption("Same questions through NeuroRoute and the fixed baselines. Tune thresholds on **dev**, then report **test**.")
    all_q = load_questions()
    e1, e2, e3, e4 = st.columns(4)
    split = e1.selectbox("Question split", ["test", "dev", "all"])
    pool = [q for q in all_q if split == "all" or q.split == split]
    limit = e2.slider("How many questions", 1, len(pool), len(pool))
    delay = e3.number_input("Pause between questions (s)", 0.0, 30.0, float(settings.eval_delay_s), help="Raise this if you hit rate limits on a free API tier.")
    with_small = e4.checkbox("Include fixed small baseline", value=False)
    est_calls = limit * (5 if not with_small else 6)
    st.caption(f"{limit} questions · up to ~{est_calls} model calls in the worst case (typically far fewer).")

    if st.button("Run evaluation", type="primary"):
        systems = {
            "neuroroute": NeuroRouteEngine(settings, sample_retriever, backend).run,
            "fixed-large": FixedPipeline(settings, sample_retriever, backend, "large").run,
        }
        if with_small:
            systems["fixed-small"] = FixedPipeline(settings, sample_retriever, backend, "small").run
        chosen = pool[:limit]
        total = len(chosen) * len(systems)
        bar, rows = st.progress(0.0, text="Starting…"), []
        for row in run_eval(chosen, systems, delay_s=delay):
            rows.append(row)
            bar.progress(len(rows) / total, text=f"{len(rows)}/{total} · {row['id']} · {row['system']}")
        bar.empty()
        meta = {
            "split": split, "questions": len(chosen), "backend": settings.backend,
            "simulated": backend.simulated, "models": {k: v.model for k, v in settings.models.items()},
            "thresholds": {k: v.threshold for k, v in settings.policies.items()},
        }
        ss.eval = {"rows": rows, "meta": meta}
        save_results(rows, meta)

    if ss.eval:
        meta = ss.eval["meta"]
        if meta["simulated"]:
            st.markdown(
                '<div class="nr-banner nr-sim"><b>These results come from the simulated demo backend.</b> '
                "They show the pipeline works; they are not real model performance. Do not submit them as results.</div>",
                unsafe_allow_html=True,
            )
        st.markdown(f"**Split:** {meta['split']} · **Questions:** {meta['questions']} · **Backend:** {meta['backend']}")
        summary_box = st.container()
        st.markdown("##### Review answers (tick/untick `correct` to override the automatic grader)")
        df = pd.DataFrame(ss.eval["rows"])
        display_df = df.drop(columns=["cost_usd"]).copy()
        display_df["cost_inr"] = df["cost_usd"] * USD_INR_RATE
        edited = st.data_editor(
            display_df,
            hide_index=True,
            height=380,
            column_order=["id", "system", "category", "question", "expected", "answer", "correct", "latency_s", "cost_inr", "calls", "tier"],
            disabled=[c for c in display_df.columns if c != "correct"],
            key="eval_editor",
        )
        analysis_df = edited.copy()
        analysis_df["cost_usd"] = analysis_df.pop("cost_inr") / USD_INR_RATE
        summary = summarize(analysis_df)
        with summary_box:
            show = summary.copy()
            show["accuracy"] = (show["accuracy"] * 100).round(1)
            show["acc 95% CI"] = [f"{lo * 100:.0f}–{hi * 100:.0f}%" for lo, hi in zip(summary["acc_95ci_low"], summary["acc_95ci_high"])]
            show["total_cost_inr"] = show["total_cost_usd"] * USD_INR_RATE
            st.dataframe(
                show[["system", "questions", "accuracy", "acc 95% CI", "avg_latency_s", "p95_latency_s", "total_cost_inr", "avg_calls", "escalation_rate", "verified_rate", "errors"]]
                .round(4), hide_index=True,
            )
            for baseline in [s for s in summary["system"] if s != "neuroroute"]:
                cmp_ = compare(summary, baseline)
                if cmp_:
                    m1, m2, m3 = st.columns(3)
                    m1.metric(f"Accuracy vs {baseline}", f"{cmp_['accuracy_delta_pts']:+.1f} pts")
                    m2.metric(f"Total cost vs {baseline}", "n/a" if cmp_["cost_change"] is None else f"{cmp_['cost_change']:+.0%}")
                    m3.metric(f"Avg latency vs {baseline}", "n/a" if cmp_["latency_change"] is None else f"{cmp_['latency_change']:+.0%}")
            st.caption("With only a few dozen questions, accuracy differences smaller than the confidence interval are noise. Report them honestly.")
            ch1, ch2 = st.columns(2)
            ch1.markdown("**Total estimated cost (₹)**")
            cost_chart = summary.set_index("system")["total_cost_usd"] * USD_INR_RATE
            ch1.bar_chart(cost_chart)
            ch2.markdown("**Average latency (s)**")
            ch2.bar_chart(summary.set_index("system")["avg_latency_s"])
            st.markdown("**Accuracy by category (%)**")
            st.dataframe(by_category(edited))
            nr = edited[edited["system"] == "neuroroute"]
            if not nr.empty:
                st.markdown("**How NeuroRoute routed these questions**")
                st.bar_chart(nr["tier"].value_counts())
        d1, d2 = st.columns(2)
        export_df = edited.copy()
        export_df["cost_inr"] = export_df.pop("cost_inr")
        csv_rows = export_df.to_csv(index=False)
        json_rows = export_df.to_dict("records")
        d1.download_button("Download CSV", csv_rows, "neuroroute_eval.csv", "text/csv")
        d2.download_button("Download JSON", json.dumps({"meta": {**meta, "cost_currency": "INR", "usd_inr_rate": USD_INR_RATE}, "rows": json_rows}, indent=2, ensure_ascii=False), "neuroroute_eval.json", "application/json")
    else:
        st.info("Run the evaluation to see accuracy, latency and cost for NeuroRoute versus the fixed pipelines.")

# ------------------------------------------------------------------ how it works
with tab_how:
    st.markdown("### Architecture")
    st.graphviz_chart(ARCHITECTURE_DOT)
    st.markdown(
        "**Flow:** Input → Complexity/Risk Estimator → Route plan → Execution → Confidence check → *escalate or stop*. "
        "The plan decides which model runs, whether to retrieve, whether a tool replaces the model, whether to verify, how much budget to spend, and when to stop."
    )
    st.markdown("### Tier policies (editable in the sidebar)")
    st.dataframe(
        pd.DataFrame(
            [
                {"tier": p.name, "stop at confidence ≥": p.threshold, "ladder": " → ".join(p.ladder) or "calculator", "verify": p.verify,
                 "max calls": p.max_calls, "max ₹": p.max_cost_usd * USD_INR_RATE, "max seconds": p.max_latency_s}
                for p in settings.policies.values()
            ]
        ),
        hide_index=True,
    )
    st.markdown("### Confidence signals")
    st.dataframe(
        pd.DataFrame(
            [
                {"signal": "retrieval", "weight": WEIGHTS["retrieval"], "meaning": "How much of the question the best retrieved chunk covers"},
                {"signal": "grounding", "weight": WEIGHTS["grounding"], "meaning": "Share of the answer's content words found in the retrieved text"},
                {"signal": "verifier", "weight": WEIGHTS["verifier"], "meaning": "Independent reviewer: SUPPORTED / PARTIAL / UNSUPPORTED"},
                {"signal": "hedge", "weight": WEIGHTS["hedge"], "meaning": "Does the answer itself sound sure, hedge, or abstain?"},
                {"signal": "agreement", "weight": WEIGHTS["agreement"], "meaning": "Do two different model runs agree?"},
                {"signal": "prior", "weight": WEIGHTS["prior"], "meaning": "Easier questions start with a higher baseline"},
            ]
        ),
        hide_index=True,
    )
    st.markdown(
        "Weights are renormalised over the signals available for a query. After combining, hard rules apply: "
        "abstaining or openly unsure answers are capped, and high-risk answers without a pointer to a qualified professional are capped."
    )
    st.markdown("### Limitations (read before trusting a number)")
    st.markdown(
        "- Confidence is a **heuristic**, not a calibrated probability.\n"
        "- The router uses transparent rules; thresholds must be tuned on the dev split and checked on the test split.\n"
        "- Auto-grading is keyword/number matching; always review failures by hand.\n"
        "- By default the verifier is the same model as the large model; point `VERIFIER_MODEL` at another model for a more independent check.\n"
        "- Cost uses configurable placeholder prices; replace them with the provider's current prices.\n"
        "- Not medical, legal or financial advice."
    )
