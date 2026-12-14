"""Interactive cached question-answering demo for Model-Aware RAG."""

from __future__ import annotations

import html
from pathlib import Path
import re
import sys

import pandas as pd
import streamlit as st


# Streamlit may place demo/ rather than the repository root on sys.path.
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from demo.demo_backend import (  # noqa: E402
    ArtifactError,
    METHOD_LABELS,
    MODEL_LABELS,
    STRATEGY_LABELS,
    match_test_question,
    route,
    test_questions,
    validate_artifacts,
)


st.set_page_config(page_title="Model-Aware RAG Demo", page_icon="↗", layout="wide")
st.markdown(
    """
    <style>
      :root { --ink:#183153; --accent:#2f6f73; --soft:#eef5f4; --line:#c9dddd; }
      .block-container { padding-top: 1.7rem; max-width: 1120px; }
      h1, h2, h3 { color: var(--ink); }
      .hero { border-left: 5px solid var(--accent); padding: .15rem 1rem; margin-bottom: .8rem; }
      .strategy-card { background:var(--soft); border:1px solid var(--line); border-radius:12px;
                       padding:.9rem 1.1rem; margin:.3rem 0 1rem; font-size:1.12rem; }
      .answer-card { background:#fff; border:1px solid #d9e1e8; border-radius:12px;
                     padding:1rem 1.2rem; margin:.3rem 0 1rem; font-size:1.08rem; }
      .disclosure { color:#53626f; font-size:.9rem; border-top:1px solid #d9e1e8; padding-top:.8rem; }
      div.stButton > button[kind="primary"] { min-height:3rem; font-size:1.04rem; font-weight:650; }
    </style>
    """,
    unsafe_allow_html=True,
)

@st.cache_resource
def readiness() -> dict:
    return validate_artifacts()


@st.cache_data
def questions() -> list[dict]:
    return test_questions()


def display_answer(value: str) -> str:
    """Render literal JSON-style Unicode escapes without changing cached data."""
    decoded = re.sub(r"\\u([0-9a-fA-F]{4})", lambda match: chr(int(match.group(1), 16)), value)
    return html.escape(decoded)


def strategy_explanation(result) -> str:
    if result.method_key == "t5_direct":
        return "The frozen T5-Small classifier selected the candidate label with the highest normalized score."
    if result.predicted_gains is not None:
        gains = result.predicted_gains
        return (
            f"Predicted gains: A={gains['A']:+.3f}, B={gains['B']:+.3f}, C={gains['C']:+.3f}. "
            "The router chooses the largest gain; exact ties prefer A, then B, then C."
        )
    return "This fixed baseline always uses the selected strategy."


def load_example(question_text: str) -> None:
    st.session_state.qa_question_input = question_text
    st.session_state.qa_last_result = None
    st.session_state.qa_run_error = None


def render_result(result) -> None:
    row = result.cached_record
    st.subheader("Selected retrieval strategy")
    st.markdown(
        f"<div class='strategy-card'><b>{STRATEGY_LABELS[result.selected_strategy]}</b><br>"
        f"<span style='font-size:.9rem;color:#53626f'>{html.escape(strategy_explanation(result))}</span></div>",
        unsafe_allow_html=True,
    )

    st.subheader("Gemma answer")
    if row and str(row.get("generated_answer", "")).strip():
        st.markdown(
            f"<div class='answer-card'>{display_answer(row['generated_answer'])}</div>",
            unsafe_allow_html=True,
        )
        st.caption("Previously recorded Gemma response; no fresh LLM inference was performed.")
    else:
        st.info(
            "The route was computed, but cached Gemma answer text is not included in this public copy "
            "pending redistribution approval. No live answer was generated."
        )

    if result.predicted_gains is not None:
        st.subheader("Predicted retrieval gains")
        gain_columns = st.columns(3)
        for column, strategy in zip(gain_columns, "ABC"):
            column.metric(f"Gain {strategy}", f"{result.predicted_gains[strategy]:+.3f}")
        gain_frame = pd.DataFrame(
            {"Strategy": list(result.predicted_gains), "Predicted F1 gain vs. A": list(result.predicted_gains.values())}
        ).set_index("Strategy")
        st.bar_chart(gain_frame, color="#4776a8", height=190)
    elif result.classifier_scores is not None:
        st.subheader("T5 classifier scores")
        score_columns = st.columns(3)
        for column, strategy in zip(score_columns, "ABC"):
            column.metric(f"Score {strategy}", f"{result.classifier_scores[strategy]:.3f}")
        st.caption("T5 Direct uses normalized candidate-label scores, not predicted downstream F1 gains.")
    else:
        st.info("A fixed-strategy baseline does not estimate retrieval gains.")

    if row:
        st.subheader("Recorded evaluation and usage")
        quality = st.columns(2)
        quality[0].metric("Answer F1", f"{row['f1']:.3f}")
        quality[1].metric("Exact Match", f"{row['exact_match']:.0f}")

        call_columns = st.columns(2)
        call_columns[0].metric("Retrieval calls", row["retrieval_calls"])
        call_columns[1].metric("LLM calls", row["llm_api_calls"])
        usage_columns = st.columns(4)
        usage_columns[0].metric("Input tokens", f"{row['input_tokens']:,}")
        usage_columns[1].metric("Output tokens", f"{row['output_tokens']:,}")
        usage_columns[2].metric("Total tokens", f"{row['total_tokens']:,}")
        usage_columns[3].metric("Recorded latency", f"{row['latency_seconds']:.2f} s")
    else:
        st.info("Per-question evaluation and usage metrics are not bundled for this question.")

    with st.expander("How this route was calculated"):
        st.write(f"**Representation:** {result.representation_kind}")
        if result.configuration.get("config_id"):
            st.write(f"**Validation-selected configuration:** `{result.configuration['config_id']}`")
        if result.neighbors:
            st.write(f"**Calibration memory:** 50 questions for {MODEL_LABELS[result.model_key]}")
            neighbors = pd.DataFrame(result.neighbors).rename(columns={
                "question": "Calibration question", "gain_B": "Gain B", "gain_C": "Gain C",
                "distance": "Distance", "weight": "Weight",
            })
            st.dataframe(
                neighbors[["Calibration question", "Gain B", "Gain C", "Distance", "Weight"]],
                hide_index=True, width="stretch",
                column_config={
                    "Gain B": st.column_config.NumberColumn(format="%+.3f"),
                    "Gain C": st.column_config.NumberColumn(format="%+.3f"),
                    "Distance": st.column_config.NumberColumn(format="%.4f"),
                    "Weight": st.column_config.NumberColumn(format="%.3f"),
                },
            )


try:
    status = readiness()
    question_rows = questions()
except (ArtifactError, OSError, ValueError) as error:
    st.error(f"The cached demo artifacts could not be validated: {error}")
    st.stop()

example_002 = question_rows[1]["question_text"]
example_003 = question_rows[2]["question_text"]
if "qa_question_input" not in st.session_state:
    st.session_state.qa_question_input = example_002
if "qa_last_result" not in st.session_state:
    st.session_state.qa_last_result = None
if "qa_run_error" not in st.session_state:
    st.session_state.qa_run_error = None

st.markdown("<div class='hero'>", unsafe_allow_html=True)
st.title("Model-Aware Retrieval Gain Calibration")
st.caption("Interactive HotpotQA question answering with live routing and cached Gemma responses")
st.markdown("</div>", unsafe_allow_html=True)
st.info("**Live routing; cached response only when authorized artifacts are present.** This public copy omits Gemma answer text pending redistribution approval. The router runs locally; it never performs live Gemma inference.")

model_label = st.sidebar.selectbox("Target LLM", list(MODEL_LABELS.values()))
model_key = next(key for key, label in MODEL_LABELS.items() if label == model_label)
method_label = st.sidebar.selectbox("Routing method", list(METHOD_LABELS.values()))
method_key = next(key for key, label in METHOD_LABELS.items() if label == method_label)
compare_models = st.sidebar.toggle("Compare both Gemma models", value=False)
st.sidebar.divider()
st.sidebar.caption("Recording shortcuts")
st.sidebar.button("Load Question 002", on_click=load_example, args=(example_002,), width="stretch")
st.sidebar.button("Load Question 003", on_click=load_example, args=(example_003,), width="stretch")
st.sidebar.caption(
    f"Validated: {status['test_questions']} Test questions · "
    f"{status['calibration_questions']} calibration questions · offline only"
)

st.text_area(
    "Ask a Question",
    key="qa_question_input",
    height=125,
    placeholder="Paste one of the previously evaluated HotpotQA Test questions here…",
)
run_clicked = st.button("Run Question", type="primary", width="stretch")

if run_clicked:
    st.session_state.qa_run_error = None
    st.session_state.qa_last_result = None
    entered = st.session_state.qa_question_input
    with st.spinner("Matching the frozen Test question and running the router…"):
        matched = match_test_question(entered)
        if matched is None:
            st.session_state.qa_run_error = (
                "This demo currently supports the 150 previously evaluated HotpotQA Test questions. "
                "Please paste an exact Test question; leading, trailing, and repeated whitespace are ignored."
            )
        else:
            try:
                st.session_state.qa_last_result = route(model_key, method_key, matched["question_id"])
            except (ArtifactError, OSError, ValueError) as error:
                st.session_state.qa_run_error = f"The verified cached route could not be loaded: {error}"

if st.session_state.qa_run_error:
    st.warning(st.session_state.qa_run_error)

result = st.session_state.qa_last_result
if result is not None:
    st.divider()
    st.caption(
        f"Matched frozen Test question `{result.question_id}` · "
        f"{MODEL_LABELS[result.model_key]} · {METHOD_LABELS[result.method_key]}"
    )
    render_result(result)

    if compare_models:
        st.divider()
        st.header("Same question, two target LLMs")
        columns = st.columns(2)
        for column, comparison_model in zip(columns, ("gemma12b", "gemma31b")):
            with column:
                comparison = route(comparison_model, result.method_key, result.question_id)
                st.subheader(MODEL_LABELS[comparison_model])
                st.markdown(f"**{STRATEGY_LABELS[comparison.selected_strategy]}**")
                if comparison.predicted_gains:
                    st.caption(
                        "Gains: " + ", ".join(
                            f"{strategy}={gain:+.3f}" for strategy, gain in comparison.predicted_gains.items()
                        )
                    )
                row = comparison.cached_record
                if row and str(row.get("generated_answer", "")).strip():
                    st.markdown(
                        f"<div class='answer-card'>{display_answer(row['generated_answer'])}</div>",
                        unsafe_allow_html=True,
                    )
                else:
                    st.info("Cached answer text is not bundled; no live inference was run.")
                if row:
                    metrics = st.columns(3)
                    metrics[0].metric("F1", f"{row['f1']:.3f}")
                    metrics[1].metric("Retrieval", row["retrieval_calls"])
                    metrics[2].metric("Latency", f"{row['latency_seconds']:.2f} s")
        st.caption("The feature encoder is shared; KNN methods use separate target-model gain memories and validation-selected configurations.")

st.divider()
st.markdown(
    "<p class='disclosure'><b>Disclosure.</b> Routing is executed when you click Run Question using frozen experimental features and model-specific calibration data. "
    "This public copy omits cached Gemma answer text pending redistribution approval; response-free metrics are shown when available. "
    "Gold answers and Test outcomes are not used to choose the route, and no live Gemma inference occurs.</p>",
    unsafe_allow_html=True,
)
