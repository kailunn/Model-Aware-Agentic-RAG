# Streamlit Demo Recording Questions

These questions are from the frozen 150-question HotpotQA Test manifest. Routing is recomputed by `demo/demo_backend.py`; the public candidate includes answer-free cached outcome metrics only. Generated Gemma response text is intentionally omitted pending redistribution authorization, so the app shows its unavailable-response notice.

## Example 1 — Representation comparison

**Question 002 · ID:** `5a722fae55429971e9dc9343`

> What is the name of the daughter of the Irish entertainer in the girl band Maxi, Dick and Twink?

| Target model | MiniLM-KNN | T5-KNN | T5 Direct |
|---|---|---|---|
| Gemma 12B | **B** | **C** | B |
| Gemma 31B | C | C | B |

For Gemma 12B, MiniLM predicts gains `A=0.000, B=0.246, C=0.246`; the implemented cheaper-strategy tie rule selects B. T5-KNN predicts `A=0.000, B=0.322, C=0.436` and selects C. T5 Direct uses the shared classifier scores and selects B.

On the selected Gemma 12B routes, both have F1 0.29 and EM 0. MiniLM/B records 1 retrieval call, 1 LLM call, 3,262 tokens, and 2.25 seconds; T5/C records 10 retrieval calls, 11 LLM calls, 34,619 tokens, and 16.61 seconds. These are cached measurements, not live inference.

## Example 2 — Model-aware comparison

**Question 003 · ID:** `5a7299e75542991f9a20c524`

> What movie was released at a later date, My Dog Tulip or Monsters vs. Aliens?

| Target model | MiniLM-KNN | T5-KNN | T5 Direct |
|---|---|---|---|
| Gemma 12B | C | **C** | B |
| Gemma 31B | C | **A** | B |

The T5 feature vector is shared across target models, while model-specific gain memories change the T5-KNN decision. Gemma 12B T5/C records F1 0.15, EM 0, 10 retrieval calls, 11 LLM calls, 32,238 tokens, and 16.42 seconds. Gemma 31B T5/A records F1 1.00, EM 1, zero retrieval calls, 1 LLM call, 1,533 tokens, and 1.42 seconds. Gemma 31B MiniLM/C is also available as a contrast (F1 0.12, 10 retrieval calls, 11 LLM calls, 34,983 tokens, 30.08 seconds).

## Suggested recording sequence

1. Enter Question 002; show Gemma 12B MiniLM-KNN selecting B.
2. Change only the method to T5-KNN; show the route changing to C and compare predicted gains and recorded metrics.
3. Enter Question 003 and enable the two-model comparison with T5-KNN.
4. Contrast Gemma 12B selecting C with Gemma 31B selecting A; explain that the feature representation is shared while calibration memories are model-specific.
5. Mention that the public demo omits generated response text and replays only answer-free metrics. No fresh Gemma inference occurs.
