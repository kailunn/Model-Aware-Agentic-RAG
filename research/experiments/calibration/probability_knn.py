"""Deterministic retrieval-gain KNN over three-way router probabilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from .minilm_knn import GainPrediction, normalized_neighbor_weights, select_strategy


@dataclass(frozen=True)
class ProbabilityKNNConfig:
    k: int
    weighting: str
    metric: str
    epsilon: float = 1e-6
    zero_tolerance: float = 1e-10

    def __post_init__(self) -> None:
        if self.k <= 0:
            raise ValueError("k must be positive")
        if self.weighting not in {"uniform", "inverse_distance"}:
            raise ValueError("unsupported weighting")
        if self.metric not in {"euclidean", "cosine", "jensen_shannon"}:
            raise ValueError("unsupported distance metric")

    @property
    def config_id(self) -> str:
        return f"{self.metric}_k{self.k}_{self.weighting}"


def validate_probabilities(values: np.ndarray, expected_rows: int | None = None) -> np.ndarray:
    p = np.asarray(values, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 3:
        raise ValueError("probabilities must have shape (n, 3)")
    if expected_rows is not None and p.shape[0] != expected_rows:
        raise ValueError(f"expected {expected_rows} rows, found {p.shape[0]}")
    if not np.isfinite(p).all() or np.any(p < 0) or not np.allclose(p.sum(1), 1.0, atol=1e-7):
        raise ValueError("invalid probability vectors")
    return p


def distances(query: np.ndarray, memory: np.ndarray, metric: str) -> np.ndarray:
    q = validate_probabilities(np.asarray(query)[None, :], 1)[0]
    m = validate_probabilities(memory)
    if metric == "euclidean":
        result = np.linalg.norm(m - q, axis=1)
    elif metric == "cosine":
        denom = np.linalg.norm(m, axis=1) * np.linalg.norm(q)
        result = 1.0 - (m @ q) / np.maximum(denom, 1e-15)
    elif metric == "jensen_shannon":
        midpoint = 0.5 * (m + q)
        left = np.sum(np.where(m > 0, m * np.log(m / np.maximum(midpoint, 1e-300)), 0.0), axis=1)
        right = np.sum(np.where(q > 0, q * np.log(q / np.maximum(midpoint, 1e-300)), 0.0), axis=1)
        result = np.sqrt(np.maximum(0.0, 0.5 * (left + right)))
    else:
        raise ValueError(metric)
    return np.maximum(result, 0.0)


def predict_probability_gains(
    query: np.ndarray,
    memory: np.ndarray,
    memory_ids: Sequence[str],
    gain_b: np.ndarray,
    gain_c: np.ndarray,
    config: ProbabilityKNNConfig,
) -> GainPrediction:
    if len(memory_ids) != len(memory) or len(gain_b) != len(memory) or len(gain_c) != len(memory):
        raise ValueError("memory fields differ in length")
    d = distances(query, memory, config.metric)
    order = np.lexsort((np.asarray(memory_ids, dtype=str), d))[: config.k]
    # Reuse the exact-match and inverse-distance behavior used by MiniLM-KNN.
    from .minilm_knn import KNNConfig
    weights = normalized_neighbor_weights(d[order], KNNConfig(config.k, config.weighting, config.epsilon, config.zero_tolerance))
    pred_b = float(weights @ np.asarray(gain_b, dtype=np.float64)[order])
    pred_c = float(weights @ np.asarray(gain_c, dtype=np.float64)[order])
    return GainPrediction(
        selected_strategy=select_strategy(pred_b, pred_c),
        predicted_gain_A=0.0,
        predicted_gain_B=pred_b,
        predicted_gain_C=pred_c,
        neighbor_ids=tuple(str(memory_ids[i]) for i in order),
        neighbor_distances=tuple(float(x) for x in d[order]),
        normalized_weights=tuple(float(x) for x in weights),
    )
