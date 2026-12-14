"""Deterministic distance-weighted KNN regression over observed retrieval gains."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np


STRATEGIES = ("A", "B", "C")
STRATEGY_COST_ORDER = {strategy: index for index, strategy in enumerate(STRATEGIES)}


@dataclass(frozen=True)
class KNNConfig:
    k: int
    weighting: str
    epsilon: float = 1e-6
    zero_tolerance: float = 1e-10

    def __post_init__(self) -> None:
        if self.k <= 0:
            raise ValueError("k must be positive")
        if self.weighting not in {"uniform", "inverse_distance"}:
            raise ValueError("weighting must be uniform or inverse_distance")
        if self.epsilon <= 0 or self.zero_tolerance < 0:
            raise ValueError("epsilon must be positive and zero_tolerance nonnegative")

    @property
    def config_id(self) -> str:
        return f"k{self.k}_{self.weighting}"


@dataclass(frozen=True)
class GainPrediction:
    selected_strategy: str
    predicted_gain_A: float
    predicted_gain_B: float
    predicted_gain_C: float
    neighbor_ids: tuple[str, ...]
    neighbor_distances: tuple[float, ...]
    normalized_weights: tuple[float, ...]


def validate_embeddings(embeddings: np.ndarray, *, expected_rows: int | None = None) -> np.ndarray:
    values = np.asarray(embeddings, dtype=np.float64)
    if values.ndim != 2:
        raise ValueError("embeddings must be a two-dimensional matrix")
    if expected_rows is not None and values.shape[0] != expected_rows:
        raise ValueError(f"expected {expected_rows} embedding rows, found {values.shape[0]}")
    if values.shape[1] != 384:
        raise ValueError(f"expected 384 embedding dimensions, found {values.shape[1]}")
    if not np.isfinite(values).all():
        raise ValueError("embeddings contain non-finite values")
    norms = np.linalg.norm(values, axis=1)
    if not np.allclose(norms, 1.0, atol=1e-5, rtol=1e-5):
        raise ValueError("embeddings are not L2-normalized")
    return values


def observed_gains(f1_a: float, f1_b: float, f1_c: float) -> tuple[float, float]:
    scores = np.asarray([f1_a, f1_b, f1_c], dtype=np.float64)
    if not np.isfinite(scores).all() or np.any(scores < 0.0) or np.any(scores > 1.0):
        raise ValueError("F1 values must be finite and within [0, 1]")
    return float(f1_b - f1_a), float(f1_c - f1_a)


def deterministic_neighbors(
    query_embedding: np.ndarray,
    memory_embeddings: np.ndarray,
    memory_ids: Sequence[str],
    k: int,
) -> tuple[np.ndarray, np.ndarray]:
    memory = np.asarray(memory_embeddings, dtype=np.float64)
    query = np.asarray(query_embedding, dtype=np.float64)
    if memory.ndim != 2 or query.ndim != 1 or query.shape[0] != memory.shape[1]:
        raise ValueError("query and memory embedding shapes are incompatible")
    if len(memory_ids) != memory.shape[0]:
        raise ValueError("memory IDs and embedding rows differ")
    if not 1 <= k <= memory.shape[0]:
        raise ValueError("k exceeds calibration memory size")
    distances = np.clip(1.0 - memory @ query, 0.0, 2.0)
    # np.lexsort uses the final key as primary: distance first, then frozen ID.
    order = np.lexsort((np.asarray(memory_ids, dtype=str), distances))[:k]
    return order, distances[order]


def normalized_neighbor_weights(distances: np.ndarray, config: KNNConfig) -> np.ndarray:
    values = np.asarray(distances, dtype=np.float64)
    if values.ndim != 1 or values.size == 0 or not np.isfinite(values).all() or np.any(values < 0):
        raise ValueError("neighbor distances must be a finite nonnegative vector")
    zero = values <= config.zero_tolerance
    if np.any(zero):
        weights = zero.astype(np.float64) / float(np.sum(zero))
    elif config.weighting == "uniform":
        weights = np.full(values.shape, 1.0 / values.size, dtype=np.float64)
    else:
        raw = 1.0 / (values + config.epsilon)
        weights = raw / np.sum(raw)
    if np.any(weights < 0) or not np.isclose(np.sum(weights), 1.0, atol=1e-12):
        raise ValueError("invalid normalized neighbor weights")
    return weights


def select_strategy(predicted_gain_b: float, predicted_gain_c: float, *, tolerance: float = 1e-12) -> str:
    utilities = {"A": 0.0, "B": float(predicted_gain_b), "C": float(predicted_gain_c)}
    best = max(utilities.values())
    tied = [strategy for strategy in STRATEGIES if best - utilities[strategy] <= tolerance]
    return min(tied, key=STRATEGY_COST_ORDER.__getitem__)


def predict_gains(
    query_embedding: np.ndarray,
    memory_embeddings: np.ndarray,
    memory_ids: Sequence[str],
    gain_b: np.ndarray,
    gain_c: np.ndarray,
    config: KNNConfig,
) -> GainPrediction:
    if len(memory_ids) != len(gain_b) or len(memory_ids) != len(gain_c):
        raise ValueError("memory gains and IDs differ in length")
    if not np.isfinite(gain_b).all() or not np.isfinite(gain_c).all():
        raise ValueError("memory gains contain non-finite values")
    indices, distances = deterministic_neighbors(query_embedding, memory_embeddings, memory_ids, config.k)
    weights = normalized_neighbor_weights(distances, config)
    predicted_b = float(weights @ np.asarray(gain_b, dtype=np.float64)[indices])
    predicted_c = float(weights @ np.asarray(gain_c, dtype=np.float64)[indices])
    return GainPrediction(
        selected_strategy=select_strategy(predicted_b, predicted_c),
        predicted_gain_A=0.0,
        predicted_gain_B=predicted_b,
        predicted_gain_C=predicted_c,
        neighbor_ids=tuple(str(memory_ids[index]) for index in indices),
        neighbor_distances=tuple(float(value) for value in distances),
        normalized_weights=tuple(float(value) for value in weights),
    )


def strategy_distribution(strategies: Iterable[str]) -> dict[str, int]:
    values = list(strategies)
    return {strategy: values.count(strategy) for strategy in STRATEGIES}
