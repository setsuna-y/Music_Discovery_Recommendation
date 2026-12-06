"""CPU implicit ALS using explicit observed confidence values."""

from dataclasses import dataclass
from time import perf_counter

import numpy as np
from implicit.cpu.als import AlternatingLeastSquares
from scipy import sparse
from threadpoolctl import threadpool_limits


def confidence_matrix(log_weights: sparse.csr_matrix, alpha: float) -> sparse.csr_matrix:
    """Convert positive log1p counts into observed confidence without densifying."""
    matrix = log_weights.astype(np.float32, copy=True).tocsr()
    matrix.eliminate_zeros()
    if alpha <= 0 or not np.isfinite(matrix.data).all() or np.any(matrix.data <= 0):
        raise ValueError("Expected finite positive log weights and positive alpha.")
    matrix.data *= alpha
    matrix.data += 1.0
    return matrix


@dataclass
class ALS:
    """Portable inference state. User factors and raw histories are discarded."""

    item_factors: np.ndarray
    params: dict
    seed: int
    duration: float
    training_loss: float | None


def fit_als(matrix: sparse.csr_matrix, params: dict, seed: int) -> ALS:
    """Train users-by-tracks CSR. The library treats unstored confidence as one."""
    start = perf_counter()
    confidence = confidence_matrix(matrix, params["alpha"])
    losses = []

    def log_loss(epoch: int, seconds: float, loss: float | None = None) -> None:
        if loss is not None:
            losses.append(float(loss))

    with threadpool_limits(limits=1, user_api="blas"):
        estimator = AlternatingLeastSquares(
            factors=params["factors"],
            iterations=params["iterations"],
            regularization=params["regularization"],
            alpha=1.0,
            random_state=seed,
            num_threads=params.get("num_threads", 1),
            calculate_training_loss=True,
        )
        estimator.fit(confidence, show_progress=False, callback=log_loss)
    if not np.isfinite(estimator.item_factors).all():
        raise ValueError("ALS produced nonfinite item factors.")
    return ALS(
        estimator.item_factors,
        dict(params),
        seed,
        perf_counter() - start,
        losses[-1] if losses else None,
    )
