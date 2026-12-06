"""Hand-calculated ranking examples and zero-denominator conventions."""

import numpy as np
import pytest

from src.evaluation.accuracy import dcg, ndcg, recall, retention
from src.evaluation.coverage import catalog_coverage, eligible_user_coverage
from src.evaluation.discovery import mean_inverse_popularity
from src.evaluation.diversity import artist_variety


def test_binary_accuracy():
    ranking = [2, 3, 2, 4]
    targets = {3, 4, 5}
    assert recall(ranking, targets) == 2 / 3
    gain = 1 / np.log2(3) + 1 / np.log2(5)
    assert dcg(ranking, targets) == pytest.approx(gain)
    assert ndcg(ranking, targets) == pytest.approx(gain / (1 + 1 / np.log2(3) + 0.5))
    assert recall(ranking, [], 10) == ndcg(ranking, [], 10) == 0
    assert retention(0.8, 0) is None
    assert retention(0.45, 0.5) == 0.9


def test_discovery_and_coverage():
    assert mean_inverse_popularity([0.5, 0.1, 0.3]) == pytest.approx(0.3)
    assert artist_variety([1, 1, 4]) == 2 / 3
    assert catalog_coverage([0, 1, 1, 4], 5) == 0.6
    assert eligible_user_coverage(3, 12) == 0.25
