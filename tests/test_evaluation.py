from app.evaluation import (
    first_relevant_rank,
    hit_at_k,
    mean,
    reciprocal_rank,
)


RESULTS = [
    {"page": 4},
    {"page": 7},
    {"page": 2},
]


def test_first_relevant_rank():
    assert first_relevant_rank(RESULTS, [7], k=5) == 2
    assert first_relevant_rank(RESULTS, [2, 4], k=5) == 1
    assert first_relevant_rank(RESULTS, [9], k=5) is None


def test_first_relevant_rank_respects_k():
    assert first_relevant_rank(RESULTS, [2], k=2) is None


def test_hit_at_k():
    assert hit_at_k(RESULTS, [2], k=3) == 1.0
    assert hit_at_k(RESULTS, [2], k=1) == 0.0


def test_reciprocal_rank():
    assert reciprocal_rank(RESULTS, [4], k=5) == 1.0
    assert reciprocal_rank(RESULTS, [7], k=5) == 0.5
    assert reciprocal_rank(RESULTS, [9], k=5) == 0.0


def test_mean():
    assert mean([1.0, 0.0, 0.5]) == 0.5
    assert mean([]) == 0.0
