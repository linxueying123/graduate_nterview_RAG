from evaluation.metrics import hit_at_k, recall_at_k, reciprocal_rank


def test_retrieval_metrics():
    retrieved = ['a', 'b', 'c']
    relevant = {'b', 'x'}
    assert hit_at_k(retrieved, relevant, 1) == 0
    assert hit_at_k(retrieved, relevant, 2) == 1
    assert recall_at_k(retrieved, relevant, 3) == 0.5
    assert reciprocal_rank(retrieved, relevant) == 0.5


def test_empty_relevant_set_is_safe():
    assert recall_at_k(['a'], set(), 5) == 0
    assert reciprocal_rank(['a'], set()) == 0
