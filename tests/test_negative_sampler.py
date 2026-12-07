from src.domain_extensions.negative_sampler import sample_negative_edges


def test_negative_sampler_avoids_existing_edges():
    adj = {"A": {"B"}, "B": {"A"}, "C": {"D"}, "D": {"C"}}
    negs = sample_negative_edges(adj, num_samples=3, seed=9)
    assert len(negs) == 3
    for u, v in negs:
        assert v not in adj[u]
